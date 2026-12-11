"""Stage 6/7 losses.

L = L_det + lambda * sum_l  sum(M_l * mean_c (F_s,l - F_t,l)^2) / (sum(M_l) + eps)

- L_det is the stock YOLO26 end-to-end loss (one-to-many + one-to-one branches), except that anchors inside
  ignored (near-invisible) boxes are not used as classification negatives.
- The distillation term is the proposal's sum_l ||M_l (F_s - F_t)||^2, averaged over channels and normalised by
  sum(M_l) so lambda does not depend on image size or how many objects there are. It is computed on the three FPN
  outputs that feed the Detect head (YOLO26: layers 16, 19, 22). M_l is zero on real night pixels, so real night
  images get L_det only.

Written against ultralytics==8.4.215 (get_assigned_targets_and_loss is copied from v8DetectionLoss with the
ignore weight added). requirements.txt pins that version.
"""
from __future__ import annotations

import torch

from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from .visibility import level_masks


class IgnoreAwareDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with an 'ignore' region: batch['ign_bboxes'] (normalised xywh) + batch['ign_batch_idx']."""

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )
        target_scores_sum = target_scores.sum().clamp_(min=1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        ign = batch.get("ign_bboxes")
        if ign is not None and ign.numel():
            # anchors whose centre falls in an ignored box and that were not assigned to a kept box: no loss
            h, w = float(imgsz[0]), float(imgsz[1])
            ib = ign.to(self.device).float()
            x1, x2 = (ib[:, 0] - ib[:, 2] / 2) * w, (ib[:, 0] + ib[:, 2] / 2) * w
            y1, y2 = (ib[:, 1] - ib[:, 3] / 2) * h, (ib[:, 1] + ib[:, 3] / 2) * h
            ap = anchor_points * stride_tensor                                           # (A,2) pixels
            inside = ((ap[None, :, 0] >= x1[:, None]) & (ap[None, :, 0] <= x2[:, None]) &
                      (ap[None, :, 1] >= y1[:, None]) & (ap[None, :, 1] <= y2[:, None]))           # (Ni,A)
            ib_idx = batch["ign_batch_idx"].to(self.device).long()
            ign_a = torch.zeros(batch_size, ap.shape[0], dtype=torch.bool, device=self.device)
            for b in ib_idx.unique().tolist():
                ign_a[b] = inside[ib_idx == b].any(0)
            keep = ~(ign_a & ~fg_mask)
            bce_loss = bce_loss * keep[..., None].to(bce_loss.dtype)
        loss[1] = bce_loss.sum() / target_scores_sum

        loss[0], loss[2] = self.bbox_loss(
            pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor, target_scores,
            target_scores_sum, fg_mask, imgsz, stride_tensor,
        )
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


def kd_feature_loss(student_feats, teacher_feats, masks) -> torch.Tensor:
    total = student_feats[0].new_zeros((), dtype=torch.float32)
    for fs, ft, m in zip(student_feats, teacher_feats, masks):
        if m.sum() <= 0:
            total = total + 0.0 * fs.float().sum()     # keep the graph connected
            continue
        d = (fs.float() - ft.float()).pow(2).mean(1)  # (B,h,w)
        total = total + (m * d).sum() / (m.sum() + 1e-6)
    return total


class NightLoss(E2ELoss):
    """E2E YOLO loss with ignore regions plus masked FPN feature distillation.

    student_feats: dict filled by forward hooks on the student's FPN layers (level -> tensor).
    The batch carries '_kd' = dict(teacher=[F_t...], flag=(B,1,H,W), weights=(N,), ign=...).
    """

    def __init__(self, model, student_feats: dict, lam: float, bg_weight: float):
        super().__init__(model, loss_fn=IgnoreAwareDetectionLoss)
        self.student_feats = student_feats
        self.lam = float(lam)
        self.bg_weight = float(bg_weight)

    def __call__(self, preds, batch):
        loss, items = super().__call__(preds, batch)
        kd = loss.new_zeros(1)
        info = batch.get("_kd")
        if info is not None and self.lam > 0 and self.student_feats:
            fs = [self.student_feats[i] for i in sorted(self.student_feats)]
            ft = info["teacher"]
            boxes = torch.cat([batch["bboxes"], info["ign_bboxes"]], 0)
            bidx = torch.cat([batch["batch_idx"], info["ign_batch_idx"]], 0)
            wts = torch.cat([info["weights"], info["ign_weights"]], 0)
            masks = level_masks([f.shape for f in fs], info["img_hw"], info["flag"], bidx, boxes, wts,
                                self.bg_weight)
            kd = (self.lam * kd_feature_loss(fs, ft, masks)).reshape(1)
        items = dict(items)
        items["kd_loss"] = kd.detach()[0]
        bs = batch["img"].shape[0]
        return torch.cat([loss, kd * bs]), items
