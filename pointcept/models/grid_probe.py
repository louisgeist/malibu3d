"""
Grid-Search Linear Probing

Trains N independently configured linear "probe" heads on top of a single
shared frozen-backbone forward pass, so a hyperparameter grid search (e.g. over
the learning rate, as in the released probe configs) pays the backbone cost
once per batch instead of once per grid point.

  - GridProbeSegmentorV2: semantic segmentation probes (per-point logits,
    target e.g. "segment").
  - PooledFeatureExtractor: no probe head; frozen multi-scale features pooled
    per scene (mean and max), for the offline PureForest probe
    (tools/probe_pureforest.py).

This module only defines the probe heads and their losses. Per-probe
optimizers/schedulers are handled by GridProbeTrainer (pointcept/engines/train.py),
validation and winner selection by the GridProbe hooks
(pointcept/engines/hooks/grid_probe.py).
"""

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter

from pointcept.models.losses import build_criteria
from pointcept.models.utils.structure import Point
from .builder import MODELS, build_model
from .default import LearnedMaskedFeatMixin, _safe_segment_csr_mean


def _run_spconv_in_weight_dtype(module):
    """Casts the input features of every spconv conv of ``module`` to the weight dtype; returns their count.

    In eval mode spconv 2.3 calls ``ops.implicit_gemm`` without the fp16 cast of its train path, so
    under AMP fp16 features meet fp32 weights and the tuner fails ("can't find suitable algorithm for 0").
    With this hook those convs run in fp32 while the rest of the backbone stays under autocast (LitePT
    attention needs fp16 for flash_attn, so AMP cannot simply be turned off).
    """
    try:
        import spconv.pytorch as spconv
    except ImportError:
        return 0

    def cast_features(conv, args):
        x = args[0]
        if x.features.dtype != conv.weight.dtype:
            return (x.replace_feature(x.features.to(conv.weight.dtype)),) + tuple(
                args[1:]
            )

    n = 0
    for m in module.modules():
        if isinstance(m, spconv.conv.SparseConvolution):
            m.register_forward_pre_hook(cast_features)
            n += 1
    return n


def _prepare_shared_feat(feat):
    """One contiguous (+ AMP-dtype) copy of backbone feat for every probe head."""
    feat = feat.contiguous()
    if torch.is_autocast_enabled():
        feat = feat.to(dtype=torch.get_autocast_gpu_dtype())
    return feat


def multiscale_backbone_feat(backbone, input_dict):
    """Per-point backbone features, with the decoder hypercolumn and the encoder
    multi-scale features concatenated finest level first, exactly as in
    DefaultSegmentorV2.forward (see the comments there). Returns (feat, point)."""
    point = Point(input_dict)
    point = backbone(point)
    if isinstance(point, Point):
        # Decoder hypercolumn (traceable decoders only; no-op otherwise).
        point_list = [point]
        while "unpooling_parent" in point_list[-1].keys():
            point_list.append(point_list[-1].pop("unpooling_parent"))
        for i in reversed(range(1, len(point_list))):
            child, parent = point_list[i], point_list[i - 1]
            assert "pooling_inverse" in child.keys()
            parent.feat = torch.cat(
                [parent.feat, child.feat[child.pooling_inverse]], dim=-1
            )
        point = point_list[0]
        # Encoder multi-scale features (enc_mode / SpUNet point_mode).
        while "pooling_parent" in point.keys():
            assert "pooling_inverse" in point.keys()
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        feat = point.feat
    else:
        feat = point
    return feat, point


# Keys of one probe dict: the head (num_classes, criteria) and its training
# (optimizer, scheduler, grad_clip, read by GridProbeTrainer).
_PROBE_KEYS = frozenset(
    ("criteria", "num_classes", "optimizer", "scheduler", "grad_clip")
)


class ProbeHead(nn.Module):
    """One grid-search point: a linear classifier on the shared backbone feature."""

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.linear = nn.Linear(in_channels, num_classes)

    def forward(self, feat):
        return self.linear(feat)


@MODELS.register_module()
class GridProbeSegmentorV2(nn.Module, LearnedMaskedFeatMixin):
    """N linear probe heads sharing one frozen-backbone forward pass.

    probes: Mapping[str, dict], each entry:
      - criteria: list of loss cfgs (same format as DefaultSegmentorV2.criteria)
      - num_classes: optional per-probe override of ``num_classes``
      - optimizer, scheduler, grad_clip: consumed by GridProbeTrainer, not this class.
    Every probe reads the whole shared backbone feature (``backbone_out_channels``).

    freeze_backbone=True (default) runs the backbone forward under
    torch.no_grad() and keeps the whole backbone in eval() mode, re-applied on
    every .train() call (same contract as FrozenBackboneEvalMixin in
    default.py): BatchNorm running statistics do not drift toward the
    downstream dataset, and DropPath / Dropout (including KPConvX's
    DropPathPack) stay inactive. Learned masked-feat fill values are frozen
    too. There is deliberately no opt-out.

    spconv_fp32=True runs the backbone's sparse convs in fp32 (their weight dtype) under AMP: in
    eval mode spconv does not cast its weights to fp16, and the mixed-dtype call has no kernel.
    """

    def __init__(
        self,
        probes,
        backbone_out_channels,
        num_classes,
        ignore_index=-1,
        backbone=None,
        target_key="segment",
        freeze_backbone=True,
        feature_mask_values=None,
        spconv_fp32=False,
    ):
        super().__init__()
        if not isinstance(probes, Mapping) or len(probes) == 0:
            raise ValueError(
                "probes must be a non-empty mapping of probe_name -> config."
            )
        self.probe_configs = {str(k): dict(v) for k, v in probes.items()}
        self.probe_names = tuple(self.probe_configs.keys())
        self.target_key = target_key
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        # None: all probes are computed. GridProbeWinnerSelector sets it to the
        # winning probe, which then runs alone (see forward()).
        self.active_probe = None

        unknown = {
            f"{name}.{key}"
            for name, probe_cfg in self.probe_configs.items()
            for key in probe_cfg
            if key not in _PROBE_KEYS
        }
        if unknown:
            raise ValueError(
                f"Unknown probe option(s) {sorted(unknown)}; a probe takes {sorted(_PROBE_KEYS)}."
            )

        self.backbone = build_model(backbone)
        if spconv_fp32:
            _run_spconv_in_weight_dtype(self.backbone)
        self.heads = nn.ModuleDict()
        self.criteria_by_task = {}
        for name, probe_cfg in self.probe_configs.items():
            self.heads[name] = ProbeHead(
                in_channels=backbone_out_channels,
                num_classes=probe_cfg.get("num_classes", self.num_classes),
            )
            self.criteria_by_task[name] = build_criteria(probe_cfg.get("criteria"))

        self._init_learned_masked_feat(feature_mask_values=feature_mask_values)
        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
            # Learned masked-feat fill values (e.g. color_mask_value) belong to
            # the backbone input: frozen with it.
            if self.enable_learned_masked_feat:
                for feat_key in self.learned_masked_feat_keys:
                    mask_value = getattr(self, f"{feat_key}_mask_value", None)
                    if mask_value is not None:
                        mask_value.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            # nn.Module.train() just switched every backbone submodule to
            # `mode`; a frozen backbone must stay in eval() (BatchNorm running
            # stats, DropPath/DropPathPack, Dropout).
            self.backbone.eval()
        return self

    def probe_head_parameters(self, name):
        """Trainable parameters of one probe (GridProbeTrainer builds one
        optimizer per probe from them)."""
        return [p for p in self.heads[name].parameters() if p.requires_grad]

    def _active_probe_names(self):
        if self.active_probe is not None:
            return (self.active_probe,)
        return self.probe_names

    def _forward_backbone(self, input_dict):
        return multiscale_backbone_feat(self.backbone, input_dict)

    def prepare_batch(self, input_dict):
        """Run the backbone once; return (shared feature, Point, active probe names)."""
        self._fill_masked_feat_with_learned_value(input_dict)
        if self.freeze_backbone:
            with torch.no_grad():
                feat, point = self._forward_backbone(input_dict)
        else:
            feat, point = self._forward_backbone(input_dict)
        return _prepare_shared_feat(feat), point, self._active_probe_names()

    def probe_logits(self, name, feat):
        return self.heads[name](feat)

    def forward(self, input_dict, return_point=False):
        feat, point, active = self.prepare_batch(input_dict)
        return_dict = {}
        if return_point:
            return_dict["point"] = point
        else:
            # Release the backbone's internal state (serialization orders,
            # padding indices, sparse tensors, ...) before running the heads;
            # nothing below reads `point`.
            del point
        seg_logits_by_task = {name: self.probe_logits(name, feat) for name in active}
        return_dict["seg_logits_by_task"] = seg_logits_by_task

        has_target = self.target_key in input_dict
        if has_target:
            target = input_dict[self.target_key]
            loss_by_task = {}
            total_loss = None
            for name in active:
                task_loss = self.criteria_by_task[name](
                    seg_logits_by_task[name], target
                )
                loss_by_task[name] = task_loss
                total_loss = task_loss if total_loss is None else total_loss + task_loss
            return_dict["loss"] = total_loss
            return_dict["loss_by_task"] = loss_by_task

        if self.training and has_target:
            # Expose the shared target under each probe's name: InformationWriter
            # accumulates per-task train mIoU from input_dict[task_name].
            # (GridProbeEvaluator reads target_key directly.)
            for name in active:
                input_dict.setdefault(name, target)
            with torch.no_grad():
                return_dict["pred_by_task"] = {
                    name: logits.argmax(dim=1)
                    for name, logits in seg_logits_by_task.items()
                }

        if self.active_probe is not None:
            # Single-probe outputs, so that the standard testers/evaluators
            # (which read "seg_logits"/"pred"/"loss") work unchanged.
            return_dict["seg_logits"] = seg_logits_by_task[self.active_probe]
            if "loss" in return_dict:
                return_dict["loss"] = loss_by_task[self.active_probe]
            if "pred_by_task" in return_dict:
                return_dict["pred"] = return_dict["pred_by_task"][self.active_probe]
            elif not self.training:
                return_dict["pred"] = return_dict["seg_logits"].argmax(dim=1)

        return return_dict


@MODELS.register_module()
class PooledFeatureExtractor(nn.Module, LearnedMaskedFeatMixin):
    """Frozen backbone -> per-scene mean and max pooled multi-scale features.

    No head and no loss: used by tools/probe_pureforest.py, which fits a linear
    classifier offline on the pooled features of every tile. The backbone stays
    in eval() and runs under torch.no_grad(). Multi-scale features as for the
    GridProbe configs:
      - LitePT / PT-v3 / KPConvX: ``enc_mode=True``
      - SpUNet: ``point_mode=True`` (its ``enc_mode`` scene-pools inside the
        backbone and gives only the last-stage features)
      - Volt: ``probe_features`` (decoder output + last-block token)
    """

    def __init__(self, backbone, feature_mask_values=None):
        super().__init__()
        self.backbone = build_model(backbone)
        self._init_learned_masked_feat(feature_mask_values=feature_mask_values)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, input_dict):
        """Return (mean_feat, max_feat), each [B, C]."""
        self._fill_masked_feat_with_learned_value(input_dict)
        feat, point = multiscale_backbone_feat(self.backbone, input_dict)
        offset = input_dict["offset"]
        if isinstance(point, Point) and "offset" in point.keys():
            offset = point.offset
        n_scenes = int(offset.numel())
        n_points = int(offset[-1].item()) if n_scenes > 0 else 0
        if feat.shape[0] == n_scenes:
            # Already scene-pooled inside the backbone (e.g. SpUNet enc_mode).
            return feat, feat.clone()
        if feat.shape[0] != n_points:
            raise ValueError(
                f"Unexpected backbone feature shape {tuple(feat.shape)} for offset "
                f"with {n_scenes} scenes and {n_points} points."
            )
        indptr = F.pad(offset, (1, 0))
        mean_feat = _safe_segment_csr_mean(feat, indptr)
        max_feat = torch_scatter.segment_csr(feat, indptr, reduce="max")
        return mean_feat, max_feat
