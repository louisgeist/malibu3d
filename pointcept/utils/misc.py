"""
Misc

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import os
import warnings
from collections import abc
import numpy as np
import torch
import torch.nn.functional as F
import torch_scatter
from importlib import import_module


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def intersection_and_union(output, target, K, ignore_index=-1):
    # 'K' classes, output and target sizes are N or N * L or N * H * W, each value in range 0 to K - 1.
    assert output.ndim in [1, 2, 3]
    assert output.shape == target.shape
    output = output.reshape(output.size).copy()
    target = target.reshape(target.size)

    # Keep only points whose label is not ignore_index.
    mask = target != ignore_index
    output, target = output[mask], target[mask]

    intersection = output[np.where(output == target)[0]]
    area_intersection, _ = np.histogram(intersection, bins=np.arange(K + 1))
    area_output, _ = np.histogram(output, bins=np.arange(K + 1))
    area_target, _ = np.histogram(target, bins=np.arange(K + 1))
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target


def intersection_and_union_gpu(output, target, k, ignore_index=-1):
    # 'K' classes, output and target sizes are N or N * L or N * H * W, each value in range 0 to K - 1.
    assert output.dim() in [1, 2, 3]
    assert output.shape == target.shape
    output = output.view(-1)
    target = target.view(-1)
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]
    area_intersection = torch.histc(intersection, bins=k, min=0, max=k - 1)
    area_output = torch.histc(output, bins=k, min=0, max=k - 1)
    area_target = torch.histc(target, bins=k, min=0, max=k - 1)
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target


def accumulate_regression_errors(pred, target):
    """Accumulate MAE and MSE sums for point-wise regression.

    Uses all finite (pred, target) pairs.

    Returns:
        (mae_sum, mse_sum, count) as Python floats.
        count is the number of finite pairs.
    """
    mask = torch.isfinite(pred) & torch.isfinite(target)
    if mask.sum() == 0:
        return 0.0, 0.0, 0.0
    p = pred[mask]
    t = target[mask]
    err = (p - t).abs()
    mae_sum = float(err.sum().item())
    mse_sum = float((err**2).sum().item())
    count = float(err.numel())
    return mae_sum, mse_sum, count


def pool_axis_distribution_from_probs(probs, target, indptr, ignore_index, num_classes):
    """Pool per-point class probabilities/targets into per-tile distributions.

    Non-void points (``target != ignore_index``) are averaged per tile (segment
    boundaries given by ``indptr``, the ``torch_scatter.segment_csr`` convention
    of a padded, cumulative offset) to give a predicted tile-level distribution,
    and their one-hot targets are averaged the same way to give the empirical
    tile-level ground-truth distribution.

    Args:
        probs: (N, C) softmaxed per-point class probabilities.
        target: (N,) integer per-point class labels; ``ignore_index`` marks void.
        indptr: (B + 1,) cumulative per-tile point-count boundaries.
        ignore_index: label value marking a void (unannotated) point.
        num_classes: C, the number of real (non-void) classes for this axis.

    Returns:
        pi_hat: (B, C) predicted tile-level distributions (zero rows where n_t == 0).
        q_t: (B, C) empirical tile-level ground-truth distributions (same zero rows).
        n_t: (B,) count of non-void points per tile.
    """
    valid = (target != ignore_index).float().unsqueeze(-1)  # (N, 1)
    sum_probs = torch_scatter.segment_csr(probs.float() * valid, indptr, reduce="sum")
    n_t = torch_scatter.segment_csr(valid, indptr, reduce="sum").squeeze(-1)
    clamped_target = target.clamp(min=0, max=num_classes - 1)
    one_hot = F.one_hot(clamped_target, num_classes=num_classes).float() * valid
    sum_one_hot = torch_scatter.segment_csr(one_hot, indptr, reduce="sum")
    denom = n_t.clamp(min=1.0).unsqueeze(-1)
    pi_hat = sum_probs / denom
    q_t = sum_one_hot / denom
    return pi_hat, q_t, n_t


def kl_divergence_rows(q, p, eps=1e-8):
    """Per-row KL(q || p) for (B, C) probability tensors -> (B,)."""
    return (q * (q.clamp(min=eps).log() - p.clamp(min=eps).log())).sum(-1)


def abs_freq_error_rows(pi_hat, q_t):
    """Per-row absolute frequency error ``|pi_hat - q_t|`` for (B, C) -> (B, C)."""
    return (pi_hat.float() - q_t.float()).abs()


def tv_from_abs_errors(abs_err):
    """Per-row total variation distance ``0.5 * sum_c |pi - q|`` for (B, C) -> (B,).

    Classical TV distance (half the L1 norm), so it lies in [0, 1].
    """
    return 0.5 * abs_err.float().sum(dim=-1)


def f1_scores_from_hist(intersection, union, target):
    """Per-class F1 and macro-F1 from aggregated intersection/union/target counts.

    intersection[c] is TP_c; union = pred_count + target - TP (per class).
    """
    intersection = np.asarray(intersection, dtype=np.float64)
    union = np.asarray(union, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pred_count = union + intersection - target
    precision = np.divide(
        intersection,
        pred_count,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=pred_count > 0,
    )
    recall = np.divide(
        intersection,
        target,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=target > 0,
    )
    pr_sum = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        pr_sum,
        out=np.zeros_like(intersection, dtype=np.float64),
        where=pr_sum > 0,
    )
    macro_f1 = float(np.mean(f1))
    return f1, macro_f1


def mean_iou_from_hist(intersection, union):
    """Mean IoU over the classes with a non-zero union."""
    intersection = np.asarray(intersection, dtype=np.float64)
    union = np.asarray(union, dtype=np.float64)
    iou_class = intersection / (union + 1e-10)
    mask = union != 0
    if mask.any():
        return float(np.mean(iou_class[mask]))
    return 0.0


def mean_acc_from_hist(intersection, target, union=None):
    """Mean per-class accuracy over classes with non-zero union (or target)."""
    intersection = np.asarray(intersection, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    acc_class = intersection / (target + 1e-10)
    if union is not None:
        union = np.asarray(union, dtype=np.float64)
        mask = union != 0
    else:
        mask = target != 0
    if mask.any():
        return float(np.mean(acc_class[mask]))
    return 0.0


def binary_prf_counts(prob, target, ignore_index, fg_idx):
    """True/false positive/negative counts for one binary foreground channel.

    ``prob`` (float, NaN = unobserved) and ``target`` (int label ids) are same-shape
    arrays (typically a dense (H, W) grid). A cell is scored only if ``prob`` is
    finite (something was actually predicted there) and ``target != ignore_index``
    (not a Void/unlabeled cell).

    Returns ``(tp, fp, fn)`` as plain Python ints.
    """
    prob = np.asarray(prob)
    target = np.asarray(target)
    valid = np.isfinite(prob) & (target != ignore_index)
    pred_fg = (prob > 0.5) & valid
    gt_fg = (target == fg_idx) & valid
    tp = int(np.count_nonzero(pred_fg & gt_fg))
    fp = int(np.count_nonzero(pred_fg & ~gt_fg))
    fn = int(np.count_nonzero(~pred_fg & gt_fg))
    return tp, fp, fn


def make_dirs(dir_name):
    if not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)


def is_seq_of(seq, expected_type, seq_type=None):
    """Check whether it is a sequence of some type.

    Args:
        seq (Sequence): The sequence to be checked.
        expected_type (type): Expected type of sequence items.
        seq_type (type, optional): Expected sequence type.

    Returns:
        bool: Whether the sequence is valid.
    """
    if seq_type is None:
        exp_seq_type = abc.Sequence
    else:
        assert isinstance(seq_type, type)
        exp_seq_type = seq_type
    if not isinstance(seq, exp_seq_type):
        return False
    for item in seq:
        if not isinstance(item, expected_type):
            return False
    return True


def import_modules_from_strings(imports, allow_failed_imports=False):
    """Import modules from the given list of strings.

    Args:
        imports (list | str | None): The given module names to be imported.
        allow_failed_imports (bool): If True, the failed imports will return
            None. Otherwise, an ImportError is raise. Default: False.

    Returns:
        list[module] | module | None: The imported modules.

    Examples:
        >>> osp, sys = import_modules_from_strings(
        ...     ['os.path', 'sys'])
        >>> import os.path as osp_
        >>> import sys as sys_
        >>> assert osp == osp_
        >>> assert sys == sys_
    """
    if not imports:
        return
    single_import = False
    if isinstance(imports, str):
        single_import = True
        imports = [imports]
    if not isinstance(imports, list):
        raise TypeError(f"custom_imports must be a list but got type {type(imports)}")
    imported = []
    for imp in imports:
        if not isinstance(imp, str):
            raise TypeError(f"{imp} is of type {type(imp)} and cannot be imported.")
        try:
            imported_tmp = import_module(imp)
        except ImportError:
            if allow_failed_imports:
                warnings.warn(f"{imp} failed to import and is ignored.", UserWarning)
                imported_tmp = None
            else:
                raise ImportError
        imported.append(imported_tmp)
    if single_import:
        imported = imported[0]
    return imported
