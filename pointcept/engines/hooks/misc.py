"""
Misc Hook

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import csv
import json
import os
import subprocess
import math
import shutil
import time
import wandb
import torch
import torch.utils.data
from collections import OrderedDict

from pointcept.utils.epoch_timing import (
    begin_epoch_wall_timing,
    finalize_epoch_wall_timing,
)
from pointcept.utils.timer import Timer
from pointcept.utils.comm import is_main_process
from pointcept.utils.network_apls import run_network_apls_eval_if_configured
from pointcept.utils.scheduler import CosineScheduler
import pointcept.utils.comm as comm
from pointcept.utils.misc import intersection_and_union_gpu
from pointcept.utils.wandb_metrics import class_name_slug, iou_class_tag, metric_tag
from pointcept.utils.wandb_resume import write_local_last_step

from .default import HookBase
from .builder import HOOKS


@HOOKS.register_module()
class IterationTimer(HookBase):
    def __init__(self, warmup_iter=1):
        self._warmup_iter = warmup_iter
        self._start_time = time.perf_counter()
        self._iter_timer = Timer()
        self._remain_iter = 0

    def before_train(self):
        self._start_time = time.perf_counter()
        _remain_epoch = self.trainer.max_epoch - self.trainer.start_epoch
        self._remain_iter = _remain_epoch * len(self.trainer.train_loader)

    def before_epoch(self):
        self._iter_timer.reset()

    def before_step(self):
        data_time = self._iter_timer.seconds()
        self.trainer.storage.put_scalar("data_time", data_time)

    def after_step(self):
        batch_time = self._iter_timer.seconds()
        self._iter_timer.reset()
        self.trainer.storage.put_scalar("batch_time", batch_time)
        self._remain_iter -= 1
        remain_time = self._remain_iter * self.trainer.storage.history("batch_time").avg
        t_m, t_s = divmod(remain_time, 60)
        t_h, t_m = divmod(t_m, 60)
        remain_time = "{:02d}:{:02d}:{:02d}".format(int(t_h), int(t_m), int(t_s))
        if "iter_info" in self.trainer.comm_info.keys():
            info = (
                "Data {data_time_val:.3f} ({data_time_avg:.3f}) "
                "Batch {batch_time_val:.3f} ({batch_time_avg:.3f}) "
                "Remain {remain_time} ".format(
                    data_time_val=self.trainer.storage.history("data_time").val,
                    data_time_avg=self.trainer.storage.history("data_time").avg,
                    batch_time_val=self.trainer.storage.history("batch_time").val,
                    batch_time_avg=self.trainer.storage.history("batch_time").avg,
                    remain_time=remain_time,
                )
            )
            self.trainer.comm_info["iter_info"] += info
        if self.trainer.comm_info["iter"] <= self._warmup_iter:
            self.trainer.storage.history("data_time").reset()
            self.trainer.storage.history("batch_time").reset()


@HOOKS.register_module()
class InformationWriter(HookBase):
    def __init__(self, log_interval=1, write_cls_iou=True):
        """
        Args:
            log_interval: Log to console/file every N steps (default 1).
                          TensorBoard is still updated every step; W&B gets
                          epoch-level metrics only (plus the per-step gradient
                          scalars enabled by log_grad_norm_every_step,
                          grad_norm_lite or grad_norm).
            write_cls_iou: If True, log per-class train IoU to TensorBoard/W&B each
                           epoch (rank-0 minibatches only; same scope as train/mIoU).
        """
        self.curr_iter = 0
        self.model_output_keys = []
        self.log_interval = log_interval
        self.write_cls_iou = write_cls_iou
        # task_name -> running (intersection, union) tensors on CUDA
        self._train_seg_stats = {}
        # GridProbeTrainer only (rank 0): per-(epoch, probe) train loss, mIoU and
        # class IoU. Probes are not logged to W&B during training;
        # GridProbeWinnerSelector replays the winner's curve from this history
        # afterwards. Checkpointed via state_dict.
        self._grid_probe_train_history = []

    def before_epoch(self):
        self._train_seg_stats = {}
        self._epoch_scalar_keys = []
        self._epoch_scalar_key_set = set()
        self._train_epoch_start = begin_epoch_wall_timing()

    def before_train(self):
        self.trainer.comm_info["iter_info"] = ""
        self.curr_iter = self.trainer.start_epoch * len(self.trainer.train_loader)

    @staticmethod
    def _cfg_get(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _semantic_task_specs(self, data_cfg):
        """Returns list of (task_name, task_config) for semantic multitask configs."""
        tc = self._cfg_get(data_cfg, "task_configs", None)
        if not isinstance(tc, dict) or len(tc) == 0:
            return []
        specs = []
        for name, cfg in tc.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("task_type") != "semantic":
                continue
            specs.append((str(name), cfg))
        return specs

    def _accumulate_seg_batch(self, pred, target, num_classes, ignore_index, task_name):
        area_intersection, area_union, _ = intersection_and_union_gpu(
            pred.clone(), target, int(num_classes), ignore_index=int(ignore_index)
        )
        stats = self._train_seg_stats.get(task_name)
        if stats is None:
            self._train_seg_stats[task_name] = {
                "intersection": area_intersection.detach(),
                "union": area_union.detach(),
            }
        else:
            stats["intersection"] += area_intersection.detach()
            stats["union"] += area_union.detach()

    def _epoch_miou_for_task(self, task_name):
        if task_name not in self._train_seg_stats:
            return None
        intersection = self._train_seg_stats[task_name]["intersection"]
        union = self._train_seg_stats[task_name]["union"]
        valid = union > 0
        if valid.any():
            return (intersection[valid] / (union[valid] + 1e-10)).mean().item()
        return 0.0

    def _train_per_cls_iou_items(self, data_cfg, tc, use_task_in_tag):
        """Yields (tag, value) for each logged train class-IoU (epoch-level, rank 0).

        TensorBoard and W&B share the same tag path.
        """
        for task_name, stats in self._train_seg_stats.items():
            intersection = stats["intersection"].cpu().numpy()
            union = stats["union"].cpu().numpy()
            iou_class = intersection / (union + 1e-10)
            task_conf = tc.get(task_name) if isinstance(tc, dict) else None
            if isinstance(task_conf, dict):
                num_classes = int(task_conf["num_classes"])
                ignore_index = int(task_conf["ignore_index"])
                names = list(task_conf["names"])
                task_for_tag = task_name if use_task_in_tag else None
            else:
                num_classes = int(self._cfg_get(data_cfg, "num_classes"))
                ignore_index = int(self._cfg_get(data_cfg, "ignore_index", -1))
                names = list(self._cfg_get(data_cfg, "names"))
                task_for_tag = None
            for class_idx in range(num_classes):
                if class_idx == ignore_index:
                    continue
                slug = class_name_slug(names[class_idx])
                yield iou_class_tag("train", slug, task=task_for_tag), float(
                    iou_class[class_idx]
                )

    def _is_grid_probe(self):
        return isinstance(getattr(self.trainer, "optimizer", None), dict)

    def state_dict(self):
        if not self._grid_probe_train_history:
            return {}
        return {"grid_probe_train_history": list(self._grid_probe_train_history)}

    def load_state_dict(self, state):
        self._grid_probe_train_history = list(state.get("grid_probe_train_history", []))

    @staticmethod
    def _optimizer_lrs(trainer):
        """{probe_name: lr} for dict-valued trainer.optimizer (GridProbeTrainer,
        one entry per probe), or {"": lr} for a single optimizer (every other
        trainer)."""
        opt = trainer.optimizer
        if isinstance(opt, dict):
            return {
                name: o.state_dict()["param_groups"][0]["lr"] for name, o in opt.items()
            }
        return {"": opt.state_dict()["param_groups"][0]["lr"]}

    def _skip_console_scalar(self, key):
        key = str(key)
        if key.startswith("gradient/") or key.startswith("loss_scale/"):
            return True
        # GridProbeTrainer: one optimizer per probe — skip per-probe losses
        # (loss/<name>) on the console; the aggregate "loss" scalar stays.
        if key.startswith("loss/") and isinstance(
            getattr(self.trainer, "optimizer", None), dict
        ):
            return True
        return False

    _GLOBAL_GRAD_STEP_KEYS = frozenset({"gradient/global", "gradient/weight_update"})

    @classmethod
    def _include_in_train_batch(cls, key, log_grad_norm_every_step):
        """Whether key should be written to per-step train_batch (TensorBoard).

        gradient/global and gradient/weight_update are always put_scalar'd for
        epoch averages, but only appear in train_batch when
        log_grad_norm_every_step is True.
        """
        if key in cls._GLOBAL_GRAD_STEP_KEYS:
            return bool(log_grad_norm_every_step)
        return True

    @classmethod
    def _wandb_step_keys(cls, model_output_keys, log_step_grads, log_lite, log_gn):
        """Select keys for per-step W&B train_batch logging (W&B otherwise only
        gets epoch-level metrics, to keep the run small)."""
        step_keys = []
        for key in model_output_keys:
            if key in cls._GLOBAL_GRAD_STEP_KEYS:
                if log_step_grads:
                    step_keys.append(key)
            elif key.startswith("grad_norm/"):
                if log_gn:
                    step_keys.append(key)
            elif key.startswith("gradient/last_layer/") or key.startswith(
                "loss_scale/"
            ):
                if log_lite or log_step_grads:
                    step_keys.append(key)
        return step_keys

    def before_step(self):
        self.curr_iter += 1
        info = "Train: [{epoch}/{max_epoch}][{iter}/{max_iter}] ".format(
            epoch=self.trainer.epoch + 1,
            max_epoch=self.trainer.max_epoch,
            iter=self.trainer.comm_info["iter"] + 1,
            max_iter=len(self.trainer.train_loader),
        )
        self.trainer.comm_info["iter_info"] += info

    def after_step(self):
        if "model_output_dict" in self.trainer.comm_info.keys():
            model_output_dict = self.trainer.comm_info["model_output_dict"]
            scalar_keys = []
            for key, value in model_output_dict.items():
                if isinstance(value, torch.Tensor):
                    if value.numel() != 1:
                        continue
                    value = value.item()
                if not isinstance(value, (int, float)):
                    continue
                self.trainer.storage.put_scalar(key, float(value))
                scalar_keys.append(key)

            loss_by_task = model_output_dict.get("loss_by_task")
            # Skip when only one task: scalar "loss" already summarizes training.
            if isinstance(loss_by_task, dict) and len(loss_by_task) > 1:
                for task_name, v in loss_by_task.items():
                    if isinstance(v, torch.Tensor):
                        if v.numel() != 1:
                            continue
                        v = v.item()
                    if not isinstance(v, (int, float)):
                        continue
                    subkey = f"loss/{task_name}"
                    self.trainer.storage.put_scalar(subkey, float(v))
                    scalar_keys.append(subkey)

            grad_norm_lite = self.trainer.comm_info.get("grad_norm_lite")
            if isinstance(grad_norm_lite, dict):
                last_layer_norms = grad_norm_lite.get("last_layer_norms")
                # Log last_layer + loss_scale only on EMA update steps (interval).
                if isinstance(last_layer_norms, dict):
                    for task_name, value in last_layer_norms.items():
                        if value is None:
                            continue
                        value = float(value)
                        if not math.isfinite(value):
                            continue
                        subkey = f"gradient/last_layer/{task_name}"
                        self.trainer.storage.put_scalar(subkey, value)
                        scalar_keys.append(subkey)
                    loss_scales = grad_norm_lite.get("loss_scales")
                    if isinstance(loss_scales, dict):
                        for task_name, value in loss_scales.items():
                            if value is None:
                                continue
                            value = float(value)
                            if not math.isfinite(value):
                                continue
                            subkey = f"loss_scale/{task_name}"
                            self.trainer.storage.put_scalar(subkey, value)
                            scalar_keys.append(subkey)

            grad_norm = self.trainer.comm_info.get("grad_norm")
            if isinstance(grad_norm, dict):
                _gn_groups = (
                    ("weights", "grad_norm/weight"),
                    ("gw", "grad_norm/gw"),
                    ("targets", "grad_norm/target"),
                    ("loss_ratio", "grad_norm/loss_ratio"),
                    ("last_layer_norms", "grad_norm/last_layer"),
                )
                for src_key, prefix in _gn_groups:
                    sub = grad_norm.get(src_key)
                    if not isinstance(sub, dict):
                        continue
                    for group_name, value in sub.items():
                        if value is None:
                            continue
                        value = float(value)
                        if not math.isfinite(value):
                            continue
                        subkey = f"{prefix}/{group_name}"
                        self.trainer.storage.put_scalar(subkey, value)
                        scalar_keys.append(subkey)
                gn_loss = grad_norm.get("grad_norm_loss")
                if gn_loss is not None and math.isfinite(float(gn_loss)):
                    self.trainer.storage.put_scalar("grad_norm/loss", float(gn_loss))
                    scalar_keys.append("grad_norm/loss")

            global_diag = self.trainer.comm_info.get("global_gradient_diag")
            if isinstance(global_diag, dict):
                for key, value in global_diag.items():
                    if value is None:
                        continue
                    self.trainer.storage.put_scalar(key, float(value))
                    scalar_keys.append(key)

            self.model_output_keys = scalar_keys
            if not hasattr(self, "_epoch_scalar_key_set"):
                self._epoch_scalar_keys = []
                self._epoch_scalar_key_set = set()
            for key in scalar_keys:
                if key not in self._epoch_scalar_key_set:
                    self._epoch_scalar_key_set.add(key)
                    self._epoch_scalar_keys.append(key)

            # Accumulate epoch-level confusion stats for segmentation (rank 0 only).
            if comm.is_main_process() and "input_dict" in self.trainer.comm_info:
                input_dict = self.trainer.comm_info["input_dict"]
                data_cfg = self.trainer.cfg.data
                pred_by_task = model_output_dict.get("pred_by_task")
                with torch.no_grad():
                    multitask_specs = self._semantic_task_specs(data_cfg)
                    if (
                        isinstance(pred_by_task, dict)
                        and pred_by_task
                        and multitask_specs
                    ):
                        for task_name, task_conf in multitask_specs:
                            if (
                                task_name not in pred_by_task
                                or task_name not in input_dict
                            ):
                                continue
                            self._accumulate_seg_batch(
                                pred_by_task[task_name],
                                input_dict[task_name],
                                int(task_conf["num_classes"]),
                                int(task_conf["ignore_index"]),
                                task_name,
                            )
                    elif "pred" in model_output_dict and "segment" in input_dict:
                        pred = model_output_dict["pred"]
                        target = input_dict["segment"]
                        num_classes = int(self._cfg_get(data_cfg, "num_classes"))
                        model = (
                            self.trainer.model.module
                            if hasattr(self.trainer.model, "module")
                            else self.trainer.model
                        )
                        if hasattr(model, "get_ignore_index"):
                            ignore_index = model.get_ignore_index()
                        else:
                            ignore_index = int(
                                self._cfg_get(data_cfg, "ignore_index", -1)
                            )
                        main_key = (
                            self._cfg_get(data_cfg, "main_task", None) or "segment"
                        )
                        self._accumulate_seg_batch(
                            pred, target, num_classes, ignore_index, main_key
                        )
                    elif (
                        "pred" in model_output_dict
                        and "category" in input_dict  # classification
                    ):
                        pred = model_output_dict["pred"]
                        target = input_dict["category"].view(-1)
                        num_classes = int(self._cfg_get(data_cfg, "num_classes"))
                        ignore_index = int(self._cfg_get(data_cfg, "ignore_index", -1))
                        main_key = (
                            self._cfg_get(data_cfg, "main_task", None) or "segment"
                        )
                        self._accumulate_seg_batch(
                            pred, target, num_classes, ignore_index, main_key
                        )

        for key in self.model_output_keys:
            if self._skip_console_scalar(key):
                continue
            self.trainer.comm_info["iter_info"] += "{key}: {value:.4f} ".format(
                key=key, value=self.trainer.storage.history(key).val
            )
        lrs = self._optimizer_lrs(self.trainer)
        # GridProbeTrainer (dict of optimizers): skip per-probe LRs on console.
        if list(lrs.keys()) == [""]:
            self.trainer.comm_info["iter_info"] += "Lr: {lr:.5f}".format(lr=lrs[""])
        if self.curr_iter % self.log_interval == 0 and comm.is_main_process():
            self.trainer.logger.info(self.trainer.comm_info["iter_info"])
        self.trainer.comm_info["iter_info"] = ""  # reset iter info
        if self.trainer.writer is not None:
            log_step_grads = getattr(
                self.trainer.cfg, "log_grad_norm_every_step", False
            )
            log_lite = getattr(self.trainer.cfg, "grad_norm_lite", False)
            log_gn = getattr(self.trainer.cfg, "grad_norm", False)
            for name, lr in lrs.items():
                tag = "params/lr" if name == "" else f"params/lr/{name}"
                self.trainer.writer.add_scalar(tag, lr, self.curr_iter)
            for key in self.model_output_keys:
                if not self._include_in_train_batch(key, log_step_grads):
                    continue
                self.trainer.writer.add_scalar(
                    "train_batch/" + key,
                    self.trainer.storage.history(key).val,
                    self.curr_iter,
                )
            if self.trainer.cfg.enable_wandb:
                if log_step_grads or log_lite or log_gn:
                    wandb_payload = {"Iter": self.curr_iter}
                    step_keys = self._wandb_step_keys(
                        self.model_output_keys, log_step_grads, log_lite, log_gn
                    )
                    for key in step_keys:
                        wandb_payload[f"train_batch/{key}"] = (
                            self.trainer.storage.history(key).val
                        )
                    if len(wandb_payload) > 1:
                        wandb.log(wandb_payload)

    def after_epoch(self):
        # Epoch-level metrics (rank 0 only): train/loss and train/mIoU are both
        # computed from rank 0's batches; not aggregated across GPUs.
        # train/mIoU uses subsampled voxel labels (no inverse remap); val/mIoU uses
        # full-resolution labels after inverse remap (see SemSegEvaluator).
        data_cfg = self.trainer.cfg.data
        main_task = self._cfg_get(data_cfg, "main_task", None) or "segment"
        epoch_miou_main = self._epoch_miou_for_task(main_task)
        train_miou_by_task = {
            task_name: self._epoch_miou_for_task(task_name)
            for task_name in self._train_seg_stats
        }

        if self._is_grid_probe() and comm.is_main_process():
            epoch_step = self.trainer.epoch + 1
            epoch_key_set = getattr(self, "_epoch_scalar_key_set", set())
            for task_name, task_miou in train_miou_by_task.items():
                loss_key = f"loss/{task_name}"
                row = {
                    "epoch": epoch_step,
                    "task_name": task_name,
                    "loss": (
                        float(self.trainer.storage.history(loss_key).avg)
                        if loss_key in epoch_key_set
                        else None
                    ),
                    "mIoU": task_miou,
                }
                if self.write_cls_iou and task_name in self._train_seg_stats:
                    stats = self._train_seg_stats[task_name]
                    intersection = stats["intersection"].cpu().numpy()
                    union = stats["union"].cpu().numpy()
                    row["cls_iou"] = (intersection / (union + 1e-10)).tolist()
                self._grid_probe_train_history.append(row)

        epoch_info = "Train result: "
        epoch_keys = getattr(self, "_epoch_scalar_keys", None) or self.model_output_keys
        for key in epoch_keys:
            if self._skip_console_scalar(key):
                continue
            epoch_info += "{key}: {value:.4f} ".format(
                key=key, value=self.trainer.storage.history(key).avg
            )
        if epoch_miou_main is not None:
            epoch_info += "mIoU: {:.4f} ".format(epoch_miou_main)
        for task_name, task_miou in train_miou_by_task.items():
            if task_name != main_task and task_miou is not None:
                epoch_info += f"{task_name}_mIoU: {task_miou:.4f} "
        tc = self._cfg_get(data_cfg, "task_configs", None)
        self.trainer.logger.info(epoch_info)

        use_task_in_tag = isinstance(tc, dict) and len(tc) > 0
        epoch_step = self.trainer.epoch + 1
        wandb_dict = None

        if comm.is_main_process() and self.trainer.writer is not None:
            for key in epoch_keys:
                self.trainer.writer.add_scalar(
                    "train/" + key,
                    self.trainer.storage.history(key).avg,
                    self.trainer.epoch + 1,
                )
            if epoch_miou_main is not None:
                self.trainer.writer.add_scalar(
                    "train/mIoU", float(epoch_miou_main), self.trainer.epoch + 1
                )
            for task_name, task_miou in train_miou_by_task.items():
                if task_miou is not None:
                    self.trainer.writer.add_scalar(
                        metric_tag("train", "mIoU", task=task_name),
                        float(task_miou),
                        self.trainer.epoch + 1,
                    )

            if self.write_cls_iou:
                for tag, value in self._train_per_cls_iou_items(
                    data_cfg, tc, use_task_in_tag
                ):
                    self.trainer.writer.add_scalar(tag, value, epoch_step)

        if (
            comm.is_main_process()
            and self.trainer.cfg.enable_wandb
            and wandb.run is not None
        ):
            wandb_dict = {
                "Epoch": epoch_step,
                "Iter": self.curr_iter,
            }
            if self._is_grid_probe():
                # GridProbeTrainer: logging every probe would create
                # N x (loss + mIoU + lr + class IoUs) W&B metrics per epoch.
                # GridProbeWinnerSelector replays only the winner's train curve
                # after training; console and TensorBoard keep all probes.
                pass
            else:
                lrs = self._optimizer_lrs(self.trainer)
                for name, lr in lrs.items():
                    key = "params/lr" if name == "" else f"params/lr/{name}"
                    wandb_dict[key] = lr
                for key in epoch_keys:
                    wandb_dict[f"train/{key}"] = self.trainer.storage.history(key).avg
                if epoch_miou_main is not None:
                    wandb_dict["train/mIoU"] = float(epoch_miou_main)
                for task_name, task_miou in train_miou_by_task.items():
                    if task_miou is not None:
                        wandb_dict[metric_tag("train", "mIoU", task=task_name)] = float(
                            task_miou
                        )
                if self.write_cls_iou:
                    for tag, value in self._train_per_cls_iou_items(
                        data_cfg, tc, use_task_in_tag
                    ):
                        wandb_dict[tag] = value

        finalize_epoch_wall_timing(
            self.trainer,
            self._train_epoch_start,
            epoch_step,
            "train",
            wandb_dict=wandb_dict,
        )
        if wandb_dict is not None:
            # No explicit `step=epoch`: charts use the "Epoch" field as x-axis
            # (define_metric). After a resume the run's internal step can already
            # be past the epoch number, and W&B would silently drop the entry.
            # A new process resuming a run has its step bumped past the server
            # history by init_or_resume_wandb (called in Trainer.build_writer).
            wandb.log(wandb_dict)


@HOOKS.register_module()
class CheckpointSaver(HookBase):
    """Save ``model/model_last.pth`` after every trainer epoch, with everything a
    resume needs (model and EMA weights, optimizer, scheduler, AMP scaler, hook and
    loss-balancing states). It is copied to ``model_best.pth`` when the validation
    metric improves, and to ``epoch_N.pth`` every ``save_freq`` epochs.
    """

    def __init__(self, save_freq=None):
        self.save_freq = save_freq  # None or int, None indicate only save model last

    def after_epoch(self):
        if is_main_process():
            is_best = False
            if self.should_evaluate():
                current_metric_value = self.trainer.comm_info["current_metric_value"]
                current_metric_name = self.trainer.comm_info["current_metric_name"]
                if current_metric_value > self.trainer.best_metric_value:
                    self.trainer.best_metric_value = current_metric_value
                    is_best = True
                    self.trainer.logger.info(
                        "Best validation {} updated to: {:.4f}".format(
                            current_metric_name, current_metric_value
                        )
                    )
                self.trainer.logger.info(
                    "Currently Best {}: {:.4f}".format(
                        current_metric_name, self.trainer.best_metric_value
                    )
                )

            filename = os.path.join(
                self.trainer.cfg.save_path, "model", "model_last.pth"
            )
            self.trainer.logger.info("Saving checkpoint to: " + filename)
            # Per-hook running state (e.g. MultiTaskEvaluator's per-task best-so-far
            # trackers) not covered by trainer.best_metric_value; see
            # HookBase.state_dict.
            hook_states = {}
            for h in self.trainer.hooks:
                s = h.state_dict()
                if s:
                    hook_states[h.__class__.__name__] = s
            if isinstance(self.trainer.optimizer, dict):
                # GridProbeTrainer: one optimizer/scheduler per probe head.
                optimizer_state = {
                    name: o.state_dict() for name, o in self.trainer.optimizer.items()
                }
                scheduler_state = {
                    name: s.state_dict() for name, s in self.trainer.scheduler.items()
                }
            else:
                optimizer_state = self.trainer.optimizer.state_dict()
                scheduler_state = self.trainer.scheduler.state_dict()
            if self.trainer.cfg.enable_amp:
                if isinstance(self.trainer.scaler, dict):
                    # GridProbeTrainer: one GradScaler per probe head.
                    scaler_state = {
                        name: s.state_dict() for name, s in self.trainer.scaler.items()
                    }
                else:
                    scaler_state = self.trainer.scaler.state_dict()
            else:
                scaler_state = None
            torch.save(
                {
                    "epoch": self.trainer.epoch + 1,
                    "state_dict": self.trainer.model.state_dict(),
                    "ema_state_dict": (
                        self.trainer.ema.state_dict()
                        if getattr(self.trainer, "ema", None) is not None
                        else None
                    ),
                    "optimizer": optimizer_state,
                    "scheduler": scheduler_state,
                    "scaler": scaler_state,
                    "best_metric_value": self.trainer.best_metric_value,
                    "hook_states": hook_states,
                    "grad_norm_state": (
                        self.trainer._grad_norm_state.state_dict()
                        if getattr(self.trainer, "_grad_norm_state", None) is not None
                        else None
                    ),
                    "grad_norm_lite_state": (
                        self.trainer._grad_norm_lite_ema.state_dict()
                        if getattr(self.trainer, "_grad_norm_lite_ema", None)
                        is not None
                        else None
                    ),
                },
                filename + ".tmp",
            )
            os.replace(filename + ".tmp", filename)
            if is_best:
                shutil.copyfile(
                    filename,
                    os.path.join(self.trainer.cfg.save_path, "model", "model_best.pth"),
                )
            if self.save_freq and (self.trainer.epoch + 1) % self.save_freq == 0:
                shutil.copyfile(
                    filename,
                    os.path.join(
                        self.trainer.cfg.save_path,
                        "model",
                        f"epoch_{self.trainer.epoch + 1}.pth",
                    ),
                )
            from pointcept.utils.runtime_state import flush_runtime_segment

            flush_runtime_segment(self.trainer.cfg.save_path)
            if (
                getattr(self.trainer.cfg, "enable_wandb", False)
                and wandb.run is not None
            ):
                write_local_last_step(self.trainer.cfg.save_path, wandb.run.step)


@HOOKS.register_module()
class CheckpointLoader(HookBase):
    """Load ``cfg.weight`` before training (initial weights, or the checkpoint to
    resume from when ``cfg.resume``).

    Keys are matched with a ``module.`` prefix. The first occurrence of ``keywords``
    in each key is replaced by ``replacement`` (e.g. ``module.student.backbone`` ->
    ``module.backbone`` for a Sonata pretraining checkpoint), and keys containing any
    substring of ``exclude_keys`` (e.g. the multitask heads) are dropped. On resume,
    the epoch, best metric, optimizer, scheduler, AMP scaler, EMA, hook and
    loss-balancing states are restored as well.
    """

    def __init__(self, keywords="", replacement=None, strict=False, exclude_keys=None):
        self.keywords = keywords
        self.replacement = replacement if replacement is not None else keywords
        self.strict = strict
        self.exclude_keys = tuple(exclude_keys) if exclude_keys is not None else tuple()

    def before_train(self):
        self.trainer.logger.info("=> Loading checkpoint & weight ...")
        weight_path = self.trainer.cfg.weight
        if self.trainer.cfg.resume and not weight_path:
            raise RuntimeError(
                "resume=True but cfg.weight is empty; cannot restore a checkpoint."
            )
        if not weight_path:
            self.trainer.logger.info("No weight specified; training from scratch.")
            return
        if not os.path.isfile(weight_path):
            raise RuntimeError(f"=> No checkpoint found at '{weight_path}'")
        self.trainer.logger.info(f"Loading weight at: {weight_path}")
        checkpoint = torch.load(
            weight_path,
            map_location=lambda storage, loc: storage.cuda(),
            weights_only=False,
        )
        self.trainer.logger.info(
            f"Loading layer weights with keyword: {self.keywords}, "
            f"replace keyword with: {self.replacement}"
        )
        if self.exclude_keys:
            self.trainer.logger.info(
                f"Excluding checkpoint keys containing: {self.exclude_keys}"
            )
        weight = OrderedDict()
        for key, value in checkpoint["state_dict"].items():
            if not key.startswith("module."):
                key = "module." + key  # xxx.xxx -> module.xxx.xxx
            # Now all keys contain "module." no matter DDP or not.
            if self.exclude_keys and any(k in key for k in self.exclude_keys):
                continue
            if self.keywords in key:
                key = key.replace(self.keywords, self.replacement, 1)
            if comm.get_world_size() == 1:
                key = key[7:]  # module.xxx.xxx -> xxx.xxx
            weight[key] = value
        load_state_info = self.trainer.model.load_state_dict(weight, strict=self.strict)
        self.trainer.logger.info(f"Missing keys: {load_state_info[0]}")
        self._load_ema(checkpoint)
        if self.trainer.cfg.resume:
            self.trainer.logger.info(
                f"Resuming train at eval epoch: {checkpoint['epoch']}"
            )
            self.trainer.start_epoch = checkpoint["epoch"]
            self.trainer.best_metric_value = checkpoint["best_metric_value"]
            if isinstance(self.trainer.optimizer, dict):
                # GridProbeTrainer: one optimizer/scheduler per probe head.
                for name, o in self.trainer.optimizer.items():
                    o.load_state_dict(checkpoint["optimizer"][name])
                for name, s in self.trainer.scheduler.items():
                    s.load_state_dict(checkpoint["scheduler"][name])
            else:
                self.trainer.optimizer.load_state_dict(checkpoint["optimizer"])
                self.trainer.scheduler.load_state_dict(checkpoint["scheduler"])
            if self.trainer.cfg.enable_amp:
                ckpt_scaler = checkpoint["scaler"]
                if isinstance(self.trainer.scaler, dict):
                    # Per-probe GradScalers (GridProbeTrainer).
                    for name, sc in self.trainer.scaler.items():
                        sc.load_state_dict(ckpt_scaler[name])
                else:
                    self.trainer.scaler.load_state_dict(ckpt_scaler)

            # Restore per-hook running state (see HookBase.state_dict). This key
            # and the GradNorm ones below are optional in checkpoints.
            hook_states = checkpoint.get("hook_states", {})
            for h in self.trainer.hooks:
                state = hook_states.get(h.__class__.__name__)
                if state:
                    h.load_state_dict(state)
            # GradNorm learnable weights, optimizer state and initial losses L_g(0).
            grad_norm_state = checkpoint.get("grad_norm_state")
            if (
                grad_norm_state
                and getattr(self.trainer, "_grad_norm_state", None) is not None
            ):
                self.trainer._grad_norm_state.load_state_dict(grad_norm_state)
                self.trainer.logger.info("=> Restored GradNorm state from checkpoint")
            # GradNormLite EMA of last-layer gradient norms.
            grad_norm_lite_state = checkpoint.get("grad_norm_lite_state")
            if (
                grad_norm_lite_state
                and getattr(self.trainer, "_grad_norm_lite_ema", None) is not None
            ):
                self.trainer._grad_norm_lite_ema.load_state_dict(grad_norm_lite_state)
                self.trainer.logger.info("=> Restored GradNormLite EMA from checkpoint")

    def _load_ema(self, checkpoint):
        """cfg.use_ema: on resume, restore the EMA weights of the checkpoint; for an
        initial weight (or a checkpoint without EMA) start the EMA from the loaded model.
        """
        ema = getattr(self.trainer, "ema", None)
        if ema is None:
            return
        ema_state = (
            checkpoint.get("ema_state_dict") if self.trainer.cfg.resume else None
        )
        if ema_state is None:
            if self.trainer.cfg.resume:
                self.trainer.logger.warning(
                    "use_ema=True but the checkpoint has no ema_state_dict: "
                    "restarting the EMA from the resumed weights."
                )
            model = self.trainer.model
            model = model.module if hasattr(model, "module") else model
            ema.load_state_dict(model.state_dict(), strict=True)
            return
        state = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in ema_state.items()
        )
        ema.load_state_dict(state, strict=True)
        self.trainer.logger.info("=> Restored EMA weights from checkpoint")


@HOOKS.register_module()
class PreciseEvaluator(HookBase):
    """Run the configured tester (``cfg.test``) on ``model_best.pth`` after training
    (its EMA weights when ``cfg.use_ema``)."""

    def after_train(self):
        from pointcept.engines.test import TESTERS

        self.trainer.logger.info(
            ">>>>>>>>>>>>>>>> Start Precise Evaluation >>>>>>>>>>>>>>>>"
        )
        if getattr(self.trainer, "optimizer", None) is not None:
            del self.trainer.optimizer
            self.trainer.optimizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cfg = self.trainer.cfg
        test_cfg = dict(cfg=cfg, model=self.trainer.model, **cfg.test)
        tester = TESTERS.build(test_cfg)
        self.trainer.logger.info("=> Testing on model_best ...")
        best_path = os.path.join(self.trainer.cfg.save_path, "model", "model_best.pth")
        checkpoint = torch.load(best_path, weights_only=False)
        weight = OrderedDict()
        state_dict = checkpoint["state_dict"]
        if getattr(cfg, "use_ema", False):
            # Test the EMA weights, as selected by the validation (see Trainer.eval_model).
            state_dict = checkpoint["ema_state_dict"]
            self.trainer.logger.info("=> Testing the EMA weights of model_best")
        for key, value in state_dict.items():
            if not key.startswith("module."):
                key = "module." + key  # xxx.xxx -> module.xxx.xxx
            # Now all keys contain "module." no matter DDP or not.
            if comm.get_world_size() == 1:
                key = key[7:]  # module.xxx.xxx -> xxx.xxx
            weight[key] = value
        tester.model.load_state_dict(weight, strict=True)
        # test_metrics.json records cfg.weight; on a resumed run it is model_last.pth.
        cfg.weight = best_path
        tester.test()


@HOOKS.register_module()
class NetworkAPLSEvaluator(HookBase):
    """After training, score the road network task with APLS on the test split (see
    pointcept/evaluation/network/eval_apls.py), when ``cfg.network_apls_eval`` is set.

    Reads the ``{patch_id}_logits_network.npy`` rasters written by the test run of
    ``PreciseEvaluator``, so it must come after ``PreciseEvaluator`` in ``cfg.hooks``.
    """

    def after_train(self):
        t0 = time.time()
        payload = run_network_apls_eval_if_configured(
            self.trainer.cfg, self.trainer.logger
        )
        elapsed_s = time.time() - t0
        self.trainer.logger.info(f"Network APLS eval took {elapsed_s:.1f}s")

        current_epoch = self.trainer.epoch + 1
        tag = metric_tag("test", "network_apls_eval_time_s")
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar(tag, elapsed_s, current_epoch)
        if self.trainer.cfg.enable_wandb and is_main_process():
            wandb.log({"Epoch": current_epoch, tag: elapsed_s})

        if payload is None:
            return

        scalars = {}
        macro_apls = float(payload["macro_apls"])
        if math.isfinite(macro_apls):
            scalars[metric_tag("test", "APLS", task="network")] = macro_apls
        for ch_name, value in payload["per_channel"].items():
            value = float(value)
            if not math.isfinite(value):
                continue
            ch_slug = class_name_slug(ch_name)
            scalars[metric_tag("test", f"APLS/{ch_slug}", task="network")] = value

        # Unidirectional halves (already aggregated in the APLS payload).
        for direction, key in (
            ("gt_to_pred", "per_channel_gt_to_pred"),
            ("pred_to_gt", "per_channel_pred_to_gt"),
        ):
            per_ch = payload.get(key) or {}
            finite_vals = []
            for ch_name, value in per_ch.items():
                value = float(value)
                if not math.isfinite(value):
                    continue
                finite_vals.append(value)
                ch_slug = class_name_slug(ch_name)
                scalars[
                    metric_tag("test", f"APLS_{direction}/{ch_slug}", task="network")
                ] = value
            if finite_vals:
                scalars[metric_tag("test", f"APLS_{direction}", task="network")] = sum(
                    finite_vals
                ) / len(finite_vals)

        if self.trainer.writer is not None:
            for k, v in scalars.items():
                self.trainer.writer.add_scalar(k, v, current_epoch)
        if self.trainer.cfg.enable_wandb and scalars and is_main_process():
            wandb.log({"Epoch": current_epoch, **scalars})


@HOOKS.register_module()
class WeightDecaySchedular(HookBase):
    def __init__(
        self,
        base_value=0.04,
        final_value=0.2,
    ):
        self.base_value = base_value
        self.final_value = final_value
        self.scheduler = None

    def before_train(self):
        curr_step = self.trainer.start_epoch * len(self.trainer.train_loader)
        self.scheduler = CosineScheduler(
            base_value=self.base_value,
            final_value=self.final_value,
            total_iters=self.trainer.cfg.scheduler.total_steps,
        )
        self.scheduler.iter = curr_step

    def before_step(self):
        wd = self.scheduler.step()
        for param_group in self.trainer.optimizer.param_groups:
            param_group["weight_decay"] = wd
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("params/wd", wd, self.scheduler.iter)


@HOOKS.register_module()
class MetricsJsonWriter(HookBase):
    """Write the best validation metric to ``save_path/metrics.json`` after training.

    Only acts when ``evaluate=True`` (e.g. linear probes); read by PeriodicProbeHook
    (``probes/summary.csv``) and by scripts, without parsing logs. Adds
    ``best_val_mIoU`` when the metric is mIoU.
    """

    def __init__(self, filename="metrics.json"):
        self.filename = filename

    def after_train(self):
        if not is_main_process():
            return
        if not getattr(self.trainer.cfg, "evaluate", False):
            return

        metric_name = self.trainer.comm_info.get("current_metric_name", "mIoU")
        best_value = float(self.trainer.best_metric_value)
        payload = {
            "metric_name": str(metric_name),
            "best_metric_value": best_value,
            "epoch": int(self.trainer.epoch + 1),
        }
        if str(metric_name) == "mIoU":
            payload["best_val_mIoU"] = best_value

        out_path = os.path.join(self.trainer.cfg.save_path, self.filename)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp_path, out_path)
        self.trainer.logger.info("Wrote metrics to: %s", out_path)


@HOOKS.register_module()
class PeriodicProbeHook(HookBase):
    """Launch a probe of each periodic checkpoint in the background, without blocking
    training (e.g. a short linear probe of a self-supervised pretraining).

    After every ``save_freq``-th epoch, once ``CheckpointSaver`` has written
    ``model/epoch_N.pth`` (place this hook after it, with a ``save_freq`` multiple of
    the saver's), runs the shell command ``command`` formatted with:

    - ``{weight}``: path of ``epoch_N.pth``;
    - ``{epoch}``, ``{iter}``: trainer epoch N and the matching iteration count;
    - ``{probe_dir}``: ``save_path/probes/epoch_N``, where the probe should write its
      run (e.g. ``--options save_path={probe_dir}``);
    - ``{save_path}``: the training run directory.

    The command runs on the main process, from the working directory of the training,
    with its output in ``{probe_dir}/launch.log``. It decides where the probe runs: in
    a local process, or as a job submitted to a cluster scheduler. Launched checkpoints
    are recorded in ``save_path/probes/launched.json``, so a resumed run does not launch
    them again. ``save_path/probes/summary.csv`` gathers the ``metrics.json`` written by
    the finished probes (``MetricsJsonWriter``); at the end of training, the hook waits for
    the probes still running as local processes.

    Unset arguments are read from the config entries ``probe_command``,
    ``probe_save_freq`` (default 1) and ``iter_per_epoch`` (default: length of the train
    loader), so that they can be set from the command line
    (``--options probe_command="..."``). Without a command the hook does nothing.
    """

    def __init__(self, command=None, save_freq=None, iter_per_epoch=None):
        self.command = command
        self.save_freq = save_freq
        self.iter_per_epoch = iter_per_epoch
        self._processes = []

    def _probe_root(self):
        return os.path.join(self.trainer.cfg.save_path, "probes")

    def _launched(self):
        path = os.path.join(self._probe_root(), "launched.json")
        if not os.path.isfile(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_launched(self, launched):
        path = os.path.join(self._probe_root(), "launched.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(launched, f, indent=2, sort_keys=True)
        os.replace(path + ".tmp", path)

    def _write_summary(self):
        rows = []
        for name in sorted(os.listdir(self._probe_root())):
            path = os.path.join(self._probe_root(), name, "metrics.json")
            if name.startswith("epoch_") and os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                rows.append(
                    dict(
                        epoch=int(name[len("epoch_") :]),
                        metric_name=metrics.get("metric_name"),
                        best_metric_value=metrics.get("best_metric_value"),
                    )
                )
        if rows:
            rows.sort(key=lambda r: r["epoch"])
            path = os.path.join(self._probe_root(), "summary.csv")
            with open(path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def before_train(self):
        cfg = self.trainer.cfg
        if self.command is None:
            self.command = cfg.get("probe_command")
        if self.save_freq is None:
            self.save_freq = cfg.get("probe_save_freq") or 1
        if self.iter_per_epoch is None:
            self.iter_per_epoch = cfg.get("iter_per_epoch")

    def after_epoch(self):
        if not is_main_process() or self.command is None:
            return
        # Reap finished local probes.
        self._processes = [p for p in self._processes if p.poll() is None]
        os.makedirs(self._probe_root(), exist_ok=True)
        self._write_summary()

        epoch = self.trainer.epoch + 1
        if int(self.save_freq) <= 0 or epoch % int(self.save_freq) != 0:
            return
        name = f"epoch_{epoch}"
        weight = os.path.join(self.trainer.cfg.save_path, "model", f"{name}.pth")
        launched = self._launched()
        if name in launched:
            return
        if not os.path.isfile(weight):
            self.trainer.logger.warning(
                f"PeriodicProbeHook: {weight} not found (CheckpointSaver must run "
                "before this hook, with a save_freq dividing this one)."
            )
            return

        iter_per_epoch = self.iter_per_epoch or len(self.trainer.train_loader)
        probe_dir = os.path.join(self._probe_root(), name)
        os.makedirs(probe_dir, exist_ok=True)
        command = self.command.format(
            weight=os.path.abspath(weight),
            epoch=epoch,
            iter=epoch * iter_per_epoch,
            probe_dir=os.path.abspath(probe_dir),
            save_path=os.path.abspath(self.trainer.cfg.save_path),
        )
        env = os.environ.copy()
        # The W&B service of the training process must not leak into the probe.
        env.pop("WANDB_SERVICE", None)
        try:
            with open(os.path.join(probe_dir, "launch.log"), "w") as log:
                process = subprocess.Popen(
                    command,
                    shell=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
        except OSError as exc:
            self.trainer.logger.warning(
                f"PeriodicProbeHook: could not launch the probe of {name}: {exc}"
            )
            return
        self._processes.append(process)
        launched[name] = dict(command=command, weight=os.path.abspath(weight))
        self._write_launched(launched)
        self.trainer.logger.info(f"PeriodicProbeHook: launched {command}")

    def after_train(self):
        if not is_main_process() or self.command is None:
            return
        # Wait for the probes still running as local processes (a scheduler submission
        # returns at once), so that the summary includes the last checkpoints.
        running = [p for p in self._processes if p.poll() is None]
        if running:
            self.trainer.logger.info(
                f"PeriodicProbeHook: waiting for {len(running)} probe(s) to finish"
            )
        for process in running:
            process.wait()
        self._write_summary()
