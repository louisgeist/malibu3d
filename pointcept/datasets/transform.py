"""
3D point cloud augmentation

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com), Yujia Zhang (yujia.zhang.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import copy
import random
import numbers
import numpy as np
import torch
from collections.abc import Sequence, Mapping
from pointcept.utils.registry import Registry

TRANSFORMS = Registry("transforms")


DEFAULT_INDEX_VALID_KEYS = [
    "coord",
    "color",
    "normal",
    "color_mask",
    "normal_mask",
    "superpoint",
    "strength",
    "strength_mask",
    "segment",
    "instance",
    "elevation",
]


def index_operator(data_dict, index, duplicate=False):
    # index selection operator for keys in "index_valid_keys"
    # custom these keys by "Update" transform in config
    if "index_valid_keys" not in data_dict:
        data_dict["index_valid_keys"] = list(DEFAULT_INDEX_VALID_KEYS)
    if not duplicate:
        for key in data_dict["index_valid_keys"]:
            if key in data_dict:
                data_dict[key] = data_dict[key][index]
        return data_dict
    else:
        data_dict_ = dict()
        for key in data_dict.keys():
            if key in data_dict["index_valid_keys"]:
                data_dict_[key] = data_dict[key][index]
            elif key == "index_valid_keys":
                data_dict_[key] = copy.copy(data_dict[key])
            else:
                data_dict_[key] = data_dict[key]
        return data_dict_


@TRANSFORMS.register_module()
class Collect(object):
    def __init__(
        self,
        keys,
        offset_keys_dict=None,
        optional_keys=None,
        feat_scales=None,
        key_scales=None,
        **kwargs,
    ):
        """
        e.g. Collect(keys=[coord], feat_keys=[coord, color])

        - optional_keys: collected only when present (e.g. "inverse").
        - feat_scales: per-key multipliers applied when building feat only, not to keys.
        - key_scales: per-key multipliers applied to the entries of keys.

        For color/normal/strength in feat_keys, an existing ``<key>_mask`` is collected
        too, with ``<key>_feat_start/_end`` giving that modality's columns in ``feat``.
        Prefixed feats (e.g. ``global_feat_keys=(global_coord, global_color)`` of the Sonata
        views) do the same with ``global_color_mask`` and ``global_color_feat_start/_end``.
        ``origin_offset`` is added when any ``origin_*`` key is present.
        """
        if offset_keys_dict is None:
            offset_keys_dict = dict(offset="coord")
        self.keys = keys
        self.offset_keys = offset_keys_dict
        self.optional_keys = optional_keys or ()
        self.feat_scales = feat_scales or {}
        self.key_scales = key_scales or {}
        self.kwargs = kwargs

    def __call__(self, data_dict):
        data = dict()
        mask_keys = {
            "color": "color_mask",
            "normal": "normal_mask",
            "strength": "strength_mask",
        }  # Remark: coord can also be used as features, but are never masked.
        if isinstance(self.keys, str):
            self.keys = [self.keys]
        for key in self.keys:
            v = data_dict[key]
            if key in self.key_scales:
                v = v.float() * self.key_scales[key]
            data[key] = v
        for key in self.optional_keys:
            if key in data_dict:
                data[key] = data_dict[key]
        for key, value in self.offset_keys.items():
            data[key] = torch.tensor([data_dict[value].shape[0]])
        if "origin_offset" not in data:
            origin_key = None
            keys_to_scan = list(self.keys) + list(self.optional_keys)
            for key in keys_to_scan:
                if (
                    isinstance(key, str)
                    and key.startswith("origin_")
                    and key in data_dict
                ):
                    origin_key = key
                    break
            if origin_key is None:
                for key in data_dict:
                    if key.startswith("origin_"):
                        origin_key = key
                        break
            if origin_key is not None:
                data["origin_offset"] = torch.tensor([data_dict[origin_key].shape[0]])
        for name, keys in self.kwargs.items():
            name = name.replace("_keys", "")
            assert isinstance(keys, Sequence)
            # Allow for tensors to be of shape (N,) and (N, D)
            tensors = []
            feat_offset = 0
            # "feat" or a view feat such as "global_feat": its keys share the prefix.
            prefix = name[: -len("feat")] if name.endswith("feat") else None
            for key in keys:
                t = data_dict[key].float()
                if key in self.feat_scales:
                    t = t * self.feat_scales[key]
                if t.dim() == 1:
                    t = t.unsqueeze(1)
                tensors.append(t)
                base_key = (
                    key[len(prefix) :]
                    if prefix is not None and key.startswith(prefix)
                    else None
                )
                if base_key in mask_keys:
                    mask_key = prefix + mask_keys[base_key]
                    if mask_key in data_dict:
                        mask = data_dict[mask_key]
                        if isinstance(mask, np.ndarray):
                            mask = torch.from_numpy(mask)
                        data[mask_key] = mask.bool()
                        # Store per-modality slice bounds so models can replace
                        # only masked parts of feat without changing in_channels.
                        data[f"{key}_feat_start"] = feat_offset
                        data[f"{key}_feat_end"] = feat_offset + t.shape[1]
                feat_offset += t.shape[1]
            data[name] = torch.cat(tensors, dim=1)

        return data


@TRANSFORMS.register_module()
class Copy(object):
    def __init__(self, keys_dict=None):
        if keys_dict is None:
            keys_dict = dict(coord="origin_coord", segment="origin_segment")
        self.keys_dict = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            if isinstance(data_dict[key], np.ndarray):
                data_dict[value] = data_dict[key].copy()
            elif isinstance(data_dict[key], torch.Tensor):
                data_dict[value] = data_dict[key].clone().detach()
            else:
                data_dict[value] = copy.deepcopy(data_dict[key])
        return data_dict


@TRANSFORMS.register_module()
class Update(object):
    def __init__(self, keys_dict=None):
        if keys_dict is None:
            keys_dict = dict()
        self.keys_dict = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            data_dict[key] = value
        return data_dict


@TRANSFORMS.register_module()
class RemapSegment(object):
    """In-place ``segment`` label remap via a small id->id dict (e.g. merge one raw class
    into another), applied to whatever ``segment`` already holds.
    IDs not present in ``mapping`` pass through unchanged.
    """

    def __init__(self, mapping):
        if not mapping:
            raise ValueError("mapping must be a non-empty dict of raw_id -> new_id")
        self.mapping = {int(k): int(v) for k, v in mapping.items()}

    def __call__(self, data_dict):
        segment = data_dict["segment"]
        # Masks are taken on the original labels, so chained/swapped mappings
        # (e.g. {0: 1, 1: 0}) don't cascade through earlier writes.
        masks = [(segment == raw_id, new_id) for raw_id, new_id in self.mapping.items()]
        for mask, new_id in masks:
            segment[mask] = new_id
        data_dict["segment"] = segment
        return data_dict


@TRANSFORMS.register_module()
class DropSegmentClass(object):
    """Physically remove points whose ``segment`` label is in ``labels`` (all
    ``index_valid_keys`` arrays are masked consistently via ``index_operator``) --
    as opposed to ``ignore_index``, which keeps the points in the cloud but excludes
    them from loss/metrics. Use this when downstream geometry (neighbor context fed to
    the network) must not include the dropped points, e.g. reproducing a benchmark's
    "outliers physically removed" test protocol.
    """

    def __init__(self, labels):
        if not labels:
            raise ValueError(
                "labels must be a non-empty sequence of segment ids to drop"
            )
        self.labels = tuple(int(label) for label in labels)

    def __call__(self, data_dict):
        segment = data_dict["segment"]
        keep = ~np.isin(segment, self.labels)
        if not np.all(keep):
            data_dict = index_operator(data_dict, np.where(keep)[0])
        return data_dict


@TRANSFORMS.register_module()
class ToTensor(object):
    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, str):
            # note that str is also a kind of sequence, judgement should before sequence
            return data
        elif isinstance(data, int):
            return torch.LongTensor([data])
        elif isinstance(data, float):
            return torch.FloatTensor([data])
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, bool):
            return torch.from_numpy(data)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.integer):
            return torch.from_numpy(data).long()
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            return torch.from_numpy(data).float()
        elif isinstance(data, Mapping):
            result = {sub_key: self(item) for sub_key, item in data.items()}
            return result
        elif isinstance(data, Sequence):
            result = [self(item) for item in data]
            return result
        else:
            raise TypeError(f"type {type(data)} cannot be converted to tensor.")


@TRANSFORMS.register_module()
class NormalizeColor(object):
    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            data_dict["color"] = data_dict["color"] / 255
        return data_dict


@TRANSFORMS.register_module()
class CenterShift(object):
    def __init__(self, apply_z=True):
        self.apply_z = apply_z

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            x_min, y_min, z_min = data_dict["coord"].min(axis=0)
            x_max, y_max, _ = data_dict["coord"].max(axis=0)
            if self.apply_z:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, z_min]
            else:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, 0]
            data_dict["coord"] -= shift
        return data_dict


@TRANSFORMS.register_module()
class ExtractAbsXY(object):
    """Save absolute Lambert-93 XY (``abs_xy``) before augmentations move the points.

    Computed in **float64** as ``coord.astype(f64) + coord_translation`` (MALiBU3D
    stores ``coord_translation`` as float64 and local ``coord`` as float32). Do **not**
    cast the translation to float32: that loses ~0.5-1 m at Lambert Y and breaks 1 m
    raster cell binning.

    Consumed by ``NetworkRasterToPointLabels``. Appends ``abs_xy`` to
    ``index_valid_keys`` so GridSample (including test voxelize) subsets it with the points.
    """

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            abs_xy = data_dict["coord"][:, :2].astype(np.float64, copy=True)
            if "coord_translation" in data_dict:
                transl = np.asarray(data_dict["coord_translation"], dtype=np.float64)
                abs_xy = abs_xy + transl[:2]
            data_dict["abs_xy"] = abs_xy
            # Ensure GridSample (train or test voxelize) subsets abs_xy with points.
            if "index_valid_keys" not in data_dict:
                data_dict["index_valid_keys"] = list(DEFAULT_INDEX_VALID_KEYS)
            if "abs_xy" not in data_dict["index_valid_keys"]:
                data_dict["index_valid_keys"] = list(data_dict["index_valid_keys"])
                data_dict["index_valid_keys"].append("abs_xy")
        return data_dict


@TRANSFORMS.register_module()
class NetworkRasterToPointLabels(object):
    """Look up a binary pixel-semantic raster at each point; emit integer cell indices.

    Converts ``data_dict[target_key]`` from ``(r, H, W)`` to point-wise ``(N, r)``
    (``ignore_index`` outside the raster) so Mix3D carries the labels with the points.
    Also writes:

    - ``{target_key}_cell`` ``(N, 2)`` int64: absolute Lambert cells ``(iy, ix)``
      from ``floor(abs_xy / pixel_m)`` (pooling keys that stay valid after Mix3D)
    - ``{target_key}_pix`` ``(N, 2)`` int64: ``(iy, ix)`` relative to the GT grid,
      for dense test scatter
    - ``{target_key}_height`` / ``_width`` when ``keep_grid_meta``

    Binning uses the float64 ``abs_xy`` (from ``ExtractAbsXY``) and the float64
    ``{target_key}_origin_x`` / ``_origin_y`` / ``_pixel_m`` set by MALiBU3DDataset.
    Use one instance per pixel task (``target_key="network"`` / ``"forest_2d"``); their
    keys do not collide and their order does not matter.

    Run after GridSample / SphereCrop and before ToTensor / Collect.
    """

    def __init__(self, target_key="network", ignore_index=2, keep_grid_meta=True):
        self.target_key = str(target_key)
        self.ignore_index = int(ignore_index)
        self.keep_grid_meta = bool(keep_grid_meta)

    def __call__(self, data_dict):
        key = self.target_key
        if key not in data_dict or "abs_xy" not in data_dict:
            return data_dict
        raster = np.asarray(data_dict[key])
        if raster.ndim != 3:
            # Already point-wise (N, r) — leave unchanged.
            return data_dict

        abs_xy = np.asarray(data_dict["abs_xy"], dtype=np.float64)
        n = int(abs_xy.shape[0])
        if "coord" in data_dict and int(data_dict["coord"].shape[0]) != n:
            raise ValueError(
                f"abs_xy length {n} != coord length {data_dict['coord'].shape[0]}; "
                "ensure abs_xy is in index_valid_keys before GridSample "
                "(ExtractAbsXY registers it automatically)."
            )
        r, height, width = (
            int(raster.shape[0]),
            int(raster.shape[1]),
            int(raster.shape[2]),
        )

        origin_x = float(
            np.asarray(data_dict.get(f"{key}_origin_x", 0.0), dtype=np.float64).reshape(
                -1
            )[0]
        )
        origin_y = float(
            np.asarray(data_dict.get(f"{key}_origin_y", 0.0), dtype=np.float64).reshape(
                -1
            )[0]
        )
        pixel_m = float(
            np.asarray(data_dict.get(f"{key}_pixel_m", 1.0), dtype=np.float64).reshape(
                -1
            )[0]
        )
        step = max(pixel_m, 1e-6)

        ix_rel = np.floor((abs_xy[:, 0] - origin_x) / step).astype(np.int64)
        iy_rel = np.floor((abs_xy[:, 1] - origin_y) / step).astype(np.int64)
        ix_abs = np.floor(abs_xy[:, 0] / step).astype(np.int64)
        iy_abs = np.floor(abs_xy[:, 1] / step).astype(np.int64)
        in_grid = (ix_rel >= 0) & (iy_rel >= 0) & (ix_rel < width) & (iy_rel < height)

        labels = np.full((n, r), self.ignore_index, dtype=np.int64)
        if in_grid.any():
            labels[in_grid] = raster[:, iy_rel[in_grid], ix_rel[in_grid]].T.astype(
                np.int64
            )

        data_dict[key] = labels
        # (iy, ix) convention matches dense scatter dense[:, iy, ix].
        data_dict[f"{key}_cell"] = np.stack([iy_abs, ix_abs], axis=1)
        data_dict[f"{key}_pix"] = np.stack([iy_rel, ix_rel], axis=1)
        if self.keep_grid_meta:
            data_dict[f"{key}_height"] = np.asarray([height], dtype=np.int64)
            data_dict[f"{key}_width"] = np.asarray([width], dtype=np.int64)

        # abs_xy is kept in data_dict: another instance of this transform (other
        # pixel task) may still need it, and Collect drops it anyway. It only leaves
        # index_valid_keys, while the now point-wise outputs join it.

        if "index_valid_keys" in data_dict:
            keys = [k for k in data_dict["index_valid_keys"] if k != "abs_xy"]
            for k in (key, f"{key}_cell", f"{key}_pix"):
                if k not in keys:
                    keys.append(k)
            data_dict["index_valid_keys"] = keys
        return data_dict


@TRANSFORMS.register_module()
class Z_MinShift(object):
    """Shift ``coord`` so that the lowest point has z = 0."""

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            z_min = data_dict["coord"][:, 2].min()
            data_dict["coord"][:, 2] -= z_min
        return data_dict


@TRANSFORMS.register_module()
class Z_RandomOffset(object):
    """Add one random z offset ~ N(0, std) to the whole cloud."""

    def __init__(self, std=0.1):
        self.std = std

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            z_offset = np.random.normal(0, self.std)
            data_dict["coord"][:, 2] += z_offset
        return data_dict


@TRANSFORMS.register_module()
class RandomDropout(object):
    def __init__(self, dropout_ratio=0.2, dropout_application_ratio=0.5):
        """
        With probability dropout_application_ratio, randomly drop dropout_ratio of the points.
        """
        self.dropout_ratio = dropout_ratio
        self.dropout_application_ratio = dropout_application_ratio

    def __call__(self, data_dict):
        if random.random() < self.dropout_application_ratio:
            n = len(data_dict["coord"])
            idx = np.random.choice(n, int(n * (1 - self.dropout_ratio)), replace=False)
            if "sampled_index" in data_dict:
                # Sparsely labeled scenes (sampled_index): keep every labeled point.
                idx = np.unique(np.append(idx, data_dict["sampled_index"]))
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx])[0]
            data_dict = index_operator(data_dict, idx)
        return data_dict


@TRANSFORMS.register_module()
class RandomRotate(object):
    def __init__(
        self,
        angle=None,
        center=None,
        axis="z",
        always_apply=False,
        p=0.5,
    ):
        self.angle = [-1, 1] if angle is None else angle
        self.axis = axis
        self.always_apply = always_apply
        self.p = p if not self.always_apply else 1
        self.center = center

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.uniform(self.angle[0], self.angle[1]) * np.pi
        rot_cos, rot_sin = np.cos(angle), np.sin(angle)
        if self.axis == "x":
            rot_t = np.array([[1, 0, 0], [0, rot_cos, -rot_sin], [0, rot_sin, rot_cos]])
        elif self.axis == "y":
            rot_t = np.array([[rot_cos, 0, rot_sin], [0, 1, 0], [-rot_sin, 0, rot_cos]])
        elif self.axis == "z":
            rot_t = np.array([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]])
        else:
            raise NotImplementedError
        if "coord" in data_dict.keys():
            if self.center is None:
                x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            else:
                center = self.center
            data_dict["coord"] -= center
            data_dict["coord"] = np.dot(data_dict["coord"], np.transpose(rot_t))
            data_dict["coord"] += center
        if "normal" in data_dict.keys():
            data_dict["normal"] = np.dot(data_dict["normal"], np.transpose(rot_t))
        return data_dict


@TRANSFORMS.register_module()
class RandomRotateTargetAngle(object):
    def __init__(
        self, angle=(1 / 2, 1, 3 / 2), center=None, axis="z", always_apply=False, p=0.75
    ):
        self.angle = angle
        self.axis = axis
        self.always_apply = always_apply
        self.p = p if not self.always_apply else 1
        self.center = center

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.choice(self.angle) * np.pi
        rot_cos, rot_sin = np.cos(angle), np.sin(angle)
        if self.axis == "x":
            rot_t = np.array([[1, 0, 0], [0, rot_cos, -rot_sin], [0, rot_sin, rot_cos]])
        elif self.axis == "y":
            rot_t = np.array([[rot_cos, 0, rot_sin], [0, 1, 0], [-rot_sin, 0, rot_cos]])
        elif self.axis == "z":
            rot_t = np.array([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]])
        else:
            raise NotImplementedError
        if "coord" in data_dict.keys():
            if self.center is None:
                x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            else:
                center = self.center
            data_dict["coord"] -= center
            data_dict["coord"] = np.dot(data_dict["coord"], np.transpose(rot_t))
            data_dict["coord"] += center
        if "normal" in data_dict.keys():
            data_dict["normal"] = np.dot(data_dict["normal"], np.transpose(rot_t))
        return data_dict


@TRANSFORMS.register_module()
class FixedScaleCoord(object):
    """Deterministic uniform scale of ``coord`` (e.g. to match a backbone pre-trained at another scale)."""

    def __init__(self, scale=1.0):
        self.scale = float(scale)

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            data_dict["coord"] = data_dict["coord"] * self.scale
        return data_dict


@TRANSFORMS.register_module()
class RandomScale(object):
    def __init__(self, scale=None, anisotropic=False):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.anisotropic = anisotropic

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            scale = np.random.uniform(
                self.scale[0], self.scale[1], 3 if self.anisotropic else 1
            )
            data_dict["coord"] *= scale
            if "elevation" in data_dict.keys():
                z_scale = scale[2] if self.anisotropic else scale
                data_dict["elevation"] = data_dict["elevation"] * z_scale
        return data_dict


@TRANSFORMS.register_module()
class RandomFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data_dict):
        if np.random.rand() < self.p:
            if "coord" in data_dict.keys():
                data_dict["coord"][:, 0] = -data_dict["coord"][:, 0]
            if "normal" in data_dict.keys():
                data_dict["normal"][:, 0] = -data_dict["normal"][:, 0]
        if np.random.rand() < self.p:
            if "coord" in data_dict.keys():
                data_dict["coord"][:, 1] = -data_dict["coord"][:, 1]
            if "normal" in data_dict.keys():
                data_dict["normal"][:, 1] = -data_dict["normal"][:, 1]
        return data_dict


@TRANSFORMS.register_module()
class RandomJitter(object):
    def __init__(self, sigma=0.01, clip=0.05):
        assert clip > 0
        self.sigma = sigma
        self.clip = clip

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            jitter = np.clip(
                self.sigma * np.random.randn(data_dict["coord"].shape[0], 3),
                -self.clip,
                self.clip,
            )
            data_dict["coord"] += jitter
            # Approx: assume locally flat DTM so height-above-ground shifts by Δz only.
            if "elevation" in data_dict.keys():
                data_dict["elevation"] = data_dict["elevation"] + jitter[:, 2]
        return data_dict


@TRANSFORMS.register_module()
class ChromaticAutoContrast(object):
    def __init__(self, p=0.2, blend_factor=None):
        self.p = p
        self.blend_factor = blend_factor

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            lo = np.min(data_dict["color"], 0, keepdims=True)
            hi = np.max(data_dict["color"], 0, keepdims=True)
            diff = hi - lo
            if not np.any(diff > 0):
                return data_dict
            scale = np.divide(
                255,
                diff,
                out=np.ones_like(diff, dtype=data_dict["color"].dtype),
                where=diff > 0,
            )
            contrast_feat = (data_dict["color"][:, :3] - lo) * scale
            blend_factor = (
                np.random.rand() if self.blend_factor is None else self.blend_factor
            )
            data_dict["color"][:, :3] = (1 - blend_factor) * data_dict["color"][
                :, :3
            ] + blend_factor * contrast_feat
        return data_dict


@TRANSFORMS.register_module()
class ChromaticTranslation(object):
    def __init__(self, p=0.95, ratio=0.05):
        self.p = p
        self.ratio = ratio

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            tr = (np.random.rand(1, 3) - 0.5) * 255 * 2 * self.ratio
            data_dict["color"][:, :3] = np.clip(tr + data_dict["color"][:, :3], 0, 255)
        return data_dict


@TRANSFORMS.register_module()
class ChromaticJitter(object):
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            noise = np.random.randn(data_dict["color"].shape[0], 3)
            noise *= self.std * 255
            data_dict["color"][:, :3] = np.clip(
                noise + data_dict["color"][:, :3], 0, 255
            )
        return data_dict


def _rgb_to_grayscale(color):
    """(N, 3+) color -> (N, 1) luma (ITU-R 601-2 weights), same dtype."""
    r, g, b = color[..., 0], color[..., 1], color[..., 2]
    gray = (0.2989 * r + 0.587 * g + 0.114 * b).astype(color.dtype)
    return np.expand_dims(gray, axis=-1)


@TRANSFORMS.register_module()
class RandomColorJitter(object):
    """
    Random Color Jitter for 3D point cloud (refer torchvision)
    """

    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0, p=0.95):
        self.brightness = self._check_input(brightness, "brightness")
        self.contrast = self._check_input(contrast, "contrast")
        self.saturation = self._check_input(saturation, "saturation")
        self.hue = self._check_input(
            hue, "hue", center=0, bound=(-0.5, 0.5), clip_first_on_zero=False
        )
        self.p = p

    @staticmethod
    def _check_input(
        value, name, center=1, bound=(0, float("inf")), clip_first_on_zero=True
    ):
        if isinstance(value, numbers.Number):
            if value < 0:
                raise ValueError(
                    "If {} is a single number, it must be non negative.".format(name)
                )
            value = [center - float(value), center + float(value)]
            if clip_first_on_zero:
                value[0] = max(value[0], 0.0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            if not bound[0] <= value[0] <= value[1] <= bound[1]:
                raise ValueError("{} values should be between {}".format(name, bound))
        else:
            raise TypeError(
                "{} should be a single number or a list/tuple with length 2.".format(
                    name
                )
            )

        # if value is 0 or (1., 1.) for brightness/contrast/saturation
        # or (0., 0.) for hue, do nothing
        if value[0] == value[1] == center:
            value = None
        return value

    @staticmethod
    def blend(color1, color2, ratio):
        ratio = float(ratio)
        bound = 255.0
        return (
            (ratio * color1 + (1.0 - ratio) * color2)
            .clip(0, bound)
            .astype(color1.dtype)
        )

    @staticmethod
    def rgb2hsv(rgb):
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb, axis=-1)
        minc = np.min(rgb, axis=-1)
        eqc = maxc == minc
        cr = maxc - minc
        s = cr / (np.ones_like(maxc) * eqc + maxc * (1 - eqc))
        cr_divisor = np.ones_like(maxc) * eqc + cr * (1 - eqc)
        rc = (maxc - r) / cr_divisor
        gc = (maxc - g) / cr_divisor
        bc = (maxc - b) / cr_divisor

        hr = (maxc == r) * (bc - gc)
        hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
        hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
        h = hr + hg + hb
        h = (h / 6.0 + 1.0) % 1.0
        return np.stack((h, s, maxc), axis=-1)

    @staticmethod
    def hsv2rgb(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = np.floor(h * 6.0)
        f = (h * 6.0) - i
        i = i.astype(np.int32)

        p = np.clip((v * (1.0 - s)), 0.0, 1.0)
        q = np.clip((v * (1.0 - s * f)), 0.0, 1.0)
        t = np.clip((v * (1.0 - s * (1.0 - f))), 0.0, 1.0)
        i = i % 6
        mask = np.expand_dims(i, axis=-1) == np.arange(6)

        a1 = np.stack((v, q, p, p, t, v), axis=-1)
        a2 = np.stack((t, v, v, q, p, p), axis=-1)
        a3 = np.stack((p, p, t, v, v, q), axis=-1)
        a4 = np.stack((a1, a2, a3), axis=-1)

        return np.einsum("...na, ...nab -> ...nb", mask.astype(hsv.dtype), a4)

    def adjust_brightness(self, color, brightness_factor):
        if brightness_factor < 0:
            raise ValueError(
                "brightness_factor ({}) is not non-negative.".format(brightness_factor)
            )

        return self.blend(color, np.zeros_like(color), brightness_factor)

    def adjust_contrast(self, color, contrast_factor):
        if contrast_factor < 0:
            raise ValueError(
                "contrast_factor ({}) is not non-negative.".format(contrast_factor)
            )
        mean = np.mean(_rgb_to_grayscale(color))
        return self.blend(color, mean, contrast_factor)

    def adjust_saturation(self, color, saturation_factor):
        if saturation_factor < 0:
            raise ValueError(
                "saturation_factor ({}) is not non-negative.".format(saturation_factor)
            )
        gray = _rgb_to_grayscale(color)
        return self.blend(color, gray, saturation_factor)

    def adjust_hue(self, color, hue_factor):
        if not (-0.5 <= hue_factor <= 0.5):
            raise ValueError(
                "hue_factor ({}) is not in [-0.5, 0.5].".format(hue_factor)
            )
        orig_dtype = color.dtype
        hsv = self.rgb2hsv(color / 255.0)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        h = (h + hue_factor) % 1.0
        hsv = np.stack((h, s, v), axis=-1)
        color_hue_adj = (self.hsv2rgb(hsv) * 255.0).astype(orig_dtype)
        return color_hue_adj

    @staticmethod
    def get_params(brightness, contrast, saturation, hue):
        fn_idx = torch.randperm(4)
        b = (
            None
            if brightness is None
            else np.random.uniform(brightness[0], brightness[1])
        )
        c = None if contrast is None else np.random.uniform(contrast[0], contrast[1])
        s = (
            None
            if saturation is None
            else np.random.uniform(saturation[0], saturation[1])
        )
        h = None if hue is None else np.random.uniform(hue[0], hue[1])
        return fn_idx, b, c, s, h

    def __call__(self, data_dict):
        (
            fn_idx,
            brightness_factor,
            contrast_factor,
            saturation_factor,
            hue_factor,
        ) = self.get_params(self.brightness, self.contrast, self.saturation, self.hue)

        for fn_id in fn_idx:
            if (
                fn_id == 0
                and brightness_factor is not None
                and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_brightness(
                    data_dict["color"], brightness_factor
                )
            elif (
                fn_id == 1 and contrast_factor is not None and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_contrast(
                    data_dict["color"], contrast_factor
                )
            elif (
                fn_id == 2
                and saturation_factor is not None
                and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_saturation(
                    data_dict["color"], saturation_factor
                )
            elif fn_id == 3 and hue_factor is not None and np.random.rand() < self.p:
                data_dict["color"] = self.adjust_hue(data_dict["color"], hue_factor)
        return data_dict


@TRANSFORMS.register_module()
class FillMissingFeat(object):
    """Create ``feat_key`` as an ``(N, feat_dim)`` constant array when the scene lacks it.

    Also sets ``{feat_key}_mask`` to all True, so models with a learned mask value
    (Collect's ``<key>_mask``) treat the whole modality as missing. Used to feed
    datasets without RGB (e.g. DALES) to backbones that expect color.
    """

    def __init__(
        self,
        feat_key,
        feat_dim,
        fill_value=0.0,
    ):
        self.feat_key = feat_key
        self.feat_dim = int(feat_dim)
        self.fill_value = float(fill_value)
        self.mask_key = f"{feat_key}_mask"

    def __call__(self, data_dict):
        n = data_dict["coord"].shape[0]

        if self.feat_key not in data_dict:
            data_dict[self.feat_key] = np.full(
                (n, self.feat_dim), self.fill_value, dtype=np.float32
            )
            data_dict[self.mask_key] = np.ones(n, dtype=bool)
            return data_dict

        return data_dict


@TRANSFORMS.register_module()
class RandomDropStrength(object):
    """With probability ``drop_application_ratio``, zero ``drop_ratio`` of the intensities.

    With ``keep_mask=True``, dropped points are flagged in ``strength_mask`` (OR-ed
    with any existing mask) so the model can tell them from a true zero.
    """

    def __init__(
        self,
        drop_ratio=0.2,
        drop_application_ratio=0.5,
        keep_mask=False,
    ):
        self.drop_ratio = drop_ratio
        self.drop_application_ratio = drop_application_ratio
        self.keep_mask = keep_mask
        self.drop_value = 0.0

    def __call__(self, data_dict):
        if "strength" in data_dict.keys():
            n = len(data_dict["strength"])
            if self.keep_mask and "strength_mask" in data_dict:
                drop_mask = data_dict["strength_mask"].astype(bool, copy=True)
            else:
                drop_mask = np.zeros(n, dtype=bool)
            if random.random() < self.drop_application_ratio:
                num_to_drop = int(n * self.drop_ratio)
                idx = np.random.choice(n, num_to_drop, replace=False)
                drop_mask[idx] = True
                data_dict["strength"][idx] = self.drop_value
            if self.keep_mask:
                data_dict["strength_mask"] = drop_mask
        return data_dict


@TRANSFORMS.register_module()
class RandomDropColor(object):
    def __init__(
        self,
        drop_ratio=0.2,
        drop_application_ratio=0.5,
        keep_mask=False,
    ):
        """
        With probability drop_application_ratio, zero drop_ratio of the colors.
        With keep_mask=True, dropped points are flagged in color_mask (OR-ed with any
        existing mask).
        """
        self.drop_ratio = drop_ratio
        self.drop_application_ratio = drop_application_ratio
        self.keep_mask = keep_mask
        self.drop_value = 0.0

    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            n = len(data_dict["color"])
            if self.keep_mask and "color_mask" in data_dict:
                drop_mask = data_dict["color_mask"].astype(bool, copy=True)
            else:
                drop_mask = np.zeros(n, dtype=bool)
            if random.random() < self.drop_application_ratio:
                idx = np.random.choice(n, int(n * self.drop_ratio), replace=False)
                drop_mask[idx] = True
                data_dict["color"][idx] = self.drop_value
            if self.keep_mask:
                data_dict["color_mask"] = drop_mask
        return data_dict


@TRANSFORMS.register_module()
class GridSample(object):
    def __init__(
        self,
        grid_size=0.05,
        hash_type="fnv",
        mode="train",
        return_inverse=False,
        return_grid_coord=False,
        return_min_coord=False,
        test_single_fragment=False,
    ):
        # test_single_fragment (test mode only): one fragment with one point per voxel
        # instead of count.max() fragments; ``inverse`` (point -> voxel) is always
        # returned so that the tester can broadcast the voxel predictions to all points.
        assert hash_type == "fnv", "only the FNV-1a voxel hash is supported"
        assert mode in ["train", "test"]
        self.grid_size = grid_size
        self.hash = self.fnv_hash_vec
        self.mode = mode
        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.test_single_fragment = test_single_fragment

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        if data_dict["coord"].shape[0] == 0:
            scene_name = data_dict.get("name", "<unknown>")
            scene_split = data_dict.get("split", "<unknown>")
            raise ValueError(
                "Empty point cloud before GridSample "
                f"(scene={scene_name}, split={scene_split})."
            )
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        min_coord = min_coord * np.array(self.grid_size)
        key = self.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        if self.mode == "train":  # train mode
            idx_select = (
                np.cumsum(np.insert(count, 0, 0)[0:-1])
                + np.random.randint(0, count.max(), count.size) % count
            )
            idx_unique = idx_sort[idx_select]
            data_dict = index_operator(data_dict, idx_unique)
            if self.return_inverse:
                data_dict["inverse"] = np.zeros_like(inverse)
                data_dict["inverse"][idx_sort] = inverse
            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]
                if "grid_coord" not in data_dict["index_valid_keys"]:
                    data_dict["index_valid_keys"] = list(data_dict["index_valid_keys"])
                    data_dict["index_valid_keys"].append("grid_coord")
            if self.return_min_coord:
                data_dict["min_coord"] = min_coord.reshape([1, 3])
            return data_dict

        else:  # test mode
            num_fragments = 1 if self.test_single_fragment else count.max()
            data_part_list = []
            starts = np.cumsum(np.insert(count, 0, 0)[0:-1])
            for i in range(num_fragments):
                idx_select = starts + i % count
                idx_part = idx_sort[idx_select]
                data_part = index_operator(data_dict, idx_part, duplicate=True)
                data_part["index"] = idx_part
                if self.return_inverse or self.test_single_fragment:
                    data_part["inverse"] = np.zeros_like(inverse)
                    data_part["inverse"][idx_sort] = inverse
                if self.return_grid_coord:
                    data_part["grid_coord"] = grid_coord[idx_part]
                    if "grid_coord" not in data_part["index_valid_keys"]:
                        data_part["index_valid_keys"] = list(
                            data_part["index_valid_keys"]
                        )
                        data_part["index_valid_keys"].append("grid_coord")
                if self.return_min_coord:
                    data_part["min_coord"] = min_coord.reshape([1, 3])
                data_part_list.append(data_part)
            return data_part_list

    @staticmethod
    def fnv_hash_vec(arr):
        """
        FNV64-1A
        """
        assert arr.ndim == 2
        # Floor first for negative coordinates
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(
            arr.shape[0], dtype=np.uint64
        )
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr


@TRANSFORMS.register_module()
class SphereCrop(object):
    """Keep the point_max points nearest to a random point of the scene."""

    def __init__(self, point_max=80000, mode="random"):
        assert mode == "random"
        self.point_max = point_max

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        if data_dict["coord"].shape[0] > self.point_max:
            center = data_dict["coord"][np.random.randint(data_dict["coord"].shape[0])]
            idx_crop = np.argsort(np.sum(np.square(data_dict["coord"] - center), 1))[
                : self.point_max
            ]
            data_dict = index_operator(data_dict, idx_crop)
        return data_dict


@TRANSFORMS.register_module()
class ShufflePoint(object):
    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        shuffle_index = np.arange(data_dict["coord"].shape[0])
        np.random.shuffle(shuffle_index)
        data_dict = index_operator(data_dict, shuffle_index)
        return data_dict


@TRANSFORMS.register_module()
class MultiViewGenerator(object):
    """Sonata global/local view sampling (point-only: no image correspondences)."""

    def __init__(
        self,
        global_view_num=2,
        global_view_scale=(0.4, 1.0),
        local_view_num=4,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=None,
        global_transform=None,
        local_transform=None,
        max_size=65536,
        center_height_scale=(0, 1),
        view_keys=("coord", "origin_coord", "color", "normal"),
        static_view_keys=("name",),
    ):
        self.global_view_num = global_view_num
        self.global_view_scale = global_view_scale
        self.local_view_num = local_view_num
        self.local_view_scale = local_view_scale
        self.global_shared_transform = Compose(global_shared_transform)
        self.global_transform = Compose(global_transform)
        self.local_transform = Compose(local_transform)
        self.max_size = max_size
        self.center_height_scale = center_height_scale
        self.view_keys = view_keys
        self.static_view_keys = static_view_keys
        assert "coord" in view_keys

    def get_view(self, point, center, scale):
        coord = point["coord"]
        max_size = min(self.max_size, coord.shape[0])
        size = 0
        for _ in range(10):
            size = int(np.random.uniform(*scale) * max_size)
            if size > 0:
                break
        if size == 0:
            size = max(10, scale[-1] * max_size)
        assert size > 0
        index = np.argsort(np.sum(np.square(coord - center), axis=-1))[:size]
        view = dict(index=index)
        for key in point.keys():
            if key in self.view_keys:
                view[key] = point[key][index]
            if key in self.static_view_keys:
                view[key] = point[key]
        if "index_valid_keys" in point.keys():
            # inherit index_valid_keys from point
            view["index_valid_keys"] = point["index_valid_keys"]
        return view

    def __call__(self, data_dict):
        coord = data_dict["coord"]
        point = self.global_shared_transform(copy.deepcopy(data_dict))
        z_min = coord[:, 2].min()
        z_max = coord[:, 2].max()
        z_min_ = z_min + (z_max - z_min) * self.center_height_scale[0]
        z_max_ = z_min + (z_max - z_min) * self.center_height_scale[1]
        center_mask = np.logical_and(coord[:, 2] >= z_min_, coord[:, 2] <= z_max_)
        major_center = coord[np.random.choice(np.where(center_mask)[0])]
        major_view = self.get_view(point, major_center, self.global_view_scale)
        major_coord = major_view["coord"]

        # get global views: restrict the center of left global view within the major global view
        global_views = [
            self.get_view(
                point=point,
                center=major_coord[np.random.randint(major_coord.shape[0])],
                scale=self.global_view_scale,
            )
            for _ in range(self.global_view_num - 1)
        ]

        global_views = [major_view] + global_views

        # get local views: restrict the center of local view within the major global view
        cover_mask = np.zeros_like(major_view["index"], dtype=bool)
        local_views = []
        for i in range(self.local_view_num):
            if sum(~cover_mask) == 0:
                # reset cover mask if all points are sampled
                cover_mask[:] = False
            local_view = self.get_view(
                point=data_dict,
                center=major_coord[np.random.choice(np.where(~cover_mask)[0])],
                scale=self.local_view_scale,
            )
            local_views.append(local_view)
            cover_mask[np.isin(major_view["index"], local_view["index"])] = True

        # augmentation and concat
        view_dict = {}
        for global_view in global_views:
            global_view.pop("index")
            global_view = self.global_transform(global_view)
            for key in self.view_keys:
                if f"global_{key}" in view_dict.keys():
                    view_dict[f"global_{key}"].append(global_view[key])
                else:
                    view_dict[f"global_{key}"] = [global_view[key]]
        view_dict["global_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["global_coord"]]
        )
        for local_view in local_views:
            local_view.pop("index")
            local_view = self.local_transform(local_view)
            for key in self.view_keys:
                if f"local_{key}" in view_dict.keys():
                    view_dict[f"local_{key}"].append(local_view[key])
                else:
                    view_dict[f"local_{key}"] = [local_view[key]]
        view_dict["local_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["local_coord"]]
        )

        for key in view_dict.keys():
            if "offset" not in key:
                if key in self.static_view_keys:
                    view_dict[key] = view_dict[key]
                else:
                    view_dict[key] = np.concatenate(view_dict[key], axis=0)
        data_dict.update(view_dict)
        return data_dict


class Compose(object):
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else []
        self.transforms = []
        for t_cfg in self.cfg:
            self.transforms.append(TRANSFORMS.build(t_cfg))

    def __call__(self, data_dict):
        for t in self.transforms:
            data_dict = t(data_dict)
        return data_dict
