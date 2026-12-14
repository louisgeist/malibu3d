"""
Default training/testing logic

modified from detectron2(https://github.com/facebookresearch/detectron2)

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import os
import sys
import argparse
import multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel


import pointcept.utils.comm as comm
from pointcept.utils.env import get_random_seed, set_seed
from pointcept.utils.config import Config, ConfigDict, DictAction
from pointcept.utils.network_apls import validate_network_apls_eval_cfg


def create_ddp_model(model, **kwargs):
    """
    Create a DistributedDataParallel model if there are >1 processes.
    Args:
        model: a torch.nn.Module
        kwargs: other arguments of :module:`torch.nn.parallel.DistributedDataParallel`.
    """
    if comm.get_world_size() == 1:
        return model
    if "device_ids" not in kwargs:
        kwargs["device_ids"] = [comm.get_local_rank()]
        if "output_device" not in kwargs:
            kwargs["output_device"] = [comm.get_local_rank()]
    return DistributedDataParallel(model, **kwargs)


def worker_init_fn(worker_id, num_workers, rank, seed):
    """Worker init func for dataloader.

    The seed of each worker equals to num_worker * rank + worker_id + user_seed

    Args:
        worker_id (int): Worker id.
        num_workers (int): Number of workers.
        rank (int): The rank of current process.
        seed (int): The random seed to use.
    """

    worker_seed = None if seed is None else num_workers * rank + worker_id + seed
    set_seed(worker_seed)


def default_argument_parser(epilog=None):
    parser = argparse.ArgumentParser(
        epilog=epilog or f"""
    Examples:
    Run on single machine:
        $ {sys.argv[0]} --num-gpus 8 --config-file configs/malibu3d/<config>.py
    Change some config options:
        $ {sys.argv[0]} --config-file configs/malibu3d/<config>.py --options weight=<ckpt.pth> save_path=<dir>
    Run on multiple machines:
        (machine0)$ {sys.argv[0]} --machine-rank 0 --num-machines 2 --dist-url <URL> [--other-flags]
        (machine1)$ {sys.argv[0]} --machine-rank 1 --num-machines 2 --dist-url <URL> [--other-flags]
    """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config-file", default="", metavar="FILE", help="path to config file"
    )
    parser.add_argument(
        "--num-gpus", type=int, default=1, help="number of gpus *per machine*"
    )
    parser.add_argument(
        "--num-machines", type=int, default=1, help="total number of machines"
    )
    parser.add_argument(
        "--machine-rank",
        type=int,
        default=0,
        help="the rank of this machine (unique per machine)",
    )
    parser.add_argument(
        "--dist-url",
        default="auto",
        help="initialization URL for pytorch distributed backend. See "
        "https://pytorch.org/docs/stable/distributed.html for details.",
    )
    parser.add_argument(
        "--options", nargs="+", action=DictAction, help="custom options"
    )
    return parser


def default_config_parser(file_path, options):
    """Load a config file, apply ``--options`` overrides and resolve the training schedule.

    Two mutually exclusive schedule modes:

    Classic mode (``total_iters is None``):
        - 1 dataset epoch = 1 full pass over the dataset.
        - ``data.train.loop = epoch // eval_epoch``; one trainer epoch = ``loop`` passes,
          followed by a validation.
        - ``eval_every`` / ``iter_per_epoch`` / ``num_epochs`` are set to ``None``.

    Iter-limited mode (``total_iters`` set):
        - 1 trainer epoch = ``iter_per_epoch`` (default 1000) random batch steps.
        - ``total_iters`` is the total number of batch steps and must be divisible by
          ``iter_per_epoch``; ``num_epochs = total_iters // iter_per_epoch``.
        - ``data.train.loop`` is 1 unless explicitly > 1; ``epoch`` / ``eval_epoch`` are unused.
        - Validation runs every ``eval_every`` (default 5) epochs and after the last one.
        - The LR scheduler spans ``total_iters // gradient_accumulation_steps`` steps.

    Also rejects configs enabling both ``grad_norm`` and ``grad_norm_lite``, validates the
    network APLS settings, and dumps the resolved config to ``save_path/config.py``
    (except on resume).
    """
    # config name protocol: dataset_name/model_name-exp_name
    if os.path.isfile(file_path):
        cfg = Config.fromfile(file_path)
    else:
        sep = file_path.find("-")
        cfg = Config.fromfile(os.path.join(file_path[:sep], file_path[sep + 1 :]))

    if options is not None:
        cfg.merge_from_dict(options)

    if cfg.seed is None:
        cfg.seed = get_random_seed()

    if getattr(cfg, "grad_norm", False) and getattr(cfg, "grad_norm_lite", False):
        raise ValueError(
            "grad_norm (real GradNorm) and grad_norm_lite are mutually "
            "exclusive multitask loss-balancing schemes; enable at most one."
        )

    validate_network_apls_eval_cfg(cfg)

    if "data" not in cfg:
        cfg.data = ConfigDict()
    elif not isinstance(cfg.data, ConfigDict):
        cfg.data = ConfigDict(cfg.data)
    if "train" not in cfg.data:
        cfg.data.train = ConfigDict()
    elif not isinstance(cfg.data.train, ConfigDict):
        cfg.data.train = ConfigDict(cfg.data.train)

    total_iters = getattr(cfg, "total_iters", None)
    if total_iters is not None:  # iter-limited mode
        if total_iters <= 0:
            raise ValueError("total_iters must be > 0")

        # eval_every (number of train epochs between validations)
        if getattr(cfg, "eval_every", None) is None:
            cfg.eval_every = 5
        if cfg.eval_every <= 0:
            raise ValueError("eval_every must be > 0 when total_iters is set")

        if getattr(cfg, "iter_per_epoch", None) is None:
            cfg.iter_per_epoch = 1000
        if cfg.iter_per_epoch <= 0:
            raise ValueError("iter_per_epoch must be > 0 when total_iters is set")
        if total_iters % cfg.iter_per_epoch != 0:
            raise ValueError(
                f"total_iters ({total_iters}) must be divisible by iter_per_epoch "
                f"({cfg.iter_per_epoch})"
            )
        cfg.num_epochs = total_iters // cfg.iter_per_epoch

        # The epoch length is iter_per_epoch, so loop defaults to 1. An explicit
        # loop > 1 is kept (e.g. to overfit a single tile repeated in the dataset).
        if getattr(cfg.data.train, "loop", 1) <= 1:
            cfg.data.train.loop = 1
    else:  # classic mode
        cfg.iter_per_epoch = None
        cfg.eval_every = None
        cfg.num_epochs = None
        cfg.data.train.loop = cfg.epoch // cfg.eval_epoch

    os.makedirs(os.path.join(cfg.save_path, "model"), exist_ok=True)
    if not cfg.resume:
        cfg.dump(os.path.join(cfg.save_path, "config.py"))
    return cfg


def default_setup(cfg):
    # scalar by world size
    world_size = comm.get_world_size()
    cfg.num_worker = cfg.num_worker if cfg.num_worker is not None else mp.cpu_count()
    cfg.num_worker_per_gpu = cfg.num_worker // world_size
    assert cfg.batch_size % world_size == 0
    assert cfg.batch_size_val is None or cfg.batch_size_val % world_size == 0
    assert cfg.batch_size_test is None or cfg.batch_size_test % world_size == 0
    cfg.batch_size_per_gpu = cfg.batch_size // world_size
    cfg.batch_size_val_per_gpu = (
        cfg.batch_size_val // world_size if cfg.batch_size_val is not None else 1
    )
    cfg.batch_size_test_per_gpu = (
        cfg.batch_size_test // world_size if cfg.batch_size_test is not None else 1
    )
    # classic mode only: eval_epoch must divide epoch (loop = epoch // eval_epoch)
    if getattr(cfg, "total_iters", None) is None:
        assert cfg.epoch % cfg.eval_epoch == 0
    # settle random seed
    rank = comm.get_rank()
    seed = None if cfg.seed is None else cfg.seed + rank * cfg.num_worker_per_gpu
    set_seed(seed)
    return cfg
