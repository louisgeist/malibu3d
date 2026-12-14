"""Run the road-network APLS evaluation from a config (``cfg.network_apls_eval``).

Called by ``tools/test.py`` and by the ``NetworkAPLSEvaluator`` hook
(``pointcept/engines/hooks/misc.py``). The evaluation itself is
``pointcept/evaluation/network/eval_apls.py``.
"""

from pathlib import Path

from pointcept.utils.comm import is_main_process

# APLS metric parameters fixed by ``APLS_PROTOCOL`` in ``apls_metric.py``. A config must
# not set them; they are listed only to reject such configs with an explicit message.
_REMOVED_APLS_KEYS = (
    "apls_densify",
    "apls_snap_to_edge",
    "apls_symmetric",
    "apls_min_path_length_m",
    "apls_max_nodes_exact",
)


def validate_network_apls_eval_cfg(cfg):
    """Fail at config-parse time if ``cfg.network_apls_eval`` sets a fixed APLS parameter."""
    opts = cfg.get("network_apls_eval", None)
    if not opts:
        return
    stale = [k for k in _REMOVED_APLS_KEYS if k in opts]
    if stale:
        raise ValueError(
            f"network_apls_eval: {stale} can no longer be set. The APLS metric parameters "
            "are fixed (see APLS_PROTOCOL in pointcept/evaluation/network/"
            "apls_metric.py); remove these keys from the config. Only the mask->graph "
            "parameters (threshold, morphology, merge, ...) remain configurable."
        )


def run_network_apls_eval_if_configured(cfg, logger):
    """Score network APLS after a test pass if ``cfg.network_apls_eval`` is set.

    ``cfg.network_apls_eval`` is a dict of keyword arguments for ``eval_apls.run``
    (plus optional ``network_graphs_root`` and ``out_dir``); no-op when absent, and on
    non-main ranks. Reads the ``{patch_id}_logits_network.npy`` files that
    ``MultiTaskTester`` wrote to ``cfg.save_path/result``, stitches them per ROI and scores
    APLS. Returns the metrics dict, or None. Never raises: failures are logged, so this
    post-processing step cannot fail the caller's test run.
    """
    opts = cfg.get("network_apls_eval", None)
    if not opts:
        return None
    if not is_main_process():
        return None

    task_configs = cfg.get("data", {}).get("task_configs", None)
    if task_configs and "network" not in task_configs:
        logger.warning(
            "cfg.network_apls_eval is set but 'network' is not in cfg.data.task_configs "
            "-- skipping APLS eval."
        )
        return None

    opts = dict(opts)
    # None: GT graphs sit in each ROI directory (Hugging Face layout of the dataset).
    network_graphs_root = opts.pop("network_graphs_root", None)

    from pointcept.evaluation.network import eval_apls

    save_path = Path(cfg.save_path) / "result"
    out_dir = Path(opts.pop("out_dir", save_path))
    try:
        return eval_apls.run(
            Path(cfg.data_root),
            save_path,
            Path(network_graphs_root) if network_graphs_root else None,
            Path(cfg.csv_manifest),
            out_dir,
            **opts,
        )
    except Exception:
        logger.exception("Network APLS eval failed -- continuing.")
        return None
