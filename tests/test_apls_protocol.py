"""APLS is a fixed protocol: its constants, the absence of tuning knobs (API, CLI, configs), the rejection of
configs that try to set one, and behavioural invariants that follow from the protocol values.

Run with: PYTHONPATH=. pytest tests/test_apls_protocol.py
"""

from __future__ import annotations

import inspect
import re
import unittest
from pathlib import Path

import numpy as np

from pointcept.evaluation.network import apls_metric as apls
from pointcept.evaluation.network import eval_apls
from pointcept.utils.network_apls import validate_network_apls_eval_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]

_REMOVED_KEYS = (
    "apls_densify",
    "apls_snap_to_edge",
    "apls_symmetric",
    "apls_min_path_length_m",
    "apls_max_nodes_exact",
)


def _line_graph(y: float, length_m: float = 100.0) -> apls.AplsGraph:
    return apls.AplsGraph(
        node_xy=np.array([[0.0, y], [length_m, y]], dtype=np.float64),
        edges=np.array([[0, 1]], dtype=np.int64),
        edge_length_m=np.array([length_m], dtype=np.float64),
    )


def _score(gt, pred) -> apls.AplsResult:
    return apls.apls_symmetric_score(gt, pred, roi="r", network_type="ROADS")


class TestProtocolConstants(unittest.TestCase):
    def test_values(self):
        self.assertEqual(apls.APLS_DENSIFY_M, 50.0)
        self.assertEqual(apls.APLS_SNAP_TO_EDGE_M, 4.0)
        self.assertEqual(apls.APLS_MIN_PATH_LENGTH_M, 5.0)
        self.assertEqual(
            apls.APLS_PROTOCOL,
            {
                "version": apls.APLS_PROTOCOL_VERSION,
                "densify_m": 50.0,
                "snap_to_edge_m": 4.0,
                "min_path_length_m": 5.0,
                "bidirectional": True,
                "aggregation": "harmonic_mean",
            },
        )


class TestPublicApiHasNoKnobs(unittest.TestCase):
    def test_public_signatures(self):
        for fn in (apls.apls_symmetric_score, apls.apls_pair_diagnostics):
            params = set(inspect.signature(fn).parameters)
            self.assertEqual(params, {"gt", "pred", "roi", "network_type"}, fn.__name__)

    def test_eval_entrypoint_has_no_apls_params(self):
        params = set(inspect.signature(eval_apls.run).parameters)
        self.assertFalse(params & set(_REMOVED_KEYS), params & set(_REMOVED_KEYS))
        parser_opts = {
            o for a in eval_apls.build_argparser()._actions for o in a.option_strings
        }
        for key in _REMOVED_KEYS:
            self.assertNotIn(f"--{key}", parser_opts)
        self.assertNotIn("--no_apls_symmetric", parser_opts)

    def test_no_repo_config_sets_fixed_keys(self):
        pattern = re.compile(r"^\s*(%s)\s*=" % "|".join(_REMOVED_KEYS), re.MULTILINE)
        offenders = [
            str(p.relative_to(REPO_ROOT))
            for p in (REPO_ROOT / "configs").rglob("*.py")
            if pattern.search(p.read_text())
        ]
        self.assertEqual(offenders, [])


class TestPredictionDefaultsMatchConfigs(unittest.TestCase):
    """eval_apls.run() defaults == the mask->graph recipe of the paper.

    The MALiBU3D configs only set ``network_apls_eval = dict(split="test")`` and rely on
    these defaults, so changing one changes the APLS reported by every config.
    """

    PAPER_RECIPE = dict(
        threshold=0.2,
        overlap_combine="nanmean",
        connectivity=8,
        rdp_epsilon_m=2.0,
        endpoint_fix_enabled=False,
        endpoint_fix_stage="pre_rdp",
        merge_hop_threshold=2.5,
        radius_fix_radius_m=5,
        remove_small_objects_enabled=False,
        remove_small_objects_min_size_px=8,
        skeletonize_enabled=True,
        open_iterations=0,
        close_iterations=5,
        morph_connectivity=8,
        min_component_nodes=5,
    )

    def test_defaults_equal_paper_recipe(self):
        defaults = {
            k: v.default for k, v in inspect.signature(eval_apls.run).parameters.items()
        }
        for key, value in self.PAPER_RECIPE.items():
            self.assertEqual(defaults[key], value, key)

    def test_configs_do_not_override_recipe(self):
        from pointcept.utils.config import Config

        for path in sorted((REPO_ROOT / "configs/malibu3d").rglob("*.py")):
            cfg = Config.fromfile(str(path))
            opts = cfg.get("network_apls_eval", None)
            if opts:
                self.assertEqual(dict(opts), {"split": "test"}, str(path))


class TestConfigValidation(unittest.TestCase):
    def test_accepts_clean_and_absent(self):
        validate_network_apls_eval_cfg({})
        validate_network_apls_eval_cfg({"network_apls_eval": dict(threshold=0.2)})

    def test_rejects_each_removed_key(self):
        for key in _REMOVED_KEYS:
            with self.assertRaises(ValueError, msg=key):
                validate_network_apls_eval_cfg({"network_apls_eval": {key: 1}})


class TestProtocolBehaviour(unittest.TestCase):
    def test_identical_graphs_score_one(self):
        res = _score(_line_graph(0.0), _line_graph(0.0))
        self.assertAlmostEqual(res.score, 1.0, places=6)
        self.assertAlmostEqual(res.score_gt_to_pred, 1.0, places=6)
        self.assertAlmostEqual(res.score_pred_to_gt, 1.0, places=6)

    def test_offset_within_snap_radius_is_forgiven(self):
        self.assertGreater(_score(_line_graph(0.0), _line_graph(2.0)).score, 0.99)

    def test_offset_beyond_snap_radius_scores_zero(self):
        self.assertEqual(_score(_line_graph(0.0), _line_graph(10.0)).score, 0.0)

    def test_min_path_length_filters_short_pairs(self):
        # 4 m < 5 m: the only GT pair is ignored; 6 m >= 5 m: it is scored.
        self.assertEqual(_score(_line_graph(0.0, 4.0), _line_graph(0.0, 4.0)).denom, 0)
        self.assertGreater(
            _score(_line_graph(0.0, 6.0), _line_graph(0.0, 6.0)).denom, 0
        )

    def test_score_is_harmonic_mean_of_both_directions(self):
        # Pred covers only the first half of GT: pred->GT is perfect, GT->pred is not.
        gt = _line_graph(0.0, 100.0)
        pred = _line_graph(0.0, 50.0)
        res = _score(gt, pred)
        self.assertLess(res.score_gt_to_pred, res.score_pred_to_gt)
        a, b = res.score_gt_to_pred, res.score_pred_to_gt
        self.assertAlmostEqual(res.score, 2 * a * b / (a + b), places=9)

    def test_empty_graph_conventions(self):
        empty = apls.AplsGraph(
            node_xy=np.empty((0, 2)),
            edges=np.empty((0, 2), dtype=np.int64),
            edge_length_m=np.empty((0,)),
        )
        both = _score(empty, empty)
        self.assertEqual(
            (both.score, both.denom), (1.0, 0)
        )  # nothing to score: zero weight
        missed = _score(_line_graph(0.0), empty)  # GT routes, empty prediction
        self.assertEqual(missed.score, 0.0)
        self.assertGreater(missed.denom, 0)  # weighted by the GT pairs, not dropped
        self.assertEqual(_score(empty, _line_graph(0.0)).score, 0.0)

    def test_empty_prediction_roi_lowers_dataset_average(self):
        empty = apls.AplsGraph(
            node_xy=np.empty((0, 2)),
            edges=np.empty((0, 2), dtype=np.int64),
            edge_length_m=np.empty((0,)),
        )
        good = _score(_line_graph(0.0, 1000.0), _line_graph(0.0, 1000.0))
        missed = _score(_line_graph(0.0, 1000.0), empty)
        self.assertEqual(good.denom, missed.denom)
        only_good = apls.aggregate_dataset_apls([good, good])["per_channel"]["ROADS"]
        with_missed = apls.aggregate_dataset_apls([good, good, missed])["per_channel"][
            "ROADS"
        ]
        self.assertAlmostEqual(only_good, 1.0, places=9)
        self.assertAlmostEqual(with_missed, 2.0 / 3.0, places=9)

    def test_diagnostics_match_gt_to_pred_direction(self):
        gt, pred = _line_graph(0.0, 100.0), _line_graph(1.0, 60.0)
        diag = apls.apls_pair_diagnostics(gt, pred, roi="r", network_type="ROADS")
        sym = _score(gt, pred)
        self.assertIsNotNone(diag)
        self.assertAlmostEqual(diag.score, sym.score_gt_to_pred, places=9)


if __name__ == "__main__":
    unittest.main()
