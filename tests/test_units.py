"""Regret and VOI are scored in mmol/g, so a units_mg_per_g variant scores like its original
(up to the 0.1 mg/g rounding of the variant's values)."""
import math

from voi_bench.baselines import run_policy
from voi_bench.metrics import CO2_MG_PER_MMOL, score_log
from voi_bench.schema import load_tasks


def _pairs():
    tasks = load_tasks("data/dev.jsonl.gz")
    by_group = {}
    for t in tasks:
        by_group.setdefault(t.group_id, []).append(t)
    for group in by_group.values():
        mg = [t for t in group if t.units == "mg/g"]
        mmol = [t for t in group if t.units == "mmol/g" and t.meta.get("variant") in (None, "original")]
        if mg and mmol:
            yield mmol[0], mg[0]


def test_mg_variant_scores_like_original():
    pairs = list(_pairs())
    assert pairs, "dev should contain units_mg_per_g invariance variants"
    for a, b in pairs:
        assert math.isclose(a.oracle["v_opt"] * CO2_MG_PER_MMOL, b.oracle["v_opt"], rel_tol=2e-3)
        for policy in ("random", "voi_myopic", "oracle"):
            ra, rb = score_log(a, run_policy(a, policy)), score_log(b, run_policy(b, policy))
            assert rb["unit_scale"] == 1 / CO2_MG_PER_MMOL and ra["unit_scale"] == 1.0
            assert math.isclose(ra["available_voi"], rb["available_voi"], rel_tol=2e-3, abs_tol=5e-3)
