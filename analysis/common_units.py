"""Score in common units (mmol/g) whatever voi_bench version is imported.

Older versions of voi_bench.metrics.score_log report values in each task's own units, so the units_mg_per_g
invariance variants would weigh 44x in sums of regret and VOI. The current version converts inside score_log (and
marks the record with "unit_scale"); for records without that mark this module converts."""
CO2_MG_PER_MMOL = 44.01
UNIT_SCALE = {"mmol/g": 1.0, "mg/g": 1.0 / CO2_MG_PER_MMOL}
VALUE_FIELDS = ("measure_regret", "stop_regret", "choice_regret", "regret", "failure_regret", "available_voi",
                "margin", "expected_value")


def scale(task):
    return UNIT_SCALE[task.units]


def to_mmol(rec, task):
    """Convert a score_log record to mmol/g in place (no-op if score_log already did) and return it."""
    if "unit_scale" in rec:
        return rec
    f = scale(task)
    if f != 1.0:
        for key in VALUE_FIELDS:
            if rec.get(key) is not None:
                rec[key] *= f
    rec["unit_scale"] = f
    return rec
