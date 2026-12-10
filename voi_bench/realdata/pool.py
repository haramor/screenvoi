"""Pool of REAL isotherm sources for the iso_real family.

For each real material we collect every independent source of its CO2 uptake at 298 K:
  - sim: our GCMC simulations (data/real/gcmc_classical.json; later also the ML potential)
  - exp: published isotherms from NIST ISODB, dual-site-Langmuir fitted (data/real/nist_co2_298K.json)
and store each source's uptake at the benchmark's flue-gas conditions (150 mbar, 1 bar).

Cleaning rules (each one is stated so it can be defended or changed):
  1. Duplicates: ISODB often lists the same isotherm several times; sources whose values agree at
     every condition after rounding to the benchmark grid are merged (they are not distinct
     hypotheses).
  2. Gross outliers: an experimental isotherm whose 1 bar uptake is below 10% of the material's
     median experimental value is dropped (an order-of-magnitude deficit points to a mislabelled
     entry or a collapsed sample, not to the ordinary lab-to-lab variation we want to keep;
     e.g. one SIFSIX-3-Ni entry at 0.05 mmol/g vs ~2.4 for the others).
  3. Conditions: only 150 mbar and 1 bar. Classical-GCMC uptakes at 0.4 mbar are <= 0.03 mmol/g
     (below the 0.05 mmol/g grid) and most experimental 0.4 mbar values are extrapolations of
     the fit below the lowest measured pressure, so a DAC target would rest on numbers we cannot
     defend.
  4. Absolute (GCMC) vs excess (experiment) adsorption: at <= 1 bar the difference is the bulk
     gas in the pores, ~0.04 mmol/L x ~0.5-1 cm3/g pore volume = 0.02-0.04 mmol/g, below the grid,
     so no correction is applied.

Usage:  python -m voi_bench.realdata.pool   (writes data/real/iso_real_pool.json)
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

CONDITIONS = ["150 mbar", "1 bar"]
GCMC_KEY = {"150 mbar": "0.15", "1 bar": "1.0"}
GRID = 0.05
OUTLIER_FRACTION = 0.1

METHOD_LABEL = {
    "uff_nocharge": "GCMC simulation with a generic force field (UFF), framework charges neglected",
    "uff_ddec": "GCMC simulation with a generic force field (UFF) plus DDEC partial charges",
}
METHOD_REF = {
    "uff_nocharge": "this work: RASPA3 GCMC, UFF framework + TraPPE CO2, no framework charges",
    "uff_ddec": "this work: RASPA3 GCMC, UFF framework + TraPPE CO2, DDEC charges (CoRE 2014 DDEC for "
                "HKUST-1; PACMAN-predicted DDEC6 for the others)",
}


def on_grid(x: float) -> float:
    return round(round(x / GRID) * GRID, 2)


def build_pool(nist: dict, gcmc: dict) -> dict:
    mats, excluded = {}, []
    names = sorted(set(nist["materials"]) | set(gcmc))
    for m in names:
        sources = []
        for meth, d in sorted((gcmc.get(m) or {}).items()):
            g = d.get("gcmc") or {}
            if not all(GCMC_KEY[c] in g for c in CONDITIONS):
                excluded.append({"material": m, "source": meth, "reason": "missing GCMC pressures"})
                continue
            sources.append({"type": "sim", "method": meth, "label": METHOD_LABEL.get(meth, meth),
                            "ref": METHOD_REF.get(meth, meth),
                            "raw": {c: g[GCMC_KEY[c]]["loading_mol_kg"] for c in CONDITIONS}})
        exps = [r for r in (nist["materials"].get(m) or {}).get("isotherms", []) if "fit" in r]
        if exps:
            med1 = statistics.median(r["pred_mmol_g"]["1 bar"] for r in exps)
            for r in exps:
                raw = {c: r["pred_mmol_g"][c] for c in CONDITIONS}
                if raw["1 bar"] < OUTLIER_FRACTION * med1:
                    excluded.append({"material": m, "source": r["filename"], "reason":
                                     f"gross outlier: 1 bar uptake {raw['1 bar']:.3g} < {OUTLIER_FRACTION} x median {med1:.3g}"})
                    continue
                sources.append({"type": "exp", "label": "published experimental isotherm", "ref": r.get("doi"),
                                "filename": r["filename"], "temperature_K": r.get("temperature"), "raw": raw})
        seen, kept = {}, []
        for s in sources:
            s["values"] = {c: on_grid(s["raw"][c]) for c in CONDITIONS}
            key = tuple(s["values"][c] for c in CONDITIONS)
            if key in seen:
                seen[key].setdefault("duplicates", []).append(s.get("filename") or s.get("method"))
                continue
            seen[key] = s
            kept.append(s)
        if kept:
            mats[m] = {"sources": kept, "n_sim": sum(s["type"] == "sim" for s in kept),
                       "n_exp": sum(s["type"] == "exp" for s in kept)}
    return {"conditions": CONDITIONS, "grid": GRID, "units": "mmol/g", "temperature_K": "293-303",
            "materials": mats, "excluded": excluded,
            "provenance": {"experiment": nist.get("source"), "simulation": "data/real/gcmc_classical.json"}}


def load_pool(path: str | Path | None = None) -> dict:
    path = Path(path) if path else Path(__file__).resolve().parents[2] / "data" / "real" / "iso_real_pool.json"
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nist", default="data/real/nist_co2_298K.json")
    ap.add_argument("--gcmc", default="data/real/gcmc_classical.json")
    ap.add_argument("--out", default="data/real/iso_real_pool.json")
    a = ap.parse_args()
    pool = build_pool(json.loads(Path(a.nist).read_text()), json.loads(Path(a.gcmc).read_text()))
    Path(a.out).write_text(json.dumps(pool, indent=1))
    for m, d in pool["materials"].items():
        vals = "  ".join(f"{s['type']}:{s['values']['150 mbar']:.2f}/{s['values']['1 bar']:.2f}" for s in d["sources"])
        print(f"{m:18s} sim={d['n_sim']} exp={d['n_exp']}  {vals}")
    for e in pool["excluded"]:
        print("excluded:", e)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
