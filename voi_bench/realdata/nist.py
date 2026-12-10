"""Experimental CO2 isotherms near 298 K from the NIST/ARPA-E adsorption database (ISODB,
NIST SRD 205, https://adsorption.nist.gov), fitted with a dual-site Langmuir model.

Used to (1) calibrate the synthetic isotherm parameter ranges against real materials and (2)
build tasks whose "disagreeing predictions" are real: different published isotherms of the same
material disagree, sometimes by a lot (lab-to-lab variation in activation, sample quality).

Usage:
    python -m voi_bench.realdata.nist --cache <cache dir> --out data/real/nist_co2_298K.json

The large index files (isotherms.json, materials.json) are downloaded once into the cache.
Downloads are untrusted input: only parsed as JSON, never executed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from pathlib import Path

BASE = "https://adsorption.nist.gov"
UA = {"User-Agent": "voi-bench-research/0.1 (python urllib)"}  # generic; no personal information
CO2 = "CURLTUGMZLYLDI-UHFFFAOYSA-N"
T_RANGE = (293.0, 303.0)

# name patterns (matched against ISODB material name and synonyms, case-insensitive)
MATERIALS = {
    "Mg-MOF-74": r"^(mg-mof-74|cpo-27-mg|mg2\(dobdc\)|mg-dobdc|mg2\(dobdc\)\s*)$",
    "Ni-MOF-74": r"^(ni-mof-74|cpo-27-ni|ni2\(dobdc\)|ni-dobdc)$",
    "Co-MOF-74": r"^(co-mof-74|cpo-27-co|co2\(dobdc\))$",
    "HKUST-1": r"^(hkust-1|cu-btc|cubtc|cu3\(btc\)2|basolite c300)$",
    "UiO-66": r"^uio-66$",
    "ZIF-8": r"^(zif-8|basolite z1200)$",
    "SIFSIX-3-Ni": r"^sifsix-3-ni$",
    "SIFSIX-3-Cu": r"^sifsix-3-cu$",
    "mmen-Mg2(dobpdc)": r"^mmen-mg2\(dobpdc\)$",
    "Zeolite 13X": r"^(zeolite 13x|13x|nax)$",
    "MOF-5": r"^(mof-5|irmof-1)$",
    "ZIF-68": r"^zif-68$",
}

PRESSURE_TO_BAR = {"bar": 1.0, "kpa": 0.01, "pa": 1e-5, "mbar": 1e-3, "atm": 1.01325, "torr": 1.01325 / 760,
                   "mmhg": 1.01325 / 760, "psi": 0.0689476, "mpa": 10.0}
# -> mmol/g of CO2
ADSORPTION_TO_MMOLG = {"mmol/g": 1.0, "mol/kg": 1.0, "mmol/kg": 1e-3, "cm3(stp)/g": 1 / 22.414,
                       "cm3/g": 1 / 22.414, "ml/g": 1 / 22.414, "mg/g": 1 / 44.01, "g/g": 1000 / 44.01,
                       "wt%": 10 / 44.01, "mol/g": 1000.0}

TARGETS_BAR = {"0.4 mbar": 4e-4, "150 mbar": 0.15, "1 bar": 1.0}


def _get(url: str, cache: Path, name: str, sleep: float = 0.3):
    path = cache / name
    if not path.exists():
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
        time.sleep(sleep)
    return json.loads(path.read_text())


def find_isotherms(cache: Path) -> dict[str, list[dict]]:
    iso = _get(f"{BASE}/isodb/api/isotherms.json", cache, "isotherms.json")
    mats = _get(f"{BASE}/matdb/api/materials.json", cache, "materials.json")
    pats = {k: re.compile(v, re.I) for k, v in MATERIALS.items()}
    key_of = {}
    for m in mats:
        names = [m.get("name", "")] + [s if isinstance(s, str) else s.get("name", "") for s in m.get("synonyms", []) or []]
        for k, p in pats.items():
            if any(p.match(n.strip()) for n in names if n):
                key_of[m["hashkey"]] = k
    out: dict[str, list[dict]] = {k: [] for k in MATERIALS}
    for e in iso:
        ads = e.get("adsorbates") or []
        if len(ads) != 1 or ads[0].get("InChIKey") != CO2 or e.get("category") != "exp":
            continue
        T = e.get("temperature")
        if T is None or not (T_RANGE[0] <= float(T) <= T_RANGE[1]):
            continue
        k = key_of.get((e.get("adsorbent") or {}).get("hashkey"))
        if k:
            out[k].append(e)
    return out


def _convert(doc: dict):
    pu = (doc.get("pressureUnits") or "").strip().lower()
    au = (doc.get("adsorptionUnits") or "").strip().lower().replace(" ", "")
    if pu not in PRESSURE_TO_BAR or au not in ADSORPTION_TO_MMOLG:
        return None, f"units {pu!r}/{au!r}"
    pts = []
    for d in doc.get("isotherm_data", []):
        p, q = d.get("pressure"), d.get("total_adsorption")
        if q is None:  # single-component entries often store the amount per species only
            sp = d.get("species_data") or []
            q = sp[0].get("adsorption") if len(sp) == 1 else None
        if p is None or q is None or p < 0:
            continue
        pts.append((p * PRESSURE_TO_BAR[pu], q * ADSORPTION_TO_MMOLG[au]))
    pts.sort()
    return pts, None


def validate(pts, fit=None) -> str | None:
    """Reject entries that are physically implausible for CO2 at ~298 K or useless for the
    0.4 mbar - 1 bar window (ISODB contains some mislabelled units)."""
    pmax, qmax = pts[-1][0], max(q for _, q in pts)
    if pmax > 100:
        return f"implausible pressures (max {pmax:.3g} bar): likely mislabelled units"
    if qmax > 25:
        return f"implausible uptake (max {qmax:.3g} mmol/g)"
    if pmax < 0.15:
        return "does not reach flue-gas pressure (0.15 bar)"
    if pts[0][0] > 0.05:
        return "no data below 0.05 bar"
    if fit is not None and fit["rmse"] > max(0.1, 0.05 * qmax):
        return f"poor fit (rmse {fit['rmse']:.3f})"
    return None


def langmuir2(p, q1, b1, q2, b2):
    return q1 * b1 * p / (1 + b1 * p) + q2 * b2 * p / (1 + b2 * p)


def fit_dsl(pts):
    """Dual-site Langmuir least-squares fit. Residuals are scaled by (0.02 + 0.05 q) so that the
    low-pressure points that decide DAC uptake are not swamped by high-pressure ones."""
    import numpy as np
    from scipy.optimize import least_squares
    P = np.array([p for p, _ in pts])
    Q = np.array([q for _, q in pts])
    w = 1 / (0.02 + 0.05 * np.abs(Q))
    qmax = max(Q.max(), 1e-3)

    def res(x):
        q1, lb1, q2, lb2 = x
        return (langmuir2(P, q1, 10 ** lb1, q2, 10 ** lb2) - Q) * w

    best = None
    for lb2 in (0.0, 1.0, 2.0, 3.0, 4.0):  # multi-start over the strong-site affinity
        x0 = [qmax, -0.5, 0.3 * qmax, lb2]
        r = least_squares(res, x0, bounds=([0, -4, 0, -4], [5 * qmax + 10, 3, 5 * qmax + 10, 7]))
        if best is None or r.cost < best.cost:
            best = r
    q1, lb1, q2, lb2 = best.x
    pred = langmuir2(P, q1, 10 ** lb1, q2, 10 ** lb2)
    rmse = float(np.sqrt(np.mean((pred - Q) ** 2)))
    return {"q1": float(q1), "b1": float(10 ** lb1), "q2": float(q2), "b2": float(10 ** lb2), "rmse": rmse}


def qst_equivalent(b_per_bar: float, K0: float = 1e-5, R: float = 8.314e-3, T: float = 298.15) -> float:
    """Binding energy that gives affinity b under the benchmark's fixed K0 (a reparametrization at
    298 K, for comparison with the synthetic Qst ranges; not a true isosteric heat)."""
    return R * T * math.log(b_per_bar / K0) if b_per_bar > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="data/real/nist_co2_298K.json")
    a = ap.parse_args()
    cache = Path(a.cache).expanduser()
    (cache / "iso").mkdir(parents=True, exist_ok=True)
    found = find_isotherms(cache)
    result = {"source": "NIST/ARPA-E Database of Novel and Emerging Adsorbent Materials (NIST SRD 205), "
                        "https://adsorption.nist.gov", "temperature_K": list(T_RANGE), "materials": {}}
    for mat, entries in found.items():
        rows = []
        for e in entries:
            fn = e["filename"]
            try:
                doc = _get(f"{BASE}/isodb/api/isotherm/{fn}.json", cache, f"iso/{fn}.json")
            except Exception as ex:  # network hiccup: record and move on
                rows.append({"filename": fn, "skipped": f"download: {ex}"})
                continue
            pts, why = _convert(doc)
            if pts is None or len(pts) < 4:
                rows.append({"filename": fn, "doi": e.get("DOI"), "skipped": why or f"{len(pts or [])} points"})
                continue
            bad = validate(pts)
            if bad is None:
                fit = fit_dsl(pts)
                bad = validate(pts, fit)
            if bad:
                rows.append({"filename": fn, "doi": e.get("DOI"), "skipped": bad})
                continue
            pred = {k: round(langmuir2(p, fit["q1"], fit["b1"], fit["q2"], fit["b2"]), 4) for k, p in TARGETS_BAR.items()}
            rows.append({
                "filename": fn, "doi": e.get("DOI"), "temperature": doc.get("temperature"), "n_points": len(pts),
                "p_min_bar": pts[0][0], "p_max_bar": pts[-1][0], "q_at_pmax": pts[-1][1],
                # DAC value is an extrapolation unless the isotherm reaches ~10x the DAC pressure
                "dac_extrapolated": pts[0][0] > 4e-3, "fit": fit, "pred_mmol_g": pred,
                "qst_equiv_kJmol": {"site1": round(qst_equivalent(fit["b1"]), 1), "site2": round(qst_equivalent(fit["b2"]), 1)},
                "points": pts,
            })
        ok = [r for r in rows if "fit" in r]
        spread = {k: [min(r["pred_mmol_g"][k] for r in ok), max(r["pred_mmol_g"][k] for r in ok)] if ok else None
                  for k in TARGETS_BAR}
        result["materials"][mat] = {"n_isotherms": len(entries), "n_fitted": len(ok), "spread_mmol_g": spread,
                                    "isotherms": rows}
        print(f"{mat:18s} found {len(entries):3d}  fitted {len(ok):3d}  "
              + "  ".join(f"{k}: {v[0]:.3g}-{v[1]:.3g}" for k, v in spread.items() if v))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
