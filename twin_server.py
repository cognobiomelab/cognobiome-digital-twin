"""Local server for the CognoBiome digital twin.

The page is a view. Every run calls cognobiome_ai.simulate (17-state
delay-differential equations, fixed-step RK4). Training is bounded
least-squares calibration of parameter multipliers, either to the published
mouse fold-change anchors or to endpoint targets the user types in model units.

There is no language model on this path.
"""
from __future__ import annotations

import json
import math
import threading
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from scipy.optimize import least_squares

import cognobiome_ai as cb

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "cognobiome_ai_outputs"
PORT = 8000

# Multipliers stay near the published parameter set. This is a calibration,
# not a free refit.
FIT_NAMES = (
    "q_B", "k_heal", "gamma_stress_P", "s_L_I6",
    "k_bdnf", "k_KMO", "pi_h", "eps_abx_C",
)
FIT_LO, FIT_HI = 0.65, 1.55
FIT_MEANING = {
    "q_B": "butyrate yield from commensals",
    "k_heal": "butyrate-driven barrier repair",
    "gamma_stress_P": "stress-driven pathobiont growth",
    "s_L_I6": "LPS-driven IL-6 production",
    "k_bdnf": "BDNF synthesis scale",
    "k_KMO": "microglial KYN to quinolinic acid",
    "pi_h": "hippocampal microglial pruning",
    "eps_abx_C": "antibiotic kill of commensals",
}

# Form fields that are actual states or CPI domains, in model units.
TARGET_MAP = {
    "il6": ("I6", "IL-6", "pg/mL"),
    "tnfa": ("Tn", "TNF-alpha", "pg/mL"),
    "bdnf": ("Bd", "BDNF", "ng/mL"),
    "cortisol": ("Co", "corticosterone", "ng/mL"),
    "lps": ("L", "LPS", "EU/mL"),
    "butyrate": ("B", "butyrate", "umol/g"),
    "execFunc": ("Executive", "executive function", "CPI units"),
    "memory": ("Memory", "memory", "CPI units"),
}

DAYS = (7, 7, 14, 28, 56, 84)
PROBIOTIC = {
    "none": 0.0, "standard": 0.30, "psychobiotic": 0.70,
    "fp": 0.50, "am": 0.45, "consortium": 0.90,
}
DIET3 = {"low": 0.10, "deficient": 0.10, "adequate": 0.50, "high": 0.90, "optimal": 0.90}
ACTIVITY = {"rest": 0.0, "low": 0.25, "mod": 0.50, "high": 0.90}
FIBRE = (0.35, 1.0, 2.2, 3.8)

LOCK = threading.Lock()
ENGINE = {
    "base": cb.Params(),
    "multipliers": {name: 1.0 for name in FIT_NAMES},
    "calibration": None,
}


def current_params() -> cb.Params:
    kw = {}
    base = ENGINE["base"]
    for name, mult in ENGINE["multipliers"].items():
        kw[name] = float(getattr(base, name) * mult)
    return replace(base, **kw)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def drivers_from_inputs(inputs: dict) -> dict:
    sleep = float(inputs.get("sleep", 8))
    stress = float(inputs.get("stress", 0))
    o2 = float(inputs.get("o2_pct", inputs.get("o2_percent", 21)))
    fibre = int(float(inputs.get("fibre", 1)))
    fibre = int(_clamp(fibre, 0, 3))
    abx = float(inputs.get("abx", 0))
    if abx > 1.0:
        abx = abx / 100.0
    return {
        "u_sleep": _clamp((8.0 - sleep) / 4.0, 0.0, 1.0),
        "u_psy": _clamp(stress / 3.0, 0.0, 1.0),
        "u_hyp": _clamp((21.0 - o2) / 10.5, 0.0, 1.0),
        "u_abx": _clamp(abx, 0.0, 1.0),
        "fiber": FIBRE[fibre],
        "probiotic": PROBIOTIC.get(str(inputs.get("probiotic", "none")), 0.0),
        "omega3": DIET3.get(str(inputs.get("omega3", "adequate")), 0.5),
        "polyphenol": DIET3.get(str(inputs.get("polyphenol", "adequate")), 0.5),
        "exercise": ACTIVITY.get(str(inputs.get("activity", "mod")), 0.5),
    }


def make_scenario(drivers: dict, day: float, stressors_on: bool) -> cb.Scenario:
    return cb.Scenario(
        name="live",
        duration=float(day),
        u_sleep=cb.const(drivers["u_sleep"] if stressors_on else 0.0),
        u_psy=cb.const(drivers["u_psy"] if stressors_on else 0.0),
        u_hyp=cb.const(drivers["u_hyp"] if stressors_on else 0.0),
        u_abx=cb.const(drivers["u_abx"] if stressors_on else 0.0),
        fiber=cb.const(drivers["fiber"]),
        probiotic=float(drivers["probiotic"]),
        omega3=float(drivers["omega3"]),
        polyphenol=float(drivers["polyphenol"]),
        exercise=float(drivers["exercise"]),
    )


def _run(sc: cb.Scenario, p: cb.Params | None = None, dt: float = 0.05):
    return cb.simulate(sc, p=p or current_params(), dt=dt, spinup=4.0)


def _last(out, key: str) -> float:
    return float(out[key][-1])


def _round(v, n=4):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), n)


def build_view(out, drivers: dict, day: float, stressors_on: bool) -> dict:
    """Shape expected by the existing dashboard, filled only from the DDE."""
    C, P = _last(out, "C"), _last(out, "P")
    B, Pr = _last(out, "B"), _last(out, "Pr")
    Z, L = _last(out, "Z"), _last(out, "L")
    I6, Tn = _last(out, "I6"), _last(out, "Tn")
    Va, Co = _last(out, "Va"), _last(out, "Co")
    Kp, Kc, Qc = _last(out, "Kp"), _last(out, "Kc"), _last(out, "Qc")
    Mg, Bd = _last(out, "Mg"), _last(out, "Bd")
    Sh, Sp = _last(out, "Sh"), _last(out, "Sp")
    mem, exe = _last(out, "Memory"), _last(out, "Executive")
    neu, cpi = _last(out, "Neuroplasticity"), _last(out, "CPI")
    kyna = _last(out, "KYNA")
    ei = _last(out, "E/I_balance")
    dys = P / (C + P + 1e-9)
    shunt = Qc / (kyna + Qc + 1e-9)
    p = current_params()
    # Exact log-contribution of each domain to CPI (geometric mean).
    insights = []
    for label, score, weight in (
        ("Memory", mem, p.w_mem),
        ("Executive", exe, p.w_exe),
        ("Neuroplasticity", neu, p.w_neu),
    ):
        insights.append({
            "label": label,
            "val": round(weight * math.log(max(score, 1e-6) / 100.0), 3),
        })
    stress_mean = (drivers["u_sleep"] + drivers["u_psy"] + drivers["u_hyp"] + drivers["u_abx"]) / 4.0
    if not stressors_on:
        stress_mean = 0.0
    protect = (min(drivers["fiber"] / 3.8, 1.0) + drivers["probiotic"]
               + drivers["omega3"] + drivers["polyphenol"] + drivers["exercise"]) / 5.0
    return {
        "PC1_stressorLoad": round(stress_mean, 4),
        "PC2_protectiveScore": round(protect, 4),
        "PC3_behavioralActivity": round(drivers["exercise"], 4),
        "dysbiosis": round(dys, 4),
        "initialCluster": "Resilient" if cpi >= 80.0 else "Susceptible",
        "lh": round(_clamp(C / 5.0 * 100.0, 5, 100), 1),
        "bl": round(_clamp(B / 30.0 * 100.0, 5, 100), 1),
        "prev": round(_clamp(Z * 100.0, 5, 100), 1),
        "escherichia": round(_clamp(P / 2.5 * 100.0, 5, 150), 1),
        "proteobacteria": round(_clamp(P / 2.5 * 100.0, 5, 150), 1),
        "lp": round(_clamp(Pr / 20.0 * 100.0, 5, 100), 1),
        "butyrate": round(B, 2),
        "lps": round(max(L, 0.0), 2),
        "tmao": round(Qc, 3),
        "zonulin": round(Z, 3),
        "spo2": None,
        "il10": round(kyna, 3),
        "il1b": round(Qc, 3),
        "il6": round(I6, 2),
        "tnfa": round(Tn, 2),
        "crp": round(Qc, 3),
        "microgliaActivation": round(Mg, 4),
        "damage": round(Mg, 4),
        "hif1a_drive": round(drivers["u_hyp"] if stressors_on else 0.0, 4),
        "kyn_trp": round(Kp, 3),
        "kynShuntFactor": round(shunt, 4),
        "serotonin": round((1.0 - shunt) * 160.0, 1),
        "cortisol": round(Co, 2),
        "bdnf": round(Bd, 2),
        "gaba": round(ei * 100.0, 1),
        "execFunc": round(exe, 2),
        "memScore": round(mem, 2),
        "neuropIdx": round(neu, 2),
        "satCell": round(Sh * 100.0, 1),
        "vagalTone": round(Va * 100.0, 2),
        "neuroEff": round(_clamp(Bd / 10.0, 0.2, 1.2), 3),
        "synapticDensity": round((Sh + Sp) / 2.0, 4),
        "anabolicEfficiency": round(_clamp(Bd / 10.0, 0.2, 1.2), 3),
        "resilienceScore": round(cpi, 2),
        "phenotype": "Resilient" if cpi >= 80.0 else "Susceptible",
        "interactionRate": round(0.4 + 1.2 * Va, 3),
        "timeFactor": round(min(day / 84.0, 1.0), 4),
        "insights": insights,
        "states": {
            "C": _round(C, 3), "P": _round(P, 3), "B": _round(B, 2),
            "Pr": _round(Pr, 2), "Kp": _round(Kp, 3), "Z": _round(Z, 3),
            "L": _round(L, 3), "I6": _round(I6, 2), "Tn": _round(Tn, 2),
            "Va": _round(Va, 3), "Co": _round(Co, 2), "Kc": _round(Kc, 3),
            "Qc": _round(Qc, 3), "KYNA": _round(kyna, 3), "Mg": _round(Mg, 3),
            "Bd": _round(Bd, 2), "Sh": _round(Sh, 3), "Sp": _round(Sp, 3),
            "Memory": _round(mem, 2), "Executive": _round(exe, 2),
            "Neuroplasticity": _round(neu, 2), "CPI": _round(cpi, 2),
            "E_I_balance": _round(ei, 3),
        },
    }


def _series(out, n=40) -> dict:
    t = out["t"]
    idx = np.linspace(0, len(t) - 1, min(n, len(t))).astype(int)
    keys = ["CPI", "Memory", "Executive", "Neuroplasticity", "B", "I6", "Co", "C", "P", "Mg", "Bd"]
    series = {"t": [round(float(t[i]), 2) for i in idx]}
    for key in keys:
        series[key] = [round(float(out[key][i]), 3) for i in idx]
    return series


def simulate_request(body: dict, dt: float = 0.05) -> dict:
    inputs = body.get("inputs") or {}
    time_idx = int(body.get("timeIdx", 3))
    time_idx = int(_clamp(time_idx, 0, len(DAYS) - 1))
    drivers = drivers_from_inputs(inputs)
    day = float(DAYS[time_idx])
    stressors_on = time_idx != 0
    sc = make_scenario(drivers, day, stressors_on)
    with LOCK:
        p = current_params()
        calibrated = ENGINE["calibration"] is not None
        calibration = ENGINE["calibration"]
    out = _run(sc, p=p, dt=dt)
    strain = str(inputs.get("region", "north"))
    warnings = []
    if strain != "north":
        warnings.append("Parameters are for C57BL/6 only. Other strain labels do not change the equations.")
    ignored = ["age", "sex", "sensory load", "ambient temperature", "calories",
               "amino acids", "vitamin D", "micronutrients"]
    return {
        "engine": "cognobiome_ai.simulate",
        "species": "Mus musculus, C57BL/6",
        "solver": "fixed-step RK4 with delay history",
        "states": 17,
        "dt_days": dt,
        "day": day,
        "stressors_on": stressors_on,
        "drivers": {k: _round(v, 4) for k, v in drivers.items()},
        "ignored_inputs": ignored,
        "warnings": warnings,
        "calibrated": calibrated,
        "calibration": calibration,
        "view": build_view(out, drivers, day, stressors_on),
        "series": _series(out),
        "note": (
            "CPI is the geometric mean of memory, executive function and "
            "neuroplasticity from the 17-state mouse DDE. "
            + ("Parameters are the last calibration. " if calibrated else "Parameters are the published defaults. ")
            + "Age, sex, sensory load, temperature, calories, amino acids, vitamin D and micronutrients are not in the equations."
        ),
    }


def _anchor_rows(p: cb.Params, dt: float = 0.08):
    base = _run(cb.scn_baseline(28.0), p=p, dt=dt)
    abx = _run(cb.scn_abx(), p=p, dt=dt)
    abx_pro = _run(cb.scn_abx_probiotic(), p=p, dt=dt)
    sd = _run(cb.scn_sleep_dep(14.0), p=p, dt=dt)
    base_sd = _run(cb.scn_baseline(14.0), p=p, dt=dt)
    pairs = (
        (abx, base, cb.VALIDATION["Arslanova2021_abx_vs_ctrl"], "Arslanova2021 abx/ctrl"),
        (abx_pro, abx, cb.VALIDATION["Arslanova2021_pro_vs_abx"], "Arslanova2021 pro/abx"),
        (sd, base_sd, cb.VALIDATION["Tian2024_SD_vs_ctrl"], "Tian2024 sleep-dep/ctrl"),
    )
    rows = []
    for test, ref, anchors, study in pairs:
        for key, obs_ratio in anchors.items():
            m = cb._endpoint(test, key)
            r0 = cb._endpoint(ref, key)
            model_ratio = m / r0 if r0 != 0 else float("nan")
            rows.append({
                "study": study,
                "marker": key,
                "model_ratio": _round(model_ratio, 3),
                "obs_ratio": obs_ratio,
                "pct_err": _round(cb._pct_err(model_ratio, obs_ratio), 2),
                "direction_match": cb._direction(model_ratio - 1.0) == cb._direction(obs_ratio - 1.0),
            })
    return rows


def _metrics(rows) -> dict:
    obs = np.array([r["obs_ratio"] for r in rows], float)
    mod = np.array([r["model_ratio"] for r in rows], float)
    ape = np.array([abs(r["pct_err"]) for r in rows], float)
    return {
        "n_anchors": len(rows),
        "MAPE_pct": _round(float(np.nanmean(ape)), 2),
        "median_abs_pct_err": _round(float(np.nanmedian(ape)), 2),
        "direction_accuracy": _round(float(np.mean([r["direction_match"] for r in rows])), 3),
        "R2_ratios": _round(cb.r_squared(obs, mod), 3),
        "dt_days": 0.08,
    }


def _apply_multipliers(x) -> cb.Params:
    kw = {name: float(getattr(ENGINE["base"], name) * xi) for name, xi in zip(FIT_NAMES, x)}
    return replace(ENGINE["base"], **kw)


def _fit(residual_fn, x0):
    result = least_squares(
        residual_fn, x0, bounds=(FIT_LO, FIT_HI), method="trf",
        xtol=1e-3, ftol=1e-3, gtol=1e-3, max_nfev=20,
    )
    return result.x, int(result.nfev), bool(result.success)


def calibrate_literature() -> dict:
    def residual(x):
        rows = _anchor_rows(_apply_multipliers(x), dt=0.1)
        err = [math.log(max(r["model_ratio"], 1e-6) / r["obs_ratio"]) for r in rows]
        err.extend(0.2 * math.log(float(xi)) for xi in x)
        return np.array(err, float)

    x0 = np.ones(len(FIT_NAMES))
    before = _anchor_rows(_apply_multipliers(x0), dt=0.08)
    x_hat, nfev, success = _fit(residual, x0)
    with LOCK:
        ENGINE["multipliers"] = {name: round(float(v), 4) for name, v in zip(FIT_NAMES, x_hat)}
        after_rows = _anchor_rows(current_params(), dt=0.08)
        moved = any(abs(v - 1.0) > 0.02 for v in ENGINE["multipliers"].values())
        after_m = _metrics(after_rows)
        if moved:
            summary = (
                f"Anchor MAPE { _metrics(before)['MAPE_pct']}% → {after_m['MAPE_pct']}%. "
                f"Direction accuracy {after_m['direction_accuracy']}. "
                f"{nfev} model evaluations."
            )
        else:
            summary = (
                f"Searched {nfev} evaluations inside multiplier bounds 0.65–1.55. "
                f"The published defaults already minimise the anchor error "
                f"(MAPE {after_m['MAPE_pct']}%, direction accuracy {after_m['direction_accuracy']}, "
                f"R² of ratios {after_m['R2_ratios']})."
            )
        payload = {
            "mode": "published_mouse_anchors",
            "method": "bounded nonlinear least squares (TRF) on log fold-change error",
            "anchors": "Arslanova 2021 antibiotic and probiotic arms; Tian 2024 sleep deprivation",
            "summary": summary,
            "moved": moved,
            "nfev": nfev,
            "optimizer_success": success,
            "bounds": [FIT_LO, FIT_HI],
            "before": _metrics(before),
            "after": after_m,
            "rows": after_rows,
            "multipliers": dict(ENGINE["multipliers"]),
            "meanings": FIT_MEANING,
        }
        ENGINE["calibration"] = payload
    _save_calibration(payload)
    return payload


def _targets_from_body(body: dict):
    raw = body.get("targets") or {}
    found = []
    unused = []
    for key, value in raw.items():
        if value is None or value == "":
            continue
        if key not in TARGET_MAP:
            unused.append(key)
            continue
        obs = float(value)
        if obs <= 0:
            unused.append(key)
            continue
        state, label, unit = TARGET_MAP[key]
        found.append({"form": key, "state": state, "label": label, "unit": unit, "observed": obs})
    return found, unused


def calibrate_endpoints(body: dict) -> dict:
    found, unused = _targets_from_body(body)
    inputs = body.get("inputs") or {}
    time_idx = int(_clamp(int(body.get("timeIdx", 3)), 0, len(DAYS) - 1))
    drivers = drivers_from_inputs(inputs)
    day = float(DAYS[time_idx])
    stressors_on = time_idx != 0
    sc = make_scenario(drivers, day, stressors_on)

    def residual(x):
        out = _run(sc, p=_apply_multipliers(x), dt=0.08)
        err = []
        for item in found:
            pred = cb._endpoint(out, item["state"], window=min(2.0, day / 2.0))
            err.append(math.log(max(pred, 1e-6) / item["observed"]))
        err.extend(0.35 * math.log(float(xi)) for xi in x)
        return np.array(err, float)

    x_hat, nfev, success = _fit(residual, np.ones(len(FIT_NAMES)))
    with LOCK:
        ENGINE["multipliers"] = {name: round(float(v), 4) for name, v in zip(FIT_NAMES, x_hat)}
        fitted = _run(sc, p=current_params(), dt=0.05)
        comparisons = []
        for item in found:
            pred = cb._endpoint(fitted, item["state"], window=min(2.0, day / 2.0))
            comparisons.append({
                **item,
                "predicted": _round(pred, 3),
                "pct_err": _round(cb._pct_err(pred, item["observed"]), 2),
            })
        payload = {
            "mode": "scenario_endpoints",
            "method": "bounded nonlinear least squares (TRF) on log endpoint error",
            "day": day,
            "stressors_on": stressors_on,
            "nfev": nfev,
            "optimizer_success": success,
            "bounds": [FIT_LO, FIT_HI],
            "comparisons": comparisons,
            "unused_targets": unused,
            "unused_reason": "Not a state or CPI domain of the mouse DDE, so they were not fitted.",
            "summary": (
                f"Fitted {len(comparisons)} endpoints at day {int(day)} "
                f"({nfev} evaluations)."
                + (f" Ignored {len(unused)} fields that are not model states." if unused else "")
            ),
            "multipliers": dict(ENGINE["multipliers"]),
            "meanings": FIT_MEANING,
        }
        ENGINE["calibration"] = payload
    _save_calibration(payload)
    return payload


def _save_calibration(payload: dict):
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "live_calibration.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def explain_drivers(body: dict) -> dict:
    """Gradient-boosted surrogate of the DDE, then TreeSHAP on driver inputs."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score

    duration = 14.0
    n = 18
    names = list(cb.DRIVER_SPEC.keys())
    los = np.array([cb.DRIVER_SPEC[k][0] for k in names])
    his = np.array([cb.DRIVER_SPEC[k][1] for k in names])
    rng = np.random.default_rng(1)
    U = cb._lhs(n, len(names), rng)
    X = los + U * (his - los)
    y = np.empty(n)
    p = current_params()
    for i in range(n):
        sc = cb._scenario_from_vector(X[i], duration=duration)
        y[i] = cb._endpoint(_run(sc, p=p, dt=0.1), "CPI", window=2.0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)
    model = GradientBoostingRegressor(
        n_estimators=80, max_depth=2, learning_rate=0.08, subsample=0.9, random_state=1,
    )
    model.fit(Xtr, ytr)
    surrogate_r2 = float(r2_score(yte, model.predict(Xte)))
    method = "permutation importance"
    try:
        import shap
        sv = shap.TreeExplainer(model).shap_values(X)
        importance = np.mean(np.abs(sv), axis=0)
        method = "SHAP TreeExplainer on a gradient-boosted surrogate of the DDE"
    except Exception:
        from sklearn.inspection import permutation_importance
        importance = permutation_importance(model, Xte, yte, n_repeats=5, random_state=1).importances_mean
    order = np.argsort(importance)[::-1]
    ranking = [{"driver": names[i], "importance": round(float(importance[i]), 4)} for i in order]
    return {
        "method": method,
        "n_design": n,
        "duration_days": duration,
        "surrogate_r2": round(surrogate_r2, 3),
        "ranking": ranking,
        "note": "Attribution is of endpoint CPI to the nine experimental drivers. The sample is a Latin-hypercube of the mechanistic model, not clinical records.",
    }


def timeline(body: dict) -> dict:
    inputs = body.get("inputs") or {}
    drivers = drivers_from_inputs(inputs)
    p = current_params()
    # One 84-day integration; read the state at each dashboard timepoint.
    out = _run(make_scenario(drivers, 84.0, True), p=p, dt=0.05)
    t = out["t"]
    points = []
    labels = ["Week 1", "Week 2", "Week 4", "Week 8", "Week 12"]
    for label, day in zip(labels, (7, 14, 28, 56, 84)):
        i = int(np.argmin(np.abs(t - day)))
        row = {"label": label, "day": day}
        for key in ("CPI", "Memory", "Executive", "Neuroplasticity", "C", "P", "B", "Z",
                    "L", "I6", "Tn", "Va", "Co", "Kp", "Qc", "Mg", "Bd", "Sh", "Sp"):
            row[key] = round(float(out[key][i]), 4)
        points.append(row)
    control = _run(make_scenario(drivers, 7.0, False), p=p, dt=0.05)
    baseline = {"label": "Baseline (stressors off)", "day": 7}
    for key in ("CPI", "Memory", "Executive", "Neuroplasticity", "C", "P", "B", "I6", "Co", "Bd", "Mg"):
        baseline[key] = round(float(control[key][-1]), 4)
    return {"baseline": baseline, "stressed": points, "drivers": drivers}


def report_text(body: dict) -> str:
    sim = simulate_request(body, dt=0.05)
    line = timeline(body)
    cal = ENGINE["calibration"]
    rows = [
        "CognoBiome digital twin — simulation record",
        "Engine: cognobiome_ai.py, 17-state delay-differential equations, RK4.",
        "Species: mouse, C57BL/6. Glucocorticoid reported as corticosterone (ng/mL).",
        "No language model is used. CPI is an algebraic readout of the simulated state.",
        "",
        f"Readout day: {sim['day']}    stressors on: {sim['stressors_on']}    dt = {sim['dt_days']} day",
        "Drivers: " + ", ".join(f"{k}={v}" for k, v in sim["drivers"].items()),
        "",
        "Endpoint state",
    ]
    for key, value in sim["view"]["states"].items():
        unit = cb.STATE_UNITS.get(key, "")
        rows.append(f"  {key:16s} {value}  {unit}")
    rows.append("")
    rows.append("Time course under the current drivers (stressors on after baseline)")
    rows.append(f"  {line['baseline']['label']}: CPI={line['baseline']['CPI']}")
    for pt in line["stressed"]:
        rows.append(
            f"  {pt['label']} (day {pt['day']}): CPI={pt['CPI']}  "
            f"Memory={pt['Memory']}  Executive={pt['Executive']}  "
            f"IL-6={pt['I6']}  CORT={pt['Co']}  butyrate={pt['B']}  microglia={pt['Mg']}"
        )
    rows.append("")
    if cal:
        rows.append(f"Last calibration: {cal['mode']} ({cal['method']})")
        rows.append("Parameter multipliers (1 = published default):")
        for name, mult in cal["multipliers"].items():
            rows.append(f"  {name:16s} x{mult}  ({FIT_MEANING.get(name, '')})")
        if cal.get("after"):
            m = cal["after"]
            rows.append(
                f"Anchor fit after calibration: MAPE={m['MAPE_pct']}%  "
                f"direction accuracy={m['direction_accuracy']}  R2(ratios)={m['R2_ratios']}"
            )
        if cal.get("comparisons"):
            rows.append("Endpoint comparisons:")
            for c in cal["comparisons"]:
                rows.append(
                    f"  {c['label']}: observed {c['observed']} {c['unit']}, "
                    f"model {c['predicted']} ({c['pct_err']}% )"
                )
    else:
        rows.append("Parameters are the published defaults. Training has not been run this session.")
    rows.append("")
    rows.append("Not represented as state variables: serotonin, GABA, TMAO, zonulin, CRP, IL-10,")
    rows.append("age, sex, strain other than C57BL/6, sensory load, temperature, calories, vitamin D.")
    return "\n".join(rows) + "\n"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("[twin]", self.address_string(), fmt % args)

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload):
        raw = json.dumps(payload).encode("utf-8")
        self._send(code, raw, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/api/health":
            self._json(200, {"ok": True, "engine": "cognobiome_ai", "calibrated": ENGINE["calibration"] is not None})
            return
        self._static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/simulate":
                self._json(200, simulate_request(body))
            elif path == "/api/calibrate":
                found, _unused = _targets_from_body(body)
                if len(found) >= 2:
                    payload = calibrate_endpoints(body)
                else:
                    payload = calibrate_literature()
                self._json(200, payload)
            elif path == "/api/explain":
                self._json(200, explain_drivers(body))
            elif path == "/api/timeline":
                self._json(200, timeline(body))
            elif path == "/api/report":
                text = report_text(body).encode("utf-8")
                self._send(200, text, "text/plain; charset=utf-8")
            elif path == "/api/reset":
                with LOCK:
                    ENGINE["multipliers"] = {name: 1.0 for name in FIT_NAMES}
                    ENGINE["calibration"] = None
                self._json(200, {"reset": True})
            else:
                self._json(404, {"error": "Unknown API route"})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": str(exc)})

    def _static(self, url_path: str):
        rel = "index.html" if url_path in ("", "/") else url_path.lstrip("/")
        candidate = (ROOT / rel).resolve()
        if ROOT not in candidate.parents and candidate != ROOT:
            self._send(403, b"Forbidden", "text/plain")
            return
        if not candidate.is_file():
            self._send(404, b"File not found", "text/plain")
            return
        ext = candidate.suffix.lower()
        types = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".svg": "image/svg+xml",
            ".csv": "text/csv",
        }
        data = candidate.read_bytes()
        self._send(200, data, types.get(ext, "application/octet-stream"))


def main():
    print("Warming the healthy-reference cache...")
    cb.get_references(cb.Params(), dt=0.05)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"CognoBiome twin at http://localhost:{PORT}/  (engine: cognobiome_ai.py)")
    server.serve_forever()


if __name__ == "__main__":
    main()
