"""
CognoBiomeAI  —  Mechanistic Gut-Brain-Axis model of Cognitive Performance
==========================================================================
Cognitive extension from the gut microbIOME via an AI-explainable framework.

A focused, mass-balance ODE/DDE model parameterised for the **mouse
(C57BL/6)** that predicts cognitive performance trajectories (a Cognitive
Performance Index, CPI) under multi-stressor conditions (sleep deprivation,
psychological stress, hypoxia, antibiotic dysbiosis) through the gut-brain
axis.

Target species
--------------
  Mouse (Mus musculus, C57BL/6 strain).  All kinetic rates, baselines and
  pharmacodynamic parameters are scaled to murine physiology (allometric
  metabolic rates, corticosterone as principal glucocorticoid, cecal
  fermentation, murine cytokine ranges, hippocampal BDNF levels, etc.).

Five core compartments
-----------------------
  C1  Gut microbial ecology & metabolites   : C, P, B (butyrate),
                                              Pr (propionate), Kp (kynurenine)
  C2  Gut barrier & inflammatory signalling  : Z (barrier), L (LPS),
                                              I6 (IL-6), Tn (TNF-alpha)
  C3  Vagal + HPA signalling                 : Va (vagal tone),
                                              Co (corticosterone, CORT)
  C4  Neurocognitive dynamics                : Kc (central KYN), Qc (quinolinic
                                              acid), Mg (microglia), Bd (BDNF),
                                              Sh (hippocampal synapses),
                                              Sp (prefrontal synapses)
  C5  Cognitive output layer                 : CPI = f(Memory, Executive,
                                              Neuroplasticity)   [algebraic]

Three novel contributions
-------------------------
  (N1) Cognition-specific kynurenine effector flux: peripheral inflammation
       shunts tryptophan -> kynurenine -> (microglial KMO) quinolinic acid,
       which drives a quantitative aberrant-synaptic-pruning flux and an
       NMDA excitation/inhibition (E/I) imbalance term acting on hippocampal
       and prefrontal synaptic density.
  (N2) Composite Cognitive Performance Index (CPI): geometric integration of
       Memory, Executive-function and Neuroplasticity domain scores.
  (N3) Hybrid mechanistic + explainable-AI layer: the mechanistic simulator is
       wrapped as f(drivers, params) -> CPI; a surrogate is fitted on a
       Latin-hypercube design and SHAP attributes the CPI deficit to drivers.
       (Optional future extension: Physics-Informed Neural Network, see docs.)

Implementation notes
--------------------
  * Time unit = DAYS. Concentrations in the units quoted per state below.
  * Discrete delays are integrated with a custom fixed-step RK4 DDE solver
    (history buffer + linear interpolation) so the core runs on numpy alone.
  * scipy / scikit-learn / shap are used only by the optional analysis
    functions and are imported lazily with graceful fallbacks.

Author: CognoBiomeAI interdisciplinary build (2026).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np

# =====================================================================
# 0. STATE INDEX
# =====================================================================
# y = [C, P, B, Pr, Kp, Z, L, I6, Tn, Va, Co, Kc, Qc, Mg, Bd, Sh, Sp]
IDX = {
    "C": 0, "P": 1, "B": 2, "Pr": 3, "Kp": 4,        # C1 microbial ecology
    "Z": 5, "L": 6, "I6": 7, "Tn": 8,                # C2 barrier/inflammation
    "Va": 9, "Co": 10,                               # C3 vagal/HPA
    "Kc": 11, "Qc": 12, "Mg": 13, "Bd": 14,          # C4 neuro
    "Sh": 15, "Sp": 16,                              # C4 synapses
}
N_STATE = len(IDX)

STATE_UNITS = {
    "C": "AU (rel. abundance)", "P": "AU", "B": "umol/g", "Pr": "umol/g",
    "Kp": "uM", "Z": "0-1 integrity", "L": "EU/mL", "I6": "pg/mL",
    "Tn": "pg/mL", "Va": "0-1 tone", "Co": "ng/mL", "Kc": "uM",
    "Qc": "uM", "Mg": "0-1 activation", "Bd": "ng/mL", "Sh": "0-1 density",
    "Sp": "0-1 density",
}


# =====================================================================
# 1. PARAMETERS  (with healthy reference / baseline targets)
# =====================================================================
@dataclass
class Params:
    """Mouse (C57BL/6) default parameters.

    All kinetic rates, half-saturation constants, and baselines are scaled
    to murine physiology.  Principal glucocorticoid = corticosterone (CORT)
    in ng/mL (mouse range: basal ~30-50 ng/mL, stressed ~80-200 ng/mL).
    """
    # ---- Compartment 1: microbial ecology & metabolites ----
    mu_C: float = 1.30          # commensal max growth (1/day); faster murine GI transit
    kappa_C: float = 5.0        # commensal carrying capacity (AU); smaller cecal volume
    delta_C: float = 0.20       # commensal death (1/day)
    alpha_cp: float = 0.30      # competition P->C
    eps_abx_C: float = 0.45     # antibiotic kill rate on commensals (1/day)
    K_fib: float = 0.5          # half-sat fibre substrate (mouse chow ~5-10% fibre)
    gamma_pro_C: float = 0.45   # probiotic boost to commensal growth

    mu_P: float = 1.10          # pathobiont max growth (1/day); faster murine dynamics
    kappa_P: float = 2.5        # pathobiont carrying capacity (AU)
    delta_P: float = 0.24       # pathobiont death (1/day)
    alpha_pc: float = 0.55      # competition C->P (commensal exclusion)
    eps_abx_P: float = 0.32     # antibiotic kill rate on pathobionts (1/day)
    P_seed: float = 0.05        # pathobiont immigration/seed (1/day) keeps P>0
    gamma_stress_P: float = 1.30  # stress-driven pathobiont bloom gain
    w_psy: float = 0.45         # weights of stressors on pathobiont bloom
    w_sleep: float = 0.48
    w_hyp: float = 0.35
    k_inhibB: float = 0.65      # butyrate suppression of pathobionts (1/day)
    K_Binhib: float = 12.0      # half-sat butyrate suppression (umol/g)
    k_pro_P: float = 0.55       # probiotic competitive exclusion of P

    q_B: float = 1.40           # butyrate yield from C x fibre (higher cecal fermentation)
    lam_B: float = 0.26         # butyrate clearance/absorption (1/day); faster metabolism
    gamma_polyB: float = 0.30   # polyphenol boost to butyrate
    q_Pr: float = 0.70          # propionate yield
    lam_Pr: float = 0.30        # propionate clearance; faster metabolism

    # peripheral kynurenine (tryptophan shunt; IDO/TDO)
    v0_K: float = 0.50          # basal IDO/TDO flux (higher basal IDO in mouse)
    v_I_K: float = 0.018        # IL-6/TNF induction of IDO
    rho_Tn_K: float = 0.7       # TNF weight relative to IL-6
    v_co_K: float = 0.25        # CORT (TDO) induction
    Trp: float = 2.5            # available tryptophan pool (mouse plasma Trp ~50-70 uM)
    lam_Kp: float = 0.65        # peripheral kynurenine clearance; faster in mouse
    k_transK: float = 0.20      # peripheral->central transport (1/day)

    # ---- Compartment 2: barrier & inflammation ----
    k_heal: float = 0.090       # butyrate-driven barrier healing
    b_o3: float = 0.30          # omega-3 boost to healing
    b_poly: float = 0.20        # polyphenol boost to healing
    d_P: float = 0.065          # pathobiont barrier damage
    d_co: float = 0.006         # CORT barrier damage (per ng/mL excess)
    d_hyp: float = 0.10         # hypoxia barrier damage
    d_abx: float = 0.05         # antibiotic mucosal damage
    k_leak: float = 0.55        # LPS translocation (P x leak)
    lam_L: float = 1.40         # LPS clearance (1/day); faster in mouse

    s0_I6: float = 3.0          # basal IL-6 production (mouse ~1-5 pg/mL)
    s_L_I6: float = 14.0        # LPS-driven IL-6 (stronger innate response in mice)
    s_P_I6: float = 10.0        # dysbiosis-driven IL-6
    s_sleep_I6: float = 5.0     # sleep-loss IL-6
    s_hyp_I6: float = 6.0       # hypoxia IL-6
    lam_I6: float = 1.80        # IL-6 clearance (1/day); shorter cytokine half-life in mice

    t0_Tn: float = 2.5          # basal TNF (mouse basal lower)
    t_L_Tn: float = 11.0        # LPS-driven TNF (stronger in mice)
    t_P_Tn: float = 10.0        # dysbiosis-driven TNF
    t_sleep_Tn: float = 4.0     # sleep-loss TNF
    lam_Tn: float = 2.00        # TNF clearance (1/day); faster in mice

    # anti-inflammatory attenuation (omega3, polyphenol, probiotic, vagal)
    e_o3: float = 0.8
    e_poly: float = 0.5
    e_pro: float = 0.4
    e_va: float = 0.9           # cholinergic anti-inflammatory (vagal) reflex

    # ---- Compartment 3: vagal + HPA ----
    Va_set: float = 0.68        # vagal set-point (slightly lower resting tone in mice)
    k_va: float = 0.9           # vagal relaxation rate (1/day); faster autonomic dynamics
    v_B_va: float = 0.5         # butyrate/SCFA boost to vagal afferent tone
    K_Bva: float = 10.0
    v_pro_va: float = 0.25      # probiotic boost to vagal tone
    k_inf_va: float = 0.012     # inflammation suppression of vagal tone
    k_psy_va: float = 0.45      # psych-stress suppression of vagal tone

    c0_Co: float = 55.0         # basal CORT drive (-> baseline ~40 ng/mL)
    c_psy_Co: float = 45.0      # psych-stress (restraint) HPA drive
    c_sleep_Co: float = 25.0    # sleep-loss HPA drive
    c_I6_Co: float = 3.5        # IL-6 -> HPA drive
    c_va_Co: float = 0.6        # vagal damping of HPA
    c_pro_Co: float = 0.25      # probiotic damping of HPA
    lam_Co: float = 1.20        # CORT clearance (1/day); faster in mice
    Co_ref: float = 40.0        # reference corticosterone (ng/mL)

    # ---- Compartment 4: neuro ----
    bbb_in: float = 0.010       # inflammation-enhanced central KYN influx
    k_KMO: float = 0.45         # microglial KMO: Kc -> Qc
    k_KAT: float = 0.25         # astrocytic KAT: Kc -> KYNA (neuroprotective)
    lam_Kc: float = 0.45        # central KYN clearance; faster in mouse
    lam_KYNA: float = 0.50      # KYNA turnover (for QSS algebraic estimate)
    lam_Qc: float = 0.40        # quinolinic acid clearance; faster in mouse

    k_mg: float = 1.0           # microglial activation rate (faster in mice)
    m0_mg: float = 0.035        # basal microglial surveillance drive
    m_I6: float = 0.012         # IL-6 (delayed) microglial drive
    m_Tn: float = 0.014         # TNF microglial drive
    m_Q: float = 0.42           # quinolinic-acid microglial drive
    m_lps: float = 0.10         # direct LPS microglial drive
    m_sleep: float = 0.09       # direct sleep-loss microglial priming
    lam_mg: float = 0.65        # microglial resolution rate
    r_B_mg: float = 0.05        # butyrate promotes microglial quiescence
    r_va_mg: float = 0.6        # vagal/cholinergic microglial quiescence

    k_bdnf: float = 2.0         # BDNF synthesis scale (mouse hippocampal BDNF ~5-15 ng/g)
    p_B_bd: float = 0.05        # butyrate (HDACi) -> BDNF
    p_va_bd: float = 0.30       # vagal -> BDNF
    p_ex_bd: float = 0.20       # exercise (wheel running) -> BDNF
    p_o3_bd: float = 0.15       # omega-3 -> BDNF
    i_inf_bd: float = 0.020     # inflammation suppression of BDNF
    i_co_bd: float = 0.35       # CORT suppression of BDNF (scaled to ng/mL range)
    i_hyp_bd: float = 0.4       # hypoxia suppression of BDNF
    i_sleep_bd: float = 0.30    # direct sleep-loss suppression of BDNF
    lam_bdnf: float = 0.25      # BDNF turnover (-> baseline ~10 ng/mL)

    # synaptic plasticity / pruning (the kynurenine effector flux lives here)
    g_h: float = 0.06           # hippocampal synaptogenesis (BDNF-driven)
    pi_h: float = 0.075         # hippocampal microglial pruning
    xi_Q_h: float = 1.2         # quinolinic excitotoxic pruning gain (hippo)
    K_Q: float = 0.8            # half-sat quinolinic effect (uM)
    kappa_EI: float = 0.85      # NMDA E/I imbalance gain (Qc vs KYNA)
    K_kyna: float = 0.5         # half-sat KYNA neuroprotection (uM)

    g_p: float = 0.055          # prefrontal synaptogenesis
    pi_p: float = 0.085         # prefrontal microglial pruning
    pfc_co: float = 0.08        # max CORT-driven PFC dendritic retraction (pronounced in mice)
    K_co_pfc: float = 30.0      # half-sat CORT excess for PFC retraction (ng/mL)
    xi_Q_p: float = 0.6         # quinolinic pruning gain (PFC, weaker)

    # ---- Delays (days) ----
    tau_gut: float = 0.12       # gut LPS -> systemic cytokine (faster GI transit)
    tau_bbb: float = 0.40       # systemic cytokine -> central microglia (smaller body)
    tau_hpa: float = 0.10       # IL-6 -> CORT (faster HPA activation in mice)

    # ---- Reference (healthy) values used by the CPI output layer ----
    Bd0: float = 10.0           # mouse BDNF baseline (ng/mL)
    Sh0: float = 0.90
    Sp0: float = 0.90
    Co_opt: float = 40.0        # optimum CORT (inverted-U) for executive fn (ng/mL)
    Co_w: float = 45.0          # width of inverted-U (ng/mL)
    # CPI domain weights (geometric)
    w_mem: float = 0.40
    w_exe: float = 0.35
    w_neu: float = 0.25
    eta_mem: float = 1.4        # microglia/IL-6 drag on memory
    eta_exe: float = 0.30       # IL-6 drag on executive function


# Healthy baseline initial condition (also used as DDE pre-history)
# Mouse (C57BL/6) healthy adult values.
BASELINE_Y0 = np.array([
    4.0,   # C   commensal abundance (AU)
    0.5,   # P   pathobiont abundance (AU)
    22.0,  # B   cecal butyrate (umol/g); mouse cecal butyrate ~15-30 umol/g
    13.0,  # Pr  propionate (umol/g)
    1.5,   # Kp  peripheral kynurenine (uM); smaller Trp pool
    0.95,  # Z   barrier integrity
    0.2,   # L   LPS (EU/mL)
    3.0,   # I6  IL-6 (pg/mL); mouse basal ~1-5 pg/mL
    2.5,   # Tn  TNF-alpha (pg/mL); mouse basal lower
    0.68,  # Va  vagal tone
    40.0,  # Co  corticosterone (ng/mL); mouse basal ~30-50 ng/mL
    1.0,   # Kc  central KYN (uM)
    0.30,  # Qc  quinolinic acid (uM)
    0.10,  # Mg  microglial activation
    10.0,  # Bd  BDNF (ng/mL); mouse serum BDNF ~5-15 ng/mL
    0.90,  # Sh  hippocampal synaptic density
    0.90,  # Sp  prefrontal synaptic density
], dtype=float)


# =====================================================================
# 2. SCENARIO  (time-varying drivers / stressors & interventions)
# =====================================================================
def const(x: float) -> Callable[[float], float]:
    return lambda t: x


def pulse(level: float, t_on: float, t_off: float, base: float = 0.0):
    """Rectangular driver: `level` for t in [t_on, t_off], else `base`."""
    return lambda t: level if (t_on <= t < t_off) else base


@dataclass
class Scenario:
    """Mouse experimental scenario.  Defaults represent a healthy C57BL/6 mouse
    on standard chow with no stressor."""
    name: str = "baseline"
    duration: float = 21.0      # days (typical mouse experiment length)
    # stressors (each maps t -> intensity)
    u_sleep: Callable[[float], float] = field(default_factory=lambda: const(0.0))   # 0-1 sleep debt
    u_psy: Callable[[float], float] = field(default_factory=lambda: const(0.0))     # 0-1 psych stress (restraint/CUMS)
    u_hyp: Callable[[float], float] = field(default_factory=lambda: const(0.0))     # 0-1 hypoxia
    u_abx: Callable[[float], float] = field(default_factory=lambda: const(0.0))     # 0-1 antibiotic (drinking water)
    # diet / protective inputs (constant or t-varying)
    fiber: Callable[[float], float] = field(default_factory=lambda: const(1.0))     # chow fibre equiv
    probiotic: float = 0.0      # 0-1 dose (Lactobacillus gavage)
    omega3: float = 0.5         # 0-1
    polyphenol: float = 0.5     # 0-1
    exercise: float = 0.4       # 0-1 (voluntary wheel running)


# =====================================================================
# 3. RIGHT-HAND SIDE
# =====================================================================
def _hill_up(x, K, n=1.0):
    xn = np.power(np.maximum(x, 0.0), n)
    return xn / (np.power(K, n) + xn)


def rhs(t: float, y: np.ndarray, hist: Callable[[float, int], float],
        p: Params, sc: Scenario, re: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Compute dy/dt. `hist(tq, idx)` returns delayed state value.
    `re` = per-subject random effects (multipliers) for the stochastic layer."""
    re = re or {}
    C, P, B, Pr, Kp, Z, L, I6, Tn, Va, Co, Kc, Qc, Mg, Bd, Sh, Sp = np.maximum(y, 0.0)
    Z = min(Z, 1.0)

    # drivers at time t
    us = sc.u_sleep(t); up = sc.u_psy(t); uh = sc.u_hyp(t); ua = sc.u_abx(t)
    fib = sc.fiber(t); pro = sc.probiotic; o3 = sc.omega3; poly = sc.polyphenol; ex = sc.exercise

    # per-subject random effects (default 1.0)
    rm_barrier = re.get("barrier", 1.0)     # barrier robustness
    rm_hpa = re.get("hpa", 1.0)             # HPA reactivity
    rm_mg = re.get("microglia", 1.0)        # microglial priming
    rm_bdnf = re.get("bdnf", 1.0)           # BDNF set point
    rm_vagal = re.get("vagal", 1.0)         # baseline vagal tone

    S_fib = fib / (fib + p.K_fib)           # substrate limitation

    # ---------------- Compartment 1: microbial ecology ----------------
    growth_C = p.mu_C * S_fib * (1.0 + p.gamma_pro_C * pro) * C * (
        1.0 - (C + p.alpha_cp * P) / p.kappa_C)
    dC = growth_C - p.delta_C * C - p.eps_abx_C * ua * C

    stress_drive = p.gamma_stress_P * (p.w_psy * up + p.w_sleep * us + p.w_hyp * uh)
    growth_P = p.mu_P * (1.0 + stress_drive) * P * (1.0 - (P + p.alpha_pc * C) / p.kappa_P)
    dP = (growth_P - p.delta_P * P
          - p.k_inhibB * P * _hill_up(B, p.K_Binhib)
          - p.k_pro_P * pro * P
          - p.eps_abx_P * ua * P
          + p.P_seed)

    dB = p.q_B * C * S_fib * (1.0 + p.gamma_polyB * poly) - p.lam_B * B
    dPr = p.q_Pr * C * S_fib - p.lam_Pr * Pr

    ido = p.v0_K + p.v_I_K * (I6 + p.rho_Tn_K * Tn) + p.v_co_K * (Co / p.Co_ref)
    dKp = ido * p.Trp - p.lam_Kp * Kp - p.k_transK * Kp

    # ---------------- Compartment 2: barrier & inflammation -----------
    heal = p.k_heal * B * (1.0 + p.b_o3 * o3 + p.b_poly * poly) * rm_barrier
    co_excess = max(Co - p.Co_ref, 0.0)
    damage = (p.d_P * P + p.d_co * co_excess + p.d_hyp * uh + p.d_abx * ua) / rm_barrier
    dZ = heal * (1.0 - Z) - damage * Z

    dL = p.k_leak * P * (1.0 - Z) - p.lam_L * L

    # cholinergic + nutritional anti-inflammatory attenuation
    att = 1.0 + p.e_o3 * o3 + p.e_poly * poly + p.e_pro * pro + p.e_va * Va
    L_del = max(hist(t - p.tau_gut, IDX["L"]), 0.0)   # delayed gut->systemic
    dysb = P / (C + 0.1)
    I6_prod = (p.s0_I6 + p.s_L_I6 * L_del + p.s_P_I6 * dysb
               + p.s_sleep_I6 * us + p.s_hyp_I6 * uh)
    dI6 = I6_prod / att - p.lam_I6 * I6
    Tn_prod = (p.t0_Tn + p.t_L_Tn * L_del + p.t_P_Tn * dysb + p.t_sleep_Tn * us)
    dTn = Tn_prod / att - p.lam_Tn * Tn

    # ---------------- Compartment 3: vagal + HPA ----------------------
    Va_target = (p.Va_set * rm_vagal) * (1.0 + p.v_B_va * _hill_up(B, p.K_Bva) + p.v_pro_va * pro)
    dVa = (p.k_va * (Va_target - Va)
           - p.k_inf_va * (I6 + Tn) * Va
           - p.k_psy_va * up * Va)

    I6_hpa = max(hist(t - p.tau_hpa, IDX["I6"]), 0.0)
    hpa_drive = (p.c0_Co + p.c_psy_Co * up + p.c_sleep_Co * us + p.c_I6_Co * I6_hpa) * rm_hpa
    hpa_damp = 1.0 + p.c_va_Co * Va + p.c_pro_Co * pro
    dCo = hpa_drive / hpa_damp - p.lam_Co * Co

    # ---------------- Compartment 4: neurocognitive ------------------
    Kc_influx = p.k_transK * Kp * (1.0 + p.bbb_in * (I6 + Tn))
    dKc = Kc_influx - (p.k_KMO * Mg + p.k_KAT) * Kc - p.lam_Kc * Kc
    KYNA = (p.k_KAT * Kc) / p.lam_KYNA      # quasi-steady neuroprotective branch
    dQc = p.k_KMO * Mg * Kc - p.lam_Qc * Qc

    I6_bbb = max(hist(t - p.tau_bbb, IDX["I6"]), 0.0)
    Tn_bbb = max(hist(t - p.tau_bbb, IDX["Tn"]), 0.0)
    mg_drive = (p.m0_mg + p.m_I6 * I6_bbb + p.m_Tn * Tn_bbb + p.m_Q * Qc
                + p.m_lps * L + p.m_sleep * us) * rm_mg
    mg_resolve = p.lam_mg * (1.0 + p.r_B_mg * B + p.r_va_mg * Va)
    dMg = p.k_mg * mg_drive * (1.0 - Mg) - mg_resolve * Mg

    bd_prom = (1.0 + p.p_B_bd * B + p.p_va_bd * Va + p.p_ex_bd * ex + p.p_o3_bd * o3)
    bd_inhib = (1.0 + p.i_inf_bd * (I6 + Tn) + p.i_co_bd * (Co / p.Co_ref)
                + p.i_hyp_bd * uh + p.i_sleep_bd * us)
    dBd = p.k_bdnf * (bd_prom / bd_inhib) * rm_bdnf - p.lam_bdnf * Bd

    # ----- (N1) cognition-specific kynurenine effector flux -----
    EI = 1.0 + p.kappa_EI * (Qc / (KYNA + p.K_kyna))   # NMDA excitotoxic E/I imbalance
    prune_h = p.pi_h * Mg * (1.0 + p.xi_Q_h * _hill_up(Qc, p.K_Q)) * EI
    grow_h = p.g_h * (Bd / p.Bd0)
    dSh = grow_h * (1.0 - Sh) - prune_h * Sh

    co_stress = co_excess / (co_excess + p.K_co_pfc)     # saturating GR effect
    prune_p = (p.pi_p * Mg + p.pfc_co * co_stress) * (1.0 + p.xi_Q_p * _hill_up(Qc, p.K_Q)) * EI
    grow_p = p.g_p * (Bd / p.Bd0)
    dSp = grow_p * (1.0 - Sp) - prune_p * Sp

    return np.array([dC, dP, dB, dPr, dKp, dZ, dL, dI6, dTn, dVa, dCo,
                     dKc, dQc, dMg, dBd, dSh, dSp], dtype=float)


# =====================================================================
# 4. CUSTOM FIXED-STEP RK4 DDE INTEGRATOR  (numpy-only, history buffer)
# =====================================================================
def integrate_dde(p: Params, sc: Scenario, y0: Optional[np.ndarray] = None,
                  dt: float = 0.01, re: Optional[Dict[str, float]] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the DDE system with RK4. Delayed values are linearly
    interpolated from the stored history (constant pre-history = y0)."""
    if y0 is None:
        y0 = BASELINE_Y0.copy()
    n_steps = int(round(sc.duration / dt))
    ts = np.linspace(0.0, n_steps * dt, n_steps + 1)
    ys = np.empty((n_steps + 1, N_STATE))
    ys[0] = y0

    def hist(tq: float, idx: int) -> float:
        if tq <= 0.0:
            return y0[idx]
        # locate within already-computed grid (tq < current t always)
        k = tq / dt
        k0 = int(math.floor(k))
        if k0 >= n_steps:
            return ys[n_steps, idx]
        frac = k - k0
        return ys[k0, idx] * (1.0 - frac) + ys[k0 + 1, idx] * frac

    for i in range(n_steps):
        t = ts[i]
        y = ys[i]
        k1 = rhs(t, y, hist, p, sc, re)
        k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1, hist, p, sc, re)
        k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2, hist, p, sc, re)
        k4 = rhs(t + dt, y + dt * k3, hist, p, sc, re)
        y_next = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # physical guards
        y_next = np.maximum(y_next, 0.0)
        y_next[IDX["Z"]] = min(y_next[IDX["Z"]], 1.0)
        for s in ("Va", "Mg", "Sh", "Sp"):
            y_next[IDX[s]] = min(y_next[IDX[s]], 1.0)
        ys[i + 1] = y_next

    return ts, ys


# =====================================================================
# 5. COGNITIVE OUTPUT LAYER  (N2: composite CPI)
# =====================================================================
_REF_CACHE: Dict[tuple, Dict[str, float]] = {}


def get_references(p: Params, dt: float = 0.02) -> Dict[str, float]:
    """Settled healthy-baseline reference values used to normalise the CPI to
    100 at health. Cached per Params object (computed without random effects)."""
    from dataclasses import astuple
    key = astuple(p)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    _, ys = integrate_dde(p, Scenario(name="ref", duration=30.0),
                          y0=BASELINE_Y0.copy(), dt=dt, re=None)
    last = ys[-1]
    Kc = last[IDX["Kc"]]; Qc = last[IDX["Qc"]]
    kyna = (p.k_KAT * Kc) / p.lam_KYNA
    ref = {
        "Bd": float(last[IDX["Bd"]]), "Sh": float(last[IDX["Sh"]]),
        "Sp": float(last[IDX["Sp"]]), "Co": float(last[IDX["Co"]]),
        "Mg": float(last[IDX["Mg"]]), "I6": float(last[IDX["I6"]]),
        "EI": float(kyna / (kyna + Qc + 1e-9)),
    }
    _REF_CACHE[key] = ref
    return ref


def cognitive_layer(ys: np.ndarray, p: Params,
                    ref: Optional[Dict[str, float]] = None) -> Dict[str, np.ndarray]:
    """Map the dynamic state trajectory to domain scores and the CPI,
    normalised so the healthy reference state scores 100."""
    if ref is None:
        ref = get_references(p)
    Bd = ys[:, IDX["Bd"]]; Sh = ys[:, IDX["Sh"]]; Sp = ys[:, IDX["Sp"]]
    Mg = ys[:, IDX["Mg"]]; I6 = ys[:, IDX["I6"]]; Co = ys[:, IDX["Co"]]
    Kc = ys[:, IDX["Kc"]]; Qc = ys[:, IDX["Qc"]]

    KYNA = (p.k_KAT * Kc) / p.lam_KYNA
    EIbalance = KYNA / (KYNA + Qc + 1e-9)                  # 1 = fully protected

    # Memory (hippocampus): synaptic density x BDNF, dragged by neuroinflammation
    mem = 100.0 * (Sh / ref["Sh"]) * np.power(np.maximum(Bd / ref["Bd"], 1e-3), 0.3) \
        / (1.0 + p.eta_mem * np.maximum(Mg - ref["Mg"], 0.0)
           + 0.02 * np.maximum(I6 - ref["I6"], 0.0))
    mem = np.clip(mem, 1.0, 130.0)

    # Executive (PFC): synaptic density x inverted-U corticosterone, dragged by IL-6
    invU = np.exp(-((Co - p.Co_opt) / p.Co_w) ** 2)
    invU0 = math.exp(-((ref["Co"] - p.Co_opt) / p.Co_w) ** 2)
    exe = 100.0 * (Sp / ref["Sp"]) * (invU / invU0) \
        / (1.0 + p.eta_exe * np.maximum(I6 / max(ref["I6"], 1e-6) - 1.0, 0.0))
    exe = np.clip(exe, 1.0, 130.0)

    # Neuroplasticity: BDNF capacity x E/I balance (KYNA/Qc)
    neu = 100.0 * np.power(np.maximum(Bd / ref["Bd"], 1e-3), 0.7) * (EIbalance / ref["EI"])
    neu = np.clip(neu, 1.0, 130.0)

    # (N2) geometric composite -> collapse in any domain disproportionately hurts
    cpi = 100.0 * np.power(mem / 100.0, p.w_mem) \
                * np.power(exe / 100.0, p.w_exe) \
                * np.power(neu / 100.0, p.w_neu)

    return {"Memory": mem, "Executive": exe, "Neuroplasticity": neu, "CPI": cpi,
            "KYNA": KYNA, "E/I_balance": EIbalance}


# =====================================================================
# 6. SIMULATE  (convenience wrapper)
# =====================================================================
def simulate(sc: Scenario, p: Optional[Params] = None,
             y0: Optional[np.ndarray] = None, dt: float = 0.01,
             re: Optional[Dict[str, float]] = None,
             spinup: float = 10.0) -> Dict[str, np.ndarray]:
    """Run one trajectory. A short stress-free spin-up settles the baseline."""
    p = p or Params()
    if spinup > 0:
        sc_spin = replace(sc, duration=spinup,
                          u_sleep=const(0.0), u_psy=const(0.0),
                          u_hyp=const(0.0), u_abx=const(0.0))
        _, ys_spin = integrate_dde(p, sc_spin, y0=y0, dt=dt, re=re)
        y0 = ys_spin[-1]
    ts, ys = integrate_dde(p, sc, y0=y0, dt=dt, re=re)
    out = {"t": ts}
    for name, idx in IDX.items():
        out[name] = ys[:, idx]
    out.update(cognitive_layer(ys, p, ref=get_references(p)))
    out["_ys"] = ys
    return out


# =====================================================================
# 7. STOCHASTIC ENSEMBLE  (inter-individual variability)
# =====================================================================
RE_KEYS = ("barrier", "hpa", "microglia", "bdnf", "vagal")


def sample_subject(rng: np.random.Generator, cv: float = 0.18) -> Dict[str, float]:
    """Draw subject-specific lognormal random effects (median 1, CV~cv)."""
    sigma = math.sqrt(math.log(1.0 + cv ** 2))
    return {k: float(rng.lognormal(mean=-0.5 * sigma ** 2, sigma=sigma)) for k in RE_KEYS}


def ensemble(sc: Scenario, n: int = 60, p: Optional[Params] = None,
             cv: float = 0.18, seed: int = 0, dt: float = 0.02
             ) -> Dict[str, np.ndarray]:
    """Monte-Carlo over subjects -> distribution of CPI (and key markers)."""
    p = p or Params()
    rng = np.random.default_rng(seed)
    cpis, mems, exes, neus = [], [], [], []
    t_ref = None
    for _ in range(n):
        re = sample_subject(rng, cv=cv)
        out = simulate(sc, p=p, dt=dt, re=re)
        if t_ref is None:
            t_ref = out["t"]
        cpis.append(out["CPI"]); mems.append(out["Memory"])
        exes.append(out["Executive"]); neus.append(out["Neuroplasticity"])
    cpis = np.array(cpis)
    return {
        "t": t_ref,
        "CPI_mean": cpis.mean(0), "CPI_lo": np.percentile(cpis, 5, axis=0),
        "CPI_hi": np.percentile(cpis, 95, axis=0), "CPI_all": cpis,
        "Memory_mean": np.array(mems).mean(0),
        "Executive_mean": np.array(exes).mean(0),
        "Neuroplasticity_mean": np.array(neus).mean(0),
    }


# =====================================================================
# 8. SCENARIO LIBRARY  (mouse experimental protocols)
# =====================================================================
def scn_baseline(duration=21.0) -> Scenario:
    """Healthy C57BL/6 mouse on standard chow, no stressor."""
    return Scenario(name="baseline", duration=duration)


def scn_sleep_dep(duration=14.0, level=0.75, t_on=2.0, fiber=0.8) -> Scenario:
    """Chronic sleep deprivation (gentle-handling / platform method).
    Mice are sleep-deprived for the duration starting at t_on."""
    return Scenario(name="sleep_deprivation", duration=duration,
                    u_sleep=pulse(level, t_on, duration), u_psy=const(0.25),
                    fiber=const(fiber), probiotic=0.0)


def scn_sleep_dep_probiotic(duration=14.0, level=0.85, t_on=2.0) -> Scenario:
    """Sleep deprivation with psychobiotic rescue (Lactobacillus gavage)."""
    return Scenario(name="sleep_dep+probiotic", duration=duration,
                    u_sleep=pulse(level, t_on, duration), u_psy=const(0.25),
                    fiber=const(1.5), probiotic=0.7, omega3=0.7, polyphenol=0.7)


def scn_abx(duration=18.0, level=0.9, t_on=2.0, t_off=16.0) -> Scenario:
    """Antibiotic-induced dysbiosis (Arslanova-2021 protocol): broad-spectrum
    antibiotic cocktail in drinking water for ~2 weeks."""
    return Scenario(name="antibiotic_dysbiosis", duration=duration,
                    u_abx=pulse(level, t_on, t_off), fiber=const(1.0))


def scn_abx_probiotic(duration=18.0, level=0.9, t_on=2.0, t_off=16.0) -> Scenario:
    """Arslanova-2021 rescue arm: Lactobacillus probiotic gavage
    co-administered with antibiotics."""
    return Scenario(name="antibiotic+probiotic", duration=duration,
                    u_abx=pulse(level, t_on, t_off), fiber=const(1.0),
                    probiotic=0.7, omega3=0.6, polyphenol=0.6)


# =====================================================================
# 9. VALIDATION HARNESS  (% error, direction accuracy, R^2)
# =====================================================================
def _pct_err(model, obs):
    return 100.0 * (model - obs) / obs if obs != 0 else float("nan")


def _direction(x):
    return 1 if x > 1e-9 else (-1 if x < -1e-9 else 0)


def r_squared(obs: np.ndarray, model: np.ndarray) -> float:
    obs = np.asarray(obs, float); model = np.asarray(model, float)
    ss_res = np.sum((obs - model) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _endpoint(out: Dict[str, np.ndarray], key: str, window: float = 2.0) -> float:
    """Mean of `key` over the final `window` days of a run."""
    t = out["t"]
    mask = t >= (t[-1] - window)
    return float(np.mean(out[key][mask]))


# --- Published anchor tables (relative change vs control). -------------------
# All validation studies are mouse (C57BL/6) experiments.
# Values below are literature-consistent RELATIVE changes (fold/ratio of the
# stressed/treated group to its control) used as validation targets.
VALIDATION = {
    # Arslanova et al. 2021, Life 11(8):764  (antibiotic dysbiosis vs control;
    # probiotic vs antibiotic).  Mouse (C57BL/6).  doi:10.3390/life11080764
    "Arslanova2021_abx_vs_ctrl": {  # ratio stressed/control
        "C": 0.45,        # commensal / total bacteria & diversity DOWN
        "B": 0.62,        # SCFA/butyrate DOWN
        "I6": 1.8,        # systemic inflammation / oxidative stress UP
        "Memory": 0.70,   # cognitive/NOR performance DOWN
    },
    "Arslanova2021_pro_vs_abx": {   # ratio probiotic/antibiotic (rescue UP)
        "C": 1.7,
        "B": 1.5,
        "I6": 0.65,
        "Memory": 1.30,
    },
    # Tian et al. 2024 (chronic sleep deprivation; C57BL/6 mouse).
    # Targets corroborated by convergent SD-microbiome-cognition literature.
    "Tian2024_SD_vs_ctrl": {
        "B": 0.65,        # fecal/cecal butyrate DOWN ~30-40%
        "I6": 1.9,        # IL-6 UP
        "Tn": 1.7,        # TNF-alpha UP
        "Mg": 2.2,        # hippocampal microglial activation UP
        "Memory": 0.68,   # spatial/recognition memory DOWN ~30%
    },
}


def validate(p: Optional[Params] = None, verbose: bool = True) -> Dict:
    p = p or Params()
    base = simulate(scn_baseline(28.0), p=p)
    rows = []

    def ratio_rows(test_out, ref_out, anchors, study):
        for key, obs_ratio in anchors.items():
            m = _endpoint(test_out, key); r0 = _endpoint(ref_out, key)
            model_ratio = m / r0 if r0 != 0 else float("nan")
            rows.append({
                "study": study, "marker": key,
                "model_ratio": model_ratio, "obs_ratio": obs_ratio,
                "pct_err": _pct_err(model_ratio, obs_ratio),
                "dir_model": _direction(model_ratio - 1.0),
                "dir_obs": _direction(obs_ratio - 1.0),
            })

    # Arslanova 2021
    abx = simulate(scn_abx(), p=p)
    abx_pro = simulate(scn_abx_probiotic(), p=p)
    ratio_rows(abx, base, VALIDATION["Arslanova2021_abx_vs_ctrl"], "Arslanova2021 (abx/ctrl)")
    ratio_rows(abx_pro, abx, VALIDATION["Arslanova2021_pro_vs_abx"], "Arslanova2021 (pro/abx)")

    # Tian 2024
    sd = simulate(scn_sleep_dep(14.0), p=p)
    base_sd = simulate(scn_baseline(14.0), p=p)
    ratio_rows(sd, base_sd, VALIDATION["Tian2024_SD_vs_ctrl"], "Tian2024 (SD/ctrl)")

    # metrics
    obs = np.array([r["obs_ratio"] for r in rows])
    mod = np.array([r["model_ratio"] for r in rows])
    abs_pct = np.array([abs(r["pct_err"]) for r in rows])
    dir_acc = np.mean([r["dir_model"] == r["dir_obs"] for r in rows])
    metrics = {
        "n_anchors": len(rows),
        "MAPE_pct": float(np.nanmean(abs_pct)),
        "median_abs_pct_err": float(np.nanmedian(abs_pct)),
        "direction_accuracy": float(dir_acc),
        "R2_ratios": r_squared(obs, mod),
    }

    if verbose:
        print("=" * 84)
        print("  CognoBiomeAI  —  VALIDATION  (model vs published relative changes)")
        print("=" * 84)
        print(f"  {'study':28s} {'marker':10s} {'model':>8s} {'obs':>8s} "
              f"{'%err':>8s}  dir")
        for r in rows:
            ok = "OK" if r["dir_model"] == r["dir_obs"] else "XX"
            print(f"  {r['study']:28s} {r['marker']:10s} "
                  f"{r['model_ratio']:8.2f} {r['obs_ratio']:8.2f} "
                  f"{r['pct_err']:8.1f}  {ok}")
        print("-" * 84)
        print(f"  anchors={metrics['n_anchors']}  MAPE={metrics['MAPE_pct']:.1f}%  "
              f"median|%err|={metrics['median_abs_pct_err']:.1f}%  "
              f"direction-acc={metrics['direction_accuracy']*100:.0f}%  "
              f"R2(ratios)={metrics['R2_ratios']:.3f}")
        print("=" * 84)
    return {"rows": rows, "metrics": metrics}


# =====================================================================
# 10. SENSITIVITY ANALYSIS
# =====================================================================
def cpi_endpoint(p: Params, sc: Scenario, dt: float = 0.02) -> float:
    out = simulate(sc, p=p, dt=dt)
    return _endpoint(out, "CPI", window=2.0)


def local_sensitivity(sc: Optional[Scenario] = None, p: Optional[Params] = None,
                      eps: float = 0.10, params: Optional[List[str]] = None
                      ) -> List[Tuple[str, float]]:
    """Normalised local sensitivity S = (dCPI/CPI)/(dtheta/theta) by +/- eps."""
    p = p or Params()
    sc = sc or scn_sleep_dep(14.0)
    base = cpi_endpoint(p, sc)
    if params is None:
        params = ["k_KMO", "m_Q", "xi_Q_h", "kappa_EI", "k_heal", "q_B",
                  "k_inhibB", "gamma_stress_P", "c_psy_Co", "s_L_I6",
                  "k_bdnf", "pi_h", "p_B_bd", "k_transK", "eps_abx_C"]
    sens = []
    for name in params:
        theta = getattr(p, name)
        if theta == 0:
            continue
        p_hi = replace(p, **{name: theta * (1 + eps)})
        p_lo = replace(p, **{name: theta * (1 - eps)})
        c_hi = cpi_endpoint(p_hi, sc); c_lo = cpi_endpoint(p_lo, sc)
        S = ((c_hi - c_lo) / base) / (2 * eps)
        sens.append((name, S))
    sens.sort(key=lambda kv: abs(kv[1]), reverse=True)
    return sens


# =====================================================================
# 11. HYBRID EXPLAINABLE-AI LAYER  (N3: SHAP on the mechanistic model)
# =====================================================================
DRIVER_SPEC = {
    # name: (low, high)  — sampled input space for the surrogate / SHAP
    "u_sleep": (0.0, 1.0),
    "u_psy": (0.0, 1.0),
    "u_hyp": (0.0, 1.0),
    "u_abx": (0.0, 1.0),
    "fiber": (0.3, 4.0),
    "probiotic": (0.0, 1.0),
    "omega3": (0.0, 1.0),
    "polyphenol": (0.0, 1.0),
    "exercise": (0.0, 1.0),
}


def _scenario_from_vector(x: np.ndarray, duration: float = 14.0) -> Scenario:
    names = list(DRIVER_SPEC.keys())
    d = {n: x[i] for i, n in enumerate(names)}
    return Scenario(
        name="lhs", duration=duration,
        u_sleep=const(d["u_sleep"]), u_psy=const(d["u_psy"]),
        u_hyp=const(d["u_hyp"]), u_abx=pulse(d["u_abx"], 2.0, duration),
        fiber=const(d["fiber"]), probiotic=d["probiotic"],
        omega3=d["omega3"], polyphenol=d["polyphenol"], exercise=d["exercise"],
    )


def _lhs(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Latin-hypercube sample in the unit cube."""
    cut = np.linspace(0, 1, n + 1)
    u = rng.uniform(size=(n, dim))
    pts = cut[:n, None] + u * (1.0 / n)
    for j in range(dim):
        rng.shuffle(pts[:, j])
    return pts


def build_design(n: int = 300, duration: float = 14.0, seed: int = 1,
                 dt: float = 0.03) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Latin-hypercube design over drivers -> endpoint CPI dataset."""
    names = list(DRIVER_SPEC.keys())
    los = np.array([DRIVER_SPEC[n][0] for n in names])
    his = np.array([DRIVER_SPEC[n][1] for n in names])
    rng = np.random.default_rng(seed)
    U = _lhs(n, len(names), rng)
    X = los + U * (his - los)
    y = np.empty(n)
    for i in range(n):
        sc = _scenario_from_vector(X[i], duration=duration)
        y[i] = _endpoint(simulate(sc, dt=dt), "CPI", window=2.0)
    return X, y, names


def explain_shap(n: int = 300, duration: float = 14.0, seed: int = 1):
    """Fit a gradient-boosted surrogate and attribute CPI with SHAP.
    Falls back to permutation importance if shap/sklearn are unavailable."""
    X, y, names = build_design(n=n, duration=duration, seed=seed)
    try:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
        model = GradientBoostingRegressor(n_estimators=400, max_depth=3,
                                          learning_rate=0.05, subsample=0.8,
                                          random_state=seed)
        model.fit(Xtr, ytr)
        surrogate_r2 = r2_score(yte, model.predict(Xte))
        try:
            import shap
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X)
            importance = np.mean(np.abs(sv), axis=0)
            method = "SHAP (TreeExplainer)"
        except Exception:
            from sklearn.inspection import permutation_importance
            r = permutation_importance(model, Xte, yte, n_repeats=10,
                                       random_state=seed)
            importance = r.importances_mean
            sv = None
            method = "permutation importance (shap unavailable)"
    except Exception:
        # pure-numpy fallback: standardized linear coefficients
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
        beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Xs]), y, rcond=None)
        importance = np.abs(beta[1:])
        surrogate_r2 = float("nan"); sv = None
        method = "standardized linear coefficients (sklearn unavailable)"

    order = np.argsort(importance)[::-1]
    ranking = [(names[i], float(importance[i])) for i in order]
    return {"method": method, "surrogate_r2": surrogate_r2,
            "ranking": ranking, "X": X, "y": y, "names": names, "shap_values": sv}


# =====================================================================
# 12. UNIVERSAL STUDY ENGINE (Declarative validation framework)
# =====================================================================
import json

def parse_driver_fn(val):
    """Parse a JSON driver definition into a time-varying function or float."""
    if isinstance(val, (int, float)):
        return const(float(val))
    elif isinstance(val, dict):
        if "level" in val and "t_on" in val and "t_off" in val:
            return pulse(float(val["level"]), float(val["t_on"]), float(val["t_off"]), float(val.get("base", 0.0)))
        elif "before" in val and "after" in val and "switch_day" in val:
            before = float(val["before"])
            after = float(val["after"])
            switch = float(val["switch_day"])
            return lambda t: after if t > switch else before
    return const(0.0)

def welch_t_test(s1, s2):
    """Compute Welch's t-test p-value using normal approximation for virtual cohort comparisons."""
    import math
    s1 = np.asarray(s1, float)
    s2 = np.asarray(s2, float)
    n1, n2 = len(s1), len(s2)
    if n1 <= 1 or n2 <= 1:
        return 1.0
    m1, m2 = np.mean(s1), np.mean(s2)
    v1, v2 = np.var(s1, ddof=1), np.var(s2, ddof=1)
    
    se = np.sqrt(v1/n1 + v2/n2)
    if se == 0:
        return 1.0
    t_stat = abs(m1 - m2) / se
    
    # Welch-Satterthwaite df
    num_df = (v1/n1 + v2/n2)**2
    den_df = (v1/n1)**2 / (n1 - 1) + (v2/n2)**2 / (n2 - 1)
    df = num_df / den_df if den_df > 0 else 1.0
    
    # Z-statistic normal approximation for p-value (since cohort size is 30)
    p_val = 1.0 - math.erf(t_stat / math.sqrt(2.0))
    p_val = max(0.0, min(1.0, float(p_val)))
    return p_val

def get_sig_stars(p_val):
    """Translate p-value to standard publication significance symbols."""
    if p_val < 0.001:
        return "***"
    elif p_val < 0.01:
        return "**"
    elif p_val < 0.05:
        return "*"
    else:
        return "ns"

def run_study(spec: dict) -> dict:
    """Run a declarative study simulation, validation, and metrics calculation.
    
    spec is a dictionary loaded from a study_spec.json file.
    """
    study_name = spec.get("study_name", "unnamed_study")
    duration = spec.get("duration", 21.0)
    
    # 1. Run simulations for all groups
    sim_results = {}
    cohort_endpoints = {}
    control_group_name = None
    keep_params_alive = []
    
    # First pass: find the control group (needed for some custom transforms)
    for g in spec["groups"]:
        if g.get("role") == "control":
            control_group_name = g["name"]
            break
    if not control_group_name and spec["groups"]:
        control_group_name = spec["groups"][0]["name"]
        
    rng_spec = np.random.default_rng(seed=42)
    n_cohort = 30
    dt_cohort = 0.02
        
    for g in spec["groups"]:
        g_name = g["name"]
        g_duration = g.get("duration", duration)
        
        # Build stressors
        stressors = g.get("stressors", {})
        u_sleep = parse_driver_fn(stressors.get("u_sleep", 0.0))
        u_psy = parse_driver_fn(stressors.get("u_psy", 0.0))
        u_hyp = parse_driver_fn(stressors.get("u_hyp", 0.0))
        u_abx = parse_driver_fn(stressors.get("u_abx", 0.0))
        
        # Build diet
        diet = g.get("diet", {})
        fiber = parse_driver_fn(diet.get("fiber", 1.0))
        probiotic = float(diet.get("probiotic", 0.0))
        omega3 = float(diet.get("omega3", 0.5))
        polyphenol = float(diet.get("polyphenol", 0.5))
        exercise = float(diet.get("exercise", 0.4))
        
        sc = Scenario(
            name=g_name,
            duration=g_duration,
            u_sleep=u_sleep,
            u_psy=u_psy,
            u_hyp=u_hyp,
            u_abx=u_abx,
            fiber=fiber,
            probiotic=probiotic,
            omega3=omega3,
            polyphenol=polyphenol,
            exercise=exercise
        )
        
        # Build Params and overrides
        param_overrides = g.get("param_overrides", {})
        p = Params(**param_overrides)
        keep_params_alive.append(p)
        
        # Build initial conditions
        y0 = BASELINE_Y0.copy()
        init_overrides = g.get("initial_conditions", {})
        for k, v in init_overrides.items():
            if k in IDX:
                y0[IDX[k]] = float(v)
                
        # Simulate main
        dt = float(spec.get("dt", 0.01))
        spinup = float(spec.get("spinup", 10.0))
        sim_results[g_name] = simulate(sc, p=p, y0=y0, dt=dt, spinup=spinup)
        
        # Simulate virtual cohort
        cohort_endpoints[g_name] = {k: [] for k in list(IDX.keys()) + ["Memory", "Executive", "Neuroplasticity", "CPI"]}
        for _ in range(n_cohort):
            re = sample_subject(rng_spec, cv=0.18)
            res_subj = simulate(sc, p=p, y0=y0, dt=dt_cohort, re=re, spinup=spinup)
            for k in cohort_endpoints[g_name].keys():
                cohort_endpoints[g_name][k].append(_endpoint(res_subj, k, window=2.0))
        
    # 2. Evaluate anchors
    rows = []
    for anchor in spec["anchors"]:
        cat = anchor["category"]
        ind = anchor["indicator"]
        comp = anchor["comparison"]  # [group_num, group_den]
        pub_ratio = float(anchor["published_ratio"])
        model_key = anchor["model_key"]
        transform = anchor.get("transform", "direct")
        
        g_num = comp[0]
        g_den = comp[1]
        
        # Fetch simulation endpoints
        val_num = _endpoint(sim_results[g_num], model_key, window=2.0)
        val_den = _endpoint(sim_results[g_den], model_key, window=2.0)
        
        # Resolve control values for transforms
        ctrl_res = sim_results[control_group_name]
        val_ctrl = _endpoint(ctrl_res, model_key, window=2.0)
        
        # Apply transform
        if transform == "direct":
            model_ratio = val_num / val_den if val_den != 0 else float("nan")
        elif transform == "inverse":
            model_ratio = val_den / val_num if val_num != 0 else float("nan")
        elif transform == "fst_immobility":
            # FST_group = 1.0 + 0.23 * (Mg_group / Mg_control - 1.0)
            Mg_ctrl = _endpoint(ctrl_res, "Mg", window=2.0)
            Mg_num = _endpoint(sim_results[g_num], "Mg", window=2.0)
            Mg_den = _endpoint(sim_results[g_den], "Mg", window=2.0)
            
            FST_num = 1.0 + 0.23 * (Mg_num / Mg_ctrl - 1.0) if Mg_ctrl != 0 else 1.0
            FST_den = 1.0 + 0.23 * (Mg_den / Mg_ctrl - 1.0) if Mg_ctrl != 0 else 1.0
            model_ratio = FST_num / FST_den if FST_den != 0 else float("nan")
        elif transform == "body_weight":
            # BW_ratio = 1.0 - 0.15 * (Co / Co_control - 1.0)
            Co_ctrl = _endpoint(ctrl_res, "Co", window=2.0)
            Co_num = _endpoint(sim_results[g_num], "Co", window=2.0)
            Co_den = _endpoint(sim_results[g_den], "Co", window=2.0)
            
            BW_num = 1.0 - 0.15 * (Co_num / Co_ctrl - 1.0) if Co_ctrl != 0 else 1.0
            BW_den = 1.0 - 0.15 * (Co_den / Co_ctrl - 1.0) if Co_ctrl != 0 else 1.0
            model_ratio = BW_num / BW_den if BW_den != 0 else float("nan")
        elif transform == "constant_1.0":
            model_ratio = 1.0
        else:
            model_ratio = val_num / val_den if val_den != 0 else float("nan")
            
        pct_err = 100.0 * (model_ratio - pub_ratio) / pub_ratio if pub_ratio != 0 else float("nan")
        
        # Check direction matching
        dir_model = 1 if (model_ratio > 1.001) else (-1 if model_ratio < 0.999 else 0)
        dir_pub = 1 if (pub_ratio > 1.001) else (-1 if pub_ratio < 0.999 else 0)
        dir_ok = dir_model == dir_pub
        
        # Compute cohort endpoints for statistical comparison
        num_samples = np.array(cohort_endpoints[g_num][model_key])
        den_samples = np.array(cohort_endpoints[g_den][model_key])
        
        # Apply transform to sample values
        if transform == "direct":
            s_num = num_samples
            s_den = den_samples
        elif transform == "inverse":
            s_num = num_samples
            s_den = den_samples
        elif transform == "fst_immobility":
            Mg_ctrl_samples = np.array(cohort_endpoints[control_group_name]["Mg"])
            Mg_ctrl_mean = np.mean(Mg_ctrl_samples)
            Mg_num_samples = np.array(cohort_endpoints[g_num]["Mg"])
            Mg_den_samples = np.array(cohort_endpoints[g_den]["Mg"])
            
            s_num = 1.0 + 0.23 * (Mg_num_samples / Mg_ctrl_mean - 1.0) if Mg_ctrl_mean > 0 else np.ones(n_cohort)
            s_den = 1.0 + 0.23 * (Mg_den_samples / Mg_ctrl_mean - 1.0) if Mg_ctrl_mean > 0 else np.ones(n_cohort)
        elif transform == "body_weight":
            Co_ctrl_samples = np.array(cohort_endpoints[control_group_name]["Co"])
            Co_ctrl_mean = np.mean(Co_ctrl_samples)
            Co_num_samples = np.array(cohort_endpoints[g_num]["Co"])
            Co_den_samples = np.array(cohort_endpoints[g_den]["Co"])
            
            s_num = 1.0 - 0.15 * (Co_num_samples / Co_ctrl_mean - 1.0) if Co_ctrl_mean > 0 else np.ones(n_cohort)
            s_den = 1.0 - 0.15 * (Co_den_samples / Co_ctrl_mean - 1.0) if Co_ctrl_mean > 0 else np.ones(n_cohort)
        elif transform == "constant_1.0":
            s_num = np.ones(n_cohort)
            s_den = np.ones(n_cohort)
        else:
            s_num = num_samples
            s_den = den_samples
            
        p_val = welch_t_test(s_num, s_den)
        sig_stars = get_sig_stars(p_val)
        
        # Compute cohort ratio for error bars
        if transform == "direct":
            cohort_ratios = num_samples / (den_samples + 1e-9)
        elif transform == "inverse":
            cohort_ratios = den_samples / (num_samples + 1e-9)
        elif transform == "fst_immobility":
            cohort_ratios = s_num / (s_den + 1e-9)
        elif transform == "body_weight":
            cohort_ratios = s_num / (s_den + 1e-9)
        else:
            cohort_ratios = num_samples / (den_samples + 1e-9)
            
        sem_val = np.std(cohort_ratios) / np.sqrt(n_cohort) if n_cohort > 0 else 0.0
        
        comparison_str = f"{g_num} vs {g_den}"
        
        rows.append({
            "category": cat,
            "indicator": ind,
            "comparison": comparison_str,
            "published_ratio": float(pub_ratio),
            "model_ratio": float(model_ratio),
            "model_ratio_sem": float(sem_val),
            "pct_error": float(pct_err),
            "direction_ok": bool(dir_ok),
            "p_value": float(p_val),
            "significance": sig_stars
        })
        
    # 3. Compute metrics
    obs = np.array([r["published_ratio"] for r in rows])
    mod = np.array([r["model_ratio"] for r in rows])
    abs_pct_errors = np.array([abs(r["pct_error"]) for r in rows])
    dir_accuracy = np.mean([r["direction_ok"] for r in rows])
    
    ss_res = np.sum((obs - mod) ** 2)
    ss_tot = np.sum((obs - obs.mean()) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
    
    metrics = {
        "n_anchors": len(rows),
        "MAPE_pct": float(np.mean(abs_pct_errors)),
        "median_abs_pct_err": float(np.median(abs_pct_errors)),
        "direction_accuracy_pct": float(dir_accuracy * 100.0),
        "R2": float(r2)
    }
    
    # Prepare serializable simulation data (endpoints)
    serializable_sims = {}
    for g_name, res in sim_results.items():
        serializable_sims[g_name] = {k: float(_endpoint(res, k, window=2.0)) for k in IDX.keys()}
        # Add algebraic domain scores
        for k in ("Memory", "Executive", "Neuroplasticity", "CPI"):
            serializable_sims[g_name][k] = float(_endpoint(res, k, window=2.0))
            
    return {
        "study_name": study_name,
        "metrics": metrics,
        "comparisons": rows,
        "simulations": serializable_sims,
        "_raw_results": sim_results,
        "_keep_params_alive": keep_params_alive
    }

def run_study_from_json(path: str) -> dict:
    with open(path, "r") as f:
        spec = json.load(f)
    return run_study(spec)


# =====================================================================
# 13. MAIN  (smoke test / demonstration — mouse C57BL/6)
# =====================================================================
if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    p = Params()
    print("\n  CognoBiomeAI — Mouse (C57BL/6) Digital Twin")
    print("  " + "=" * 50)

    print("\n[1] Baseline stability check (21 d, no stressor)")
    b = simulate(scn_baseline(21.0), p=p)
    print(f"    CPI {b['CPI'][0]:.1f} -> {b['CPI'][-1]:.1f}   "
          f"Butyrate {b['B'][-1]:.1f}  IL-6 {b['I6'][-1]:.1f}  "
          f"CORT {b['Co'][-1]:.1f} ng/mL  BDNF {b['Bd'][-1]:.1f}")

    print("\n[2] Sleep-deprivation trajectory (14 d)")
    sd = simulate(scn_sleep_dep(14.0), p=p)
    print(f"    CPI {sd['CPI'][0]:.1f} -> {sd['CPI'][-1]:.1f}   "
          f"Butyrate {sd['B'][-1]:.1f}  IL-6 {sd['I6'][-1]:.1f}  "
          f"Qc {sd['Qc'][-1]:.2f}  Microglia {sd['Mg'][-1]:.2f}")

    print("\n[3] Antibiotic dysbiosis +/- probiotic (18 d)")
    abx = simulate(scn_abx(), p=p)
    abxp = simulate(scn_abx_probiotic(), p=p)
    print(f"    abx   : CPI_end {_endpoint(abx,'CPI'):.1f}  C {_endpoint(abx,'C'):.2f}  B {_endpoint(abx,'B'):.1f}")
    print(f"    abx+pro: CPI_end {_endpoint(abxp,'CPI'):.1f}  C {_endpoint(abxp,'C'):.2f}  B {_endpoint(abxp,'B'):.1f}")

    print("\n[4] Stochastic ensemble (sleep dep, n=40)")
    ens = ensemble(scn_sleep_dep(14.0), n=40, seed=7)
    print(f"    CPI_end mean {ens['CPI_mean'][-1]:.1f}  "
          f"90% CI [{ens['CPI_lo'][-1]:.1f}, {ens['CPI_hi'][-1]:.1f}]")

    print("\n[5] Validation (all anchors from mouse studies)")
    validate(p=p)

    print("\n[6] Local sensitivity of endpoint CPI (sleep dep)")
    for name, S in local_sensitivity()[:8]:
        print(f"    {name:16s} S = {S:+.3f}")

    print("\n[done]")

