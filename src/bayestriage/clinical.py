"""The clinical network: risk factors -> condition -> mechanisms -> findings.

Every number here is AUTHOR-SPECIFIED. The direction of each effect follows textbook clinical
reasoning, but the magnitudes were not estimated from patient data and must not be used for care.
"""

from __future__ import annotations

import numpy as np

from .network import BayesianNetwork

TRIAGE_LEVELS = ("routine", "urgent", "emergent")

# name -> (triage level, prevalence weight for a young patient with no risk factor)
_COND = {
    "acs": (2, .03), "pulmonary_embolism": (2, .03), "aortic_dissection": (2, .004),
    "heart_failure": (1, .015), "pneumonia": (1, .13), "airway_exacerbation": (1, .14),
    "gerd": (0, .20), "musculoskeletal": (0, .25), "panic_attack": (0, .20),
}
CONDITIONS = tuple(_COND)
URGENCY = np.array([u for u, _ in _COND.values()])

RISKS = ("age_band", "smoker", "immobilised", "atopy", "hypertension", "diabetes")
ROOT_RISKS = RISKS[:4]
ROOT_MARGINALS = {
    "age_band": np.array([.40, .38, .22]),  # <40, 40-64, 65+
    "smoker": np.array([.78, .22]), "immobilised": np.array([.92, .08]), "atopy": np.array([.85, .15]),
}
_P_HTN, _P_DM = (.06, .30, .60), (.02, .10, .20)  # given age band

# Multiplicative effects on the prevalence weights, in CONDITIONS order.
_RR = {
    ("age_band", 1): (3, 1.5, 2.5, 3, 1.2, 1.1, 1.3, .9, .8),
    ("age_band", 2): (5, 2.5, 4, 8, 2, 1.5, 1, .6, .4),
    ("smoker", 1): (1.8, 1.1, 1.5, 1.3, 1.4, 2.5, 1.2, 1, 1.1),
    ("immobilised", 1): (1, 8, 1, 1.2, 1.5, 1, 1, 1, 1),
    ("atopy", 1): (1, 1, 1, 1, 1, 4, 1, 1, 1.1),
    ("hypertension", 1): (1.6, 1, 3, 2, 1, 1, 1, 1, 1),
    ("diabetes", 1): (1.7, 1, 1, 1.6, 1.3, 1, 1, 1, 1),
}

# P(mechanism = 1 | condition), in CONDITIONS order. Mechanisms are never observed.
MECHANISMS = {
    "ischaemia": (.92, .12, .20, .25, .03, .03, .02, .02, .03),
    "congestion": (.25, .20, .10, .93, .08, .06, .02, .01, .01),
    "infection": (.04, .10, .03, .08, .93, .35, .02, .03, .02),
    "bronchospasm": (.03, .10, .02, .15, .20, .93, .04, .01, .06),
    "autonomic": (.50, .50, .60, .40, .25, .35, .05, .08, .92),
}

# finding -> (question, leak, {cause: noisy-OR activation}). Causes are mechanisms or conditions.
_FIND = {
    "pressure_pain": ("Does the pain feel like pressure or squeezing?", .05,
                      {"ischaemia": .75, "pulmonary_embolism": .15, "aortic_dissection": .2, "gerd": .25, "panic_attack": .3}),
    "radiation_arm_jaw": ("Does the pain spread to your arm, neck or jaw?", .03,
                          {"ischaemia": .55, "aortic_dissection": .15, "musculoskeletal": .1}),
    "exertional": ("Does it come on or get worse with exertion?", .07, {"ischaemia": .5, "congestion": .35}),
    "diaphoresis": ("Have you broken out in a sweat with it?", .04, {"ischaemia": .4, "autonomic": .45}),
    "tearing_back_pain": ("Is it a tearing pain that goes through to your back?", .02,
                          {"aortic_dissection": .75, "musculoskeletal": .08}),
    "sudden_onset": ("Did it start suddenly, within seconds to minutes?", .10,
                     {"acs": .35, "pulmonary_embolism": .6, "aortic_dissection": .8, "panic_attack": .45}),
    "pleuritic_pain": ("Is the pain sharper when you breathe in?", .04,
                       {"infection": .35, "pulmonary_embolism": .5, "musculoskeletal": .3}),
    "dyspnoea_rest": ("Are you short of breath even at rest?", .05,
                      {"congestion": .6, "bronchospasm": .6, "infection": .3, "autonomic": .25, "pulmonary_embolism": .6}),
    "orthopnoea": ("Is your breathing worse when you lie flat?", .03,
                   {"congestion": .7, "bronchospasm": .15, "gerd": .08}),
    "leg_swelling": ("Are both of your legs swollen?", .07, {"congestion": .55}),
    "calf_pain": ("Is one calf painful or swollen?", .03, {"pulmonary_embolism": .45}),
    "haemoptysis": ("Have you coughed up blood?", .01, {"infection": .1, "pulmonary_embolism": .2}),
    "fever": ("Have you had a fever?", .03, {"infection": .75}),
    "productive_cough": ("Are you coughing up phlegm?", .06, {"infection": .6, "bronchospasm": .4}),
    "wheeze": ("Do you hear wheezing when you breathe?", .03, {"bronchospasm": .8, "congestion": .15}),
    "rigors": ("Have you had shaking chills?", .02, {"infection": .45}),
    "palpitations": ("Is your heart racing or pounding?", .06,
                     {"autonomic": .6, "congestion": .2, "pulmonary_embolism": .2}),
    "syncope": ("Did you faint or nearly faint?", .02,
                {"ischaemia": .1, "pulmonary_embolism": .18, "aortic_dissection": .2}),
    "burning_after_meals": ("Is it a burning feeling that comes after meals?", .06, {"gerd": .75}),
    "acid_regurgitation": ("Do you get acid or a sour taste in your mouth?", .08, {"gerd": .65}),
    "chest_wall_tender": ("Does pressing on the spot reproduce the pain?", .06, {"musculoskeletal": .8}),
    "pain_on_movement": ("Does moving or twisting make it worse?", .06, {"musculoskeletal": .7}),
    "tingling": ("Do you have tingling in your hands or around your mouth?", .03,
                 {"autonomic": .15, "aortic_dissection": .1, "panic_attack": .5}),
    "fear_of_dying": ("Do you feel an overwhelming fear that you might die?", .05,
                      {"autonomic": .4, "panic_attack": .4}),
}
FINDINGS = tuple(_FIND)
QUESTIONS = {k: v[0] for k, v in _FIND.items()}

# A fixed red-flags-first script, the non-adaptive clinical comparator.
CHECKLIST = ("pressure_pain", "radiation_arm_jaw", "tearing_back_pain", "sudden_onset", "dyspnoea_rest",
             "syncope", "fever", "diaphoresis", "pleuritic_pain", "exertional", "calf_pain", "haemoptysis",
             "orthopnoea", "leg_swelling", "wheeze", "productive_cough", "palpitations", "rigors",
             "burning_after_meals", "acid_regurgitation", "chest_wall_tender", "pain_on_movement",
             "tingling", "fear_of_dying")


def _condition_cpd() -> np.ndarray:
    shape = tuple(3 if r == "age_band" else 2 for r in RISKS)
    logits = np.broadcast_to(np.log([p for _, p in _COND.values()]), shape + (len(CONDITIONS),)).copy()
    for (risk, value), rr in _RR.items():
        index = tuple(value if r == risk else slice(None) for r in RISKS)
        logits[index] += np.log(rr)
    p = np.exp(logits)
    return p / p.sum(-1, keepdims=True)


def _noisy_or(leak: float, causes: dict[str, float]) -> tuple[tuple[str, ...], np.ndarray]:
    mechs = tuple(m for m in MECHANISMS if m in causes)
    direct = np.array([causes.get(c, 0.0) for c in CONDITIONS])
    parents = (("condition",) if direct.any() else ()) + mechs
    off = np.array(1 - leak)  # P(finding = 0)
    if direct.any():
        off = off * (1 - direct)
    for m in mechs:
        off = off[..., None] * np.array([1.0, 1 - causes[m]])
    return parents, np.stack([off, 1 - off], -1)


def build_network() -> BayesianNetwork:
    bn = BayesianNetwork()
    for r in ROOT_RISKS:
        bn.add(r, (), ROOT_MARGINALS[r])
    for r, p in (("hypertension", _P_HTN), ("diabetes", _P_DM)):
        bn.add(r, ("age_band",), [[1 - x, x] for x in p])
    bn.add("condition", RISKS, _condition_cpd())
    for m, p in MECHANISMS.items():
        bn.add(m, ("condition",), [[1 - x, x] for x in p])
    for f, (_, leak, causes) in _FIND.items():
        bn.add(f, *_noisy_or(leak, causes))
    return bn
