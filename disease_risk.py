"""
Disease risk assessment module for cardiac digital twin.
Evaluates cardiac dysfunction risk based on inferred parameters.
"""
from typing import Dict, Tuple, List, Optional
import numpy as np


REQUIRED_KEYS = ["Emax", "Emin", "Resistance", "Compliance", "Tau", "V0", "k"]
LOW_RISK_MAX_SCORE = 2.0
HIGH_RISK_MIN_SCORE = 4.5


def _compute_risk_score_and_explanation(params: Dict[str, float]) -> Tuple[float, List[str]]:
    """
    Compute a raw risk score and supporting explanation from cardiac parameters.
    """
    if not all(key in params for key in REQUIRED_KEYS):
        raise ValueError("Missing required parameters in input dictionary")

    score = 0.0
    explanation: List[str] = []

    # 1. Contractility assessment (Emax - most critical)
    if params["Emax"] < 1.0:
        score += 2.0
        explanation.append(f"Reduced contractility (Emax={params['Emax']:.2f} < 1.0 mmHg/ml)")
    elif params["Emax"] < 1.2:
        score += 0.4
        explanation.append(f"Moderately reduced contractility (Emax={params['Emax']:.2f})")

    # 2. Diastolic function (Emin)
    if params["Emin"] > 0.3:
        score += 1.2
        explanation.append(
            f"Elevated minimal elastance (Emin={params['Emin']:.2f}), suggesting diastolic dysfunction"
        )

    # 3. Vascular compliance
    if params["Compliance"] < 0.5:
        score += 1.2
        explanation.append(f"Reduced vascular compliance ({params['Compliance']:.2f} < 0.5 ml/mmHg)")
    elif params["Compliance"] < 0.7:
        score += 0.4
        explanation.append(f"Moderately reduced compliance ({params['Compliance']:.2f})")

    # 4. Vascular resistance
    if params["Resistance"] > 2.0:
        score += 1.2
        explanation.append(f"Elevated vascular resistance ({params['Resistance']:.2f} > 2.0 mmHg*s/ml)")
    elif params["Resistance"] > 1.6:
        score += 0.4
        explanation.append(f"Moderately elevated resistance ({params['Resistance']:.2f})")

    # 5. Relaxation time constant (diastolic function)
    if params["Tau"] > 0.25:
        score += 1.0
        explanation.append(f"Prolonged relaxation (Tau={params['Tau']:.2f} > 0.25 s)")

    # 6. Ejection fraction proxy (Emax/Emin ratio)
    ef_proxy = (params["Emax"] - params["Emin"]) / params["Emax"]
    if ef_proxy < 0.5:
        score += 1.2
        explanation.append(f"Poor contractile reserve (EF proxy={ef_proxy:.2f} < 0.5)")

    # 7. Combined vascular load (afterload)
    vascular_load = params["Resistance"] / params["Compliance"]
    if vascular_load > 3.5:
        score += 0.8
        explanation.append(f"High afterload (Resistance/Compliance={vascular_load:.2f})")
    elif vascular_load > 2.8:
        score += 0.3
        explanation.append(f"Moderately elevated afterload (Resistance/Compliance={vascular_load:.2f})")

    if not explanation:
        explanation.append("Parameters within expected physiological ranges")

    return score, explanation


def compute_disease_risk(params: Dict[str, float]) -> Tuple[str, List[str]]:
    """
    Compute disease risk based on cardiac parameters.

    Returns:
        Tuple of (risk_level, explanations)
    """
    score, explanation = _compute_risk_score_and_explanation(params)

    if score >= HIGH_RISK_MIN_SCORE:
        risk_level = "High Risk"
    elif score >= LOW_RISK_MAX_SCORE:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    return risk_level, explanation


def compute_risk_probability(risk_level: str, params: Optional[Dict[str, float]] = None) -> float:
    """
    Convert risk level to probability percentage.

    If parameters are provided, return a score-based probability so results can
    vary per uploaded video even within the same risk class.
    """
    if params is not None:
        score, _ = _compute_risk_score_and_explanation(params)

        # Keep values aligned with risk classes while avoiding fixed percentages.
        if score < LOW_RISK_MAX_SCORE:
            prob = 5.0 + (score / LOW_RISK_MAX_SCORE) * 29.0  # 5-34
        elif score < HIGH_RISK_MIN_SCORE:
            prob = 35.0 + ((score - LOW_RISK_MAX_SCORE) / (HIGH_RISK_MIN_SCORE - LOW_RISK_MAX_SCORE)) * 29.0  # 35-64
        else:
            capped = min(score, 8.0)
            prob = 65.0 + ((capped - HIGH_RISK_MIN_SCORE) / (8.0 - HIGH_RISK_MIN_SCORE)) * 30.0  # 65-95

        return float(np.clip(prob, 1.0, 99.0))

    # Backward-compatible fallback when only label is available.
    risk_to_prob = {
        "Low Risk": 20.0,
        "Moderate Risk": 50.0,
        "High Risk": 80.0,
    }
    return float(risk_to_prob.get(risk_level, 40.0))
