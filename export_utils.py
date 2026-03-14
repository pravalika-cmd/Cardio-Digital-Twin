"""
Export utilities for cardiac digital twin results.
Supports CSV and text report generation.
"""
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple
import io


def export_params_to_csv(params: Dict[str, float], risk_label: str, 
                        explanation: List[str]) -> str:
    """
    Export parameters and risk assessment to CSV format.
    
    Args:
        params: Dictionary of cardiac parameters
        risk_label: Risk level string
        explanation: List of explanation strings
        
    Returns:
        CSV string
    """
    df = pd.DataFrame([
        {"Parameter": "Risk Level", "Value": risk_label, "Unit": ""},
        {"Parameter": "Date", "Value": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Unit": ""},
    ])
    
    param_df = pd.DataFrame([
        {"Parameter": k, "Value": f"{v:.4f}", "Unit": get_unit(k)}
        for k, v in params.items()
    ])
    
    result_df = pd.concat([df, param_df], ignore_index=True)
    
    return result_df.to_csv(index=False)


def export_report_text(params: Dict[str, float], risk_label: str, 
                      explanation: List[str], disease_probability: float) -> str:
    """
    Generate a text report of the analysis.
    
    Args:
        params: Dictionary of cardiac parameters
        risk_label: Risk level string
        explanation: List of explanation strings
        disease_probability: Probability percentage
        
    Returns:
        Formatted text report
    """
    report = []
    report.append("=" * 60)
    report.append("CARDIAC DIGITAL TWIN - ANALYSIS REPORT")
    report.append("=" * 60)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append("CLINICAL IMPRESSION")
    report.append("-" * 60)
    report.append(f"Risk Level: {risk_label}")
    report.append(f"Disease Probability: {disease_probability:.1f}%")
    report.append("")
    
    report.append("INFERRED CARDIAC PARAMETERS")
    report.append("-" * 60)
    healthy_params = {
        "Emax": 1.5, "Emin": 0.1, "Resistance": 1.2,
        "Compliance": 0.9, "Tau": 0.15, "V0": 10.0, "k": 1.0
    }
    
    for key, value in params.items():
        unit = get_unit(key)
        healthy_val = healthy_params.get(key, 0)
        deviation = value - healthy_val
        status = "✓" if abs(deviation) < 0.3 else "⚠" if abs(deviation) < 0.6 else "✗"
        report.append(f"{status} {key:12s}: {value:7.3f} {unit:15s} (ref: {healthy_val:.2f})")
    
    report.append("")
    report.append("CLINICAL FINDINGS")
    report.append("-" * 60)
    if explanation:
        for i, exp in enumerate(explanation, 1):
            report.append(f"{i}. {exp}")
    else:
        report.append("No significant abnormalities detected.")
    
    report.append("")
    report.append("=" * 60)
    report.append("⚠️  DISCLAIMER: Research prototype only. Not a diagnostic medical device.")
    report.append("=" * 60)
    
    return "\n".join(report)


def get_unit(param_name: str) -> str:
    """Get unit for parameter name."""
    units = {
        "Emax": "mmHg/ml",
        "Emin": "mmHg/ml",
        "Resistance": "mmHg·s/ml",
        "Compliance": "ml/mmHg",
        "Tau": "s",
        "V0": "ml",
        "k": "(dimensionless)"
    }
    return units.get(param_name, "")
