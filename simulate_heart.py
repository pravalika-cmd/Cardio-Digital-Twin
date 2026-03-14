"""
Pressure-Volume loop simulation module for cardiac digital twin.
Simulates cardiac dynamics based on inferred parameters.
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Union


def simulate_pv(params: Union[List[float], np.ndarray], cycles: int = 2, 
                dt: float = 0.005, num_points: int = 400) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate pressure-volume loop based on cardiac parameters.
    
    Uses a time-varying elastance model:
    E(t) = Emin + (Emax - Emin) * activation(t)
    
    Args:
        params: List/array of 7 cardiac parameters [Emax, Emin, R, C, tau, V0, k]
            - Emax: Maximal elastance (mmHg/ml)
            - Emin: Minimal elastance (mmHg/ml)
            - R: Systemic vascular resistance (mmHg·s/ml)
            - C: Vascular compliance (ml/mmHg)
            - tau: Relaxation time constant (s)
            - V0: Unstressed volume (ml)
            - k: Shape parameter for activation
        cycles: Number of cardiac cycles to simulate (default: 2)
        dt: Time step (default: 0.005 s)
        num_points: Number of points per cycle (default: 400)
        
    Returns:
        Tuple of (Volume_array, Pressure_array) in ml and mmHg
    """
    if len(params) != 7:
        raise ValueError(f"Expected 7 parameters, got {len(params)}")
    
    Emax, Emin, R, C, tau, V0, k = params
    
    # Time array for multiple cycles
    cycle_duration = 1.0  # 1 second per cycle (60 bpm)
    total_time = cycles * cycle_duration
    t = np.linspace(0, total_time, cycles * num_points)
    
    # Activation function (normalized to 0-1)
    # Using a smooth activation profile based on cardiac cycle
    t_norm = (t % cycle_duration) / cycle_duration
    
    # Activation function: rises during systole, falls during diastole
    # Approximate shape similar to ventricular activation
    activation = np.zeros_like(t_norm)
    systole_duration = 0.35  # ~35% of cycle is systole
    
    for i, phase in enumerate(t_norm):
        if phase < systole_duration:
            # Systolic activation (rising)
            activation[i] = 0.5 * (1 - np.cos(np.pi * phase / systole_duration))
        else:
            # Diastolic relaxation (exponential decay)
            decay_time = (phase - systole_duration) / (1 - systole_duration)
            activation[i] = np.exp(-decay_time / tau) * np.exp(-k * decay_time**2)
    
    # Time-varying elastance
    E_t = Emin + (Emax - Emin) * activation
    
    # Volume simulation (simplified model)
    # Volume changes due to filling and ejection
    V_stroke = 70.0  # Stroke volume (ml)
    V_ed = V0 + V_stroke * 1.5  # End-diastolic volume
    
    # Volume waveform (approximate)
    volume_base = V0 + 30  # Mid-range volume
    volume_amplitude = V_stroke * 0.8
    
    # Create realistic volume waveform
    V = np.zeros_like(t)
    for i, phase in enumerate(t_norm):
        if phase < systole_duration:
            # Ejection phase (volume decreases)
            V[i] = V_ed - V_stroke * (phase / systole_duration)
        else:
            # Filling phase (volume increases)
            fill_phase = (phase - systole_duration) / (1 - systole_duration)
            V[i] = (V_ed - V_stroke) + V_stroke * fill_phase * (1 - 0.2 * np.exp(-fill_phase / 0.3))
    
    # Pressure from elastance model: P(t) = E(t) * (V(t) - V0)
    P = E_t * (V - V0)
    
    # Add some realistic physiological variation
    P += np.random.normal(0, 0.5, len(P)) * 0.1  # Small noise
    
    # Ensure non-negative pressure
    P = np.maximum(P, 5.0)  # Minimum diastolic pressure
    
    return V, P


def plot_pv(V: np.ndarray, P: np.ndarray, title: str = "Pressure–Volume Loop",
            ax=None, show_loop: bool = True) -> None:
    """
    Plot pressure-volume loop.
    
    Args:
        V: Volume array (ml)
        P: Pressure array (mmHg)
        title: Plot title
        ax: Matplotlib axis (if None, creates new figure)
        show_loop: If True, show only one complete loop
    """
    if ax is None:
        plt.figure(figsize=(8, 6))
        ax = plt.gca()
    
    if show_loop and len(V) > 400:
        # Show only the last complete cycle
        V_plot = V[-400:]
        P_plot = P[-400:]
    else:
        V_plot = V
        P_plot = P
    
    ax.plot(V_plot, P_plot, 'b-', linewidth=2, alpha=0.7, label='PV Loop')
    ax.fill(V_plot, P_plot, alpha=0.2, color='blue')
    
    ax.set_xlabel("Volume (ml)", fontsize=12)
    ax.set_ylabel("Pressure (mmHg)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    # Only show if not part of larger figure
    if ax is None or ax.figure.canvas.manager is None:
        plt.show()
