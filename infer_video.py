"""
Video inference module for cardiac digital twin.
Processes echocardiogram videos and infers cardiac parameters.
"""
import torch
import numpy as np
import cv2
import os
from typing import Dict, Tuple, Optional
from pathlib import Path


# -----------------------------
# 1. Video preprocessing
# -----------------------------
def preprocess_video(video_path: str, num_frames: int = 64, size: int = 112) -> torch.Tensor:
    """
    Preprocess echocardiogram video for model inference.
    
    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract (default: 64)
        size: Target frame size (default: 112x112)
        
    Returns:
        Preprocessed video tensor of shape (1, 1, T, H, W)
        
    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video is too short or cannot be read
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video file: {video_path}")
    
    frames = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to grayscale and resize
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.resize(frame, (size, size))
        frames.append(frame)
        frame_count += 1

    cap.release()

    if frame_count == 0:
        raise ValueError(f"Video file is empty or corrupted: {video_path}")

    if frame_count < num_frames:
        # Repeat frames if video is too short
        repeat_factor = (num_frames // frame_count) + 1
        frames = (frames * repeat_factor)[:num_frames]

    frames = np.array(frames, dtype=np.float32)
    
    # Normalize to [0, 1]
    frames = frames / 255.0 if frames.max() > 1.0 else frames
    
    # Sample frames uniformly
    idx = np.linspace(0, len(frames) - 1, num_frames).astype(int)
    video = frames[idx]

    # Shape: (1, 1, T, H, W) for batch and channel dimensions
    video = torch.tensor(video).unsqueeze(0).unsqueeze(0)
    return video.float()


# -----------------------------
# 2. Video Encoder Model
# -----------------------------
class VideoEncoder(torch.nn.Module):
    """Neural network model for inferring cardiac parameters from echocardiogram videos."""
    
    def __init__(self, output_dim: int = 7):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Conv3d(1, 8, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool3d(2),
            torch.nn.Conv3d(8, 16, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool3d((1, 1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(16, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the encoder."""
        return self.encoder(x)


# -----------------------------
# 3. Model Loading
# -----------------------------
def load_model(weights_path: Optional[str] = None, device: str = "cpu") -> Tuple[VideoEncoder, bool]:
    """
    Load the video encoder model, optionally from saved weights.
    
    Args:
        weights_path: Path to model weights file (.pt format)
        device: Device to load model on ('cpu' or 'cuda')
        
    Returns:
        Tuple of:
        - Loaded VideoEncoder model in eval mode
        - Boolean flag indicating whether weights were loaded successfully
    """
    model = VideoEncoder()
    loaded = False
    
    if weights_path and os.path.exists(weights_path):
        try:
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict)
            loaded = True
        except Exception as e:
            print(f"Warning: Could not load weights from {weights_path}: {e}")
            print("Using randomly initialized model.")
    else:
        # Try default weights location
        default_weights = Path(__file__).parent / "weights" / "interp7param_weight.pt"
        if default_weights.exists():
            try:
                state_dict = torch.load(default_weights, map_location=device)
                model.load_state_dict(state_dict)
                loaded = True
            except Exception as e:
                print(f"Warning: Could not load default weights: {e}")
    
    model.eval()
    return model.to(device), loaded


def _map_raw_outputs_to_params(raw: np.ndarray) -> Dict[str, float]:
    """
    Map unconstrained model outputs to physiological ranges without hard clipping.
    Using sigmoid prevents collapse to repeated boundary values.
    """
    names = ["Emax", "Emin", "Resistance", "Compliance", "Tau", "V0", "k"]
    param_ranges = {
        "Emax": (0.5, 3.0),
        "Emin": (0.05, 0.5),
        "Resistance": (0.5, 3.0),
        "Compliance": (0.1, 2.0),
        "Tau": (0.05, 0.3),
        "V0": (5.0, 20.0),
        "k": (0.5, 2.0)
    }

    # Stable sigmoid scaling to [0, 1]
    scaled = 1.0 / (1.0 + np.exp(-np.clip(raw, -12.0, 12.0)))

    result = {}
    for i, name in enumerate(names):
        min_val, max_val = param_ranges[name]
        result[name] = float(min_val + scaled[i] * (max_val - min_val))
    return result


def _fallback_params_from_video(video: torch.Tensor) -> Dict[str, float]:
    """
    Deterministic fallback estimator when model weights are unavailable/incompatible.
    Produces video-dependent parameters from intensity and motion features.
    """
    # video shape: (1, 1, T, H, W)
    arr = video.squeeze(0).squeeze(0).cpu().numpy()  # (T, H, W), normalized [0, 1]

    frame_mean = arr.mean(axis=(1, 2))
    frame_std = arr.std(axis=(1, 2))
    temporal_motion = np.mean(np.abs(np.diff(arr, axis=0))) if arr.shape[0] > 1 else 0.0
    pulsatility = float(frame_mean.max() - frame_mean.min())
    texture = float(frame_std.mean())
    brightness = float(frame_mean.mean())
    variability = float(frame_std.std())

    # Normalize robustly to [0, 1]
    m = float(np.clip(temporal_motion / 0.12, 0.0, 1.0))
    p = float(np.clip(pulsatility / 0.25, 0.0, 1.0))
    t = float(np.clip(texture / 0.30, 0.0, 1.0))
    b = float(np.clip(brightness, 0.0, 1.0))
    v = float(np.clip(variability / 0.10, 0.0, 1.0))

    params = {
        "Emax": 0.8 + 1.8 * (0.55 * m + 0.45 * p),
        "Emin": 0.07 + 0.28 * (0.60 * (1.0 - m) + 0.40 * t),
        "Resistance": 0.7 + 1.9 * (0.55 * (1.0 - p) + 0.45 * t),
        "Compliance": 0.2 + 1.4 * (0.55 * p + 0.45 * (1.0 - t)),
        "Tau": 0.08 + 0.18 * (0.55 * (1.0 - m) + 0.45 * v),
        "V0": 6.0 + 11.0 * (0.50 * b + 0.50 * (1.0 - t)),
        "k": 0.65 + 1.1 * (0.50 * m + 0.50 * p),
    }

    return {k: float(vv) for k, vv in params.items()}


# -----------------------------
# 4. Inference
# -----------------------------
def run_inference(video_path: str, weights_path: Optional[str] = None, 
                  device: str = "cpu") -> Dict[str, float]:
    """
    Run inference on echocardiogram video to infer cardiac parameters.
    
    Args:
        video_path: Path to video file
        weights_path: Optional path to model weights
        device: Device for inference ('cpu' or 'cuda')
        
    Returns:
        Dictionary mapping parameter names to values:
        {
            "Emax": float,      # Maximal elastance (contractility)
            "Emin": float,      # Minimal elastance
            "Resistance": float, # Systemic vascular resistance
            "Compliance": float, # Vascular compliance
            "Tau": float,       # Relaxation time constant
            "V0": float,        # Unstressed volume
            "k": float          # Shape parameter
        }
        
    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video cannot be processed
    """
    # Preprocess video
    video = preprocess_video(video_path)
    video = video.to(device)
    
    # Load model
    model, weights_loaded = load_model(weights_path, device)
    
    # Run inference
    if weights_loaded:
        with torch.no_grad():
            output = model(video).squeeze().cpu().numpy()
        return _map_raw_outputs_to_params(output)

    print("Warning: Using fallback parameter estimator because compatible model weights were not loaded.")
    return _fallback_params_from_video(video)


# -----------------------------
# 5. Main Script (for testing)
# -----------------------------
if __name__ == "__main__":
    import sys
    
    video_path = "sample_echo.avi" if len(sys.argv) < 2 else sys.argv[1]
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)
    
    try:
        print("Processing video...")
        results = run_inference(video_path)

        print("\n=== Cardiac Parameters ===")
        for k, v in results.items():
            print(f"{k}: {v:.3f}")

        from disease_risk import compute_disease_risk
        risk, explanation = compute_disease_risk(results)

        print("\n=== Disease Risk Assessment ===")
        print(f"Risk Level: {risk}")
        if explanation:
            print("Contributing factors:")
            for e in explanation:
                print(f"  - {e}")

        from simulate_heart import simulate_pv, plot_pv
        params_list = list(results.values())
        V, P = simulate_pv(params_list)
        plot_pv(V, P)
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

