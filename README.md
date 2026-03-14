# AI Cardiac Digital Twin

A non-invasive clinical decision support system that infers patient-specific cardiac parameters from echocardiogram videos, enabling physiological interpretation, simulation, and disease risk estimation.

## 🎯 Features

- **Video-based Inference**: Analyzes echocardiogram videos (AVI, MP4) to infer 7 cardiac parameters
- **Disease Risk Assessment**: Multi-factor risk scoring based on inferred parameters
- **Pressure-Volume Loop Simulation**: Realistic cardiac dynamics simulation
- **Counterfactual Analysis**: Simulate interventions and observe responses
- **Uncertainty Quantification**: Monte Carlo-based uncertainty analysis
- **Interactive Web Interface**: User-friendly Streamlit-based dashboard

## 🧬 Inferred Parameters

The system infers 7 key cardiac parameters from echocardiogram videos:

1. **Emax**: Maximal elastance (contractility) - mmHg/ml
2. **Emin**: Minimal elastance - mmHg/ml
3. **Resistance**: Systemic vascular resistance - mmHg·s/ml
4. **Compliance**: Vascular compliance - ml/mmHg
5. **Tau**: Relaxation time constant - s
6. **V0**: Unstressed volume - ml
7. **k**: Shape parameter

## 📋 Requirements

- Python 3.8+
- See `requirements.txt` for full dependencies

## 🚀 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd cardio_digital_twin
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Place model weights in `weights/` directory:
   - `interp7param_weight.pt`: Main model weights
   - Other weight files as needed

## 💻 Usage

### Web Application

Launch the Streamlit web interface:

```bash
streamlit run cardio_digital_twin/app.py
```

Then:
1. Upload an echocardiogram video (AVI or MP4 format)
2. Wait for inference to complete
3. Review the results:
   - Clinical impression with risk assessment
   - Inferred cardiac parameters
   - Key clinical findings
   - Pressure-volume loop visualization
   - Counterfactual simulations
   - Uncertainty estimates

### Command Line

Run inference on a video file:

```bash
python cardio_digital_twin/infer_video.py path/to/video.avi
```

## 📊 Output

The system provides:

1. **Clinical Impression**: Disease probability percentage and risk level (Low/Moderate/High Risk)
2. **Inferred Parameters**: All 7 cardiac parameters with organized display
3. **Clinical Findings**: Risk-aware explanations of abnormalities
4. **PV Loop**: Visualized pressure-volume dynamics
5. **Counterfactual Simulation**: Interactive sliders to test interventions
6. **Healthy Reference Comparison**: Deviation from expected healthy values
7. **Uncertainty Analysis**: Confidence bounds on predictions

## 🧪 Disease Risk Assessment

The risk assessment considers multiple factors:

- **Contractility** (Emax, Emin): Reduced contractility indicates systolic dysfunction
- **Vascular Load** (Resistance, Compliance): Elevated resistance or reduced compliance
- **Diastolic Function** (Tau, Emin): Prolonged relaxation or elevated minimal pressure
- **Ejection Fraction Proxy**: Combined measure of contractile reserve

Risk levels:
- **Low Risk**: Score < 2.0
- **Moderate Risk**: 2.0 ≤ Score < 4.5
- **High Risk**: Score ≥ 4.5

## 🔬 Technical Details

### Model Architecture

The system uses a 3D convolutional neural network (VideoEncoder) to process echocardiogram videos:
- Input: Preprocessed video frames (112×112, grayscale, 64 frames)
- Architecture: 3D CNN with adaptive pooling
- Output: 7 cardiac parameters

### PV Loop Simulation

The pressure-volume loop uses a time-varying elastance model:
```
E(t) = Emin + (Emax - Emin) × activation(t)
P(t) = E(t) × (V(t) - V0)
```

Where activation follows a cardiac cycle profile with systolic rise and diastolic exponential decay.

### Video Preprocessing

- Grayscale conversion
- Resize to 112×112 pixels
- Uniform frame sampling (64 frames)
- Normalization to [0, 1] range

## ⚠️ Disclaimer

This is a **research prototype** for demonstration purposes only. 

**NOT a diagnostic medical device.**

Do not use for clinical decision-making. Always consult qualified healthcare professionals for medical diagnosis and treatment.

## 📝 License

[Specify license here]

## 🙏 Acknowledgments

- Research collaborators
- Data contributors
- Open source libraries (Streamlit, PyTorch, OpenCV, etc.)

## 🔧 Troubleshooting

### Video Processing Errors
- Ensure video file is valid and not corrupted
- Check video format (AVI or MP4 supported)
- Verify video has sufficient frames (minimum 64 frames)

### Model Loading Issues
- Model will work without weights (uses random initialization)
- For trained weights, place in `weights/` directory
- Ensure PyTorch is correctly installed

### Performance
- GPU acceleration: Set `device='cuda'` in `run_inference()` if available
- For large videos, processing may take several seconds

## 📚 References

[Add relevant research papers and citations]
