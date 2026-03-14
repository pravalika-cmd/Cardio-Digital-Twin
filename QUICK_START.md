# Quick Start Guide

## 🚀 Running the Application

### Step 1: Install Dependencies

Open a terminal/command prompt in the project directory and run:

```bash
cd cardio_digital_twin
pip install -r requirements.txt
```

**Note for Windows PowerShell:**
```powershell
cd cardio_digital_twin
pip install -r requirements.txt
```

### Step 2: Run the Web Application

From the `cardio_digital_twin` directory, run:

```bash
streamlit run app.py
```

**Alternative (if above doesn't work):**
```bash
python -m streamlit run app.py
```

### Step 3: Access the Application

After running the command, Streamlit will:
1. Start a local server
2. Automatically open your web browser
3. Display the application at `http://localhost:8501`

If the browser doesn't open automatically, copy the URL shown in the terminal.

### Step 4: Use the Application

1. **Upload a Video**: Click "Browse files" and select an echocardiogram video (AVI or MP4)
2. **Wait for Processing**: The system will process the video (you'll see progress indicators)
3. **Review Results**: Explore the results:
   - Clinical impression with risk assessment
   - Inferred cardiac parameters
   - Pressure-volume loop visualization
   - Counterfactual simulations

### Sample Video

A sample video (`sample_echo.avi`) is included in the directory for testing.

---

## 📝 Command Line Usage (Alternative)

To run inference from command line:

```bash
python infer_video.py sample_echo.avi
```

Or specify your own video:

```bash
python infer_video.py path/to/your/video.avi
```

---

## ⚠️ Troubleshooting

### If `streamlit` command not found:
```bash
pip install streamlit
```

### If you get module import errors:
```bash
# Make sure you're in the cardio_digital_twin directory
cd cardio_digital_twin

# Install all dependencies
pip install -r requirements.txt
```

### Port already in use:
If port 8501 is busy, Streamlit will automatically use the next available port (8502, 8503, etc.)

### Windows PowerShell issues:
If you encounter path issues, try using forward slashes:
```powershell
streamlit run .\app.py
```

---

## 🔧 System Requirements

- **Python**: 3.8 or higher
- **Operating System**: Windows, macOS, or Linux
- **Memory**: At least 4GB RAM recommended
- **Disk Space**: ~500MB for dependencies

---

## ✅ Verify Installation

Test if everything is installed correctly:

```bash
python -c "import streamlit, torch, cv2, numpy, pandas; print('All dependencies installed!')"
```

If you see "All dependencies installed!", you're ready to run the app!
