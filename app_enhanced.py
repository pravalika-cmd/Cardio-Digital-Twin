"""
AI Cardiac Digital Twin - Enhanced Streamlit Web Application
Non-invasive clinical decision support system for cardiac assessment.
Enhanced with sidebar, tabs, Plotly charts, and export functionality.
"""
import streamlit as st
import tempfile
import numpy as np
import os
import traceback
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from datetime import datetime

from infer_video import run_inference
from disease_risk import compute_disease_risk, compute_risk_probability
from simulate_heart import simulate_pv
from export_utils import export_params_to_csv, export_report_text


def _integrate_trapezoid(y, x):
    """Compatibility helper for NumPy versions with/without trapz alias."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    return np.trapz(y, x)

# Initialize session state
if 'params' not in st.session_state:
    st.session_state.params = None
if 'risk_label' not in st.session_state:
    st.session_state.risk_label = None
if 'explanation' not in st.session_state:
    st.session_state.explanation = None


# -------------------------------------------------
# Page setup
# -------------------------------------------------
st.set_page_config(
    page_title="AI Cardiac Digital Twin",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -------------------------------------------------
# Load custom CSS + animations
# -------------------------------------------------
def load_css():
    with open("style.css") as f:
        css = f.read()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_css()


# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")
    
    st.markdown("### 📊 Visualization Settings")
    use_plotly = st.checkbox("Use Interactive Charts (Plotly)", value=True)
    show_uncertainty = st.checkbox("Show Uncertainty Analysis", value=True)
    
    st.markdown("---")
    st.markdown("### 📥 Export Options")
    if st.session_state.params is not None:
        csv_data = export_params_to_csv(
            st.session_state.params,
            st.session_state.risk_label,
            st.session_state.explanation
        )
        st.download_button(
            label="📄 Download CSV",
            data=csv_data,
            file_name=f"cardiac_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        report_text = export_report_text(
            st.session_state.params,
            st.session_state.risk_label,
            st.session_state.explanation,
            compute_risk_probability(st.session_state.risk_label, st.session_state.params)
        )
        st.download_button(
            label="📋 Download Report",
            data=report_text,
            file_name=f"cardiac_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
    
    st.markdown("---")
    st.markdown("### 📚 Help")
    with st.expander("ℹ️ About Parameters"):
        st.markdown("""
        **Cardiac Parameters:**
        - **Emax**: Maximal elastance (contractility) - mmHg/ml
        - **Emin**: Minimal elastance - mmHg/ml
        - **Resistance**: Systemic vascular resistance - mmHg·s/ml
        - **Compliance**: Vascular compliance - ml/mmHg
        - **Tau**: Relaxation time constant - s
        - **V0**: Unstressed volume - ml
        - **k**: Shape parameter
        """)
    
    with st.expander("❓ How to Use"):
        st.markdown("""
        1. Upload an echocardiogram video (AVI or MP4)
        2. Wait for automatic analysis
        3. Explore results in different tabs
        4. Use sliders for counterfactual simulations
        5. Export results if needed
        """)


# -------------------------------------------------
# Header
# -------------------------------------------------
st.markdown("""
<header class="fade-in">
  <div class="brand">
    <div class="logo">🫀</div>
    <div>
      <div class="name">AI Cardiac Digital Twin</div>
      <div class="tagline">Non-invasive clinical decision support (Research Demo)</div>
    </div>
  </div>
</header>
""", unsafe_allow_html=True)

st.markdown('<div class="container">', unsafe_allow_html=True)


# -------------------------------------------------
# Hero Section
# -------------------------------------------------
st.markdown("""
<div class="results slide-up">
  <h2>🧠 Clinical Cardiac Intelligence</h2>
  <p class="hint">
    Patient-specific <b>cardiac digital twin</b> inferred from echocardiogram video,
    enabling physiological interpretation, simulation, and disease risk estimation.
  </p>
</div>
""", unsafe_allow_html=True)


# -------------------------------------------------
# Upload Section
# -------------------------------------------------
st.markdown("""
<div class="upload-card slide-up">
  <h2>📤 Upload Echocardiogram</h2>
  <div class="hint">Supported formats: AVI, MP4</div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["avi", "mp4"], key="video_upload")


# -------------------------------------------------
# Main Pipeline
# -------------------------------------------------
if uploaded_file is not None:
    # Save uploaded video
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".avi") as tmp:
            tmp.write(uploaded_file.getvalue())
            video_path = tmp.name
    except Exception as e:
        st.error(f"Error saving uploaded file: {e}")
        st.stop()

    # Progress indicator
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        status_text.markdown("<p id='status'>⏳ Preprocessing video…</p>", unsafe_allow_html=True)
        progress_bar.progress(20)
        
        # Inference
        status_text.markdown("<p id='status'>⏳ Running cardiac digital twin inference…</p>", unsafe_allow_html=True)
        progress_bar.progress(40)
        
        params = run_inference(video_path)
        progress_bar.progress(60)
        
        status_text.markdown("<p id='status'>⏳ Computing disease risk assessment…</p>", unsafe_allow_html=True)
        risk_label, explanation = compute_disease_risk(params)
        progress_bar.progress(80)
        
        # Store in session state
        st.session_state.params = params
        st.session_state.risk_label = risk_label
        st.session_state.explanation = explanation
        
        # Clean up temp file
        try:
            os.unlink(video_path)
        except:
            pass
            
        progress_bar.progress(100)
        status_text.empty()
        progress_bar.empty()
        
    except FileNotFoundError as e:
        st.error(f"Video file not found: {e}")
        st.stop()
    except ValueError as e:
        st.error(f"Video processing error: {e}")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred during inference: {e}")
        with st.expander("Technical Details"):
            st.code(traceback.format_exc())
        st.stop()


# -------------------------------------------------
# Results Display (Only if analysis complete)
# -------------------------------------------------
if st.session_state.params is not None:
    params = st.session_state.params
    risk_label = st.session_state.risk_label
    explanation = st.session_state.explanation
    disease_probability = compute_risk_probability(risk_label, params)
    
    risk_color = {
        "Low Risk": "#16a34a",
        "Moderate Risk": "#f59e0b",
        "High Risk": "#dc2626"
    }[risk_label]
    
    # Create tabs for better organization
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏠 Overview", "📊 Parameters", "📈 Visualizations", 
        "🔁 Simulations", "📋 Analysis"
    ])
    
    # ==============================================
    # TAB 1: OVERVIEW
    # ==============================================
    with tab1:
        st.markdown(f"""
        <div class="results slide-up">
          <h2>🩺 Clinical Impression</h2>
          <div class="metric highlight" style="margin: 20px 0;">
            <div class="label">Probability of Cardiac Dysfunction</div>
            <div class="value" style="color:{risk_color}; font-size:3rem; margin: 15px 0;">
              {disease_probability}%
            </div>
            <div class="hint" style="font-size:1.1rem;">{risk_label}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Risk gauge using Plotly
        if use_plotly:
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = disease_probability,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Disease Risk Probability (%)"},
                delta = {'reference': 30},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': risk_color},
                    'steps': [
                        {'range': [0, 33], 'color': "#e8f5e9"},
                        {'range': [33, 66], 'color': "#fff3e0"},
                        {'range': [66, 100], 'color': "#ffebee"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 70
                    }
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Clinical Findings
        st.markdown("<h2>📋 Key Clinical Findings</h2>", unsafe_allow_html=True)
        findings_card = st.container()
        with findings_card:
            if explanation:
                for i, e in enumerate(explanation, 1):
                    st.markdown(f"**{i}.** {e}")
            else:
                st.info("No significant abnormalities detected. Parameters within expected physiological range.")
    
    # ==============================================
    # TAB 2: PARAMETERS
    # ==============================================
    with tab2:
        st.markdown("<h2>🧬 Inferred Cardiac Parameters</h2>", unsafe_allow_html=True)
        
        # Normal ranges for reference
        healthy_params = {
            "Emax": 1.5,
            "Emin": 0.1,
            "Resistance": 1.2,
            "Compliance": 0.9,
            "Tau": 0.15,
            "V0": 10.0,
            "k": 1.0
        }
        
        # Parameter ranges (min, max, healthy)
        param_ranges = {
            "Emax": (0.5, 3.0, 1.5),
            "Emin": (0.05, 0.5, 0.1),
            "Resistance": (0.5, 3.0, 1.2),
            "Compliance": (0.1, 2.0, 0.9),
            "Tau": (0.05, 0.3, 0.15),
            "V0": (5.0, 20.0, 10.0),
            "k": (0.5, 2.0, 1.0)
        }
        
        groups = {
            "💪 Contractility": ["Emax", "Emin"],
            "🩸 Vascular Load": ["Resistance", "Compliance"],
            "⏱ Timing & Geometry": ["Tau", "V0", "k"]
        }
        
        # Display parameters with visual indicators
        for group, keys in groups.items():
            st.markdown(f"### {group}")
            cols = st.columns(len(keys))
            
            for idx, k in enumerate(keys):
                with cols[idx]:
                    value = params[k]
                    healthy = healthy_params[k]
                    min_val, max_val, _ = param_ranges[k]
                    
                    # Calculate deviation percentage
                    deviation_pct = ((value - healthy) / healthy) * 100
                    
                    # Status indicator
                    if abs(deviation_pct) < 10:
                        status = "✅ Normal"
                        status_color = "#16a34a"
                    elif abs(deviation_pct) < 30:
                        status = "⚠️ Moderate"
                        status_color = "#f59e0b"
                    else:
                        status = "❌ Abnormal"
                        status_color = "#dc2626"
                    
                    st.markdown(f"""
                    <div class="metric" style="border-left: 4px solid {status_color};">
                      <div class="label">{k}</div>
                      <div class="value">{value:.3f}</div>
                      <div style="font-size:0.75rem; color:{status_color}; margin-top:5px;">{status}</div>
                      <div style="font-size:0.7rem; color:#6b7280; margin-top:2px;">
                        Healthy: {healthy:.2f}
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
        
        # Parameter comparison chart
        if use_plotly:
            st.markdown("### 📊 Parameter Comparison with Healthy Reference")
            param_names = list(params.keys())
            param_values = [params[k] for k in param_names]
            healthy_values = [healthy_params[k] for k in param_names]
            
            fig_params = go.Figure()
            fig_params.add_trace(go.Bar(
                name='Inferred',
                x=param_names,
                y=param_values,
                marker_color='#3ba4e7'
            ))
            fig_params.add_trace(go.Bar(
                name='Healthy Reference',
                x=param_names,
                y=healthy_values,
                marker_color='#16a34a',
                opacity=0.7
            ))
            fig_params.update_layout(
                barmode='group',
                height=400,
                xaxis_title="Parameter",
                yaxis_title="Value",
                hovermode='x unified'
            )
            st.plotly_chart(fig_params, use_container_width=True)
        else:
            deviation = {k: params[k] - healthy_params[k] for k in params}
            st.bar_chart(deviation)
    
    # ==============================================
    # TAB 3: VISUALIZATIONS
    # ==============================================
    with tab3:
        try:
            V_base, P_base = simulate_pv(list(params.values()), cycles=2)
            
            # PV Loop Visualization
            st.markdown("<h2>📈 Pressure–Volume Loop</h2>", unsafe_allow_html=True)
            
            if use_plotly:
                # Interactive PV loop
                pv_df = pd.DataFrame({
                    "Volume (ml)": V_base[-400:],
                    "Pressure (mmHg)": P_base[-400:]
                })
                
                fig_pv = go.Figure()
                fig_pv.add_trace(go.Scatter(
                    x=pv_df["Volume (ml)"],
                    y=pv_df["Pressure (mmHg)"],
                    mode='lines+markers',
                    name='PV Loop',
                    line=dict(color='#3ba4e7', width=3),
                    fill='toself',
                    fillcolor='rgba(59, 164, 231, 0.2)',
                    hovertemplate='Volume: %{x:.1f} ml<br>Pressure: %{y:.1f} mmHg<extra></extra>'
                ))
                fig_pv.update_layout(
                    xaxis_title="Volume (ml)",
                    yaxis_title="Pressure (mmHg)",
                    height=500,
                    hovermode='closest',
                    showlegend=True
                )
                st.plotly_chart(fig_pv, use_container_width=True)
            else:
                pv_data = pd.DataFrame({
                    "Volume (ml)": V_base[-400:],
                    "Pressure (mmHg)": P_base[-400:]
                })
                st.line_chart(pv_data, x="Volume (ml)", y="Pressure (mmHg)", height=350)
            
            # Hemodynamic metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Max Pressure", f"{P_base.max():.1f} mmHg")
            with col2:
                st.metric("Min Pressure", f"{P_base.min():.1f} mmHg")
            with col3:
                stroke_volume = V_base.max() - V_base.min()
                st.metric("Stroke Volume", f"{stroke_volume:.1f} ml")
            with col4:
                ef_approx = (stroke_volume / V_base.max()) * 100
                st.metric("EF (approx)", f"{ef_approx:.1f}%")
            
            # Uncertainty Analysis
            if show_uncertainty:
                st.markdown("<h2>📉 Uncertainty Analysis</h2>", unsafe_allow_html=True)
                st.markdown("<div class='hint'>Monte Carlo simulation showing parameter uncertainty effects.</div>", unsafe_allow_html=True)
                
                def simulate_uncertainty(params, runs=30, noise_level=0.05):
                    curves = []
                    for _ in range(runs):
                        noisy = [p * (1 + np.random.normal(0, noise_level)) for p in params]
                        noisy = np.clip(noisy, 
                                       [0.5, 0.05, 0.5, 0.1, 0.05, 5.0, 0.5],
                                       [3.0, 0.5, 3.0, 2.0, 0.3, 20.0, 2.0])
                        _, P = simulate_pv(noisy)
                        curves.append(P[-400:])
                    return np.array(curves)
                
                with st.spinner("Computing uncertainty bounds..."):
                    uncertain_P = simulate_uncertainty(list(params.values()))
                
                if use_plotly:
                    fig_uncertainty = go.Figure()
                    x_axis = np.arange(len(uncertain_P[0]))
                    
                    fig_uncertainty.add_trace(go.Scatter(
                        x=x_axis,
                        y=uncertain_P.mean(axis=0),
                        mode='lines',
                        name='Mean',
                        line=dict(color='#3ba4e7', width=2)
                    ))
                    fig_uncertainty.add_trace(go.Scatter(
                        x=x_axis,
                        y=np.percentile(uncertain_P, 10, axis=0),
                        mode='lines',
                        name='10th Percentile',
                        line=dict(color='gray', width=1, dash='dash'),
                        opacity=0.5
                    ))
                    fig_uncertainty.add_trace(go.Scatter(
                        x=x_axis,
                        y=np.percentile(uncertain_P, 90, axis=0),
                        mode='lines',
                        name='90th Percentile',
                        line=dict(color='gray', width=1, dash='dash'),
                        fill='tonexty',
                        fillcolor='rgba(128, 128, 128, 0.1)',
                        opacity=0.5
                    ))
                    fig_uncertainty.update_layout(
                        xaxis_title="Time Point",
                        yaxis_title="Pressure (mmHg)",
                        height=400,
                        hovermode='x unified'
                    )
                    st.plotly_chart(fig_uncertainty, use_container_width=True)
                else:
                    uncertainty_data = pd.DataFrame({
                        "Mean Pressure (mmHg)": uncertain_P.mean(axis=0),
                        "10th Percentile": np.percentile(uncertain_P, 10, axis=0),
                        "90th Percentile": np.percentile(uncertain_P, 90, axis=0)
                    })
                    st.line_chart(uncertainty_data, height=300)
                
                # Uncertainty metrics
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "Pressure Range",
                        f"{uncertain_P.mean(axis=0).max() - uncertain_P.mean(axis=0).min():.1f} ± "
                        f"{np.std(uncertain_P.max(axis=1) - uncertain_P.min(axis=1)):.1f} mmHg"
                    )
                with col2:
                    cv = np.std(uncertain_P.mean(axis=0)) / np.mean(uncertain_P.mean(axis=0))
                    st.metric("Coefficient of Variation", f"{cv*100:.2f}%")
                    
        except Exception as e:
            st.warning(f"Could not generate visualizations: {e}")
    
    # ==============================================
    # TAB 4: SIMULATIONS
    # ==============================================
    with tab4:
        st.markdown("<h2>🔁 Counterfactual Digital Twin Simulation</h2>", unsafe_allow_html=True)
        st.markdown("<div class='hint'>Simulate physiological interventions and observe cardiac response.</div>", unsafe_allow_html=True)
        
        try:
            V_base, P_base = simulate_pv(list(params.values()), cycles=2)
            
            col1, col2 = st.columns(2)
            with col1:
                delta_emax = st.slider(
                    "Change Myocardial Contractility (Emax)",
                    -0.5, 0.5, 0.0, 0.05,
                    help="Positive values increase contractility"
                )
                delta_comp = st.slider(
                    "Change Vascular Compliance",
                    -0.3, 0.3, 0.0, 0.05
                )
            
            with col2:
                delta_res = st.slider(
                    "Change Systemic Vascular Resistance",
                    -0.5, 0.5, 0.0, 0.05,
                    help="Positive values increase resistance (afterload)"
                )
                delta_emin = st.slider(
                    "Change Minimal Elastance (Emin)",
                    -0.2, 0.2, 0.0, 0.05
                )
            
            cf_params = params.copy()
            cf_params["Emax"] += delta_emax
            cf_params["Resistance"] += delta_res
            cf_params["Compliance"] += delta_comp
            cf_params["Emin"] += delta_emin
            
            _, P_cf = simulate_pv(list(cf_params.values()), cycles=2)
            V_cf, _ = simulate_pv(list(cf_params.values()), cycles=2)
            
            if use_plotly:
                fig_cf = go.Figure()
                fig_cf.add_trace(go.Scatter(
                    x=np.arange(len(P_base)),
                    y=P_base,
                    mode='lines',
                    name='Baseline (Observed)',
                    line=dict(color='#3ba4e7', width=2)
                ))
                fig_cf.add_trace(go.Scatter(
                    x=np.arange(len(P_cf)),
                    y=P_cf,
                    mode='lines',
                    name='Counterfactual (Simulated)',
                    line=dict(color='#dc2626', width=2, dash='dash')
                ))
                fig_cf.update_layout(
                    xaxis_title="Time Point",
                    yaxis_title="Pressure (mmHg)",
                    height=400,
                    hovermode='x unified'
                )
                st.plotly_chart(fig_cf, use_container_width=True)
            else:
                st.line_chart({
                    "Baseline (Observed)": P_base,
                    "Counterfactual (Simulated)": P_cf
                })
            
            # Show changes
            st.markdown("### Changes from Baseline")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                stroke_base = V_base.max() - V_base.min()
                stroke_cf = V_cf.max() - V_cf.min()
                delta_sv = stroke_cf - stroke_base
                st.metric("Stroke Volume Change", f"{delta_sv:+.1f} ml")
            with col2:
                delta_pmax = P_cf.max() - P_base.max()
                st.metric("Max Pressure Change", f"{delta_pmax:+.1f} mmHg")
            with col3:
                ef_base = (stroke_base / V_base.max()) * 100
                ef_cf = (stroke_cf / V_cf.max()) * 100
                delta_ef = ef_cf - ef_base
                st.metric("EF Change", f"{delta_ef:+.1f}%")
            with col4:
                work_base = _integrate_trapezoid(P_base, V_base)
                work_cf = _integrate_trapezoid(P_cf, V_cf)
                delta_work = ((work_cf - work_base) / work_base) * 100
                st.metric("Work Change", f"{delta_work:+.1f}%")
                
        except Exception as e:
            st.warning(f"Could not run simulation: {e}")
    
    # ==============================================
    # TAB 5: ANALYSIS
    # ==============================================
    with tab5:
        st.markdown("<h2>📋 Detailed Analysis Report</h2>", unsafe_allow_html=True)
        
        # Parameter summary table
        healthy_params = {
            "Emax": 1.5, "Emin": 0.1, "Resistance": 1.2,
            "Compliance": 0.9, "Tau": 0.15, "V0": 10.0, "k": 1.0
        }
        
        analysis_data = []
        for param in params.keys():
            value = params[param]
            healthy = healthy_params[param]
            deviation = value - healthy
            deviation_pct = (deviation / healthy) * 100
            
            if abs(deviation_pct) < 10:
                status = "Normal"
            elif abs(deviation_pct) < 30:
                status = "Moderate Deviation"
            else:
                status = "Abnormal"
            
            analysis_data.append({
                "Parameter": param,
                "Inferred Value": f"{value:.4f}",
                "Healthy Reference": f"{healthy:.2f}",
                "Deviation": f"{deviation:+.4f}",
                "Deviation %": f"{deviation_pct:+.1f}%",
                "Status": status
            })
        
        df_analysis = pd.DataFrame(analysis_data)
        st.dataframe(df_analysis, use_container_width=True, hide_index=True)
        
        # Clinical findings
        st.markdown("### Clinical Interpretation")
        if explanation:
            for i, exp in enumerate(explanation, 1):
                st.markdown(f"{i}. {exp}")
        
        # Risk assessment details
        st.markdown("### Risk Assessment Breakdown")
        risk_info = {
            "Low Risk": {"threshold": "< 2.0", "description": "Parameters near expected ranges with only mild deviations"},
            "Moderate Risk": {"threshold": "2.0 - 4.5", "description": "Some parameters show clinically relevant deviations"},
            "High Risk": {"threshold": "≥ 4.5", "description": "Multiple parameters indicate significant dysfunction"}
        }
        
        current_risk = risk_info.get(risk_label, {})
        st.info(f"**Risk Level:** {risk_label} (Score threshold: {current_risk.get('threshold', 'N/A')})")
        st.markdown(f"**Description:** {current_risk.get('description', 'N/A')}")


# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("""
<footer style="margin-top: 60px; padding: 20px; text-align: center; font-size: 0.85rem; color: var(--muted);">
  ⚠️ Research prototype only. Not a diagnostic medical device.
</footer>
""", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
