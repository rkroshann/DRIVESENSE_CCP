import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import time
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="🚗 Engine Health Monitor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .anomaly-alert {
        background: linear-gradient(135deg, #ff6b6b, #ee5a24);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
        animation: pulse 2s infinite;
    }
    .healthy-status {
        background: linear-gradient(135deg, #56ab2f, #a8e6cf);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🚗 Engine Health Monitoring Dashboard</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🔧 Control Panel")
st.sidebar.markdown("---")

# File upload section
st.sidebar.subheader("📁 Data Upload")
uploaded_file = st.sidebar.file_uploader("Upload ECU Data CSV", type="csv", help="Upload your engine data CSV file")

# Model settings
st.sidebar.subheader("⚙️ Model Settings")
threshold_percentile = st.sidebar.slider("Anomaly Threshold (%)", 80, 99, 95, help="Higher values = more sensitive detection")
show_reconstruction = st.sidebar.checkbox("Show Reconstruction Error", value=True)
show_individual_params = st.sidebar.checkbox("Show Individual Parameters", value=False)

# Real-time simulation toggle
st.sidebar.subheader("🔄 Real-time Mode")
simulate_realtime = st.sidebar.checkbox("Simulate Real-time Data", help="Generate simulated live data")

# Main content area
if uploaded_file is not None:
    try:
        # Load and process data
        df = pd.read_csv(uploaded_file)
        features = ['rpm', 'engine_load', 'coolant_temp', 'throttle_pos', 'intake_temp']
        
        # Check if all required features exist
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            st.error(f"❌ Missing required features: {missing_features}")
            st.info("Required features: rpm, engine_load, coolant_temp, throttle_pos, intake_temp")
        else:
            data = df[features].dropna()
            
            if len(data) == 0:
                st.error("❌ No valid data found in the uploaded file")
            else:
                # Load model and make predictions
                try:
                    # Load the trained model with multiple format support
                    import os
                    model = None
                    
                    # Try different model formats
                    if os.path.exists("autoencoder.h5"):
                        try:
                            model = load_model("autoencoder.h5", compile=False)
                            st.success("✅ Model loaded from H5 format!")
                        except Exception as e:
                            st.warning(f"⚠️ H5 format failed: {e}")
                            model = None
                    
                    if model is None and os.path.exists("autoencoder.keras"):
                        try:
                            model = load_model("autoencoder.keras", compile=False)
                            st.success("✅ Model loaded from Keras format!")
                        except Exception as e:
                            st.warning(f"⚠️ Keras format failed: {e}")
                            model = None
                    
                    if model is None:
                        st.error("❌ No compatible model file found. Please train the model first using train_autoencoder.py")
                        st.stop()
                    
                    # Try to load the saved scaler, otherwise create a new one
                    try:
                        import joblib
                        if os.path.exists('scaler.pkl'):
                            scaler = joblib.load('scaler.pkl')
                            st.info("✅ Loaded saved scaler")
                        else:
                            raise FileNotFoundError("Scaler file not found")
                    except Exception as e:
                        st.warning("⚠️ No saved scaler found, creating new one")
                        scaler = MinMaxScaler()
                        scaler.fit(data)
                    
                    data_scaled = scaler.transform(data)
                    
                    # Get predictions
                    recon = model.predict(data_scaled, verbose=0)
                    mse = np.mean(np.square(data_scaled - recon), axis=1)
                    threshold = np.percentile(mse, threshold_percentile)
                    
                    # Add results to dataframe
                    df_results = data.copy()
                    df_results["recon_error"] = mse
                    df_results["anomaly"] = mse > threshold
                    df_results["timestamp"] = pd.date_range(start='2024-01-01', periods=len(df_results), freq='1min')
                    
                    # Calculate metrics
                    total_readings = len(df_results)
                    anomalies_detected = df_results["anomaly"].sum()
                    anomaly_rate = (anomalies_detected / total_readings) * 100
                    avg_recon_error = np.mean(mse)
                    max_recon_error = np.max(mse)
                    
                    # Create columns for metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>📊 Total Readings</h3>
                            <h2>{total_readings}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        if anomalies_detected > 0:
                            st.markdown(f"""
                            <div class="anomaly-alert">
                                <h3>⚠️ Anomalies</h3>
                                <h2>{anomalies_detected}</h2>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class="healthy-status">
                                <h3>✅ Status</h3>
                                <h2>Healthy</h2>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>📈 Anomaly Rate</h3>
                            <h2>{anomaly_rate:.1f}%</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col4:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>🔍 Avg Error</h3>
                            <h2>{avg_recon_error:.4f}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    
                    # Main visualization
                    if show_reconstruction:
                        st.subheader("📊 Reconstruction Error Analysis")
                        
                        # Create interactive plot
                        fig = go.Figure()
                        
                        # Add reconstruction error line
                        fig.add_trace(go.Scatter(
                            x=df_results["timestamp"],
                            y=df_results["recon_error"],
                            mode='lines',
                            name='Reconstruction Error',
                            line=dict(color='blue', width=2)
                        ))
                        
                        # Add threshold line
                        fig.add_hline(
                            y=threshold,
                            line_dash="dash",
                            line_color="red",
                            annotation_text=f"Threshold ({threshold_percentile}%)"
                        )
                        
                        # Highlight anomalies
                        anomalies = df_results[df_results["anomaly"]]
                        if len(anomalies) > 0:
                            fig.add_trace(go.Scatter(
                                x=anomalies["timestamp"],
                                y=anomalies["recon_error"],
                                mode='markers',
                                name='Anomalies',
                                marker=dict(color='red', size=10, symbol='x')
                            ))
                        
                        fig.update_layout(
                            title="Engine Health Monitoring - Reconstruction Error Over Time",
                            xaxis_title="Time",
                            yaxis_title="Reconstruction Error",
                            hovermode='x unified',
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Individual parameter analysis
                    if show_individual_params:
                        st.subheader("🔧 Individual Parameter Analysis")
                        
                        # Create subplots for each parameter
                        fig = make_subplots(
                            rows=3, cols=2,
                            subplot_titles=features,
                            vertical_spacing=0.1
                        )
                        
                        colors = ['blue', 'green', 'red', 'orange', 'purple']
                        for i, feature in enumerate(features):
                            row = (i // 2) + 1
                            col = (i % 2) + 1
                            
                            fig.add_trace(
                                go.Scatter(
                                    x=df_results["timestamp"],
                                    y=df_results[feature],
                                    mode='lines',
                                    name=feature,
                                    line=dict(color=colors[i])
                                ),
                                row=row, col=col
                            )
                        
                        fig.update_layout(
                            title="Engine Parameters Over Time",
                            height=800,
                            showlegend=False
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Anomaly details
                    if anomalies_detected > 0:
                        st.subheader("⚠️ Detected Anomalies")
                        
                        # Show anomaly details
                        anomaly_data = df_results[df_results["anomaly"]].copy()
                        anomaly_data = anomaly_data.sort_values('recon_error', ascending=False)
                        
                        # Display top anomalies
                        st.write(f"**Top {min(10, len(anomaly_data))} Most Significant Anomalies:**")
                        
                        for idx, (_, row) in enumerate(anomaly_data.head(10).iterrows()):
                            with st.expander(f"Anomaly #{idx+1} - Error: {row['recon_error']:.4f}"):
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.write("**Parameters:**")
                                    for feature in features:
                                        st.write(f"- {feature}: {row[feature]:.2f}")
                                with col2:
                                    st.write("**Timestamp:**")
                                    st.write(f"- {row['timestamp']}")
                    
                    # Health status summary
                    st.subheader("📋 Health Status Summary")
                    
                    if anomaly_rate < 5:
                        st.success("🟢 **Engine Status: HEALTHY** - Low anomaly rate detected")
                    elif anomaly_rate < 15:
                        st.warning("🟡 **Engine Status: CAUTION** - Moderate anomaly rate detected")
                    else:
                        st.error("🔴 **Engine Status: CRITICAL** - High anomaly rate detected")
                    
                    # Recommendations
                    st.subheader("💡 Recommendations")
                    if anomalies_detected > 0:
                        st.info("""
                        **Recommended Actions:**
                        - Monitor engine parameters closely
                        - Check for unusual patterns in the data
                        - Consider professional inspection if anomalies persist
                        - Review maintenance schedule
                        """)
                    else:
                        st.success("""
                        **Engine Status: Excellent**
                        - Continue regular maintenance schedule
                        - Monitor parameters periodically
                        - No immediate action required
                        """)
                
                except FileNotFoundError:
                    st.error("❌ Model file 'autoencoder.h5' not found. Please train the model first using train_autoencoder.py")
                except Exception as e:
                    st.error(f"❌ Error loading model: {str(e)}")
    
    except Exception as e:
        st.error(f"❌ Error processing file: {str(e)}")

else:
    # Welcome page when no file is uploaded
    st.markdown("""
    <div style="text-align: center; padding: 2rem;">
        <h2>🚗 Welcome to Engine Health Monitor</h2>
        <p style="font-size: 1.2rem; color: #666;">
            Upload your engine data CSV file to start monitoring your vehicle's health
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Create a sample data generator
    st.subheader("🎯 Quick Start")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **📁 Upload Your Data:**
        1. Click "Browse files" in the sidebar
        2. Select your ECU data CSV file
        3. View real-time analysis
        """)
    
    with col2:
        st.markdown("""
        **🔧 Generate Sample Data:**
        - Use the sample data generator below
        - Perfect for testing the system
        - Includes both healthy and anomalous data
        """)
    
    # Sample data generator
    st.subheader("🧪 Generate Sample Data")
    
    if st.button("Generate Sample Engine Data", type="primary"):
        # Generate sample data
        np.random.seed(42)
        n_samples = st.slider("Number of samples", 50, 500, 200)
        
        # Generate healthy data
        healthy_data = {
            "rpm": np.random.normal(900, 30, n_samples),
            "engine_load": np.random.normal(14, 1.5, n_samples),
            "coolant_temp": np.random.normal(90, 2, n_samples),
            "throttle_pos": np.random.normal(14, 1.2, n_samples),
            "intake_temp": np.random.normal(35, 1.5, n_samples)
        }
        
        # Add some anomalies
        anomaly_indices = np.random.choice(n_samples, size=int(n_samples * 0.1), replace=False)
        for idx in anomaly_indices:
            if np.random.random() > 0.5:
                healthy_data["coolant_temp"][idx] += np.random.uniform(5, 15)
            else:
                healthy_data["rpm"][idx] += np.random.uniform(100, 300)
        
        df_sample = pd.DataFrame(healthy_data)
        
        # Save sample data
        df_sample.to_csv("sample_engine_data.csv", index=False)
        st.success("✅ Sample data generated! File saved as 'sample_engine_data.csv'")
        st.download_button(
            label="📥 Download Sample Data",
            data=df_sample.to_csv(index=False),
            file_name="sample_engine_data.csv",
            mime="text/csv"
        )
    
    # Features overview
    st.subheader("🌟 Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🔍 Anomaly Detection**
        - AI-powered engine health monitoring
        - Real-time anomaly detection
        - Configurable sensitivity levels
        """)
    
    with col2:
        st.markdown("""
        **📊 Interactive Visualizations**
        - Real-time parameter charts
        - Reconstruction error analysis
        - Historical trend tracking
        """)
    
    with col3:
        st.markdown("""
        **⚡ Real-time Monitoring**
        - Live OBD-II data integration
        - Instant health status updates
        - Automated alert system
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🚗 Engine Health Monitoring System | Powered by AI & Machine Learning</p>
</div>
""", unsafe_allow_html=True)