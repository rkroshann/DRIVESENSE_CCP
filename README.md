# Engine Health Monitoring with Autoencoder

## Overview
This project uses an Autoencoder model to detect anomalies in vehicle engine health using real or simulated OBD-II data.

## Features
- Train on healthy engine data
- Detect engine anomalies using reconstruction error
- Live OBD-II data collection with ELM327
- Streamlit dashboard for visualization

## Requirements
- Python 3.x
- Packages: pandas, numpy, matplotlib, scikit-learn, tensorflow, obd, streamlit

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_autoencoder.py
```

### 3. Collect live OBD-II data
```bash
python collect_obd_data.py
```

### 4. Launch dashboard
```bash
streamlit run dashboard.py
```
