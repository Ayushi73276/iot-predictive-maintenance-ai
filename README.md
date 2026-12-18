# ⚙️ Industrial IoT Predictive Maintenance & Anomaly Detection Engine

An Industry 4.0, modular **Predictive Maintenance & Sensor Anomaly Detection** platform built with **Python**, **Scikit-Learn**, **Pandas**, **NumPy**, **Matplotlib**, and **Streamlit**. The system combines **unsupervised Isolation Forest anomaly detection** with **supervised Random Forest failure probability modeling** to monitor industrial CNC/turbine telemetry, diagnose root causes, and prevent unplanned downtime.

---

## ✨ Key Capabilities
- **Dual-ML Diagnostics Pipeline:**
  - **Isolation Forest (`src/anomaly_detector.py`):** Flags abnormal multi-sensor drift without requiring labeled failure history.
  - **Balanced Random Forest (`src/failure_predictor.py`):** Predicts exact failure probability (`%`), calculates a **Machine Health Index (0–100%)**, and pinpoints root causes (*Thermal Overheat*, *Mechanical Torque/Vibration Strain*, *Tool Wear Fatigue*).
- **Real-Time Scenario Simulator:** Test live sensor sliders or one-click fault presets (*Normal Baseline*, *Thermal Overheat*, *Critical Torque/Vibration Fault*).
- **Fleet Telemetry Analytics:** Visualizes Torque vs. Vibration failure clusters and per-machine failure distributions across a 6-unit CNC fleet.

---

## 📂 Project Architecture

```text
iot-predictive-maintenance-ai/
├── data/
│   ├── __init__.py               # Data package initializer
│   └── telemetry_generator.py    # Multi-sensor industrial telemetry & fault simulator
├── src/
│   ├── __init__.py               # Core ML package initializer
│   ├── anomaly_detector.py       # Isolation Forest unsupervised anomaly detector
│   └── failure_predictor.py      # Random Forest failure risk & root-cause engine
├── tests/
│   └── test_maintenance.py       # Automated pytest unit tests
├── app.py                        # Interactive Industry 4.0 Diagnostics Dashboard
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
