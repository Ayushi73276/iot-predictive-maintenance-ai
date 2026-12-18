import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data.telemetry_generator import generate_machine_telemetry
from src.anomaly_detector import SensorAnomalyDetector
from src.failure_predictor import FailurePredictor

st.set_page_config(page_title="Industrial IoT Predictive Maintenance AI", page_icon="⚙️", layout="wide")


@st.cache_resource
def load_maintenance_engines():
    df = generate_machine_telemetry(n_samples=1500, seed=42)
    detector = SensorAnomalyDetector(contamination=0.08)
    detector.fit(df)

    predictor = FailurePredictor(n_estimators=150)
    predictor.train(df)
    return df, detector, predictor


telemetry_df, anomaly_detector, failure_predictor = load_maintenance_engines()

st.title("⚙️ Industrial IoT Predictive Maintenance & Anomaly Detection Engine")
st.write("Industry 4.0 **Dual-ML Diagnostics System** combining **Isolation Forest** anomaly detection and **Random Forest** failure prediction across live machine sensor telemetry.")

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
k1.metric("Failure Model ROC-AUC", f"{failure_predictor.roc_auc}%", "Balanced Random Forest")
k2.metric("Model F1-Score", f"{failure_predictor.f1}%", "Stratified Holdout")
k3.metric("Fleet Sensors Monitored", "6 Machines", "Temp, RPM, Torque, Vibration")
k4.metric("Telemetry Records", f"{len(telemetry_df):,}", "Historical Baseline")

st.divider()

tab1, tab2 = st.tabs(["🔬 Live Sensor Diagnostics", "📊 Fleet Telemetry & Failure Analytics"])

with tab1:
    c_in, c_out = st.columns([1.05, 1.15])

    with c_in:
        st.subheader("Simulate Real-Time Machine Sensor Input")
        preset = st.selectbox("Quick Machine Scenario:", [
            "Normal Operating Baseline",
            "Thermal Overheat Warning",
            "Critical Torque & Bearing Vibration Fault"
        ])

        if preset == "Thermal Overheat Warning":
            d_air, d_proc, d_rpm, d_torq, d_wear, d_vib = 301.0, 316.0, 1480, 44.0, 120.0, 2.8
        elif preset == "Critical Torque & Bearing Vibration Fault":
            d_air, d_proc, d_rpm, d_torq, d_wear, d_vib = 300.5, 312.0, 1280, 68.0, 222.0, 6.2
        else:
            d_air, d_proc, d_rpm, d_torq, d_wear, d_vib = 300.0, 309.5, 1520, 38.0, 65.0, 2.0

        air_temp = st.slider("Air Temperature (K)", 294.0, 306.0, d_air, 0.5)
        process_temp = st.slider("Process Temperature (K)", 305.0, 322.0, d_proc, 0.5)
        rpm = st.slider("Rotational Speed (RPM)", 900, 2600, int(d_rpm), 10)
        torque = st.slider("Torque Load (Nm)", 10.0, 80.0, d_torq, 0.5)
        tool_wear = st.slider("Tool Wear (Minutes)", 0.0, 240.0, d_wear, 1.0)
        vibration = st.slider("Bearing Vibration (mm/s RMS)", 0.5, 9.0, d_vib, 0.1)

    with c_out:
        st.subheader("AI Diagnostics & Health Verdict")
        diag = failure_predictor.diagnose(air_temp, process_temp, rpm, torque, tool_wear, vibration)
        anom = anomaly_detector.score_reading(diag["input_df"])

        m1, m2, m3 = st.columns(3)
        m1.metric("Failure Risk", f"{diag['failure_prob_pct']}%")
        m2.metric("Health Index", f"{diag['health_index_pct']}%")
        m3.metric("Sensor Status", "Anomaly" if anom["is_anomaly"] else "Normal")

        st.progress(int(diag["health_index_pct"]))

        if diag["failure_prob_pct"] >= 65.0:
            st.error(f"**{diag['recommended_action']}**")
        elif diag["failure_prob_pct"] >= 30.0:
            st.warning(f"**{diag['recommended_action']}**")
        else:
            st.success(f"**{diag['recommended_action']}**")

        st.info(f"**Isolation Forest Signal:** {anom['anomaly_label']} (Normality Score: `{anom['normality_score']}`)")

        st.markdown("**Root-Cause Diagnostics:**")
        if diag["causes"]:
            for c in diag["causes"]:
                st.write(f"- ⚠️ {c}")
        else:
            st.write("- ✅ All thermal, mechanical, and wear sensors are within safe engineering tolerances.")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Torque vs. Bearing Vibration (Failure Map)")
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.6))
        healthy = telemetry_df[telemetry_df["Failure"] == 0]
        failed = telemetry_df[telemetry_df["Failure"] == 1]
        ax1.scatter(healthy["Torque_Nm"], healthy["Vibration_mms"], alpha=0.35, s=12, label="Healthy", color="#38bdf8")
        ax1.scatter(failed["Torque_Nm"], failed["Vibration_mms"], alpha=0.85, s=22, label="Failure", color="#ef4444")
        ax1.set_xlabel("Torque (Nm)")
        ax1.set_ylabel("Vibration (mm/s)")
        ax1.legend()
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        st.pyplot(fig1)

    with c2:
        st.subheader("Failure Count by Machine Unit")
        fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
        telemetry_df.groupby("MachineID")["Failure"].sum().plot(kind="bar", color="#f59e0b", ax=ax2)
        ax2.set_ylabel("Logged Failures")
        ax2.tick_params(axis="x", rotation=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        st.pyplot(fig2)
        