import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SENSOR_FEATURES = [
    "AirTemp_K", "ProcessTemp_K", "RPM", "Torque_Nm", "ToolWear_min", "Vibration_mms"
]


class SensorAnomalyDetector:
    def __init__(self, contamination: float = 0.08, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = IsolationForest(contamination=contamination, random_state=random_state)

    def fit(self, df: pd.DataFrame) -> None:
        X_scaled = self.scaler.fit_transform(df[SENSOR_FEATURES])
        self.model.fit(X_scaled)

    def score_reading(self, reading_df: pd.DataFrame) -> dict:
        X_scaled = self.scaler.transform(reading_df[SENSOR_FEATURES])
        pred = int(self.model.predict(X_scaled)[0])  # -1 = Anomaly, 1 = Normal
        raw_score = float(self.model.decision_function(X_scaled)[0])
        return {
            "is_anomaly": pred == -1,
            "anomaly_label": "🚨 ANOMALY DETECTED" if pred == -1 else "✅ NORMAL TELEMETRY",
            "normality_score": round(raw_score, 4)
        }
    