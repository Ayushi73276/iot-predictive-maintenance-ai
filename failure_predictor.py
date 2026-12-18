import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score

MODEL_FEATURES = [
    "AirTemp_K", "ProcessTemp_K", "TempDiff_K", "RPM", "Torque_Nm", "ToolWear_min", "Vibration_mms", "Power_W"
]


class FailurePredictor:
    def __init__(self, n_estimators: int = 150, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=random_state
        )
        self.roc_auc = 0.0
        self.f1 = 0.0

    def train(self, df: pd.DataFrame) -> None:
        X = df[MODEL_FEATURES]
        y = df["Failure"]

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        self.model.fit(X_tr, y_tr)

        probs = self.model.predict_proba(X_te)[:, 1]
        preds = (probs >= 0.5).astype(int)

        self.roc_auc = round(float(roc_auc_score(y_te, probs)) * 100, 1)
        self.f1 = round(float(f1_score(y_te, preds)) * 100, 1)

        # Refit on full telemetry dataset for production inference
        self.model.fit(X, y)

    def diagnose(self, air_temp: float, process_temp: float, rpm: float, torque: float, tool_wear: float, vibration: float) -> dict:
        temp_diff = process_temp - air_temp
        power_watts = torque * (rpm * 2 * 3.1415926535 / 60.0)

        row = pd.DataFrame([{
            "AirTemp_K": air_temp,
            "ProcessTemp_K": process_temp,
            "TempDiff_K": temp_diff,
            "RPM": rpm,
            "Torque_Nm": torque,
            "ToolWear_min": tool_wear,
            "Vibration_mms": vibration,
            "Power_W": power_watts
        }])

        fail_prob = round(float(self.model.predict_proba(row[MODEL_FEATURES])[0, 1]) * 100, 1)
        health_index = round(max(0.0, 100.0 - fail_prob), 1)

        causes = []
        if temp_diff > 13.0 and process_temp > 312.5:
            causes.append("Thermal Overheat Risk (Elevated Process-to-Air Temp Delta)")
        if torque > 55.0 or vibration > 4.0:
            causes.append("Mechanical Strain / Bearing Vibration Spike")
        if tool_wear > 195.0:
            causes.append("Tool Wear Fatigue (Exceeds Recommended Operating Life)")

        if fail_prob >= 65.0:
            action = "🛑 IMMEDIATE SHUTDOWN & MAINTENANCE INSPECTION"
        elif fail_prob >= 30.0:
            action = "⚠️ SCHEDULE PREVENTIVE MAINTENANCE WITHIN 24 HRS"
        else:
            action = "✅ CONTINUE NORMAL PRODUCTION"

        return {
            "failure_prob_pct": fail_prob,
            "health_index_pct": health_index,
            "causes": causes,
            "recommended_action": action,
            "input_df": row
        }
    