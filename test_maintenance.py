
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.telemetry_generator import generate_machine_telemetry
from src.anomaly_detector import SensorAnomalyDetector
from src.failure_predictor import FailurePredictor


def test_predictive_maintenance_pipeline():
    df = generate_machine_telemetry(n_samples=600, seed=42)
    detector = SensorAnomalyDetector(contamination=0.08)
    detector.fit(df)

    predictor = FailurePredictor(n_estimators=60)
    predictor.train(df)

    assert predictor.roc_auc > 85.0

    # High-stress fault scenario
    diag = predictor.diagnose(
        air_temp=300.0, process_temp=316.0, rpm=1350, torque=66.0, tool_wear=220.0, vibration=5.8
    )
    anom = detector.score_reading(diag["input_df"])

    assert diag["failure_prob_pct"] > 50.0
    assert len(diag["causes"]) >= 1
    assert isinstance(anom["is_anomaly"], bool)
    