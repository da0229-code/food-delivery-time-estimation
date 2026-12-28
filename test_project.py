import joblib, pandas as pd
from train import load, FEATURES, TARGET

def test_no_post_delivery_information():
    assert TARGET not in FEATURES and "order_id" not in FEATURES
    assert list(joblib.load("models/model.joblib").feature_names_in_) == FEATURES

def test_unseen_records_error():
    t = pd.read_csv("reports/test_predictions.csv")
    assert len(t) == 1000 and t.error.abs().mean() < 4

def test_longer_distance_takes_longer():
    X = load()[FEATURES].head(1)
    m = joblib.load("models/model.joblib")
    assert m.predict(X.assign(distance_km=15))[0] > m.predict(X.assign(distance_km=2))[0]

def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception and len(at.metric) == 1
