import json, joblib, pandas as pd, streamlit as st
from train import FEATURES, NUM

st.set_page_config(page_title="Delivery Time Estimator", layout="wide")
model = joblib.load("models/model.joblib")
meta = json.load(open("models/metadata.json"))
test = pd.read_csv("reports/test_predictions.csv")
st.title("Food Delivery Time Estimator")
st.warning("Estimates are not guaranteed arrival times. Trained on synthetic data, not a live delivery network.")

def out_of_range(df):
    return pd.DataFrame({c: ~df[c].between(*meta["ranges"][c]) for c in NUM})

def invalid(df):
    return (df[NUM].isna().any(axis=1) | (df.distance_km <= 0) | (df.preparation_time_min < 0)
            | (df.active_orders_nearby < 0) | ~df.order_hour.between(0, 23)
            | ~df.traffic.isin(["low", "medium", "high"]) | ~df.weather.isin(["clear", "rain", "windy"]))

one, batch, dash, comp = st.tabs(["Estimate", "Import orders", "Test dashboard", "Models"])
with one:
    a, b = st.columns(2)
    row = {"preparation_time_min": a.number_input("Expected preparation time (min)", 0.0, 240.0, 17.0),
           "distance_km": a.number_input("Distance (km)", 0.1, 100.0, 8.0),
           "active_orders_nearby": a.number_input("Active orders nearby", 0, 100, 5),
           "order_hour": b.number_input("Order hour (0-23)", 0, 23, 18),
           "traffic": b.selectbox("Traffic", ["low", "medium", "high"], 1),
           "weather": b.selectbox("Weather", ["clear", "rain", "windy"])}
    if st.button("Estimate"):
        X = pd.DataFrame([row])
        bad = [c for c, v in out_of_range(X).iloc[0].items() if v]
        if bad:
            st.error(f"Outside the training range, estimate is unreliable: {', '.join(bad)}")
        y = model.predict(X[FEATURES])[0]
        st.metric("Estimated delivery time", f"{y:.0f} min")
        st.caption(f"90% of held-out errors were within ±{meta['abs_error_q90']:.0f} min.")
with batch:
    f = st.file_uploader("CSV with the order columns (actual delivery_time_min optional)", type="csv")
    if f:
        d = pd.read_csv(f)
        missing = set(FEATURES) - set(d.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(sorted(missing))}")
        else:
            d[NUM] = d[NUM].apply(pd.to_numeric, errors="coerce")
            bad = invalid(d)
            st.write(f"{bad.sum()} invalid rows skipped.")
            d = d[~bad].copy()
            if len(d):
                d["predicted_min"] = model.predict(d[FEATURES]).round(1)
                d["out_of_range"] = out_of_range(d).any(axis=1)
                if "delivery_time_min" in d:
                    st.metric("MAE on this file", f"{(d.predicted_min - d.delivery_time_min).abs().mean():.2f} min")
                    st.caption("Rows used in training will look better than new orders.")
                st.dataframe(d)
                st.download_button("Download predictions", d.to_csv(index=False), "predictions.csv")
with dash:
    st.subheader("Actual vs predicted (unseen records)")
    st.scatter_chart(test, x="actual", y="predicted")
    st.subheader("Error distribution (predicted − actual, min)")
    bins = test.error.round().value_counts().sort_index()
    st.bar_chart(bins)
    by = st.selectbox("Mean absolute error by", ["distance_km", "order_hour", "traffic", "weather", "active_orders_nearby", "preparation_time_min"])
    key = test[by]
    if by in ("distance_km", "preparation_time_min"):
        key = pd.qcut(key, 5).astype(str)
    st.bar_chart(test.error.abs().groupby(key, sort=by not in ("distance_km", "preparation_time_min")).mean())
    st.subheader("Largest errors")
    st.dataframe(test.loc[test.error.abs().nlargest(10).index])
with comp:
    st.write(f"Selected by cross-validation: **{meta['model']}**")
    st.dataframe(pd.read_csv("reports/model_comparison.csv"))
