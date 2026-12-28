"""Train, compare and save delivery-time models. Run: python train.py"""
import json, joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Only information known when the order is placed. order_id and the target are excluded.
NUM = ["preparation_time_min", "distance_km", "active_orders_nearby", "order_hour"]
CAT = ["traffic", "weather"]
FEATURES, TARGET = NUM + CAT, "delivery_time_min"

def load(path="data/06_food_delivery_time.csv"):
    d = pd.read_csv(path).drop_duplicates()
    d = d.dropna(subset=[TARGET])
    return d[(d[TARGET] > 0) & ~(d.distance_km <= 0) & ~(d.preparation_time_min < 0)]

def main():
    d = load()
    Xtr, Xte, ytr, yte = train_test_split(d[FEATURES], d[TARGET], test_size=0.2, random_state=42)
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
                             ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), CAT)])
    models = {
        "Baseline (mean)": (DummyRegressor(), {}),
        "Linear Regression": (LinearRegression(), {}),
        "KNN": (KNeighborsRegressor(), {"m__n_neighbors": [5, 11, 21], "m__weights": ["uniform", "distance"]}),
        "Decision Tree": (DecisionTreeRegressor(random_state=42), {"m__max_depth": [5, 8, 12], "m__min_samples_leaf": [5, 15]}),
        "Random Forest": (RandomForestRegressor(n_estimators=200, random_state=42), {"m__max_depth": [10, None], "m__min_samples_leaf": [2, 5]}),
        "SVR": (SVR(), {"m__C": [10, 50], "m__epsilon": [0.5, 2]}),
    }
    rows, fitted = [], {}
    for name, (model, grid) in models.items():
        s = GridSearchCV(Pipeline([("pre", pre), ("m", model)]), grid, n_jobs=-1,
                         cv=KFold(5, shuffle=True, random_state=42), scoring="neg_mean_absolute_error").fit(Xtr, ytr)
        p = s.predict(Xte)
        fitted[name] = s.best_estimator_
        rows.append({"model": name, "cv_MAE": -s.best_score_, "test_MAE": mean_absolute_error(yte, p),
                     "test_RMSE": root_mean_squared_error(yte, p), "test_R2": r2_score(yte, p), "params": str(s.best_params_)})
    res = pd.DataFrame(rows).sort_values("cv_MAE")
    best = res.iloc[0].model   # chosen by cross-validation, never by test score
    pred = fitted[best].predict(Xte)
    out = Xte.assign(actual=yte, predicted=pred, error=pred - yte)
    out.to_csv("reports/test_predictions.csv", index_label="row")
    res.to_csv("reports/model_comparison.csv", index=False)
    joblib.dump(fitted[best], "models/model.joblib", compress=3)
    q90 = float(np.quantile(np.abs(out.error), 0.9))
    json.dump({"model": best, "abs_error_q90": q90,
               "ranges": {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in NUM}},
              open("models/metadata.json", "w"), indent=2)
    print(res.round(3).to_string(index=False)); print("Best:", best, "q90:", round(q90, 2))
    print(out.reindex(out.error.abs().sort_values(ascending=False).index).head(5).round(1).to_string())
    for c in CAT: print(out.error.abs().groupby(out[c]).mean().round(2))
    print(out.error.abs().groupby(pd.cut(out.distance_km, [0, 5, 10, 15, 20])).mean().round(2))

if __name__ == "__main__":
    main()
