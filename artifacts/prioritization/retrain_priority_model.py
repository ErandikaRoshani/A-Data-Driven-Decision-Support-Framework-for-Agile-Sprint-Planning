"""
retrain_priority_model.py
--------------------------
Clean retrain of the Prioritization model using the ACTUAL columns present
in priority.csv:

    Issue_ID, Story_Point, Title_Changed_After_Estimation,
    Description_Changed_After_Estimation, Story_Point_Changed_After_Estimation,
    Issue_Links_Count, Comment_Count, Status, Type, Priority

Key fix vs. the original training script: feature_names is passed to the
DMatrix, so the saved model stores REAL column names (e.g.
"Issue_Links_Count") instead of generic f0/f1/f2... This removes the need
for any index->name guessing in the Streamlit app.

Run:  python retrain_priority_model.py
Outputs (in the same folder):
    xgb_priority_final.json        - retrained Booster
    xgb_priority_features.joblib   - the real feature name list (in order)
"""

import math
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
DATA_PATH = "priority.csv"          # <-- update path if needed
OUT_MODEL_PATH = "xgb_priority_final.json"
OUT_FEATURES_PATH = "xgb_priority_features.joblib"

# ---------------------------------------------------------------------------
print("Loading:", DATA_PATH)
df = pd.read_csv(
    DATA_PATH, engine="python", sep=",", quotechar='"',
    on_bad_lines="skip", encoding="utf-8",
)
print("Rows loaded:", len(df))

# ---------------------------------------------------------------------------
# Build target: priority_value (0..1) from the Priority text column
priority_map = {
    "blocker": 1.00, "critical": 0.90, "major": 0.75, "high": 0.75,
    "medium": 0.50, "normal": 0.50, "minor": 0.30, "low": 0.30, "trivial": 0.10,
}

def map_priority_text(x):
    if pd.isna(x):
        return np.nan
    s = str(x).lower().strip()
    for k, v in priority_map.items():
        if k in s:
            return v
    try:
        return float(s)
    except Exception:
        return np.nan

df["priority_value"] = df["Priority"].apply(map_priority_text)
null_ratio = df["priority_value"].isna().mean()
print(f"NaN ratio after mapping Priority -> value: {null_ratio:.3f}")

if null_ratio > 0:
    # Fallback composite score for rows where Priority text didn't map cleanly,
    # using the same effort/stability/comment/dependency weighting idea from
    # the original script, restricted to columns we actually have.
    max_sp = df["Story_Point"].replace(0, np.nan).max()
    if pd.isna(max_sp) or max_sp == 0:
        max_sp = 1.0
    effort_score = 1.0 - (df["Story_Point"].clip(lower=0).fillna(0) / max_sp)

    risk = (
        df["Title_Changed_After_Estimation"].fillna(0).astype(float)
        + df["Description_Changed_After_Estimation"].fillna(0).astype(float)
        + df["Story_Point_Changed_After_Estimation"].fillna(0).astype(float)
    ) / 3.0
    stability_score = 1.0 - risk

    comment_score = (df["Comment_Count"].fillna(0) / 10.0).clip(0, 1)
    dependency_score = 1.0 - (df["Issue_Links_Count"].fillna(0) / 5.0).clip(0, 1)

    fallback_score = (
        0.25 * effort_score + 0.30 * stability_score
        + 0.15 * comment_score + 0.15 * dependency_score
    )
    df["priority_value"] = df["priority_value"].fillna(fallback_score)

df["priority_value"] = pd.to_numeric(df["priority_value"], errors="coerce").fillna(0).clip(0.0, 1.0)
print(df["priority_value"].describe().round(4))

# ---------------------------------------------------------------------------
# Real feature columns (exactly what's in this CSV)
features = [
    "Story_Point",
    "Title_Changed_After_Estimation",
    "Description_Changed_After_Estimation",
    "Story_Point_Changed_After_Estimation",
    "Issue_Links_Count",
    "Comment_Count",
]

data = df[features + ["priority_value"]].copy()
for c in features:
    data[c] = pd.to_numeric(data[c], errors="coerce").fillna(0.0)

X = data[features].values
y = data["priority_value"].values.astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print("Train/test sizes:", X_train.shape[0], X_test.shape[0])

# KEY FIX: pass feature_names so the saved Booster knows real column names
dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=features)
dval = xgb.DMatrix(X_test, label=y_test, feature_names=features)

params = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "eta": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": RANDOM_STATE,
    "verbosity": 1,
}

bst = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=800,
    evals=[(dtrain, "train"), (dval, "eval")],
    early_stopping_rounds=30,
    verbose_eval=25,
)

best_iter = getattr(bst, "best_iteration", None)
y_pred = bst.predict(dval, iteration_range=(0, best_iter + 1)) if best_iter is not None else bst.predict(dval)

mae = mean_absolute_error(y_test, y_pred)
rmse = math.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"\nEvaluation -> MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

importance_dict = bst.get_score(importance_type="gain")
print("\nFeature importance (real names now):")
for k, v in sorted(importance_dict.items(), key=lambda kv: -kv[1]):
    print(f"  {k}: {v:.2f}")

# ---------------------------------------------------------------------------
bst.save_model(OUT_MODEL_PATH)
joblib.dump(features, OUT_FEATURES_PATH)   # save the FULL real feature list, in order
print(f"\nSaved model -> {OUT_MODEL_PATH}")
print(f"Saved feature list -> {OUT_FEATURES_PATH}")
