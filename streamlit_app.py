"""
streamlit_app.py
-----------------
MSc Final Presentation GUI — demonstrates all 4 models:
  1. Effort Estimation (XGBoost + SBERT)
  2. Prioritization (XGBoost + 0/1 Knapsack)
  3. Developer Recommendation (SBERT similarity + OR-Tools optimization)
  4. Risk Analysis (KMeans + IsolationForest + best classifier)

Run with:  streamlit run streamlit_app.py

All model/data paths are configurable in the sidebar so you can point this
at wherever you copy your saved .pkl/.json artifacts and CSVs
(e.g. after downloading from Google Drive onto your demo laptop).
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="A Data-Driven Decision Support Framework for Agile Sprint Planning", layout="wide")

# ---------------------------------------------------------------------------
# SIDEBAR: configurable artifact paths
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Configuration")
st.sidebar.caption("Local copies of the saved model artifacts")

BASE_DIR = st.sidebar.text_input("Base artifacts folder", value="./artifacts")

EFFORT_DIR = os.path.join(BASE_DIR, "story_point_model")
PRIORITY_MODEL_PATH = os.path.join(BASE_DIR, "xgb_priority_final.json")
PRIORITY_FEATURES_PATH = os.path.join(BASE_DIR, "xgb_priority_features.joblib")
DEV_REC_DIR = os.path.join(BASE_DIR, "developer_model")
RISK_DIR = os.path.join(BASE_DIR, "risk_model")

st.sidebar.markdown("---")

# ---------------------------------------------------------------------------
# CACHED LOADERS  (so SBERT / models only load once per session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading SBERT encoder...")
def load_sbert():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Loading effort estimation model...")
def load_effort_model():
    model = joblib.load(os.path.join(EFFORT_DIR, "xgb_model.pkl"))
    pca = joblib.load(os.path.join(EFFORT_DIR, "pca.pkl"))
    scaler = joblib.load(os.path.join(EFFORT_DIR, "scaler.pkl"))
    return model, pca, scaler


@st.cache_data(show_spinner="Loading effort test data...")
def load_effort_test_data():
    return pd.read_csv(os.path.join(EFFORT_DIR, "df_test_raw.csv"))


@st.cache_resource(show_spinner="Loading prioritization model...")
def load_priority_model():
    import xgboost as xgb
    bst = xgb.Booster()
    bst.load_model(PRIORITY_MODEL_PATH)
    features = joblib.load(PRIORITY_FEATURES_PATH)
    return bst, features


@st.cache_resource(show_spinner="Loading developer recommendation artifacts...")
def load_dev_rec_artifacts():
    le = joblib.load(os.path.join(DEV_REC_DIR, "label_encoder.pkl"))
    embeddings = np.load(os.path.join(DEV_REC_DIR, "embeddings.npy"))
    return le, embeddings


@st.cache_data(show_spinner="Loading developer feature data...")
def load_dev_feature_data():
    return pd.read_csv(os.path.join(DEV_REC_DIR, "developer_issue_features.csv"))


@st.cache_resource(show_spinner="Loading risk analysis model...")
def load_risk_artifacts():
    best_model = joblib.load(os.path.join(RISK_DIR, "best_model.pkl"))
    base_scaler = joblib.load(os.path.join(RISK_DIR, "base_scaler.pkl"))
    final_scaler = joblib.load(os.path.join(RISK_DIR, "final_scaler.pkl"))
    kmeans = joblib.load(os.path.join(RISK_DIR, "kmeans.pkl"))
    iso = joblib.load(os.path.join(RISK_DIR, "iso.pkl"))
    le = joblib.load(os.path.join(RISK_DIR, "label_encoder.pkl"))
    features = joblib.load(os.path.join(RISK_DIR, "features.pkl"))
    return best_model, base_scaler, final_scaler, kmeans, iso, le, features


def safe_load(loader_fn, *args, **kwargs):
    """Wrap a loader so a missing-file error shows a friendly message instead of crashing the app."""
    try:
        return loader_fn(*args, **kwargs), None
    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
st.title("A Data-Driven Decision Support Framework for Agile Sprint Planning")

tab1, tab2, tab3, tab4 = st.tabs([
    "📏 Effort Estimation",
    "📊 Prioritization",
    "👤 Developer Recommendation",
    "⚠️ Risk Analysis",
])

# Force SBERT to load immediately when app starts, not on first button click
with st.spinner("Loading AI models..."):
    load_sbert()

# ===========================================================================
# TAB 1 — EFFORT ESTIMATION
# ===========================================================================
with tab1:
    st.header("Effort Estimation (Story Points)")
    #st.write("SBERT text embeddings + PCA + XGBoost regression, trained on TAWOS historical issues.")

    artifacts, err = safe_load(load_effort_model)
    test_df, err2 = safe_load(load_effort_test_data)

    if err or err2:
        st.warning(f"Could not load effort model/data yet. Set the correct Base artifacts folder in the sidebar.\n\n{err or err2}")
    else:
        model, pca, scaler = artifacts

        mode = st.radio("Input source", ["Pick a real issue", "Enter a new issue manually"], horizontal=True, key="effort_mode")

        if mode == "Pick a real issue":
            idx = st.selectbox("Select a historical issue", test_df.index[:50],
                                format_func=lambda i: test_df.loc[i, "Title"][:80])
            row = test_df.loc[idx]
            title, desc, comp = row["Title"], row["Description"], row["Component_ID"]
            links, churn, dev_avg, velocity = (
                row["issue_links_count"], row["issue_churn_count"],
                row["developer_avg_story_points"], row["sprint_velocity"],
            )
            st.info(f"Actual story points on record: **{row['Story_Point']}**")
        else:
            title = st.text_input("Title", "Add validation for email field in registration form")
            desc = st.text_area("Description", "Ensure that the email field validates proper format before submission.")
            comp = st.text_input("Component ID", "AUTH")
            col1, col2 = st.columns(2)
            with col1:
                links = st.number_input("Issue links count", 0, 20, 0)
                churn = st.number_input("Issue churn count", 0, 20, 0)
            with col2:
                dev_avg = st.number_input("Developer avg story points", 0.0, 40.0, 3.0)
                velocity = st.number_input("Sprint velocity", 0.0, 200.0, 25.0)

        if st.button("Predict Story Points", type="primary"):
            sbert = load_sbert()
            text = f"{title}. {desc}. {comp}"
            emb = sbert.encode([text])
            X_text = pca.transform(emb)
            X_extra = scaler.transform([[links, churn, dev_avg, velocity]])
            X_final = np.hstack([X_text, X_extra])
            pred = np.clip(np.expm1(model.predict(X_final)), 0, 40)[0]
            st.success(f"Predicted Story Points: **{pred:.1f}**")

# ===========================================================================
# TAB 2 — PRIORITIZATION
# ===========================================================================
with tab2:
    st.header("Backlog Prioritization")

    bst_features, err = safe_load(load_priority_model)
    if err:
        st.warning(f"Could not load priority model. Check sidebar paths.\n\n{err}")
    else:
        bst, top_features = bst_features

        # Detect whether this model was saved with real feature names
        # (after using retrain_priority_model.py) or generic f0/f1/f2...
        # (the original training script's output).
        is_generic = all(f.startswith("f") and f[1:].isdigit() for f in top_features)

        FEATURE_CANDIDATES = [
            "Story_Point", "story_point", "story_point_src", "Story_Point_capped",
            "Title_Changed_After_Estimation", "title_changed_after_estimation",
            "Description_Changed_After_Estimation", "description_changed_after_estimation",
            "Story_Point_Changed_After_Estimation", "story_point_changed_after_estimation",
            "Issue_Links_Count", "issue_links_count",
            "Comment_Count", "comment_count",
        ]

        if is_generic:
            st.warning(
                "This model was saved with generic XGBoost feature names (f0, f1...) "
                "rather than real column names. Run `retrain_priority_model.py` to "
                "produce a clean model and skip this warning."
            )
        #st.caption(f"Model feature names: {', '.join(top_features)}")

        csv_file = st.file_uploader("Upload a backlog CSV", type="csv", key="priority_csv")
        capacity = st.slider("Sprint capacity (story points)", 5, 100, 20)

        if csv_file is not None:
            try:
                backlog_df = pd.read_csv(
                    csv_file,
                    engine="python",
                    sep=",",
                    quotechar='"',
                    on_bad_lines="skip",
                    encoding="utf-8",
                )
            except Exception as e:
                st.error(f"Could not parse CSV even with the lenient parser: {e}")
                st.stop()

            st.caption(f"Loaded {len(backlog_df)} rows (malformed rows, if any, were skipped).")

            if not is_generic:
                # Clean path: model already has real column names — use directly.
                missing = [f for f in top_features if f not in backlog_df.columns]
                if missing:
                    st.error(f"Uploaded CSV is missing required columns: {missing}")
                    real_columns = None
                else:
                    real_columns = top_features
            else:
                # Legacy path: map generic f-indices back to real column names
                # using the same order/filter the original training script used.
                available_in_order = [c for c in FEATURE_CANDIDATES if c in backlog_df.columns]
                referenced_indices = [int(f[1:]) for f in top_features]
                n_expected = max(referenced_indices) + 1

                if len(available_in_order) < n_expected:
                    st.error(
                        f"The model references feature index f{max(referenced_indices)}, which means it "
                        f"was trained with at least {n_expected} input columns — but only "
                        f"{len(available_in_order)} matching columns were found in this CSV "
                        f"({available_in_order}). This means the model was trained on a "
                        f"different (larger) version of the dataset than the one uploaded. "
                        f"Run `retrain_priority_model.py` against this exact CSV to fix this permanently."
                    )
                    real_columns = None
                else:
                    feature_mapping = {f"f{i}": available_in_order[i] for i in range(n_expected)}
                    st.write("**Auto-mapped feature names** (verify against your training importance plot):")
                    st.json(feature_mapping)
                    real_columns = [feature_mapping[f] for f in top_features]

            if real_columns is not None:
                import xgboost as xgb
                X = backlog_df[real_columns].apply(pd.to_numeric, errors="coerce").fillna(0).values
                dmat = xgb.DMatrix(X, feature_names=real_columns)
                backlog_df["predicted_priority_value"] = bst.predict(dmat)
                backlog_df["priority_value_int"] = (backlog_df["predicted_priority_value"] * 1000).round().astype(int)

                sp_col = next((c for c in ["Story_Point", "story_point"] if c in backlog_df.columns), None)
                if sp_col is None:
                    st.error("CSV needs a Story_Point column to run the knapsack optimizer.")
                else:
                    backlog_df["weight_sp"] = pd.to_numeric(backlog_df[sp_col], errors="coerce").fillna(0).astype(int)

                    if st.button("Run Knapsack Optimization", type="primary"):
                        items = [(i, int(r["weight_sp"]), int(r["priority_value_int"]))
                                 for i, r in backlog_df.iterrows() if r["weight_sp"] > 0]

                        dp = [[0] * (capacity + 1) for _ in range(len(items) + 1)]
                        for i in range(1, len(items) + 1):
                            idx, wt, val = items[i - 1]
                            for cap in range(capacity + 1):
                                dp[i][cap] = dp[i - 1][cap]
                                if wt <= cap:
                                    dp[i][cap] = max(dp[i][cap], dp[i - 1][cap - wt] + val)

                        chosen, cap = [], capacity
                        for i in range(len(items), 0, -1):
                            if dp[i][cap] != dp[i - 1][cap]:
                                chosen.append(items[i - 1])
                                cap -= items[i - 1][1]
                        chosen.reverse()

                        st.success(f"Selected {len(chosen)} issues · total value {dp[len(items)][capacity]} "
                                   f"· capacity used {capacity - cap}/{capacity}")
                        chosen_df = backlog_df.loc[[c[0] for c in chosen]]
                        st.dataframe(chosen_df[[sp_col, "predicted_priority_value"]])
        else:
            st.info("Upload a backlog CSV to run prioritization + sprint selection.")

# ===========================================================================
# TAB 3 — DEVELOPER RECOMMENDATION (OPTIMIZATION-BASED)
# ===========================================================================
with tab3:
    st.header("Developer Recommendation")

    dev_df, err = safe_load(load_dev_feature_data)
    if err:
        st.warning(f"Could not load developer feature data. Check sidebar paths.\n\n{err}")
    else:
        # ── Algorithm selector ────────────────────────────────────────────
        algo = st.radio(
            "Choose an optimization algorithm below to solve the sprint-level assignment.",
            ["OR-Tools CP-SAT", "Genetic Algorithm"],
            horizontal=True,
        )
        using_ga = algo.startswith("Genetic")

        if using_ga:
            with st.expander("🧬 GA hyperparameters"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    pop_size = st.slider("Population size", 20, 300, 100, step=10)
                    generations = st.slider("Generations", 50, 500, 200, step=50)
                with col2:
                    cx_rate = st.slider("Crossover rate", 0.5, 1.0, 0.8, step=0.05)
                    mut_rate = st.slider("Mutation rate", 0.01, 0.3, 0.05, step=0.01)
                with col3:
                    tourn_size = st.slider("Tournament size", 2, 10, 5)
                    ga_seed = st.number_input("Random seed", value=42)

        st.markdown("---")

        # ── Data setup ───────────────────────────────────────────────────
        st.subheader("1. Issues to assign this sprint")
        n_issues = st.slider("Number of sample issues", 3, 20, 8)
        sample_issues = dev_df.drop_duplicates(subset=["title"]).sample(
            n=min(n_issues, len(dev_df)), random_state=1
        ).reset_index(drop=True)
        st.dataframe(sample_issues[["title", "story_points", "component_id"]])

        st.subheader("2. Developer pool & capacity")
        devs = dev_df.drop_duplicates(subset=["developer_id"])[
            ["developer_id", "current_workload"]
        ].dropna().head(8).reset_index(drop=True)
        devs["capacity"] = st.slider("Sprint capacity per developer (story points)", 5, 50, 15)
        st.dataframe(devs)

        # ── Run ───────────────────────────────────────────────────────────
        if st.button("Run Assignment Optimization", type="primary"):
            sbert = load_sbert()
            from optimizer import (
                Issue, Developer,
                build_utility_matrix,
                solve_assignment,
                solve_assignment_ga,
            )

            # build embeddings
            issue_texts = (
                    sample_issues["title"].fillna("") + " " +
                    sample_issues["description"].fillna("")
            ).tolist()
            issue_embs = sbert.encode(issue_texts, normalize_embeddings=True)

            dev_profiles = {}
            for d in devs["developer_id"]:
                dev_rows = dev_df[dev_df["developer_id"] == d]
                texts = (
                                dev_rows["title"].fillna("") + " " +
                                dev_rows["description"].fillna("")
                        ).tolist()[:20]
                if not texts:
                    continue
                embs = sbert.encode(texts, normalize_embeddings=True)
                mean = embs.mean(axis=0)
                dev_profiles[d] = mean / (np.linalg.norm(mean) + 1e-9)

            dev_ids = list(dev_profiles.keys())
            utility = build_utility_matrix(
                issue_embs, dev_profiles, dev_ids,
                workload_penalty_weight=0.01,
                dev_current_workload=dict(
                    zip(devs["developer_id"], devs["current_workload"])
                ),
            )

            issues_list = [
                Issue(
                    id=str(i),
                    title=row["title"],
                    cost=int(row["story_points"]) if pd.notna(row["story_points"]) else 1,
                )
                for i, row in sample_issues.iterrows()
            ]
            devs_list = [
                Developer(
                    id=d,
                    capacity=int(devs.loc[devs.developer_id == d, "capacity"].iloc[0]),
                )
                for d in dev_ids
            ]

            # ── solve ────────────────────────────────────────────────────
            if using_ga:
                with st.spinner(f"Running Genetic Algorithm ({generations} generations)..."):
                    result = solve_assignment_ga(
                        issues_list, devs_list, utility,
                        population_size=pop_size,
                        generations=generations,
                        crossover_rate=cx_rate,
                        mutation_rate=mut_rate,
                        tournament_size=tourn_size,
                        random_seed=int(ga_seed),
                    )
            else:
                with st.spinner("Running OR-Tools CP-SAT..."):
                    result = solve_assignment(issues_list, devs_list, utility)

            # ── results ──────────────────────────────────────────────────
            st.success(
                f"**Status:** {result['status']}  ·  "
                f"**Total utility:** {result['total_utility']:.4f}  ·  "
                f"**Assigned:** {len(result['assignments'])}/{len(issues_list)} issues"
            )

            if result["assignments"]:
                st.subheader("Assignment Plan")
                st.dataframe(pd.DataFrame(result["assignments"]))

            if result["unassigned_issues"]:
                st.warning(
                    f"Unassigned issues (capacity exhausted): "
                    f"{result['unassigned_issues']}"
                )

            # GA-only: show fitness evolution chart
            if using_ga and "history" in result:
                st.subheader("🧬 Fitness Evolution")
                st.caption(
                    "Shows how the best solution's total utility improved "
                    "across generations. A plateau means the GA has converged."
                )
                hist_df = pd.DataFrame({
                    "Generation": range(1, len(result["history"]) + 1),
                    "Best Fitness": result["history"],
                })
                st.line_chart(hist_df.set_index("Generation"))

            # utility heatmap (both algorithms)
            st.subheader("Utility Matrix (SBERT similarity)")
            st.caption("Darker = higher skill match between issue and developer.")
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(
                figsize=(max(6, len(dev_ids)), max(4, len(issues_list) // 2))
            )
            sns.heatmap(
                utility,
                xticklabels=dev_ids,
                yticklabels=[f"I{i}: {sample_issues.loc[i, 'title'][:30]}..."
                             for i in range(len(issues_list))],
                cmap="YlOrRd",
                ax=ax,
                annot=True,
                fmt=".2f",
            )
            ax.set_xlabel("Developer")
            ax.set_ylabel("Issue")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ===========================================================================
# TAB 4 — RISK ANALYSIS
# ===========================================================================
with tab4:
    st.header("Risk Analysis")

    artifacts, err = safe_load(load_risk_artifacts)
    if err:
        st.warning(f"Could not load risk model. Check sidebar paths.\n\n{err}")
    else:
        best_model, base_scaler, final_scaler, kmeans, iso, le, features = artifacts

        test_path = os.path.join(RISK_DIR, "test_dataset_original.csv")
        if os.path.exists(test_path):
            risk_test_df = pd.read_csv(test_path)
            st.subheader("Sample from test set")
            idx = st.selectbox("Select an issue", risk_test_df.index[:50])
            row = risk_test_df.loc[idx, features[:6]]

            # show title/description if they exist in the CSV
            meta_cols = [c for c in ["Title", "title", "Description", "description", "Summary", "summary"]
                         if c in risk_test_df.columns]
            if meta_cols:
                for col in meta_cols:
                    val = str(risk_test_df.loc[idx, col])
                    label = col.capitalize()
                    if "desc" in col.lower():
                        st.text_area(label, val, height=80, disabled=True, key=f"risk_{col}")
                    else:
                        st.text_input(label, val, disabled=True, key=f"risk_{col}")

            st.dataframe(row.to_frame().T)

            if st.button("Predict Risk", type="primary"):
                X_new = row.values.reshape(1, -1)
                X_scaled = base_scaler.transform(X_new)
                cluster = kmeans.predict(X_scaled)
                anomaly = iso.predict(X_scaled)
                anomaly = np.where(anomaly == 1, 0, 1)
                X_final = np.hstack([X_scaled, cluster.reshape(-1, 1), anomaly.reshape(-1, 1)])
                X_final = final_scaler.transform(X_final)
                pred = best_model.predict(X_final)[0]
                risk_labels = {0: "Low", 1: "Medium", 2: "High"}
                st.success(f"Predicted Risk Cluster: **{pred}** ({risk_labels.get(pred, 'Cluster ' + str(pred))})")
                st.caption(f"Anomaly flagged: {'Yes ⚠️' if anomaly[0] == 1 else 'No'}")
        else:
            st.info(f"Place `test_dataset_original.csv` in {RISK_DIR} to enable the demo picker.")

st.markdown("---")
