# MSc Demo GUI — Setup Guide

## 1. Install dependencies
```bash
pip install -r requirements.txt
```

## 2. Copy your saved artifacts into a local `artifacts/` folder

Pull these down from your Google Drive (`/content/drive/MyDrive/...`) onto the
laptop you'll present from, matching this structure:

```
artifacts/
├── story_point_model/              # Model 1 — Effort Estimation
│   ├── xgb_model.pkl
│   ├── pca.pkl
│   ├── scaler.pkl
│   └── df_test_raw.csv
├── xgb_priority_final.json         # Model 2 — Prioritization
├── xgb_priority_features.joblib
├── developer_model/                 # Model 3 — Developer Recommendation
│   └── developer_issue_features.csv    # (only the raw CSV is needed now —
│                                          # the optimizer rebuilds utility live)
└── risk_model/                      # Model 4 — Risk Analysis
    ├── best_model.pkl
    ├── base_scaler.pkl
    ├── final_scaler.pkl
    ├── kmeans.pkl
    ├── iso.pkl
    ├── label_encoder.pkl
    ├── features.pkl
    └── test_dataset_original.csv
```

You can rename/relocate this folder — just point the sidebar "Base artifacts
folder" field at it when the app is running.

## 3. Run the app
```bash
streamlit run streamlit_app.py
```
It opens at `http://localhost:8501`.

## 4. About the Developer Recommendation tab

This tab no longer uses your saved `reranker.pkl` (LightGBM) /
`faiss_index.bin`. Per your supervisor's feedback, it now uses
`optimizer.py`, which:

1. Builds developer "profile embeddings" live from each developer's past
   issue titles/descriptions (mean SBERT vector).
2. Builds an issue x developer utility matrix from cosine similarity
   (+ a workload penalty).
3. Solves a **Generalized Assignment Problem** with OR-Tools CP-SAT —
   maximizing total utility across *all* issues at once, subject to each
   developer's sprint capacity — instead of greedily ranking top-1 per issue.

If you'd rather keep using the saved FAISS index + embeddings for speed
(skip re-embedding developer histories every run), say so and I'll wire
`optimizer.py` to consume `embeddings.npy` / `faiss_index.bin` directly
instead of recomputing profiles in the app.

## 5. Presentation tips

- Use the "Pick a real TAWOS issue" mode in Tabs 1 and 4, and the CSV
  upload in Tab 2 — these all use your real historical data, so nothing
  needs an internet connection during the talk.
- For Tab 3, the sampled issues/developers come straight from
  `developer_issue_features.csv`, also fully offline.
- Rehearse once at the venue beforehand — first SBERT model load takes a
  few seconds (downloads/caches `all-MiniLM-L6-v2` if not already cached
  locally; do this *before* presenting so it's not a live download).
