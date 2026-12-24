# Burnout Lens

An employee burnout risk self-check that runs a real scikit-learn model on the edge.

**Live site:** https://burnout-lens-537yt6-preview.freebuff.site
**Source:** https://github.com/Tejas2524/burnout-lens

Enter 22 work, lifestyle and wellbeing features and get the Low / Moderate / High burnout
probability produced by the exact `HistGradientBoostingClassifier` trained in
[`burnout_prediction_pipeline.py`](burnout_prediction_pipeline.py) on 150,000 employee records.
The model was exported from its pickle into JSON and is evaluated in pure JavaScript inside a
Cloudflare Worker — no Python runtime at request time.

## How it works

```
Browser (public/index.html + app.js)
   │  GET  /api/schema   → form fields, categories, model metrics
   │  POST /api/predict  → { profile } → { prediction, probabilities, elevatedRisk }
   ▼
Cloudflare Worker (worker/index.js)
   ├─ validates all 22 fields against worker/schema.js
   ├─ loads public/model.json once per isolate (from the ASSETS binding)
   └─ worker/inference.js
        ├─ standardises 18 numeric features with the training mean/scale
        ├─ one-hot encodes 4 categoricals (drop-first, unknown ignored)
        ├─ walks 393 boosted trees (131 iterations × 3 classes) + baseline logits
        └─ softmax → Low / Moderate / High probabilities
```

The JS inference matches scikit-learn to floating-point precision: across 200 random valid
profiles the maximum raw-score difference is `0` and the maximum probability difference is
`~5.5e-17`, with zero label mismatches.

## Project layout

| Path | Purpose |
| --- | --- |
| `worker/index.js` | Worker entry: API routes + static asset fallback |
| `worker/inference.js` | Pure-JS preprocessing, tree traversal, softmax |
| `worker/schema.js` | Input fields, labels, ranges and UI groups |
| `public/index.html`, `styles.css`, `app.js` | Assessment UI, result panel, model report |
| `public/model.json` | Exported model weights (generated, ~0.9 MB) |
| `public/assets/*.png` | Evaluation charts from the training notebook |
| `scripts/export_model.py` | Pickle → `public/model.json` exporter |
| `scripts/verify_parity.py` | Compares sklearn predictions with the JS implementation |
| `burnout_prediction_pipeline.py` | Original training pipeline |
| `burnout_model_pipeline.pkl` | Original trained pipeline (preprocessor + classifier) |
| `sites.manifest.json` | Deployment manifest for Freebuff Sites |

## API

### `GET /api/health`
```json
{ "ok": true, "service": "burnout-risk-api" }
```

### `GET /api/schema`
Returns form groups, field definitions (with categorical options taken from the model) and
the reported metrics.

### `POST /api/predict`
Send `Content-Type: application/json` with all 22 fields:

```json
{
  "age": 32, "gender": "Male", "job_role": "Software Engineer", "experience_years": 5,
  "company_size": "Mid-size", "work_mode": "Hybrid", "work_hours_per_week": 47,
  "overtime_hours": 6, "meetings_per_day": 4, "deadlines_missed": 1,
  "job_satisfaction": 5.5, "manager_support": 5.5, "work_life_balance": 5,
  "social_support_score": 5.5, "has_therapy": "0", "sleep_hours": 6.5,
  "physical_activity_days": 2.5, "screen_time_hours": 8, "caffeine_intake": 2,
  "stress_level": 5.8, "anxiety_score": 4.5, "depression_score": 3.1
}
```

Response:
```json
{
  "ok": true,
  "result": {
    "prediction": "Low",
    "confidence": 0.969,
    "elevatedRisk": 0.031,
    "probabilities": { "High": 0, "Low": 0.969, "Moderate": 0.031 },
    "model": "HistGradientBoostingClassifier + SMOTE (131 iterations, 3 trees per iteration)"
  }
}
```
Invalid input returns `400` with per-field messages in `fields`.

## Model results

Evaluated on the 30,000-row held-out test set:

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| High | 0.167 | 0.154 | 0.160 | 13 |
| Low | 0.954 | 0.967 | 0.960 | 26,324 |
| Moderate | 0.735 | 0.661 | 0.696 | 3,663 |

Accuracy 92.95%, macro F1 0.605. Macro F1 is the honest headline: "High" is only 65 of
150,000 rows, so no model can learn that class reliably from this dataset yet.

## Local development

Requirements: Node 22+ and Python with `scikit-learn==1.6.1`, `joblib`, `numpy`, `pandas`
for the export/parity scripts (the pickle was saved with sklearn 1.6.1).

```bash
npm install
npm run dev            # wrangler dev on http://127.0.0.1:8787
npm run build          # bundle worker to dist/worker.js
```

Regenerate the model JSON and check parity:

```bash
python -m venv .venv-export
.venv-export/Scripts/python -m pip install "scikit-learn==1.6.1" joblib numpy pandas
.venv-export/Scripts/python scripts/export_model.py
.venv-export/Scripts/python scripts/verify_parity.py
```

## Deployment

The site runs on Freebuff Sites (Cloudflare Workers + static assets):

1. `npm run build` produces `dist/worker.js`.
2. Deploy `sites.manifest.json` with a Sites deploy; `./public` is uploaded as static assets.
3. `public/model.json` is read from the Worker's `ASSETS` binding at runtime.

## Limitations

- "High" burnout F1 is 0.16 (only 65 training examples); treat high-risk probabilities as a
  weak prompt to seek support, not a verdict.
- The training dataset is a single survey-style dataset; results describe its patterns.
- Nothing entered on the page is stored or logged; the API is stateless.
- This is an educational project, not a medical or clinical tool.
