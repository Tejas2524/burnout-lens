"""
Verify that the JavaScript inference in worker/inference.js reproduces the
original scikit-learn pipeline (preprocessing + HistGradientBoosting) exactly.

Run inside the environment that can unpickle the model (see
scripts/export_model.py for the scikit-learn 1.6.1 venv notes):

    .venv-export/Scripts/python scripts/verify_parity.py
"""

import json
import pathlib
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RANGES = {
    "age": (18, 70, 1),
    "experience_years": (0, 40, 0.5),
    "work_hours_per_week": (20, 90, 1),
    "overtime_hours": (0, 40, 0.5),
    "meetings_per_day": (0, 15, 0.5),
    "deadlines_missed": (0, 20, 1),
    "job_satisfaction": (1, 10, 0.1),
    "manager_support": (1, 10, 0.1),
    "work_life_balance": (1, 10, 0.1),
    "social_support_score": (1, 10, 0.1),
    "has_therapy": (0, 1, 1),
    "sleep_hours": (3, 12, 0.1),
    "physical_activity_days": (0, 7, 1),
    "screen_time_hours": (0, 16, 0.1),
    "caffeine_intake": (0, 12, 1),
    "stress_level": (1, 10, 0.1),
    "anxiety_score": (1, 10, 0.1),
    "depression_score": (1, 10, 0.1),
}


def generate_profiles(meta, n=200, seed=7):
    rng = np.random.default_rng(seed)
    profiles = []
    for _ in range(n):
        p = {}
        for col in meta["numericCols"]:
            lo, hi, step = RANGES[col]
            if step >= 1:
                p[col] = int(rng.integers(int(lo), int(hi) + 1))
            else:
                p[col] = round(float(rng.uniform(lo, hi)), 1)
        for col, cats in zip(meta["categoricalCols"], meta["categories"]):
            p[col] = str(rng.choice(cats))
        profiles.append(p)
    return profiles


def main():
    bundle = joblib.load(ROOT / "burnout_model_pipeline.pkl")
    pre, model, le = bundle["preprocessor"], bundle["model"], bundle["label_encoder"]
    exported = json.loads((ROOT / "public" / "model.json").read_text(encoding="utf-8"))
    meta = exported["meta"]

    profiles = generate_profiles(meta)
    feature_cols = list(pre.feature_names_in_)
    df = pd.DataFrame(profiles)[feature_cols]
    transformed = pre.transform(df)
    raw = model.decision_function(transformed)
    proba = model.predict_proba(transformed)
    classes = [str(c) for c in le.classes_]
    preds = [classes[i] for i in np.argmax(raw, axis=1)]

    vectors = [
        {
            "profile": p,
            "raw": [float(v) for v in raw[i]],
            "proba": [float(v) for v in proba[i]],
            "prediction": preds[i],
        }
        for i, p in enumerate(profiles)
    ]

    proc = subprocess.run(
        ["node", str(ROOT / "scripts" / "parity_check.mjs")],
        input=json.dumps({"modelPath": "public/model.json", "vectors": vectors}),
        text=True,
        capture_output=True,
        cwd=ROOT,
    )
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr.strip(), file=sys.stderr)
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
