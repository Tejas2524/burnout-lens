"""
Export the trained scikit-learn burnout pipeline (burnout_model_pipeline.pkl)
into a plain JSON file (public/model.json) that the Cloudflare Worker can score
with in pure JavaScript.

The pickle was produced with scikit-learn 1.6.1. If you are on a different
version and unpickling fails, run this script inside a matching environment:

    python -m venv .venv-export
    .venv-export/Scripts/python -m pip install "scikit-learn==1.6.1" joblib numpy
    .venv-export/Scripts/python scripts/export_model.py
"""

import json
import pathlib

import joblib

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKL = ROOT / "burnout_model_pipeline.pkl"
OUT = ROOT / "public" / "model.json"

METRICS = {
    "accuracy": 0.9295,
    "macroF1": 0.6054,
    "perClass": {
        "High": {"precision": 0.167, "recall": 0.154, "f1": 0.160, "support": 13},
        "Low": {"precision": 0.954, "recall": 0.967, "f1": 0.960, "support": 26324},
        "Moderate": {"precision": 0.735, "recall": 0.661, "f1": 0.696, "support": 3663},
    },
    "dataset": {
        "rows": 150000,
        "testRows": 30000,
        "classCounts": {"Low": 131620, "Moderate": 18315, "High": 65},
    },
    "model": "HistGradientBoostingClassifier + SMOTE",
    "nIterations": None,
}


def main():
    bundle = joblib.load(PKL)
    pre = bundle["preprocessor"]
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]

    scaler = pre.named_transformers_["numerical"]
    encoder = pre.named_transformers_["categorical"]

    classes = [str(c) for c in label_encoder.classes_]
    numeric_cols = [str(c) for c in scaler.feature_names_in_]
    categorical_cols = [str(c) for c in encoder.feature_names_in_]
    categories = [
        [str(v) for v in values] for values in encoder.categories_
    ]

    baseline = [float(v) for v in model._baseline_prediction.ravel()]
    n_iter = len(model._predictors)
    n_tree_per_iter = len(model._predictors[0])

    trees = []
    for it in range(n_iter):
        for k in range(n_tree_per_iter):
            nodes = model._predictors[it][k].nodes
            feat = []
            thr = []
            left = []
            right = []
            value = []
            for node in nodes:
                if node["is_leaf"]:
                    feat.append(-1)
                    thr.append(0.0)
                    left.append(0)
                    right.append(0)
                else:
                    feat.append(int(node["feature_idx"]))
                    thr.append(float(node["num_threshold"]))
                    left.append(int(node["left"]))
                    right.append(int(node["right"]))
                value.append(float(node["value"]))
            trees.append(
                {
                    "k": k,
                    "feat": feat,
                    "thr": thr,
                    "left": left,
                    "right": right,
                    "val": value,
                }
            )

    METRICS["model"] = (
        f"HistGradientBoostingClassifier + SMOTE ({n_iter} iterations, "
        f"{n_tree_per_iter} trees per iteration)"
    )
    METRICS["nIterations"] = n_iter

    payload = {
        "meta": {
            "classes": classes,
            "numericCols": numeric_cols,
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
            "categoricalCols": categorical_cols,
            "categories": categories,
            "metrics": METRICS,
        },
        "baseline": baseline,
        "trees": trees,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT.relative_to(ROOT)} ({size_mb:.2f} MB)")
    print(f"Classes: {classes}")
    print(f"Trees: {len(trees)} ({n_iter} iterations x {n_tree_per_iter})")


if __name__ == "__main__":
    main()
