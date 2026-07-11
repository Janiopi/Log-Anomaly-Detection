import csv
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DATASET = "HDFS"  # BGL: "BGL" / HDFS: "HDFS"
TU_RUN_ID = "20260709_201221_941848"   # BGL, contamination 0.3: 20260709_201404_848399   / HDFS contamination 0.03: 20260709_201221_941848

SUBSET_PATH = Path(
    f"data/sequences/common_quick_test/{DATASET}_common_quick_test_eligible.json"
)

# Coloca aquí la ruta de la corrida que deseas comparar.
MODEL_PATH = Path(
    f"models/{DATASET.lower()}/isolation_forest/"
    f"{TU_RUN_ID}/model.pkl"
)

OUTPUT_DIR = Path(
    f"results/common_subset/{DATASET.lower()}/isolation_forest"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(SUBSET_PATH, encoding="utf-8") as f:
    test = json.load(f)

with open(MODEL_PATH, "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
vectorizer = artifact["vectorizer"]

test_text = [
    " ".join(map(str, row["EventSequence"]))
    for row in test
]
y_true = np.array([int(row["Label"]) for row in test])

X_test = vectorizer.transform(test_text)

t0 = time.perf_counter()
raw_predictions = model.predict(X_test)
scores = -model.decision_function(X_test)
inference_time = time.perf_counter() - t0

y_pred = np.where(raw_predictions == -1, 1, 0)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

results = {
    "model": "IsolationForest",
    "dataset": DATASET,
    "evaluation_scope": "common_quick_subset",
    "test_samples": len(test),
    "normal_samples": int((y_true == 0).sum()),
    "anomaly_samples": int((y_true == 1).sum()),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(
        precision_score(y_true, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_true, y_pred, zero_division=0)
    ),
    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_true, scores)),
    "pr_auc": float(average_precision_score(y_true, scores)),
    "confusion_matrix": [
        [int(tn), int(fp)],
        [int(fn), int(tp)],
    ],
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "tp": int(tp),
    "inference_time_seconds": float(inference_time),
    "latency_ms_per_sequence": float(
        inference_time / len(test) * 1000
    ),
    "source_model": str(MODEL_PATH),
    "source_subset": str(SUBSET_PATH),
}

results_path = OUTPUT_DIR / "metrics.json"
with open(results_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

predictions_path = OUTPUT_DIR / "predictions.csv"
with open(predictions_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "sequence_index",
        "true_label",
        "pred_label",
        "anomaly_score",
    ])

    for i, (true, pred, score) in enumerate(
        zip(y_true, y_pred, scores)
    ):
        writer.writerow([
            i,
            int(true),
            int(pred),
            float(score),
        ])

print(json.dumps(results, indent=2))
print(f"\nGuardado en: {results_path}")