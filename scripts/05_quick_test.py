import json
import random
import hashlib
from pathlib import Path

SEED = 42
DATA_DIR = Path("data/sequences")
OUTPUT_DIR = DATA_DIR / "common_quick_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize_label(value):
    return int(value)


def deterministic_subset(records, limit, seed):
    if limit is None or limit >= len(records):
        return list(records)

    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(records)), limit))
    return [records[i] for i in indices]


def save_subset(dataset, subset, metadata):
    subset_path = OUTPUT_DIR / f"{dataset}_common_quick_test.json"
    metadata_path = OUTPUT_DIR / f"{dataset}_common_quick_test_metadata.json"

    with open(subset_path, "w", encoding="utf-8") as f:
        json.dump(subset, f, indent=2, ensure_ascii=False)

    raw = subset_path.read_bytes()
    metadata["sha256"] = hashlib.sha256(raw).hexdigest()

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n{dataset}")
    print(f"Archivo: {subset_path}")
    print(f"Total: {len(subset)}")
    print(f"Normales: {sum(int(x['Label']) == 0 for x in subset)}")
    print(f"Anómalas: {sum(int(x['Label']) == 1 for x in subset)}")
    print(f"SHA-256: {metadata['sha256']}")


# ── HDFS: misma lógica que LogBERT rápido ──────────────────────
hdfs_test = load_json(DATA_DIR / "HDFS_test.json")

hdfs_normal = [
    row for row in hdfs_test
    if normalize_label(row["Label"]) == 0
]
hdfs_anomaly = [
    row for row in hdfs_test
    if normalize_label(row["Label"]) == 1
]

hdfs_subset = hdfs_normal[:1000] + hdfs_anomaly[:1000]

save_subset(
    "HDFS",
    hdfs_subset,
    {
        "dataset": "HDFS",
        "selection_strategy": "first_records_per_class",
        "normal_limit": 1000,
        "anomaly_limit": 1000,
        "seed": None,
    },
)


# ── BGL: misma lógica que LogBERT rápido ───────────────────────
bgl_test = load_json(DATA_DIR / "BGL_test.json")

bgl_normal = [
    row for row in bgl_test
    if normalize_label(row["Label"]) == 0
]
bgl_anomaly = [
    row for row in bgl_test
    if normalize_label(row["Label"]) == 1
]

bgl_subset = (
    deterministic_subset(bgl_normal, 1000, SEED + 1)
    + deterministic_subset(bgl_anomaly, 1000, SEED + 2)
)

save_subset(
    "BGL",
    bgl_subset,
    {
        "dataset": "BGL",
        "selection_strategy": "deterministic_random_subset",
        "normal_limit": 1000,
        "anomaly_limit": 1000,
        "seed": SEED,
        "normal_seed": SEED + 1,
        "anomaly_seed": SEED + 2,
    },
)