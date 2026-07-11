import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

SOURCE_PATH = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "common_quick_test"
    / "HDFS_common_quick_test.json"
)

OUTPUT_PATH = (
    PROJECT_DIR
    / "data"
    / "sequences"
    / "common_quick_test"
    / "HDFS_common_quick_test_eligible.json"
)

MIN_SEQUENCE_LENGTH = 10

with SOURCE_PATH.open("r", encoding="utf-8") as f:
    test_data = json.load(f)

eligible_data = [
    row
    for row in test_data
    if len(row["EventSequence"]) >= MIN_SEQUENCE_LENGTH
]

normal_count = sum(
    int(row["Label"]) == 0
    for row in eligible_data
)

anomaly_count = sum(
    int(row["Label"]) == 1
    for row in eligible_data
)

print("Total:", len(eligible_data))
print("Normales:", normal_count)
print("Anómalas:", anomaly_count)

assert len(eligible_data) == 1651
assert normal_count == 1000
assert anomaly_count == 651

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(
        eligible_data,
        f,
        indent=2,
        ensure_ascii=False,
    )

print("Guardado en:", OUTPUT_PATH)