import json
import motmetrics as mm

from project.common import ROOT, dump, stress_input
from players.people_io import load_manifest, load_clip, load_labels
from players.people_metrics import accumulator
from players.people_student import track_with_deepsort


FIELDS = [
    "idf1",
    "mota",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "recall"
]


def evaluate(split, threshold, gaps=False):
    root = ROOT / "players"
    accumulators = []

    for clip in load_manifest(root)["clips"]:
        if clip["split"] != split:
            continue

        data = load_clip(root, clip)
        gt = load_labels(root, clip)

        if gaps:
            data = stress_input(data)

        # Фильтрация детекций по уверенности
        mask = data["confidence"] >= threshold

        filtered = {
            key: value.copy() if key == "frames" else value[mask].copy()
            for key, value in data.items()
        }

        rows = track_with_deepsort(filtered, clip["fps"])

        for row in rows:
            row["tracks"] = [
                track for track in row["tracks"]
                if track["bbox"] is not None
            ]

        accumulators.append(accumulator(rows, gt))

    scores = mm.metrics.create().compute_many(
        accumulators,
        metrics=FIELDS,
        generate_overall=True
    )

    return scores.loc["OVERALL"].to_dict()


# Выбор порога только на development
development = {}

for threshold in [0.0, 0.3, 0.4, 0.5, 0.6]:
    development[str(threshold)] = evaluate(
        "development", threshold
    )

best_threshold = max(
    [0.3, 0.4, 0.5, 0.6],
    key=lambda t: development[str(t)]["idf1"]
)

# Сравнение на evaluation с зафиксированным порогом
result = {
    "selected_threshold": best_threshold,
    "development": development,
    "evaluation": {
        "baseline": evaluate("evaluation", 0.0),
        "filtered": evaluate("evaluation", best_threshold)
    },
    "evaluation_gaps": {
        "baseline": evaluate("evaluation", 0.0, gaps=True),
        "filtered": evaluate("evaluation", best_threshold, gaps=True)
    }
}

dump(ROOT / "outputs/people/confidence_experiment.json", result)

print(json.dumps(result, indent=2))