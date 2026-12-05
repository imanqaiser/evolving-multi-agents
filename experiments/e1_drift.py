# E1: evolution or drift? Selection runs against the neutral control at the middle level.
# Run with: python experiments/e1_drift.py
from common import SEEDS, run_batch, save_results
import config

if __name__ == "__main__":
    specs = []
    for condition, neutral in [("selection", False), ("neutral", True)]:
        for seed in SEEDS:
            specs.append({"experiment": "E1", "condition": condition, "level": config.MIDDLE_LEVEL,
                          "seed": seed, "neutral": neutral})
    print(f"E1: {len(specs)} runs")
    save_results("e1", run_batch(specs))
