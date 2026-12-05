# Model 1, experiment 1: evolution or drift?
# Question: do the genes change because of selection, or only by chance?
# Normal runs are compared with a neutral control (genes are inherited but do not
# affect behaviour) at the middle abundance level.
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
