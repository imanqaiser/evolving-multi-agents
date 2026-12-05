# Model 1, experiment 2: neutral control.
# The same control as experiment 1 (genes do not affect behaviour) at the other four
# abundance levels, so every level of the gradient has its own baseline.
from common import SEEDS, run_batch, save_results
import config

if __name__ == "__main__":
    specs = []
    for level in config.ABUNDANCE_MULTIPLIERS:
        if level == config.MIDDLE_LEVEL:
            continue
        for seed in SEEDS:
            specs.append({"experiment": "E2 neutral", "condition": "neutral", "level": level,
                          "seed": seed, "neutral": True})
    print(f"E2 neutral: {len(specs)} runs")
    save_results("e2_neutral", run_batch(specs))
