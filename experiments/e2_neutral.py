# Neutral control at the other four levels (E1 ran the middle level).
# Run with: python experiments/e2_neutral.py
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
