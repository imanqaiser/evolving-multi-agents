# E4: environmental shock. The level switches at timestep 2,000. Two control conditions never switch.
# Run with: python experiments/e4_shock.py
from common import SEEDS, STEPS, run_batch, save_results
import config

if __name__ == "__main__":
    scarcest, most_plentiful = min(config.ABUNDANCE_MULTIPLIERS), max(config.ABUNDANCE_MULTIPLIERS)
    conditions = [
        ("plenty then scarcity", most_plentiful, scarcest),
        ("scarcity then plenty", scarcest, most_plentiful),
        ("always plenty", most_plentiful, None),
        ("always scarcity", scarcest, None),
    ]
    specs = []
    for condition, start, after in conditions:
        for seed in SEEDS:
            spec = {"experiment": "E4", "condition": condition, "level": start, "seed": seed,
                    "steps": 2 * STEPS}
            if after is not None:
                spec["shock"] = (STEPS, after)
            specs.append(spec)
    print(f"E4: {len(specs)} runs")
    save_results("e4", run_batch(specs))
