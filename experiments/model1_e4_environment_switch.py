# Model 1, experiment 4: environment switch.
# Question: do the genes follow the environment when it changes, and how fast?
# The abundance level switches halfway (plentiful to scarce, and the reverse).
# Two control conditions never switch.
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
                spec["switch"] = (STEPS, after)
            specs.append(spec)
    print(f"E4: {len(specs)} runs")
    save_results("e4", run_batch(specs))
