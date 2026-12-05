# Model 1, experiment 3: plenty against scarcity.
# Question: what happens when a population that evolved in plenty and one that evolved
# in scarcity share one world?
# Starts from experiment 2's final gene pools. The two sides swap halves by seed, and
# "frozen" runs stop evolution so only the starting genes matter.
import gzip
import json
import os

from common import RESULTS, SEEDS, run_batch, save_results
import config


# One evolved population from an E2 run: A, or B if A died out.
def veteran_pool(pools, level, seed):
    run = pools[str(level)][str(seed)]
    return run["A"] if run["A"] else run["B"]


if __name__ == "__main__":
    with gzip.open(os.path.join(RESULTS, "e2_gene_pools.json.gz"), "rt") as file:
        pools = json.load(file)
    scarcest, most_plentiful = min(config.ABUNDANCE_MULTIPLIERS), max(config.ABUNDANCE_MULTIPLIERS)
    specs = []
    for level in config.ABUNDANCE_MULTIPLIERS:
        for mode in ["evolving", "frozen"]:
            for seed in SEEDS:
                plenty_side = "A" if seed % 2 == 0 else "B"
                scarcity_side = "B" if plenty_side == "A" else "A"
                specs.append({
                    "experiment": "E3", "condition": mode, "level": level, "seed": seed,
                    "frozen_genomes": mode == "frozen",
                    "gene_pools": {plenty_side: veteran_pool(pools, most_plentiful, seed),
                                   scarcity_side: veteran_pool(pools, scarcest, seed)},
                    "labels": {"plenty_side": plenty_side},
                })
    print(f"E3: {len(specs)} runs")
    save_results("e3", run_batch(specs))
