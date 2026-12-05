# Model 2 experiments. The first argument picks one:
#   scarcity_gradient    (m2) do scarce and plentiful homelands evolve different genes?
#   unequal_homelands    (m7) one population has a rich homeland, the other a poor one
#   open_map             (m0) can both populations survive without homelands?
#   environment_switch   (m4) do the genes follow the environment when it changes halfway?
#   trade_bonus          (m5) does a bigger reward for cooperating keep cooperation alive?
#   plenty_vs_scarcity   (m3) evolved populations from rich and poor homelands meet on an open map
#   raiders_vs_farmers   (m8) hand-written raiders on poor land against farmers on rich land
#   seed_rule            (m9) what changes when planting a farm needs a seed?
#   gene_pools           not an experiment: writes the starting gene pools for raiders_vs_farmers
# All use the three-zone map except open_map and plenty_vs_scarcity.
# Results go to results/model2/, named by the code in brackets.
import gzip
import json
import os
import random
import sys

from common import GENE_POOLS, RESULTS, load_gene_pool, run_batch, save_gene_pool, save_results
import config

FOLDER = os.path.join(RESULTS, "model2")
SEEDS = list(range(20))   # Calibration used seeds 9000+.
STEPS = 1500              # About 200 generations.
NAMED = config.M2_NAMED_LEVELS
SCARCE, MIDDLE, PLENTIFUL = NAMED["SCARCE"], NAMED["MIDDLE"], NAMED["PLENTIFUL"]
EVOLVED_POOLS = os.path.join(FOLDER, "m2_gene_pools.json.gz")


# A run on the three-zone map.
def zoned(experiment, condition, level, seed, **extra):
    spec = {"experiment": experiment, "condition": condition, "level": level, "seed": seed,
            "version": 2, "zones": True, "steps": STEPS, "selection_summary": True}
    spec.update(extra)
    return spec


# A run on the open map: wild food everywhere, no zones.
def open_map_run(experiment, condition, level, seed, **extra):
    spec = {"experiment": experiment, "condition": condition, "level": level, "seed": seed,
            "version": 2, "steps": STEPS}
    spec.update(extra)
    return spec


# Even seeds make A the rich side, odd seeds B, so position cannot explain a result.
def rich_and_poor(seed):
    return ("A", "B") if seed % 2 == 0 else ("B", "A")


def scarcity_gradient():
    specs = []
    for level in config.M2_MULTIPLIERS:
        for seed in SEEDS:
            specs.append(zoned("M2", "selection", level, seed))
            specs.append(zoned("M2", "neutral", level, seed, neutral=True))
    return specs


def unequal_homelands():
    specs = []
    for seed in SEEDS:
        rich, poor = rich_and_poor(seed)
        levels = {rich: PLENTIFUL, poor: SCARCE}
        for condition, neutral in [("selection", False), ("neutral", True)]:
            specs.append(zoned("M7", condition, MIDDLE, seed, neutral=neutral,
                               overrides={"HOMELAND_LEVELS": levels}, labels={"rich_side": rich}))
    return specs


def open_map():
    specs = []
    for level in NAMED.values():
        for seed in SEEDS:
            specs.append(open_map_run("M0", "selection", level, seed))
            specs.append(open_map_run("M0", "neutral", level, seed, neutral=True))
    return specs


# 2,400 steps, the level switches at step 1,200. Two controls never switch.
def environment_switch():
    specs = []
    for seed in SEEDS[:15]:
        for condition, start, switch in [("plenty then scarcity", PLENTIFUL, SCARCE),
                                        ("scarcity then plenty", SCARCE, PLENTIFUL),
                                        ("always plenty", PLENTIFUL, None),
                                        ("always scarcity", SCARCE, None)]:
            extra = {"steps": 2400, "selection_summary": False}
            if switch is not None:
                extra["switch"] = (1200, switch)
            specs.append(zoned("M4", condition, start, seed, **extra))
    return specs


# The default bonus (0.5) is already in scarcity_gradient, so only the other values run here.
def trade_bonus():
    specs = []
    for bonus in [0.0, 1.0, 2.0]:
        for level in NAMED.values():
            for seed in SEEDS[:12]:
                specs.append(zoned("M5", f"bonus {bonus}", level, seed, selection_summary=False,
                                   overrides={"TRADE_BONUS": bonus}, labels={"bonus": bonus}))
    return specs


# The evolved populations come from scarcity_gradient's runs with the same seed.
def plenty_vs_scarcity():
    with gzip.open(EVOLVED_POOLS, "rt") as file:
        pools = json.load(file)

    def veterans(level, seed):
        run = pools[str(level)][str(seed)]
        return run["A"] if len(run["A"]) >= len(run["B"]) else run["B"]

    specs = []
    for level in NAMED.values():
        for mode in ["evolving", "frozen"]:
            for seed in SEEDS:
                plenty_side, scarcity_side = rich_and_poor(seed)
                specs.append(open_map_run(
                    "M3", mode, level, seed, steps=1000, frozen_genomes=mode == "frozen",
                    gene_pools={plenty_side: veterans(PLENTIFUL, seed), scarcity_side: veterans(SCARCE, seed)},
                    labels={"plenty_side": plenty_side}))
    return specs


# The "random genes" comparison is read from unequal_homelands' results.
def raiders_vs_farmers():
    raiders = load_gene_pool(os.path.join(GENE_POOLS, "raiders.json"))
    farmers = load_gene_pool(os.path.join(GENE_POOLS, "farmers.json"))
    specs = []
    for seed in SEEDS:
        rich, poor = rich_and_poor(seed)
        levels = {rich: config.FARMER_HOMELAND_LEVEL, poor: config.RAIDER_HOMELAND_LEVEL}
        #   evolving  raiders poor, farmers rich, genes inherit and mutate
        #   frozen    the same, but children copy the starting genomes
        #   swapped   raiders get the rich homeland, farmers the poor one
        for condition, raider_side in [("evolving", poor), ("frozen", poor), ("swapped", rich)]:
            farmer_side = "B" if raider_side == "A" else "A"
            specs.append(zoned("M8", condition, MIDDLE, seed, frozen_genomes=condition == "frozen",
                               gene_pools={raider_side: raiders, farmer_side: farmers},
                               overrides={"HOMELAND_LEVELS": levels},
                               labels={"rich_side": rich, "raider_side": raider_side}))
    return specs


# All three conditions start next to the shared land.
def seed_rule():
    specs = []
    for level in NAMED.values():
        for seed in SEEDS:
            for condition, mode in [("seeds off", "off"), ("seeds to start", "start"), ("seeds always", "always")]:
                specs.append(zoned("M9", condition, level, seed, overrides={
                    "SEED_MODE": mode, "BORDER_START_ROWS": config.M9_BORDER_START_ROWS}))
    return specs


# Raiders and farmers: the genome from config.py plus noise. The two "veterans" pools are a
# sample of the agents alive at the end of scarcity_gradient's scarce and plentiful runs.
def make_gene_pools():
    sampler = random.Random(config.SCENARIO_POOL_SEED)
    for name, base in [("raiders", config.RAIDER_GENOME), ("farmers", config.FARMER_GENOME)]:
        pool = []
        for _ in range(config.SCENARIO_POOL_SIZE):
            pool.append({gene: min(1.0, max(0.0, value + sampler.gauss(0, config.SCENARIO_NOISE)))
                         for gene, value in base.items()})
        path = os.path.join(GENE_POOLS, f"{name}.json")
        save_gene_pool(path, pool)
        print(f"Saved {path}")
    with gzip.open(EVOLVED_POOLS, "rt") as file:
        evolved = json.load(file)
    for name, level in [("m2_scarcity_veterans", SCARCE), ("m2_plenty_veterans", PLENTIFUL)]:
        genomes = [genome for run in evolved[str(level)].values() for side in run.values() for genome in side]
        path = os.path.join(GENE_POOLS, f"{name}.json")
        save_gene_pool(path, sampler.sample(genomes, config.SCENARIO_POOL_SIZE))
        print(f"Saved {path}")


# Final gene pools at the three named levels: {level: {seed: {"A": [...], "B": [...]}}}.
def save_evolved_pools(results):
    pools = {}
    for result in results:
        spec = result["spec"]
        if spec["condition"] == "selection" and spec["level"] in NAMED.values():
            pools.setdefault(str(spec["level"]), {})[str(spec["seed"])] = {
                population: [{gene: round(value, 4) for gene, value in genome.items()} for genome in genomes]
                for population, genomes in result["pools"].items()}
    with gzip.open(EVOLVED_POOLS, "wt") as file:
        json.dump(pools, file)
    print(f"Saved {EVOLVED_POOLS}")


# Experiment name: (code used in the result file names, function that lists the runs).
EXPERIMENTS = {
    "scarcity_gradient": ("m2", scarcity_gradient),
    "unequal_homelands": ("m7", unequal_homelands),
    "open_map": ("m0", open_map),
    "environment_switch": ("m4", environment_switch),
    "trade_bonus": ("m5", trade_bonus),
    "plenty_vs_scarcity": ("m3", plenty_vs_scarcity),
    "raiders_vs_farmers": ("m8", raiders_vs_farmers),
    "seed_rule": ("m9", seed_rule),
}

if __name__ == "__main__":
    name = sys.argv[1]
    if name == "gene_pools":
        make_gene_pools()
        raise SystemExit(0)
    if name not in EXPERIMENTS:
        raise SystemExit(f"Unknown experiment: {name}")
    code, make_specs = EXPERIMENTS[name]
    specs = make_specs()
    print(f"{name}: {len(specs)} runs", flush=True)
    results = run_batch(specs)
    for result in results:
        result["spec"].pop("gene_pools", None)   # Large, and not needed any more.
    save_results(code, results, FOLDER)
    if name == "scarcity_gradient":
        save_evolved_pools(results)
