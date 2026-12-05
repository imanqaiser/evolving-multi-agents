# Every parameter of the simulation: worlds, genes, costs, abundance levels and the
# Model 2 settings. Coordinates are (row, column).
SEED = 42
DEFAULT_ENVIRONMENT = "ABUNDANT"
DEFAULT_WORLD = "SMALL"

# SMALL is the 3 by 3 debug world. LARGE and EXPERIMENT place agents and food patches at random.
WORLDS = {
    "SMALL": {"grid_size": 3, "print_turns": True},
    "LARGE": {"grid_size": 30, "agents_per_population": 30, "print_turns": False},
    "EXPERIMENT": {"grid_size": 50, "agents_per_population": 60, "print_turns": False},
    # Bigger world for the three-zone map (Model 2).
    "ZONED": {"grid_size": 70, "agents_per_population": 120, "print_turns": False},
}

# The genome: tendencies between 0 and 1.
GENES = [
    "exploratory_tendency",
    "risk_tolerance",
    "sociability",
    "cooperative_tendency",
    "farming_tendency",
]

# CHILD_STARTING_RESOURCES must be twice REPRODUCTION_COST_PER_PARENT.
REPRODUCTION_THRESHOLD = 5.0
REPRODUCTION_COST_PER_PARENT = 2.0
CHILD_STARTING_RESOURCES = 4.0
REPRODUCTION_COOLDOWN = 5
MIN_REPRODUCTION_AGE = 3
MATING_RADIUS = 1  # Parents must be within this many cells of each other.
MAX_AGE = 50
MUTATION_RATE = 0.10
MUTATION_STD = 0.05

# A robbery takes STEAL_FRACTION of the victim's resources. Fighting costs FIGHT_COST, win or lose.
FIGHT_COST = 1.5
STEAL_FRACTION = 0.25
# What an agent can do about a rival.
ACTIONS = ["avoid", "ignore", "raid", "respect", "cooperate", "compete"]

# Farms belong to the population that planted them.
PLANT_COST = 1.0           # Resources spent to plant a farm.
PLANT_MIN_RESOURCES = 3.0  # Agents with less than this never plant.
FARM_CAPACITY = 4.0        # Most food a farm can hold.
FARM_ABANDON_STEPS = 10    # A farm nobody from its population works for this long disappears.
FARMS_ENABLED = True       # False = wild food only.

# Abundance levels: wild regrowth and farm growth are the base value times a multiplier.
# Level 1 is the scarcest. The multipliers come from experiments/model1_calibration.py.
BASE_REGENERATION = 0.15  # Wild food regrown per patch per timestep at multiplier 1.
BASE_FARM_GROWTH = 0.7    # Farm food grown per farm per timestep at multiplier 1.
ABUNDANCE_MULTIPLIERS = {1: 0.6, 2: 1.0, 3: 1.6, 4: 2.5, 5: 4.0}
MIDDLE_LEVEL = 3


# The settings for one abundance level (1 to 5).
def make_environment(level):
    multiplier = ABUNDANCE_MULTIPLIERS[level]
    return {
        "level": level,
        "multiplier": multiplier,
        "starting_resources": 5.0,
        # SMALL world only: hand-placed patches (fewer in the scarcer levels).
        "patches": [(1, 0), (1, 1), (1, 2)] if level <= 2 else [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)],
        "patch_density": 0.25,
        "food_per_patch": 2.0,
        "regeneration": BASE_REGENERATION * multiplier,
        "farm_growth": BASE_FARM_GROWTH * multiplier,
        "survival_cost": 0.5,
        "movement_cost": 0.25,
        "maximum_age": MAX_AGE,
    }


# ABUNDANT and SCARCE are aliases for the two ends of the gradient.
ENVIRONMENTS = {"ABUNDANT": make_environment(5), "SCARCE": make_environment(1)}
for _level in ABUNDANCE_MULTIPLIERS:
    ENVIRONMENTS[f"LEVEL_{_level}"] = make_environment(_level)


# Accept "ABUNDANT", "LEVEL_3", or just the number 3.
def environment_name(name_or_level):
    if isinstance(name_or_level, int):
        return f"LEVEL_{name_or_level}"
    return name_or_level


# SMALL world only: name, starting position, exploratory tendency.
STARTING_AGENTS = [
    ("A1", (0, 0), 0.1),
    ("A2", (0, 2), 0.3),
    ("B1", (2, 0), 0.7),
    ("B2", (2, 2), 0.9),
]


# Model 2. Everything is off by default, so the defaults give Model 1.
# SocietyModel(version=2) applies MODEL_2 below.
#
# Body genes.
BODY_GENES = False
BODY_GENE_NAMES = ["vision", "body_size"]
VISION_MIN_RADIUS = 1   # Sight radius at vision 0.
VISION_MAX_RADIUS = 4   # Sight radius at vision 1.
VISION_COST = 0.0       # Living cost per extra cell of sight.
BODY_COST = 0.0         # Living cost at body_size 1.
BODY_BASE = 0.5         # Strength = BODY_BASE + body_size.

# How partners are chosen: "endogenous" (Model 1, random order), "fitness" (Model 2,
# tournament on fitness) or "neutral" (control).
SELECTION_MODE = "endogenous"
TOURNAMENT_SIZE = 3

# Soil: fertility (0 to 1) multiplies a farm's growth.
SOIL_ENABLED = False
SOIL_DEPLETION = 0.0    # Fertility lost each timestep a farm is harvested.
SOIL_RECOVERY = 0.0     # Fertility regained each timestep the cell is not harvested.

# Trade: when both agents cooperate, each gains TRADE_BONUS.
TRADE_BONUS = 0.0
TRADE_COOLDOWN = 5      # Timesteps between bonuses for one agent.

# Start both populations mixed over the whole grid (not used in the final model).
INTERLEAVED_START = False

# Rows each population may enter past the middle line, None = no limit (not used in the final model).
HOMELAND_BAND = None

# Three-zone map: two homelands where only farms grow, with shared wild land in between.
# The abundance level then only changes farm growth.
ZONES = False
SHARED_ROWS = 16             # Rows of shared land.
SHARED_REGENERATION = 0.3    # Wild regrowth in the shared land.
# Expansion gene: how many rows into the rival homeland an agent will go (0 to EXPANSION_MAX_ROWS).
ZONE_GENE_NAMES = ["expansion"]
EXPANSION_MAX_ROWS = 10
# Strength multiplier for an agent fighting on its own homeland.
DEFENDER_ADVANTAGE = 1.0
# {"A": level, "B": level} gives each homeland its own abundance level.
HOMELAND_LEVELS = None

# Seed rule (experiment m9), three-zone map only:
#   "off"     planting needs no seed
#   "start"   wild food in the shared land or food from an own farm gives a seed
#   "always"  only wild food in the shared land gives a seed
SEED_MODE = "off"
SEED_CAPACITY = 3        # Most seeds one agent can carry.
# Start each population in this many rows next to the shared land (None = anywhere in its homeland).
BORDER_START_ROWS = None
# Used by m9. 6 rows was tried first, but one population often died out.
M9_BORDER_START_ROWS = 2

# Model 2 has seven abundance levels.
M2_MULTIPLIERS = {1: 0.8, 2: 1.2, 3: 1.7, 4: 2.5, 5: 3.7, 6: 5.5, 7: 8.0}
M2_NAMED_LEVELS = {"SCARCE": 1, "MIDDLE": 4, "PLENTIFUL": 7}

for _level, _multiplier in M2_MULTIPLIERS.items():
    ENVIRONMENTS[f"M2_LEVEL_{_level}"] = make_environment(MIDDLE_LEVEL)
    ENVIRONMENTS[f"M2_LEVEL_{_level}"].update(
        level=_level, multiplier=_multiplier, regeneration=BASE_REGENERATION * _multiplier,
        farm_growth=BASE_FARM_GROWTH * _multiplier,
        patches=[(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)])
for _name, _level in M2_NAMED_LEVELS.items():
    ENVIRONMENTS[f"M2_{_name}"] = ENVIRONMENTS[f"M2_LEVEL_{_level}"]


# Same as environment_name() for Model 2: a level 1-7, or "SCARCE", "MIDDLE", "PLENTIFUL".
def model2_environment_name(name_or_level):
    if isinstance(name_or_level, int):
        return f"M2_LEVEL_{name_or_level}"
    if name_or_level in M2_NAMED_LEVELS:
        return f"M2_LEVEL_{M2_NAMED_LEVELS[name_or_level]}"
    if name_or_level in ("ABUNDANT", "LEVEL_5"):   # The dashboard's default name.
        return f"M2_LEVEL_{M2_NAMED_LEVELS['MIDDLE']}"
    return name_or_level


# Everything version=2 switches on.
MODEL_2 = {
    "BODY_GENES": True,
    "VISION_COST": 0.02,
    "BODY_COST": 0.05,
    "SELECTION_MODE": "fitness",
    "MATING_RADIUS": 3,
    "REPRODUCTION_THRESHOLD": 6.0,
    "REPRODUCTION_COST_PER_PARENT": 3.0,
    "CHILD_STARTING_RESOURCES": 6.0,
    "SOIL_ENABLED": True,
    "SOIL_DEPLETION": 0.02,
    "SOIL_RECOVERY": 0.02,
    "TRADE_BONUS": 0.5,
}


# Extra settings for the three-zone map.
MODEL_2_ZONES = {
    "ZONES": True,
    "SHARED_ROWS": 14,
    "SHARED_REGENERATION": 0.6,
    "EXPANSION_MAX_ROWS": 14,
    "DEFENDER_ADVANTAGE": 2.0,
}


# Raiders vs Farmers: starting genomes written by hand (not evolved), plus a little noise per agent.
RAIDER_GENOME = {
    "exploratory_tendency": 0.3, "risk_tolerance": 0.9, "sociability": 0.9, "cooperative_tendency": 0.05,
    "farming_tendency": 0.3, "vision": 0.8, "body_size": 0.8, "expansion": 0.95,
}
FARMER_GENOME = {
    "exploratory_tendency": 0.05, "risk_tolerance": 0.3, "sociability": 0.3, "cooperative_tendency": 0.8,
    "farming_tendency": 0.9, "vision": 0.5, "body_size": 0.2, "expansion": 0.05,
}
SCENARIO_NOISE = 0.05       # Standard deviation of the noise on each gene.
SCENARIO_POOL_SIZE = 200
SCENARIO_POOL_SEED = 0
RAIDER_HOMELAND_LEVEL = 1   # Poor.
FARMER_HOMELAND_LEVEL = 7   # Rich.
