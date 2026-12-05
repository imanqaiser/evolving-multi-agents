# Genetic Evolution and Emergent Learning in Multi-Agent Systems

Final project for CIS 5603: Artificial Intelligence (Fall 2026).

Live replay of the dashboard: https://imanqaiser.github.io/evolving-multi-agents/

## Research question

In an artificial world where agents need resources to survive, how do different population setups
and agent characteristics change the way agents interact, and whether they survive?

## Implementation

Two populations of agents live on a grid with limited food. Each agent inherits eight genes that
control how it finds food, farms, and responds to the other population. When agents from the two
populations meet, each one cooperates or competes. A genetic algorithm evolves the populations:
fitter agents are more likely to be chosen as partners, children inherit a mix of both parents'
genes, and mutation adds small random changes.

Experiments compare worlds from scarce to plentiful,
each against a version in which genes have no effect on behaviour.

Frameworks:

- [Mesa](https://mesa.readthedocs.io) for the agent-based model, inspired by Sugarscape (Epstein and Axtell, 1996)
- [Flask](https://flask.palletsprojects.com) for the interactive dashboard
- Python 3.12 or newer

| Path | What it is |
|---|---|
| `model.py` | The simulation |
| `config.py` | Every parameter |
| `app.py`, `templates/`, `static/` | The dashboard |
| `experiments/` | Experiment scripts |
| `results/`, `figures/` | Saved data and figures |
| `docs/` | Recorded replay of the dashboard for GitHub Pages |
| `report/` | Final report (PDF) and presentation (PowerPoint) |

To run the dashboard:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

## Experiments

The scripts are in `experiments/`. Model 1 is the first version (five genes, open map). Model 2
adds body genes, fitness-based partner choice and a homeland for each population.

| Model 1 script | What it checks |
|---|---|
| `model1_calibration.py` | Picks the five abundance levels (not an experiment) |
| `model1_e1_evolution_vs_drift.py` | Do the genes change because of selection, or only by chance? |
| `model1_e2_scarcity_gradient.py` | Do scarce and plentiful worlds evolve different genes? |
| `model1_e2_neutral_control.py` | The same runs with genes that have no effect, as a baseline |
| `model1_e3_plenty_vs_scarcity.py` | A population evolved in plenty meets one evolved in scarcity |
| `model1_e4_environment_switch.py` | Do the genes follow the environment when it changes halfway? |
| `model1_e5_genes_and_offspring.py` | Which genes go with having more children? |

`model2_calibration.py` picks the Model 2 settings (not an experiment). The Model 2 experiments
are all in `model2_experiments.py` and are chosen by name:

| Model 2 experiment | What it checks |
|---|---|
| `scarcity_gradient` | Do scarce and plentiful homelands evolve different genes? |
| `unequal_homelands` | One population has a rich homeland, the other a poor one |
| `open_map` | Can both populations survive without homelands? |
| `environment_switch` | Do the genes follow the environment when it changes halfway? |
| `trade_bonus` | Does a bigger reward for cooperating keep cooperation alive? |
| `plenty_vs_scarcity` | Evolved populations from rich and poor homelands meet on an open map |
| `raiders_vs_farmers` | Hand-written raiders on poor land against farmers on rich land |
| `seed_rule` | What changes when planting a farm needs a seed? |

For example: `python experiments/model2_experiments.py scarcity_gradient`

## What I learned

- Competition never had to be programmed. Once agents had to gather resources to reproduce, they
  evolved to compete in every world, even when cooperation was rewarded.
- Resources shaped what agents were like (their size, sight, and where they lived), but not how
  they treated each other.
- A genetic algorithm does nothing unless fitter agents actually reproduce more than the rest, and
  a gene cannot evolve if the decision it controls never comes up or costs nothing.
- Selection has to be balanced against variety. On an open map, one population wiped out the other;
  giving each a protected homeland let both survive.
- Results only mean something when they are repeated and compared with a version in which the
  genes do nothing.
