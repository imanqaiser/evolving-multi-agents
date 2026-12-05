# Genetic Evolution and Emergent Learning in Multi-Agent Systems

Final project for CIS 5603: Artificial Intelligence (Fall 2026), by Iman Qaiser.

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

The project went through three versions: a first model with implicit fitness, a second with an
explicit fitness function and tournament selection, and a final model in which each population has
its own homeland with shared land in between. Experiments compare worlds from scarce to plentiful,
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

To run the dashboard:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.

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
