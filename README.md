# Rubik's Cube Solver — ML & Search Hybrid

This repository contains a Rubik's Cube project combining classical search-based solvers and machine-learning components. It provides tools for cube representation, multiple solver implementations (heuristic search and learned policies), a small web app interface, lookup tables, and training artifacts used to build and evaluate neural solvers.

**Status:** Research / project code — scripts and models included for experimentation.

**Key features**
- Multiple solver implementations: IDA*, Kociemba Algorithm with IDA* and an ML-based solver.
- Utilities for cube representation and lookup tables for heuristics.
- Training logs and artifacts for neural-network based approaches.
- Small UI and callbacks for visualization and interaction.

**Repository structure**
- [src/main.py](src/main.py) : Project entrypoint and high-level scripts.
- [src/App/layout.py](src/App/layout.py) : UI layout definition.
- [src/App/callbacks.py](src/App/callbacks.py) : UI callbacks and interactions.
- [src/Cube/cube.py](src/Cube/cube.py) : Cube state representation and manipulation.
- [src/Solvers/ai_solver.py](src/Solvers/ai_solver.py) : ML-based solver integration.
- [src/Solvers/ida_star.py](src/Solvers/ida_star.py) : IDA* solver implementation.
- [src/Solvers/kociemba.py](src/Solvers/kociemba.py) : Kociemba algorithm wiring.
- [src/Solvers/Lookup_tables](src/Solvers/Lookup_tables) : (optional) additional lookup data.
- [src/Cube/Lookup_tables](src/Cube/Lookup_tables) : Precomputed lookup tables used by solvers.

Getting started
---------------

1. Create and activate a Python virtual environment:

```
python -m venv .venv
.
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

2. Install the project (uses pyproject.toml):

```
pip install -e .
```

If the project also provides a `requirements.txt` in the future, you can instead run `pip install -r requirements.txt`.

Running the app and scripts
---------------------------

- To run the main script / UI, execute:

```
python src/main.py
```

Training and models
-------------------

Training artifacts and logs are stored under `src/Solvers/Training_logs/`. Training code and datasets are in `src/Solvers/Training_sets/` (if present). Use the ML scripts in `src/Solvers/` to reproduce experiments; inspect `ai_solver.py` for how the learned policies are used at inference time.

Lookup tables
-------------

Precomputed lookup tables for Kociemba solver are stored in:

- [src/Cube/Lookup_tables/lookup_table_phase_1_3x3.json](src/Cube/Lookup_tables/lookup_table_kociemba_phase_1_3x3.json)
- [src/Cube/Lookup_tables/lookup_table_phase_2_3x3.json](src/Cube/Lookup_tables/lookup_table__kociemba_phase_2_3x3.json)

These are used to speed up heuristic evaluations for search-based solvers.


