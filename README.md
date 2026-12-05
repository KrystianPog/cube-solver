# Rubik's Cube Solver

An interactive Rubik's Cube simulator and solver. Scramble a cube from 2×2 to 7×7, turn it yourself in 3D or 2D, and watch it get solved by one of three solvers, including a neural network trained from scratch.

![Scrambling and solving a 3×3](docs/gifs/hero.gif)

## Features

- **Simulator for cubes from 2×2 to 7×7**, with a 3D view you can rotate and a flat 2D net.
- **Turn it yourself**: every face move, plus two- and three-layer moves on bigger cubes.
- **Three solvers**:
    - **Kociemba two-phase solver** for the 3×3. It solves any legal cube, usually in 18 to 22 moves and well under a second.
    - **AI solver** for the 3×3. A small neural network guides a beam search. It needs only NumPy, and the trained weights are part of the repository.
    - **Optimal 2×2 solver**. It always finds a shortest solution.
- **Animated solutions** with a status line that tells you which solver found the answer and how many moves it took.

## Demo

### Scrambling and solving

![Scramble and solve](docs/gifs/solve-3x3.gif)

### 3D and 2D views

![Rotating the cube and switching views](docs/gifs/views.gif)

### Different cube sizes

![Switching cube sizes](docs/gifs/sizes.gif)

### The AI solver and the fallback

![AI solver status messages](docs/gifs/ai-solver.gif)

## Getting started

You need Python 3.12 or newer.

1. Create and activate a virtual environment:

    ```
    python -m venv .venv

    # Windows
    .venv\Scripts\activate
    # macOS / Linux
    source .venv/bin/activate
    ```

2. Install the dependencies:

    ```
    pip install -r requirements.txt
    ```

3. Start the app from the repository root:

    ```
    python src/main.py
    ```

4. Open <http://127.0.0.1:8050> in your browser.

The first start takes about 15 seconds while the solvers build their lookup tables. They are cached in `src/solvers/lookup_tables/`, so later starts are fast.

## Using the app

| Control | What it does |
|---------|--------------|
| **Size** | Choose a cube from 2×2 to 7×7. This resets the cube. |
| **View** | Switch between the 3D cube (drag to rotate) and the 2D net. |
| **New scramble** and **Moves** | Generate a random scramble of the chosen length. |
| **Apply scramble** | Apply the generated scramble to the cube. |
| **Solve** | Find a solution and animate it. Available for 2×2 and 3×3 cubes. |
| **Turn it yourself** | Buttons for every face move. Two-layer moves appear from 4×4 and three-layer moves from 6×6. |

## The solvers

| Solver | Cube | How it works |
|--------|------|--------------|
| `Kociemba` (`src/solvers/kociemba.py`) | 3×3 | Two-phase algorithm. Integer coordinates, move tables and pruning tables, searched with IDA\*. Complete: it solves every legal cube. |
| `AiSolver` (`src/solvers/ai_solver.py`) | 3×3 | A neural network estimates how far a state is from solved and guides a beam search. An exact table of the 620 thousand states within 5 moves of solved finishes the search. |
| `TwoByTwo` (`src/solvers/two_by_two.py`) | 2×2 | Meet-in-the-middle search from both the scrambled and the solved cube. Always returns a shortest solution. |

All solvers are built on `src/solvers/engine.py`, a fast array model of the cube.

For the 3×3, the app tries the AI solver first and falls back to Kociemba when the AI solver finds nothing in time. The status line says which one solved the cube.

### How well does the AI solver do?

The AI solver is not complete: the longer the scramble, the more likely it runs out of search steps. Measured on the shipped model with random scrambles (10 to 15 per length, so treat the numbers as rough):

| Scramble length | Solved (beam width 512, the default) |
|-----------------|--------------------------------------|
| 8, 10, 12 moves | 15 of 15 |
| 13 to 14 moves | 13 to 14 of 15 |
| 16 to 18 moves | 7 to 8 of 10 (about 2.5 s per scramble) |

The network encodes a state as which piece sits in which slot, with its orientation (480 inputs), and has layers 480 → 1024 → 512 → 256 → 1. It is trained on random scrambles, with exact labels for states close to solved. The weights are about 2 MB and live in `src/solvers/models/ai_solver.npz`.

## Training and evaluating the AI solver

Training uses only NumPy and takes about 30 minutes on one CPU core. The scripts import the project as `src`, so run them from the repository root with `src` on the Python path:

```
# macOS / Linux
PYTHONPATH=src python -m scripts.train_ai_solver --steps 24000
PYTHONPATH=src python -m scripts.evaluate_ai_solver --lengths 8 12 16 --count 20

# Windows (PowerShell)
$env:PYTHONPATH = "src"
python -m scripts.train_ai_solver --steps 24000
python -m scripts.evaluate_ai_solver --lengths 8 12 16 --count 20
```

- Progress is saved to `train_state.npz` every minute, so training can be stopped and resumed. Use `--seconds` to limit the length of one run.
- When training ends, the weights are written to `src/solvers/models/ai_solver.npz`.
- Run either script with `--help` to see all options.

## Project structure

```
src/
    main.py                 Entry point of the Dash app
    app/                    Layout and callbacks
    assets/style.css        Styles of the app
    cube/cube.py            Cube state, moves, scrambles and drawing
    solvers/
        engine.py           Fast array model of the cube shared by the solvers
        kociemba.py         Two-phase solver
        ai_solver.py        Neural network and beam search
        two_by_two.py       Optimal 2×2 solver
        models/             Trained weights of the AI solver
        lookup_tables/      Tables built on first run (not tracked by git)
scripts/
    train_ai_solver.py      Trains the AI solver
    evaluate_ai_solver.py   Measures the AI solver by scramble length
```

## Troubleshooting

- **`FileNotFoundError` mentioning `ai_solver.npz`**: the trained weights are missing. Restore them with `git checkout -- src/solvers/models/ai_solver.npz`, or train them again (see above).
- **The first start is slow**: the solver tables are being built. This happens once; afterwards they load from `src/solvers/lookup_tables/`.
- **`ModuleNotFoundError: No module named 'src'` (or `'cube'`) when running a script**: run it from the repository root with `PYTHONPATH=src`, as shown above.
- **Solve says larger cubes aren't supported**: solving is implemented for 2×2 and 3×3. You can still scramble and turn bigger cubes yourself.
