"""Measure how many scrambles of a given length the AI solver solves, and how fast.

Usage (from the repository root)::

    python scripts/evaluate_ai_solver.py --lengths 6 8 10 12 14 18 --count 30 --beam-width 512
"""

import argparse
import time
from pathlib import Path

import numpy as np

from src.Cube import Cube
from src.Solvers import AiSolver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lengths", type=int, nargs="+", default=[6, 8, 10, 12, 14, 18])
    parser.add_argument("--count", type=int, default=30, help="scrambles per length")
    parser.add_argument("--beam-width", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    kwargs = {"model_path": args.model} if args.model else {}
    solver = AiSolver(beam_width=args.beam_width, max_steps=args.max_steps, **kwargs)
    solver._prepare()
    np.random.seed(args.seed)

    print(f"beam width {args.beam_width}, max steps {args.max_steps}")
    print("scramble  solved   avg moves  avg seconds")
    for length in args.lengths:
        solved, moves, seconds = 0, [], []
        for _ in range(args.count):
            cube = Cube()
            cube.execute_scramble(cube.generate_scramble(length))
            start = time.perf_counter()
            solution = solver.run(cube.state_to_str())
            seconds.append(time.perf_counter() - start)
            if solution:
                solved += 1
                moves.append(len(solution))
        average = f"{np.mean(moves):9.1f}" if moves else "        -"
        print(f"{length:8d}  {solved:3d}/{args.count:<3d}  {average}  {np.mean(seconds):11.2f}")


if __name__ == "__main__":
    main()
