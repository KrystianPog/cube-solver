"""Train the value network of the AI solver."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np


from src.Solvers import engine
from src.Solvers.ai_solver import BALL_DEPTH, MODEL_PATH, ValueNetwork, load_ball, one_hot


def random_walks(rng: np.random.RandomState, n_walks: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Scramble the solved cube ``n_walks`` times, ``length`` moves each, without obviously redundant moves.

    Returns
    -------
    states, steps : tuple of ndarray
        All states visited (shape (length * n_walks, 54)) and the number of moves used to reach each of them.
    """
    states = np.tile(engine.solved_state(3), (n_walks, 1))
    last = np.full(n_walks, -1)
    before = np.full(n_walks, -1)
    visited = np.empty((length, n_walks, 54), dtype=np.uint8)

    for step in range(length):
        face = rng.randint(0, 6, n_walks)
        # No move on the same face twice in a row, and no U D U style sequences either.
        bad = (face == last) | ((face == before) & (np.abs(before - last) == 3))
        while bad.any():
            face[bad] = rng.randint(0, 6, int(bad.sum()))
            bad = (face == last) | ((face == before) & (np.abs(before - last) == 3))

        states = engine.apply_moves(states, face * 3 + rng.randint(0, 3, n_walks))
        visited[step] = states
        before, last = last, face

    return visited.reshape(-1, 54), np.repeat(np.arange(1, length + 1), n_walks)


class Batches:
    """Generates labelled training data."""

    def __init__(self, seed: int, max_depth: int) -> None:
        self.rng = np.random.RandomState(seed)
        self.max_depth = max_depth
        self.ball_hashes, self.ball_depths = load_ball()

    def get(self, n_walks: int) -> tuple[np.ndarray, np.ndarray]:
        states, steps = random_walks(self.rng, n_walks, self.max_depth)

        position = np.minimum(np.searchsorted(self.ball_hashes, engine.state_hash(states)), len(self.ball_hashes) - 1)
        known = self.ball_hashes[position] == engine.state_hash(states)
        # Outside the table the distance is at least BALL_DEPTH + 1, whatever the number of random moves was.
        labels = np.where(known, self.ball_depths[position], np.maximum(steps, BALL_DEPTH + 1)).astype(np.float32)

        return one_hot(states), labels


class Network:
    """Fully connected ReLU network trained with Adam."""

    def __init__(self, sizes: list[int], rng: np.random.RandomState) -> None:
        self.params = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.params += [(rng.randn(fan_in, fan_out) * np.sqrt(2.0 / fan_in)).astype(np.float32)]
            self.params += [np.zeros(fan_out, dtype=np.float32)]
        self.params[-1][:] = 9.0
        self.params[-2] *= 0.1
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x: np.ndarray) -> list[np.ndarray]:
        activations = [x]
        for i in range(0, len(self.params) - 2, 2):
            activations.append(np.maximum(activations[-1] @ self.params[i] + self.params[i + 1], 0.0))
        activations.append(activations[-1] @ self.params[-2] + self.params[-1])
        return activations

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float) -> float:
        activations = self.forward(x)
        error = activations[-1][:, 0] - y
        grad = (error / len(y))[:, None].astype(np.float32)

        grads = [None] * len(self.params)
        for layer in range(len(self.params) // 2 - 1, -1, -1):
            grads[2 * layer] = activations[layer].T @ grad
            grads[2 * layer + 1] = grad.sum(axis=0)
            if layer > 0:
                grad = (grad @ self.params[2 * layer].T) * (activations[layer] > 0)

        self.step += 1
        beta1, beta2 = 0.9, 0.999
        scale = lr * np.sqrt(1 - beta2**self.step) / (1 - beta1**self.step)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
            p -= scale * m / (np.sqrt(v) + 1e-8)

        return float((error**2).mean())

    def save(self, path: Path) -> None:
        arrays = {f"p{i}": p for i, p in enumerate(self.params)}
        arrays |= {f"m{i}": m for i, m in enumerate(self.m)} | {f"v{i}": v for i, v in enumerate(self.v)}
        np.savez(path, step=self.step, **arrays)

    def load(self, path: Path) -> None:
        with np.load(path) as file:
            self.step = int(file["step"])
            for i in range(len(self.params)):
                self.params[i][...], self.m[i][...], self.v[i][...] = file[f"p{i}"], file[f"m{i}"], file[f"v{i}"]


def evaluate(network: Network, x: np.ndarray, y: np.ndarray, steps: np.ndarray) -> str:
    """Mean absolute error of the network, overall and for a few depths."""
    prediction = network.forward(x)[-1][:, 0]
    error = np.abs(prediction - y)
    parts = [f"{k}:{error[steps == k].mean():.2f}" for k in (3, 6, 9, 12, int(steps.max())) if (steps == k).any()]
    return f"MAE {error.mean():.3f} (by depth {' '.join(parts)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=20000, help="total number of training steps")
    parser.add_argument("--seconds", type=float, default=float("inf"), help="stop this run after so many seconds")
    parser.add_argument("--hidden", type=str, default="1024,512,256", help="sizes of the hidden layers")
    parser.add_argument("--walks", type=int, default=64, help="random walks per step (batch = walks * max-depth)")
    parser.add_argument("--max-depth", type=int, default=16, help="length of the random walks")
    parser.add_argument("--lr", type=float, default=1e-3, help="initial learning rate")
    parser.add_argument("--state", type=Path, default=Path("train_state.npz"), help="file for saving progress")
    parser.add_argument("--out", type=Path, default=MODEL_PATH, help="file for the exported weights")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sizes = [engine.NUM_FEATURES] + [int(h) for h in args.hidden.split(",")] + [1]
    network = Network(sizes, np.random.RandomState(args.seed))
    if args.state.exists():
        network.load(args.state)
        print(f"Resumed at step {network.step}")

    batches = Batches(args.seed + 1 + network.step, args.max_depth)
    val_x, val_y = Batches(10_000, args.max_depth).get(300)
    val_steps = np.repeat(np.arange(1, args.max_depth + 1), 300)

    start = last_save = time.time()
    running = []
    while network.step < args.steps and time.time() - start < args.seconds:
        progress = network.step / args.steps
        lr = args.lr * min(1.0, (network.step + 1) / 100) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * progress)))
        x, y = batches.get(args.walks)
        running.append(network.train_step(x, y, lr))

        if network.step % 250 == 0:
            print(f"step {network.step:6d}  lr {lr:.2e}  train MSE {np.mean(running):.3f}  val {evaluate(network, val_x, val_y, val_steps)}", flush=True)
            running = []
        if time.time() - last_save > 60:
            network.save(args.state)
            last_save = time.time()

    network.save(args.state)
    ValueNetwork(network.params).save(args.out)
    print(f"Step {network.step}/{args.steps}. Weights exported to {args.out}")


if __name__ == "__main__":
    main()
