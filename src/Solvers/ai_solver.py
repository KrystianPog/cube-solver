"""AI solver for the 3 x 3 Rubik's cube."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from Solvers import engine

MODEL_PATH = Path(__file__).parent / "models" / "ai_solver.npz"
BALL_PATH = Path(__file__).parent / "lookup_tables" / "lookup_table_ball.npz"
BALL_DEPTH = 5


def one_hot(states: NDArray) -> NDArray[np.float32]:
    """Encode states as the one-hot vector of the network (which piece sits in which slot, with its orientation)."""
    indices = engine.feature_indices(states)
    encoded = np.zeros((len(indices), engine.NUM_FEATURES), dtype=np.float32)
    encoded[np.arange(len(indices))[:, None], indices] = 1.0
    return encoded


class ValueNetwork:
    """Fully connected network with ReLU activations that outputs the estimated number of moves to solve a state.

    Parameters
    ----------
    weights : list[ndarray]
        Weight matrices and bias vectors in the order ``[W1, b1, W2, b2, ...]``.
    """

    def __init__(self, weights: list[NDArray]) -> None:
        """Initialize the network."""
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "ValueNetwork":
        """Load the network from a ``.npz`` file."""
        with np.load(path) as file:
            count = len([name for name in file.files if name.startswith("w")])
            return cls([file[f"{kind}{i}"] for i in range(count) for kind in ("w", "b")])

    def save(self, path: Path = MODEL_PATH) -> None:
        """Save the network to a ``.npz`` file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i in range(len(self.weights) // 2):
            arrays[f"w{i}"] = self.weights[2 * i].astype(np.float16)
            arrays[f"b{i}"] = self.weights[2 * i + 1].astype(np.float16)
        np.savez_compressed(path, **arrays)

    def predict(self, states: NDArray, batch_size: int = 8192) -> NDArray[np.float32]:
        """Estimate the number of moves needed to solve each state of a batch."""
        out = []
        for start in range(0, len(states), batch_size):
            x = one_hot(states[start : start + batch_size])
            for i in range(0, len(self.weights) - 2, 2):
                x = np.maximum(x @ self.weights[i] + self.weights[i + 1], 0.0)
            out.append((x @ self.weights[-2] + self.weights[-1])[:, 0])
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def build_ball(depth: int = BALL_DEPTH) -> tuple[NDArray[np.uint64], NDArray[np.uint8]]:
    """List all states within ``depth`` moves of the solved cube.

    Returns
    -------
    hashes, depths : tuple of ndarray
        Sorted hashes of the states and their exact distance to the solved cube.
    """
    perms = engine.move_permutations(3)
    frontier = engine.solved_state(3)[None]
    hashes = engine.state_hash(frontier)
    depths = np.zeros(1, dtype=np.uint8)

    for distance in range(1, depth + 1):
        children = np.concatenate([frontier[:, perm] for perm in perms])
        child_hashes, first = np.unique(engine.state_hash(children), return_index=True)
        new = ~np.isin(child_hashes, hashes)
        frontier = children[first[new]]
        hashes = np.concatenate([hashes, child_hashes[new]])
        depths = np.concatenate([depths, np.full(int(new.sum()), distance, dtype=np.uint8)])

    order = np.argsort(hashes)
    return hashes[order], depths[order]


def load_ball() -> tuple[NDArray[np.uint64], NDArray[np.uint8]]:
    """Load the table of states near the solved cube from the cache, or build it and cache it."""
    try:
        with np.load(BALL_PATH) as file:
            return file["hashes"], file["depths"]
    except (OSError, ValueError, KeyError):
        pass

    hashes, depths = build_ball()
    try:
        BALL_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(BALL_PATH, hashes=hashes, depths=depths)
    except OSError:
        pass

    return hashes, depths


class AiSolver:
    """Beam search guided by a neural network, for the 3 x 3 Rubik's cube.

    Parameters
    ----------
    beam_width : int, default=512
        Number of states kept at every step of the search.
    max_steps : int, default=20
        Maximum number of search steps. Solutions have at most ``max_steps + BALL_DEPTH`` moves.
    model_path : Path, default=MODEL_PATH
        File with the trained network.

    Attributes
    ----------
    moves_to_solve : list[str]
        Moves of the last solution.
    """

    def __init__(self, beam_width: int = 512, max_steps: int = 20, model_path: Path = MODEL_PATH) -> None:
        """Initialize the solver."""
        self.beam_width = beam_width
        self.max_steps = max_steps
        self.model_path = model_path
        self.moves_to_solve: list[str] = []

        self._network: ValueNetwork | None = None
        self._ball: tuple[NDArray, NDArray] | None = None

    def reset(self) -> None:
        """Forget the last solution."""
        self.moves_to_solve = []

    def warm_up(self) -> None:
        """Load (or build) everything the solver needs."""
        self._prepare()

    def _prepare(self) -> None:
        if self._network is None:
            self._network = ValueNetwork.load(self.model_path)
        if self._ball is None:
            self._ball = load_ball()

    def _distance(self, hashes: NDArray) -> NDArray[np.int64]:
        """Exact distance of states within the table, -1 for all other states."""
        table, depths = self._ball
        position = np.minimum(np.searchsorted(table, hashes), len(table) - 1)
        return np.where(table[position] == hashes, depths[position].astype(np.int64), -1)

    def _finish(self, state: NDArray, distance: int) -> list[int]:
        """Moves from a state of the table down to the solved cube."""
        perms = engine.move_permutations(3)
        path = []
        while distance > 0:
            children = state[perms]
            move = int(np.nonzero(self._distance(engine.state_hash(children)) == distance - 1)[0][0])
            path.append(move)
            state, distance = children[move], distance - 1
        return path

    def run(self, state_string: str) -> list[str]:
        """Try to solve a 3 x 3 cube.

        Parameters
        ----------
        state_string : str
            Cube state in the format of ``Cube.state_to_str()``.

        Returns
        -------
        list[str]
            Moves that solve the cube. Empty if the cube is already solved or no solution was found.
        """
        self._prepare()
        self.moves_to_solve = []

        start = engine.state_to_array(state_string)
        if len(start) != 54:
            return []
        try:
            engine.decode(start)
        except ValueError:
            return []

        perms = engine.move_permutations(3)
        frontier = start[None]
        seen = engine.state_hash(frontier)
        layers: list[tuple[NDArray, NDArray]] = []

        for step in range(self.max_steps + 1):
            distance = self._distance(engine.state_hash(frontier))
            hit = np.nonzero(distance >= 0)[0]
            if len(hit):
                best = int(hit[np.argmin(distance[hit])])
                path = []
                index = best
                for parent, move in reversed(layers):
                    path.append(int(move[index]))
                    index = int(parent[index])
                moves = path[::-1] + self._finish(frontier[best], int(distance[best]))

                check = start
                for move in moves:
                    check = engine.apply_move(check, move)
                if np.array_equal(check, engine.solved_state(3)):
                    self.moves_to_solve = [engine.MOVES[m] for m in moves]
                    return list(self.moves_to_solve)
                return []

            if step == self.max_steps:
                break

            children = np.concatenate([frontier[:, perm] for perm in perms])
            parent = np.tile(np.arange(len(frontier)), len(perms))
            move = np.repeat(np.arange(len(perms)), len(frontier))

            child_hashes, first = np.unique(engine.state_hash(children), return_index=True)
            is_new = ~np.isin(child_hashes, seen)
            if not is_new.any():
                break
            seen = np.concatenate([seen, child_hashes[is_new]])
            fresh = first[is_new]
            children, parent, move = children[fresh], parent[fresh], move[fresh]

            if (self._distance(engine.state_hash(children)) < 0).all() and len(children) > self.beam_width:
                keep = np.argpartition(self._network.predict(children), self.beam_width)[: self.beam_width]
                children, parent, move = children[keep], parent[keep], move[keep]

            layers.append((parent, move))
            frontier = children

        return []
