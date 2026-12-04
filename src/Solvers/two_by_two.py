"""Optimal solver for the 2 x 2 Rubik's cube."""

import numpy as np
from numpy.typing import NDArray

from Solvers import engine

N = 2
BALL_DEPTH = 5
MAX_FORWARD_DEPTH = 6


def _expand(states: NDArray, perms: NDArray) -> tuple[NDArray, NDArray]:
    """Apply all 18 moves to every state. Returns the children and the move index that created each child."""
    children = np.concatenate([states[:, perm] for perm in perms])
    moves = np.repeat(np.arange(len(perms)), len(states))

    return children, moves


class TwoByTwo:
    """Optimal solver for the 2 x 2 Rubik's cube.

    Attributes
    ----------
    moves_to_solve : list[str]
        Moves of the last solution.
    """

    def __init__(self) -> None:
        """Initialize the solver."""
        self.moves_to_solve: list[str] = []
        self._ball_hashes: NDArray | None = None
        self._ball_depths: NDArray | None = None

    def reset(self) -> None:
        """Forget the last solution."""
        self.moves_to_solve = []

    def warm_up(self) -> None:
        """Load (or build) everything the solver needs."""
        self._prepare()

    def _prepare(self) -> None:
        """Build the table of all states within ``BALL_DEPTH`` moves of the solved cube."""
        if self._ball_hashes is not None:
            return

        perms = engine.move_permutations(N)
        frontier = engine.solved_state(N)[None]
        hashes = engine.state_hash(frontier)
        depths = np.zeros(1, dtype=np.uint8)

        for depth in range(1, BALL_DEPTH + 1):
            children, _ = _expand(frontier, perms)
            child_hashes, first = np.unique(engine.state_hash(children), return_index=True)
            children = children[first]
            new = ~np.isin(child_hashes, hashes)
            frontier = children[new]
            hashes = np.concatenate([hashes, child_hashes[new]])
            depths = np.concatenate([depths, np.full(new.sum(), depth, dtype=np.uint8)])

        order = np.argsort(hashes)
        self._ball_hashes, self._ball_depths = hashes[order], depths[order]

    def _lookup(self, hashes: NDArray) -> NDArray[np.int64]:
        """Distance to the solved cube of states within the table, -1 for all other states."""
        position = np.minimum(np.searchsorted(self._ball_hashes, hashes), len(self._ball_hashes) - 1)
        found = self._ball_hashes[position] == hashes
        return np.where(found, self._ball_depths[position].astype(np.int64), -1)

    def run(self, state_string: str) -> list[str]:
        """Solve a 2 x 2 cube with the fewest possible moves.

        Parameters
        ----------
        state_string : str
            Cube state in the format of ``Cube.state_to_str()``.

        Returns
        -------
        list[str]
            Shortest list of moves that solves the cube (empty if it is solved or the state is invalid).
        """
        self._prepare()
        self.moves_to_solve = []

        start = engine.state_to_array(state_string)
        if len(start) != 24:
            return []

        perms = engine.move_permutations(N)
        frontier = start[None]
        seen = engine.state_hash(frontier)
        parents: list[tuple[NDArray, NDArray]] = []

        for level in range(MAX_FORWARD_DEPTH + 1):
            distance = self._lookup(engine.state_hash(frontier))
            hit = np.nonzero(distance >= 0)[0]
            if len(hit):
                best = hit[np.argmin(distance[hit])]
                forward = self._forward_path(parents, best)
                backward = self._backward_path(frontier[best], int(distance[best]))
                self.moves_to_solve = [engine.MOVES[m] for m in forward + backward]
                return list(self.moves_to_solve)

            children, moves = _expand(frontier, perms)
            parent = np.tile(np.arange(len(frontier)), len(perms))
            child_hashes, first = np.unique(engine.state_hash(children), return_index=True)
            keep = first[~np.isin(child_hashes, seen)]
            seen = np.concatenate([seen, child_hashes[~np.isin(child_hashes, seen)]])
            parents.append((parent[keep], moves[keep]))
            frontier = children[keep]

        return []

    @staticmethod
    def _forward_path(parents: list[tuple[NDArray, NDArray]], index: int) -> list[int]:
        """Moves from the scrambled cube to the state at ``index`` of the last forward level."""
        path = []
        for parent, moves in reversed(parents):
            path.append(int(moves[index]))
            index = int(parent[index])
        return path[::-1]

    def _backward_path(self, state: NDArray, depth: int) -> list[int]:
        """Moves from a state of the table down to the solved cube (each move lowers the distance by one)."""
        perms = engine.move_permutations(N)
        path = []
        while depth > 0:
            children = state[perms]
            distance = self._lookup(engine.state_hash(children))
            move = int(np.nonzero(distance == depth - 1)[0][0])
            path.append(move)
            state, depth = children[move], depth - 1
        return path
