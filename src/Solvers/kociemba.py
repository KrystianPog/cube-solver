"""Two-phase solver (Kociemba's algorithm) for the 3 x 3 Rubik's cube.

Phase 1 brings the cube into the subgroup G1 = <U, D, R2, L2, F2, B2>: all pieces correctly oriented and the four
middle-layer edges inside the middle layer. Phase 2 solves the cube using only moves of G1."""

import time
from itertools import combinations, permutations
from math import factorial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from Solvers import engine

TABLE_PATH = Path(__file__).parent / "lookup_tables" / "lookup_table_kociemba.npz"

N_TWIST, N_FLIP, N_SLICE, N_PERM8, N_PERM4 = 2187, 2048, 495, 40320, 24
PHASE_2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]
SLICE_EDGES = [8, 9, 10, 11]


class SearchTimeout(Exception):
    """Raised inside the search when the time limit is over."""


def _rank_permutations(perms: NDArray) -> NDArray[np.int64]:
    """Rank permutations (rows of ``perms``) with values 0..k-1 using their Lehmer code."""
    k = perms.shape[1]
    rank = np.zeros(len(perms), dtype=np.int64)
    for i in range(k - 1):
        smaller = (perms[:, i + 1 :] < perms[:, [i]]).sum(axis=1)
        rank += smaller * factorial(k - 1 - i)
    return rank


def _slice_lookup() -> NDArray[np.int16]:
    """Map the bit mask of the slots holding middle-layer edges to a coordinate in 0..494."""
    lookup = np.full(4096, -1, dtype=np.int16)
    for index, slots in enumerate(combinations(range(12), 4)):
        lookup[sum(1 << slot for slot in slots)] = index
    return lookup


SLICE_LOOKUP = _slice_lookup()
GOAL_SLICE = int(SLICE_LOOKUP[sum(1 << slot for slot in SLICE_EDGES)])


def coordinates(cubie: tuple) -> tuple[int, int, int]:
    """Phase 1 coordinates (twist, flip, slice) of a cubie state."""
    _, co, ep, eo = cubie
    twist = int((co[:7] * 3 ** np.arange(7)).sum())
    flip = int((eo[:11] * 2 ** np.arange(11)).sum())
    mask = int(((ep >= 8) * (1 << np.arange(12))).sum())
    return twist, flip, int(SLICE_LOOKUP[mask])


def coordinates_phase_2(cubie: tuple) -> tuple[int, int, int]:
    """Phase 2 coordinates (corner permutation, edge permutation of U/D layers, middle-layer permutation).

    Only meaningful once the cube is in G1.
    """
    cp, _, ep, _ = cubie
    return (
        int(_rank_permutations(cp[None])[0]),
        int(_rank_permutations(ep[None, :8])[0]),
        int(_rank_permutations(ep[None, 8:] - 8)[0]),
    )


def is_solvable(cubie: tuple) -> bool:
    """Check the three invariants that every cube reachable by turning faces satisfies."""
    cp, co, ep, eo = cubie

    def parity(perm: NDArray) -> int:
        return sum(perm[i] > perm[j] for i in range(len(perm)) for j in range(i + 1, len(perm))) % 2

    return co.sum() % 3 == 0 and eo.sum() % 2 == 0 and parity(cp) == parity(ep)


def _prune_table(move_a: NDArray, move_b: NDArray, size_b: int, goal: int, moves: list[int]) -> NDArray[np.uint8]:
    """Breadth first search in the product of two coordinates, giving the exact distance to the goal."""
    distance = np.full(len(move_a) * size_b, 255, dtype=np.uint8)
    distance[goal] = 0
    frontier = np.array([goal], dtype=np.int64)

    depth = 0
    while len(frontier):
        depth += 1
        a, b = frontier // size_b, frontier % size_b
        children = (move_a[a][:, moves].astype(np.int64) * size_b + move_b[b][:, moves]).ravel()
        children = np.unique(children)
        frontier = children[distance[children] == 255]
        distance[frontier] = depth

    return distance


def build_tables() -> dict[str, NDArray]:
    """Build all move tables and pruning tables."""
    moves = engine.cubie_moves()
    all_moves = list(range(18))

    # Phase 1 move tables
    values = np.arange(N_TWIST)
    co = np.stack([(values // 3**i) % 3 for i in range(7)], axis=1)
    co = np.concatenate([co, ((-co.sum(axis=1)) % 3)[:, None]], axis=1)
    values = np.arange(N_FLIP)
    eo = np.stack([(values // 2**i) % 2 for i in range(11)], axis=1)
    eo = np.concatenate([eo, (eo.sum(axis=1) % 2)[:, None]], axis=1)
    occupancy = np.array([[slot in slots for slot in range(12)] for slots in combinations(range(12), 4)])

    twist_move = np.empty((N_TWIST, 18), dtype=np.int16)
    flip_move = np.empty((N_FLIP, 18), dtype=np.int16)
    slice_move = np.empty((N_SLICE, 18), dtype=np.int16)
    for m in all_moves:
        new_co = (co[:, moves[m].cp] + moves[m].co) % 3
        twist_move[:, m] = (new_co[:, :7] * 3 ** np.arange(7)).sum(axis=1)
        new_eo = (eo[:, moves[m].ep] + moves[m].eo) % 2
        flip_move[:, m] = (new_eo[:, :11] * 2 ** np.arange(11)).sum(axis=1)
        new_occupancy = occupancy[:, moves[m].ep]
        slice_move[:, m] = SLICE_LOOKUP[(new_occupancy * (1 << np.arange(12))).sum(axis=1)]

    # Phase 2 move tables (only for the ten moves that stay in G1)
    perm8 = np.array(list(permutations(range(8))), dtype=np.int64)
    perm8 = perm8[np.argsort(_rank_permutations(perm8))]
    perm4 = np.array(list(permutations(range(4))), dtype=np.int64)
    perm4 = perm4[np.argsort(_rank_permutations(perm4))]

    cp_move = np.empty((N_PERM8, 10), dtype=np.int32)
    ud_move = np.empty((N_PERM8, 10), dtype=np.int32)
    sp_move = np.empty((N_PERM4, 10), dtype=np.int16)
    for k, m in enumerate(PHASE_2_MOVES):
        assert (moves[m].ep[:8] < 8).all() and (moves[m].ep[8:] >= 8).all()
        cp_move[:, k] = _rank_permutations(perm8[:, moves[m].cp])
        ud_move[:, k] = _rank_permutations(perm8[:, moves[m].ep[:8]])
        sp_move[:, k] = _rank_permutations(perm4[:, moves[m].ep[8:] - 8])

    phase_2_all = list(range(10))
    return {
        "twist_move": twist_move,
        "flip_move": flip_move,
        "slice_move": slice_move,
        "cp_move": cp_move,
        "ud_move": ud_move,
        "sp_move": sp_move,
        "prune_twist_slice": _prune_table(twist_move, slice_move, N_SLICE, GOAL_SLICE, all_moves),
        "prune_flip_slice": _prune_table(flip_move, slice_move, N_SLICE, GOAL_SLICE, all_moves),
        "prune_cp_sp": _prune_table(cp_move, sp_move, N_PERM4, 0, phase_2_all),
        "prune_ud_sp": _prune_table(ud_move, sp_move, N_PERM4, 0, phase_2_all),
    }


def load_tables() -> dict[str, NDArray]:
    """Load the tables from the cache file, or build them (takes a few seconds) and cache them."""
    try:
        with np.load(TABLE_PATH) as file:
            return {key: file[key] for key in file.files}
    except (OSError, ValueError, KeyError):
        pass

    tables = build_tables()
    try:
        TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TABLE_PATH, **tables)
    except OSError:
        pass  # Read-only install: the tables are simply rebuilt next time.

    return tables


class Kociemba:
    """Two-phase solver for the 3 x 3 Rubik's cube.

    Parameters
    ----------
    max_length : int, default=30
        Longest solution accepted for the first answer (raised automatically if nothing is found).
    improve_seconds : float, default=0.5
        Time spent looking for a shorter solution after the first one is found. Use 0 to stop at the first solution.
    timeout : float, default=30.0
        Give up when no solution was found in this many seconds.

    Attributes
    ----------
    moves_to_solve : list[str]
        Moves of the last solution.
    """

    def __init__(self, max_length: int = 30, improve_seconds: float = 0.5, timeout: float = 30.0) -> None:
        """Initialize the solver (the tables are loaded on first use)."""
        self.max_length = max_length
        self.improve_seconds = improve_seconds
        self.timeout = timeout
        self.moves_to_solve: list[str] = []
        self._tables: dict | None = None

    def reset(self) -> None:
        """Forget the last solution."""
        self.moves_to_solve = []

    def warm_up(self) -> None:
        """Load (or build) everything the solver needs."""
        self._prepare()

    def _prepare(self) -> None:
        if self._tables is None:
            self._tables = {key: array.tolist() for key, array in load_tables().items()}

    def run(self, state_string: str) -> list[str]:
        """Solve a 3 x 3 cube.

        Parameters
        ----------
        state_string : str
            Cube state in the format of ``Cube.state_to_str()``.

        Returns
        -------
        list[str]
            Moves that solve the cube, empty if the cube is already solved or can not be solved.
        """
        self._prepare()
        self.moves_to_solve = []

        state = engine.state_to_array(state_string)
        if len(state) != 54:
            return []

        try:
            cubie = tuple(array[0].astype(np.int64) for array in engine.decode(state))
        except ValueError:
            return []

        if not is_solvable(cubie):
            return []

        self.moves_to_solve = [engine.MOVES[m] for m in self._search(cubie)]

        return list(self.moves_to_solve)

    def _search(self, cubie: tuple) -> list[int]:
        """Run the two-phase search and return the best solution found (as move indices)."""
        t = self._tables
        twist_move, flip_move, slice_move = t["twist_move"], t["flip_move"], t["slice_move"]
        cp_move, ud_move, sp_move = t["cp_move"], t["ud_move"], t["sp_move"]
        prune_ts, prune_fs = t["prune_twist_slice"], t["prune_flip_slice"]
        prune_cs, prune_us = t["prune_cp_sp"], t["prune_ud_sp"]
        moves = engine.cubie_moves()

        # Moves allowed after a move of a given face.
        allowed_1 = [[m for m in range(18) if m // 3 != last and last - m // 3 != 3] for last in range(7)]
        faces_2 = [PHASE_2_MOVES[k] // 3 for k in range(10)]
        allowed_2 = [[k for k in range(10) if faces_2[k] != last and last - faces_2[k] != 3] for last in range(7)]

        state = {
            "best": None,
            "deadline": time.perf_counter() + self.timeout,
            "nodes": 0,
            "max_length": self.max_length,
            "stop": False,
        }
        path: list[int] = []

        def check_time() -> None:
            state["nodes"] += 1
            if state["nodes"] & 0x1FFF == 0 and time.perf_counter() > state["deadline"]:
                raise SearchTimeout

        def phase_2(cp: int, ud: int, sp: int, depth: int, last: int, out: list[int]) -> bool:
            if depth == 0:
                return cp == 0 and ud == 0 and sp == 0
            for k in allowed_2[last]:
                ncp, nud, nsp = cp_move[cp][k], ud_move[ud][k], sp_move[sp][k]
                if max(prune_cs[ncp * N_PERM4 + nsp], prune_us[nud * N_PERM4 + nsp]) >= depth:
                    continue
                out.append(PHASE_2_MOVES[k])
                if phase_2(ncp, nud, nsp, depth - 1, faces_2[k], out):
                    return True
                out.pop()
            return False

        def leaf() -> None:
            """A phase 1 solution is complete: try to finish it with phase 2."""
            current = cubie
            for m in path:
                current = engine.compose(current, moves[m])

            cp, ud, sp = coordinates_phase_2(current)
            best = state["best"]
            limit = (len(best) - 1 if best else state["max_length"]) - len(path)
            last = path[-1] // 3 if path else 6

            for depth in range(max(prune_cs[cp * N_PERM4 + sp], prune_us[ud * N_PERM4 + sp]), limit + 1):
                out: list[int] = []
                if phase_2(cp, ud, sp, depth, last, out):
                    state["best"] = path + out
                    if self.improve_seconds > 0:
                        state["deadline"] = min(state["deadline"], time.perf_counter() + self.improve_seconds)
                    else:
                        state["stop"] = True
                    return

        def phase_1(tw: int, fl: int, sl: int, depth: int, last: int) -> None:
            check_time()
            if depth == 0:
                leaf()
                return
            for m in allowed_1[last]:
                ntw, nfl, nsl = twist_move[tw][m], flip_move[fl][m], slice_move[sl][m]
                if max(prune_ts[ntw * N_SLICE + nsl], prune_fs[nfl * N_SLICE + nsl]) >= depth:
                    continue
                path.append(m)
                phase_1(ntw, nfl, nsl, depth - 1, m // 3)
                path.pop()
                if state["stop"]:
                    return

        tw, fl, sl = coordinates(cubie)
        cp, ud, sp = coordinates_phase_2(cubie) if tw == 0 and fl == 0 and sl == GOAL_SLICE else (-1, -1, -1)
        if cp == 0 and ud == 0 and sp == 0:
            return []

        depth = max(prune_ts[tw * N_SLICE + sl], prune_fs[fl * N_SLICE + sl])
        try:
            while not state["stop"] and (state["best"] is None or depth < len(state["best"])):
                path.clear()
                phase_1(tw, fl, sl, depth, 6)
                depth += 1
                if state["best"] is None and depth > state["max_length"]:
                    state["max_length"] += 2
        except SearchTimeout:
            pass

        return state["best"] or []
