"""Fast cube model shared by all solvers."""

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from Cube import Cube

# Face order of the solvers. A move has index 3 * face + power (power: 0 = clockwise, 1 = half turn, 2 = counter-clockwise).
FACES = "URFDLB"
MOVES = [face + suffix for face in FACES for suffix in ("", "2", "'")]

# (normal, u direction, v direction) of each face in the order U, D, L, R, F, B.
FACE_GEOMETRY = {
    0: ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    1: ((0, 0, -1), (1, 0, 0), (0, -1, 0)),
    2: ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    3: ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    4: ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    5: ((0, -1, 0), (-1, 0, 0), (0, 0, -1)),
}


def invert_move(move: str) -> str:
    """Get the move that undoes the given move."""
    if move.endswith("2"):
        return move
    return move[:-1] if move.endswith("'") else move + "'"


def state_to_array(state: str | NDArray) -> NDArray[np.uint8]:
    """Convert a state string such as ``Cube.state_to_str()`` into an array of sticker colors."""
    if isinstance(state, str):
        return np.frombuffer(state.encode("ascii"), dtype=np.uint8) - ord("0")
    return np.asarray(state, dtype=np.uint8).reshape(-1)


def array_to_state(state: NDArray) -> str:
    """Convert an array of sticker colors into a state string."""
    return "".join(map(str, np.asarray(state).reshape(-1).tolist()))


def solved_state(n: int = 3) -> NDArray[np.uint8]:
    """Get the solved state of an n x n cube."""
    return (np.arange(6 * n * n) // (n * n)).astype(np.uint8)


@lru_cache(maxsize=None)
def move_permutations(n: int = 3) -> NDArray[np.intp]:
    """Get the sticker permutation of the 18 face moves.

    For a state ``s`` the state after move ``i`` is ``s[move_permutations(n)[i]]``.

    Parameters
    ----------
    n : int, default=3
        Number of cube layers.

    Returns
    -------
    ndarray
        Array of shape (18, 6 * n * n).
    """
    labels = np.arange(6 * n * n, dtype=np.uint8)
    permutations = np.empty((len(MOVES), labels.size), dtype=np.intp)

    for index, move in enumerate(MOVES):
        cube = Cube(n, state=labels.reshape(6, n, n).copy())
        cube.apply_move(move)
        permutations[index] = cube.state.reshape(-1)

    return permutations


def apply_move(states: NDArray, move: int, n: int = 3) -> NDArray:
    """Apply one move (by index) to one state or to a batch of states."""
    return states[..., move_permutations(n)[move]]


def apply_moves(states: NDArray, moves: NDArray, n: int = 3) -> NDArray:
    """Apply a different move to every state of a batch.

    Parameters
    ----------
    states : ndarray
        Batch of states with shape (B, 6 * n * n).
    moves : ndarray
        Move index of every state, shape (B,).
    """
    rows = np.arange(len(states))[:, None]
    return states[rows, move_permutations(n)[moves]]


@lru_cache(maxsize=None)
def _zobrist(size: int) -> NDArray[np.uint64]:
    rng = np.random.RandomState(20240607)
    high = rng.randint(0, 2**32, size=(size, 6), dtype=np.int64).astype(np.uint64)
    low = rng.randint(0, 2**32, size=(size, 6), dtype=np.int64).astype(np.uint64)
    return (high << np.uint64(32)) | low


def state_hash(states: NDArray) -> NDArray[np.uint64]:
    """Get a 64 bit hash of every state of a batch (shape (B, size)), or of a single state."""
    states = np.atleast_2d(states)
    table = _zobrist(states.shape[1])
    return np.bitwise_xor.reduce(table[np.arange(states.shape[1]), states], axis=1)


# ----------------------------------------------------------------------------------------------------------------------
# Cubie view of a 3 x 3 cube (corner and edge pieces with their orientation)
# ----------------------------------------------------------------------------------------------------------------------


def sticker_geometry(n: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Get the 3D position and the outward normal of every sticker, in the order of the flattened state."""
    positions = np.empty((6 * n * n, 3))
    normals = np.empty((6 * n * n, 3), dtype=np.int64)

    index = 0
    for face in range(6):
        normal, u_dir, v_dir = (np.array(vector) for vector in FACE_GEOMETRY[face])
        for row in range(n):
            for col in range(n):
                normals[index] = normal
                positions[index] = normal * (n / 2) + u_dir * -(col - (n - 1) / 2) + v_dir * (row - (n - 1) / 2)
                index += 1

    return positions, normals


def _build_layout() -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Group the 54 stickers of a 3 x 3 cube into corner and edge slots.

    Returns
    -------
    corner_pos, edge_pos, corner_lut, edge_lut, edge_primary_color
        ``corner_pos`` (8, 3) holds the sticker indices of each corner slot in clockwise order, starting with the
        sticker on the U or D face. ``edge_pos`` (12, 2) holds the sticker indices of each edge slot, starting with
        the "primary" sticker (on the U/D face, or on the F/B face for edges of the middle layer). The edge slots of
        the middle layer come last. The lookup tables map the colors seen in a slot to ``piece * 3 + twist`` for
        corners and ``piece * 2 + flip`` for edges.
    """
    positions, normals = sticker_geometry(3)
    centres = np.rint(positions - normals / 2).astype(int)

    groups: dict[tuple, list[int]] = {}
    for index, key in enumerate(map(tuple, centres)):
        groups.setdefault(key, []).append(index)

    corners = [(key, idx) for key, idx in sorted(groups.items()) if all(k != 0 for k in key)]
    edges = [(key, idx) for key, idx in sorted(groups.items()) if sum(k == 0 for k in key) == 1]
    edges.sort(key=lambda item: (item[0][2] == 0, item[0]))

    corner_pos = []
    for key, idx in corners:
        up_down = next(i for i in idx if abs(normals[i][2]) == 1)
        first, second = (i for i in idx if i != up_down)
        if np.dot(np.cross(normals[up_down], normals[first]), key) > 0:
            first, second = second, first
        corner_pos.append([up_down, first, second])

    edge_pos = []
    for key, idx in edges:
        axis = 1 if key[2] == 0 else 2
        primary = next(i for i in idx if abs(normals[i][axis]) == 1)
        other = next(i for i in idx if i != primary)
        edge_pos.append([primary, other])

    corner_pos_arr, edge_pos_arr = np.array(corner_pos), np.array(edge_pos)
    solved = solved_state(3).astype(int)

    corner_lut = np.full(216, -1, dtype=np.int16)
    for slot, (p0, p1, p2) in enumerate(corner_pos_arr):
        a, b, c = solved[p0], solved[p1], solved[p2]
        for twist, (x, y, z) in enumerate([(a, b, c), (c, a, b), (b, c, a)]):
            corner_lut[x * 36 + y * 6 + z] = slot * 3 + twist

    edge_lut = np.full(36, -1, dtype=np.int16)
    for slot, (p0, p1) in enumerate(edge_pos_arr):
        a, b = solved[p0], solved[p1]
        edge_lut[a * 6 + b] = slot * 2
        edge_lut[b * 6 + a] = slot * 2 + 1

    return corner_pos_arr, edge_pos_arr, corner_lut, edge_lut


CORNER_POS, EDGE_POS, CORNER_LUT, EDGE_LUT = _build_layout()
NUM_FEATURES = 20 * 24


def decode(states: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Read the corner and edge pieces of 3 x 3 cube states.

    Parameters
    ----------
    states : ndarray
        State of shape (54,) or a batch of shape (B, 54).

    Returns
    -------
    cp, co, ep, eo : tuple of ndarray
        ``cp[i]`` is the corner piece sitting in corner slot ``i`` and ``co[i]`` its twist (0, 1 or 2). ``ep[i]`` is the
        edge piece in edge slot ``i`` and ``eo[i]`` its flip (0 or 1). A solved cube has ``cp = arange(8)`` and
        ``ep = arange(12)``, with all twists and flips zero.
    """
    s = np.atleast_2d(states).astype(np.int16)

    c = s[:, CORNER_POS]
    corner = CORNER_LUT[c[..., 0] * 36 + c[..., 1] * 6 + c[..., 2]]
    e = s[:, EDGE_POS]
    edge = EDGE_LUT[e[..., 0] * 6 + e[..., 1]]

    if (corner < 0).any() or (edge < 0).any():
        raise ValueError("The state is not a valid arrangement of cube pieces.")

    return corner // 3, corner % 3, edge // 2, edge % 2


def feature_indices(states: NDArray) -> NDArray[np.intp]:
    """Get the 20 active one-hot features of every state (one per corner and edge slot).

    Feature ``slot * 24 + k`` means "this slot holds piece/orientation ``k``"; edge slots start at 192.
    The one-hot encoding has ``NUM_FEATURES`` = 480 entries.
    """
    s = np.atleast_2d(states).astype(np.int16)

    c = s[:, CORNER_POS]
    corner = CORNER_LUT[c[..., 0] * 36 + c[..., 1] * 6 + c[..., 2]].astype(np.intp)
    e = s[:, EDGE_POS]
    edge = EDGE_LUT[e[..., 0] * 6 + e[..., 1]].astype(np.intp)

    return np.concatenate([np.arange(8) * 24 + corner, 192 + np.arange(12) * 24 + edge], axis=1)


class CubieMove:
    """Effect of one face move on the corner and edge pieces of a 3 x 3 cube."""

    def __init__(self, state: NDArray) -> None:
        cp, co, ep, eo = (array[0].astype(np.int64) for array in decode(state))
        self.cp, self.co, self.ep, self.eo = cp, co, ep, eo


@lru_cache(maxsize=None)
def cubie_moves() -> list[CubieMove]:
    """Get the cubie-level effect of the 18 moves (the same order as ``MOVES``)."""
    permutations = move_permutations(3)
    solved = solved_state(3)
    return [CubieMove(solved[permutation]) for permutation in permutations]


def compose(cubie: tuple, move: CubieMove) -> tuple:
    """Apply a move to a cubie state ``(cp, co, ep, eo)``."""
    cp, co, ep, eo = cubie
    return cp[move.cp], (co[move.cp] + move.co) % 3, ep[move.ep], (eo[move.ep] + move.eo) % 2
