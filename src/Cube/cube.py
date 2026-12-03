"""Cube representation and operations on the cube."""
import copy
from functools import lru_cache

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.graph_objects import Figure


class Cube:
    """Rubik's cube representation with scalable size (n x n).

    Parameters
    ----------
    n : int, default=3
        Number of cube layers.
    state : None | str | ndarray, default=None
        None or string / array representation of the cube with size 6 x n x n.
    g1_state : None | str, default=None
        E-slice edge permutation, edge orientation and corner orientation in a string format.

    Attributes
    ----------
    n : int
        Number of cube layers.
    state : None | ndarray
        None or array representation of the cube with size 6 x n x n.
    g1_state : None | str, default=None
        E-slice edge permutation, edge orientation and corner orientation in a string format.
    EO : ndarray
        Array representing edge orientation.
    CO : ndarray
        Array representing corner orientation.
    ESEP : ndarray
        Array representing E-slice edge permutation.
    faces : dict
        Dictionary with string faces (U, D, L, R, F, B) as keys and values as ascending natural numbers.
    color : dict
        Dictionary with ascending natural numbers as keys and values as strings of colors.
    color_to_rgb : dict
        Dictionary with strings of colors as keys and values as RGB representation of those colors.
    """

    def __init__(self, n: int = 3, state: None | str | NDArray[np.uint8] = None, g1_state: None | str = None) -> None:
        """Initialize a Cube.

        Parameters
        ----------
        n : int, default=3
            Number of cube layers.
        state : None | str | ndarray, default=None
            None or string / array representation of the cube with size 6 x n x n.
        g1_state : None | str, default=None
            E-slice edge permutation, edge orientation and corner orientation in a string format.
        """
        self.n = n
        self.possible_moves = self.get_possible_moves()

        if state is None:
            self.state = self.make_cube_state()
        elif type(state) is str:
            self.state = np.array(list(state), dtype=np.uint8).reshape(6, n, n)
        else:
            self.state = state

        if g1_state is None:
            self.EO = np.zeros(12).astype(int)
            self.CO = np.zeros(8).astype(int)
            self.ESEP = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]).astype(int)
            self.g1_state = (
                "".join([str(i) for i in self.EO])
                + "".join([str(i) for i in self.CO])
                + "".join([str(i) for i in self.ESEP])
            )
        else:
            self.EO = np.array(list(g1_state[:12])).astype(int)
            self.CO = np.array(list(g1_state[12:20])).astype(int)
            self.ESEP = np.array(list(g1_state[20:])).astype(int)
            self.g1_state = g1_state

        self.faces = {
            "U": 0,
            "D": 1,
            "L": 2,
            "R": 3,
            "F": 4,
            "B": 5,
        }
        self.color = {
            0: "white",
            1: "yellow",
            2: "orange",
            3: "red",
            4: "green",
            5: "blue",
        }
        self.color_to_rgb = {
            "white": "#FFFFFF",
            "yellow": "#FFD500",
            "orange": "#FF5800",
            "red": "#B71234",
            "green": "#009B48",
            "blue": "#0046AD",
        }

    def reset(self, n: int = 3) -> None:
        """Reset the cube.

        Parameters
        ----------
        n : int, default=3
            Number of cube layers.
        """
        self.__init__(n)

    def make_cube_state(self) -> NDArray[np.uint8]:
        """Initialize cube state as a 3D array of face colors (Order: U, D, L, R, F, B).

        Returns
        -------
        state : ndarray
            Array representation of the cube with size 6 x n x n.
        """
        state = np.empty((6, self.n, self.n), dtype=np.uint8)

        for i in range(6):
            state[i] = i

        return state

    def get_possible_moves(self) -> list[str]:
        """Get the list of possible moves on a given cube.

        Returns
        -------
        possible_moves : list[str]
            List containing possible moves on a given cube.
        """
        possible_moves = [
            "F",
            "R",
            "U",
            "B",
            "L",
            "D",
            "F'",
            "R'",
            "U'",
            "B'",
            "L'",
            "D'",
            "F2",
            "R2",
            "U2",
            "B2",
            "L2",
            "D2",
        ]

        if self.n > 3:
            two_layer_moves = [
                "Fw",
                "Rw",
                "Uw",
                "Bw",
                "Lw",
                "Dw",
                "Fw'",
                "Rw'",
                "Uw'",
                "Bw'",
                "Lw'",
                "Dw'",
                "Fw2",
                "Rw2",
                "Uw2",
                "Bw2",
                "Lw2",
                "Dw2",
            ]
            possible_moves.extend(two_layer_moves)

        if self.n > 5:
            three_layer_moves = [
                "3Fw",
                "3Rw",
                "3Uw",
                "3Bw",
                "3Lw",
                "3Dw",
                "3Fw'",
                "3Rw'",
                "3Uw'",
                "3Bw'",
                "3Lw'",
                "3Dw'",
                "3Fw2",
                "3Rw2",
                "3Uw2",
                "3Bw2",
                "3Lw2",
                "3Dw2",
            ]
            possible_moves.extend(three_layer_moves)

        return possible_moves

    def is_solved(self) -> bool:
        """Check if cube is solved.

        Returns
        -------
        bool
            Whether the cube is solved.
        """
        return np.all(self.state == self.make_cube_state())

    def is_in_g1(self) -> bool:
        """Check if cube is in G1 state (all elements corerctly oriented and all E-slice edges are on E-slice).

        Returns
        -------
        bool
            Whether the cube is in G1 state.
        """
        return self.g1_state == "00000000000000000000000011110000"

    def solve(self) -> None:
        """Reset the cube to solved state."""
        self.state = self.make_cube_state()
        self.EO = np.zeros(12).astype(int)
        self.CO = np.zeros(8).astype(int)
        self.ESEP = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]).astype(int)
        self.g1_state = (
            "".join([str(i) for i in self.EO])
            + "".join([str(i) for i in self.CO])
            + "".join([str(i) for i in self.ESEP])
        )

    def state_to_str(self) -> str:
        """Get the cube state in string form.

        Returns
        -------
        str
            String of the cube in the same order as flattened array.
        """
        flatten_state = self.state.flatten()

        return "".join(flatten_state.astype(str))

    def rotate_face(self, face: str, clockwise: bool) -> None:
        """Rotate a face 90 degrees.

        Parameters
        ----------
        face : str
            Face signature.
        clockwise : bool
            Whether to turn the face clockwise or not.
        """
        self.state[self.faces[face]] = np.rot90(self.state[self.faces[face]], -1 if clockwise else 1)

    def rotate_adjacent_edges(self, face: str, number_of_edges: int, clockwise: bool) -> None:
        """Rotate adjacent edges 90 degrees.

        Parameters
        ----------
        face : str
            Face signature.
        number_of_edges : int
            Number of adjacent edges to rotate.
        clockwise : bool
            Whether to turn the face clockwise or not.
        """
        new_state = copy.deepcopy(self.state)

        if face == "U":
            if clockwise:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["F"]][edge],
                        new_state[self.faces["R"]][edge],
                        new_state[self.faces["B"]][edge],
                        new_state[self.faces["L"]][edge],
                    ) = (
                        self.state[self.faces["R"]][edge],
                        self.state[self.faces["B"]][edge],
                        self.state[self.faces["L"]][edge],
                        self.state[self.faces["F"]][edge],
                    )
            else:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["F"]][edge],
                        new_state[self.faces["R"]][edge],
                        new_state[self.faces["B"]][edge],
                        new_state[self.faces["L"]][edge],
                    ) = (
                        self.state[self.faces["L"]][edge],
                        self.state[self.faces["F"]][edge],
                        self.state[self.faces["R"]][edge],
                        self.state[self.faces["B"]][edge],
                    )
        elif face == "D":
            if clockwise:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["F"]][-(edge + 1)],
                        new_state[self.faces["R"]][-(edge + 1)],
                        new_state[self.faces["B"]][-(edge + 1)],
                        new_state[self.faces["L"]][-(edge + 1)],
                    ) = (
                        self.state[self.faces["L"]][-(edge + 1)],
                        self.state[self.faces["F"]][-(edge + 1)],
                        self.state[self.faces["R"]][-(edge + 1)],
                        self.state[self.faces["B"]][-(edge + 1)],
                    )
            else:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["F"]][-(edge + 1)],
                        new_state[self.faces["R"]][-(edge + 1)],
                        new_state[self.faces["B"]][-(edge + 1)],
                        new_state[self.faces["L"]][-(edge + 1)],
                    ) = (
                        self.state[self.faces["R"]][-(edge + 1)],
                        self.state[self.faces["B"]][-(edge + 1)],
                        self.state[self.faces["L"]][-(edge + 1)],
                        self.state[self.faces["F"]][-(edge + 1)],
                    )
        elif face == "L":
            if clockwise:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][:, edge],
                        new_state[self.faces["F"]][:, edge],
                        new_state[self.faces["D"]][:, edge],
                        new_state[self.faces["B"]][:, -(edge + 1)],
                    ) = (
                        self.state[self.faces["B"]][:, -(edge + 1)][::-1],
                        self.state[self.faces["U"]][:, edge],
                        self.state[self.faces["F"]][:, edge],
                        self.state[self.faces["D"]][:, edge][::-1],
                    )
            else:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][:, edge],
                        new_state[self.faces["F"]][:, edge],
                        new_state[self.faces["D"]][:, edge],
                        new_state[self.faces["B"]][:, -(edge + 1)],
                    ) = (
                        self.state[self.faces["F"]][:, edge],
                        self.state[self.faces["D"]][:, edge],
                        self.state[self.faces["B"]][:, -(edge + 1)][::-1],
                        self.state[self.faces["U"]][:, edge][::-1],
                    )
        elif face == "R":
            if clockwise:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][:, -(edge + 1)],
                        new_state[self.faces["F"]][:, -(edge + 1)],
                        new_state[self.faces["D"]][:, -(edge + 1)],
                        new_state[self.faces["B"]][:, edge],
                    ) = (
                        self.state[self.faces["F"]][:, -(edge + 1)],
                        self.state[self.faces["D"]][:, -(edge + 1)],
                        self.state[self.faces["B"]][:, edge][::-1],
                        self.state[self.faces["U"]][:, -(edge + 1)][::-1],
                    )
            else:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][:, -(edge + 1)],
                        new_state[self.faces["F"]][:, -(edge + 1)],
                        new_state[self.faces["D"]][:, -(edge + 1)],
                        new_state[self.faces["B"]][:, edge],
                    ) = (
                        self.state[self.faces["B"]][:, edge][::-1],
                        self.state[self.faces["U"]][:, -(edge + 1)],
                        self.state[self.faces["F"]][:, -(edge + 1)],
                        self.state[self.faces["D"]][:, -(edge + 1)][::-1],
                    )
        elif face == "F":
            if clockwise:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][-(edge + 1), :],
                        new_state[self.faces["R"]][:, edge],
                        new_state[self.faces["D"]][edge, :],
                        new_state[self.faces["L"]][:, -(edge + 1)],
                    ) = (
                        self.state[self.faces["L"]][:, -(edge + 1)][::-1],
                        self.state[self.faces["U"]][-(edge + 1), :],
                        self.state[self.faces["R"]][:, edge][::-1],
                        self.state[self.faces["D"]][edge, :],
                    )
            else:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][-(edge + 1), :],
                        new_state[self.faces["R"]][:, edge],
                        new_state[self.faces["D"]][edge, :],
                        new_state[self.faces["L"]][:, -(edge + 1)],
                    ) = (
                        self.state[self.faces["R"]][:, edge],
                        self.state[self.faces["D"]][edge, :][::-1],
                        self.state[self.faces["L"]][:, -(edge + 1)],
                        self.state[self.faces["U"]][-(edge + 1), :][::-1],
                    )
        elif face == "B":
            if clockwise:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][edge, :],
                        new_state[self.faces["R"]][:, -(edge + 1)],
                        new_state[self.faces["D"]][-(edge + 1), :],
                        new_state[self.faces["L"]][:, edge],
                    ) = (
                        self.state[self.faces["R"]][:, -(edge + 1)],
                        self.state[self.faces["D"]][-(edge + 1), :][::-1],
                        self.state[self.faces["L"]][:, edge],
                        self.state[self.faces["U"]][edge, :][::-1],
                    )
            else:
                for edge in range(number_of_edges):
                    (
                        new_state[self.faces["U"]][edge, :],
                        new_state[self.faces["R"]][:, -(edge + 1)],
                        new_state[self.faces["D"]][-(edge + 1), :],
                        new_state[self.faces["L"]][:, edge],
                    ) = (
                        self.state[self.faces["L"]][:, edge][::-1],
                        self.state[self.faces["U"]][edge, :],
                        self.state[self.faces["R"]][:, -(edge + 1)][::-1],
                        self.state[self.faces["D"]][-(edge + 1), :],
                    )

        self.state = new_state

    def apply_move(self, move: str) -> None:
        """Apply a single face rotation to the cube state.

        Parameters
        ----------
        move : str
            Move in standard WCA notation (up to three layer moves).
        """
        if move.endswith("2"):
            self.apply_move(move[:-1])
            self.apply_move(move[:-1])
            return None

        if move.endswith("'"):
            clockwise = False

        else:
            clockwise = True

        number_of_edges = 1
        if "w" in move:
            number_of_edges = 2

        if move.startswith("3"):
            number_of_edges = 3

        face = "".join(char for char in move if char.isupper())

        self.rotate_face(face, clockwise)
        self.rotate_adjacent_edges(face, number_of_edges, clockwise)
        self.update_g1(face, clockwise)

    def update_g1(self, face: str, clockwise: bool) -> None:
        """
        Update G1 state depending on the move that is applied.
        This includes updating E-slice edge permutation, edge orientation and corner orientation.

        Parameters
        ----------
        face : str
            Face signature.
        clockwise : bool
            Whether to turn the face clockwise or not.
        """
        
        new_ESEP = copy.deepcopy(self.ESEP)
        new_CO = copy.deepcopy(self.CO)
        new_EO = copy.deepcopy(self.EO)

        if face == "U":
            if clockwise:
                (new_ESEP[0], new_ESEP[1], new_ESEP[2], new_ESEP[3]) = (
                    self.ESEP[3],
                    self.ESEP[0],
                    self.ESEP[1],
                    self.ESEP[2],
                )
                (new_CO[0], new_CO[1], new_CO[2], new_CO[3]) = (self.CO[3], self.CO[0], self.CO[1], self.CO[2])
                (new_EO[0], new_EO[1], new_EO[2], new_EO[3]) = (self.EO[3], self.EO[0], self.EO[1], self.EO[2])
            else:
                (new_ESEP[0], new_ESEP[1], new_ESEP[2], new_ESEP[3]) = (
                    self.ESEP[1],
                    self.ESEP[2],
                    self.ESEP[3],
                    self.ESEP[0],
                )
                (new_CO[0], new_CO[1], new_CO[2], new_CO[3]) = (self.CO[1], self.CO[2], self.CO[3], self.CO[0])
                (new_EO[0], new_EO[1], new_EO[2], new_EO[3]) = (self.EO[1], self.EO[2], self.EO[3], self.EO[0])
        elif face == "D":
            if clockwise:
                (new_ESEP[8], new_ESEP[9], new_ESEP[10], new_ESEP[11]) = (
                    self.ESEP[11],
                    self.ESEP[8],
                    self.ESEP[9],
                    self.ESEP[10],
                )
                (new_CO[4], new_CO[5], new_CO[6], new_CO[7]) = (self.CO[7], self.CO[4], self.CO[5], self.CO[6])
                (new_EO[8], new_EO[9], new_EO[10], new_EO[11]) = (self.EO[11], self.EO[8], self.EO[9], self.EO[10])
            else:
                (new_ESEP[8], new_ESEP[9], new_ESEP[10], new_ESEP[11]) = (
                    self.ESEP[9],
                    self.ESEP[10],
                    self.ESEP[11],
                    self.ESEP[8],
                )
                (new_CO[4], new_CO[5], new_CO[6], new_CO[7]) = (self.CO[5], self.CO[6], self.CO[7], self.CO[4])
                (new_EO[8], new_EO[9], new_EO[10], new_EO[11]) = (self.EO[9], self.EO[10], self.EO[11], self.EO[8])
        elif face == "L":
            if clockwise:
                (new_ESEP[3], new_ESEP[6], new_ESEP[11], new_ESEP[7]) = (
                    self.ESEP[7],
                    self.ESEP[3],
                    self.ESEP[6],
                    self.ESEP[11],
                )
                (new_CO[2], new_CO[7], new_CO[6], new_CO[3]) = (
                    (self.CO[3] + 1) % 3,
                    (self.CO[2] + 2) % 3,
                    (self.CO[7] + 1) % 3,
                    (self.CO[6] + 2) % 3,
                )
                (new_EO[3], new_EO[6], new_EO[11], new_EO[7]) = (self.EO[7], self.EO[3], self.EO[6], self.EO[11])
            else:
                (new_ESEP[3], new_ESEP[6], new_ESEP[11], new_ESEP[7]) = (
                    self.ESEP[6],
                    self.ESEP[11],
                    self.ESEP[7],
                    self.ESEP[3],
                )
                (new_CO[2], new_CO[7], new_CO[6], new_CO[3]) = (
                    (self.CO[7] + 1) % 3,
                    (self.CO[6] + 2) % 3,
                    (self.CO[3] + 1) % 3,
                    (self.CO[2] + 2) % 3,
                )
                (new_EO[3], new_EO[6], new_EO[11], new_EO[7]) = (self.EO[6], self.EO[11], self.EO[7], self.EO[3])
        elif face == "R":
            if clockwise:
                (new_ESEP[1], new_ESEP[4], new_ESEP[9], new_ESEP[5]) = (
                    self.ESEP[5],
                    self.ESEP[1],
                    self.ESEP[4],
                    self.ESEP[9],
                )
                (new_CO[0], new_CO[5], new_CO[4], new_CO[1]) = (
                    (self.CO[1] + 1) % 3,
                    (self.CO[0] + 2) % 3,
                    (self.CO[5] + 1) % 3,
                    (self.CO[4] + 2) % 3,
                )
                (new_EO[1], new_EO[4], new_EO[9], new_EO[5]) = (self.EO[5], self.EO[1], self.EO[4], self.EO[9])
            else:
                (new_ESEP[1], new_ESEP[4], new_ESEP[9], new_ESEP[5]) = (
                    self.ESEP[4],
                    self.ESEP[9],
                    self.ESEP[5],
                    self.ESEP[1],
                )
                (new_CO[0], new_CO[5], new_CO[4], new_CO[1]) = (
                    (self.CO[5] + 1) % 3,
                    (self.CO[4] + 2) % 3,
                    (self.CO[1] + 1) % 3,
                    (self.CO[0] + 2) % 3,
                )
                (new_EO[1], new_EO[4], new_EO[9], new_EO[5]) = (self.EO[4], self.EO[9], self.EO[5], self.EO[1])
        elif face == "F":
            if clockwise:
                (new_ESEP[2], new_ESEP[5], new_ESEP[8], new_ESEP[6]) = (
                    self.ESEP[6],
                    self.ESEP[2],
                    self.ESEP[5],
                    self.ESEP[8],
                )
                (new_CO[1], new_CO[4], new_CO[7], new_CO[2]) = (
                    (self.CO[2] + 1) % 3,
                    (self.CO[1] + 2) % 3,
                    (self.CO[4] + 1) % 3,
                    (self.CO[7] + 2) % 3,
                )
                (new_EO[2], new_EO[5], new_EO[8], new_EO[6]) = (
                    (self.EO[6] + 1) % 2,
                    (self.EO[2] + 1) % 2,
                    (self.EO[5] + 1) % 2,
                    (self.EO[8] + 1) % 2,
                )
            else:
                (new_ESEP[2], new_ESEP[5], new_ESEP[8], new_ESEP[6]) = (
                    self.ESEP[5],
                    self.ESEP[8],
                    self.ESEP[6],
                    self.ESEP[2],
                )
                (new_CO[1], new_CO[4], new_CO[7], new_CO[2]) = (
                    (self.CO[4] + 1) % 3,
                    (self.CO[7] + 2) % 3,
                    (self.CO[2] + 1) % 3,
                    (self.CO[1] + 2) % 3,
                )
                (new_EO[2], new_EO[5], new_EO[8], new_EO[6]) = (
                    (self.EO[5] + 1) % 2,
                    (self.EO[8] + 1) % 2,
                    (self.EO[6] + 1) % 2,
                    (self.EO[2] + 1) % 2,
                )
        elif face == "B":
            if clockwise:
                (new_ESEP[0], new_ESEP[7], new_ESEP[10], new_ESEP[4]) = (
                    self.ESEP[4],
                    self.ESEP[0],
                    self.ESEP[7],
                    self.ESEP[10],
                )
                (new_CO[3], new_CO[6], new_CO[5], new_CO[0]) = (
                    (self.CO[0] + 1) % 3,
                    (self.CO[3] + 2) % 3,
                    (self.CO[6] + 1) % 3,
                    (self.CO[5] + 2) % 3,
                )
                (new_EO[0], new_EO[7], new_EO[10], new_EO[4]) = (
                    (self.EO[4] + 1) % 2,
                    (self.EO[0] + 1) % 2,
                    (self.EO[7] + 1) % 2,
                    (self.EO[10] + 1) % 2,
                )
            else:
                (new_ESEP[0], new_ESEP[7], new_ESEP[10], new_ESEP[4]) = (
                    self.ESEP[7],
                    self.ESEP[10],
                    self.ESEP[4],
                    self.ESEP[0],
                )
                (new_CO[3], new_CO[6], new_CO[5], new_CO[0]) = (
                    (self.CO[6] + 1) % 3,
                    (self.CO[5] + 2) % 3,
                    (self.CO[0] + 1) % 3,
                    (self.CO[3] + 2) % 3,
                )
                (new_EO[0], new_EO[7], new_EO[10], new_EO[4]) = (
                    (self.EO[7] + 1) % 2,
                    (self.EO[10] + 1) % 2,
                    (self.EO[4] + 1) % 2,
                    (self.EO[0] + 1) % 2,
                )

        self.ESEP = new_ESEP
        self.CO = new_CO
        self.EO = new_EO
        self.g1_state = (
            "".join([str(i) for i in self.EO])
            + "".join([str(i) for i in self.CO])
            + "".join([str(i) for i in self.ESEP])
        )

    def generate_scramble(self, number_of_moves: int = 18) -> list[str]:
        """Generate a random scramble sequence in standard WCA notation.

        Parameters
        ----------
        number_of_moves : int, default=18
            Number of moves in generated scramble.

        Returns
        -------
        scramble : list[str]
            List of moves in standard WCA notation.
        """
        scramble = [np.random.choice(self.possible_moves)]

        while len(scramble) < number_of_moves:
            previous_move = scramble[-1]
            next_move = np.random.choice(self.possible_moves)

            previous_face = "".join(char for char in previous_move if char.isupper())
            next_face = "".join(char for char in next_move if char.isupper())

            previous_wide = previous_move.find("w")
            next_wide = next_move.find("w")

            if previous_face != next_face or previous_wide != next_wide:
                scramble.append(next_move)

        return scramble

    def execute_scramble(self, scramble: list[str]) -> None:
        """Execute a given scramble sequence.

        Parameters
        ----------
        scramble : list[str]
            List of moves in standard WCA notation.
        """
        for move in scramble:
            self.apply_move(move)

    def _palette(self) -> list[str]:
        """Get the sticker colors ordered by sticker value (U, D, L, R, F, B).

        Returns
        -------
        list[str]
            Hex colors indexed by the numbers stored in the cube state.
        """
        return [self.color_to_rgb[self.color[i]] for i in range(6)]

    def draw_cube_2D(self) -> Figure:
        """Create a 2D cube visualisation (unfolded net).

        Returns
        -------
        fig : Figure
            2D representation of a cube.
        """
        n = self.n
        gaps = np.full((n, n), np.nan)

        def face(name: str) -> NDArray[np.float64]:
            return self.state[self.faces[name]].astype(float)

        net = np.block([[gaps, face("U"), gaps, gaps], [face("L"), face("F"), face("R"), face("B")], [gaps, face("D"), gaps, gaps]])

        colorscale = []
        for i, color in enumerate(self._palette()):
            colorscale += [[i / 6, color], [(i + 1) / 6, color]]

        face_positions = [(0, n), (n, 0), (n, n), (n, 2 * n), (n, 3 * n), (2 * n, n)]
        outlines = [
            dict(
                type="rect",
                x0=c0 - 0.5,
                y0=r0 - 0.5,
                x1=c0 + n - 0.5,
                y1=r0 + n - 0.5,
                line=dict(color=BODY_COLOR, width=4),
                layer="above",
            )
            for r0, c0 in face_positions
        ]

        fig = go.Figure(
            go.Heatmap(
                z=net,
                colorscale=colorscale,
                zmin=-0.5,
                zmax=5.5,
                showscale=False,
                xgap=3,
                ygap=3,
                hoverongaps=False,
                hoverinfo="skip",
            )
        )
        fig.update_layout(
            shapes=outlines,
            margin=dict(l=8, r=8, t=8, b=8),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            uirevision="cube",
        )
        fig.update_xaxes(visible=False, fixedrange=True, constrain="domain")
        fig.update_yaxes(visible=False, fixedrange=True, autorange="reversed", scaleanchor="x")

        return fig

    def draw_cube_3D(self) -> Figure:
        """Create a 3D cube visualisation.

        The whole cube is drawn with two traces: a dark cube body and one mesh holding every sticker.
        The gaps between the inset stickers show the body, so no border lines are needed.

        Returns
        -------
        fig : Figure
            3D representation of a cube.
        """
        n = self.n
        palette = self._palette()
        x, y, z, i, j, k, order = _sticker_geometry(n)

        sticker_colors = []
        for face, row, col in order:
            color = palette[self.state[face, row, col]]
            sticker_colors += [color, color]

        stickers = go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            facecolor=sticker_colors,
            flatshading=True,
            lighting=dict(ambient=0.8, diffuse=0.45, specular=0.1, roughness=0.8, fresnel=0.0),
            hoverinfo="skip",
            showlegend=False,
        )

        bx, by, bz, bi, bj, bk = _body_geometry(n)
        body = go.Mesh3d(
            x=bx,
            y=by,
            z=bz,
            i=bi,
            j=bj,
            k=bk,
            color=BODY_COLOR,
            flatshading=True,
            lighting=dict(ambient=0.9, diffuse=0.2, specular=0.0),
            hoverinfo="skip",
            showlegend=False,
        )

        axis = dict(visible=False, range=[-n / 2 - 0.8, n / 2 + 0.8])
        fig = go.Figure(data=[body, stickers])
        fig.update_layout(
            scene=dict(
                xaxis=axis,
                yaxis=axis,
                zaxis=axis,
                aspectmode="cube",
                camera=dict(eye=CAMERA_EYE, up=dict(x=0, y=0, z=1), projection=dict(type="perspective")),
            ),
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            uirevision="cube",
        )

        return fig


# Look of the 3D cube
BODY_COLOR = "#0d0f14"
STICKER_SCALE = 0.9
BODY_INSET = 0.04
CAMERA_EYE = dict(x=-1.35, y=1.5, z=1.15)

# (normal, u direction, v direction) of each face in the order U, D, L, R, F, B
_FACE_DEFS = {
    0: (np.array([0, 0, 1]), np.array([1, 0, 0]), np.array([0, 1, 0])),
    1: (np.array([0, 0, -1]), np.array([1, 0, 0]), np.array([0, -1, 0])),
    2: (np.array([1, 0, 0]), np.array([0, -1, 0]), np.array([0, 0, -1])),
    3: (np.array([-1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, -1])),
    4: (np.array([0, 1, 0]), np.array([1, 0, 0]), np.array([0, 0, -1])),
    5: (np.array([0, -1, 0]), np.array([-1, 0, 0]), np.array([0, 0, -1])),
}


@lru_cache(maxsize=None)
def _sticker_geometry(n: int) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int], list[tuple[int, int, int]]]:
    """Build the sticker mesh of an n x n cube (it does not depend on the colors).

    Parameters
    ----------
    n : int
        Number of cube layers.

    Returns
    -------
    x, y, z, i, j, k, order : tuple
        Vertex coordinates, triangle indices and the (face, row, column) of every sticker in mesh order.
    """
    vertices = []
    i, j, k, order = [], [], [], []

    for face in range(6):
        normal, u_dir, v_dir = _FACE_DEFS[face]
        for u in range(n):
            for v in range(n):
                center = normal * (n / 2) + u_dir * -(u - (n - 1) / 2) + v_dir * (v - (n - 1) / 2)
                half_u, half_v = u_dir * STICKER_SCALE / 2, v_dir * STICKER_SCALE / 2

                base = len(vertices)
                vertices += [center - half_u - half_v, center + half_u - half_v, center + half_u + half_v, center - half_u + half_v]
                i += [base, base]
                j += [base + 1, base + 2]
                k += [base + 2, base + 3]
                order.append((face, v, u))

    x, y, z = (list(map(float, axis)) for axis in zip(*vertices))

    return x, y, z, i, j, k, order


@lru_cache(maxsize=None)
def _body_geometry(n: int) -> tuple[list[float], list[float], list[float], list[int], list[int], list[int]]:
    """Build the dark cube body that sits just behind the stickers.

    Parameters
    ----------
    n : int
        Number of cube layers.

    Returns
    -------
    x, y, z, i, j, k : tuple
        Vertex coordinates and triangle indices of a cube.
    """
    h = n / 2 - BODY_INSET
    corners = [(sx * h, sy * h, sz * h) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]

    i, j, k = [], [], []
    for a, b, c, d in quads:
        i += [a, a]
        j += [b, c]
        k += [c, d]

    x, y, z = (list(axis) for axis in zip(*corners))

    return x, y, z, i, j, k
