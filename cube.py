import numpy as np
import copy
import plotly.graph_objects as go
import plotly.express as px
from enum import Enum, IntEnum, auto
import random


class Face(IntEnum):
    U = 0
    D = 1
    L = 2
    R = 3
    F = 4
    B = 5


class Color(Enum):
    WHITE = 0
    YELLOW = auto()
    ORANGE = auto()
    RED = auto()
    GREEN = auto()
    BLUE = auto()


COL_TO_RGB = {
    Color.WHITE: "rgb(255, 255, 255)",
    Color.YELLOW: "rgb(255, 255, 0)",
    Color.ORANGE: "rgb(255, 165, 0)",
    Color.RED: "rgb(255, 0, 0)",
    Color.GREEN: "rgb(0, 255, 0)",
    Color.BLUE: "rgb(0, 0, 255)",
}


class Cube:
    def __init__(self, n=3):
        self.n = n
        self.state = self.make_cube_state(n)

    def make_cube_state(self, n=3):
        """Initialize cube state as a 3D array of face colors."""
        # Order: U, D, L, R, F, B
        state = []
        for color in Color:
            state.append(np.full((n, n), color.value))
        return state

    def rotate_face(self, face_array, clockwise=True):
        """Rotate a face 90 degrees."""
        return np.rot90(face_array, -1 if clockwise else 1)

    def apply_move(self, move, clockwise=True):
        """Apply a single face rotation to the cube state."""
        new_state = copy.deepcopy(self.state)

        if move == "U":
            new_state[Face.U] = self.rotate_face(new_state[Face.U], clockwise)
            if clockwise:
                (
                    new_state[Face.F][0],
                    new_state[Face.R][0],
                    new_state[Face.B][0],
                    new_state[Face.L][0],
                ) = (
                    self.state[Face.R][0],
                    self.state[Face.B][0],
                    self.state[Face.L][0],
                    self.state[Face.F][0],
                )
            else:
                (
                    new_state[Face.F][0],
                    new_state[Face.R][0],
                    new_state[Face.B][0],
                    new_state[Face.L][0],
                ) = (
                    self.state[Face.L][0],
                    self.state[Face.F][0],
                    self.state[Face.R][0],
                    self.state[Face.B][0],
                )
        elif move == "D":
            new_state[Face.D] = self.rotate_face(new_state[Face.D], clockwise)
            if clockwise:
                (
                    new_state[Face.F][-1],
                    new_state[Face.R][-1],
                    new_state[Face.B][-1],
                    new_state[Face.L][-1],
                ) = (
                    self.state[Face.L][-1],
                    self.state[Face.F][-1],
                    self.state[Face.R][-1],
                    self.state[Face.B][-1],
                )
            else:
                (
                    new_state[Face.F][-1],
                    new_state[Face.R][-1],
                    new_state[Face.B][-1],
                    new_state[Face.L][-1],
                ) = (
                    self.state[Face.R][-1],
                    self.state[Face.B][-1],
                    self.state[Face.L][-1],
                    self.state[Face.F][-1],
                )
        elif move == "L":
            new_state[Face.L] = self.rotate_face(new_state[Face.L], clockwise)
            if clockwise:
                (
                    new_state[Face.U][:, 0],
                    new_state[Face.F][:, 0],
                    new_state[Face.D][:, 0],
                    new_state[Face.B][:, -1],
                ) = (
                    self.state[Face.B][:, -1][::-1],
                    self.state[Face.U][:, 0],
                    self.state[Face.F][:, 0],
                    self.state[Face.D][:, 0][::-1],
                )
            else:
                (
                    new_state[Face.U][:, 0],
                    new_state[Face.F][:, 0],
                    new_state[Face.D][:, 0],
                    new_state[Face.B][:, -1],
                ) = (
                    self.state[Face.F][:, 0],
                    self.state[Face.D][:, 0],
                    self.state[Face.B][:, -1][::-1],
                    self.state[Face.U][:, 0][::-1],
                )
        elif move == "R":
            new_state[Face.R] = self.rotate_face(new_state[Face.R], clockwise)
            if clockwise:
                (
                    new_state[Face.U][:, -1],
                    new_state[Face.F][:, -1],
                    new_state[Face.D][:, -1],
                    new_state[Face.B][:, 0],
                ) = (
                    self.state[Face.F][:, -1],
                    self.state[Face.D][:, -1],
                    self.state[Face.B][:, 0][::-1],
                    self.state[Face.U][:, -1][::-1],
                )
            else:
                (
                    new_state[Face.U][:, -1],
                    new_state[Face.F][:, -1],
                    new_state[Face.D][:, -1],
                    new_state[Face.B][:, 0],
                ) = (
                    self.state[Face.B][:, 0][::-1],
                    self.state[Face.U][:, -1],
                    self.state[Face.F][:, -1],
                    self.state[Face.D][:, -1][::-1],
                )
        elif move == "F":
            new_state[Face.F] = self.rotate_face(new_state[Face.F], clockwise)
            if clockwise:
                (
                    new_state[Face.U][-1, :],
                    new_state[Face.R][:, 0],
                    new_state[Face.D][0, :],
                    new_state[Face.L][:, -1],
                ) = (
                    self.state[Face.L][:, -1][::-1],
                    self.state[Face.U][-1, :],
                    self.state[Face.R][:, 0][::-1],
                    self.state[Face.D][0, :],
                )
            else:
                (
                    new_state[Face.U][-1, :],
                    new_state[Face.R][:, 0],
                    new_state[Face.D][0, :],
                    new_state[Face.L][:, -1],
                ) = (
                    self.state[Face.R][:, 0],
                    self.state[Face.D][0, :][::-1],
                    self.state[Face.L][:, -1],
                    self.state[Face.U][-1, :][::-1],
                )
        elif move == "B":
            new_state[Face.B] = self.rotate_face(new_state[Face.B], clockwise)
            if clockwise:
                (
                    new_state[Face.U][0, :],
                    new_state[Face.R][:, -1],
                    new_state[Face.D][-1, :],
                    new_state[Face.L][:, 0],
                ) = (
                    self.state[Face.R][:, -1],
                    self.state[Face.D][-1, :][::-1],
                    self.state[Face.L][:, 0],
                    self.state[Face.U][0, :][::-1],
                )
            else:
                (
                    new_state[Face.U][0, :],
                    new_state[Face.R][:, -1],
                    new_state[Face.D][-1, :],
                    new_state[Face.L][:, 0],
                ) = (
                    self.state[Face.L][:, 0][::-1],
                    self.state[Face.U][0, :],
                    self.state[Face.R][:, -1][::-1],
                    self.state[Face.D][-1, :],
                )

        self.state = new_state

    # silly goofy ahh implementation without 180 degrees turns and no move repetition
    # TODO: improve this

    def generate_scramble(self, n_moves=20) -> list[tuple[Face, bool]]:
        """Generate a random scramble sequence."""
        scramble = []
        for _ in range(n_moves):
            move = random.choice([Face.U, Face.D, Face.L, Face.R, Face.F, Face.B])
            clockwise = random.choice([True, False])
            scramble.append((move, clockwise))
        return scramble
    
    def execute_scramble(self, scramble: list[tuple[Face, bool]]):
        """Execute a given scramble sequence."""
        for move, clockwise in scramble:
            self.apply_move(move.name, clockwise)

    def draw_cube(self):
        nones = np.array([[None] * self.n] * self.n)
        row_1 = np.concatenate([nones, self.state[Face.U], nones, nones], axis=1)
        row_2 = np.concatenate(
            [
                self.state[Face.L],
                self.state[Face.F],
                self.state[Face.R],
                self.state[Face.B],
            ],
            axis=1,
        )
        row_3 = np.concatenate([nones, self.state[Face.D], nones, nones], axis=1)
        net = np.concatenate([row_1, row_2, row_3], axis=0)
        fig = px.imshow(
            net,
            color_continuous_scale=[
                COL_TO_RGB[Color.WHITE],
                COL_TO_RGB[Color.YELLOW],
                COL_TO_RGB[Color.ORANGE],
                COL_TO_RGB[Color.RED],
                COL_TO_RGB[Color.GREEN],
                COL_TO_RGB[Color.BLUE],
            ],
            zmin=0,
            zmax=5,
        ).update_layout(coloraxis_showscale=False)
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
        return fig
