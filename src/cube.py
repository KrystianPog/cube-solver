import numpy as np
import copy
import plotly.graph_objects as go
import plotly.express as px

from numpy.typing import NDArray


class Cube:
    def __init__(self, n: int = 3) -> None:
        """Initialize a Cube.

        Parameters
        ----------
        n : int
            Number of cube layers.
        """
        self.n = n
        self.state = self.make_cube_state()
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
            "white": "rgb(255, 255, 255)",
            "yellow": "rgb(255, 255, 0)",
            "orange": "rgb(255, 165, 0)",
            "red": "rgb(255, 0, 0)",
            "green": "rgb(0, 255, 0)",
            "blue": "rgb(0, 0, 255)",
        }

    def make_cube_state(self) -> NDArray[np.uint8]:
        """Initialize cube state as a 3D array of face colors."""
        # Order: U, D, L, R, F, B
        state = np.empty((6, self.n, self.n), dtype=np.uint8)

        for i in range(6):
            state[i] = i

        return state

    def rotate_face(self, face: str, clockwise: bool) -> None:
        """Rotate a face 90 degrees."""
        self.state[self.faces[face]] = np.rot90(self.state[self.faces[face]], -1 if clockwise else 1)

    def rotate_edge(self, face: str, number_of_edges: int, clockwise: bool) -> None:
        """Rotate an edge 90 degrees."""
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
        """Apply a single face rotation to the cube state."""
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
        self.rotate_edge(face, number_of_edges, clockwise)

    def generate_scramble(self, n_moves: int = 20) -> list[str]:
        """Generate a random scramble sequence."""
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

        scramble = np.random.choice(possible_moves, size=n_moves)

        return scramble
    
    def execute_scramble(self, scramble: list[str]) -> None:
        """Execute a given scramble sequence."""
        for move in scramble:
            self.apply_move(move)

    def draw_cube_2D(self):
        """Create a 2D cube visualisation."""
        nones = np.array([[None] * self.n] * self.n)
        row_1 = np.concatenate([nones, self.state[self.faces["U"]], nones, nones], axis=1)
        row_2 = np.concatenate(
            [
                self.state[self.faces["L"]],
                self.state[self.faces["F"]],
                self.state[self.faces["R"]],
                self.state[self.faces["B"]],
            ],
            axis=1,
        )
        row_3 = np.concatenate([nones, self.state[self.faces["D"]], nones, nones], axis=1)
        net = np.concatenate([row_1, row_2, row_3], axis=0)
        fig = px.imshow(
            net,
            color_continuous_scale=[
                self.color_to_rgb[self.color[0]],
                self.color_to_rgb[self.color[1]],
                self.color_to_rgb[self.color[2]],
                self.color_to_rgb[self.color[3]],
                self.color_to_rgb[self.color[4]],
                self.color_to_rgb[self.color[5]],
            ],
            zmin=0,
            zmax=5,
        ).update_layout(coloraxis_showscale=False)
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
        return fig

    def create_square(self, center, u_vec, v_vec, color):
        """Create a flat square in 3D space."""
        corners = [
            center - u_vec / 2 - v_vec / 2,
            center + u_vec / 2 - v_vec / 2,
            center + u_vec / 2 + v_vec / 2,
            center - u_vec / 2 + v_vec / 2
        ]
        x, y, z = zip(*corners)

        return go.Mesh3d(
                    x=x, y=y, z=z,
                    i=[0, 0], j=[1, 2], k=[2, 3],
                    color=color,
                    opacity=1.0,
                    flatshading=True,
                    showscale=False
                    ), corners
    
    def create_border_lines(self, corners):
        """Create black border lines for a square using Scatter3d."""
        x, y, z = zip(*corners)
        # Close the loop by repeating the first point
        x += (x[0],)
        y += (y[0],)
        z += (z[0],)
        return go.Scatter3d(
                        x=x, y=y, z=z,
                        mode='lines',
                        line=dict(color='black', width=6),
                        hoverinfo='none',
                        showlegend=False
                        )
    
    def draw_cube_3D(self):
        """Create a 3D cube visualisation."""
        # Face definitions: (normal vector, u direction, v direction)
        face_defs = {
            0: (np.array([0, 0, 1]), np.array([1, 0, 0]), np.array([0, 1, 0])),    # Up
            1: (np.array([0, 0, -1]), np.array([1, 0, 0]), np.array([0, -1, 0])),  # Down
            2: (np.array([1, 0, 0]), np.array([0, -1, 0]), np.array([0, 0, -1])),  # Left
            3: (np.array([-1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, -1])),  # Right
            4: (np.array([0, 1, 0]), np.array([1, 0, 0]), np.array([0, 0, -1])),   # Front
            5: (np.array([0, -1, 0]), np.array([-1, 0, 0]), np.array([0, 0, -1])), # Back
        }

        fig_data = []

        # Build cube stickers and borders
        for face in range(6):
            normal, u_dir, v_dir = face_defs[face]
            for i in range(self.n):
                for j in range(self.n):
                    offset_u = -(i - (self.n - 1) / 2)
                    offset_v = (j - (self.n - 1) / 2)
                    center = normal * (self.n / 2) + u_dir * offset_u + v_dir * offset_v

                    # Create sticker and get its corners
                    sticker_mesh, corners = self.create_square(center, u_dir, v_dir, self.color_to_rgb[self.color[self.state[face, j, i]]])
                    fig_data.append(sticker_mesh)

                    # Add black border lines
                    fig_data.append(self.create_border_lines(corners))

        # Create figure
        fig = go.Figure(data=fig_data)

        fig.update_layout(
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False),
                aspectmode='cube'
            ),
            margin=dict(l=0, r=0, t=0, b=0)
        )

        return fig
