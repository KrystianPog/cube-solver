"""App layout for the Rubik's Cube Simulator."""
from dash import dcc, html

from Cube import Cube

cube = Cube()


def layout() -> html.Div:
    """Layout of the Rubik's Cube Simulator app.

    Returns
    -------
    Div
        Div containing layout of the app.
    """
    return html.Div(
        [
            dcc.Interval(id="startup-trigger", interval=1, n_intervals=0, max_intervals=1),
            html.Div(
                "Rubik's Cube Simulator",
                style={"textAlign": "center", "fontSize": 24},
            ),
            html.Div(
                children=[
                    html.Div(
                        dcc.Dropdown(
                            id="dropdown-cube-size",
                            options=[
                                {"label": "2x2", "value": 2},
                                {"label": "3x3", "value": 3},
                                {"label": "4x4", "value": 4},
                                {"label": "5x5", "value": 5},
                                {"label": "6x6", "value": 6},
                                {"label": "7x7", "value": 7},
                            ],
                            value=3,
                            clearable=False,
                            searchable=False,
                        ),
                        style={"width": "50%", "display": "inline-block"},
                    ),
                    html.Div(
                        dcc.Dropdown(
                            id="dropdown-cube-dimentions",
                            options=[
                                {"label": "2D", "value": 2},
                                {"label": "3D", "value": 3},
                            ],
                            value=3,
                            clearable=False,
                            searchable=False,
                        ),
                        style={"width": "50%", "display": "inline-block"},
                    ),
                ]
            ),
            html.Div(
                children=[
                    html.Button("Generate scramble", id="btn-generate-scramble"),
                    dcc.Input(
                        id="input-scramble-length",
                        type="number",
                        value=18,
                        min=1,
                        max=100,
                        step=1,
                        debounce=True,
                        style={"marginLeft": "10px"},
                    ),
                    html.Span(
                        id="scramble-output",
                        style={"textAlign": "center", "fontSize": 16, "marginLeft": "10px"},
                    ),
                ],
            ),
            html.Div(
                children=[
                    html.Button("Scramble", id="btn-scramble"),
                    html.Button("Solve", id="btn-solve"),
                ],
            ),
            dcc.Graph(
                id="cube-graph", figure=cube.draw_cube_3D(), config={"scrollZoom": False, "displayModeBar": False}
            ),
            dcc.Interval(id="animation-interval", interval=200, n_intervals=0, disabled=True),
            dcc.Store(id="camera-store"),
            html.Div(
                children=[
                    html.Div(
                        children=[
                            html.Button("U", id={"type": "move-btn", "index": "btn-U"}, n_clicks=0),
                            html.Button("R", id={"type": "move-btn", "index": "btn-R"}, n_clicks=0),
                            html.Button("F", id={"type": "move-btn", "index": "btn-F"}, n_clicks=0),
                            html.Button("D", id={"type": "move-btn", "index": "btn-D"}, n_clicks=0),
                            html.Button("L", id={"type": "move-btn", "index": "btn-L"}, n_clicks=0),
                            html.Button("B", id={"type": "move-btn", "index": "btn-B"}, n_clicks=0),
                        ],
                    ),
                    html.Div(
                        children=[
                            html.Button("U'", id={"type": "move-btn", "index": "btn-U-prime"}, n_clicks=0),
                            html.Button("R'", id={"type": "move-btn", "index": "btn-R-prime"}, n_clicks=0),
                            html.Button("F'", id={"type": "move-btn", "index": "btn-F-prime"}, n_clicks=0),
                            html.Button("D'", id={"type": "move-btn", "index": "btn-D-prime"}, n_clicks=0),
                            html.Button("L'", id={"type": "move-btn", "index": "btn-L-prime"}, n_clicks=0),
                            html.Button("B'", id={"type": "move-btn", "index": "btn-B-prime"}, n_clicks=0),
                        ],
                    ),
                    html.Div(
                        children=[
                            html.Button("U2", id={"type": "move-btn", "index": "btn-U2"}, n_clicks=0),
                            html.Button("R2", id={"type": "move-btn", "index": "btn-R2"}, n_clicks=0),
                            html.Button("F2", id={"type": "move-btn", "index": "btn-F2"}, n_clicks=0),
                            html.Button("D2", id={"type": "move-btn", "index": "btn-D2"}, n_clicks=0),
                            html.Button("L2", id={"type": "move-btn", "index": "btn-L2"}, n_clicks=0),
                            html.Button("B2", id={"type": "move-btn", "index": "btn-B2"}, n_clicks=0),
                        ],
                    ),
                ],
            ),
            html.Div(
                id="div-two-layer-moves",
                style={"display": "none"},
                children=[
                    html.Div(
                        children=[
                            html.Button("Uw", id={"type": "move-btn", "index": "btn-Uw"}, n_clicks=0),
                            html.Button("Rw", id={"type": "move-btn", "index": "btn-Rw"}, n_clicks=0),
                            html.Button("Fw", id={"type": "move-btn", "index": "btn-Fw"}, n_clicks=0),
                            html.Button("Dw", id={"type": "move-btn", "index": "btn-Dw"}, n_clicks=0),
                            html.Button("Lw", id={"type": "move-btn", "index": "btn-Lw"}, n_clicks=0),
                            html.Button("Bw", id={"type": "move-btn", "index": "btn-Bw"}, n_clicks=0),
                        ],
                    ),
                    html.Div(
                        children=[
                            html.Button("Uw'", id={"type": "move-btn", "index": "btn-Uw-prime"}, n_clicks=0),
                            html.Button("Rw'", id={"type": "move-btn", "index": "btn-Rw-prime"}, n_clicks=0),
                            html.Button("Fw'", id={"type": "move-btn", "index": "btn-Fw-prime"}, n_clicks=0),
                            html.Button("Dw'", id={"type": "move-btn", "index": "btn-Dw-prime"}, n_clicks=0),
                            html.Button("Lw'", id={"type": "move-btn", "index": "btn-Lw-prime"}, n_clicks=0),
                            html.Button("Bw'", id={"type": "move-btn", "index": "btn-Bw-prime"}, n_clicks=0),
                        ],
                    ),
                    html.Div(
                        children=[
                            html.Button("Uw2", id={"type": "move-btn", "index": "btn-Uw2"}, n_clicks=0),
                            html.Button("Rw2", id={"type": "move-btn", "index": "btn-Rw2"}, n_clicks=0),
                            html.Button("Fw2", id={"type": "move-btn", "index": "btn-Fw2"}, n_clicks=0),
                            html.Button("Dw2", id={"type": "move-btn", "index": "btn-Dw2"}, n_clicks=0),
                            html.Button("Lw2", id={"type": "move-btn", "index": "btn-Lw2"}, n_clicks=0),
                            html.Button("Bw2", id={"type": "move-btn", "index": "btn-Bw2"}, n_clicks=0),
                        ],
                    ),
                ],
            ),
            html.Div(
                id="div-three-layer-moves",
                style={"display": "none"},
                children=[
                    html.Div(
                        children=[
                            html.Button("3Uw", id={"type": "move-btn", "index": "btn-3Uw"}, n_clicks=0),
                            html.Button("3Rw", id={"type": "move-btn", "index": "btn-3Rw"}, n_clicks=0),
                            html.Button("3Fw", id={"type": "move-btn", "index": "btn-3Fw"}, n_clicks=0),
                            html.Button("3Dw", id={"type": "move-btn", "index": "btn-3Dw"}, n_clicks=0),
                            html.Button("3Lw", id={"type": "move-btn", "index": "btn-3Lw"}, n_clicks=0),
                            html.Button("3Bw", id={"type": "move-btn", "index": "btn-3Bw"}, n_clicks=0),
                        ],
                    ),
                    html.Div(
                        children=[
                            html.Button("3Uw'", id={"type": "move-btn", "index": "btn-3Uw-prime"}, n_clicks=0),
                            html.Button("3Rw'", id={"type": "move-btn", "index": "btn-3Rw-prime"}, n_clicks=0),
                            html.Button("3Fw'", id={"type": "move-btn", "index": "btn-3Fw-prime"}, n_clicks=0),
                            html.Button("3Dw'", id={"type": "move-btn", "index": "btn-3Dw-prime"}, n_clicks=0),
                            html.Button("3Lw'", id={"type": "move-btn", "index": "btn-3Lw-prime"}, n_clicks=0),
                            html.Button("3Bw'", id={"type": "move-btn", "index": "btn-3Bw-prime"}, n_clicks=0),
                        ],
                    ),
                    html.Div(
                        children=[
                            html.Button("3Uw2", id={"type": "move-btn", "index": "btn-3Uw2"}, n_clicks=0),
                            html.Button("3Rw2", id={"type": "move-btn", "index": "btn-3Rw2"}, n_clicks=0),
                            html.Button("3Fw2", id={"type": "move-btn", "index": "btn-3Fw2"}, n_clicks=0),
                            html.Button("3Dw2", id={"type": "move-btn", "index": "btn-3Dw2"}, n_clicks=0),
                            html.Button("3Lw2", id={"type": "move-btn", "index": "btn-3Lw2"}, n_clicks=0),
                            html.Button("3Bw2", id={"type": "move-btn", "index": "btn-3Bw2"}, n_clicks=0),
                        ],
                    ),
                ],
            ),
        ]
    )
