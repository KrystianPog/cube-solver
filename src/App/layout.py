"""App layout for the Rubik's Cube Solver."""

from dash import dcc, html

from cube import Cube

FACES = ["U", "R", "F", "D", "L", "B"]
SUFFIXES = ["", "'", "2"]


def _move_id(move: str) -> dict[str, str]:
    """Get the pattern-matching id of a move button (the callbacks read the move back from it)."""
    return {"type": "move-btn", "index": "btn-" + move.replace("'", "-prime")}


def _move_rows(prefix: str = "", infix: str = "") -> list[html.Div]:
    """Create three rows of move buttons: normal, prime and double turns of every face.

    Parameters
    ----------
    prefix : str, default=""
        Text before the face letter (for example "3" in "3Uw").
    infix : str, default=""
        Text after the face letter (for example "w" in "Uw").
    """
    return [
        html.Div(
            [
                html.Button(move, id=_move_id(move), n_clicks=0, className="btn btn-move")
                for move in (f"{prefix}{face}{infix}{suffix}" for face in FACES)
            ],
            className="move-row",
        )
        for suffix in SUFFIXES
    ]


def _segmented(component_id: str, options: list[tuple[str, int]], value: int) -> dcc.RadioItems:
    """Create a segmented control (a row of mutually exclusive options)."""
    return dcc.RadioItems(
        id=component_id,
        options=[{"label": label, "value": option} for label, option in options],
        value=value,
        className="segmented",
        labelClassName="seg-option",
        inputClassName="seg-input",
    )


def _section(title: str, *children, **kwargs) -> html.Section:
    """Create a titled section of the control panel."""
    return html.Section([html.H2(title, className="section-title"), *children], className="section", **kwargs)


def layout() -> html.Div:
    """Layout of the Rubik's Cube Solver app.

    Returns
    -------
    Div
        Div containing layout of the app.
    """
    cube = Cube()

    return html.Div(
        className="app",
        children=[
            dcc.Interval(id="startup-trigger", interval=1, n_intervals=0, max_intervals=1),
            dcc.Interval(id="animation-interval", interval=200, n_intervals=0, disabled=True),
            html.Header(
                className="app-header",
                children=[
                    html.Div([html.Span(className=f"chip chip-{i}") for i in range(6)], className="chips", **{"aria-hidden": "true"}),
                    html.H1("Cube Solver"),
                    html.P("Scramble a cube, then watch it get solved. Drag the cube to look around."),
                ],
            ),
            html.Main(
                className="app-main",
                children=[
                    dcc.Store(id="camera-store"),
                    html.Div(
                        className="stage",
                        children=dcc.Graph(
                            id="cube-graph",
                            className="cube-graph",
                            figure=cube.draw_cube_3D(),
                            config={"scrollZoom": False, "displayModeBar": False},
                            responsive=True,
                        ),
                    ),
                    html.Div(
                        className="panel",
                        children=[
                            _section(
                                "Cube",
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Span("Size", className="field-label"),
                                                _segmented("select-cube-size", [(f"{n}x{n}", n) for n in range(2, 8)], 3),
                                            ],
                                            className="field",
                                        ),
                                        html.Div(
                                            [
                                                html.Span("View", className="field-label"),
                                                _segmented("select-cube-view", [("2D", 2), ("3D", 3)], 3),
                                            ],
                                            className="field",
                                        ),
                                    ],
                                    className="fields",
                                ),
                            ),
                            _section(
                                "Scramble",
                                html.Div(
                                    [
                                        html.Button("New scramble", id="btn-generate-scramble", className="btn"),
                                        html.Label(
                                            [
                                                "Moves",
                                                dcc.Input(
                                                    id="input-scramble-length",
                                                    type="number",
                                                    value=18,
                                                    min=1,
                                                    max=100,
                                                    step=1,
                                                    debounce=True,
                                                    className="input",
                                                ),
                                            ],
                                            className="length-field",
                                        ),
                                    ],
                                    className="scramble-row",
                                ),
                                html.Code(id="scramble-output", className="scramble-output"),
                                html.Div(
                                    [
                                        html.Button("Apply scramble", id="btn-scramble", className="btn btn-secondary"),
                                        html.Button("Solve", id="btn-solve", className="btn btn-primary"),
                                    ],
                                    className="actions",
                                ),
                                html.P(id="solve-status", className="solve-status", **{"aria-live": "polite"}),
                            ),
                            _section(
                                "Turn it yourself",
                                *_move_rows(),
                                html.Div(
                                    [html.P("Two layers", className="move-group-title"), *_move_rows(infix="w")],
                                    id="div-two-layer-moves",
                                    className="move-group is-hidden",
                                ),
                                html.Div(
                                    [html.P("Three layers", className="move-group-title"), *_move_rows(prefix="3", infix="w")],
                                    id="div-three-layer-moves",
                                    className="move-group is-hidden",
                                ),
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )
