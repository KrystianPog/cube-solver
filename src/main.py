from dash import Dash, dcc, html, Input, Output, State
from cube import Cube
import dash

app = Dash(__name__)
cube = Cube(5)

app.layout = html.Div(
    [
        html.Div(
            "Rubik's Cube Simulator", style={"textAlign": "center", "fontSize": 24}
        ),
        html.Div(
            [
                html.Button("Scramble", id="btn-scramble"),
                dcc.Input(
                    id="input-scramble-length",
                    type="number",
                    value=20,
                    min=1,
                    max=100,
                    step=1,
                    style={"marginLeft": "10px"},
                ),
            ]
        ),
        html.Span(id="scramble-output", style={"textAlign": "center", "fontSize": 16}),
        dcc.Graph(id="cube-graph", figure=cube.draw_cube_3D()),
        html.Div(
            [
                html.Button("U", id="btn-U", n_clicks=0),
                html.Button("R", id="btn-R", n_clicks=0),
                html.Button("F", id="btn-F", n_clicks=0),
                html.Button("D", id="btn-D", n_clicks=0),
                html.Button("L", id="btn-L", n_clicks=0),
                html.Button("B", id="btn-B", n_clicks=0),
            ]
        ),
        html.Div(
            [
                html.Button("U'", id="btn-Uprime", n_clicks=0),
                html.Button("R'", id="btn-Rprime", n_clicks=0),
                html.Button("F'", id="btn-Fprime", n_clicks=0),
                html.Button("D'", id="btn-Dprime", n_clicks=0),
                html.Button("L'", id="btn-Lprime", n_clicks=0),
                html.Button("B'", id="btn-Bprime", n_clicks=0),
            ]
        ),
        dcc.Store(id="camera-store"),
    ]
)


@app.callback(
    Output("camera-store", "data"),
    Input("cube-graph", "relayoutData"),
    State("camera-store", "data"),
    prevent_initial_call=True
)
def store_camera_state(relayout_data, current_camera):
    if relayout_data and "scene.camera" in relayout_data:
        return relayout_data["scene.camera"]
    return current_camera


@app.callback(
    Output("cube-graph", "figure"),
    Output("scramble-output", "children"),
    Input("btn-U", "n_clicks"),
    Input("btn-Uprime", "n_clicks"),
    Input("btn-R", "n_clicks"),
    Input("btn-Rprime", "n_clicks"),
    Input("btn-F", "n_clicks"),
    Input("btn-Fprime", "n_clicks"),
    Input("btn-D", "n_clicks"),
    Input("btn-Dprime", "n_clicks"),
    Input("btn-L", "n_clicks"),
    Input("btn-Lprime", "n_clicks"),
    Input("btn-B", "n_clicks"),
    Input("btn-Bprime", "n_clicks"),
    Input("btn-scramble", "n_clicks"),
    State("input-scramble-length", "value"),
    State("camera-store", "data"),
)
def update_cube(
    u_clicks,
    uprime_clicks,
    r_clicks,
    rprime_clicks,
    f_clicks,
    fprime_clicks,
    d_clicks,
    dprime_clicks,
    l_clicks,
    lprime_clicks,
    b_clicks,
    bprime_clicks,
    scramble_clicks,
    scramble_length,
    camera_state,
):
    ctx = dash.callback_context
    if "btn-U" == ctx.triggered_id:
        cube.apply_move("U", clockwise=True)
    elif "btn-Uprime" == ctx.triggered_id:
        cube.apply_move("U", clockwise=False)
    elif "btn-R" == ctx.triggered_id:
        cube.apply_move("R", clockwise=True)
    elif "btn-Rprime" == ctx.triggered_id:
        cube.apply_move("R", clockwise=False)
    elif "btn-F" == ctx.triggered_id:
        cube.apply_move("F", clockwise=True)
    elif "btn-Fprime" == ctx.triggered_id:
        cube.apply_move("F", clockwise=False)
    elif "btn-D" == ctx.triggered_id:
        cube.apply_move("D", clockwise=True)
    elif "btn-Dprime" == ctx.triggered_id:
        cube.apply_move("D", clockwise=False)
    elif "btn-L" == ctx.triggered_id:
        cube.apply_move("L", clockwise=True)
    elif "btn-Lprime" == ctx.triggered_id:
        cube.apply_move("L", clockwise=False)
    elif "btn-B" == ctx.triggered_id:
        cube.apply_move("B", clockwise=True)
    elif "btn-Bprime" == ctx.triggered_id:
        cube.apply_move("B", clockwise=False)
    elif "btn-scramble" == ctx.triggered_id:
        scramble = cube.generate_scramble(scramble_length)
        cube.execute_scramble(scramble)
        scramble_str = " ".join(
            [f'{move.name}{"" if clockwise else "'"}' for move, clockwise in scramble]
        )
    fig = cube.draw_cube_3D()
    if camera_state:
        fig.update_layout(scene_camera=camera_state)

    return fig, scramble_str if "btn-scramble" == ctx.triggered_id else ""


if __name__ == "__main__":
    app.run(debug=True)
