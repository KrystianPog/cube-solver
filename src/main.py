from dash import Dash, dcc, html, Input, Output, State
from cube import Cube
import dash

app = Dash(__name__)
cube = Cube()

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
                html.Span(
                    id="scramble-output", 
                    style={"textAlign": "center", "fontSize": 16, "marginLeft": "10px"}
                    ),
            ]
        ),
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
        html.Div(
            [
                html.Button("U2", id="btn-U2", n_clicks=0),
                html.Button("R2", id="btn-R2", n_clicks=0),
                html.Button("F2", id="btn-F2", n_clicks=0),
                html.Button("D2", id="btn-D2", n_clicks=0),
                html.Button("L2", id="btn-L2", n_clicks=0),
                html.Button("B2", id="btn-B2", n_clicks=0),
            ]
        ),
        dcc.Store(id="camera-store"),
    ]
)


@app.callback(
    Output("camera-store", "data"),
    Input("cube-graph", "relayoutData"),
    State("camera-store", "data"),
    prevent_initial_call=True,
)
def store_camera_state(
    relayout_data, 
    current_camera,
):
    if relayout_data and "scene.camera" in relayout_data:
        return relayout_data["scene.camera"]

    return current_camera


@app.callback(
    Output("cube-graph", "figure"),
    Output("scramble-output", "children"),
    Input("btn-U", "n_clicks"),
    Input("btn-Uprime", "n_clicks"),
    Input("btn-U2", "n_clicks"),
    Input("btn-R", "n_clicks"),
    Input("btn-Rprime", "n_clicks"),
    Input("btn-R2", "n_clicks"),
    Input("btn-F", "n_clicks"),
    Input("btn-Fprime", "n_clicks"),
    Input("btn-F2", "n_clicks"),
    Input("btn-D", "n_clicks"),
    Input("btn-Dprime", "n_clicks"),
    Input("btn-D2", "n_clicks"),
    Input("btn-L", "n_clicks"),
    Input("btn-Lprime", "n_clicks"),
    Input("btn-L2", "n_clicks"),
    Input("btn-B", "n_clicks"),
    Input("btn-Bprime", "n_clicks"),
    Input("btn-B2", "n_clicks"),
    Input("btn-scramble", "n_clicks"),
    State("input-scramble-length", "value"),
    State("camera-store", "data"),
)
def update_cube(
    u_clicks,
    uprime_clicks,
    u2_clicks,
    r_clicks,
    rprime_clicks,
    r2_clicks,
    f_clicks,
    fprime_clicks,
    f2_clicks,
    d_clicks,
    dprime_clicks,
    d2_clicks,
    l_clicks,
    lprime_clicks,
    l2_clicks,
    b_clicks,
    bprime_clicks,
    b2_clicks,
    scramble_clicks,
    scramble_length,
    camera_state,
):
    ctx = dash.callback_context
    button = str(ctx.triggered_id)

    scramble_str = ""

    if button == "btn-scramble":
        scramble = cube.generate_scramble(scramble_length)
        scramble_str = " ".join(scramble)

        cube.execute_scramble(scramble)

    elif button != "None":
        move = button.replace("btn-", "")
        move = move.replace("prime", "'")

        cube.apply_move(move)

    fig = cube.draw_cube_3D()
    if camera_state:
        fig.update_layout(scene_camera=camera_state)

    return fig, scramble_str


if __name__ == "__main__":
    app.run(debug=True)
