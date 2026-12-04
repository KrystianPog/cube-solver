import time

import dash
from dash import ALL, Dash, Input, Output, State

from cube import Cube
from solvers import AiSolver, Kociemba, TwoByTwo

cube = Cube()
ai_solver = AiSolver()
two_by_two = TwoByTwo()
kociemba = Kociemba()


def callbacks(app: Dash) -> None:
    """Callbacks for the Rubik's Cube Simulator app.

    Parameters
    ----------
    app : Dash
        Our app in Dash.
    """

    @app.callback(
        Input("startup-trigger", "n_intervals"),
    )
    def on_page_load(n_intervals):
        if n_intervals == 1:
            cube.reset()

            ai_solver.reset()
            two_by_two.reset()
            kociemba.reset()

            print("Loading solvers...")
            for solver in (ai_solver, two_by_two, kociemba):
                solver.warm_up()

    @app.callback(
        Output("input-scramble-length", "value"),
        Input("select-cube-size", "value"),
        prevent_initial_call=True,
    )
    def change_scramble_length(
        cube_size,
    ):
        if cube_size == 2:
            scramble_length = 11

        elif cube_size == 3:
            scramble_length = 18

        elif cube_size == 4:
            scramble_length = 45

        elif cube_size == 5:
            scramble_length = 60

        elif cube_size == 6:
            scramble_length = 80

        elif cube_size == 7:
            scramble_length = 100

        return scramble_length

    @app.callback(
        Output("scramble-output", "children"),
        Input("btn-generate-scramble", "n_clicks"),
        Input("input-scramble-length", "value"),
    )
    def change_scramble(
        generate_scramble_clicks,
        scramble_length,
    ):
        scramble = cube.generate_scramble(scramble_length)
        scramble_str = " ".join(scramble)

        return scramble_str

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

    def solve(cube_size: int) -> str:
        """Find a solution for the current cube. Returns the message to show."""
        if cube.is_solved():
            return "The cube is already solved."

        start = time.perf_counter()
        if cube_size == 2:
            moves = two_by_two.run(cube.state_to_str())
            return f"Shortest solution: {len(moves)} moves ({time.perf_counter() - start:.2f} s)."

        if cube_size == 3:
            moves = ai_solver.run(cube.state_to_str())
            if moves:
                return f"The AI solver found a {len(moves)}-move solution in {time.perf_counter() - start:.1f} s."

            ai_solver.reset()
            moves = kociemba.run(cube.state_to_str())
            if moves:
                return f"The AI solver found nothing in time, so Kociemba's algorithm solved it in {len(moves)} moves."

            return "This cube can't be solved (is it a legal state?)."

        else:
            cube.solve()

            return "Solving cubes larger than 3x3 isn't supported yet."

    @app.callback(
        Output("cube-graph", "figure"),
        Output("animation-interval", "disabled"),
        Output("solve-status", "children"),
        Input("select-cube-view", "value"),
        Input("select-cube-size", "value"),
        State("camera-store", "data"),
        State("scramble-output", "children"),
        Input("btn-scramble", "n_clicks"),
        Input("btn-solve", "n_clicks"),
        Input("animation-interval", "n_intervals"),
        Input({"type": "move-btn", "index": ALL}, "n_clicks"),
        prevent_initial_call=True,
    )
    def update_cube(
        cube_dimentions,
        cube_size,
        camera_state,
        scramble_state,
        scramble_clicks,
        solve_clicks,
        n_intervals,
        move_clicks,
    ):
        ctx = dash.callback_context
        try:
            triggered_id = str(ctx.triggered_id["index"])

        except:
            triggered_id = str(ctx.triggered_id)

        status = dash.no_update
        if triggered_id in ("select-cube-size", "btn-scramble") or triggered_id.startswith("btn-") and triggered_id not in ("btn-solve", "btn-generate-scramble"):
            status = ""

        if triggered_id == "select-cube-size":
            cube.reset(cube_size)
            ai_solver.reset()
            two_by_two.reset()
            kociemba.reset()

        if triggered_id.startswith("btn-"):
            action = triggered_id.removeprefix("btn-")

            if action == "scramble":
                cube.solve()
                scramble = str(scramble_state).split(" ")
                cube.execute_scramble(scramble)

            elif action == "solve":
                status = solve(cube_size)

            else:
                move = action.replace("-prime", "'")
                cube.apply_move(move)

        if ai_solver.moves_to_solve and (triggered_id == "animation-interval" or triggered_id == "btn-solve"):
            disable_animation = False
            cube.apply_move(ai_solver.moves_to_solve.pop(0))

        elif two_by_two.moves_to_solve and (triggered_id == "animation-interval" or triggered_id == "btn-solve"):
            disable_animation = False
            cube.apply_move(two_by_two.moves_to_solve.pop(0))

        elif kociemba.moves_to_solve and (triggered_id == "animation-interval" or triggered_id == "btn-solve"):
            disable_animation = False
            cube.apply_move(kociemba.moves_to_solve.pop(0))

        else:
            disable_animation = True
            ai_solver.reset()
            two_by_two.reset()
            kociemba.reset()

        if cube_dimentions == 2:
            fig = cube.draw_cube_2D()

        else:
            fig = cube.draw_cube_3D()

        if camera_state:
            fig.update_layout(scene_camera=camera_state)

        return fig, disable_animation, status

    @app.callback(
        Output("cube-graph", "config"),
        Input("select-cube-view", "value"),
        prevent_initial_call=True,
    )
    def change_graph_config(cube_dimentions) -> dict[str, bool]:
        if cube_dimentions == 2:
            config = {
                "displayModeBar": False,
            }

        else:
            config = {
                "scrollZoom": False,
                "displayModeBar": False,
            }

        return config

    @app.callback(
        Output("div-two-layer-moves", "className"),
        Output("div-three-layer-moves", "className"),
        Input("select-cube-size", "value"),
        prevent_initial_call=True,
    )
    def toggle_div_visibility(
        cube_size,
    ) -> tuple[str, str]:
        two_layer_moves_class = "move-group" if cube_size > 3 else "move-group is-hidden"
        three_layer_moves_class = "move-group" if cube_size > 5 else "move-group is-hidden"

        return two_layer_moves_class, three_layer_moves_class
