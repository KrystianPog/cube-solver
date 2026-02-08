import dash
from dash import ALL, Dash, Input, Output, State

from Cube import Cube
from Solvers import AiSolver, IdaStar, Kociemba

cube = Cube()
ai_solver = AiSolver()
ida_star = IdaStar()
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
            ida_star.reset()
            kociemba.reset()

    @app.callback(
        Output("input-scramble-length", "value"),
        Input("dropdown-cube-size", "value"),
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

    @app.callback(
        Output("cube-graph", "figure"),
        Output("animation-interval", "disabled"),
        Input("dropdown-cube-dimentions", "value"),
        Input("dropdown-cube-size", "value"),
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

        if triggered_id == "dropdown-cube-size":
            cube.reset(cube_size)
            ai_solver.reset()
            ida_star.reset()
            kociemba.reset()

        if triggered_id.startswith("btn-"):
            action = triggered_id.removeprefix("btn-")

            if action == "scramble":
                cube.solve()
                scramble = str(scramble_state).split(" ")
                cube.execute_scramble(scramble)

            elif action == "solve":
                print("Solving")
                if cube_size == 2:
                    moves_to_solve = ida_star.run(cube.state_to_str())

                    if moves_to_solve:
                        print("Found solution using IDA* solver")
                        print(" ".join(moves_to_solve))

                    else:
                        print("Solved using fallback to reseting")
                        cube.solve()
                        ida_star.reset()

                elif cube_size == 3:
                    moves_to_solve = ai_solver.run(cube.state_to_str())

                    if moves_to_solve:
                        print("Found solution using AI solver")
                        print(" ".join(moves_to_solve))

                    else:
                        ai_solver.reset()
                        moves_to_solve = kociemba.run(cube.state_to_str(), cube.g1_state)

                        if moves_to_solve:
                            print("Found solution using Kociemba solver")
                            print(" ".join(moves_to_solve))

                        else:
                            print("Solved using fallback to reseting")
                            cube.solve()
                            kociemba.reset()

                else:
                    print("Solved using fallback to reseting")
                    cube.solve()

            else:
                move = action.replace("-prime", "'")
                cube.apply_move(move)

        if ai_solver.moves_to_solve and (triggered_id == "animation-interval" or triggered_id == "btn-solve"):
            disable_animation = False
            cube.apply_move(ai_solver.moves_to_solve.pop(0))

        elif ida_star.moves_to_solve and (triggered_id == "animation-interval" or triggered_id == "btn-solve"):
            disable_animation = False
            cube.apply_move(ida_star.moves_to_solve.pop(0))

        elif kociemba.moves_to_solve and (triggered_id == "animation-interval" or triggered_id == "btn-solve"):
            disable_animation = False
            cube.apply_move(kociemba.moves_to_solve.pop(0))

        else:
            disable_animation = True
            ai_solver.reset()
            ida_star.reset()
            kociemba.reset()

        if cube_dimentions == 2:
            fig = cube.draw_cube_2D()

        else:
            fig = cube.draw_cube_3D()

        if camera_state:
            fig.update_layout(scene_camera=camera_state)

        return fig, disable_animation

    @app.callback(
        Output("cube-graph", "config"),
        Input("dropdown-cube-dimentions", "value"),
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
        Output("div-two-layer-moves", "style"),
        Output("div-three-layer-moves", "style"),
        Input("dropdown-cube-size", "value"),
        prevent_initial_call=True,
    )
    def toggle_div_visibility(
        cube_size,
    ) -> tuple[dict[str, str], dict[str, str]]:
        two_layer_moves_style = {"display": "none"}
        three_layer_moves_style = {"display": "none"}

        if cube_size > 3:
            two_layer_moves_style = {"display": "block"}

        if cube_size > 5:
            three_layer_moves_style = {"display": "block"}

        return two_layer_moves_style, three_layer_moves_style
