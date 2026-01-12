import json
import numpy as np
import os

from tqdm import tqdm
from Cube.cube import Cube


class IDA_star:
    """IDA* solver for the Rubik's cube.

    Parameters
    ----------
    state_string : str
        String representing the current state of the cube.
    max_depth : int, default=20
        Integer representing the max depth you want your game tree to reach.

    Attributes
    ----------
    state_string : str
        String representing the current state of the cube.
    max_depth : int, default=20
        Integer representing the max depth you want your game tree to reach.
    cube_n : int
        Number of layers of the cube.
    threshold : int
        Threshold of where to stop the search.
    min_threshold : None | int
        Minimal threshold value initialized first at None.
    moves_to_solve : list[str]
        List of moves needed to solve a given state.
    possible_moves : list[str]
        List of possible moves that can be applied to the cube.
    lookup_table : dict
        Dictionary containing the lookup_table map.
    """
    def __init__(self, state_string: str, max_depth: int = 20) -> None:
        """Initialize the IDA* solver.

        Parameters
        ----------
        state_string : str
            String representing the current state of the cube.
        max_depth : int, default=20
            Integer representing the max depth you want your game tree to reach.
        """
        self.state_string = state_string
        self.max_depth = max_depth

        self.cube_n = int(np.sqrt(len(state_string) / 6))
        self.threshold = max_depth
        self.min_threshold = None

        self.moves_to_solve = []
        self.possible_moves = [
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
        ]
        self.lookup_table = self.get_lookup_table()

    def run(self, state_string: str | None = None, max_iter: int = 500) -> list[str]:
        """Solve the rubix cube using IDA* algorithm.

        Parameters
        ----------
        state_string : str | None, default=None
            String representing the current state of the cube.
        max_iter : int, default=500
            Max number of tries in searching for solution.

        Returns
        -------
        list[str]
            List containing the moves taken to solve the cube.
        """
        if state_string is None:
            state_string = self.state_string

        iteration = 0
        while iteration < max_iter:
            status = self._search(state_string, 1)

            if status: 
                return self.moves_to_solve

            self.moves_to_solve = []
            self.threshold = self.min_threshold

            iteration += 1

        return []

    def _search(self, state_string: str, g_score: int) -> bool:
        """Search the game tree using the IDA* algorithm.

        Parameters
        ----------
        state_string : str
            String representing the current state of the cube.
        g_score : int
            Integer representing the cost to reach the current node.

        Returns
        -------
        bool 
            Boolean representing if the cube has been solved.
        """
        cube = Cube(self.cube_n, state=state_string)

        if cube.is_solved():
            return True

        elif len(self.moves_to_solve) >= self.threshold:
            return False

        min_val = float("inf")
        best_action = []

        for move in self.possible_moves:
            cube = Cube(self.cube_n, state=state_string)
            cube.apply_move(move)

            if cube.is_solved():
                self.moves_to_solve.append(move)
                return True

            cube_str = cube.state_to_str()

            if cube_str in self.lookup_table:
                h_score = self.lookup_table[cube_str]

            else:
                h_score = self.max_depth

            f_score = g_score + h_score

            if f_score < min_val:
                min_val = f_score
                best_action = [(cube_str, move)]

            elif f_score == min_val:
                best_action.append((cube_str, move))

        if best_action:
            if self.min_threshold is None or min_val < self.min_threshold:
                self.min_threshold = min_val

            next_cube_str, next_move = best_action[np.random.choice(len(best_action))]
            self.moves_to_solve.append(next_move)
            status = self._search(next_cube_str, g_score + min_val)

            if status: 
                return True

        return False
    
    def get_lookup_table(self) -> dict:
        """Get the lookup table either from a file or create it.
        
        Returns
        -------
        lookup_table : dict
            Dictionary containing the lookup_table map.
        """
        lookup_table_path = f"src/Cube/Lookup_tables/lookup_table_{self.cube_n}x{self.cube_n}.json"
        if os.path.exists(lookup_table_path):
            with open(lookup_table_path) as file:
                lookup_table = json.load(file)

        else:
            lookup_table = self._build_lookup_table()

            with open(lookup_table_path, "w", encoding="utf-8") as file:
                json.dump(lookup_table, file, ensure_ascii=False, indent=4)

        return lookup_table

    def _build_lookup_table(self, state_string: str | None = None, max_moves: int = 5) -> dict:
        """Create a lookup table for determining the best path for solving a rubiks cube.

        Parameters
        ----------
        state_string : str | None, default=None
            String representing the current state of the cube.
        max_moves : int, default=5
            Integer representing the max amount of moves alowed.

        Returns
        -------
        lookup_table : dict
            Dictionary containing the lookup_table map.
        """
        if state_string is None:
            cube = Cube(self.cube_n)
            state_string = cube.state_to_str()

        lookup_table = {state_string: 0}

        que = [(state_string, 0)]
        node_count = sum([len(self.possible_moves) ** (x + 1) for x in range(max_moves + 1)])

        with tqdm(total=node_count, desc="Building lookup table") as pbar:
            while que:
                state_string, distance = que.pop()

                if distance > max_moves:
                    continue

                for move in self.possible_moves:
                    cube = Cube(self.cube_n, state=state_string)
                    cube.apply_move(move)

                    new_state_string = cube.state_to_str()

                    if new_state_string not in lookup_table or lookup_table[new_state_string] > distance + 1:
                        lookup_table[new_state_string] = distance + 1

                    que.append((new_state_string, distance + 1))
                    pbar.update(1)

        return lookup_table
