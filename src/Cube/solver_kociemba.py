import numpy as np
from tqdm import tqdm

import json
import os

from Cube import Cube


class IdaStarKociemba:
    """IDA* solver for G1 state reduction of the Rubik's cube.

    Parameters
    ----------
    max_depth : int, default=20
        Integer representing the max depth you want your game tree to reach.

    Attributes
    ----------
    max_depth : int, default=20
        Integer representing the max depth you want your game tree to reach.
    threshold : int
        Threshold of where to stop the search.
    min_threshold : int | None
        Minimal threshold value initialized first at None.
    lookup_table : dict | None
        Dictionary containing the lookup_table map initialized first at None.
    cube_n : int | None
        Number of layers of the cube initialized first at None.
    moves_to_solve : list[str]
        List of moves needed to solve a given state.
    possible_moves : list[str]
        List of possible moves that can be applied to the cube.
    """
    def __init__(self, max_depth: int = 20) -> None:
        """Initialize the IDA* solver.

        Parameters
        ----------
        max_depth : int, default=20
            Integer representing the max depth you want your game tree to reach.
        """
        self.max_depth = max_depth

        self.threshold = max_depth
        self.min_threshold = None
        self.lookup_table = None

        self.cube_n = None
        self.moves_to_solve = []
        self.moves_to_solve_phase_1 = []
        self.moves_to_solve_phase_2 = []
        self.possible_moves_1 = [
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
        self.possible_moves_2 = [
            "F2",
            "R2",
            "U",
            "B2",
            "L2",
            "D",
            "U'",
            "D'",
        ]

    def reset(self) -> None:
        """Reset the solver."""
        self.__init__()

    def run(self, state_string_1: str, state: str, max_iter: int = 500) -> list[str]:
        """Solve the Rubik's cube using IDA* algorithm in 2 phases.

        Parameters
        ----------
        state_string_1 : str
            String representing the current orientation and permutation for searching G1.
        state : str
            String representing the current state of the cube.
        max_iter : int, default=500
            Max number of tries in searching for solution.

        Returns
        -------
        list[str]
            List containing the moves taken to solve the cube.
        """
        # self.cube_n = int(np.sqrt(len(state_string) / 6))
        self.cube_n = 3
        self.lookup_table_1 = self._get_lookup_table_phase_1()
        self.lookup_table_2 = self._get_lookup_table_phase_2()
        iteration = 0
        g1_found = False
        while iteration < max_iter:
            status = self._search_phase_1(state_string_1, 1)

            if status: 
                g1_found = True
                break

            self.moves_to_solve_phase_1 = []
            self.threshold = self.min_threshold

            iteration += 1

        if g1_found:
            # Redo the scramble and G1 state solution to check current state
            testcube = Cube(self.cube_n, state=state)
            for move in self.moves_to_solve_phase_1:
                testcube.apply_move(move)
            current_state = testcube.state_to_str()
            iteration = 0
            while iteration < max_iter:
                status = self._search_phase_2(current_state, 1)

                if status: 
                    self.replace_double_moves()
                    self.moves_to_solve = self.moves_to_solve_phase_1 + self.moves_to_solve_phase_2
                    return self.moves_to_solve

                self.moves_to_solve_phase_2 = []
                self.threshold = self.min_threshold

                iteration += 1

        return []

    def _search_phase_1(self, state_string: str, g_score: int) -> bool:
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
        cube = Cube(self.cube_n, g1_state=state_string)

        if cube.is_in_g1():
            return True

        elif len(self.moves_to_solve_phase_1) >= self.threshold:
            return False

        min_val = float("inf")
        best_action = []

        for move in self.possible_moves_1:
            cube = Cube(self.cube_n, g1_state=state_string)
            cube.apply_move(move)

            if cube.is_in_g1():
                self.moves_to_solve_phase_1.append(move)
                return True

            cube_str = cube.g1_state

            if cube_str in self.lookup_table_1:
                h_score = self.lookup_table_1[cube_str]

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
            self.moves_to_solve_phase_1.append(next_move)
            status = self._search_phase_1(next_cube_str, g_score + min_val)

            if status: 
                return True

        return False
    
    def _search_phase_2(self, state_string: str, g_score: int) -> bool:
        """Search the game tree for phase 2 using the IDA* algorithm.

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

        elif len(self.moves_to_solve_phase_2) >= self.threshold:
            return False

        min_val = float("inf")
        best_action = []

        for move in self.possible_moves_2:
            cube = Cube(self.cube_n, state=state_string)
            cube.apply_move(move)

            if cube.is_solved():
                self.moves_to_solve_phase_2.append(move)
                return True

            cube_str = cube.state_to_str()

            if cube_str in self.lookup_table_2:
                h_score = self.lookup_table_2[cube_str]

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
            self.moves_to_solve_phase_2.append(next_move)
            status = self._search_phase_2(next_cube_str, g_score + min_val)

            if status: 
                return True

        return False
    
    
    def _get_lookup_table_phase_1(self) -> dict:
        """Get the lookup table for phase 1 either from a file or create it.
        
        Returns
        -------
        lookup_table : dict
            Dictionary containing the lookup_table map.
        """
        lookup_table_path = f"src/Cube/Lookup_tables/lookup_table_phase_1_{self.cube_n}x{self.cube_n}.json"

        if not os.path.exists(lookup_table_path):
            lookup_table = self._build_lookup_table_phase_1()

            with open(lookup_table_path, "w", encoding="utf-8") as file:
                json.dump(lookup_table, file, ensure_ascii=False, indent=4)

        with open(lookup_table_path) as file:
            lookup_table = json.load(file)

        return lookup_table

    def _build_lookup_table_phase_1(self, max_moves: int = 5) -> dict:
        """Create a lookup table phase 1 for determining the best path for solving a rubiks cube.

        Parameters
        ----------
        max_moves : int, default=5
            Integer representing the max amount of moves alowed.

        Returns
        -------
        lookup_table : dict
            Dictionary containing the lookup_table map.
        """
        cube = Cube(self.cube_n)
        state_string = cube.g1_state

        lookup_table = {state_string: 0}
        que = [(state_string, 0)]
        node_count = sum([len(self.possible_moves_1) ** (x + 1) for x in range(max_moves + 1)])

        with tqdm(total=node_count, desc="Building lookup table") as pbar:
            while que:
                state_string, distance = que.pop()

                if distance > max_moves:
                    continue

                for move in self.possible_moves_1:
                    cube = Cube(self.cube_n, g1_state=state_string)
                    cube.apply_move(move)

                    new_state_string = cube.g1_state

                    if new_state_string not in lookup_table or lookup_table[new_state_string] > distance + 1:
                        lookup_table[new_state_string] = distance + 1

                    que.append((new_state_string, distance + 1))
                    pbar.update(1)

        return lookup_table
    
    def _get_lookup_table_phase_2(self) -> dict:
        """Get the lookup table for phase 2 either from a file or create it.
        
        Returns
        -------
        lookup_table : dict
            Dictionary containing the lookup_table map.
        """
        lookup_table_path = f"src/Cube/Lookup_tables/lookup_table_phase_2_{self.cube_n}x{self.cube_n}.json"

        if not os.path.exists(lookup_table_path):
            lookup_table = self._build_lookup_table_phase_2()

            with open(lookup_table_path, "w", encoding="utf-8") as file:
                json.dump(lookup_table, file, ensure_ascii=False, indent=4)

        with open(lookup_table_path) as file:
            lookup_table = json.load(file)

        return lookup_table

    def _build_lookup_table_phase_2(self, max_moves: int = 7) -> dict:
        """Create a lookup table for phase 2 for determining the best path for solving a rubiks cube.

        Parameters
        ----------
        max_moves : int, default=7
            Integer representing the max amount of moves alowed.

        Returns
        -------
        lookup_table : dict
            Dictionary containing the lookup_table map.
        """
        cube = Cube(self.cube_n)
        state_string = cube.state_to_str()

        lookup_table = {state_string: 0}
        que = [(state_string, 0)]
        node_count = sum([len(self.possible_moves_2) ** (x + 1) for x in range(max_moves + 1)])

        with tqdm(total=node_count, desc="Building lookup table") as pbar:
            while que:
                state_string, distance = que.pop()

                if distance > max_moves:
                    continue

                for move in self.possible_moves_2:
                    cube = Cube(self.cube_n, state=state_string)
                    cube.apply_move(move)

                    new_state_string = cube.state_to_str()

                    if new_state_string not in lookup_table or lookup_table[new_state_string] > distance + 1:
                        lookup_table[new_state_string] = distance + 1

                    que.append((new_state_string, distance + 1))
                    pbar.update(1)

        return lookup_table
    
    
    def replace_double_moves(self):
        for i, move in enumerate(self.moves_to_solve_phase_2):
            if move[-1] == "2":
                self.moves_to_solve_phase_2[i] = move[:-1]
                self.moves_to_solve_phase_2.insert(i, move[:-1])            
    


