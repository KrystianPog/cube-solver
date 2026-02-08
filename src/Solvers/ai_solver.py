import os
from typing import Tuple

import numpy as np
from numpy.typing import NDArray

# Disable tensorflow warnings
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from tensorflow.keras import Sequential
# from tensorflow.keras.activations import relu, softmax
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from tensorflow.keras.layers import Dense, Input

from Cube import Cube
from Solvers import Kociemba


class AiSolver:
    """IDA* solver for the Rubik's cube.

    Parameters
    ----------
    training_size : int, default=100000
        Integer representing the size of training data.
    batch_size : int, default=512
        Integer representing the size of one batch.
    epochs : int, default=10
        Integer representing the number of epochs.

    Attributes
    ----------
    model_name : str
        Name of the saved model.
    data_path : str
        Path to the file containing train data.
    log_directory : str
        Path to the directory containing the logs of trained model.
    checkpoint_path : str
        Path to the file with weights of trained model.
    model : Sequential
        Model of the network.
    moves_to_solve : list[str]
        List of moves needed to solve a given state.
    possible_moves : list[str]
        List of possible moves that can be applied to the cube.
    """

    def __init__(self, training_size: int = 100000, batch_size: int = 512, epochs: int = 10):
        """Initialize the AI solver.

        Parameters
        ----------
        training_size : int, default=100000
            Integer representing the size of training data.
        batch_size : int, default=512
            Integer representing the size of one batch.
        epochs : int, default=10
            Integer representing the number of epochs.
        """
        self.training_size = training_size
        self.batch_size = batch_size
        self.epochs = epochs

        self.model_name = f"Rubiks_cube_nn_{training_size}"
        self.data_path = f"src/Solvers/Training_sets/data_{training_size}.npy"
        self.log_directory = f"src/Solvers/Training_logs/{self.model_name}"
        self.checkpoint_path = "src/Solvers/Training_logs/Checkpoint/checkpoint.weights.h5"

        self.model = self.get_trained_model()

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
            "F2",
            "R2",
            "U2",
            "B2",
            "L2",
            "D2",
        ]

    def reset(self) -> None:
        """Reset the solver."""
        self.moves_to_solve = []

    def _get_scramble(self) -> list[str]:
        """Get a random scramble of the cube.

        Returns
        -------
        scramble : list[str]
            List containing the moves taken to scramble the cube.
        """
        scramble_length = np.random.random_integers(20)
        cube = Cube()

        while cube.is_solved():
            scramble = cube.generate_scramble(scramble_length)
            cube.execute_scramble(scramble)

        return scramble

    def _get_solution(self, scramble: list[str]) -> Tuple[str, list[str]]:
        """Geta a solution to a given scramble using Kociemba solver.

        Parameters
        ----------
        scramble : list[str]
            List containing the moves taken to scramble the cube.

        Returns
        -------
        state_str, moves_to_solve : Tuple[str, list[str]]
            Tuple containing state of scrambled cube and the moves to solve it.
        """
        cube = Cube()
        cube.execute_scramble(scramble)

        solver = Kociemba()
        solver.run(cube.g1_state, cube.state_to_str())

        state_str = cube.state_to_str()
        moves_to_solve = solver.moves_to_solve

        return state_str, moves_to_solve

    def _generate_data(self) -> NDArray[np.uint8]:
        """Generate the data for training AI solver.

        Returns
        -------
        data : NDArray[np.uint8]
            Array of features and target lables combined.
        """
        print("Dataset for AI solver is generating")
        data = np.empty(shape=(self.training_size, 55), dtype=np.uint8)

        iteration = 0
        while iteration < self.training_size:
            scramble = self._get_scramble()
            state_str, moves_to_solve = self._get_solution(scramble)

            if moves_to_solve:
                print(f"Success nr: {iteration}")
                data[iteration, :54] = np.array(list(state_str), dtype=np.uint8)
                data[iteration, -1] = self.possible_moves.index(moves_to_solve[0])
                iteration += 1

        print("Done!")
        np.save(self.data_path, data)

        return data

    def _get_data(self) -> Tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """Load data then return features and labels.

        Returns
        -------
        X, Y : Tuple[NDArray[np.uint8], NDArray[np.uint8]]
            The tuple of features and target lables.
        """
        try:
            data = np.load(self.data_path).astype(np.uint8)

        except:
            data = self._generate_data()

        X = data[:, :54]
        Y = data[:, 54]

        return X, Y

    def _create_model(self) -> Sequential:
        """Define model layers and compile model.

        Returns
        -------
        model : Sequential
            Model to solve the cube.
        """
        model = Sequential(
            [
                Input(shape=(54,)),
                Dense(units=4096, activation="relu", name="dense_0"),
                Dense(units=2048, activation="relu", name="dense_1"),
                Dense(units=1024, activation="relu", name="dense_2"),
                Dense(units=512, activation="relu", name="dense_3"),
                Dense(units=256, activation="relu", name="dense_4"),
                Dense(units=128, activation="relu", name="dense_5"),
                Dense(units=64, activation="relu", name="dense_6"),
                Dense(units=32, activation="relu", name="dense_7"),
                Dense(units=18, activation="softmax", name="dense_8"),
            ]
        )

        model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

        return model

    def _get_callbacks(self) -> Tuple[ModelCheckpoint, EarlyStopping, TensorBoard]:
        """Get callbacks for fitting the model.

        Returns
        -------
        checkpoint, earlyStopping, tensorboard : Tuple[ModelCheckpoint, EarlyStopping, TensorBoard]
            The tuple of checkpoint, earlyStopping and tensorboard.
        """
        checkpoint = ModelCheckpoint(
            filepath=self.checkpoint_path, monitor="val_loss", verbose=1, save_weights_only=True, save_best_only=True
        )
        early_stopping = EarlyStopping(monitor="val_loss", patience=3, verbose=1)
        tensorboard = TensorBoard(log_dir=self.log_directory)

        return checkpoint, early_stopping, tensorboard

    def _train_model(self) -> Sequential:
        """Trains the model.

        Returns
        -------
        model : Sequential
            Trained model to solve the cube.
        """
        X, Y = self._get_data()
        callbacks = self._get_callbacks()

        model = self._create_model()

        model.fit(x=X, y=Y, epochs=self.epochs, batch_size=self.batch_size, validation_split=0.01, callbacks=callbacks)
        model.summary()

        return model

    def get_trained_model(self) -> Sequential:
        """Get the previously trained model or train the model if necesary.

        Returns
        -------
        model : Sequential
            Trained model to solve the cube.
        """
        try:
            model = self._create_model()
            model.load_weights(self.checkpoint_path)

        except:
            model = self._train_model()

        return model

    def _predict_move(self, state_str: str) -> str:
        """Predict the next move in a given cube state.

        Parameters
        ----------
        state_string : str
            String representing the current state of the cube.

        Returns
        -------
        move : str
            Predicted move.
        """
        flatten_state = np.array(list(state_str), dtype=np.uint8)
        stickers = np.reshape(flatten_state, (1, 54))

        pred = np.argmax(self.model.predict(stickers, verbose=0), axis=-1)
        move = self.possible_moves[int(pred)]

        return move

    def run(self, state_str: str, max_iter: int = 50):
        """Solve the rubix cube using AI solver.

        Parameters
        ----------
        state_string : str
            String representing the current state of the cube.
        max_iter : int, default=50
            Max number of tries in searching for solution.

        Returns
        -------
        solution : list[str]
            List containing the moves taken to solve the cube.
        """
        cube = Cube(state=state_str)
        current_state = cube.state_to_str()

        iteration = 0
        while not cube.is_solved():
            move = self._predict_move(current_state)
            self.moves_to_solve.append(move)

            cube.apply_move(move)
            current_state = cube.state_to_str()

            iteration += 1
            if iteration > max_iter:
                return []

        return self.moves_to_solve
