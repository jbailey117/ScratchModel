from typing import TypedDict
import numpy as np
import numpy.typing as npt
from Activations import *
from Optimizers import *

class Dense:
    def __init__(self, units:int=1, activation:Activation=ReLU()) -> None:
        self.units = units
        self.activation = activation

    def compile(self, input_shape:int, offset:float=1) -> None:
        self.weights = np.random.randn(self.units, input_shape) * offset
        self.biases = np.random.randn(self.units, 1)

    def forward(self, a_n:npt.NDArray[np.float64], cache=None) -> npt.NDArray:
        try:
            z = np.matmul(self.weights, a_n) + self.biases
            a = self.activation(z)
            if cache != None: cache["Z"].append(z); cache["A"].append(a)
            return a
        except AttributeError:
            raise AttributeError("Layer is not compiled")

    def update(self, dw:npt.NDArray[np.float64], db:npt.NDArray[np.float64]) -> None:
        self.weights -= dw
        self.biases -= db

class _BatchData(TypedDict):
    idx: int
    rng: np.random.Generator

class Model:
    def __init__(self, layers:list[Dense], optimizer:Optimizer=GradientDescent()) -> None:
        self.layers = layers
        self.optimizer = optimizer

    # important: x and y should be in column major (each column is one example)
    def compile(self, train_x:npt.NDArray[np.float64], train_y:npt.NDArray[np.float64], batch_size:int=0, offset:float=1) -> None:
        input_shape = train_x.shape[0]
        for layer in self.layers:
            layer.compile(input_shape, offset)
            input_shape = layer.units
        self.optimizer.fit(self.layers)
        self.batch_size = batch_size
        if self.batch_size:
            self.batch_data:_BatchData = {
                "idx": 0,
                "rng": np.random.default_rng(),
            }
            train_x = np.ndarray.copy(train_x)
            self.batch_data["rng"].shuffle(train_x)
        self.train_x = train_x
        self.train_y = train_y

    def increment_batch(self) -> None:
        self.batch_data["idx"] += 1
        if self.batch_data["idx"] * self.batch_size >= self.train_x.shape[1]:
            self.batch_data["idx"] = 1
            self.batch_data["rng"].shuffle(self.train_x)

    def get_input(self) -> npt.NDArray[np.float64]:
        if not self.batch_size:
            return self.train_x
        else:
            self.increment_batch()
            return self.train_x[:, self.batch_data["idx"]*(self.batch_size-1):self.batch_data["idx"]*(self.batch_size)]

    def _get_expected(self) -> npt.NDArray[np.float64]:
        if not self.batch_size:
            return self.train_y
        else:
            return self.train_y[:, self.batch_data["idx"]*(self.batch_size-1):self.batch_data["idx"]*(self.batch_size)]

    def predict(self, x:npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return self._forward(x)[0]

    def get_cost(self, y_hat:npt.NDArray[np.float64], Y:npt.NDArray[np.float64]) -> np.float64:
        y_hat = np.clip(y_hat, 1e-15, 1-1e-15)
        return np.sum(- (Y * np.log(y_hat) + (1 - Y) * np.log(1 - y_hat))) / Y.shape[1]

    def get_accuracy(self, y_hat:npt.NDArray[np.float64], Y:npt.NDArray[np.float64]) -> np.float64:
        return np.sum(((y_hat > 0.5).astype(int) == Y).astype(float)) / Y.shape[1]

    def _forward(self, data:npt.NDArray[np.float64], use_cache:bool=False) -> tuple[npt.NDArray[np.float64], dict[str, list[npt.NDArray[np.float64]]]]:
        out = data
        if use_cache:
            cache:dict[str, list[npt.NDArray[np.float64]]] = {
                "Z": [],
                "A": [data],
            }
            for layer in self.layers:
                out = layer.forward(out, cache)
            return out, cache
        else:
            for layer in self.layers:
                out = layer.forward(out)
        return out, {}

    def _backward(self, output:npt.NDArray[np.float64], cache:dict[str, list[npt.NDArray[np.float64]]]) -> tuple[tuple[np.float64, np.float64], dict[str, list[npt.NDArray[np.float64]]]]:
        dw = [np.array([])] * len(self.layers)
        db = [np.array([])] * len(self.layers)
        for i in range(len(self.layers)):
            dw[i] = np.zeros(self.layers[i].weights.shape)
            db[i] = np.zeros(self.layers[i].biases.shape)
        expected = self._get_expected()
        m =  expected.shape[1]
        dz_L = output - expected
        dw[-1] = np.matmul(dz_L, cache["A"][-2].transpose()) / m
        db[-1] = np.sum(dz_L, axis=1, keepdims=True) / m
        for i in range(len(cache["A"]) - 2, 0, -1):
            weights = self.layers[i].weights
            dz_L = np.matmul(weights.transpose(), dz_L) * self.layers[i-1].activation(cache["Z"][i-1], derive=True)
            dw[i-1] = np.matmul(dz_L, cache["A"][i-1].transpose()) / m
            db[i-1] = np.sum(dz_L, axis=1, keepdims=True) / m

        grads:dict[str, list[npt.NDArray[np.float64]]] = {
            "dw": dw,
            "db": db,
        }
        return (self.get_cost(output, expected), self.get_accuracy(output, expected)), grads

    def train(self, learning_rate:float, epochs:int) -> list[np.float64]:
        costs:list[np.float64] = []
        for t in range(1, epochs+1):
            for _ in range(round(self.train_x.shape[1] / self.batch_size + 0.5 - 1e-7) if self.batch_size else 1):
                data = self.get_input()
                output, cache = self._forward(data, True)
                _, grads = self._backward(output, cache)
                grads = self.optimizer(grads, t)
                for l_i in range(len(self.layers)):
                    self.layers[l_i].update(grads["dw"][l_i] * learning_rate, grads["db"][l_i] * learning_rate)
            if not t % max(1, epochs // 10):
                y_hat = self.predict(self.train_x)
                cost = self.get_cost(y_hat, self.train_y)
                print(f"{t} Cost: {cost}; Accuracy: {self.get_accuracy(y_hat, self.train_y)}")
                costs.append(cost)
        y_hat, _ = self._forward(self.train_x, False)
        print(f"(Final Metrics) Cost: {self.get_cost(y_hat, self.train_y)}, Accuracy: {self.get_accuracy(y_hat, self.train_y)}")
        return costs