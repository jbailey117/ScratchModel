from typing import TYPE_CHECKING, Any, Protocol
import numpy as np
import numpy.typing as npt
if TYPE_CHECKING:
    from Util import Dense

class Optimizer(Protocol):
    def fit(self, layers:list["Dense"]) -> None: ...  
    def __call__(self, grads:dict[str, list[npt.NDArray[np.float64]]], t:int=-1) -> dict[str, list[npt.NDArray[np.float64]]]: ...

class GradientDescent:
    def fit(self, layers:list["Dense"]) -> None:
        pass

    def __call__(self, grads:dict[str, list[npt.NDArray[np.float64]]], t:int=-1) -> dict[str, list[npt.NDArray[np.float64]]]:
        return grads

class Momentum:
    def __init__(self, beta:float=0.9, correct_bias:bool = False) -> None:
        self.beta = beta
        self.correct_bias = correct_bias

    def fit(self, layers:list["Dense"]) -> None:
        self.vw:list[npt.NDArray] = [np.zeros(shape=l.weights.shape) for l in layers]
        self.vb:list[npt.NDArray] = [np.zeros(shape=l.biases.shape) for l in layers]

    def __call__(self, grads:dict[str, list[npt.NDArray[np.float64]]], t:int=-1) -> dict[str, list[npt.NDArray[np.float64]]]:
        adjusted_grads:dict[str, list[npt.NDArray[np.float64]]] = {
            'dw' : [np.zeros(shape=dw.shape) for dw in grads['dw']],
            'db' : [np.zeros(shape=db.shape) for db in grads['db']],
        }
        for i in range(len(grads['dw'])):
            self.vw[i] = self.beta * self.vw[i] + (1 - self.beta) * grads['dw'][i]
            self.vb[i] = self.beta * self.vb[i] + (1 - self.beta) * grads['db'][i]
            correction = 1 - self.beta ** t if self.correct_bias and t != -1 else 1
            adjusted_grads['dw'][i] = self.vw[i] / correction
            adjusted_grads['db'][i] = self.vb[i] / correction

        return adjusted_grads

class RMSProp:
    def __init__(self, beta:float=0.99, epsilon:float=1e-8, correct_bias:bool=False) -> None:
            self.beta = beta
            self.epsilon = epsilon
            self.correct_bias = correct_bias
    
    def fit(self, layers:list["Dense"]) -> None:
        self.sw:list[npt.NDArray[np.float64]] = [np.zeros(shape=l.weights.shape) for l in layers]
        self.sb:list[npt.NDArray[np.float64]] = [np.zeros(shape=l.biases.shape) for l in layers]

    def __call__(self, grads:dict[str, list[npt.NDArray[np.float64]]], t:int=-1) -> dict[str, list[npt.NDArray[np.float64]]]:
        adjusted_grads:dict[str, list[npt.NDArray[np.float64]]] = {
            'dw' : [np.zeros(shape=dw.shape) for dw in grads['dw']],
            'db' : [np.zeros(shape=db.shape) for db in grads['db']],
        }
        for i in range(len(grads['dw'])):
            self.sw[i] = self.beta * self.sw[i] + (1 - self.beta) * (grads['dw'][i] ** 2)
            self.sb[i] = self.beta * self.sb[i] + (1 - self.beta) * (grads['db'][i] ** 2)
            correction = 1 - self.beta ** t if self.correct_bias and t != -1 else 1
            adjusted_grads['dw'][i] = grads['dw'][i] / np.sqrt(self.sw[i] / correction + self.epsilon)
            adjusted_grads['db'][i] = grads['db'][i] / np.sqrt(self.sb[i] / correction + self.epsilon)

        return adjusted_grads

class Adam:
    def __init__(self, beta_m:float=0.9, beta_r:float=0.999, epsilon:float=1e-8) -> None:
        self.beta_m, self.beta_r = beta_m, beta_r
        self.epsilon = epsilon
        
    def fit(self, layers:list["Dense"]) -> None:
        # momentum cache
        self.vw:list[npt.NDArray] = [np.zeros(shape=l.weights.shape) for l in layers]
        self.vb:list[npt.NDArray] = [np.zeros(shape=l.biases.shape) for l in layers]

        # rsm cache
        self.sw:list[npt.NDArray[np.float64]] = [np.zeros(shape=l.weights.shape) for l in layers]
        self.sb:list[npt.NDArray[np.float64]] = [np.zeros(shape=l.biases.shape) for l in layers]

    def __call__(self, grads:dict[str, list[npt.NDArray[np.float64]]], t:int=-1) -> dict[str, list[npt.NDArray[np.float64]]]:
        adjusted_grads:dict[str, list[npt.NDArray[np.float64]]] = {
            'dw' : [np.zeros(shape=dw.shape) for dw in grads['dw']],
            'db' : [np.zeros(shape=db.shape) for db in grads['db']],
        }
        for i in range(len(grads['dw'])):
            # momentum calculations
            self.vw[i] = self.beta_m * self.vw[i] + (1 - self.beta_m) * grads['dw'][i]
            self.vb[i] = self.beta_m * self.vb[i] + (1 - self.beta_m) * grads['db'][i]
            correction_m = 1 - self.beta_m ** t

            # RSM calculations
            self.sw[i] = self.beta_r * self.sw[i] + (1 - self.beta_r) * (grads['dw'][i] ** 2)
            self.sb[i] = self.beta_r * self.sb[i] + (1 - self.beta_r) * (grads['db'][i] ** 2)
            correction_r = 1 - self.beta_r ** t

            # final calculations
            adjusted_grads['dw'][i] = (self.vw[i] / correction_m) / (np.sqrt(self.sw[i] / correction_r + self.epsilon))
            adjusted_grads['db'][i] = (self.vb[i] / correction_m) / (np.sqrt(self.sb[i] / correction_r + self.epsilon))

        return adjusted_grads