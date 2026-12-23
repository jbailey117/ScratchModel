from typing import Protocol
import numpy as np
import numpy.typing as npt
from scipy.special import expit

class Activation(Protocol):
    def __call__(self, arr:npt.NDArray[np.float64], derive:bool=False) -> npt.NDArray[np.float64]: ...

class ReLU:
    def __call__(self, arr:npt.NDArray[np.float64], derive:bool=False) -> npt.NDArray[np.float64]:
        return (arr > 0).astype(float) if derive else np.maximum(0, arr)

class Sigmoid:
    def __call__(self, arr:npt.NDArray[np.float64], derive:bool=False) -> npt.NDArray[np.float64]:
        arr = expit(arr)
        return arr * (1 - arr) if derive else arr

class Leaky_ReLU:
    def __call__(self, arr:npt.NDArray[np.float64], derive:bool=False) -> npt.NDArray[np.float64]:
        filter_ = np.where(arr >= 0, 1, 0.01)
        return filter_ if derive else arr * filter_