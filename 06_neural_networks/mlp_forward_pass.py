import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def linear(z: np.ndarray) -> np.ndarray:
    return z


class TwoLayerMLP:
    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        # Architecture: Input(5) -> Hidden1(4) -> Hidden2(3) -> Output(1)
        self.w0 = rng.normal(0, 0.5, size=(5, 4))
        self.b0 = np.zeros(4)
        self.w1 = rng.normal(0, 0.5, size=(4, 3))
        self.b1 = np.zeros(3)
        self.w2 = rng.normal(0, 0.5, size=(3, 1))
        self.b2 = np.zeros(1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h1 = relu(np.dot(x, self.w0) + self.b0)
        h2 = relu(np.dot(h1, self.w1) + self.b1)
        out = linear(np.dot(h2, self.w2) + self.b2)
        return out


if __name__ == "__main__":
    model = TwoLayerMLP()
    sample_batch = np.array([
        [80.0, 2.0, 50.0, 3.0, 400.0],
        [45.0, 1.0, 15.0, 1.0, 150.0],
    ])
    outputs = model.forward(sample_batch)
    print("Forward Pass Outputs:\n", outputs)
