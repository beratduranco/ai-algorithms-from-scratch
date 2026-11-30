import numpy as np


def train_and_evaluate() -> None:
    rng = np.random.default_rng(42)
    true_weights = np.array([2800.0, 250.0, -45.0, 4500.0, 120.0])

    X_train = rng.uniform(low=[20, 1, 5, 1, 100], high=[140, 8, 60, 3, 1200], size=(8, 5))
    y_train = X_train @ true_weights + rng.normal(0, 1500, size=8)

    X_test = rng.uniform(low=[20, 1, 5, 1, 100], high=[140, 8, 60, 3, 1200], size=(3, 5))
    y_test = X_test @ true_weights

    estimated_weights = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
    predictions = X_test @ estimated_weights
    rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

    np.set_printoptions(precision=2, suppress=True)
    print("Estimated Coefficients:", estimated_weights)
    print("Test Predictions:      ", predictions)
    print(f"Test RMSE:             {rmse:.2f}")


if __name__ == "__main__":
    train_and_evaluate()
