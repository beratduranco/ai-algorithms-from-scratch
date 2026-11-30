import numpy as np


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.sum((a - b) ** 2)))


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 3) -> np.ndarray:
    predictions = np.empty(len(X_test), dtype=int)
    for i, test_point in enumerate(X_test):
        distances = [euclidean_distance(train_point, test_point) for train_point in X_train]
        nearest_idx = np.argsort(distances)[:k]
        predictions[i] = int(np.round(np.mean(y_train[nearest_idx])))
    return predictions


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    class_0 = rng.normal(loc=[0.25, 0.25], scale=0.1, size=(10, 2))
    class_1 = rng.normal(loc=[0.75, 0.75], scale=0.1, size=(10, 2))

    X_train = np.vstack([class_0, class_1])
    y_train = np.array([0] * 10 + [1] * 10)

    X_test = np.array([[0.22, 0.30], [0.80, 0.72], [0.48, 0.51]])
    preds = knn_predict(X_train, y_train, X_test, k=3)
    print("Test Samples:\n", X_test)
    print("Predicted Classes (k=3):", preds)
