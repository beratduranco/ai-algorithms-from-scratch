import random
import numpy as np


def objective_surface(x: np.ndarray, y: np.ndarray, size: int, shift_x: float, shift_y: float) -> np.ndarray:
    """Generates a 2D surface with multiple local peaks and one global peak."""
    base = np.sin((x / size - shift_x) * np.pi) + np.sin((y / size - shift_y) * np.pi)
    ripples = 0.07 * np.cos(12 * (x / size - shift_x) * np.pi) + 0.07 * np.cos(12 * (y / size - shift_y) * np.pi)
    return base + ripples


def run_simulated_annealing(grid_size: int = 100, steps: int = 3000, tracks: int = 50) -> int:
    rng = np.random.default_rng(42)
    shift_x, shift_y = rng.random() - 0.5, rng.random() - 0.5

    grid = np.fromfunction(
        np.vectorize(lambda i, j: objective_surface(i, j, grid_size, shift_x, shift_y)),
        (grid_size, grid_size),
        dtype=int,
    )
    global_peak = np.unravel_index(np.argmax(grid), grid.shape)

    pos_x = rng.integers(0, grid_size, size=tracks)
    pos_y = rng.integers(0, grid_size, size=tracks)

    for step in range(steps):
        temperature = max(0.0, ((steps - step) / steps) ** 3 - 0.005)

        for i in range(tracks):
            cand_x = rng.integers(max(0, pos_x[i] - 2), min(grid_size, pos_x[i] + 3))
            cand_y = rng.integers(max(0, pos_y[i] - 2), min(grid_size, pos_y[i] + 3))

            current_score = grid[pos_x[i], pos_y[i]]
            candidate_score = grid[cand_x, cand_y]

            if candidate_score > current_score:
                pos_x[i], pos_y[i] = cand_x, cand_y
            elif temperature > 0 and random.random() < np.exp(-(current_score - candidate_score) / temperature):
                pos_x[i], pos_y[i] = cand_x, cand_y

    converged = sum(
        1 for j in range(tracks) if (pos_x[j], pos_y[j]) == global_peak
    )
    return converged


if __name__ == "__main__":
    hits = run_simulated_annealing()
    print(f"Tracks converged to global optimum: {hits}/50")
