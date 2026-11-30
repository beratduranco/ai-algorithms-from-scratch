import numpy as np

FAIR_DIST = [1 / 6] * 6
BIASED_DIST = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]


def sample_observations(biased: bool, n_trials: int = 10, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    probs = BIASED_DIST if biased else FAIR_DIST
    return rng.choice(6, size=n_trials, p=probs) + 1


def bayesian_classifier(observations: np.ndarray) -> tuple[bool, float]:
    odds = 1.0  # Prior odds 1:1
    for outcome in observations:
        likelihood_ratio = BIASED_DIST[outcome - 1] / FAIR_DIST[outcome - 1]
        odds *= likelihood_ratio
    return odds > 1.0, odds


if __name__ == "__main__":
    seq = sample_observations(biased=True)
    is_biased, final_odds = bayesian_classifier(seq)
    print(f"Observations: {seq.tolist()}")
    print(f"Posterior Odds (Biased vs Fair): {final_odds:.4f} -> Predicted Biased: {is_biased}")
