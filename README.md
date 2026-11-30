# AI & Machine Learning Algorithms from Scratch

Pure NumPy implementations of foundational optimization, probabilistic reasoning, statistical learning, natural language processing, and neural network algorithms.

## Modules

| Directory | Algorithm | Core Concepts |
| :--- | :--- | :--- |
| `01_optimization` | Simulated Annealing | Stochastic search, cooling schedules, Metropolis acceptance criterion |
| `02_probabilistic_models` | Bayesian Inference | Prior/posterior odds, sequential likelihood ratio updates |
| `03_regression` | Linear Regression | Ordinary Least Squares (`np.linalg.lstsq`), RMSE evaluation |
| `04_classification` | k-Nearest Neighbors | Euclidean distance, non-parametric majority voting |
| `05_nlp` | TF-IDF Document Similarity | Term frequency, inverse document frequency, $L_1$ (Manhattan) distance |
| `06_neural_networks` | Multi-Layer Perceptron | Forward propagation, ReLU hidden activations, linear output layer |

## Quickstart

    pip install -r requirements.txt
    python 01_optimization/simulated_annealing.py
    python 05_nlp/tfidf_similarity.py
    python 06_neural_networks/mlp_forward_pass.py
