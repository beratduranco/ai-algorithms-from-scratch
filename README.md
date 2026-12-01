# AI and Machine Learning Algorithms from Scratch

## Overview

Six standalone Python modules use NumPy to illustrate foundational methods in optimization, probabilistic inference, machine learning, natural language processing, and neural networks.

## Implemented Algorithms

| Algorithm | Concepts |
| --- | --- |
| Simulated annealing | Stochastic search, cooling schedules, and Metropolis acceptance |
| Bayesian inference | Sequential updating of prior odds with likelihood ratios |
| Linear regression | Ordinary least squares with `numpy.linalg.lstsq` and RMSE evaluation |
| k-nearest neighbors | Euclidean distance and majority voting |
| TF-IDF document comparison | Term weighting and Manhattan distance |
| Multilayer perceptron | Forward pass through two ReLU hidden layers and a linear output layer |

## Quickstart

1. Clone the repository and enter its root directory.

   ```sh
   git clone https://github.com/beratduranco/ai-algorithms-from-scratch.git
   cd ai-algorithms-from-scratch
   ```

2. Install dependencies with Python 3. On systems where Python 3 is invoked as `python3`, use that command in place of `python`.

   ```sh
   python -m pip install -r requirements.txt
   ```

3. Run the neural network example.

   ```sh
   python 06_neural_networks/mlp_forward_pass.py
   ```

## Project Structure

| Path | Contents |
| --- | --- |
| [`01_optimization/`](01_optimization/) | Simulated annealing |
| [`02_probabilistic_models/`](02_probabilistic_models/) | Bayesian inference |
| [`03_regression/`](03_regression/) | Linear regression |
| [`04_classification/`](04_classification/) | k-nearest neighbors |
| [`05_nlp/`](05_nlp/) | TF-IDF document comparison |
| [`06_neural_networks/`](06_neural_networks/) | MLP forward pass |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Example Output

The MLP example prints `Forward Pass Outputs:` followed by a NumPy array of shape `(2, 1)`. Each row contains one scalar model output for the corresponding five-feature sample. The script uses seed `42` to initialize the weights.
