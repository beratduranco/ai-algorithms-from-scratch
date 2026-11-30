import math
import numpy as np


def compute_tfidf_vectors(corpus: list[str]) -> np.ndarray:
    tokenized_docs = [doc.lower().split() for doc in corpus]
    num_docs = len(tokenized_docs)
    vocabulary = sorted(set(word for doc in tokenized_docs for word in doc))

    doc_freq = {
        word: sum(1 for doc in tokenized_docs if word in doc) / num_docs
        for word in vocabulary
    }

    vectors = []
    for doc in tokenized_docs:
        doc_len = len(doc)
        vec = [
            (doc.count(word) / doc_len) * math.log(1.0 / doc_freq[word], 10)
            for word in vocabulary
        ]
        vectors.append(vec)

    return np.array(vectors, dtype=float)


def find_most_similar_pair(vectors: np.ndarray) -> tuple[int, int]:
    n = len(vectors)
    dist_matrix = np.full((n, n), np.inf, dtype=float)

    for i in range(n):
        for j in range(n):
            if i != j:
                dist_matrix[i, j] = np.sum(np.abs(vectors[i] - vectors[j]))

    idx = np.unravel_index(np.argmin(dist_matrix), dist_matrix.shape)
    return int(idx[0]), int(idx[1])


if __name__ == "__main__":
    documents = [
        "autonomous navigation systems optimize vessel fuel efficiency",
        "maritime carbon regulations require continuous engine telemetry",
        "vessel fuel efficiency improves with autonomous route optimization",
        "neural networks approximate nonlinear functions across layers",
    ]
    tfidf_matrix = compute_tfidf_vectors(documents)
    pair = find_most_similar_pair(tfidf_matrix)
    print(f"Most similar document indices: {pair}")
    print(f"Doc {pair[0]}: {documents[pair[0]]}")
    print(f"Doc {pair[1]}: {documents[pair[1]]}")
