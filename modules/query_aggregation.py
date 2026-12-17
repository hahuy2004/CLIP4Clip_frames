"""IGSA query-score fusion, matching 0_CLIPKG4Vid_MUSE's Aggregator.

Input order is (variants, original queries, candidate videos). Variant zero
is always the original query. RRF uses the source implementation's actual
harmonic weights, not the outdated fixed-weight example in its docstring.
"""

import numpy as np


class Aggregator:
    NAMES = {
        1: "Weighted RRF",
        2: "Average Similarity",
        3: "True Majority Voting",
        4: "Max Similarity",
    }

    def __init__(self, strategy=1):
        if strategy not in self.NAMES:
            raise ValueError("aggregation_strategy must be one of 1, 2, 3, 4")
        self.strategy = strategy
        self.strategy_name = self.NAMES[strategy]

    def aggregate(self, sim_matrices):
        scores = np.asarray(sim_matrices)
        if scores.ndim != 3 or any(size == 0 for size in scores.shape):
            raise ValueError("Expected nonempty scores shaped (variants, queries, videos)")
        if not np.isfinite(scores).all():
            raise ValueError("Similarity scores contain NaN or infinity")
        if self.strategy == 2:
            return np.mean(scores, axis=0)
        if self.strategy == 4:
            return np.max(scores, axis=0)
        result = np.zeros(scores.shape[1:], dtype=np.float64)
        if self.strategy == 3:
            for variant in scores:
                result[np.arange(scores.shape[1]), np.argmax(variant, axis=1)] += 1
            return result + 1e-4 * scores[0]
        for index, variant in enumerate(scores):
            weight = 1.0 if index == 0 else 0.5 / index
            ranks = np.argsort(np.argsort(-variant, axis=1), axis=1)
            result += weight * (1.0 / (1.0 + ranks + 1))
        return result


def aggregate_query_scores(sim_matrix, n_queries, fqs_k, strategy):
    """Undo sample-major flattening, then fuse variants without mixing queries."""
    scores = np.asarray(sim_matrix)
    if fqs_k < 1:
        raise ValueError("fqs_k must be >= 1 when augmented evaluation is enabled")
    if scores.ndim != 2 or scores.shape[0] != n_queries * (fqs_k + 1):
        raise ValueError("Raw similarity rows do not match N * (1 + fqs_k)")
    stacked = scores.reshape(n_queries, fqs_k + 1, scores.shape[1]).transpose(1, 0, 2)
    return Aggregator(strategy).aggregate(stacked)
