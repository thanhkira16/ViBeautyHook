"""Exact clustered Spearman bootstrap using weighted midranks."""

import numpy as np
from numba import njit


@njit(cache=True)
def bootstrap_correlations(data, creator, draws):
    """Return correlations of column zero with each subsequent column."""
    sizes = np.empty(len(data))
    ranks = np.empty(data.shape)
    order = np.empty(data.shape, dtype=np.int64)
    boundaries = np.ones(data.shape, np.bool_)
    for column in range(data.shape[1]):
        order[:, column] = np.argsort(data[:, column])
        for i in range(1, len(data)):
            boundaries[i, column] = (
                data[order[i, column], column] != data[order[i - 1, column], column]
            )
    output = np.full((len(draws), data.shape[1] - 1), np.nan)
    for sample, counts in enumerate(draws):
        total = 0.0
        for i in range(len(data)):
            sizes[i] = counts[creator[i]]
            total += sizes[i]
        center = (total + 1) / 2
        for column in range(data.shape[1]):
            cumulative = 0.0
            left = 0
            while left < len(data):
                right = left + 1
                mass = sizes[order[left, column]]
                while right < len(data) and not boundaries[right, column]:
                    mass += sizes[order[right, column]]
                    right += 1
                midrank = cumulative + (mass + 1) / 2 - center
                for i in range(left, right):
                    ranks[order[i, column], column] = midrank
                cumulative += mass
                left = right
        actual_variance = 0.0
        for i in range(len(data)):
            actual_variance += sizes[i] * ranks[i, 0] ** 2
        for column in range(1, data.shape[1]):
            prediction_variance = covariance = 0.0
            for i in range(len(data)):
                weight = sizes[i]
                prediction_variance += weight * ranks[i, column] ** 2
                covariance += weight * ranks[i, 0] * ranks[i, column]
            if actual_variance > 0 and prediction_variance > 0:
                output[sample, column - 1] = covariance / np.sqrt(
                    actual_variance * prediction_variance
                )
    return output
