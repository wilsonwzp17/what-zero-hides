"""Four questions, four readings. The evaluator can use one row or all four."""
from itertools import permutations

import numpy as np
from scipy.optimize import minimize

INDEX = np.arange(4)
PERMUTATIONS = np.array(list(permutations(range(4))))


def choose(scores, token_ids):
    """Pick each row's largest logit, breaking ties by lowest token ID."""
    high = scores.max(axis=-1, keepdims=True)
    return np.where(scores == high, token_ids[..., None, :], 50304).min(axis=-1)


def totals(scores):
    """The 24 assignment sums in lexicographic order, identity first."""
    x = np.asarray(scores, dtype=np.float64)
    if x.shape[-2:] != (4, 4) or not np.isfinite(x).all():
        raise ValueError("Expected finite 4 by 4 scores")
    return sum(x[..., i, PERMUTATIONS[:, i]] for i in INDEX)


def margin(scores):
    """In the archived order the labels are on the diagonal. Ties fail."""
    s = totals(scores)
    return s[..., 0] - s[..., 1:].max(axis=-1)


def centered(scores):
    return scores - scores.mean(axis=-2, keepdims=True)


def loss_and_gradient(offsets, scores, numbers):
    """Balanced four-way log loss up to a constant, plus a squared penalty.

    Each column is correct once. For the offset gradient its total target
    count is one, regardless of which row it belongs to.
    """
    adjustment = offsets[:90][numbers] + offsets[90:]
    z = scores + adjustment[:, None, :]
    z -= z.max(2, keepdims=True)
    weights = np.exp(z)
    denom = weights.sum(2, keepdims=True)
    loss = (np.log(denom[:, :, 0]) - z.mean(2)).mean() + .00005 * (offsets @ offsets)
    residual = (weights / denom).mean(1) - .25
    tokens = np.bincount(numbers.ravel(), weights=residual.ravel(), minlength=90)
    gradient = np.r_[tokens / len(numbers), residual.mean(0)] + .0001 * offsets
    return loss, gradient


def fit_offsets(calibration_scores, numbers):
    """Fit one offset per reading and one per slot on the older panel."""
    z = calibration_scores.astype(np.float64)
    if z.shape != (len(numbers), 4, 4) or not np.isfinite(z).all():
        raise ValueError("Malformed calibration panel")
    if numbers.shape != (len(z), 4) or (numbers < 0).any() or (numbers >= 90).any():
        raise ValueError("Unexpected reading index")
    if (np.diff(np.sort(numbers, axis=1), axis=1) == 0).any():
        raise ValueError("Readings must be distinct")
    z -= z.mean(axis=2, keepdims=True)
    start = np.zeros(94)
    for tolerance in (1e-13, 1e-15):
        result = minimize(loss_and_gradient, start, args=(z, numbers), method="L-BFGS-B",
                          jac=True, options=dict(maxiter=1000, gtol=1e-9, ftol=tolerance,
                                                 maxls=80, maxcor=25))
        if np.abs(result.jac).max() <= 1e-6 and np.isfinite(result.x).all():
            return result.x
        start = result.x
    raise ArithmeticError("The calibration fit did not converge")


def apply_offsets(scores, numbers, offsets):
    return scores + (offsets[:90][numbers] + offsets[90:])[:, None, :]


def greedy(scores, tokens, cities):
    """Take the widest winning margin, then remove that row and column."""
    s = scores.astype(float)
    rows = np.ones((len(s), 4), dtype=bool)
    result = np.empty((len(s), 4), dtype=int)
    idx = np.arange(len(s))
    for _ in range(3):
        ranked = np.sort(s, axis=2)
        gap = np.where(rows, ranked[:, :, -1] - ranked[:, :, -2], -np.inf)
        i = np.where(gap == gap.max(1, keepdims=True), cities, 50304).argmin(1)
        z = s[idx, i]
        j = np.where(z == z.max(1, keepdims=True), tokens, 50304).argmin(1)
        result[idx, i] = j
        rows[idx, i] = False
        s[idx, :, j] = -np.inf
    i = rows.argmax(1)
    result[idx, i] = np.isfinite(s[idx, i]).argmax(1)
    return (result == INDEX).all(1)


def shuffled_wins(scores):
    """Keep every true score in place. Permute the other three within each row.

    The labels are used here, so this is a diagnostic only. Return total
    strict successes over all 6**4 rearrangements of each table.
    """
    variants = []
    for i in INDEX:
        cols = np.tile(INDEX, (6, 1))
        other = np.delete(INDEX, i)
        cols[:, other] = list(permutations(other))
        variants.append(cols)
    index = np.indices((6,) * 4).reshape(4, -1)
    orders = np.stack([cols[index[i]] for i, cols in enumerate(variants)], axis=1)
    # A row shift preserves the winner and avoids summing large common values.
    delta = scores - np.diagonal(scores, axis1=1, axis2=2)[:, :, None]
    # If every row wins strictly, all rearrangements succeed. If none does,
    # a cycle of at-least-as-good alternatives rules out a unique correct sum.
    unique = (delta < 0).sum(2) == 3
    count = int(unique.all(1).sum()) * len(orders)
    for matrix in delta[unique.any(1) & ~unique.all(1)]:
        variants = matrix[INDEX[:, None], orders]
        count += int((margin(variants) > 0).sum())
    return count
