"""Bounded-memory score inputs for the pinned Imageomics preparation API."""

import numpy as np
from scipy.cluster.hierarchy import DisjointSet

SAMPLE_PAIRS = 100_000
MAX_NEIGHBORS = 64
BLOCK_ROWS = 128


class BlockNeighbors:
    """Supply scores and edges to the authors' classifier without a dense distance cache.

    Only supports the app's single cosine verifier, automatic K, and no random
    or bottom-k edges. The upstream engine still fits the threshold, estimates
    K, classifies every retained edge and handles the entire review loop.
    """

    def __init__(self, base):
        self.base = base
        self.ids = base.ids
        matrix = base.embeddings
        self.unit = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def get_score(self, a, b):
        """Return the similarity score of one pair from the wrapped matcher."""
        return self.base.get_score(a, b)

    def get_all_scores(self):
        """Uniform, repeatable off-diagonal pairs. Never allocate a full pair index for large N."""
        n = len(self.ids)
        count = n * (n - 1) // 2
        if count <= SAMPLE_PAIRS:
            left, right = np.triu_indices(n, 1)
        else:
            rng = np.random.default_rng(42)
            left = rng.integers(n, size=SAMPLE_PAIRS)
            right = rng.integers(n - 1, size=SAMPLE_PAIRS)
            right += right >= left
        scores = np.empty(len(left))
        for start in range(0, len(left), 512):
            part = slice(start, start + 512)
            cosine = np.einsum("ij,ij->i", self.unit[left[part]], self.unit[right[part]])
            scores[part] = self.base.get_score_from_cosine_distance(np.clip(1 - cosine, 0, 2))
        return scores

    def get_edges(
        self, *, topk, upper_threshold=None, botk=0, target_edges=0, target_proportion=None, lower_threshold=None
    ):
        """Return the nearest-neighbor edges that keep the review graph connected."""
        if botk or target_edges or target_proportion or lower_threshold is not None:
            raise ValueError("Block review requires nearest-neighbor initialization.")
        n = len(self.ids)
        # Upstream's automatic K estimator only needs connectivity. A spanning
        # forest preserves exactly that, even for an almost complete graph.
        components = DisjointSet(self.ids) if upper_threshold is not None else None
        k = min(topk, n - 1, MAX_NEIGHBORS)
        for start in range(0, n, BLOCK_ROWS):
            block = self.unit[start : start + BLOCK_ROWS] @ self.unit.T
            scores = self.base.get_score_from_cosine_distance(np.clip(1 - block, 0, 2))
            for i, row in enumerate(scores, start):
                if components is not None:
                    for j in np.flatnonzero(row[i + 1 :] > upper_threshold) + i + 1:
                        if components.merge(i, int(j)):
                            yield i, int(j), row[j]
                            if components.n_subsets == 1:
                                return
                elif k:
                    row[i] = -np.inf
                    # Resolve ties by node index, including ties on the K boundary.
                    cutoff = np.partition(row, n - k)[n - k]
                    above = np.flatnonzero(row > cutoff)
                    tied = np.flatnonzero(row == cutoff)[: k - len(above)]
                    for j in np.concatenate((above, tied)).tolist():
                        yield min(i, j), max(i, j), row[j]
