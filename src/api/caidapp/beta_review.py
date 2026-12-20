"""Adapter for Imageomics β-Stability's in-memory review loop."""

import logging

# Worker-local optimization only. The database remains sufficient for a cold restart.
_warm = None
SCORES = {"correct": 1.0, "incorrect": 0.0, "cant_tell": None}


class InvalidThreshold(ValueError):
    """The upstream classifier cannot normalize confidence for this selection."""


def _prepare(ids, vectors, *, scalable=False):
    # The upstream package configures the root logger on first import. Keep
    # Django's level and defer these heavy imports until a guided review starts.
    root = logging.getLogger()
    level = root.level
    try:
        from beta_stability.algorithm_preparation import get_initial_edges, prepare_stability
        from beta_stability.config import load_mapping
        from beta_stability.embeddings.embeddings import Embeddings

        logging.getLogger("beta_stability").setLevel(logging.WARNING)
    finally:
        root.setLevel(level)

    config = load_mapping(
        {
            "algorithm": {"initial_topk": "auto"},
            "stability": {"verifier_name": "embedding_1", "simulate_human": False, "edges_per_review_batch": 1},
            "edge_weights": {
                "verifier_names": "embedding_1 ui_human",
                "classifier_thresholds": {"embedding_1": "auto(0.2)"},
            },
        }
    )
    # Upstream estimates population size using contiguous zero-based node IDs.
    nodes = dict(enumerate(ids))
    embeddings = Embeddings([vectors[pk] for pk in ids], nodes, print_func=logging.getLogger(__name__).debug)
    verifier = embeddings
    if scalable:
        from .beta_neighbors import BlockNeighbors

        verifier = BlockNeighbors(embeddings)
    common = {
        "node2uuid": nodes,
        "embeddings_dict": {"embedding_1": verifier},
        "verifier_name": "embedding_1",
        "cluster_validator": None,
        "target_edges": config["algorithm"]["target_edges"],
        "target_proportion": None,
        "initial_botk": config["algorithm"]["initial_botk"],
    }
    try:
        algorithm = prepare_stability(common, config)
        _, classifier = algorithm.classifier_manager.classifier_units["embedding_1"]
        if not 0 < classifier.threshold < 1:
            raise InvalidThreshold
        edges = get_initial_edges(common, config)
        batch = algorithm.step(edges)
    finally:
        # The upstream method cache otherwise retains every request's vectors.
        embeddings.get_score.cache_clear()
        # The fitted graph no longer needs the quadratic distance matrix.
        embeddings._distance_matrices.clear()
    while algorithm.phase == "PHASE0":
        batch = algorithm.step([])
    return algorithm, batch


def _check_completion(algorithm, batch):
    """Check upstream candidate pools for weak links missed by get_graph_stats()."""
    if batch:
        return batch, True
    from beta_stability.stability.candidates import pools

    candidates = pools(
        algorithm.graph,
        alpha=algorithm.target_alpha,
        include_weak_positive=algorithm.review_weakest_positive,
        review_positive_inactive=algorithm.review_positive_inactive,
    )
    remaining = candidates["internal"] + candidates["external"]
    if algorithm.num_human_reviews < algorithm.max_human_reviews:
        for candidate in sorted(remaining, key=lambda item: item.stability):
            a, b = candidate.review_edge
            if (min(a, b), max(a, b)) not in algorithm.cant_tell:
                # The upstream loop stopped before consulting its own selector.
                # Re-enter active review so the next verdict goes through step().
                algorithm.phase = "ACTIVE_REVIEW"
                return [(a, b, algorithm.graph.get_edge(a, b).score)], True
    return [], bool(remaining)


def suggest(vectors, decisions, *, cache_key=None, scalable=False, load_vectors=None):
    """Advance the single-consumer worker's graph or rebuild after an edit or restart."""
    global _warm
    if cache_key is not None:
        cache_key = (cache_key, scalable)
    ids = sorted(vectors)
    index = {pk: i for i, pk in enumerate(ids)}
    applied = 0
    if (
        cache_key is not None
        and _warm is not None
        and _warm[0] == cache_key
        and decisions[: len(_warm[1])] == _warm[1]
    ):
        _, previous, algorithm, batch = _warm
        applied = len(previous)
        _warm = None  # Do not reuse a graph if an update fails halfway through.
    else:
        _warm = None
        if load_vectors is not None:
            vectors = load_vectors(vectors)
        algorithm, batch = _prepare(ids, vectors, scalable=scalable)
    if scalable:
        batch, unresolved = _check_completion(algorithm, batch)
    for left, right, verdict in decisions[applied:]:
        a, b = index[left], index[right]
        if algorithm.graph.has_edge(a, b):
            batch = algorithm.step([(a, b, SCORES[verdict], "ui_human")])
            if scalable:
                batch, unresolved = _check_completion(algorithm, batch)

    _, clusters = algorithm.graph.get_clustering()
    labels = {pk: clusters[i] for i, pk in enumerate(ids)}
    pair = None
    if batch:
        a, b, _ = batch[0]
        pair = tuple(sorted((ids[a], ids[b])))
    if not scalable:
        stats = algorithm.graph.get_graph_stats()
        unresolved = min(stats["min_internal_stability"], stats["min_external_stability"]) < algorithm.target_alpha
    if cache_key is not None:
        _warm = (cache_key, decisions.copy(), algorithm, batch)
    return labels, pair, unresolved
