"""Measure one review mode per fresh process to keep peak RSS comparable."""

import json
import resource
import time

import numpy as np
from caidapp import beta_review
from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Benchmark β-Stability with seeded synthetic embeddings and a simulated reviewer."

    def add_arguments(self, parser):
        """Define the size, seed and noise of the synthetic benchmark."""
        parser.add_argument("--size", type=int, default=500)
        parser.add_argument("--large", action="store_true")
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--reviews", type=int, default=1)
        parser.add_argument("--per-identity", type=int, default=1)
        parser.add_argument("--noise", type=float, default=1.0)

    def handle(self, *args, **options):
        """Time pair suggestions on synthetic vectors and print the results as JSON."""
        size, per_id = options["size"], options["per_identity"]
        if size < 3 or per_id < 1 or options["reviews"] < 0:
            raise CommandError("Use at least three observations, positive group size and a nonnegative review count.")
        rng = np.random.default_rng(options["seed"])
        truth = np.arange(size) // per_id
        matrix = rng.normal(size=(size, 64))
        if per_id > 1:
            matrix = rng.normal(size=(truth[-1] + 1, 64))[truth] + options["noise"] * matrix
        vectors = dict(enumerate(matrix))
        decisions = []
        timings = []
        initial = None
        first = None
        for step in range(options["reviews"] + 1):
            start = time.perf_counter()
            labels, pair, unresolved = beta_review.suggest(
                vectors, decisions, cache_key="benchmark", scalable=options["large"]
            )
            timings.append(time.perf_counter() - start)
            if step == 0:
                first = pair
                initial = [labels[i] for i in range(size)]
            if not pair or step == options["reviews"]:
                break
            a, b = pair
            decisions.append((a, b, "correct" if truth[a] == truth[b] else "incorrect"))
        from sklearn.metrics import adjusted_rand_score

        self.stdout.write(
            json.dumps(
                {
                    "large": options["large"],
                    "size": size,
                    "seed": options["seed"],
                    "per_identity": per_id,
                    "initial_seconds": round(timings[0], 3),
                    "median_update_seconds": round(float(np.median(timings[1:])), 3) if decisions else None,
                    "peak_mib_linux": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                    "first_pair": first,
                    "reviews": len(decisions),
                    "unresolved": unresolved,
                    "initial_groups": len(set(initial)),
                    "final_groups": len(set(labels.values())),
                    "initial_ari": adjusted_rand_score(truth, initial) if per_id > 1 else None,
                    "final_ari": adjusted_rand_score(truth, [labels[i] for i in range(size)]) if per_id > 1 else None,
                }
            )
        )
