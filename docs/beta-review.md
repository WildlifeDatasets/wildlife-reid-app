# β-Stability review performance and limitations

Both modes use the [pinned Imageomics implementation](https://github.com/Imageomics/beta-stability/tree/e250c03b68d0413626e3014b31dc732876f2f923)
for threshold fitting, edge classification, stabilization, question selection and
human feedback. Review uses one question per batch, a target of 0.5 and the
upstream default budget of 1,000 answers. The budget counts reviews, including
unsure answers. It does not restrict the number of observations.

## What changes in large selection mode

The [upstream embedding adapter](https://github.com/Imageomics/beta-stability/blob/e250c03b68d0413626e3014b31dc732876f2f923/beta_stability/embeddings/embeddings.py)
retains distance chunks, constructs every off-diagonal score for calibration and
sorts complete rows. The [automatic neighborhood size](https://github.com/Imageomics/beta-stability/blob/e250c03b68d0413626e3014b31dc732876f2f923/beta_stability/algorithm_preparation.py)
can approach the number of observations when many predicted individuals are
singletons. The graph itself can then dominate memory.

Large selection mode fits the upstream threshold using all pairs up to 100,000
and a seeded uniform sample with replacement beyond that. It scans cosine
similarities in blocks of 128 rows. A spanning forest preserves the connected
components needed for the upstream neighborhood estimate. A partial selection
keeps up to 64 nearest neighbors per observation, with ties resolved by node
index. Incoming edges can raise a node's final degree above 64. This bounds
the initial edge count but still requires quadratic similarity work. A sample
can miss rare matches and a sparse graph can miss negative evidence.

The upstream [stopping check](https://github.com/Imageomics/beta-stability/blob/e250c03b68d0413626e3014b31dc732876f2f923/beta_stability/stability/algorithm.py)
can stop before calling its [candidate selector](https://github.com/Imageomics/beta-stability/blob/e250c03b68d0413626e3014b31dc732876f2f923/beta_stability/stability/candidates.py).
A component with weak positive links and no negative edges can appear fully
stable. Large selection mode consults that selector again before finishing,
honors the budget and skips pairs marked unsure. On 5,000 independent random
vectors the graph had one component and no negative edges. The selector still
found a link with stability 0.094. Questioning it split the component into two.
That result also illustrates a limitation. An uninformative embedding can yield
very poor groups even with this check. Review the output before using it.

## Reproducible synthetic benchmark

Run each command in a fresh Linux API process. Each uses seed 42, 64 dimensions,
150 simulated individuals, 10 observations per individual, unit Gaussian noise
and a simulated reviewer with access to the true identities.

```sh
python manage.py benchmark_beta_review --size 1500 --per-identity 10 --reviews 10
python manage.py benchmark_beta_review --size 1500 --per-identity 10 --reviews 10 --large
python manage.py benchmark_beta_review --size 5000 --large
```

| Mode | Initialization | Peak process RSS | Median update | Groups after 10 | Adjusted Rand index after 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 11.975 s | 799.7 MiB | 0.267 s | 451 | 0.7414 |
| Large selection | 2.426 s | 512.8 MiB | 0.116 s | 453 | 0.7401 |

These are single runs in a Linux ARM64 development container. Timing includes
first-use imports and excludes database reads, queue delay and browser rendering.
Both modes substantially overestimated the number of individuals at this budget.
The results support a speed advantage on this fixture. They cannot establish
accuracy on wildlife data. Compare held-out, expert-labeled observations from
the target species at equal review budgets before changing defaults.

## Operations

The dedicated worker keeps one graph in memory and releases the distance
cache after initialization. Switching selections, changing inputs, editing
history or restarting the worker can require reconstruction and replay.
Each update rechecks access and current input versions. PostgreSQL retains
the answers separately from expiring review links. The broker carries only
a selection UUID and generation token. Late results cannot replace a newer
generation. Retry a failed review from its page. A restart control appears
after 15 minutes in a queued or running state. It supersedes the old result
without terminating an already running computation.

Worker and web processes share the API container's memory budget. Large jobs
can still exhaust it. The web page paginates previews and validates the whole
selection before serving results. Recheck the upstream adapter and stopping
behavior on dependency upgrades because they depend on the pinned version.
