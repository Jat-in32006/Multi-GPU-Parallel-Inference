from typing import List


def partition_layers(n_layers: int, pp: int) -> List[int]:
    """Balanced split of layers over pipeline stages; the remainder goes to the first stages.
    Stage balance is an optimisation lever (embedding/lm_head make end stages heavier) -> docs/decisions.md."""
    if pp > n_layers:
        raise ValueError(f"pp={pp} exceeds n_layers={n_layers}")
    base, rem = divmod(n_layers, pp)
    return [base + (1 if i < rem else 0) for i in range(pp)]


def micro_batch_sizes(batch: int, n_micro: int) -> List[int]:
    if n_micro > batch:
        raise ValueError(f"n_micro={n_micro} exceeds batch={batch}")
    base, rem = divmod(batch, n_micro)
    return [base + (1 if i < rem else 0) for i in range(n_micro)]


def theoretical_bubble_fraction(pp: int, n_micro: int) -> float:
    """GPipe idle fraction (p-1)/(m+p-1), equal stage times, forward only, zero comm cost.
    Background knowledge (Huang et al. 2019); verify before citing. The MEASURED bubble is what we report."""
    return (pp - 1) / (n_micro + pp - 1)
