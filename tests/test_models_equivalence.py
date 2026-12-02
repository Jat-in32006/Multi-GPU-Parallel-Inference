"""Week 3-6 correctness: TP block/model, PP stages + micro-batching, and TP x PP all match the single-GPU reference."""
import pytest

from tests import workers
from tests.helpers import launch

# (tp, pp, n_micro, batch, seq, split)
CASES = [
    (1, 1, 1, 4, 8, None),    # degenerate: parallel code path with no parallelism
    (2, 1, 1, 4, 8, None),    # tensor parallel only
    (4, 1, 1, 4, 8, None),    # TP=4 (heads=4 -> 1 head per rank)
    (1, 2, 1, 4, 8, None),    # pipeline only, single micro-batch
    (1, 2, 4, 4, 8, None),    # pipeline with micro-batches
    (1, 3, 3, 6, 8, None),    # uneven split of 4 layers -> [2,1,1]
    (1, 2, 2, 4, 8, [3, 1]),  # custom stage split
    (2, 2, 2, 4, 8, None),    # TP x PP
]


@pytest.mark.parametrize("tp,pp,m,b,s,split", CASES)
def test_forward_matches_reference(tp, pp, m, b, s, split):
    launch(workers.model_worker, tp * pp, tp, pp, m, b, s, split)


@pytest.mark.parametrize("tp,pp,m", [(2, 2, 2), (2, 2, 4)])
def test_scatter_gather_p2p_matches_reference(tp, pp, m):
    """Week-9 optimisation: send 1/tp of the activation between stages; results must be unchanged."""
    launch(workers.model_worker, tp * pp, tp, pp, m, 4, 8, None, True)
