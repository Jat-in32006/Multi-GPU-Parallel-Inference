"""Greedy decoding with KV cache must reproduce the single-GPU token sequence exactly."""
import pytest

from tests import workers
from tests.helpers import launch


@pytest.mark.parametrize("tp,pp,m", [(1, 1, 1), (2, 1, 1), (1, 2, 2), (2, 2, 2)])
def test_generate_matches_reference(tp, pp, m):
    launch(workers.generate_worker, tp * pp, tp, pp, m, 4, 6, 5)
