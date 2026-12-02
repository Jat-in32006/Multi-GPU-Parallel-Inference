import pytest

from tests import workers
from tests.helpers import launch


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_column_row_linear_match_dense(tp):
    launch(workers.linear_worker, tp, tp)
