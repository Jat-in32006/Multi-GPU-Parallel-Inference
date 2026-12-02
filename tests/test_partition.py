import pytest

from pp.partition import micro_batch_sizes, partition_layers, theoretical_bubble_fraction


def test_partition_balanced_and_complete():
    assert partition_layers(12, 4) == [3, 3, 3, 3]
    assert partition_layers(4, 3) == [2, 1, 1]
    assert sum(partition_layers(30, 7)) == 30
    with pytest.raises(ValueError):
        partition_layers(2, 3)


def test_micro_batches():
    assert micro_batch_sizes(8, 4) == [2, 2, 2, 2]
    assert micro_batch_sizes(7, 3) == [3, 2, 2]
    with pytest.raises(ValueError):
        micro_batch_sizes(2, 3)


def test_theoretical_bubble_matches_worked_example():
    assert theoretical_bubble_fraction(4, 4) == pytest.approx(3 / 7)
    assert theoretical_bubble_fraction(4, 16) == pytest.approx(3 / 19)
    assert theoretical_bubble_fraction(1, 8) == 0.0
