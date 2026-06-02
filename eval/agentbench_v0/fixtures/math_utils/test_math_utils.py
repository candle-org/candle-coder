from math_utils import average, median


def test_average():
    assert average([2, 4, 6, 8]) == 5


def test_median_even():
    assert median([10, 2, 4, 8]) == 6


def test_median_odd():
    assert median([3, 1, 9]) == 3
