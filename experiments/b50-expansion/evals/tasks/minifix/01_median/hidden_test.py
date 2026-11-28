import pytest
from stats import median
def test_h():
    assert median([1, 2]) == 1.5
    assert median([5]) == 5
    assert median([10, -10, 0, 4]) == 2
    with pytest.raises(ValueError):
        median([])
