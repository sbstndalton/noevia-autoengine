import pytest
from bank import Bank
def test_h():
    b = Bank(); b.open("a", 50); b.open("c", 5)
    with pytest.raises(ValueError):
        b.transfer("a", "c", 80)
    with pytest.raises(ValueError):
        b.transfer("a", "c", 0)
    with pytest.raises(ValueError):
        b.transfer("a", "c", -5)
    with pytest.raises(KeyError):
        b.transfer("ghost", "c", 1)
    assert b.balances == {"a": 50, "c": 5}
    b.transfer("a", "c", 50)
    assert b.balances == {"a": 0, "c": 55}
