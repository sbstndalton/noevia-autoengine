import pytest
from bank import Bank

def test_missing_dst():
    b = Bank(); b.open("a", 100)
    with pytest.raises(KeyError):
        b.transfer("a", "nobody", 10)
    assert b.balances["a"] == 100
