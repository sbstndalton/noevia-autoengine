import pytest
from inventory import Inventory
def test_h():
    inv = Inventory(); inv.add("a", 2)
    with pytest.raises(KeyError):
        inv.remove("zzz", 1)
    inv.remove("a", 2)
    assert inv.count("a") == 0
    with pytest.raises(ValueError):
        inv.remove("a", 1)
    assert inv.count("a") == 0
