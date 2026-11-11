import pytest
from inventory import Inventory

def test_overdraw():
    inv = Inventory()
    inv.add("apple", 3)
    with pytest.raises(ValueError):
        inv.remove("apple", 5)
    assert inv.count("apple") == 3
