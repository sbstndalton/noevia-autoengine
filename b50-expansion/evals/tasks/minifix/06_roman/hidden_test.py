import pytest
from roman import to_roman, from_roman
def test_h():
    assert to_roman(1) == "I" and to_roman(4) == "IV" and to_roman(3999) == "MMMCMXCIX" and to_roman(444) == "CDXLIV"
    for n in (1, 9, 14, 40, 90, 400, 2026, 3888):
        assert from_roman(to_roman(n)) == n
    for bad in (0, 4000, -3):
        with pytest.raises(ValueError):
            to_roman(bad)
