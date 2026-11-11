from roman import to_roman, from_roman

def test_some():
    assert to_roman(1994) == "MCMXCIV"
    assert from_roman("XLII") == 42
