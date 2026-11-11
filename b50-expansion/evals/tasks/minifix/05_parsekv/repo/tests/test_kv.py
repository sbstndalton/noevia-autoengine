from config import parse_kv

def test_simple():
    assert parse_kv("a=1;b=2") == {"a": "1", "b": "2"}

def test_spaces_and_eq():
    assert parse_kv("a=1; b = 2;c=x=y") == {"a": "1", "b": "2", "c": "x=y"}
