import pytest
from config import parse_kv
def test_h():
    assert parse_kv("") == {}
    assert parse_kv(";;k = v ;") == {"k": "v"}
    assert parse_kv("u=http://h/?q=1") == {"u": "http://h/?q=1"}
    with pytest.raises(ValueError):
        parse_kv("a=1;oops")
