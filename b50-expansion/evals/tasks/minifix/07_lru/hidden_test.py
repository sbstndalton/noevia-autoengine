from lru import LRUCache
def test_h():
    c = LRUCache(2)
    c.put("a", 1); c.put("b", 2)
    assert c.get("a") == 1
    c.put("c", 3)
    assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
    c.put("a", 10); c.put("d", 4)
    assert c.get("c") is None and c.get("a") == 10 and c.get("d") == 4
    assert len(c.data) == 2
