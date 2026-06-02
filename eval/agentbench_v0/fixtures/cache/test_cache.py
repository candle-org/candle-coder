from cache import Cache


def test_delete_removes_value():
    cache = Cache()
    cache.set("token", "abc")
    assert cache.delete("token") is True
    assert cache.get("token") is None


def test_delete_missing_key():
    cache = Cache()
    assert cache.delete("missing") is False
