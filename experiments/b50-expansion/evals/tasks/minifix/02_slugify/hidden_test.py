from textutil import slugify
def test_h():
    assert slugify("--A--b--") == "a-b"
    assert slugify("C++ & Rust 2026") == "c-rust-2026"
    assert slugify("!!!") == ""
    assert slugify("already-ok") == "already-ok"
