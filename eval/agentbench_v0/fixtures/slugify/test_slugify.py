from slugify import slugify


def test_basic():
    assert slugify("Hello World") == "hello-world"


def test_strip_and_collapse():
    assert slugify("  Multiple   Spaces ") == "multiple-spaces"


def test_special_characters():
    assert slugify("Hello, World!") == "hello-world"
