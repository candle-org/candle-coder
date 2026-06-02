from greeter import greeting


def test_greeting_plain():
    assert greeting("Ada") == "Hello, Ada"


def test_greeting_excited():
    assert greeting("Ada", excited=True) == "Hello, Ada!"
