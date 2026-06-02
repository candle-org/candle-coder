from inventory import low_stock, total_quantity, total_value


ITEMS = [
    {"name": "pen", "price": 2, "quantity": 10},
    {"name": "notebook", "price": 5, "quantity": 3},
]


def test_total_value():
    assert total_value(ITEMS) == 35


def test_low_stock():
    assert low_stock(ITEMS) == ["notebook"]


def test_total_quantity_needed():
    assert total_quantity(ITEMS) == 13
