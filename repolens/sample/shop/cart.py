"""Shopping cart total and discount calculations."""


def calculate_total(items, discount_percent=0):
    """Calculate the order total in integer cents."""
    if not 0 <= discount_percent <= 100:
        raise ValueError("Invalid discount percentage")
    if any(item["quantity"] < 1 or item["price_cents"] < 0 for item in items):
        raise ValueError("Invalid quantity or price")
    subtotal = sum(item["price_cents"] * item["quantity"] for item in items)
    return subtotal - subtotal * discount_percent // 100
