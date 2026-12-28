"""Stock reservation for the checkout flow."""


def reserve_stock(stock, items):
    """Atomically validate requested quantities before updating stock."""
    requested = {}
    for item in items:
        if item["quantity"] < 1:
            raise ValueError("Quantity must be positive")
        sku = item["sku"]
        requested[sku] = requested.get(sku, 0) + item["quantity"]
    for sku, quantity in requested.items():
        if stock.get(sku, 0) < quantity:
            raise ValueError(f"Insufficient inventory: {sku}")
    for sku, quantity in requested.items():
        stock[sku] -= quantity
