"""Checkout orchestration."""

from .cart import calculate_total
from .inventory import reserve_stock


def checkout(items, stock, discount_percent=0):
    """Price the order, reserve inventory and return a receipt."""
    if not items:
        raise ValueError("Cart is empty")
    total = calculate_total(items, discount_percent)
    reserve_stock(stock, items)
    return {"total_cents": total, "status": "confirmed"}
