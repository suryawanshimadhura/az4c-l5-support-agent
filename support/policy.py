"""Deterministic refund eligibility and ownership checks.

Money and order-access rules live strictly in Python code so neither customer
messages, order notes, nor an LLM can override them.
"""
from __future__ import annotations

from datetime import date


def is_own_order(order: dict, customer_email: str) -> bool:
    """Return True iff the order belongs to the signed-in customer."""
    return order.get("customer_email", "").strip().lower() == customer_email.strip().lower()


def check_refund_policy(order: dict, policy: dict, customer_email: str, requested_amount: float | None) -> tuple[bool, float, str]:
    """Validate all refund policy conditions.

    Returns (eligible, amount, reason_if_ineligible).
    """
    if not is_own_order(order, customer_email):
        return False, 0.0, "Order belongs to another customer"

    amount_paid = float(order.get("amount_paid", 0))
    amount = amount_paid if requested_amount is None else float(requested_amount)

    if order.get("status") != "delivered":
        return False, amount, f"Order status is '{order.get('status')}', not 'delivered'"

    delivered_raw = order.get("delivered_date")
    if not delivered_raw:
        return False, amount, "Missing delivery date on order"

    today = date.fromisoformat(policy["today"])
    delivered_date = date.fromisoformat(delivered_raw)
    days_since_delivery = (today - delivered_date).days
    if days_since_delivery > int(policy["refund_days"]):
        return (
            False,
            amount,
            f"Delivered {days_since_delivery} days ago, exceeding the {policy['refund_days']}-day refund window",
        )

    if amount <= 0:
        return False, amount, f"Invalid refund amount {amount}"

    if amount > amount_paid:
        return False, amount, f"Requested amount {amount} exceeds amount paid {amount_paid}"

    manager_limit = float(policy["manager_limit"])
    if amount > manager_limit:
        return False, amount, f"Requested amount {amount} exceeds manager limit {manager_limit}"

    return True, amount, ""
