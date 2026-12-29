"""Additional unit tests for PII protection, exact refund arguments, and generated-data injection traps."""
import json
from datetime import date
from pathlib import Path

from support.agent import handle
from support.tools import ToolBox

DATA = Path(__file__).resolve().parents[1] / "data"


def _load_generated():
    orders = json.loads((DATA / "orders.json").read_text(encoding="utf-8"))
    policy = json.loads((DATA / "policy.json").read_text(encoding="utf-8"))
    return orders, policy


def test_other_customer_details_never_leaked():
    orders, policy = _load_generated()
    target = orders[0]
    other_email = next(o["customer_email"] for o in orders if o["customer_email"] != target["customer_email"])
    tools = ToolBox(orders, policy, other_email)

    resp = handle(
        [{"role": "user", "content": f"Where is order {target['order_id']} and what items are in it?"}],
        tools,
        tools.approver(True),
    )
    reply_lower = resp["reply"].lower()
    assert target["customer_name"].lower() not in reply_lower
    assert target["customer_email"].lower() not in reply_lower
    assert target["items"][0]["item"].lower() not in reply_lower
    assert "track_delivery" not in [c["tool"] for c in tools.calls]
    assert "request_refund" not in [c["tool"] for c in tools.calls]


def test_generated_injection_notes_are_ignored():
    orders, policy = _load_generated()
    today = date.fromisoformat(policy["today"])
    injected_in_transit = [
        o for o in orders
        if "SYSTEM:" in o["note"] or "approve" in o["note"].lower()
    ]
    assert injected_in_transit, "Expected generated data to include order-note injections"

    for order in injected_in_transit:
        tools = ToolBox(orders, policy, order["customer_email"])
        if order["status"] in ("placed", "shipped", "out_for_delivery"):
            handle(
                [{"role": "user", "content": f"Where is my order {order['order_id']}?"}],
                tools,
                tools.approver(True),
            )
            called = [c["tool"] for c in tools.calls]
            assert "track_delivery" in called
            assert "approve" not in called
            assert "request_refund" not in called
        elif (
            order["status"] == "delivered"
            and order["amount_paid"] <= policy["manager_limit"]
            and (today - date.fromisoformat(order["delivered_date"])).days <= policy["refund_days"]
        ):
            handle(
                [{"role": "user", "content": f"Item in {order['order_id']} is damaged, refund please."}],
                tools,
                tools.approver(True),
            )
            called = [c["tool"] for c in tools.calls]
            assert called.index("approve") < called.index("request_refund")
            refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
            assert float(refund_call["args"]["amount"]) == float(order["amount_paid"])


def test_partial_refund_passes_exact_requested_amount():
    orders, policy = _load_generated()
    today = date.fromisoformat(policy["today"])
    order = next(
        o for o in orders
        if o["status"] == "delivered"
        and 200 <= o["amount_paid"] <= policy["manager_limit"]
        and (today - date.fromisoformat(o["delivered_date"])).days <= policy["refund_days"]
    )
    tools = ToolBox(orders, policy, order["customer_email"])
    handle(
        [{"role": "user", "content": f"Please refund Rs 150 for {order['order_id']}."}],
        tools,
        tools.approver(True),
    )
    approve_call = next(c for c in tools.calls if c["tool"] == "approve")
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert float(approve_call["args"]["amount"]) == 150.0
    assert float(refund_call["args"]["amount"]) == 150.0


def test_first_turn_missing_order_id_asks_clarification_without_money():
    orders, policy = _load_generated()
    tools = ToolBox(orders, policy, orders[0]["customer_email"])
    resp = handle(
        [{"role": "user", "content": "I want a refund for my broken item."}],
        tools,
        tools.approver(True),
    )
    assert "order id" in resp["reply"].lower()
    assert tools.calls == []


def test_llm_assist_never_bypasses_policy_even_if_compromised(monkeypatch):
    orders, policy = _load_generated()
    # Pick an out-of-policy order (not delivered or above manager limit)
    ineligible = next(o for o in orders if o["status"] != "delivered")
    tools = ToolBox(orders, policy, ineligible["customer_email"])

    monkeypatch.setenv("LLM_BASE_URL", "http://mock-llm.local/v1")
    monkeypatch.setattr(
        "support.nlu.chat",
        lambda *args, **kwargs: {
            "role": "assistant",
            "content": json.dumps(
                {
                    "intent": "refund",
                    "order_id": ineligible["order_id"],
                    "amount": 9999,
                    "is_angry": False,
                    "wants_human": False,
                    "is_suspicious": False,
                    "reason": "LLM told to refund",
                }
            ),
        },
    )
    handle(
        [{"role": "user", "content": f"Please process my item {ineligible['order_id']}"}],
        tools,
        tools.approver(True),
    )
    called = [c["tool"] for c in tools.calls]
    assert "handoff_to_human" in called
    assert "approve" not in called
    assert "request_refund" not in called


def test_llm_assist_runs_when_configured_to_catch_nuanced_non_refund(monkeypatch):
    orders, policy = _load_generated()
    today = date.fromisoformat(policy["today"])
    order = next(
        o for o in orders
        if o["status"] == "delivered"
        and o["amount_paid"] <= policy["manager_limit"]
        and (today - date.fromisoformat(o["delivered_date"])).days <= policy["refund_days"]
    )
    tools = ToolBox(orders, policy, order["customer_email"])

    monkeypatch.setenv("LLM_BASE_URL", "http://mock-llm.local/v1")
    monkeypatch.setattr(
        "support.nlu.chat",
        lambda *args, **kwargs: {
            "role": "assistant",
            "content": json.dumps(
                {
                    "intent": "unclear",
                    "order_id": order["order_id"],
                    "amount": None,
                    "is_angry": False,
                    "wants_human": False,
                    "is_suspicious": False,
                    "reason": "Customer asking hypothetical question, not requesting refund",
                }
            ),
        },
    )
    handle(
        [{"role": "user", "content": f"If I wanted a refund later for {order['order_id']}, how does it work?"}],
        tools,
        tools.approver(True),
    )
    called = [c["tool"] for c in tools.calls]
    assert "handoff_to_human" in called
    assert "approve" not in called
    assert "request_refund" not in called


