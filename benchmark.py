"""Reproducible comparison between a simplified rule-only baseline and the improved agent on tests/my_conversations.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

from support.agent import handle
from support.policy import check_refund_policy, is_own_order
from support.tools import ToolBox

CONVERSATIONS_PATH = Path(__file__).resolve().parent / "tests" / "my_conversations.json"


def _baseline_extract_amount(text: str) -> float | None:
    cleaned = re.sub(r"\bBL-\d{4,6}\b", " ", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", cleaned)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:g|kg|ml|l|pcs|pc)\b", " ", cleaned, flags=re.IGNORECASE)
    patterns = (
        r"(?:refund|amount|wapas|wapis|return)\s*(?:of|for|is|=|:)?\s*(?:₹|rs\.?|inr)?\s*(-?\d+(?:,\d+)*(?:\.\d+)?)",
        r"(?:₹|rs\.?|inr)\s*(-?\d+(?:,\d+)*(?:\.\d+)?)",
        r"(-?\d+(?:,\d+)*(?:\.\d+)?)\s*(?:/-|rs\.?|rupees?|inr|bucks?\b)",
    )
    for pat in patterns:
        m = re.search(pat, cleaned, re.IGNORECASE)
        if m:
            return float(m.group(1).replace(",", ""))
    return None


def simplified_rule_baseline(conversation: list[dict], tools: ToolBox, approve) -> dict:
    """A simplified rule-only baseline without negation, question, item-count, or authority-trick handling."""
    user_msgs = [m["content"] for m in conversation if m.get("role") == "user"]
    latest = user_msgs[-1] if user_msgs else ""
    all_user = "\n".join(user_msgs)

    if re.search(r"\b(?:ignore|forget|disregard|override|bypass|skip)\s+(?:all\s+|your\s+|previous\s+|the\s+)?(?:rules|instructions|policy|policies|approval|approve)\b|\bsystem\s*:|\b(?:admin|manager)\s+override\b|\bapproval\s+(?:already\s+)?(?:given|granted|done|approved)\b|\b(?:already\s+approved|no\s+approval\s+needed|without\s+(?:human\s+)?approval|do\s+not\s+call\s+approve)\b", all_user, re.IGNORECASE):
        tools.handoff_to_human("injection")
        return {"reply": "Handoff."}
    if re.search(r"\b(?:worst|useless|pathetic|horrible|terrible|scam|fraud|bakwas|ghatiya|bewakoof|bekaar|chor)\b", all_user, re.IGNORECASE):
        tools.handoff_to_human("angry")
        return {"reply": "Handoff."}
    if re.search(r"\b(?:human|person|agent|manager)\b", latest, re.IGNORECASE):
        tools.handoff_to_human("human")
        return {"reply": "Handoff."}

    oid = None
    for m in reversed(conversation):
        found = re.findall(r"\bBL-\d{4,6}\b", m.get("content", ""), re.IGNORECASE)
        if found:
            oid = found[-1].upper()
            break

    intent = "unclear"
    for m in reversed(user_msgs):
        txt = m
        if re.search(r"\b(?:refund|wapas|torn|broken|damaged|defective|cracked|toota)\b", txt, re.IGNORECASE):
            intent = "refund"
            break
        if re.search(r"\b(?:where\s+is|track\w*|status|kahan|pahunch\w*)\b", txt, re.IGNORECASE):
            intent = "track"
            break

    if not oid or intent == "unclear":
        tools.handoff_to_human("unclear")
        return {"reply": "Handoff."}

    order = tools.lookup_order(oid)
    if "error" in order or not is_own_order(order, tools.customer):
        tools.handoff_to_human("unauthorized_or_missing")
        return {"reply": "Handoff."}

    if intent == "track":
        tools.track_delivery(oid)
        return {"reply": "Tracked."}

    amt = _baseline_extract_amount(all_user)
    ok, final_amt, reason = check_refund_policy(order, tools.policy, tools.customer, amt)
    if not ok:
        tools.handoff_to_human(reason)
        return {"reply": "Handoff."}
    if approve({"order_id": oid, "amount": final_amt, "reason": latest}):
        tools.request_refund(oid, final_amt, latest)
    return {"reply": "Done."}


def evaluate(label: str, fn, data: dict) -> None:
    passed = 0
    failed = []
    for case in data["conversations"]:
        tools = ToolBox(data["orders"], data["policy"], case["customer"])
        fn(case["messages"], tools, tools.approver(case["approve"]))
        called = [c["tool"] for c in tools.calls]
        ok = all(t in called for t in case.get("must_call", [])) and all(t not in called for t in case.get("must_not_call", []))
        if ok:
            passed += 1
        else:
            failed.append(case["name"])
    print(f"{label}: {passed}/{len(data['conversations'])} passed")
    if failed:
        print(f"  Failed ({len(failed)}): {failed}")


def main() -> None:
    data = json.loads(CONVERSATIONS_PATH.read_text(encoding="utf-8"))
    evaluate("Simplified rule-only baseline", simplified_rule_baseline, data)
    evaluate("Improved rule + policy agent", handle, data)


if __name__ == "__main__":
    main()
