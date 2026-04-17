"""
Demo 8 – Resumable AI Procurement Agent (LangGraph Persistence + Interrupt)

Scenario: An AI agent handles purchase requests. When a purchase exceeds
€10,000 it must pause for manager approval — which may come hours or days later.

The graph:

  START → lookup_vendors → fetch_pricing → compare_quotes
        → request_approval (INTERRUPTS here — process exits!)
        → submit_purchase_order → notify_employee → END

To simulate a real-world "late second invocation" across process restarts,
we use SqliteSaver (file-based checkpoint) and two CLI modes:

  python demo8.1-purchase-agent.py              # First run  — steps 1-3, then suspends
  python demo8.1-purchase-agent.py --resume     # Second run — manager approves, steps 5-6

Between the two runs the Python process exits completely.  The full agent
state (vendor data, pricing, chosen quote) survives on disk in SQLite.
"""

import sys
import os
import sqlite3
import time
import re
import requests
from typing import Annotated, TypedDict

from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langchain_google_genai import ChatGoogleGenerativeAI

# ─── STATE ────────────────────────────────────────────────────────────────────

class ProcurementState(TypedDict):
    request: str
    quantity: int
    best_product: dict
    vendors: list[dict]
    quotes: list[dict]
    best_quote: dict
    approval_status: str
    po_number: str
    notification: str


# ─── LLM (only used for notification step) ───────────────────────────────────

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# ─── TOOL ─────────────────────────────────────────────────────────────────────

# @tool
# def get_unit_price(vendor: str) -> float:
#     """Return unit price for a vendor."""
#     prices = {
#         "Dell": 248.0,
#         "Lenovo": 235.0,
#         "HP": 259.0,
#     }
#     return prices[vendor]
def fetch_laptop_products():
    url = "https://dummyjson.com/products/category/laptops"
    response = requests.get(url)
    data = response.json()

    return data.get("products", [])

# ─── NODE 1 ──────────────────────────────────────────────────────────────────

def lookup_vendors(state: ProcurementState) -> dict:
    match = re.search(r"(\d+)\s+laptops?", state["request"].lower())
    quantity = int(match.group(1)) if match else 1
    print("\n[Step 1] Looking up vendors...")

    vendors = [
        {"name": "Dell", "id": "V-001"},
        {"name": "Lenovo", "id": "V-002"},
        {"name": "HP", "id": "V-003"},
    ]

    for v in vendors:
        print(f"   Found: {v['name']}")

    return {
    "vendors": vendors,
    "quantity": quantity
    }   


# ─── NODE 2  ────────────────────────────────────────────────

def fetch_pricing(state: ProcurementState) -> dict:
    print("\n[Step 2] Fetching real laptop products from API...")

    products = fetch_laptop_products()
    quantity = state.get("quantity", 1)

    def is_available(p):
    # DummyJSON has no delivery time data.
    # We assume items in stock are deliverable within 2 weeks.
        return p.get("stock", 0) > 0

    valid_products = [p for p in products if is_available(p)]

    if not valid_products:
        print("⚠ No valid products found — using fallback price")

        fallback_price = 500  # sensible default

        return {
            "best_product": {
                "title": "Generic Laptop (Fallback)",
                "price": fallback_price,
                "stock": 0
            },
            "unit_price": fallback_price,
            "quantity": quantity,
            "total": fallback_price * quantity,
        }

    # pick cheapest
    best_product = min(valid_products, key=lambda p: p["price"])

    unit_price = best_product["price"]
    total = unit_price * quantity

    print(f"   Selected product: {best_product['title']}")
    print(f"   Unit price: €{unit_price}")
    print(f"   Total: €{total}")

    return {
        "best_product": {
            "title": best_product["title"],
            "price": unit_price,
            "stock": best_product["stock"]
        },
        "unit_price": unit_price,
        "quantity": quantity,
        "total": total,
    }

# ─── NODE 3 ──────────────────────────────────────────────────────────────────
def compare_quotes(state):
    print("\n[Step 3] Finalizing quote from selected product...")

    best_product = state.get("best_product") or {}
    unit_price = state.get("unit_price") or best_product.get("price") or 0
    quantity = state.get("quantity") or 1

    total = unit_price * quantity

    return {
        "best_quote": {
            "vendor": best_product.get("title", "Unknown"),
            "unit_price": unit_price,
            "total": total,
        }
    }

def route_after_comparison(state: ProcurementState) -> str:
    best = state.get("best_quote", {}) or {}

    total = best.get("total")

    # HARD SAFETY GUARD
    if total is None:
        print("⚠ Warning: total missing in best_quote, defaulting to 0")
        total = 0

    if total > 10_000:
        return "request_approval"
    else:
        return "submit_purchase_order"


# ─── NODE 4 (FIXED INTERRUPT) ────────────────────────────────────────────────

def request_approval(state: ProcurementState) -> dict:
    if state.get("approval_status"):
        return {}  # already handled on resume

    best = state["best_quote"]

    print("\n[Step 4] Approval required!")

    decision = interrupt({
        "message": (
            f"Approve purchase of {state['quantity']} laptops "
            f"({state['best_product']['title']}) "
            f"for €{best['total']}?"
        ),
        "product": state["best_product"]["title"],
        "amount": state["best_quote"]["total"],
    })

    return {"approval_status": decision}


# ─── NODE 5 ──────────────────────────────────────────────────────────────────

def submit_purchase_order(state):
    approval = state.get("approval_status", "")

    if "reject" in approval.lower():
        print("\n[Step 5] REJECTED — skipping PO creation")
        return {
            "po_number": None
        }

    return {
        "po_number": "PO-2026-00342"
    }

# ─── NODE 6 ──────────────────────────────────────────────────────────────────

def notify_employee(state: ProcurementState) -> dict:
    print("\n[Step 6] Notifying employee...")

    if state.get("approval_status", "").lower().startswith("reject"):
        message = (
            f"Purchase REJECTED: {state['quantity']} laptops, "
            f"vendor {state['best_product']['title']},"
            f"reason: {state['approval_status']}"
        )
    else:
        message = (
            f"Purchase APPROVED: {state['quantity']} laptops, "
            f"vendor {state['best_product']['title']},"
            f"PO {state.get('po_number', 'N/A')}."
        )

    response = llm.invoke(message)
    print(response.content)

    return {"notification": response.content}


# ─── GRAPH ───────────────────────────────────────────────────────────────────

def route_after_comparison(state: ProcurementState) -> str:
    best = state["best_quote"]

    if best["total"] > 10_000:
        return "request_approval"
    else:
        return "submit_purchase_order"
    
def route_after_approval(state):
    approval = state.get("approval_status", "").lower()

    if "reject" in approval:
        return "notify_employee"
    else:
        return "submit_purchase_order"

builder = StateGraph(ProcurementState)

builder.add_node("lookup_vendors", lookup_vendors)
builder.add_node("fetch_pricing", fetch_pricing)
builder.add_node("compare_quotes", compare_quotes)
builder.add_node("request_approval", request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("notify_employee", notify_employee)

builder.add_edge(START, "lookup_vendors")
builder.add_edge("lookup_vendors", "fetch_pricing")
builder.add_edge("fetch_pricing", "compare_quotes")
builder.add_conditional_edges("compare_quotes", route_after_comparison)
builder.add_conditional_edges("request_approval", route_after_approval)
builder.add_edge("notify_employee", END)


# ─── Checkpointer (SQLite — survives process restarts!) ──────────────────────

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-1"
config = {"configurable": {"thread_id": THREAD_ID}}


# ─── Main ────────────────────────────────────────────────────────────────────

def run_first_invocation(graph):
    """First run: employee submits request, agent does steps 1-3, then suspends."""
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 60)
    print("\nEmployee request: \"Order 30 laptops for the new engineering team\"")

    result = graph.invoke(
        {"request": "Order 30 laptops for the new engineering team"},
        config,
    )

    # After interrupt, the graph returns with __interrupt__ info
    print("\n" + "=" * 60)
    print("AGENT SUSPENDED — waiting for manager approval")
    print("=" * 60)
    print("\n  The agent process can now exit completely.")
    print("  All state (vendors, pricing, best quote) is frozen in SQLite.")
    print(f"  Checkpoint DB: {DB_PATH}")
    print(f"  Thread ID: {THREAD_ID}")
    print("\n  In a real system, the manager gets a Slack/email notification.")
    print("  They might respond hours or even days later.\n")
    print("  To resume, run:")
    print(f"    python {os.path.basename(__file__)} --resume\n")


def run_second_invocation(graph):
    """Second run: manager approves, agent wakes up at step 5 with full context."""
    print("=" * 60)
    print("  SECOND INVOCATION — Manager approves (maybe days later!)")
    print("=" * 60)

    # Show that the state survived the process restart
    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    print(f"  ✓ Request: {saved_state.values.get('request', 'N/A')}")
    print(f"  ✓ Vendors found: {len(saved_state.values.get('vendors', []))}")
    print(f"  ✓ Quotes received: {len(saved_state.values.get('quotes', []))}")
    best = saved_state.values.get("best_quote", {})
    print(f"  ✓ Best quote: {best.get('vendor', 'N/A')} at €{best.get('total', 0):,}")
    print(f"\n  Steps 1-3 are NOT re-executed — their output is in the checkpoint!\n")

    # Resume with the manager's approval
    print("Manager clicks [APPROVE] ...")
    time.sleep(1)

    result = graph.invoke(
        # Command(resume="Approved — go ahead with the purchase."),
        Command(resume="Rejected — over budget"),
        config,
    )

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    print(f"\n  PO Number:    {result.get('po_number', 'N/A')}")
    print(f"  Vendor:       {result.get('best_quote', {}).get('vendor', 'N/A')}")
    print(f"  Total:        €{result.get('best_quote', {}).get('total', 0):,}")
    print(f"  Approval:     {result.get('approval_status', 'N/A')}")
    print()


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv

    # Clean start if not resuming
    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"(Cleaned up old checkpoint DB)")

    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            run_second_invocation(graph)
        else:
            run_first_invocation(graph)
    finally:
        conn.close()
