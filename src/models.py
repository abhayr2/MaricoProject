"""Pydantic schemas for the cart, orders, CRM events and API payloads."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

CartAction = Literal["add", "set", "remove"]

# Quantity units the retailer may speak in. Anything that needs an undefined conversion
# (box, case, peti, carton) is rejected by update_cart so the agent has to clarify.
QuantityUnit = Literal[
    "unit", "dozen", "litre", "ml", "kg", "g", "box", "case", "carton", "peti", "other"
]

CRMEventType = Literal[
    "CALLBACK_SCHEDULED",
    "COMPLAINT",
    "HUMAN_ESCALATION",
    "DNC_REQUEST",
    "MARKET_INSIGHT",
    "DISCOUNT_INQUIRY",
    "LOST_SALES_STOCKOUT",
]
CRM_EVENT_TYPES: tuple[str, ...] = CRMEventType.__args__  # type: ignore[attr-defined]

CallOutcome = Literal[
    "ORDER_PLACED",
    "CALLBACK_SCHEDULED",
    "NOT_INTERESTED",
    "ESCALATED_TO_HUMAN",
    "DNC",
    "WRONG_PERSON",
    "NO_ORDER_INSIGHT_CAPTURED",
    "OTHER",
]
CALL_OUTCOMES: tuple[str, ...] = CallOutcome.__args__  # type: ignore[attr-defined]


class CartLine(BaseModel):
    sku_id: str
    product_name: str
    pack_size: str
    selling_unit: str
    quantity: int = Field(gt=0)
    unit_billing_price_inr: float
    line_total_inr: float


class Cart(BaseModel):
    lines: list[CartLine] = []
    total_units: int = 0
    grand_total_inr: float = 0.0


class OrderRecord(BaseModel):
    """Structured order for the distributor's order-management system."""

    order_id: str
    session_id: str
    retailer_id: str
    retailer_name: str
    distributor_id: str
    items: list[CartLine]
    total_units: int
    total_billing_value_inr: float
    currency: str = "INR"
    pricing_basis: str = "Distributor_Billing_Price_INR"
    confirmation_status: Literal["CONFIRMED"] = "CONFIRMED"
    channel: str = "AI_TELECALL"
    created_at: str


class StartCallRequest(BaseModel):
    retailer_id: str


class ChatRequest(BaseModel):
    session_id: str
    message: str
    asr_confidence: Optional[float] = Field(default=None, ge=0, le=1)
