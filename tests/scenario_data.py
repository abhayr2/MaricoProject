"""Pick retailers from the dataset that actually exercise each scenario.

Shared by the pytest suite and the LLM scenario runner, so both test the same situations.
Must be called after db.use_database(...).
"""
from __future__ import annotations

from src import db, tools


def _candidates() -> list[dict]:
    return db.query(
        """SELECT m.Retailer_ID, m.Distributor_ID, m.Preferred_Language, p.Cross_Sell_Opportunity
           FROM Retailer_Master m JOIN Retailer_Preferences p USING (Retailer_ID)
           WHERE p.Do_Not_Call_Flag <> 'Yes' ORDER BY m.Retailer_ID"""
    )


def _stock(dist: str, sku: str) -> int:
    return tools._stock(dist, sku)["Available_Stock_Units"]


def _buys(rid: str, sku: str) -> bool:
    return db.query_one("SELECT 1 FROM Purchase_History WHERE Retailer_ID=? AND SKU_ID=?", (rid, sku)) is not None


def pick(kind: str) -> dict:
    """Return {'retailer_id', ...extra} for a scenario kind."""
    for r in _candidates():
        rid, dist = r["Retailer_ID"], r["Distributor_ID"]
        hindi = r["Preferred_Language"] == "Hindi"
        if kind == "standard":
            if hindi and _stock(dist, "P001") >= 30 and _stock(dist, "P002") >= 20 and _buys(rid, "P001"):
                return {"retailer_id": rid}
        elif kind == "oos_p001":
            if _stock(dist, "P001") == 0:
                return {"retailer_id": rid, "sku_id": "P001"}
        elif kind == "low_stock":
            for sku in ("P006", "P007", "P008", "P001", "P002", "P003"):
                st = _stock(dist, sku)
                if 3 <= st <= 15 and _buys(rid, sku):
                    return {"retailer_id": rid, "sku_id": sku, "available": st}
        elif kind == "cross_sell_saffola":
            if (r["Cross_Sell_Opportunity"] == "Saffola Gold replenishment" and _stock(dist, "P001") >= 20
                    and _stock(dist, "P006") > 0 and _buys(rid, "P001") and hindi
                    and (_buys(rid, "P006") or _buys(rid, "P007"))):
                return {"retailer_id": rid}
        elif kind == "no_cross_sell":
            if r["Cross_Sell_Opportunity"] == "No clear opportunity" and _stock(dist, "P001") >= 20:
                return {"retailer_id": rid}
        else:
            raise ValueError(kind)
    # Relax the Hindi preference if nothing matched.
    if kind in ("standard", "cross_sell_saffola"):
        for r in _candidates():
            rid, dist = r["Retailer_ID"], r["Distributor_ID"]
            if _stock(dist, "P001") >= 30 and _buys(rid, "P001") and (
                kind == "standard" or r["Cross_Sell_Opportunity"] == "Saffola Gold replenishment"
            ):
                return {"retailer_id": rid}
    raise LookupError(f"No retailer in the data fits scenario kind '{kind}'")
