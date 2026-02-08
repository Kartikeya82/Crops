# crops/backend/agmarknet_prices.py
import os
import requests
from typing import Dict, Any, List, Optional

BASE_URL = "https://api.data.gov.in/resource/"
RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"

COMMODITY_ALIASES = {
    "tomato": "Tomato",
    "maize": "Maize",
    "cotton": "Cotton",
    "potato": "Potato",
    "apple": "Apple",
}

def get_api_key() -> str:
    key = os.getenv("AGMARKNET_API_KEY")
    if not key:
        key = "579b464db66ec23bdd0000015f64dcbd29ff41b540c4229cd8206fe6"
    return key

def _norm(x: Optional[str]) -> Optional[str]:
    if not x:
        return None
    s = x.strip()
    return s[0].upper() + s[1:].lower() if s else None

def fetch_prices(
    commodity: str,
    state: Optional[str] = None,
    district: Optional[str] = None,
    market: Optional[str] = None,
    limit: int = 200,
) -> Dict[str, Any]:
    """
    Fetch latest prices for a commodity; optional filters for state/district/market.
    Returns {"count": int, "rows": [ ... ]} with normalized fields.
    """
    api_key = get_api_key()
    commodity_q = COMMODITY_ALIASES.get(commodity.lower(), commodity)

    params = {
        "api-key": api_key,
        "format": "json",
        "offset": 0,
        "limit": limit,
        "filters[commodity]": commodity_q,
        # Available fields typically: state, district, market, commodity, variety,
        # min_price, max_price, modal_price, arrival_date
    }
    # Server-side filters where supported
    if state:
        params["filters[state]"] = _norm(state)
    if district:
        params["filters[district]"] = _norm(district)
    if market:
        params["filters[market]"] = _norm(market)

    url = f"{BASE_URL}{RESOURCE_ID}"
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    payload = r.json()

    records: List[Dict[str, Any]] = payload.get("records", [])
    normalized = []
    for rec in records:
        normalized.append({
            "state": rec.get("state"),
            "district": rec.get("district"),
            "market": rec.get("market"),
            "commodity": rec.get("commodity"),
            "variety": rec.get("variety"),
            "min_price": rec.get("min_price"),
            "max_price": rec.get("max_price"),
            "modal_price": rec.get("modal_price"),
            "arrival_date": rec.get("arrival_date"),
        })

    # Strict post-filter in case upstream ignored district/market
    d_norm = _norm(district) if district else None
    m_norm = _norm(market) if market else None
    if d_norm or m_norm:
        def n(v: Optional[str]) -> Optional[str]:
            if not v: return None
            v = v.strip()
            return v[0].upper() + v[1:].lower()
        filtered = []
        for row in normalized:
            row_d = n(row.get("district"))
            row_m = n(row.get("market"))
            if d_norm and row_d and row_d != d_norm:
                continue
            if m_norm and row_m and row_m != m_norm:
                continue
            filtered.append(row)
        normalized = filtered

    return {"count": len(normalized), "rows": normalized}
