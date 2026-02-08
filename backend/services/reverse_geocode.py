import os, httpx
GEOCODING_API_KEY = os.getenv("GEOCODING_API_KEY")

async def reverse_geocode(lat: float, lng: float) -> str | None:
    if not GEOCODING_API_KEY: return None
    url = f"https://maps.googleapis.com/maps/api/geocode/json?latlng={lat},{lng}&key={GEOCODING_API_KEY}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=5.0)) as c:
        r = await c.get(url)
    if r.status_code != 200: return None
    data = r.json()
    first = (data.get("results") or [None])[0]
    if not first: return None
    comps = first.get("address_components") or []
    city = next((x["long_name"] for x in comps if "locality" in x["types"]), None) or \
           next((x["long_name"] for x in comps if "administrative_area_level_2" in x["types"]), None)
    state = next((x["short_name"] for x in comps if "administrative_area_level_1" in x["types"]), None)
    return f"{city}, {state}" if city and state else (city or first.get("formatted_address"))
