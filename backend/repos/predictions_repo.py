from typing import Dict, Any, List, Optional
from db.mongo import get_db

COL = "predictions"

def insert_prediction(doc: Dict[str, Any]) -> str:
    res = get_db()[COL].insert_one(doc)
    return str(res.inserted_id)

def find_recent(user_id: Optional[str] = None, crop: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
    q: Dict[str, Any] = {}
    if user_id: q["user_id"] = user_id
    if crop: q["crop"] = crop
    return list(get_db()[COL].find(q).sort("created_at", -1).limit(limit))
