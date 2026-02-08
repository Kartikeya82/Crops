from typing import Dict, Optional
from pydantic import BaseModel, Field
from datetime import datetime

class GeoInfo(BaseModel):
    lat: Optional[float] = None
    lng: Optional[float] = None
    accuracy: Optional[float] = None
    place_label: Optional[str] = None

class PredictionDoc(BaseModel):
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    crop: str
    file_name: Optional[str] = None
    image_url: Optional[str] = None
    model_used: str
    predicted_class: str
    raw_probs: Dict[str, float]
    latency_ms: int
    geo: Optional[GeoInfo] = None
    app_version: Optional[str] = None

    def to_mongo(self) -> dict:
        return self.model_dump()
