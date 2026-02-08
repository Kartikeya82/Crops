from fastapi import FastAPI, File, UploadFile, Form, Query, Request, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, List, Optional, Any, Tuple
import uvicorn
import numpy as np
from PIL import Image
import tensorflow as tf
import os
import time
from io import BytesIO
import httpx

from city import (
    get_weather_by_city,
    check_disease_risks_all,
    check_stress_conditions_all,
    get_general_plant_health,
)
from agmarknet_prices import fetch_prices

from db.mongo import get_db  # [Mongo integration] [web:296]
GEOCODING_API_KEY = os.getenv("GEOCODING_API_KEY")  # [optional reverse geocoding] [web:205]

backend_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(backend_dir)

app = FastAPI(
    title="Crop Disease + Advisory API",
    version="1.0.0",
    description=(
        "Endpoints:\n"
        "- POST /predict: CNN-based crop disease prediction with image upload\n"
        "- GET  /city_weather: Weather-based advisory and risk scoring for multiple crops\n"
        "- POST /soil_recommendation: Bilingual soil and fertilizer guidance\n"
        "- GET  /prices: AgmarkNet price feed filtered by commodity/state/district/market\n"
        "- POST /api/geolocate: Network-based location fallback via Google Geolocation API\n"
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": f"Internal server error: {str(exc)}"},
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Validation error", "details": exc.errors()},
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )

MODEL_PATHS: Dict[str, Dict[str, str]] = {
    "apple": {
        "cnn": "models/cnn/apple_disease_model.h5",
        "label_encoder": "PKL/label encoder/apple_cnn_label_encoder.pkl",
        "fusion": "models/fusion/apple_fusion_model.h5",
        "feature_scaler": "PKL/feature scale/apple_feature_scaler.pkl",
        "climate_cnn": "models/climate dependent cnn/apple_climate_disease_model.h5",
    },
    "cotton": {
        "cnn": "models/cnn/cotton_disease_model2.h5",
        "label_encoder": "PKL/label encoder/cotton_cnn_label_encoder.pkl",
        "fusion": "models/fusion/cotton_fusion_model.h5",
        "feature_scaler": "PKL/feature scale/cotton_feature_scaler.pkl",
        "climate_cnn": "models/climate dependent cnn/cotton_climate_disease_model.h5",
    },
    "maize": {
        "cnn": "models/cnn/maize_disease_model.h5",
        "label_encoder": "PKL/label encoder/maize_label_encoder.pkl",
        "fusion": "models/fusion/maize_fusion_model.h5",
        "feature_scaler": "PKL/feature scale/maize_feature_scaler.pkl",
        "climate_cnn": "models/climate dependent cnn/maize_climate_disease_model.h5",
    },
    "potato": {
        "cnn": "models/cnn/potato_disease_model.h5",
        "label_encoder": "PKL/label encoder/potato_cnn_label_encoder.pkl",
        "fusion": "models/fusion/potato_fusion_model.h5",
        "feature_scaler": "PKL/feature scale/potato_feature_scaler.pkl",
        "climate_cnn": "models/climate dependent cnn/potato_climate_disease_model.h5",
    },
    "tomato": {
        "cnn": "models/cnn/tomato_disease_model_finetuned.h5",
        "label_encoder": "PKL/label encoder/tomato_label_encoder.pkl",
        "fusion": "models/fusion/tomato_fusion_model.h5",
        "feature_scaler": "PKL/feature scale/tomato_feature_scaler.pkl",
        "climate_cnn": "models/climate dependent cnn/tomato_climate_disease_model.h5",
    },
}

CROP_CLASS_NAMES: Dict[str, List[str]] = {
    "apple": [
        "Alternaria leaf spot",
        "Brown spot",
        "Health",
        "Mosaic",
        "Powdery mildew",
        "Rust",
        "Scab",
    ],
    "maize": ["Common_rust", "Gray_leaf_spot", "Healthy", "Northern_Leaf_Blight"],
    "tomato": [
        "Tomato_Bacterial_spot",
        "Tomato_Early_blight",
        "Tomato_healthy",
        "Tomato_Late_blight",
        "Tomato_Leaf_Mold",
        "Tomato_Septoria_leaf_spot",
    ],
    "cotton": ["Aphids", "Army worm", "Bacterial blight", "Powdery mildew"],
    "potato": ["Early_Blight", "Healthy", "Late_Blight"],
}

CROP_DETAILS: Dict[str, List[Dict[str, Any]]] = {}

# Confidence threshold configuration
CONFIDENCE_THRESHOLD = 0.4  # Minimum confidence required for disease detection

@app.get("/confidence-threshold")
def get_confidence_threshold():
    """Get the current confidence threshold for disease detection"""
    return {"confidence_threshold": CONFIDENCE_THRESHOLD}

@app.post("/confidence-threshold")
def set_confidence_threshold(threshold: float = Form(...)):
    """Set the confidence threshold for disease detection"""
    global CONFIDENCE_THRESHOLD
    if not 0.0 <= threshold <= 1.0:
        raise HTTPException(status_code=400, detail="Confidence threshold must be between 0.0 and 1.0")
    CONFIDENCE_THRESHOLD = threshold
    return {"confidence_threshold": CONFIDENCE_THRESHOLD, "message": "Threshold updated successfully"}

SOIL_DATABASE: Dict[str, Dict[str, Any]] = {
    "Sandy": {
        "crops": ["Cotton", "Apple", "Maize", "Potato", "Tomato"],
        "details": {
            "Cotton": {
                "basal_fertilizer": {"en": "80:40:40 NPK", "hi": "८०:४०:४० एनपीके"},
                "top_dressing": {
                    "en": "Nitrogen in 3 splits during vegetative, flowering & boll stage",
                    "hi": "वृद्धि, फूल और बॉल अवस्था में ३ हिस्सों में नाइट्रोजन",
                },
                "organic_management": {
                    "en": "Apply FYM 8–10 tons/acre, use drip irrigation to reduce water loss",
                    "hi": "८-१० टन/एकड़ FYM लगाएं, जल हानि कम करने हेतु ड्रिप सिंचाई करें",
                },
            },
            "Apple": {
                "basal_fertilizer": {"en": "40:40:40 NPK per tree at planting", "hi": "रोपण पर प्रति पेड़ ४०:४०:४० एनपीके"},
                "top_dressing": {
                    "en": "Foliar spray of micronutrients (Zn, B, Fe)",
                    "hi": "सूक्ष्म पोषक तत्वों (जिंक, बोरोन, लोहा) का पत्ती पर छिड़काव",
                },
                "organic_management": {
                    "en": "Apply mulch to reduce evaporation, add compost yearly",
                    "hi": "वाष्पीकरण कम करने हेतु मल्चिंग करें, वार्षिक कंपोस्ट डालें",
                },
            },
            "Maize": {
                "basal_fertilizer": {"en": "60:30:30 NPK", "hi": "६०:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Nitrogen in 2–3 splits (knee-high + tasseling)",
                    "hi": "२-३ हिस्सों में नाइट्रोजन (घुटने-ऊँचाई + टेसलिंग)",
                },
                "organic_management": {
                    "en": "Apply organic manure, green manuring with legumes",
                    "hi": "जैविक खाद लगाएं, फलियों के साथ हरी खाद करें",
                },
            },
            "Potato": {
                "basal_fertilizer": {"en": "60:40:40 NPK", "hi": "६०:४०:४० एनपीके"},
                "top_dressing": {
                    "en": "Potassium & Nitrogen in 2–3 splits",
                    "hi": "२-३ हिस्सों में पोटैशियम व नाइट्रोजन",
                },
                "organic_management": {
                    "en": "Compost 10 tons/acre, mulching to retain moisture",
                    "hi": "१० टन/एकड़ कंपोस्ट, नमी बनाए रखने हेतु मल्चिंग",
                },
            },
            "Tomato": {
                "basal_fertilizer": {"en": "50:25:25 NPK", "hi": "५०:२५:२५ एनपीके"},
                "top_dressing": {"en": "Nitrogen every 15–20 days", "hi": "१५–२० दिन के अंतराल पर नाइट्रोजन"},
                "organic_management": {
                    "en": "Organic manure + mulching to conserve soil moisture",
                    "hi": "जैविक खाद + मल्चिंग से मिट्टी की नमी का संरक्षण",
                },
            },
        },
    },
    "Loamy": {
        "crops": ["Cotton", "Apple", "Maize", "Potato", "Tomato"],
        "details": {
            "Cotton": {
                "basal_fertilizer": {"en": "75:40:40 NPK", "hi": "७५:४०:४० एनपीके"},
                "top_dressing": {
                    "en": "Nitrogen split during flowering and boll formation",
                    "hi": "फूलने और बॉल बनने के दौरान नाइट्रोजन विभाजित करें",
                },
                "organic_management": {
                    "en": "Apply FYM 8 tons/acre, maintain micronutrient balance",
                    "hi": "८ टन/एकड़ FYM, सूक्ष्म पोषक संतुलन बनाए रखें",
                },
            },
            "Apple": {
                "basal_fertilizer": {"en": "50:40:40 NPK per tree", "hi": "प्रति पेड़ ५०:४०:४० एनपीके"},
                "top_dressing": {"en": "Foliar sprays of micronutrients", "hi": "सूक्ष्म पोषक तत्वों का छिड़काव"},
                "organic_management": {"en": "FYM + mulching around tree basin", "hi": "गोबर खाद + बासन क्षेत्र में मल्चिंग"},
            },
            "Maize": {
                "basal_fertilizer": {"en": "60:30:30 NPK", "hi": "६०:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Nitrogen top dressing at knee-high stage & tasseling",
                    "hi": "घुटने-ऊँचाई और टेसलिंग पर नाइट्रोजन टॉप ड्रेसिंग",
                },
                "organic_management": {"en": "Compost + biofertilizers", "hi": "कंपोस्ट + जैव उर्वरक"},
            },
            "Potato": {
                "basal_fertilizer": {"en": "60:40:40 NPK", "hi": "६०:४०:४० एनपीके"},
                "top_dressing": {"en": "Nitrogen & Potassium in 2 splits", "hi": "२ हिस्सों में नाइट्रोजन व पोटैशियम"},
                "organic_management": {"en": "Farmyard manure 10 tons/acre, organic mulching", "hi": "१० टन/एकड़ गोबर खाद, जैविक मल्चिंग"},
            },
            "Tomato": {
                "basal_fertilizer": {"en": "50:25:25 NPK", "hi": "५०:२५:२५ एनपीके"},
                "top_dressing": {"en": "Urea in 2–3 splits", "hi": "२–३ हिस्सों में यूरिया"},
                "organic_management": {"en": "FYM + biofertilizers", "hi": "गोबर खाद + जैव उर्वरक"},
            },
        },
    },
    "Black": {
        "crops": ["Cotton", "Maize", "Potato", "Tomato", "Apple"],
        "details": {
            "Cotton": {
                "basal_fertilizer": {"en": "60:30:30 NPK", "hi": "६०:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Split Nitrogen at squaring and boll formation; add Zn if deficient",
                    "hi": "स्क्वेरिंग और बॉल बनने पर नाइट्रोजन विभाजित; जिंक कमी पर दें",
                },
                "organic_management": {
                    "en": "FYM 8–10 t/acre; mulch to reduce evaporation",
                    "hi": "एफवाईएम ८–१० टन/एकड़; वाष्पीकरण कम करने हेतु मल्चिंग",
                },
            },
            "Maize": {
                "basal_fertilizer": {"en": "50:25:25 NPK", "hi": "५०:२५:२५ एनपीके"},
                "top_dressing": {
                    "en": "Nitrogen at knee-high & pre-tassel; add sulphur if low",
                    "hi": "घुटने-ऊँचाई व प्री-टैसल पर नाइट्रोजन; सल्फर कमी पर दें",
                },
                "organic_management": {
                    "en": "Residue retention and compost to improve structure",
                    "hi": "अवशेष बनाए रखें व संरचना सुधार हेतु कंपोस्ट",
                },
            },
            "Potato": {
                "basal_fertilizer": {"en": "50:40:40 NPK", "hi": "५०:४०:४० एनपीके"},
                "top_dressing": {
                    "en": "K and N in 2–3 splits during bulking",
                    "hi": "कंद विकास में २–३ हिस्सों में N व K",
                },
                "organic_management": {
                    "en": "Organic mulch to limit cracking; ensure drainage",
                    "hi": "क्रैकिंग घटाने को जैविक मल्च; जल निकासी सुनिश्चित करें",
                },
            },
            "Tomato": {
                "basal_fertilizer": {"en": "40:20:20 NPK", "hi": "४०:२०:२० एनपीके"},
                "top_dressing": {
                    "en": "Weekly light N; add Ca/Mg to prevent blossom end rot",
                    "hi": "साप्ताहिक हल्का N; ब्लॉसम एंड रॉट रोकने को Ca/Mg दें",
                },
                "organic_management": {
                    "en": "Use compost + drip; avoid waterlogging",
                    "hi": "कंपोस्ट + ड्रिप; जलभराव से बचें",
                },
            },
            "Apple": {
                "basal_fertilizer": {"en": "30:20:20 NPK per tree", "hi": "प्रति पेड़ ३०:२०:२० एनपीके"},
                "top_dressing": {
                    "en": "Micronutrient sprays (Zn, B) at flowering",
                    "hi": "फूल अवस्था में सूक्ष्म पोषक (जिंक, बोरोन) छिड़कें",
                },
                "organic_management": {
                    "en": "Mulch basin; incorporate well-decomposed FYM annually",
                    "hi": "बेसिन में मल्च; प्रति वर्ष सड़ी हुई गोबर खाद मिलाएँ",
                },
            },
        },
    },
    "Red": {
        "crops": ["Tomato", "Cotton", "Maize", "Potato", "Apple"],
        "details": {
            "Tomato": {
                "basal_fertilizer": {"en": "50:25:25 NPK", "hi": "५०:२५:२५ एनपीके"},
                "top_dressing": {
                    "en": "Frequent small N doses; add organic matter to boost CEC",
                    "hi": "छोटे-छोटे N डोज; सीईसी बढ़ाने को जैविक पदार्थ जोड़ें",
                },
                "organic_management": {
                    "en": "Mulch to conserve moisture; use compost/vermicompost",
                    "hi": "नमी संरक्षण हेतु मल्च; कंपोस्ट/वर्मी-कंपोस्ट दें",
                },
            },
            "Cotton": {
                "basal_fertilizer": {"en": "70:35:35 NPK", "hi": "७०:३५:३५ एनपीके"},
                "top_dressing": {
                    "en": "Split N with rainfall events; maintain K for fibre quality",
                    "hi": "वर्षा के साथ N विभाजित; फाइबर गुणवत्ता हेतु K बनाए रखें",
                },
                "organic_management": {
                    "en": "Green manuring with legumes; FYM 6–8 t/acre",
                    "hi": "दलहनी हरी खाद; एफवाईएम ६–८ टन/एकड़",
                },
            },
            "Maize": {
                "basal_fertilizer": {"en": "55:25:25 NPK", "hi": "५५:२५:२५ एनपीके"},
                "top_dressing": {
                    "en": "N at V6 and pre-tassel; add lime if acidic",
                    "hi": "V6 व प्री-टैसल पर N; अम्लीयता पर चुना दें",
                },
                "organic_management": {
                    "en": "Retain residues; add biofertilizers (Azospirillum/PSB)",
                    "hi": "अवशेष रखें; जैव उर्वरक (एजोस्पिरिलम/पीएसबी) दें",
                },
            },
            "Potato": {
                "basal_fertilizer": {"en": "55:35:35 NPK", "hi": "५५:३५:३५ एनपीके"},
                "top_dressing": {
                    "en": "Split K and N; add gypsum for Ca and S",
                    "hi": "K व N विभाजित; Ca व S हेतु जिप्सम दें",
                },
                "organic_management": {
                    "en": "Mulch to reduce temperature swings; ensure irrigation",
                    "hi": "ताप उतार-चढ़ाव घटाने को मल्च; सिंचाई सुनिश्चित करें",
                },
            },
            "Apple": {
                "basal_fertilizer": {"en": "45:30:30 NPK per tree", "hi": "प्रति पेड़ ४५:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Apply micronutrients and organic matter regularly",
                    "hi": "सूक्ष्म पोषक व जैविक पदार्थ नियमित दें",
                },
                "organic_management": {
                    "en": "Mulch ring; compost annually to improve structure",
                    "hi": "मल्च रिंग; संरचना हेतु वार्षिक कंपोस्ट",
                },
            },
        },
    },
    "Alluvial": {
        "crops": ["Tomato", "Maize", "Potato", "Cotton", "Apple"],
        "details": {
            "Tomato": {
                "basal_fertilizer": {"en": "45:25:25 NPK", "hi": "४५:२५:२५ एनपीके"},
                "top_dressing": {
                    "en": "N in 3 splits; maintain Ca and K for quality",
                    "hi": "N को ३ हिस्सों में; गुणवत्ता हेतु Ca व K बनाए रखें",
                },
                "organic_management": {
                    "en": "Use FYM + mulch; avoid over-irrigation",
                    "hi": "एफवाईएम + मल्च; अतिसिंचाई से बचें",
                },
            },
            "Maize": {
                "basal_fertilizer": {"en": "55:30:30 NPK", "hi": "५५:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Top-dress N at knee-high and pre-tassel",
                    "hi": "घुटने-ऊँचाई व प्री-टैसल पर N टॉप-ड्रेस",
                },
                "organic_management": {
                    "en": "Incorporate green manure; maintain soil cover",
                    "hi": "हरी खाद मिलाएँ; मिट्टी आवरण बनाए रखें",
                },
            },
            "Potato": {
                "basal_fertilizer": {"en": "55:35:35 NPK", "hi": "५५:३५:३५ एनपीके"},
                "top_dressing": {
                    "en": "Apply K & N in 2–3 splits; monitor for scab",
                    "hi": "K व N को २–३ हिस्सों में दें; स्कैब देखें",
                },
                "organic_management": {
                    "en": "Compost 8–10 t/acre; straw mulch for moisture",
                    "hi": "कंपोस्ट ८–१० टन/एकड़; नमी हेतु फसल-अवशेष मल्च",
                },
            },
            "Cotton": {
                "basal_fertilizer": {"en": "65:35:35 NPK", "hi": "६५:३५:३५ एनपीके"},
                "top_dressing": {
                    "en": "Split N with rainfall; add boron if deficient",
                    "hi": "वर्षा के साथ N विभाजित; बोरोन कमी पर दें",
                },
                "organic_management": {
                    "en": "FYM 6–8 t/acre; intercrop legumes",
                    "hi": "एफवाईएम ६–८ टन/एकड़; दलहनी अंत:फसली करें",
                },
            },
            "Apple": {
                "basal_fertilizer": {"en": "40:30:30 NPK per tree", "hi": "प्रति पेड़ ४०:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Micronutrients as per leaf analysis",
                    "hi": "পत्ती বিশ्लेषण অনুযায়ী সূক্ষ্ম পুষ্টি দিন",
                },
                "organic_management": {
                    "en": "Mulch and add compost to improve fertility",
                    "hi": "উর্বরতা বৃদ্ধির জন্য মলচ এবং কম্পোস্ট দিন",
                },
            },
        },
    },
    "Clay": {
        "crops": ["Rice", "Tomato", "Potato", "Maize", "Cotton"],
        "details": {
            "Rice": {
                "basal_fertilizer": {"en": "60:30:30 NPK", "hi": "६०:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Split N at tillering and panicle initiation",
                    "hi": "टिलरिंग व पैनिकल शुरुआत में N विभाजित",
                },
                "organic_management": {
                    "en": "Maintain standing water appropriately; add green manure",
                    "hi": "उचित जल-स्तर रखें; हरी खाद मिलाएँ",
                },
            },
            "Tomato": {
                "basal_fertilizer": {"en": "45:25:25 NPK", "hi": "४५:२५:२५ एनपीके"},
                "top_dressing": {
                    "en": "Ensure drainage; give lighter, more frequent N",
                    "hi": "जल निकासी सुनिश्चित; हल्के परंतु अधिक बार N दें",
                },
                "organic_management": {
                    "en": "Raised beds + mulch to avoid waterlogging",
                    "hi": "रेज्ड बेड + मल्च से जलभराव से बचें",
                },
            },
            "Potato": {
                "basal_fertilizer": {"en": "55:35:35 NPK", "hi": "५५:३५:३५ एनपीके"},
                "top_dressing": {
                    "en": "Add K for tuber firmness; avoid prolonged wetness",
                    "hi": "कंद दृढ़ता हेतु K दें; दीर्घ जलभराव से बचें",
                },
                "organic_management": {
                    "en": "Mulch and ridge to improve aeration",
                    "hi": "मल्च व रीजिंग कर वायु-संचार बढ़ाएँ",
                },
            },
            "Maize": {
                "basal_fertilizer": {"en": "55:30:30 NPK", "hi": "५५:३०:३० एनपीके"},
                "top_dressing": {
                    "en": "Apply N after rains; ensure micronutrients if tied up",
                    "hi": "वर्षा बाद N दें; सूक्ष্ম पोषक उपलब्धता सुनिश्चित",
                },
                "organic_management": {
                    "en": "Use organic matter to improve structure",
                    "hi": "संरचना सुधार हेतु जैविक पदार्थ दें",
                },
            },
            "Cotton": {
                "basal_fertilizer": {"en": "65:35:35 NPK", "hi": "६५:३५:३५ एनपीके"},
                "top_dressing": {
                    "en": "Split N; maintain drainage to avoid root issues",
                    "hi": "N विभाजित; जड़ समस्याओं से बचने हेतु निकासी रखें",
                },
                "organic_management": {
                    "en": "FYM + biofertilizers; avoid compaction",
                    "hi": "एफवाईएम + जैव उर्वरक; सघनता से बचें",
                },
            },
        },
    },
}

def _abs_model_path(rel_path: str) -> str:
    return os.path.join(project_root, rel_path)

def _load_model(path: str):
    abs_path = _abs_model_path(path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Model file not found: {abs_path}")
    return tf.keras.models.load_model(abs_path)

def _preprocess_image(image: Image.Image, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(target_size)
    arr = np.array(image).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=-1, keepdims=True)

async def _reverse_geocode(lat: Optional[float], lng: Optional[float]) -> Optional[str]:
    if not GEOCODING_API_KEY or lat is None or lng is None:
        return None
    url = f"https://maps.googleapis.com/maps/api/geocode/json?latlng={lat},{lng}&key={GEOCODING_API_KEY}"
    timeout = httpx.Timeout(8.0, connect=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        r = await client.get(url)
    if r.status_code != 200:
        return None
    data = r.json()
    first = (data.get("results") or [None])[0]
    if not first:
        return None
    comps = first.get("address_components") or []
    city = next((c["long_name"] for c in comps if "locality" in c["types"]), None) or \
           next((c["long_name"] for c in comps if "administrative_area_level_2" in c["types"]), None)
    state = next((c["short_name"] for c in comps if "administrative_area_level_1" in c["types"]), None)
    return f"{city}, {state}" if city and state else (city or first.get("formatted_address"))

@app.post("/predict")
async def predict(
    crop: str = Form(..., description="Crop id in lowercase: apple|cotton|maize|potato|tomato"),
    image: UploadFile = File(...),
    lat: Optional[float] = Form(None),
    lng: Optional[float] = Form(None),
    accuracy: Optional[float] = Form(None),
    user_id: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    language: Optional[str] = Query("english", description="Language preference: english|hindi"),
):
    started = time.time()
    crop = (crop or "").strip().lower()
    if crop not in MODEL_PATHS:
        return {"error": f"Invalid crop type '{crop}'"}
    if crop not in CROP_CLASS_NAMES:
        return {"error": f"Class names not defined for crop '{crop}'"}
    try:
        contents = await image.read()
        img = Image.open(BytesIO(contents))
    except Exception as e:
        return {"error": f"Could not read image: {e}"}
    try:
        batch = _preprocess_image(img)
        cnn_model = _load_model(MODEL_PATHS[crop]["cnn"])
        pred = cnn_model.predict(batch)
        probs = _softmax(pred).squeeze() if pred.ndim == 2 else pred.squeeze()
        idx = int(np.argmax(probs))
        classes = CROP_CLASS_NAMES[crop]
        if idx < 0 or idx >= len(classes):
            return {"error": f"Predicted class index {idx} out of range for {crop}"}
        
        cls_name = classes[idx].replace("_", " ")
        confidence = float(probs[idx])
        
        # Check if confidence is below threshold
        if confidence < CONFIDENCE_THRESHOLD:
            elapsed = round((time.time() - started) * 1000)
            place_label = await _reverse_geocode(lat, lng)
            
            # Store low confidence prediction in database
            try:
                db = get_db()
                doc = {
                    "user_id": user_id,
                    "session_id": session_id,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "crop": crop,
                    "file_name": image.filename,
                    "image_url": None,
                    "model_used": "cnn",
                    "predicted_class": cls_name,
                    "confidence": confidence,
                    "raw_probs": {classes[i].replace("_", " "): float(probs[i]) for i in range(len(classes))},
                    "latency_ms": elapsed,
                    "geo": {"lat": lat, "lng": lng, "accuracy": accuracy, "place_label": place_label},
                    "app_version": "1.0.0",
                    "low_confidence": True,
                }
                db["predictions"].insert_one(doc)
            except Exception:
                pass
            
            # Return confidence feedback with retake suggestions
            is_hindi = language and language.lower() == "hindi"
            suggestions = [
                "Retake the photo from a different angle",
                "Ensure good lighting conditions", 
                "Make sure the crop leaves are clearly visible",
                "Avoid blurry or distant shots",
                "Capture multiple leaves if possible"
            ] if not is_hindi else [
                "तस्वीर को अलग कोण से लें",
                "अच्छी रोशनी की स्थिति सुनिश्चित करें",
                "फसल की पत्तियों को स्पष्ट रूप से दिखाई देने दें",
                "धुंधली या दूर की तस्वीरों से बचें",
                "यदि संभव हो तो कई पत्तियों को कैप्चर करें"
            ]
            
            return JSONResponse(content={
                "crop": crop,
                "confidence": confidence,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "low_confidence": True,
                "message": "Image quality is insufficient for reliable disease detection" if not is_hindi else "विश्वसनीय रोग पहचान के लिए छवि गुणवत्ता अपर्याप्त है",
                "suggestions": suggestions,
                "predicted_class": cls_name,
                "probabilities": {classes[i].replace("_", " "): float(probs[i]) for i in range(len(classes))},
                "model_used": "cnn",
                "latency_ms": elapsed,
                "place_label": place_label,
            })
        
        # High confidence - proceed with normal disease detection
        details = None
        if crop in CROP_DETAILS:
            for d in CROP_DETAILS[crop]:
                if d["name"].lower() == cls_name.lower():
                    details = d
                    break
        elapsed = round((time.time() - started) * 1000)

        place_label = await _reverse_geocode(lat, lng)  # [reverse geocoding] [web:205]
        try:
            db = get_db()
            doc = {
                "user_id": user_id,
                "session_id": session_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "crop": crop,
                "file_name": image.filename,
                "image_url": None,
                "model_used": "cnn",
                "predicted_class": cls_name,
                "raw_probs": {classes[i].replace("_", " "): float(probs[i]) for i in range(len(classes))},
                "latency_ms": elapsed,
                "geo": {"lat": lat, "lng": lng, "accuracy": accuracy, "place_label": place_label},
                "app_version": "1.0.0",
            }
            db["predictions"].insert_one(doc)  # [persist to Mongo] [web:311]
        except Exception:
            pass

        return JSONResponse(content={
            "crop": crop,
            "prediction": cls_name,
            "confidence": confidence,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "low_confidence": False,
            "probabilities": {classes[i].replace("_", " "): float(probs[i]) for i in range(len(classes))},
            "model_used": "cnn",
            "details": details,
            "latency_ms": elapsed,
            "place_label": place_label,
        })
    except Exception as e:
        return JSONResponse(content={"error": f"Error during CNN prediction: {e}"})

@app.get("/city_weather")
def city_weather(city: str = Query(..., description="City name e.g., Nashik")):
    try:
        weather_data, location, country, state = get_weather_by_city(city)
        temp = weather_data.get("temp")
        humidity = weather_data.get("humidity")
        health_status, health_message = get_general_plant_health(temp, humidity)
        crops = ["tomato", "potato", "maize", "cotton", "apple"]
        crop_data: Dict[str, Any] = {}
        for c in crops:
            stresses = check_stress_conditions_all(weather_data, c)
            risks = check_disease_risks_all(weather_data, c)
            formatted = [
                {
                    "name": r["disease"],
                    "risk": r["risk"],
                    "probability": r["probability"],
                    "expected_range": r["expected_range"],
                    "advice": r["advice"],
                }
                for r in risks
            ]
            crop_data[c] = {
                "plant_health": {"status": health_status, "message": health_message},
                "stresses": stresses,
                "diseases": formatted,
            }
        return {
            "temperature": temp,
            "humidity": humidity,
            "location": {"city": location, "country": country, "state": state},
            "crops": crop_data,
        }
    except Exception as e:
        return {"error": f"Internal server error: {str(e)}"}

class SoilRequest(BaseModel):
    soil_type: str
    crop: Optional[str] = None

def _titleize_crop(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    s = name.strip()
    return s[0].upper() + s[1:].lower() if s else None

@app.post("/soil_recommendation")
def get_soil_recommendation(request: SoilRequest):
    soil_type = (request.soil_type or "").strip().capitalize()
    if soil_type not in SOIL_DATABASE:
        return {"error": "Soil type not found. Choose from: Loamy, Sandy, Black, Red, Alluvial, Clay."}
    entry = SOIL_DATABASE[soil_type]
    crops_list = entry.get("crops", [])
    details = entry.get("details", {})
    crop_key = _titleize_crop(request.crop)
    if crop_key and crop_key not in details:
        crop_key = None
    if crop_key:
        sel = details[crop_key]
        return {
            "soil_type": soil_type,
            "recommended_crops": crops_list,
            "fertilizer_by_crop": {
                crop_key: {
                    "basal_fertilizer": sel.get("basal_fertilizer", {}),
                    "top_dressing": sel.get("top_dressing", {}),
                    "organic_management": sel.get("organic_management", {}),
                }
            },
        }
    fert_all: Dict[str, Dict[str, Dict[str, str]]] = {}
    for c, d in details.items():
        fert_all[c] = {
            "basal_fertilizer": d.get("basal_fertilizer", {}),
            "top_dressing": d.get("top_dressing", {}),
            "organic_management": d.get("organic_management", {}),
        }
    return {"soil_type": soil_type, "recommended_crops": crops_list, "fertilizer_by_crop": fert_all}

@app.get("/prices")
def prices(
    commodity: str = Query(..., description="Commodity name e.g., Tomato"),
    state: Optional[str] = Query(None, description="Optional state filter e.g., Haryana"),
    district: Optional[str] = Query(None, description="Optional district filter e.g., Hisar"),
    market: Optional[str] = Query(None, description="Optional market filter e.g., Hansi"),
    limit: int = Query(200, ge=1, le=10000),
):
    try:
        def norm(x: Optional[str]) -> Optional[str]:
            if not x:
                return None
            s = x.strip()
            return s[0].upper() + s[1:].lower() if s else None

        result = fetch_prices(
            commodity=(commodity or "").strip(),
            state=norm(state),
            district=norm(district),
            market=norm(market),
            limit=limit,
        )

        if isinstance(result, dict) and "data" in result and (district or market):
            data = result.get("data") or []
            d_norm = norm(district)
            m_norm = norm(market)

            def name_norm(v: Optional[str]) -> Optional[str]:
                if not v:
                    return None
                v = v.strip()
                return v[0].upper() + v[1:].lower()

            filtered = []
            for row in data:
                row_d = name_norm(row.get("district") or row.get("DistrictName") or row.get("district_name"))
                row_m = name_norm(row.get("market") or row.get("MarketName") or row.get("market_name"))
                if d_norm and row_d and row_d != d_norm:
                    continue
                if m_norm and row_m and row_m != m_norm:
                    continue
                filtered.append(row)
            result["data"] = filtered

        return result
    except Exception as e:
        return {"error": f"Failed to fetch prices: {e}"}

@app.post("/api/geolocate")
async def geolocate(request: Request):
    key = os.getenv("GEOLOCATION_API_KEY")
    if not key:
        raise HTTPException(status_code=500, detail="Server geolocation key not configured")
    try:
        body = await request.json()
    except Exception:
        body = None
    payload = body if isinstance(body, dict) and body else {"considerIp": True}
    url = f"https://www.googleapis.com/geolocation/v1/geolocate?key={key}"
    timeout = httpx.Timeout(8.0, connect=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, json=payload)
    if resp.status_code != 200:
        try:
            err = resp.json()
        except Exception:
            err = {"message": resp.text}
        raise HTTPException(status_code=resp.status_code, detail={"google_error": err})
    data = resp.json()
    loc = data.get("location") or {}
    return {"lat": loc.get("lat"), "lng": loc.get("lng"), "accuracy": data.get("accuracy")}

@app.get("/")
def read_root():
    return {"message": "Welcome to the Crop Disease Prediction API"}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
