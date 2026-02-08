import os
from typing import Optional
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from pymongo.database import Database
from pymongo.errors import PyMongoError

_client: Optional[MongoClient] = None
_db: Optional[Database] = None

def get_db() -> Database:
    global _client, _db
    if _db is not None:
        return _db
    uri = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    db_name = os.getenv("MONGODB_DB", "drcrop")
    _client = MongoClient(uri, server_api=ServerApi("1"))
    _client.admin.command("ping")
    _db = _client[db_name]
    _db["predictions"].create_index([("created_at", 1)])
    _db["predictions"].create_index([("user_id", 1), ("created_at", -1)])
    _db["predictions"].create_index([("crop", 1), ("created_at", -1)])
    return _db
