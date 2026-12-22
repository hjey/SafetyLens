# backend/main.py

import os
import time

from fastapi import FastAPI
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

from db import check_postgres_connection, init_db
from mqtt_ingest import MqttIngest
from routes import router

load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://frontend:3000", "*"], # nginx 적용 후에 "*" 제거 예정.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

ingest = MqttIngest(
    os.getenv("MQTT_HOST", "mosquitto"),
    int(os.getenv("MQTT_PORT", "1883")),
    os.getenv("MQTT_USER") or None,
    os.getenv("MQTT_PASSWORD") or None,
)


@app.on_event("startup")
async def startup():
    print("DB Connection Check Start. ")
    for _ in range(10):
        if check_postgres_connection():
            init_db()
            break
        time.sleep(2)
    ingest.start()


@app.on_event("shutdown")
async def shutdown():
    ingest.stop()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/backend/mqtt")
async def mqtt_status():
    return {"connected": ingest.connected, "stats": ingest.stats, "devices": ingest.devices}