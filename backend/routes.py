# backend/routes.py
from fastapi import APIRouter, HTTPException
from db import list_events, get_event

router = APIRouter(prefix="/backend")


@router.get("/events")
def events():
    return list_events()


@router.get("/events/{event_id}")
def event(event_id: str):
    ev = get_event(event_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="not found")
    return ev