"""API endpoints for Day 3."""
from fastapi import APIRouter, HTTPException
from .data_loader import load_data, summary

router = APIRouter(prefix="/data", tags=["data"])


def _load():
    try:
        return load_data()
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/summary")
def data_summary():
    return summary(_load())


