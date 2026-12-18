"""API endpoints for Day 3 and Day 4."""
from fastapi import APIRouter, HTTPException
from .data_loader import load_data, summary
from .preprocess import clean, split, normalise

router = APIRouter(prefix="/data", tags=["data"])


def _load():
    try:
        return load_data()
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/summary")
def data_summary():
    return summary(_load())


@router.get("/preprocess")
def data_preprocess():
    try:
        train, test = split(clean(_load()))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    train, test = normalise(train, test)
    return {"train_rows": len(train), "test_rows": len(test),
            "features": list(train.columns)}
