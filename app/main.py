from fastapi import FastAPI

from modules.m01_hallucination.lesson_01_baseline import (
    router as baseline_router
)


app = FastAPI(
    title="Applied AI Engineering Lab",
    version="0.1.0"
)


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(baseline_router)