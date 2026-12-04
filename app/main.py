from fastapi import FastAPI

from modules.m01_hallucination.lesson_01_baseline import (
    router as baseline_router
)
from modules.m01_hallucination.lesson_02_grounding import (
    router as grounding_router
)
from modules.m01_hallucination.lesson_04_abstention import (
    router as abstention_router
)

from modules.m01_hallucination.lesson_05_structured_outputs import (
    router as structured_router
)



app = FastAPI(
    title="Applied AI Engineering Lab",
    version="0.1.0"
)


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(baseline_router)
app.include_router(grounding_router)
app.include_router(abstention_router)
app.include_router(structured_router)