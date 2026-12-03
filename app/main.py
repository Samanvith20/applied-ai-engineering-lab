from fastapi import FastAPI

from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
)
from app.services.llm_service import generate_response


app = FastAPI(
    title="Applied AI Engineering Lab",
    version="0.1.0"
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    return generate_response(request.question)