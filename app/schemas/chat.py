from pydantic import BaseModel, Field,ConfigDict
from typing import Literal

class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


class ChatResponse(BaseModel):
    question: str
    answer: str
    model: str
    prompt_version: str



class NovaStoreStructuredAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str

    status: Literal[
        "ANSWERED",
        "PARTIALLY_ANSWERED",
        "UNAVAILABLE"
    ]

    return_window_days: int | None
    delivery_charge_inr: int | None
    warranty_period_months: int | None
    support_phone_number: str | None
    store_opening_hours: str | None

    missing_information: list[str]


class StructuredChatResponse(BaseModel):
    question: str
    result: NovaStoreStructuredAnswer
    model: str
    prompt_version: str