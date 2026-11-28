"""Endpoint de conversation avec le modèle Ollama local."""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from .prompts import FAQEntry, build_system_prompt


router = APIRouter(tags=["Chatbot"])
FAQ_PATH = Path(__file__).with_name("faq.json")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=16)
    context: dict[str, str | int | float | None] = Field(default_factory=dict)

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Le message ne peut pas être vide.")
        return value


class ChatResponse(BaseModel):
    answer: str
    model: str


@lru_cache(maxsize=1)
def load_faq() -> list[FAQEntry]:
    """Charge et valide la FAQ utilisée pour cadrer les réponses."""
    try:
        entries = json.loads(FAQ_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Impossible de charger la FAQ du chatbot.",
        ) from exc

    if not isinstance(entries, list) or any(
        not isinstance(entry, dict)
        or not isinstance(entry.get("question"), str)
        or not isinstance(entry.get("answer"), str)
        or not isinstance(entry.get("keywords"), list)
        or any(not isinstance(keyword, str) for keyword in entry["keywords"])
        for entry in entries
    ):
        raise HTTPException(
            status_code=500,
            detail="Le format du fichier FAQ du chatbot est invalide.",
        )
    return entries


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Transmet le message et son historique à l'API de chat Ollama."""
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    if not base_url.startswith(("http://", "https://")) or not model:
        raise HTTPException(
            status_code=500,
            detail="OLLAMA_BASE_URL ou OLLAMA_MODEL est mal configuré.",
        )

    messages = [
        {
            "role": "system",
            "content": build_system_prompt(load_faq(), request.context),
        },
        *[message.model_dump() for message in request.history],
        {"role": "user", "content": request.message},
    ]

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=5.0)
        ) as client:
            response = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {"num_predict": 128},
                },
            )
            response.raise_for_status()
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Ollama est inaccessible. Vérifiez qu'il est démarré et que "
                "OLLAMA_BASE_URL est correct."
            ),
        ) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Ollama n'a pas répondu dans le délai imparti.",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama a renvoyé une erreur HTTP ({exc.response.status_code}).",
        ) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Ollama a renvoyé une réponse JSON invalide.",
        ) from exc

    ollama_message = payload.get("message") if isinstance(payload, dict) else None
    answer = (
        ollama_message.get("content")
        if isinstance(ollama_message, dict)
        else None
    )
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(
            status_code=502,
            detail="Ollama n'a pas renvoyé de réponse exploitable.",
        )
    return ChatResponse(answer=answer.strip(), model=model)