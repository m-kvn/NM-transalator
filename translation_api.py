from asyncio import Lock
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, StringConstraints
from transformers import MarianMTModel, MarianTokenizer


MODEL_ID = "Helsinki-NLP/opus-mt-ar-en"
MAX_TEXT_LENGTH = 2_000


class TranslationRequest(BaseModel):
    text: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT_LENGTH),
    ]


class TranslationResponse(BaseModel):
    translation: str


class Translator:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = MarianTokenizer.from_pretrained(MODEL_ID)
        self.model = MarianMTModel.from_pretrained(MODEL_ID, use_safetensors=False)
        self.model.to(self.device).eval()
        self.max_input_tokens = self.model.config.max_position_embeddings

    def translate(self, text: str) -> str:
        inputs = self.tokenizer(text, return_tensors="pt", verbose=False)
        if inputs["input_ids"].shape[-1] > self.max_input_tokens:
            raise HTTPException(
                status_code=422,
                detail=f"Text exceeds the model's {self.max_input_tokens}-token limit. Split it into smaller parts.",
            )

        with torch.inference_mode():
            output = self.model.generate(**inputs.to(self.device))
            return self.tokenizer.decode(output[0].cpu(), skip_special_tokens=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[dict[str, Translator | Lock]]:
    yield {
        "translator": await run_in_threadpool(Translator),
        "inference_lock": Lock(),
    }


app = FastAPI(title="NM transalator", lifespan=lifespan)


@app.post("/translate")
async def translate(payload: TranslationRequest, request: Request) -> TranslationResponse:
    translator: Translator = request.state.translator
    async with request.state.inference_lock:
        translation = await run_in_threadpool(translator.translate, payload.text)
    return TranslationResponse(translation=translation)
