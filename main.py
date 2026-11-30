import os
import re
import json
import asyncio
from typing import List, Tuple, Dict
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="ProseCraft")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
client = AsyncOpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY,
)

# Internal routing map — never exposed to frontend
ENGINE_PROFILES = {
    "balanced": {
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "thinking": False,
        "temperature": 0.85,
        "top_p": 0.92,
    },
    "deep": {
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "thinking": True,
        "temperature": 0.9,
        "top_p": 0.95,
    },
}

MAX_WORDS = 30000
CHUNK_TARGET_WORDS = 1100

MATH_PATTERNS = [
    r"\$\$[\s\S]+?\$\$",
    r"\\\[[\s\S]+?\\\]",
    r"\\\([\s\S]+?\\\)",
    r"\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}[\s\S]+?\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}",
    r"(?<!\$)\$(?!\$)(?:\\.|[^$\n])+?(?<!\$)\$(?!\$)",
]
COMBINED_MATH_REGEX = re.compile("|".join(MATH_PATTERNS))


class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    tone: str = Field(default="professional")
    depth: str = Field(default="balanced")


def protect_equations(text: str) -> Tuple[str, Dict[str, str]]:
    store: Dict[str, str] = {}

    def _replacer(match: re.Match) -> str:
        token = f"[[EQ_{len(store):04d}]]"
        store[token] = match.group(0)
        return token

    protected = COMBINED_MATH_REGEX.sub(_replacer, text)
    return protected, store


def restore_equations(text: str, store: Dict[str, str]) -> str:
    for token, original in store.items():
        text = text.replace(token, original)
    return text


def split_into_chunks(text: str, target_words: int = CHUNK_TARGET_WORDS) -> List[str]:
    paragraphs = re.split(r"(\n\s*\n)", text)
    chunks: List[str] = []
    current: List[str] = []
    current_words = 0

    for part in paragraphs:
        w_count = len(part.split())
        if current_words + w_count > target_words and current:
            chunks.append("".join(current))
            current = [part]
            current_words = w_count
        else:
            current.append(part)
            current_words += w_count

    if current:
        chunks.append("".join(current))

    return [c for c in chunks if c.strip()]


def build_system_prompt(tone: str) -> str:
    tone_directives = {
        "professional": "Adopt an authoritative, articulate, and natural executive-professional voice suitable for publications, reports, and formal communication.",
        "academic": "Adopt a rigorous, scholarly, and publication-grade academic prose style with natural syntactic flow and precise domain terminology.",
        "conversational": "Adopt a warm, clear, natural human voice with effortless transitions and authentic cadence.",
    }
    selected_tone = tone_directives.get(tone, tone_directives["professional"])

    return (
        "You are an elite human developmental editor. Rewrite the user's text so it reads 100% as authentic, high-craft human writing with natural burstiness, varied sentence architecture, and genuine rhythm.\n"
        f"{selected_tone}\n\n"
        "STRICT RULES:\n"
        "1. Eliminate all predictable AI phrasing, mechanical transitions, and repetitive sentence openers (never use words/phrases like 'delve', 'tapestry', 'testament', 'moreover', 'furthermore', 'in conclusion', 'it is crucial to note', 'underscores', 'pivotal', 'landscape', 'foster', 'realm', 'leverage', 'nuanced', 'comprehensive').\n"
        "2. Vary sentence lengths dynamically—mix crisp, direct statements with well-paced complex sentences.\n"
        "3. Preserve 100% of the factual meaning, technical accuracy, numbers, citations, and paragraph structure.\n"
        "4. NEVER alter, remove, or reformat any placeholder tokens formatted like [[EQ_0001]] or any mathematical symbols/formulas.\n"
        "5. Output ONLY the rewritten text. Do not include preambles, explanations, markdown wrappers, or notes."
    )


async def process_chunk(chunk_text: str, tone: str, depth: str) -> str:
    profile = ENGINE_PROFILES.get(depth, ENGINE_PROFILES["balanced"])
    extra = {"chat_template_kwargs": {"enable_thinking": profile["thinking"]}}

    completion = await client.chat.completions.create(
        model=profile["model"],
        messages=[
            {"role": "system", "content": build_system_prompt(tone)},
            {"role": "user", "content": chunk_text},
        ],
        temperature=profile["temperature"],
        top_p=profile["top_p"],
        max_tokens=16384,
        extra_body=extra,
        stream=True,
    )

    output_parts: List[str] = []
    async for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        # Ignore reasoning_content internally; emit only final prose
        if delta.content:
            output_parts.append(delta.content)

    return "".join(output_parts)


@app.post("/api/humanize")
async def humanize_endpoint(payload: HumanizeRequest):
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=500, detail="Server inference key is not configured.")

    words = payload.text.split()
    if len(words) > MAX_WORDS:
        raise HTTPException(
            status_code=400,
            detail=f"Input exceeds the {MAX_WORDS:,}-word limit ({len(words):,} words provided).",
        )

    protected_text, eq_store = protect_equations(payload.text)
    chunks = split_into_chunks(protected_text)
    total_chunks = len(chunks)

    async def event_stream():
        try:
            for idx, chunk in enumerate(chunks, start=1):
                rewritten = await process_chunk(chunk, payload.tone, payload.depth)
                restored = restore_equations(rewritten, eq_store)
                data = {
                    "type": "chunk",
                    "index": idx,
                    "total": total_chunks,
                    "content": restored,
                }
                yield f"data: {json.dumps(data)}\n\n"
                await asyncio.sleep(0)

            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            err = {"type": "error", "message": str(exc)}
            yield f"data: {json.dumps(err)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")
