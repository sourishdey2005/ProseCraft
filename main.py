import os
import re
import json
import asyncio
from typing import List, Tuple, Dict, Optional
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

ENGINE_PROFILES = {
    "balanced": {
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "thinking": False,
        "temperature": 0.92,
        "top_p": 0.95,
    },
    "deep": {
        "model": "nvidia/nemotron-3-ultra-550b-a55b",
        "thinking": True,
        "temperature": 0.95,
        "top_p": 0.95,
    },
}

MAX_WORDS = 30000
CHUNK_TARGET_WORDS = 1000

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
    locked_terms: Optional[str] = Field(default="")


class RerollRequest(BaseModel):
    sentence: str = Field(..., min_length=3, max_length=2000)
    tone: str = Field(default="professional")


def protect_entities(text: str, locked_terms_raw: str = "") -> Tuple[str, Dict[str, str]]:
    store: Dict[str, str] = {}

    def _math_replacer(match: re.Match) -> str:
        token = f"[[EQ_{len(store):04d}]]"
        store[token] = match.group(0)
        return token

    protected = COMBINED_MATH_REGEX.sub(_math_replacer, text)

    if locked_terms_raw:
        terms = [t.strip() for t in locked_terms_raw.split(",") if t.strip()]
        terms.sort(key=len, reverse=True)
        for term in terms:
            pattern = re.compile(re.escape(term))

            def _term_replacer(match: re.Match) -> str:
                token = f"[[TM_{len(store):04d}]]"
                store[token] = match.group(0)
                return token

            protected = pattern.sub(_term_replacer, protected)

    return protected, store


def restore_entities(text: str, store: Dict[str, str]) -> str:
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
        "professional": "Write in an authoritative, natural executive voice—clear, idiomatic, and grounded like an experienced industry practitioner.",
        "academic": "Write in fluid, publication-grade scholarly prose with sophisticated clause variety, active-passive balance, and authentic academic cadence.",
        "conversational": "Write in a warm, effortless, everyday human voice with natural rhythm and direct phrasing.",
    }
    selected_tone = tone_directives.get(tone, tone_directives["professional"])

    return (
        "You are a senior human editor performing a deep structural rewrite. Your job is to completely re-express the user's ideas in fresh, natural human prose so zero AI-detection fingerprints remain.\n"
        f"{selected_tone}\n\n"
        "MANDATORY TRANSFORMATION RULES:\n"
        "1. NEVER copy the source's sentence skeletons, phrasing, or n-grams. Reconstruct every sentence from the ground up using fresh vocabulary, varied clause order (lead with subordinate clauses, conditions, or outcomes), and natural human rhythm.\n"
        "2. Break rigid AI patterns: if the input uses repetitive 'Label: explanation' or mechanical list structures, weave them into natural, varied phrasing (or keep numbered items only if essential, while completely rewriting the prose inside each item so none of the original phrasing survives).\n"
        "3. Vary sentence length sharply (high burstiness): pair concise, punchy 6–10 word sentences with richer 20–28 word analytical sentences.\n"
        "4. Ban all LLM clichés: never use 'delve', 'tapestry', 'testament', 'moreover', 'furthermore', 'crucial', 'pivotal', 'underscores', 'landscape', 'foster', 'realm', 'leverage', 'nuanced', 'comprehensive', 'streamline', or 'in conclusion'.\n"
        "5. Keep 100% of the factual claims, technical logic, and numbers intact—only transform the linguistic expression.\n"
        "6. Keep every placeholder token formatted as [[EQ_0000]] or [[TM_0000]] completely untouched.\n"
        "7. Output ONLY the rewritten text—no commentary, no quotes, no preamble."
    )


async def stream_chunk_tokens(chunk_text: str, tone: str, depth: str):
    profile = ENGINE_PROFILES.get(depth, ENGINE_PROFILES["balanced"])
    extra = {"chat_template_kwargs": {"enable_thinking": profile["thinking"]}}

    completion = await client.chat.completions.create(
        model=profile["model"],
        messages=[
            {"role": "system", "content": build_system_prompt(tone)},
            {
                "role": "user",
                "content": (
                    "Rewrite the following passage completely in fresh, natural human prose. "
                    "Do not echo the original wording or sentence structure:\n\n"
                    f"{chunk_text}"
                ),
            },
        ],
        temperature=profile["temperature"],
        top_p=profile["top_p"],
        presence_penalty=0.4,
        frequency_penalty=0.3,
        max_tokens=16384,
        extra_body=extra,
        stream=True,
    )

    async for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content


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

    protected_text, entity_store = protect_entities(payload.text, payload.locked_terms or "")
    chunks = split_into_chunks(protected_text)
    total_chunks = len(chunks)

    async def event_stream():
        try:
            for idx, chunk in enumerate(chunks, start=1):
                yield f"data: {json.dumps({'type': 'progress', 'index': idx, 'total': total_chunks})}\n\n"

                if idx > 1:
                    yield f"data: {json.dumps({'type': 'token', 'content': '\n\n'})}\n\n"

                pending_buf = ""
                async for token in stream_chunk_tokens(chunk, payload.tone, payload.depth):
                    pending_buf += token
                    # Hold back partial [[EQ_xxxx]] or [[TM_xxxx]] tokens until bracket closes
                    if "[[" in pending_buf and "]]" not in pending_buf[pending_buf.rfind("[["):]:
                        safe_cut = pending_buf.rfind("[[")
                        if safe_cut > 0:
                            emit_text = restore_entities(pending_buf[:safe_cut], entity_store)
                            pending_buf = pending_buf[safe_cut:]
                            yield f"data: {json.dumps({'type': 'token', 'content': emit_text})}\n\n"
                    else:
                        emit_text = restore_entities(pending_buf, entity_store)
                        pending_buf = ""
                        yield f"data: {json.dumps({'type': 'token', 'content': emit_text})}\n\n"
                    await asyncio.sleep(0)

                if pending_buf:
                    emit_text = restore_entities(pending_buf, entity_store)
                    yield f"data: {json.dumps({'type': 'token', 'content': emit_text})}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/reroll")
async def reroll_sentence(payload: RerollRequest):
    if not NVIDIA_API_KEY:
        raise HTTPException(status_code=500, detail="Server inference key is not configured.")

    protected_sentence, entity_store = protect_entities(payload.sentence)
    profile = ENGINE_PROFILES["balanced"]

    completion = await client.chat.completions.create(
        model=profile["model"],
        messages=[
            {
                "role": "system",
                "content": (
                    "Provide 2 distinct, natural human rewrites of the user's sentence. "
                    "Keep all [[EQ_xxxx]] tokens unchanged. Return ONLY a valid JSON array of 2 strings."
                ),
            },
            {"role": "user", "content": protected_sentence},
        ],
        temperature=0.95,
        top_p=0.95,
        presence_penalty=0.45,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=False,
    )

    raw = completion.choices[0].message.content or "[]"
    match = re.search(r"\[[\s\S]*\]", raw)
    try:
        variants = json.loads(match.group(0)) if match else []
    except Exception:
        variants = [line.strip("- •\"'") for line in raw.splitlines() if line.strip()][:2]

    restored = [restore_entities(v, entity_store) for v in variants[:2] if isinstance(v, str)]
    return {"variants": restored}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")
