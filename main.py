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
        "pass1_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "pass2_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "thinking": False,
    },
    "deep": {
        "pass1_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "pass2_model": "nvidia/nemotron-3-ultra-550b-a55b",
        "thinking": True,
    },
}

MAX_WORDS = 30000
CHUNK_TARGET_WORDS = 950

MATH_PATTERNS = [
    r"\$\$[\s\S]+?\$\$",
    r"\\\[[\s\S]+?\\\]",
    r"\\\([\s\S]+?\\\)",
    r"\\begin\{(?:equation|align|gather|multline|eqnarray)\*?\}[\s\S]+?\\end\{(?:equation|align|gather|multline|eqnarray)\*?\}",
    r"(?<!\$)\$(?!\$)(?:\\.|[^$\n])+?(?<!\$)\$(?!\$)",
]
COMBINED_MATH_REGEX = re.compile("|".join(MATH_PATTERNS))

# Post-processing lexicon scrubbers for residual LLM giveaways
BANNED_REPLACEMENTS = [
    (r"\bdelve into\b", "examine"),
    (r"\bdelving into\b", "examining"),
    (r"\bmoreover,\s*", ""),
    (r"\bfurthermore,\s*", "On top of that, "),
    (r"\bin conclusion,\s*", ""),
    (r"\bit is crucial to note that\s*", ""),
    (r"\bit is important to note that\s*", ""),
    (r"\bplays a pivotal role in\b", "shapes"),
    (r"\bserves as a testament to\b", "reflects"),
    (r"\bcomprehensive\b", "thorough"),
    (r"\bunderscores\b", "highlights"),
    (r"\blandscape\b", "field"),
    (r"\bleverage\b", "use"),
    (r"\bleveraging\b", "using"),
    (r"\bfoster\b", "encourage"),
    (r"\bnuanced\b", "subtle"),
]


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


def apply_human_micro_edits(text: str) -> str:
    """Lightweight deterministic pass that removes residual LLM clichés and softens uniform cadence."""
    cleaned = text
    for pattern, repl in BANNED_REPLACEMENTS:
        cleaned = re.sub(pattern, repl, cleaned, flags=re.IGNORECASE)
    # Clean up double spaces created by stripped filler openers
    cleaned = re.sub(r" {2,}", " ", cleaned)
    # Capitalize sentence starts after stripped transitional openers
    cleaned = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), cleaned)
    return cleaned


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


def build_pass1_prompt(tone: str) -> str:
    tone_map = {
        "professional": "an experienced domain practitioner writing a clear, direct internal briefing",
        "academic": "a human researcher writing a peer-reviewed manuscript with genuine scholarly voice",
        "conversational": "an articulate human writer explaining ideas naturally in plain, direct language",
    }
    persona = tone_map.get(tone, tone_map["professional"])

    return (
        f"You are {persona}. Your task is Pass 1: Structural Deconstruction.\n"
        "Completely dismantle the original sentence architecture while keeping 100% of the underlying facts, data, and logic.\n\n"
        "RULES:\n"
        "1. Do NOT preserve the original clause order or sentence boundaries. Merge short choppy sentences together, and split long compound sentences into asymmetric units.\n"
        "2. Eliminate repetitive 'X: Y' colon patterns and uniform bullet cadences by weaving ideas into natural, varied prose unless numbered steps are strictly required—and if numbered, completely invert how each point is phrased.\n"
        "3. Never echo 3-word phrases from the source text.\n"
        "4. Leave every [[EQ_0000]] and [[TM_0000]] token untouched.\n"
        "5. Output ONLY the rewritten prose."
    )


def build_pass2_prompt(tone: str) -> str:
    return (
        "You are a senior human copy-editor performing Pass 2: Cadence & Perplexity Humanization.\n"
        "AI detectors flag text that has overly smooth, predictable syntax and uniform sentence rhythm. Your job is to introduce authentic human syntactic variety without altering the meaning or tone.\n\n"
        "STRICT ANTI-DETECTION RULES:\n"
        "1. High Burstiness: Alternate sharply between crisp, direct sentences (5–9 words) and longer, multi-clause analytical sentences (22–32 words).\n"
        "2. Asymmetric Openers: Vary how consecutive sentences begin—use prepositional phrases, participial clauses, concrete nouns, or direct verbs rather than repeating 'The...', 'This...', or 'It is...'.\n"
        "3. Idiomatic Human Word Choice: Prefer concrete, slightly unexpected active verbs over flat academic or corporate filler (e.g., use 'pinpoint', 'strip out', 'hold back', 'track down', 'weigh' instead of 'identify', 'eliminate', 'mitigate', 'investigate', 'evaluate').\n"
        "4. Zero AI Fingerprints: Never use 'moreover', 'furthermore', 'crucial', 'pivotal', 'underscore', 'delve', 'tapestry', 'testament', 'landscape', 'foster', 'realm', 'leverage', 'nuanced', 'comprehensive', 'streamline', or 'in summary'.\n"
        "5. Keep every [[EQ_0000]] and [[TM_0000]] placeholder completely unchanged.\n"
        "6. Output ONLY the final polished text—no explanations, headers, or notes."
    )


async def run_pass1(chunk_text: str, tone: str, model_name: str) -> str:
    completion = await client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": build_pass1_prompt(tone)},
            {
                "role": "user",
                "content": f"Restructure and rephrase this passage from scratch:\n\n{chunk_text}",
            },
        ],
        temperature=0.95,
        top_p=0.96,
        presence_penalty=0.5,
        frequency_penalty=0.35,
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=False,
    )
    return completion.choices[0].message.content or chunk_text


async def stream_pass2(draft_text: str, tone: str, model_name: str, use_thinking: bool):
    completion = await client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": build_pass2_prompt(tone)},
            {
                "role": "user",
                "content": (
                    "Refine the rhythm, word choice, and sentence variety of this draft so it reads "
                    "unmistakably like an experienced human writer:\n\n"
                    f"{draft_text}"
                ),
            },
        ],
        temperature=0.98,
        top_p=0.96,
        presence_penalty=0.55,
        frequency_penalty=0.4,
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"enable_thinking": use_thinking}},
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

    profile = ENGINE_PROFILES.get(payload.depth, ENGINE_PROFILES["balanced"])
    protected_text, entity_store = protect_entities(payload.text, payload.locked_terms or "")
    chunks = split_into_chunks(protected_text)
    total_chunks = len(chunks)

    async def event_stream():
        try:
            for idx, chunk in enumerate(chunks, start=1):
                yield f"data: {json.dumps({'type': 'progress', 'index': idx, 'total': total_chunks})}\n\n"

                if idx > 1:
                    yield f"data: {json.dumps({'type': 'token', 'content': '\n\n'})}\n\n"

                # Pass 1: Structural & syntactic deconstruction
                pass1_draft = await run_pass1(chunk, payload.tone, profile["pass1_model"])

                # Pass 2: Streaming cadence & perplexity disruption
                pending_buf = ""
                async for token in stream_pass2(
                    pass1_draft,
                    payload.tone,
                    profile["pass2_model"],
                    profile["thinking"],
                ):
                    pending_buf += token
                    if "[[" in pending_buf and "]]" not in pending_buf[pending_buf.rfind("[["):]:
                        safe_cut = pending_buf.rfind("[[")
                        if safe_cut > 0:
                            segment = apply_human_micro_edits(pending_buf[:safe_cut])
                            emit_text = restore_entities(segment, entity_store)
                            pending_buf = pending_buf[safe_cut:]
                            yield f"data: {json.dumps({'type': 'token', 'content': emit_text})}\n\n"
                    else:
                        segment = apply_human_micro_edits(pending_buf)
                        emit_text = restore_entities(segment, entity_store)
                        pending_buf = ""
                        yield f"data: {json.dumps({'type': 'token', 'content': emit_text})}\n\n"
                    await asyncio.sleep(0)

                if pending_buf:
                    segment = apply_human_micro_edits(pending_buf)
                    emit_text = restore_entities(segment, entity_store)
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
        model=profile["pass2_model"],
        messages=[
            {
                "role": "system",
                "content": (
                    "Provide 2 distinct, natural human rewrites of the user's sentence with varied rhythm and idiomatic phrasing. "
                    "Keep all [[EQ_xxxx]] tokens unchanged. Return ONLY a valid JSON array of 2 strings."
                ),
            },
            {"role": "user", "content": protected_sentence},
        ],
        temperature=0.98,
        top_p=0.96,
        presence_penalty=0.5,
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

    restored = [
        restore_entities(apply_human_micro_edits(v), entity_store)
        for v in variants[:2]
        if isinstance(v, str)
    ]
    return {"variants": restored}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")
