import base64
import io
import os
import threading
import time
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
import uvicorn

from mlx_vlm import load
from mlx_vlm.decision import predict as decision_predict

MODEL_ID = os.environ.get("D1_MODEL_ID", "LiquidAI/d1-omni-600M-MLX-8bit")
HOST = os.environ.get("D1_HOST", "127.0.0.1")
PORT = int(os.environ.get("D1_PORT", "8787"))

app = FastAPI(title="Local d1-omni-600M System-One Server (Apple Silicon MLX)")

_lock = threading.Lock()
_model = None
_processor = None
_loaded_model_id = None
_warmup_ms = 0.0
_total_calls = 0
_avg_latency_ms = 0.0
_answer_cache: Dict[str, Dict[str, Any]] = {}
_rotate_cursor = 0
_tick_index = 0

REFLEX_CONTROL_ORDER = ["route", "throttle", "steer", "button", "obstacle"]
COGNITION_ORDER = ["scene", "situation", "intent", "expected_benefit"]


class DecisionsRequest(BaseModel):
    model: str | None = None
    input: List[Dict[str, Any]]
    questions: Dict[str, Dict[str, Any]]
    fast_mode: bool = False


def _extract_answer_dict(raw_ans: Any) -> Dict[str, Any]:
    """Normalize mlx_vlm decision result objects or dicts into Gemini /v1beta/decisions format."""
    if isinstance(raw_ans, dict):
        probs = raw_ans.get("probabilities") or raw_ans.get("probs") or {}
        choice = raw_ans.get("choice") or raw_ans.get("label") or raw_ans.get("value")
        conf = raw_ans.get("confidence") or raw_ans.get("score")
    else:
        probs = getattr(raw_ans, "probabilities", None) or getattr(raw_ans, "probs", None) or {}
        choice = getattr(raw_ans, "choice", None) or getattr(raw_ans, "label", None) or getattr(raw_ans, "value", None)
        conf = getattr(raw_ans, "confidence", None) or getattr(raw_ans, "score", None)

    clean_probs: Dict[str, float] = {}
    if isinstance(probs, dict):
        for k, v in probs.items():
            try:
                clean_probs[str(k)] = float(v)
            except Exception:
                pass

    if choice is None and clean_probs:
        choice = max(clean_probs.items(), key=lambda kv: kv[1])[0]
    if conf is None:
        if choice is not None and str(choice) in clean_probs:
            conf = clean_probs[str(choice)]
        elif clean_probs:
            conf = max(clean_probs.values())
        else:
            conf = 0.0

    return {
        "choice": str(choice) if choice is not None else "",
        "confidence": float(conf),
        "probabilities": clean_probs,
    }


def _load_model():
    global _model, _processor, _loaded_model_id, _warmup_ms
    candidates = [MODEL_ID, "LiquidAI/d1-omni-600M-MLX-fp16", "LiquidAI/d1-omni-600M"]
    last_err = None
    for candidate in candidates:
        try:
            print(f"[local_d1] Loading {candidate} on Apple Silicon MLX...", flush=True)
            t0 = time.perf_counter()
            m, p = load(candidate, trust_remote_code=True)
            _model, _processor, _loaded_model_id = m, p, candidate
            # Warmup Metal shaders with a tiny dummy image + 1 choice question
            dummy = Image.new("RGB", (320, 180), color=(40, 80, 120))
            _ = decision_predict(
                _model,
                _processor,
                state="Warmup test.",
                questions={
                    "ping": {
                        "type": "choice",
                        "instructions": "Warmup check",
                        "criteria": {"ok": "ready", "wait": "not ready"},
                    }
                },
                images=[dummy],
            )
            _warmup_ms = (time.perf_counter() - t0) * 1000.0
            print(f"[local_d1] Ready! Model={_loaded_model_id} warmup={_warmup_ms:.1f}ms", flush=True)
            return
        except Exception as exc:
            print(f"[local_d1] Failed loading {candidate}: {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"Could not load any d1-omni-600M model: {last_err}")


@app.on_event("startup")
def on_startup():
    _load_model()


@app.get("/health")
def health():
    return {
        "status": "ok" if _model is not None else "loading",
        "model": _loaded_model_id,
        "ready": _model is not None,
        "warmup_ms": round(_warmup_ms, 1),
        "total_calls": _total_calls,
        "avg_latency_ms": round(_avg_latency_ms, 1),
    }


@app.post("/v1/decisions")
def decide(req: DecisionsRequest):
    global _total_calls, _avg_latency_ms
    if _model is None or _processor is None:
        raise HTTPException(status_code=503, detail="Local d1-omni-600M model is still loading")

    t0 = time.perf_counter()
    text_parts: List[str] = []
    images: List[Image.Image] = []

    for block in req.input:
        btype = block.get("type")
        if btype == "text":
            txt = block.get("text", "")
            if txt:
                text_parts.append(str(txt))
        elif btype == "image":
            b64 = block.get("data", "")
            if b64:
                raw_bytes = base64.b64decode(b64)
                img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                max_side = 256 if req.fast_mode else 384
                if max(img.size) > max_side:
                    img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                images.append(img)

    state_text = "\n".join(text_parts) if text_parts else None
    max_state = 420 if req.fast_mode else 760
    if state_text and len(state_text) > max_state:
        state_text = state_text[:max_state]

    # Compact question criteria strings for minimal token overhead
    all_compact: Dict[str, Dict[str, Any]] = {}
    for qk, qv in req.questions.items():
        qcopy = dict(qv)
        if isinstance(qcopy.get("instructions"), str) and len(qcopy["instructions"]) > 32:
            qcopy["instructions"] = qcopy["instructions"][:32]
        if isinstance(qcopy.get("criteria"), dict):
            qcopy["criteria"] = {
                ck: (cv[:20] if isinstance(cv, str) and len(cv) > 20 else cv)
                for ck, cv in qcopy["criteria"].items()
            }
        all_compact[qk] = qcopy

    # ULTRA-FAST <50-90ms SCHEDULER:
    # Profiling on Apple M4 proved d1-omni-600M runs ~38ms per question (text-only) and +155ms when encoding an image!
    # Running 10 questions + image in 1 call took ~2,500ms.
    # Instead, we run:
    #   - Ticks 0, 1, 2 (75% of ticks): TEXT-ONLY (uses rich ANE 3D/YOLO/OCR/GPS Scene Graph!) with 1 rotating control question (~38-55ms!)
    #   - Tick 3 (25% of ticks): 1 VISUAL question WITH image (~190ms) to ground scene/cognition visually!
    # Cached recent answers are merged so the caller always receives ALL 14+ answers at 10-20 FPS!
    global _rotate_cursor, _tick_index
    use_images = images if images else None
    if len(all_compact) > 2:
        is_vision_tick = (_tick_index % 4 == 3) and bool(images)
        _tick_index += 1
        ordered_keys = (
            [k for k in REFLEX_CONTROL_ORDER if k in all_compact]
            + [k for k in COGNITION_ORDER if k in all_compact]
            + [k for k in all_compact.keys() if k not in REFLEX_CONTROL_ORDER and k not in COGNITION_ORDER]
        )
        if is_vision_tick:
            # Visual grounding tick (~190ms): pick 1 visual/scene/cognition question WITH the 3-panel image
            vis_pool = [k for k in COGNITION_ORDER if k in all_compact] or ordered_keys
            chosen = vis_pool[(_tick_index // 4) % len(vis_pool)]
            batch_questions = {chosen: all_compact[chosen]}
            use_images = images
        else:
            # Ultra-fast <50ms TEXT-ONLY reflex tick: pick 1 key (prioritizing control + uncached keys)
            uncached = [k for k in ordered_keys if k not in _answer_cache]
            if uncached:
                chosen = uncached[0]
            else:
                chosen = ordered_keys[_rotate_cursor % len(ordered_keys)]
                _rotate_cursor = (_rotate_cursor + 1) % len(ordered_keys)
            batch_questions = {chosen: all_compact[chosen]}
            use_images = None
    else:
        batch_questions = all_compact

    # Non-blocking lock acquisition (max 0.25s wait) prevents request pile-up timeout spirals!
    acquired = _lock.acquire(timeout=0.25)
    if not acquired:
        raise HTTPException(status_code=503, detail="Local d1-omni GPU busy; skipping stale frame")
    try:
        raw_out = decision_predict(
            _model,
            _processor,
            state=state_text,
            questions=batch_questions,
            images=use_images,
        )
    finally:
        _lock.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _total_calls += 1
    _avg_latency_ms = (_avg_latency_ms * (_total_calls - 1) + elapsed_ms) / _total_calls

    # Normalize raw_out into {answers: {...}, usage: {...}} and merge rolling cache
    answers_src = raw_out.get("answers", raw_out) if isinstance(raw_out, dict) else getattr(raw_out, "answers", raw_out)
    answers: Dict[str, Dict[str, Any]] = {}
    if isinstance(answers_src, dict):
        for q_name, q_val in answers_src.items():
            if q_name in req.questions:
                norm_ans = _extract_answer_dict(q_val)
                answers[q_name] = norm_ans
                _answer_cache[q_name] = norm_ans
        if not answers:
            for q_name, q_val in answers_src.items():
                answers[q_name] = _extract_answer_dict(q_val)

    for q_name in req.questions:
        if q_name not in answers and q_name in _answer_cache:
            answers[q_name] = _answer_cache[q_name]

    return {
        "model": _loaded_model_id,
        "local_latency_ms": round(elapsed_ms, 1),
        "answers": answers,
        "usage": {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
