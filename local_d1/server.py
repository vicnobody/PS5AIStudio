"""Local Apple Silicon MLX d1-omni-600M + Local VLM Meta / Menu / System-2 Server.

Runs on http://127.0.0.1:8787 and serves:
  - GET  /health
  - POST /v1/decisions        (d1-omni-600M fast multi-choice router & action head)
  - GET  /v1/local_vlm/models (cached local MLX VLM models)
  - POST /v1/local_meta       (local Qwen/VLM tactical observation & micro-goal)
  - POST /v1/vlm_menu_nav     (local VLM visual menu navigation — no OCR required)
  - POST /v1/system2_think    (local System-2 text deliberation & stuck diagnosis)
"""

from __future__ import annotations

import base64
import gc
import io
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
import mlx.core as mx
from mlx_vlm import apply_chat_template, generate, load
from mlx_vlm.decision import predict as decision_predict
from mlx_vlm.utils import load_config


def _resolve_default_model_id() -> str:
    env_id = os.environ.get("D1_MODEL_ID", "").strip()
    if env_id:
        return env_id
    cfg = Path(__file__).resolve().parent / "installed_model.json"
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            mid = str(data.get("model_id") or "").strip()
            if mid:
                return mid
        except Exception:
            pass
    return "LiquidAI/LFM2-VL-450M"


MODEL_ID = _resolve_default_model_id()
HOST = os.environ.get("D1_HOST", "127.0.0.1")
PORT = int(os.environ.get("D1_PORT", "8787"))

app = FastAPI(title="Local d1-omni-600M System-One Server (Apple Silicon MLX)")

# --- Shared MLX GPU Lock & Fair Priority Queue ---
_lock = threading.Lock()
_lock_holder: str = ""
_lock_since: float = 0.0
_meta_waiters_lock = threading.Lock()
_meta_waiters = 0
_meta_waiting = threading.Event()  # Fair priority yield so /v1/decisions never starves /v1/local_meta, /v1/vlm_menu_nav, /v1/system2_think

_model: Any = None
_processor: Any = None
_loaded_model_id: str = ""
_warmup_ms: float = 0.0
_total_calls: int = 0
_avg_latency_ms: float = 0.0
_rotate_cursor: int = 0
_tick_index: int = 0

REFLEX_CONTROL_ORDER = (
    "route",
    "activity",
    "perception_hz",
    "throttle",
    "steer",
    "button",
    "obstacle",
)

COGNITION_ORDER = (
    "scene",
    "activity",
    "perception_hz",
    "situation",
    "intent",
    "expected_benefit",
)

DEFAULT_META_MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-6bit"
_meta_model: Any = None
_meta_processor: Any = None
_meta_config: Any = None
_loaded_meta_model_id: str = ""
_meta_load_error: str = ""
_meta_total_calls: int = 0
_meta_avg_latency_ms: float = 0.0
_meta_cache_hits: int = 0
_decisions_skipped_busy: int = 0
_meta_frame_cache: Dict[str, tuple[Dict[str, Any], float]] = {}
META_FRAME_CACHE_TTL_SEC = 8.0


def _image_tiny_hash(img: Image.Image) -> str:
    """<0.1ms 8x8 grayscale perceptual hash for deduplicating static frames on S2 VLM."""
    small = img.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    px = list(small.getdata())
    avg = sum(px) / max(1, len(px))
    bits = "".join("1" if p >= avg else "0" for p in px)
    return f"{int(bits, 2):016x}"

ANSWER_CACHE_TTL_SEC = 1.5
_answer_cache: Dict[str, tuple[Dict[str, Any], float]] = {}

VLM_NAME_KEYWORDS = (
    "vl",
    "vlm",
    "llava",
    "pixtral",
    "gemma-3",
    "gemma3",
    "gemma-4",
    "gemma4",
    "qwen2.5-vl",
    "qwen3-vl",
    "minicpm",
    "smolvlm",
    "internvl",
    "molmo",
)

VALID_ACTIVITIES = frozenset({
    "roaming",
    "driving",
    "objective",
    "fleeing",
    "hiding",
    "need_disguise_swap",
    "combat",
    "menu",
    "cutscene",
})

VALID_TARGET_BRANCHES = frozenset({
    "onFootCV",
    "driving",
    "combat",
    "menuOCR",
    "qteReflex",
    "navigation",
})

VALID_MENU_SCREEN_TYPES = frozenset({
    "gameplay",
    "ps5_home",
    "ps5_overlay",
    "game_title",
    "dialog",
    "pause_menu",
})

VALID_MENU_ACTIONS = frozenset({
    "dpad_left",
    "dpad_up",
    "dpad_down",
    "dpad_right",
    "cross",
    "circle",
    "options",
    "wait",
})

MENU_SAFETY_BLOCK_KEYWORDS = (
    "store",
    "purchase",
    "checkout",
    "delete",
    "uninstall",
    "購買",
    "商店",
    "結帳",
    "刪除",
    "解除安裝",
)

VALID_SYS2_STATUS = frozenset({
    "progressing",
    "slow_progress",
    "stuck_loop",
    "blocked",
    "completed",
})

VALID_SYS2_SKILLS = frozenset({
    "follow",
    "stop",
    "evade",
    "combat",
    "menu_nav",
    "unstuck_reverse",
    "enter_vehicle",
    "exit_vehicle",
})

FAST_PRIORITY_QUESTIONS = (
    "route",
    "activity",
    "perception_hz",
    "throttle",
    "steer",
    "button",
    "obstacle",
)

DEFAULT_QUESTION_CHOICES: Dict[str, str] = {
    "scene": "on_foot",
    "activity": "roaming",
    "route": "local_general_cv",
    "active_cl": "gta6_on_foot",
    "protagonist_visible": "on_foot_visible",
    "perception_hz": "10hz_normal",
    "throttle": "cruise_half",
    "steer": "straight",
    "obstacle": "clear",
    "button": "none",
}


def _acquire_meta_lock(timeout: float = 6.0) -> bool:
    global _meta_waiters
    with _meta_waiters_lock:
        _meta_waiters += 1
        _meta_waiting.set()
    try:
        return _lock.acquire(timeout=timeout)
    finally:
        with _meta_waiters_lock:
            _meta_waiters = max(0, _meta_waiters - 1)
            if _meta_waiters == 0:
                _meta_waiting.clear()


def _get_cached_answer(q_name: str, now: Optional[float] = None) -> Optional[Dict[str, Any]]:
    entry = _answer_cache.get(q_name)
    if not entry:
        return None
    ts = now if now is not None else time.monotonic()
    val, stored_at = entry
    if ts - stored_at > ANSWER_CACHE_TTL_SEC:
        _answer_cache.pop(q_name, None)
        return None
    return val


def _set_cached_answer(q_name: str, val: Dict[str, Any], now: Optional[float] = None) -> None:
    ts = now if now is not None else time.monotonic()
    _answer_cache[q_name] = (val, ts)


def _default_answer_for_question(q_name: str, q_spec: Any) -> Dict[str, Any]:
    choices: Dict[str, Any] = {}
    if isinstance(q_spec, dict):
        raw_choices = q_spec.get("choices") or {}
        if isinstance(raw_choices, dict):
            choices = raw_choices
    preferred = DEFAULT_QUESTION_CHOICES.get(q_name)
    if preferred and (not choices or preferred in choices):
        best = preferred
    elif choices:
        best = str(next(iter(choices.keys())))
    else:
        best = "none"
    return {
        "best_choice": best,
        "confidence": 0.0,
        "probabilities": {best: 1.0} if best else {},
    }


# --- Request Schemas ---
class DecisionsRequest(BaseModel):
    model: str = "local-d1-omni-600m"
    input: List[Dict[str, Any]]
    questions: Dict[str, Any]
    fast_mode: bool = False


class LocalMetaRequest(BaseModel):
    image_b64: str
    model_id: str = DEFAULT_META_MODEL_ID
    long_term_goal: str = ""
    short_term_goal: str = ""
    survival_summary: str = ""
    top_right_hud: str = ""
    scene_hint: str = ""
    max_tokens: int = 240


class VLMMenuNavRequest(BaseModel):
    image_b64: str
    goal: str = ""
    model_id: str = DEFAULT_META_MODEL_ID


class System2ThinkRequest(BaseModel):
    long_term_goal: str = ""
    short_term_goal: str = ""
    recent_steps: List[str] = []
    current_state: str = ""
    stuck_score: float = 0.0
    model_id: str = DEFAULT_META_MODEL_ID


def _extract_answer_dict(raw_ans: Any) -> Dict[str, Any]:
    if isinstance(raw_ans, dict):
        probs = raw_ans.get("probabilities") or raw_ans.get("probs") or {}
        best = raw_ans.get("best_choice") or raw_ans.get("choice") or ""
        conf = raw_ans.get("confidence", 0.0)
    else:
        probs = getattr(raw_ans, "probabilities", None) or getattr(raw_ans, "probs", None) or {}
        best = getattr(raw_ans, "best_choice", None) or getattr(raw_ans, "choice", None) or ""
        conf = getattr(raw_ans, "confidence", 0.0)

    clean_probs: Dict[str, float] = {}
    if isinstance(probs, dict):
        for k, v in probs.items():
            try:
                clean_probs[str(k)] = float(v)
            except Exception:
                pass
    if not best and clean_probs:
        best = max(clean_probs.items(), key=lambda kv: kv[1])[0]
    try:
        conf_f = float(conf)
    except Exception:
        conf_f = clean_probs.get(str(best), 0.0) if clean_probs else 0.0
    if conf_f == 0.0 and clean_probs and str(best) in clean_probs:
        conf_f = clean_probs[str(best)]
    return {
        "best_choice": str(best),
        "confidence": conf_f,
        "probabilities": clean_probs,
    }


def _load_model() -> None:
    global _model, _processor, _loaded_model_id, _warmup_ms
    print(f"[local_d1] Loading MLX model: {MODEL_ID} ...", flush=True)
    t0 = time.perf_counter()
    _model, _processor = load(MODEL_ID)
    _loaded_model_id = MODEL_ID
    dummy = Image.new("RGB", (256, 256), (30, 30, 36))
    try:
        decision_predict(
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
    except Exception as exc:
        print(f"[local_d1] Warmup note: {exc}", flush=True)
    _warmup_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[local_d1] Model ready in {_warmup_ms:.0f} ms ({_loaded_model_id})", flush=True)


@app.on_event("startup")
def on_startup():
    _load_model()


@app.get("/health")
def health():
    ready = _model is not None
    return {
        "status": "ok" if ready else "loading",
        "model": _loaded_model_id or MODEL_ID,
        "ready": ready,
        "warmup_ms": round(_warmup_ms, 1),
        "total_calls": _total_calls,
        "avg_latency_ms": round(_avg_latency_ms, 1),
        "meta_model": _loaded_meta_model_id or DEFAULT_META_MODEL_ID,
        "meta_total_calls": _meta_total_calls,
        "meta_avg_latency_ms": round(_meta_avg_latency_ms, 1),
    }


@app.post("/v1/decisions")
def decide(req: DecisionsRequest):
    global _total_calls, _avg_latency_ms
    if _model is None or _processor is None:
        raise HTTPException(status_code=503, detail="Local d1 model still loading")

    t0 = time.perf_counter()
    text_parts: List[str] = []
    images: List[Image.Image] = []

    for item in req.input:
        if not isinstance(item, dict):
            continue
        itype = item.get("type", "")
        if itype == "text":
            txt = str(item.get("text") or "").strip()
            if txt:
                text_parts.append(txt)
        elif itype in ("image", "input_image"):
            b64 = str(item.get("data") or item.get("image_b64") or item.get("image_url") or "")
            if b64.startswith("data:") and "," in b64:
                b64 = b64.split(",", 1)[1]
            if b64:
                try:
                    raw = base64.b64decode(b64)
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    if max(img.size) > 448:
                        img.thumbnail((448, 448), Image.Resampling.BILINEAR)
                    images.append(img)
                except Exception:
                    pass

    state_text = "\n".join(text_parts) if text_parts else None
    max_state = 420 if req.fast_mode else 760
    if state_text and len(state_text) > max_state:
        state_text = state_text[:max_state]

    all_questions = req.questions or {}
    all_compact: Dict[str, Dict[str, Any]] = {}
    for qk, qv in all_questions.items():
        if not isinstance(qv, dict):
            continue
        qcopy = dict(qv)
        if isinstance(qcopy.get("instructions"), str) and len(qcopy["instructions"]) > 32:
            qcopy["instructions"] = qcopy["instructions"][:32]
        if isinstance(qcopy.get("criteria"), dict):
            qcopy["criteria"] = {
                ck: (cv[:20] if isinstance(cv, str) and len(cv) > 20 else cv)
                for ck, cv in qcopy["criteria"].items()
            }
        all_compact[qk] = qcopy

    # Ultra-fast <50-90ms scheduler: 3x text-only reflex ticks + 1x visual grounding tick
    global _rotate_cursor, _tick_index
    now_mono = time.monotonic()
    use_images = images if images else None
    if len(all_compact) > 2:
        is_vision_tick = (_tick_index % 4 == 3) and bool(images)
        _tick_index += 1
        ordered_keys = (
            [k for k in REFLEX_CONTROL_ORDER if k in all_compact]
            + [k for k in COGNITION_ORDER if k in all_compact and k not in REFLEX_CONTROL_ORDER]
            + [k for k in all_compact.keys() if k not in REFLEX_CONTROL_ORDER and k not in COGNITION_ORDER]
        )
        if is_vision_tick:
            vis_pool = [k for k in COGNITION_ORDER if k in all_compact] or ordered_keys
            chosen = vis_pool[(_tick_index // 4) % len(vis_pool)]
            batch_questions = {chosen: all_compact[chosen]}
            use_images = images
        else:
            uncached = [k for k in ordered_keys if _get_cached_answer(k, now=now_mono) is None]
            if uncached:
                chosen = uncached[0]
            else:
                chosen = ordered_keys[_rotate_cursor % len(ordered_keys)]
                _rotate_cursor = (_rotate_cursor + 1) % len(ordered_keys)
            batch_questions = {chosen: all_compact[chosen]}
            use_images = None
    else:
        batch_questions = all_compact

    global _lock_holder, _lock_since, _decisions_skipped_busy
    # Fair lock yield: if /v1/local_meta, /v1/vlm_menu_nav, or /v1/system2_think is running or waiting,
    # gracefully return cached/default answers (HTTP 200) instead of throwing HTTP 503 errors!
    if _meta_waiting.is_set() or not _lock.acquire(timeout=0.05):
        _decisions_skipped_busy += 1
        now_mono = time.monotonic()
        fallback_answers: Dict[str, Any] = {}
        for q_name in all_compact:
            cached = _get_cached_answer(q_name, now_mono)
            if cached is not None:
                fallback_answers[q_name] = cached
            else:
                fallback_answers[q_name] = {
                    "choice": "none",
                    "confidence": 0.45,
                }
        return {
            "answers": fallback_answers,
            "latency_ms": 0.2,
            "skipped": True,
            "busy_by": _lock_holder or "local_vlm",
            "model_id": _loaded_model_id or MODEL_ID,
            "turbo_mode": bool(req.turbo_mode),
        }

    _lock_holder = "s1_decisions"
    _lock_since = time.monotonic()
    try:
        raw_out = decision_predict(
            _model,
            _processor,
            state=state_text,
            questions=batch_questions,
            images=use_images,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local d1 inference error: {exc}")
    finally:
        _lock_holder = ""
        _lock_since = 0.0
        _lock.release()

    now_mono = time.monotonic()
    answers: Dict[str, Any] = {}
    raw_answers = raw_out.get("answers", raw_out) if isinstance(raw_out, dict) else getattr(raw_out, "answers", raw_out)
    if isinstance(raw_answers, dict):
        for q_name, q_ans in raw_answers.items():
            parsed_ans = _extract_answer_dict(q_ans)
            answers[q_name] = parsed_ans
            _set_cached_answer(q_name, parsed_ans, now=now_mono)

    # Fill any skipped questions from short-TTL cache or safe default
    for q_name, q_spec in all_questions.items():
        if q_name not in answers:
            cached = _get_cached_answer(q_name, now=now_mono)
            answers[q_name] = cached if cached is not None else _default_answer_for_question(q_name, q_spec)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _total_calls += 1
    _avg_latency_ms = elapsed_ms if _total_calls == 1 else (_avg_latency_ms * 0.9 + elapsed_ms * 0.1)

    return {
        "model": _loaded_model_id or req.model,
        "answers": answers,
        "latency_ms": round(elapsed_ms, 1),
    }


def _hf_hub_cache_dir() -> Path:
    custom = os.environ.get("HF_HUB_CACHE", "").strip()
    if custom:
        return Path(custom)
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _scan_cached_vlm_models() -> List[str]:
    cache_dir = _hf_hub_cache_dir()
    found: set[str] = {DEFAULT_META_MODEL_ID}
    if cache_dir.is_dir():
        for entry in cache_dir.iterdir():
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            parts = entry.name.split("--")
            if len(parts) < 3:
                continue
            repo_id = "/".join(parts[1:]).replace("--", "/")
            lower = repo_id.lower()
            if any(kw in lower for kw in VLM_NAME_KEYWORDS):
                found.add(repo_id)
    return sorted(found, key=lambda s: (0 if s == DEFAULT_META_MODEL_ID else 1, s.lower()))


def _ensure_meta_model_locked(model_id: str) -> None:
    global _meta_model, _meta_processor, _meta_config, _loaded_meta_model_id, _meta_load_error
    if _meta_model is not None and _meta_processor is not None and _loaded_meta_model_id == model_id:
        return
    try:
        print(f"[local_d1] Loading local VLM meta model: {model_id} ...", flush=True)
        _meta_model = None
        _meta_processor = None
        _meta_config = None
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        t0 = time.perf_counter()
        _meta_model, _meta_processor = load(model_id)
        _meta_config = load_config(model_id)
        _loaded_meta_model_id = model_id
        _meta_load_error = ""
        print(f"[local_d1] Local VLM ready in {(time.perf_counter() - t0) * 1000.0:.0f} ms ({model_id})", flush=True)
    except Exception as exc:
        _meta_load_error = str(exc)
        raise HTTPException(status_code=500, detail=f"Failed to load local VLM {model_id}: {exc}")


def _build_local_meta_prompt(req: LocalMetaRequest) -> str:
    ctx_lines: List[str] = []
    if req.long_term_goal.strip():
        ctx_lines.append(f"- 長期目標: {req.long_term_goal.strip()}")
    if req.short_term_goal.strip():
        ctx_lines.append(f"- 短期目標: {req.short_term_goal.strip()}")
    if req.survival_summary.strip():
        ctx_lines.append(f"- 生存/環境狀態: {req.survival_summary.strip()}")
    if req.top_right_hud.strip():
        ctx_lines.append(f"- 右上HUD: {req.top_right_hud.strip()}")
    if req.scene_hint.strip():
        ctx_lines.append(f"- 場景線索: {req.scene_hint.strip()}")
    context_block = "\n".join(ctx_lines) if ctx_lines else "- (無額外文字狀態)"

    return (
        "你是 PS5 GTA 6 遊戲 AI 戰術大腦。請根據這張 4 合 1 戰術畫面（上=主畫面、左下=小地圖、中下=右上HUD、右下=前幾秒畫面）與下方狀態，只輸出嚴格合法的 JSON 物件（不要任何額外說明或 markdown 標記）。\n"
        "GTA 6 PS5 正確按鍵：步行 左搖桿L移動 / 右搖桿R轉視角 / L3跑步衝刺 / ✕跳躍爬牆爬梯 / ○蹲下 / △萬能互動與上下車；"
        "【嚴格安全禁令】步行狀態絕對不可建議按 L2 或 R2 來移動、左移、右移或轉視角（步行按 L2 是瞄準武器、按 R2 是開槍揮拳！）；"
        "開車 R2油門 / L2煞車倒車 / ✕手煞車 / R1車窗開槍 / 長按○低頭躲子彈；"
        "戰鬥 R1找掩體 / L2瞄準 / R2開槍 / 長按L1+按□吃藥丸補血；地圖 Touchpad 開大地圖 + ✕設導航點。\n"
        "車輛優先規則：\n"
        "1. 若玩家正在步行且畫面附近有停放或可搭乘的汽車／卡車／休旅車／機車，請明確輸出 microGoal = \"靠近車輛按△上車\"，且 handlingAdvice 建議用左搖桿 L 靠近車門後按 △ 上車。\n"
        "2. 若玩家已經在車內（看得到方向盤、車尾或駕駛視角），必須明確輸出 activity = \"driving\"、targetBranch = \"driving\"、microGoal = \"按R2油門沿導航線加速行駛\"。\n"
        "良好導航習慣：有設導航點時，小地圖上的綠色／青綠色路線就是目標方向，無論步行或開車都優先往綠色導航線方向前進；若 GPS=NONE（無導航線），優先建議按 Touchpad 開地圖設導航點再出發。\n"
        f"當前狀態：\n{context_block}\n\n"
        "必須包含以下 7 個鍵：\n"
        '- "observation": 1-2句繁體中文畫面觀察（環境、人物、車輛、威脅或HUD狀態）\n'
        '- "activity": 只能選一個: "roaming", "driving", "objective", "fleeing", "hiding", "need_disguise_swap", "combat", "menu", "cutscene"\n'
        '- "microGoal": 1句簡短可執行的繁體中文微目標（給 10Hz 本地控制器執行；步行近車填「靠近車輛按△上車」，車內填「按R2油門沿導航線加速行駛」）\n'
        '- "handlingAdvice": 1句具體 GTA 6 PS5 操作建議（步行僅用左搖桿L移動、右搖桿R轉視角、L3衝刺、✕翻越、△上車；禁按L2/R2）\n'
        '- "targetBranch": 只能選一個: "onFootCV", "driving", "combat", "menuOCR", "qteReflex", "navigation"\n'
        '- "system2Status": 只能選一個: "progressing", "stuck", "completed"\n'
        '- "goalProgressPct": 0 到 100 的整數，估計目前短期目標完成百分比\n'
        "僅輸出 JSON："
    )


def _extract_json_dict(raw_text: str) -> Optional[Dict[str, Any]]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        candidate = json.loads(cleaned)
        if isinstance(candidate, dict):
            return candidate
    except Exception:
        pass

    brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if brace_match:
        try:
            candidate = json.loads(brace_match.group(0))
            if isinstance(candidate, dict):
                return candidate
        except Exception:
            pass

    start_idx = cleaned.find("{")
    if start_idx != -1:
        snippet = cleaned[start_idx:]
        for suffix in ("}", '"}', '"]}', '"]}}'):
            try:
                candidate = json.loads(snippet + suffix)
                if isinstance(candidate, dict):
                    return candidate
            except Exception:
                pass
        salvaged: Dict[str, Any] = {}
        for m in re.finditer(r'"([A-Za-z0-9_]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', snippet):
            salvaged[m.group(1)] = m.group(2).replace('\\"', '"').replace("\\n", " ").strip()
        for m in re.finditer(r'"([A-Za-z0-9_]+)"\s*:\s*(-?\d+(?:\.\d+)?)', snippet):
            if m.group(1) not in salvaged:
                num_str = m.group(2)
                salvaged[m.group(1)] = float(num_str) if "." in num_str else int(num_str)
        arr_match = re.search(r'"next_steps"\s*:\s*\[([^\]]*)', snippet)
        if arr_match:
            items = re.findall(r'"((?:[^"\\]|\\.)*)"', arr_match.group(1))
            if items:
                salvaged["next_steps"] = [it.strip() for it in items if it.strip()]
        if salvaged:
            return salvaged

    return None


_TRIGGER_BTN_RE = re.compile(r"(?<![A-Za-z0-9])[lLrRＬＲ][2２](?![0-9])")


def _sanitize_on_foot_trigger_text(text: str, activity: str, *, is_micro_goal: bool = False) -> str:
    """Catch any L2/R2 hallucination on foot (L2 aims weapon, R2 shoots/punches) and rewrite to safe stick advice."""
    if not text or not _TRIGGER_BTN_RE.search(text):
        return text

    camera_keywords = ("視角", "轉向", "觀察", "環顧", "轉頭", "鏡頭")
    move_keywords = ("移動", "左移", "右移", "前進", "後退", "左轉", "右轉", "步行", "走路", "跑", "靠近")

    # Even outside peaceful roaming, never use L2/R2 to rotate camera when not driving
    if activity != "driving" and any(k in text for k in camera_keywords):
        if is_micro_goal:
            return "推右搖桿R轉動視角並用左搖桿L沿導航前進"
        return "推右搖桿 R 轉動視角觀察周圍，再用左搖桿 L 沿導航方向前進。"

    if activity not in ("driving", "combat", "fleeing"):
        if any(k in text for k in move_keywords):
            if is_micro_goal:
                return "用左搖桿L沿導航方向移動並微調右搖桿R視角"
            return "步行請用左搖桿 L 控制移動方向、右搖桿 R 調整視角（勿誤觸板機鍵瞄準或開槍）。"
        if is_micro_goal:
            return "用左搖桿L沿導航方向移動"
        return "步行狀態請改用左搖桿 L 移動、右搖桿 R 轉動視角，並依小地圖導航前進。"

    return text


def _parse_local_meta_json(raw_text: str) -> Dict[str, str]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text.strip(), flags=re.DOTALL).strip()
    parsed = _extract_json_dict(raw_text)

    if parsed is None:
        fallback_obs = cleaned[:400] if cleaned else "無法解析模型輸出"
        return {
            "observation": fallback_obs,
            "activity": "roaming",
            "microGoal": "",
            "handlingAdvice": "",
            "targetBranch": "onFootCV",
            "system2Status": "progressing",
            "goalProgressPct": "0",
        }

    observation = str(parsed.get("observation") or "").strip() or cleaned[:400]
    activity = str(parsed.get("activity") or "").strip()
    if activity not in VALID_ACTIVITIES:
        activity = "roaming"
    micro_goal = str(parsed.get("microGoal") or parsed.get("micro_goal") or "").strip()
    handling_advice = str(parsed.get("handlingAdvice") or parsed.get("handling_advice") or "").strip()

    # Safety post-filter: never suggest pressing L2 (aim) or R2 (shoot/punch) while peacefully on foot!
    micro_goal = _sanitize_on_foot_trigger_text(micro_goal, activity, is_micro_goal=True)
    handling_advice = _sanitize_on_foot_trigger_text(handling_advice, activity, is_micro_goal=False)

    target_branch = str(parsed.get("targetBranch") or parsed.get("target_branch") or "").strip()
    if target_branch not in VALID_TARGET_BRANCHES:
        target_branch = "driving" if activity == "driving" else ("combat" if activity == "combat" else ("menuOCR" if activity == "menu" else "onFootCV"))
    elif activity == "driving" and target_branch not in ("driving", "combat"):
        target_branch = "driving"

    s2_status = str(parsed.get("system2Status") or parsed.get("system2_status") or "progressing").strip().lower()
    if s2_status not in ("progressing", "stuck", "completed"):
        s2_status = "progressing"
    try:
        raw_pct = int(float(parsed.get("goalProgressPct") or parsed.get("goal_progress_pct") or 0))
    except Exception:
        raw_pct = 0
    goal_pct = str(max(0, min(100, raw_pct)))

    return {
        "observation": observation,
        "activity": activity,
        "microGoal": micro_goal,
        "handlingAdvice": handling_advice,
        "targetBranch": target_branch,
        "system2Status": s2_status,
        "goalProgressPct": goal_pct,
    }


@app.get("/v1/local_vlm/models")
def list_local_vlm_models():
    return {
        "models": _scan_cached_vlm_models(),
        "loaded_meta_model": _loaded_meta_model_id,
        "meta_load_error": _meta_load_error,
    }


@app.post("/v1/local_meta")
def local_meta(req: LocalMetaRequest):
    global _meta_total_calls, _meta_avg_latency_ms, _meta_cache_hits
    if not req.image_b64:
        raise HTTPException(status_code=400, detail="image_b64 is required")

    try:
        b64_data = req.image_b64
        if b64_data.startswith("data:") and "," in b64_data:
            b64_data = b64_data.split(",", 1)[1]
        raw_bytes = base64.b64decode(b64_data)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if max(img.size) > 512:
            img.thumbnail((512, 512), Image.Resampling.BILINEAR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}")

    model_id = (req.model_id or DEFAULT_META_MODEL_ID).strip() or DEFAULT_META_MODEL_ID
    cache_key = f"{model_id}|{_image_tiny_hash(img)}|{req.short_term_goal[:40]}|{req.scene_hint}"
    now_m = time.monotonic()
    cached_entry = _meta_frame_cache.get(cache_key)
    if cached_entry and (now_m - cached_entry[1]) <= META_FRAME_CACHE_TTL_SEC:
        _meta_cache_hits += 1
        resp_copy = dict(cached_entry[0])
        resp_copy["latency_ms"] = 0.4
        resp_copy["cache_hit"] = True
        return resp_copy
    prompt_text = _build_local_meta_prompt(req)

    acquired = _acquire_meta_lock(timeout=4.0)
    if not acquired:
        return {
            "observation": "",
            "activity": "",
            "microGoal": "",
            "handlingAdvice": "",
            "targetBranch": "",
            "skipped": True,
            "latency_ms": 0.0,
            "model_id": model_id,
        }

    global _lock_holder, _lock_since
    _lock_holder = "s2_local_meta"
    _lock_since = time.monotonic()
    t0 = time.perf_counter()
    try:
        _ensure_meta_model_locked(model_id)
        formatted_prompt = apply_chat_template(
            _meta_processor,
            _meta_config,
            prompt_text,
            num_images=1,
        )
        result = generate(
            _meta_model,
            _meta_processor,
            formatted_prompt,
            image=[img],
            max_tokens=max(64, min(384, int(req.max_tokens or 240))),
            temperature=0.1,
            verbose=False,
        )
        raw_text = result.text if hasattr(result, "text") else str(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local VLM inference failed: {exc}")
    finally:
        _lock_holder = ""
        _lock_since = 0.0
        _lock.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _meta_total_calls += 1
    _meta_avg_latency_ms = elapsed_ms if _meta_total_calls == 1 else (_meta_avg_latency_ms * 0.85 + elapsed_ms * 0.15)
    parsed = _parse_local_meta_json(raw_text)
    resp_payload = {
        "observation": parsed["observation"],
        "activity": parsed["activity"],
        "microGoal": parsed["microGoal"],
        "handlingAdvice": parsed["handlingAdvice"],
        "targetBranch": parsed["targetBranch"],
        "system2Status": parsed.get("system2Status", "progressing"),
        "goalProgressPct": parsed.get("goalProgressPct", "0"),
        "raw_text": raw_text,
        "latency_ms": round(elapsed_ms, 1),
        "model_id": model_id,
    }
    if len(_meta_frame_cache) > 24:
        _meta_frame_cache.clear()
    _meta_frame_cache[cache_key] = (resp_payload, time.monotonic())
    return resp_payload


def _build_vlm_menu_nav_prompt(goal: str) -> str:
    goal_text = goal.strip() or "返回遊戲或繼續遊玩 (Resume gameplay / enter game)"
    return (
        "你是 PS5 與 GTA 6 繁體中文選單視覺導航 AI。請仔細觀察畫面（可能是 PS5 主畫面、PS5 控制中心疊層、遊戲標題畫面、暫停選單/地圖/設定、確認對話框、或已經在遊戲遊玩畫面），只輸出嚴格合法的 JSON 物件（不要任何額外文字或 markdown）。\n"
        f"使用者目標：{goal_text}\n"
        "PS5 選單按鍵規則：dpad_up/dpad_down/dpad_left/dpad_right 移動游標、cross (✕) 確認、circle (○) 返回/關閉選單或關閉 PS5 控制中心疊層、options 切換暫停選單、wait 等待讀取或已在遊戲中。\n"
        "特別規則：若看到 PS5 系統控制中心疊層（底部黑底圖示列、左下最新影像片段卡片），請直接輸出 screen_type=\"ps5_overlay\", action=\"circle\" 立刻關閉疊層回到遊戲！\n"
        "安全守則：絕對不可確認任何購買、商店 (Store/Purchase/Checkout)、刪除 (Delete/Uninstall) 選項，遇到時請輸出 circle。\n\n"
        "必須包含以下 4 個鍵：\n"
        '- "screen_type": 只能選一個: "gameplay", "ps5_home", "ps5_overlay", "game_title", "pause_menu", "dialog"\n'
        '- "highlighted": 畫面上目前反白/選取的選項文字（若在遊戲中則填 ""）\n'
        '- "action": 只能選一個: "cross", "circle", "dpad_up", "dpad_down", "dpad_left", "dpad_right", "options", "wait"\n'
        '- "reason": 1句簡短繁體中文理由\n'
        "僅輸出 JSON："
    )


def _parse_vlm_menu_nav_json(raw_text: str) -> Dict[str, str]:
    parsed = _extract_json_dict(raw_text)
    if parsed is None:
        return {
            "screen_type": "pause_menu",
            "highlighted": "",
            "action": "wait",
            "reason": "無法解析選單 VLM 輸出，先等待觀察",
        }

    screen_type = str(parsed.get("screen_type") or "").strip().lower()
    if screen_type not in VALID_MENU_SCREEN_TYPES:
        screen_type = "pause_menu"

    highlighted = str(parsed.get("highlighted") or "").strip()

    action = str(parsed.get("action") or "").strip().lower()
    if action not in VALID_MENU_ACTIONS:
        action = "wait"

    reason = str(parsed.get("reason") or "").strip() or "依據視覺選單狀態決定下一步"

    # Hard safety guard: NEVER allow Store / Purchase / Checkout / Delete confirmation
    safety_haystack = f"{screen_type} {highlighted}".lower()
    if any(kw in safety_haystack for kw in MENU_SAFETY_BLOCK_KEYWORDS):
        action = "circle"
        reason = f"[SAFETY_GUARD] 偵測到商店/購買/刪除選項 ({highlighted or screen_type})，強制按 ○ 返回"

    # Fast recovery for PS5 Control Center overlay: tap Circle to dismiss and return to game!
    if screen_type == "ps5_overlay" and action == "wait":
        action = "circle"
        reason = "偵測 PS5 控制中心疊層，按 ○ 關閉疊層返回遊戲"

    return {
        "screen_type": screen_type,
        "highlighted": highlighted,
        "action": action,
        "reason": reason,
    }


@app.post("/v1/vlm_menu_nav")
def vlm_menu_nav(req: VLMMenuNavRequest):
    if not req.image_b64:
        raise HTTPException(status_code=400, detail="image_b64 is required")

    try:
        b64_data = req.image_b64
        if b64_data.startswith("data:") and "," in b64_data:
            b64_data = b64_data.split(",", 1)[1]
        raw_bytes = base64.b64decode(b64_data)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if max(img.size) > 640:
            img.thumbnail((640, 640), Image.Resampling.BILINEAR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}")

    model_id = (req.model_id or DEFAULT_META_MODEL_ID).strip() or DEFAULT_META_MODEL_ID
    prompt_text = _build_vlm_menu_nav_prompt(req.goal)

    acquired = _acquire_meta_lock(timeout=6.0)
    if not acquired:
        raise HTTPException(status_code=503, detail="Local MLX Metal GPU busy; skipping menu nav")

    t0 = time.perf_counter()
    try:
        _ensure_meta_model_locked(model_id)
        formatted_prompt = apply_chat_template(
            _meta_processor,
            _meta_config,
            prompt_text,
            num_images=1,
        )
        result = generate(
            _meta_model,
            _meta_processor,
            formatted_prompt,
            image=[img],
            max_tokens=140,
            temperature=0.1,
            verbose=False,
        )
        raw_text = result.text if hasattr(result, "text") else str(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local VLM menu nav failed: {exc}")
    finally:
        _lock.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed = _parse_vlm_menu_nav_json(raw_text)
    return {
        "screen_type": parsed["screen_type"],
        "highlighted": parsed["highlighted"],
        "action": parsed["action"],
        "reason": parsed["reason"],
        "latency_ms": round(elapsed_ms, 1),
    }


SYS2_OBSTACLE_KEYWORDS = (
    "牆",
    "圍牆",
    "圍欄",
    "柵欄",
    "欄杆",
    "停車場",
    "障礙",
    "轉角",
    "角落",
    "卡住",
    "阻擋",
    "wall",
    "fence",
    "parking",
    "barrier",
    "corner",
    "blocked",
    "stuck",
)

SYS2_VEHICLE_KEYWORDS = (
    "car",
    "truck",
    "bus",
    "motorcycle",
    "vehicle",
    "汽車",
    "車輛",
    "卡車",
    "貨車",
    "休旅車",
    "轎車",
    "機車",
    "停放",
    "停車場",
    "上車",
    "載具",
)

SYS2_DRIVING_MARKERS = (
    "branch=driving",
    "scene=driving",
    "cv=driving",
    "sit=driving",
    "車內",
    "駕駛中",
    "開車中",
    "方向盤",
    "in_vehicle",
)

SYS2_ONFOOT_MARKERS = (
    "branch=onfootcv",
    "scene=on_foot",
    "cv=on_foot",
    "步行",
)


def _analyze_system2_context(req: System2ThinkRequest) -> Dict[str, Any]:
    state_lower = (req.current_state or "").lower()
    recent = req.recent_steps[-5:] if req.recent_steps else []
    recent_lowers = [s.lower() for s in recent]
    latest_lower = recent_lowers[-1] if recent_lowers else ""

    explicit_on_foot = any(m in state_lower for m in SYS2_ONFOOT_MARKERS)
    is_driving = (
        not explicit_on_foot
        and (
            any(m in state_lower for m in SYS2_DRIVING_MARKERS)
            or any(m in latest_lower for m in SYS2_DRIVING_MARKERS)
        )
    )

    recent_vehicle_blob = " ".join([state_lower] + recent_lowers[-3:])
    near_vehicle = (not is_driving) and any(kw in recent_vehicle_blob for kw in SYS2_VEHICLE_KEYWORDS)

    obstacle_hits = sum(1 for s in recent_lowers if any(kw in s for kw in SYS2_OBSTACLE_KEYWORDS))
    state_has_obstacle = any(kw in state_lower for kw in SYS2_OBSTACLE_KEYWORDS)
    repeated_obstacle = obstacle_hits >= 2 or (state_has_obstacle and obstacle_hits >= 1)

    needs_intervention = (req.stuck_score >= 0.55) or repeated_obstacle
    return {
        "is_driving": is_driving,
        "near_vehicle": near_vehicle,
        "repeated_obstacle": repeated_obstacle,
        "obstacle_hits": obstacle_hits,
        "needs_intervention": needs_intervention,
    }


def _build_system2_think_prompt(req: System2ThinkRequest) -> str:
    steps_block = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(req.recent_steps[-8:])) if req.recent_steps else "  (無)"
    return (
        "你是 PS5 GTA 6 AI 的 System-2 純文字反思與進度評估器。請根據長期目標、短期目標、最近步驟、目前狀態與卡住分數，只輸出嚴格合法的 JSON 物件（不要任何額外說明或 markdown 標記）。\n"
        "【強制脫困與技能決策規則】\n"
        "- 當卡住分數 >= 0.55，或最近步驟反覆出現相同牆面／圍欄／停車場／角落時，絕不可只輸出泛用的 recommended_skill=\"follow\"，必須依情境選擇具體技能：\n"
        "  1. 步行且附近有停放車輛／停車場 -> recommended_skill=\"enter_vehicle\"，micro_goal=\"靠近車輛按△上車\"。\n"
        "  2. 在車內卡住或撞牆 -> recommended_skill=\"unstuck_reverse\"，micro_goal=\"按L2倒車並轉向脫離卡點\"。\n"
        "  3. 步行被牆面／圍欄／障礙物阻擋且附近無車 -> recommended_skill=\"evade\"，micro_goal=\"側向繞開牆面圍欄並重對導航線\"。\n"
        f"- 長期目標: {req.long_term_goal.strip() or '(未指定)'}\n"
        f"- 短期目標: {req.short_term_goal.strip() or '(未指定)'}\n"
        f"- 最近步驟:\n{steps_block}\n"
        f"- 目前狀態: {req.current_state.strip() or '(無)'}\n"
        f"- 卡住分數 (0.0=順暢 ~ 1.0=完全卡死): {req.stuck_score:.2f}\n\n"
        "必須包含以下 7 個鍵：\n"
        '- "status": 只能選一個: "progressing", "slow_progress", "stuck_loop", "blocked", "completed"\n'
        '- "goal_progress_pct": 整數 0 到 100\n'
        '- "distance_assessment": 1句繁體中文評估與目標的距離或進度變化（優先參照左下角小地圖目的地）\n'
        '- "stuck_diagnosis": 1句繁體中文診斷卡住原因或確認順暢\n'
        '- "micro_goal": 1句簡短可執行的繁體中文微目標\n'
        '- "recommended_skill": 只能選一個: "follow", "stop", "evade", "combat", "menu_nav", "unstuck_reverse", "enter_vehicle", "exit_vehicle"\n'
        '- "next_steps": 陣列（1-3個簡短繁體中文行動步驟）\n'
        "僅輸出 JSON："
    )


def _select_tactical_fallback_action(ctx: Dict[str, Any]) -> tuple[str, str, str, List[str]]:
    """Return (skill, micro_goal, stuck_diagnosis, next_steps) tailored to driving / near-car / on-foot-blocked."""
    if ctx["is_driving"]:
        return (
            "unstuck_reverse",
            "按L2倒車並左/右打方向盤脫離卡點",
            "車輛受阻停滯，需先按 L2 倒車並轉向脫離障礙物",
            ["長按 L2 倒車並轉動方向盤", "確認前方道路淨空後按 R2 沿導航前進"],
        )
    if ctx["near_vehicle"]:
        return (
            "enter_vehicle",
            "靠近車輛按△上車",
            "步行在停車場或障礙區反覆停滯，附近有可用車輛可直接上車脫困",
            ["推左搖桿靠近最近停放車輛", "靠近車門後按 △ 上車", "上車後按 R2 沿導航線駛離"],
        )
    return (
        "evade",
        "向側後方繞開牆面圍欄並重對導航線",
        "步行受牆面或圍欄反覆阻擋，需大角度轉向繞出空曠處",
        ["推左搖桿向側後方撤離牆面／圍欄", "推右搖桿轉向開闊道路並沿導航線前進"],
    )


def _parse_system2_think_json(raw_text: str, req: System2ThinkRequest) -> Dict[str, Any]:
    ctx = _analyze_system2_context(req)
    parsed = _extract_json_dict(raw_text)
    if parsed is None:
        if ctx["needs_intervention"]:
            sk, mg, diag, steps = _select_tactical_fallback_action(ctx)
            st = "stuck_loop" if (req.stuck_score >= 0.65 or ctx["repeated_obstacle"]) else "blocked"
            return {
                "status": st,
                "goal_progress_pct": 10,
                "distance_assessment": "偵測到反覆受阻或高卡住分數，立即切換脫困策略",
                "stuck_diagnosis": diag,
                "micro_goal": mg,
                "recommended_skill": sk,
                "next_steps": steps,
            }
        st = "slow_progress" if req.stuck_score >= 0.35 else "progressing"
        return {
            "status": st,
            "goal_progress_pct": 15,
            "distance_assessment": "無法完整解析推理輸出，維持保守評估",
            "stuck_diagnosis": "持續觀察進度",
            "micro_goal": req.short_term_goal.strip() or "沿導航方向穩定推進",
            "recommended_skill": "follow",
            "next_steps": ["先確認前方開闊路徑", "沿目標方向繼續前進"],
        }

    status = str(parsed.get("status") or "").strip().lower()
    if status not in VALID_SYS2_STATUS:
        status = "stuck_loop" if req.stuck_score >= 0.55 else ("slow_progress" if req.stuck_score >= 0.35 else "progressing")

    try:
        pct = max(0, min(100, int(round(float(parsed.get("goal_progress_pct", 0))))))
    except Exception:
        pct = 100 if status == "completed" else 20

    distance_assessment = str(parsed.get("distance_assessment") or "").strip() or "依據目前狀態評估目標進度"
    stuck_diagnosis = str(parsed.get("stuck_diagnosis") or "").strip() or (
        "偵測到停滯風險" if req.stuck_score >= 0.5 else "順暢推進中"
    )
    micro_goal = str(parsed.get("micro_goal") or "").strip() or req.short_term_goal.strip() or "朝目標前進"
    skill = str(parsed.get("recommended_skill") or "").strip().lower()
    if skill not in VALID_SYS2_SKILLS:
        skill = ""

    raw_steps = parsed.get("next_steps")
    next_steps: List[str] = []
    if isinstance(raw_steps, list):
        next_steps = [str(s).strip() for s in raw_steps if str(s).strip()][:4]

    # Deterministic tactical enforcement when stuck_score >= 0.55 or repeated wall/fence/parking lot
    if ctx["needs_intervention"]:
        if status in ("progressing", "slow_progress"):
            status = "stuck_loop" if (req.stuck_score >= 0.65 or ctx["repeated_obstacle"]) else "blocked"

        tactical_skill, tactical_mg, tactical_diag, tactical_steps = _select_tactical_fallback_action(ctx)

        # Override generic "follow"/"stop"/empty or wrong-mode "unstuck_reverse" while on foot
        needs_skill_override = (
            skill in ("", "follow", "stop")
            or (not ctx["is_driving"] and skill == "unstuck_reverse")
            or (ctx["is_driving"] and skill == "enter_vehicle")
        )
        if needs_skill_override:
            skill = tactical_skill
            generic_mg = (not micro_goal) or any(
                g in micro_goal for g in ("朝目標前進", "繼續前進", "沿導航方向穩定推進", "探索周圍", "觀察周圍")
            )
            if generic_mg or skill == "enter_vehicle":
                micro_goal = tactical_mg
            if not next_steps:
                next_steps = tactical_steps

        if any(g in stuck_diagnosis for g in ("順暢", "無卡住", "正常推進", "持續觀察")):
            stuck_diagnosis = tactical_diag
    elif not skill:
        skill = "follow"

    if not next_steps:
        next_steps = [micro_goal]

    return {
        "status": status,
        "goal_progress_pct": pct,
        "distance_assessment": distance_assessment,
        "stuck_diagnosis": stuck_diagnosis,
        "micro_goal": micro_goal,
        "recommended_skill": skill,
        "next_steps": next_steps,
    }


@app.post("/v1/system2_think")
def system2_think(req: System2ThinkRequest):
    model_id = (req.model_id or DEFAULT_META_MODEL_ID).strip() or DEFAULT_META_MODEL_ID
    prompt_text = _build_system2_think_prompt(req)

    acquired = _acquire_meta_lock(timeout=6.0)
    if not acquired:
        raise HTTPException(status_code=503, detail="Local MLX Metal GPU busy; skipping system2_think")

    t0 = time.perf_counter()
    raw_text = ""
    try:
        _ensure_meta_model_locked(model_id)
        try:
            formatted_prompt = apply_chat_template(
                _meta_processor,
                _meta_config,
                prompt_text,
                num_images=0,
            )
            result = generate(
                _meta_model,
                _meta_processor,
                formatted_prompt,
                image=None,
                max_tokens=220,
                temperature=0.2,
                verbose=False,
            )
            raw_text = result.text if hasattr(result, "text") else str(result)
        except Exception:
            # Fallback for VLM processors that require at least 1 image tensor
            blank = Image.new("RGB", (32, 32), (16, 16, 20))
            formatted_prompt = apply_chat_template(
                _meta_processor,
                _meta_config,
                prompt_text,
                num_images=1,
            )
            result = generate(
                _meta_model,
                _meta_processor,
                formatted_prompt,
                image=[blank],
                max_tokens=220,
                temperature=0.2,
                verbose=False,
            )
            raw_text = result.text if hasattr(result, "text") else str(result)
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[local_d1] system2_think model fallback ({exc})", flush=True)
        raw_text = ""
    finally:
        _lock.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed = _parse_system2_think_json(raw_text, req)
    return {
        "status": parsed["status"],
        "goal_progress_pct": parsed["goal_progress_pct"],
        "distance_assessment": parsed["distance_assessment"],
        "stuck_diagnosis": parsed["stuck_diagnosis"],
        "micro_goal": parsed["micro_goal"],
        "recommended_skill": parsed["recommended_skill"],
        "next_steps": parsed["next_steps"],
        "latency_ms": round(elapsed_ms, 1),
    }


class VerifyProofRequest(BaseModel):
    image_b64: str
    level: str = "L0a"
    mission_goal: str = ""
    pass_criteria: str = ""
    model_id: Optional[str] = None


@app.post("/v1/verify_proof")
def verify_proof(req: VerifyProofRequest):
    """Independent Visual Judge: inspects a 2x2 chronological strip (0%, 33%, 66%, 100%)
    extracted from a recorded proof MP4 and strictly judges whether the mission truly succeeded."""
    model_id = (req.model_id or DEFAULT_META_MODEL_ID).strip() or DEFAULT_META_MODEL_ID
    try:
        img_bytes = base64.b64decode(req.image_b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}")

    lvl = (req.level or "").strip().upper()
    if lvl in ("L0", "L0A", "L0B", "L5"):
        level_rule = (
            "本關屬於【純步行移動關卡】（不需要找車、不需要上車、不需要開車！）。\n"
            "唯一審核標準：對比左上(0%)→右上(33%)→左下(66%)→右下(100%)四格畫面，只要主角持續步行且背景／建築／地面有明顯位置變化（沒有全程原地卡死在牆角、也沒有進入暫停選單或死亡），就應判 passed=true。"
        )
    elif lvl in ("L1A",):
        level_rule = (
            "本關屬於【原地轉視角找車關卡】（不需要上車，只要鏡頭轉到看見汽車）。\n"
            "唯一審核標準：結尾(右下)畫面中必須清楚看得到至少一輛汽車／車輛出現在畫面中（特別是中央或前方的馬路／路旁）。若畫面完全沒有任何汽車，判 passed=false。"
        )
    elif lvl in ("L1", "L1B"):
        level_rule = (
            "本關屬於【步行靠近車輛關卡】（不需要上車，只要走到車旁）。\n"
            "唯一審核標準：對比開始(左上)與結尾(右下)，主角應已靠近一輛汽車／車輛（車身在結尾畫面明顯變大或位於主角身旁）。若結尾畫面沒有近距離車輛或全程原地不動，判 passed=false。"
        )
    elif lvl in ("L2", "L2A"):
        level_rule = (
            "本關屬於【上車進入駕駛座關卡】。\n"
            "判斷方法：對比左上(0%)→右上(33%)→左下(66%)→右下(100%)四格畫面（先認清左上 0% 站在車外操控的主角衣著，例如穿白色連帽衫／短褲的主角，不要把旁邊不同衣著的同行夥伴 NPC 或路人誤認為主角！）：\n"
            "- 符合以下任一種情況即代表主角已經成功坐進車內，請判 passed=true 且 protagonist_outside_car=false：\n"
            "  1. 結尾(右下)呈現【追尾跟拍視角】：一輛汽車的車尾／後車廂／尾燈正對鏡頭位於畫面下方中央，且主角不在車外。\n"
            "  2. 結尾(左下/右下)雖仍為【側面或斜角視角】（例如尚未發動引擎、車頂或頭上出現 R 點火圖示、或另一名不同衣著的同伴／路人正繞向副駕車門），但原本在 0% 站在車外的主角已經拉開車門並坐進車內駕駛座／敞篷車座艙內！\n"
            "- 反之，若原本在 0% 站在車外的主角本人到了結尾(右下)仍整個人站在車外的人行道／馬路／巴士旁邊（沒有坐進車內），請判 passed=false 且 protagonist_outside_car=true。"
        )
    elif lvl in ("L2B",):
        level_rule = (
            "本關屬於【車內坐穩不誤下車關卡】（車輛靜止不動是完全正常的，不需要開車前進！）。\n"
            "判斷方法：看 4 格畫面（特別是右下結尾）——\n"
            "- 只要畫面呈現【追尾跟拍一輛汽車車尾】的駕駛視角，且沒有看到主角下車站在車外地面上，就代表主角全程穩坐車內，請判 passed=true。\n"
            "- 只有在畫面中清楚看到主角整個人站在車外地面走路時，才判 passed=false。"
        )
    else:
        level_rule = (
            "本關屬於【實車駕駛前進關卡】。\n"
            "【最高優先否決條件】先檢查四格（特別是右下結尾）是否看得到主角站立或奔跑在車外地面／車門旁——只要看得到主角人形在車外（穿連帽衫／短褲站立或跑步），或汽車只是側停在旁而非正對鏡頭的追尾車尾視角，無條件判 passed=false，即使背景有移動也絕不可通過！\n"
            "判斷方法：同時檢查兩點——\n"
            "1. 結尾(右下)呈現【追尾跟拍一輛汽車車尾】的駕駛視角（看不到主角站在車外地面）。\n"
            "2. 對比左上(0%)→右上(33%)→左下(66%)→右下(100%)，道路／街燈／建築有明顯向前移動或轉向的位移變化（不是 4 格完全靜止不動）。\n"
            "兩點都符合請判 passed=true；若 4 格完全靜止不動或主角站在車外，判 passed=false。"
        )

    prompt_text = (
        "你是嚴格但公正的 GTA 6 PS5 AI 獨立視覺審核裁判。\n"
        "這張圖片是從實機錄影抽出來的 2×2 時間序列關鍵幀：左上=開始(0%)、右上=前段(33%)、左下=後段(66%)、右下=結尾(100%)。\n"
        f"關卡代號：{req.level}\n"
        f"任務目標：{req.mission_goal}\n"
        f"過關標準：{req.pass_criteria}\n\n"
        f"{level_rule}\n\n"
        "（注意：protagonist_outside_car 僅指「玩家操控的主角本人」是否仍在車外，若主角已坐進車內而車外只是其他衣著的同伴 NPC 或路人，請填 false。）\n"
        "請只輸出嚴格合法的 JSON 物件（不要 markdown 標記）：\n"
        '{"passed": true或false, "protagonist_outside_car": true或false, "confidence": 0.0到1.0, "observed_end_state": "1句繁中描述結尾(右下)畫面主角與環境真實狀態", "reason_zh": "1句繁中說明為何通過或駁回"}\n'
        "僅輸出 JSON："
    )

    acquired = _acquire_meta_lock(timeout=12.0)
    if not acquired:
        raise HTTPException(status_code=503, detail="Local MLX Metal GPU busy; retry verify_proof")

    t0 = time.perf_counter()
    raw_text = ""
    try:
        _ensure_meta_model_locked(model_id)
        formatted_prompt = apply_chat_template(
            _meta_processor,
            _meta_config,
            prompt_text,
            num_images=1,
        )
        result = generate(
            _meta_model,
            _meta_processor,
            formatted_prompt,
            image=[pil_img],
            max_tokens=220,
            temperature=0.1,
            verbose=False,
        )
        raw_text = result.text if hasattr(result, "text") else str(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"verify_proof failed: {exc}")
    finally:
        _lock.release()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    parsed = _extract_json_dict(raw_text) or {}
    passed = bool(parsed.get("passed", False))
    outside_raw = parsed.get("protagonist_outside_car", False)
    protagonist_outside = (
        outside_raw is True
        or (isinstance(outside_raw, str) and outside_raw.strip().lower() == "true")
    )
    vetoed_outside = False
    if lvl in ("L2", "L2A", "L2B", "L3", "L3A", "L3B", "L4") and protagonist_outside:
        if passed:
            vetoed_outside = True
        passed = False
    try:
        conf = float(parsed.get("confidence", 0.5))
    except Exception:
        conf = 0.5
    observed = str(parsed.get("observed_end_state", "") or "").strip() or raw_text.strip()[:120]
    reason = str(parsed.get("reason_zh", "") or "").strip() or ("視覺審核通過" if passed else "視覺審核未通過")
    if vetoed_outside:
        reason = f"[硬否決：主角仍在車外] {reason}"
    return {
        "passed": passed,
        "protagonist_outside_car": protagonist_outside,
        "confidence": round(max(0.0, min(1.0, conf)), 2),
        "observed_end_state": observed,
        "reason_zh": reason,
        "latency_ms": round(elapsed_ms, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
