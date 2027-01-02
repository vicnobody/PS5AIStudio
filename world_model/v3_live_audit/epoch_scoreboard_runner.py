#!/usr/bin/env python3
"""
PS5 AI Studio — 15-Minute Epoch Scoreboard Live Engine & High-DPI Process Chart Renderer.

First-Principles / Zero-Cheating Rules:
- Scores reflect ONLY real GTA VI progress from live :8766 /api/v3/status + /api/v3/fsm/status.
- Dead-wall spinning / stationary stalls NEVER earn points and actively accumulate T_dead(t).
- NEVER touches save slots (unless explicit --load-ai-slot 2..6 is requested; NEVER saves).
- Writes atomic 1 Hz live telemetry to world_model/v3_live_audit/epoch_scoreboard_live.json,
  appends finalized epochs to world_model/v3_live_audit/epoch_scoreboard_history.json,
  and renders high-DPI dark-mode charts to world_model/v3_live_audit/epoch_charts/.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
LIVE_JSON_PATH = SCRIPT_DIR / "epoch_scoreboard_live.json"
HISTORY_JSON_PATH = SCRIPT_DIR / "epoch_scoreboard_history.json"
CHARTS_DIR = SCRIPT_DIR / "epoch_charts"
BUNDLE_MANIFEST_PATH = PROJECT_ROOT / "config" / "fsm" / "fsm_bundle_manifest.json"

MISSION_SF_TOKENS = (
    "lock_and_approach",
    "qte_lockpick",
    "switch_seat",
    "k3_hotwire",
    "navigate_menu_atlas",
    "set_paynspray_waypoint",
    "steal_car",
    "sell_car_menu",
    "qte_mash",
)

SURVIVAL_SF_TOKENS = (
    "ego_stuck_rev",
    "bumper_unstuck",
    "evade_police",
    "swim_to_shore",
    "survival_recovery",
)

MISSION_MENU_TOKENS = (
    "set_paynspray_waypoint",
    "navigate_menu_atlas",
    "sell_car_menu",
    "mark_paynspray_map",
    "menu_atlas",
    "paynspray_waypoint",
)

VEHICLE_DRIVE_TAGS = (
    "opt_a_toggle_shield",
    "opt_a_driving_shield",
    "steal_getaway",
    "drive_to_paynspray",
    "corridor",
    "cruise",
)

CHECKLIST_STAGES = [
    ("find_car", "Find Car"),
    ("steal", "Steal"),
    ("ignite_seat", "Ignite/Seat"),
    ("gps", "GPS"),
    ("drive", "Drive"),
    ("enter_garage", "Enter Garage"),
    ("sell", "Sell"),
]

# #2577 Safe Water-Trap Auto-Reload Watchdog ("掉到水裡，記得逃脫，或是讀檔")
# Lets FSM swim_to_shore_sf escape water naturally first for 45.0s; only if STILL trapped
# at >= 45.0s pauses AI, triggers strictly read-only load_ai_slot(2) (NEVER saves, NEVER slot 1 or >= 7),
# verifies genuine dry land via status/OCR/frame before resuming AI, and logs water_reload_slot2.
WATER_TRAP_RELOAD_SEC = 45.0
WATER_TRAP_RELOAD_SLOT = 2
WATER_TRAP_RELOAD_MAX_PER_EPOCH = 2
WATER_TRAP_RELOAD_COOLDOWN_SEC = 60.0
WATER_TRAP_RELOAD_MIN_REMAINING_SEC = 45.0

WATER_SWIM_OCR_TOKENS = ("潛水", "潜水")
LOADING_SPLASH_OCR_TOKENS = (
    "提示：",
    "提示:",
    "載入故事",
    "载入故事",
    "載入中",
    "载入中",
    "正在載入",
    "正在载入",
    "loading",
    "story mode",
    "cal hampton",
)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return lo
    return max(lo, min(hi, val))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except Exception:
        return default


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _load_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def _http_json(
    url: str,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    timeout: float = 3.0,
) -> Tuple[int, Dict[str, Any]]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return resp.status, parsed if isinstance(parsed, dict) else {"data": parsed}
    except urllib.error.HTTPError as err:
        try:
            raw = err.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {"ok": False, "error": str(err)}
        except Exception:
            parsed = {"ok": False, "error": str(err)}
        return err.code, parsed
    except Exception as exc:
        return 0, {"ok": False, "error": str(exc)}


def _http_bytes(url: str, timeout: float = 1.2) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"Accept": "image/jpeg, */*"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, b""
    except Exception:
        return 0, b""


class MinimapOdometer:
    """100% traffic-immune AND 1★+ police-flash-immune physical odometer from bottom-left minimap [x:0.03..0.21, y:0.78..0.94].

    Uses zero-mean per-frame luminance L1 diff gated by spatial street-edge gradient correlation:
      - Uniform additive flash (L' = L + c): zero-mean L1 diff == 0.0.
      - Non-uniform alpha-blended red/blue 1★+ siren tint & translucent lightbar vignette:
        street-edge gradient correlation stays ~0.990..1.000 -> structural gate <= 0.125 -> diff < 0.4 (< 1.0 NO_DISP!).
      - Genuine vehicle/foot translation (>= 0.5px on 64x36 grid, even WITH 1★+ siren flash active):
        edge correlation drops < 0.85 -> structural gate == 1.0 -> full zero-mean L1 displacement reported!
    """

    ROI = (0.03, 0.78, 0.21, 0.94)  # (x0, y0, x1, y1)
    GRID_W = 64
    GRID_H = 36

    def __init__(self) -> None:
        self._prev_luma: Optional[List[float]] = None
        self._prev_grad: Optional[List[float]] = None
        self.last_diff: Optional[float] = None
        self.last_edge_corr: Optional[float] = None
        self.last_banner_event: Optional[str] = None
        self.last_banner_ts: float = 0.0
        self.last_jpeg_bytes: Optional[bytes] = None
        self.last_sample_ts: float = 0.0
        self.sample_count: int = 0

    def reset(self) -> None:
        self._prev_luma = None
        self._prev_grad = None
        self.last_banner_event = None
        self.last_banner_ts = 0.0
        self.last_jpeg_bytes = None

    @classmethod
    def detect_busted_wasted_banner(cls, img: Any) -> Optional[str]:
        """Zero-FP <0.5ms visual detector for GTA VI center-screen Busted (`落網`) / Wasted (`浪費`/`死亡`) banners.

        Calibrated on real E122 c06 `落網` (`corner=19.4, mBR=+70.5, mGR=+45.2, warm=0.000, bTxt=0.307`)
        against 115 diverse real GTA VI frames (day/night/water/shop/map/wanted -> 0/115 FP).
        """
        try:
            sw, sh = 160, 90
            rgb = img.convert("RGB").resize((sw, sh))
            data = rgb.tobytes()
        except Exception:
            return None

        n_px = sw * sh
        ch, cw = 14, 19
        cx0, cx1 = int(sw * 0.36), int(sw * 0.64)
        cy0, cy1 = int(sh * 0.41), int(sh * 0.60)
        fl0, fl1 = int(sw * 0.10), int(sw * 0.30)
        fr0, fr1 = int(sw * 0.70), int(sw * 0.90)
        top_h = int(sh * 0.28)

        corner_sum = 0.0
        corner_n = 0
        sum_br = 0.0
        sum_gr = 0.0
        warm_n = 0
        top_sum = 0.0
        top_n = 0
        flank_sum = 0.0
        flank_n = 0
        bright_txt_n = 0
        red_txt_n = 0
        center_n = 0

        for y in range(sh):
            row_off = y * sw * 3
            in_top_corner_y = y < ch
            in_bot_corner_y = y >= (sh - ch)
            in_top_band = y < top_h
            in_center_y = cy0 <= y < cy1
            for x in range(sw):
                i = row_off + x * 3
                r = data[i]
                g = data[i + 1]
                b = data[i + 2]
                lum = (r + g + b) / 3.0
                sum_br += (b - r)
                sum_gr += (g - r)
                if (r - b) > 12:
                    warm_n += 1
                if in_top_band:
                    top_sum += lum
                    top_n += 1
                if (in_top_corner_y or in_bot_corner_y) and (x < cw or x >= (sw - cw)):
                    corner_sum += lum
                    corner_n += 1
                if in_center_y:
                    if cx0 <= x < cx1:
                        center_n += 1
                        if lum >= 220.0 and b >= 225 and g >= 210:
                            bright_txt_n += 1
                        elif r >= 180 and (r - g) >= 75 and (r - b) >= 75:
                            red_txt_n += 1
                    elif (fl0 <= x < fl1) or (fr0 <= x < fr1):
                        flank_sum += lum
                        flank_n += 1

        if corner_n == 0 or center_n == 0 or top_n == 0 or flank_n == 0:
            return None
        corner_lum = corner_sum / corner_n
        mean_br = sum_br / n_px
        mean_gr = sum_gr / n_px
        warm_frac = warm_n / n_px
        top_lum = top_sum / top_n
        flank_lum = flank_sum / flank_n
        bright_text = bright_txt_n / center_n
        red_text = red_txt_n / center_n

        if (
            corner_lum <= 30.0
            and mean_br >= 24.0
            and mean_gr >= 14.0
            and warm_frac <= 0.04
            and bright_text >= 0.14
            and top_lum <= 75.0
            and flank_lum <= 105.0
        ):
            return "busted_banner"
        if (
            corner_lum <= 30.0
            and top_lum <= 75.0
            and flank_lum <= 105.0
            and red_text >= 0.10
        ):
            return "wasted_banner"
        return None

    @classmethod
    def _compute_grad_mag(cls, luma: List[float]) -> List[float]:
        w = cls.GRID_W
        h = cls.GRID_H
        grad: List[float] = []
        for y in range(h - 1):
            row = y * w
            next_row = (y + 1) * w
            for x in range(w - 1):
                c = luma[row + x]
                grad.append(abs(luma[row + x + 1] - c) + abs(luma[next_row + x] - c))
        return grad

    def feed_jpeg(self, jpeg_bytes: bytes, now_ts: Optional[float] = None) -> Optional[float]:
        if not jpeg_bytes:
            return None
        self.last_jpeg_bytes = jpeg_bytes
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(jpeg_bytes))
            w, h = img.size
            if w < 32 or h < 32:
                return None
            x0 = max(0, min(w - 2, int(round(w * self.ROI[0]))))
            y0 = max(0, min(h - 2, int(round(h * self.ROI[1]))))
            x1 = max(x0 + 2, min(w, int(round(w * self.ROI[2]))))
            y1 = max(y0 + 2, min(h, int(round(h * self.ROI[3]))))
            crop = img.crop((x0, y0, x1, y1)).convert("L").resize((self.GRID_W, self.GRID_H))
            raw_bytes = crop.tobytes()
            cur_luma = [float(v) for v in raw_bytes]
            banner_ev = self.detect_busted_wasted_banner(img)
        except Exception:
            return None

        ts_sample = now_ts if now_ts is not None else time.monotonic()
        self.last_banner_event = banner_ev
        if banner_ev is not None:
            self.last_banner_ts = ts_sample

        cur_grad = self._compute_grad_mag(cur_luma)
        self.sample_count += 1
        self.last_sample_ts = ts_sample
        if (
            self._prev_luma is None
            or self._prev_grad is None
            or len(self._prev_luma) != len(cur_luma)
            or len(self._prev_grad) != len(cur_grad)
        ):
            self._prev_luma = cur_luma
            self._prev_grad = cur_grad
            return None

        n_px = float(len(cur_luma))
        mean_cur = sum(cur_luma) / n_px
        mean_prv = sum(self._prev_luma) / n_px
        zm_abs = sum(abs((a - mean_cur) - (b - mean_prv)) for a, b in zip(cur_luma, self._prev_luma))
        zm_diff = zm_abs / n_px

        # Zero-mean Pearson correlation of spatial street-edge gradient magnitude
        n_g = float(len(cur_grad))
        mg_cur = sum(cur_grad) / n_g
        mg_prv = sum(self._prev_grad) / n_g
        cov = 0.0
        var_c = 0.0
        var_p = 0.0
        for ga, gb in zip(cur_grad, self._prev_grad):
            da = ga - mg_cur
            db = gb - mg_prv
            cov += da * db
            var_c += da * da
            var_p += db * db
        if var_c <= 1e-6 and var_p <= 1e-6:
            edge_corr = 1.0
        elif var_c <= 1e-6 or var_p <= 1e-6:
            edge_corr = 0.0
        else:
            edge_corr = _clamp(cov / math.sqrt(var_c * var_p), -1.0, 1.0)

        struct_gate = _clamp((1.0 - edge_corr - 0.020) / 0.080, 0.0, 1.0)
        diff = zm_diff * struct_gate

        self._prev_luma = cur_luma
        self._prev_grad = cur_grad
        self.last_edge_corr = round(edge_corr, 4) if math.isfinite(edge_corr) else 1.0
        self.last_diff = round(diff, 3) if math.isfinite(diff) else 0.0
        return self.last_diff

    def poll_url(self, frame_url: str, timeout: float = 1.2) -> Optional[float]:
        st, raw = _http_bytes(frame_url, timeout=timeout)
        if st != 200 or len(raw) < 256:
            return None
        return self.feed_jpeg(raw, now_ts=time.monotonic())


class HudCompassDistOcr:
    """Zero-overhead-on-:8766 Apple Vision ROI OCR for top-center HUD compass distance (`0.40 英里`, `154 英尺`).

    Compiles `v3_hud_dist_ocr.swift` once into `.cache/libv3_hud_dist_ocr.dylib` and calls
    `ps5_vision_ocr_roi` in-process via `ctypes` on the exact JPEG bytes already fetched every 2.0s
    by `MinimapOdometer` (~40-50ms GPU/ANE every 2s ONLY when in_vehicle && gpsDetected -> 0% :8766 overhead).
    """

    COMPASS_ROI = (0.18, 0.05, 0.85, 0.17)  # (x0, y0, x1, y1) covering full top compass sweep

    def __init__(self) -> None:
        self._lib: Any = None
        self._fn: Any = None
        self._ready: bool = False
        self._init_attempted: bool = False
        self.last_lines: List[str] = []
        self.last_ms: float = 0.0

    def _ensure_loaded(self) -> bool:
        if self._init_attempted:
            return self._ready
        self._init_attempted = True
        src_path = SCRIPT_DIR / "v3_hud_dist_ocr.swift"
        cache_dir = SCRIPT_DIR / ".cache"
        dylib_path = cache_dir / "libv3_hud_dist_ocr.dylib"
        if not src_path.exists():
            return False
        try:
            need_build = (not dylib_path.exists()) or (src_path.stat().st_mtime > dylib_path.stat().st_mtime)
            if need_build:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_dylib = cache_dir / f"libv3_hud_dist_ocr.{os.getpid()}.dylib"
                res = subprocess.run(
                    [
                        "swiftc",
                        "-O",
                        "-emit-library",
                        str(src_path),
                        "-o",
                        str(tmp_dylib),
                        "-framework", "Foundation",
                        "-framework", "CoreGraphics",
                        "-framework", "ImageIO",
                        "-framework", "Vision",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if res.returncode != 0 or not tmp_dylib.exists():
                    if tmp_dylib.exists():
                        tmp_dylib.unlink(missing_ok=True)
                    return False
                os.replace(tmp_dylib, dylib_path)
            lib = ctypes.CDLL(str(dylib_path))
            fn = lib.ps5_vision_ocr_roi
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            fn.restype = ctypes.c_int
            self._lib = lib
            self._fn = fn
            self._ready = True
            return True
        except Exception:
            self._ready = False
            return False

    def read_roi_lines(
        self,
        image_bytes: bytes,
        roi: Tuple[float, float, float, float] = COMPASS_ROI,
        accurate: bool = True,
    ) -> List[str]:
        if not image_bytes or len(image_bytes) < 64 or not self._ensure_loaded():
            return []
        t0 = time.perf_counter()
        buf = ctypes.create_string_buffer(4096)
        try:
            n = self._fn(
                image_bytes,
                len(image_bytes),
                float(roi[0]),
                float(roi[1]),
                float(roi[2]),
                float(roi[3]),
                1 if accurate else 0,
                buf,
                4096,
            )
        except Exception:
            return []
        self.last_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if n <= 0:
            self.last_lines = []
            return []
        txt = buf.value.decode("utf-8", errors="replace")
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        self.last_lines = lines
        return lines

    def read_distance_km(self, image_bytes: bytes) -> Tuple[Optional[float], List[str]]:
        lines = self.read_roi_lines(image_bytes, roi=self.COMPASS_ROI, accurate=True)
        return _parse_hud_distance_km(lines), lines


def _norm_ocr_digits(text: str) -> str:
    out: List[str] = []
    for ch in str(text or ""):
        code = ord(ch)
        if 0xFF10 <= code <= 0xFF19:
            out.append(chr(code - 0xFEE0))
        elif ch == "．":
            out.append(".")
        else:
            out.append(ch)
    return "".join(out)


def _parse_hud_distance_km(ocr_lines: List[str]) -> Optional[float]:
    """Parse GTA VI HUD/Map Pay 'n' Spray distance in kilometers (英里/mi, 公里/km, 英尺/ft, 公尺/m)."""
    if not ocr_lines:
        return None
    price_tokens = ("$", "出售價值", "註冊費", "已元交您", "已付款", "已支付", "要以")
    for raw in ocr_lines:
        line = _norm_ocr_digits(str(raw or "")).strip()
        if not line or any(tok in line for tok in price_tokens):
            continue
        low = line.lower()
        # Miles: 0.68 英里 / 0.40-英里 / 0.77 英量 (426x240 CJK glyph confusion) / 1.12 mi / 0,72 英里
        m = re.search(
            r"(?:(\d+[.,]\d+)[\s\-_·•~]*(?:英[里量重黑理哩甲田日]|miles?|mi\b)|(\d+)[\s\-_·•~]*(?:英里|英哩|miles?|mi\b))",
            low,
        )
        if m:
            try:
                num_s = m.group(1) or m.group(2)
                val = float(num_s.replace(",", "."))
                km = val * 1.60934
                if 0.005 <= km <= 20.0:
                    return round(km, 4)
            except Exception:
                pass
        # Kilometers: 1.25 公里 / 1.2-km
        m = re.search(r"(\d+(?:[.,]\d+)?)[\s\-_·•~]*(?:公里|km\b)", low)
        if m:
            try:
                km = float(m.group(1).replace(",", "."))
                if 0.005 <= km <= 20.0:
                    return round(km, 4)
            except Exception:
                pass
        # Feet: 154 英尺 / 154-英尺 / 450 英只 / 1,250 ft
        m = re.search(r"(\d[\d,]*)[\s\-_·•~]*(?:英[尺呎只兄尸盡尽民]|呎|feet|ft\b)", low)
        if m:
            try:
                ft = float(m.group(1).replace(",", ""))
                km = ft * 0.0003048
                if 0.001 <= km <= 3.0:
                    return round(km, 4)
            except Exception:
                pass
        # Meters: 320 公尺 / 320 米 / 320 m (avoid mi/min)
        m = re.search(r"(\d[\d,]*)[\s\-_·•~]*(?:公尺|米|m(?![a-z]))", low)
        if m:
            try:
                meters = float(m.group(1).replace(",", ""))
                km = meters * 0.001
                if 0.001 <= km <= 3.0:
                    return round(km, 4)
            except Exception:
                pass
    return None


def _parse_hud_cash_usd(ocr_lines: List[str]) -> Optional[int]:
    """Parse GTA VI top-right HUD cash balance (e.g. '$89,530' -> 89530), ignoring shop prices & +/-$ delta toasts/fines."""
    if not ocr_lines:
        return None
    joined_compact = re.sub(r"\s+", "", _norm_ocr_digits(" ".join(str(x) for x in ocr_lines))).lower()
    # Inside Pay 'n' Spray shop menus, standalone '$405' (repair) / '$3745' (retail value) / '$11,650' (register) lines
    # are shop item prices — NEVER the player's top-right HUD cash balance! (Do not reject post-busted tutorial tips.)
    shop_frame_tokens = (
        "給點顏色噴漆店", "存放的載具", "出售載具賺錢", "修復引擎", "重新噴漆",
        "變更載具的顏色", "更換車牌", "要以", "出售嗎", "此操作無法復原", "可出售",
    )
    if any(tok in joined_compact for tok in shop_frame_tokens) and not _is_paynspray_tutorial_tip_ocr(joined_compact):
        return None
    ignore_tokens = (
        "出售", "註冊", "修復", "修理", "價值", "貨物", "要以",
        "已元交您", "已移交您", "已付款", "已支付", "已交付", "噴漆", "車牌", "購買",
    )
    best: Optional[int] = None
    for raw in ocr_lines:
        line = _norm_ocr_digits(str(raw or "")).strip()
        if not line or "$" not in line:
            continue
        if any(tok in line for tok in ignore_tokens):
            continue
        # Strip '+$3,340' payout deltas and '-$671' police bail / hospital fines (even if merged on the same OCR line)
        cleaned = re.sub(r"[+\-−–]\s*\$\s*[0-9][0-9,]*", " ", line)
        for m in re.finditer(r"(?<![+\-−–\w])\$\s*([0-9][0-9,]{2,11})(?!\d)", cleaned):
            try:
                val = int(m.group(1).replace(",", ""))
                if 100 <= val <= 999_999_999:
                    if best is None or val > best:
                        best = val
            except Exception:
                pass
    return best


def _detect_negative_cash_delta_ocr(ocr_lines: List[str]) -> Tuple[bool, Optional[int]]:
    """Detect red negative HUD cash delta OCR (e.g. '-$671' police bail / hospital fine on respawn)."""
    if not ocr_lines:
        return False, None
    for raw in ocr_lines:
        line = _norm_ocr_digits(str(raw or "")).strip()
        if not line or "$" not in line:
            continue
        m = re.search(r"(?:^|[\s(])[-−–]\s*\$\s*([0-9][0-9,]{1,9})(?!\d)", line)
        if m:
            try:
                return True, int(m.group(1).replace(",", ""))
            except Exception:
                return True, None
    return False, None


def _is_paynspray_tutorial_tip_ocr(ocr_compact: str) -> bool:
    """Detect GTA VI top-left tutorial tooltip mentioning Pay 'n' Spray (e.g. post-busted '提示：在給點顏色噴漆店 登記載具會移除它的追蹤器。')."""
    if not ocr_compact:
        return False
    return any(
        tok in ocr_compact
        for tok in ("提示：", "提示:", "登記載具會移除它的", "登記載具曾移除它的", "移除它的追蹤器", "tip:")
    )


def _has_real_paynspray_menu_ocr(ocr_compact: str) -> bool:
    """Detect genuine Pay 'n' Spray shop menu UI (strictly excluding tutorial tooltips & pause save/load menus)."""
    if not ocr_compact:
        return False
    if any(bad in ocr_compact for bad in ("儲存遊戲", "載入遊戲", "savegame", "loadgame")):
        return False
    if any(tok in ocr_compact for tok in ("存放的載具", "出售載具賺錢", "重新噴漆", "出售嗎", "此操作無法復原")):
        return True
    if "給點顏色噴漆店" in ocr_compact and not _is_paynspray_tutorial_tip_ocr(ocr_compact):
        return True
    return False


def _parse_payout_toast_usd(ocr_lines: List[str]) -> Tuple[bool, Optional[int]]:
    """Detect verified GTA VI Pay 'n' Spray payout toast OCR + optional USD amount.

    Strictly excludes fee/purchase receipts (e.g. TOPFUN RC Drone Van '頂趣無人機1/4 費用已支付' /
    '支付入場費（$250）'), race timers, and save/load menus so paying a fee NEVER fires car_sold.
    """
    if not ocr_lines:
        return False, None
    joined = _norm_ocr_digits(" ".join(str(x) for x in ocr_lines))
    compact = re.sub(r"\s+", "", joined).lower()
    reject_tokens = (
        "儲存遊戲",
        "載入遊戲",
        "savegame",
        "loadgame",
        "費用已支付",
        "已支付費用",
        "費用",
        "入場費",
        "支付入場",
        "頂趣",
        "無人機",
        "topfun",
        "modelstore",
        "leonida's#1rc",
        "#1rc",
        "標準時間",
        "個人最佳",
    )
    if any(bad in compact for bad in reject_tokens):
        return False, None

    unambiguous_tokens = ("已移交您", "已移交", "已元交您", "已元交", "已交付您", "已售出", "paidyou", "soldfor")
    generic_tokens = ("已付款", "已支付")
    sale_context_tokens = ("給點顏色噴漆店", "噴漆店", "出售", "已售出", "獲得", "+$")

    has_unambiguous = any(tok in compact for tok in unambiguous_tokens)
    has_generic = any(tok in compact for tok in generic_tokens)
    if not (has_unambiguous or has_generic):
        return False, None

    payout: Optional[int] = None
    m = re.search(r"(?<!-)\$\s*([0-9][0-9,]{1,9})", joined)
    if m:
        try:
            payout = int(m.group(1).replace(",", ""))
        except Exception:
            payout = None

    if not has_unambiguous:
        # Generic '已付款'/'已支付' MUST carry either an explicit >= $500 sale payout OR Pay 'n' Spray / sale context.
        has_sale_ctx = any(ctx in compact for ctx in sale_context_tokens)
        if not ((payout is not None and payout >= 500) or has_sale_ctx):
            return False, None
    return True, payout


def _detect_sell_confirm_modal(ocr_lines: List[str]) -> bool:
    """Detect GTA VI Pay 'n' Spray 2nd-step sell confirmation modal ('要以 $X 出售嗎？' / '此操作無法復原')."""
    if not ocr_lines:
        return False
    compact = re.sub(r"\s+", "", _norm_ocr_digits(" ".join(str(x) for x in ocr_lines))).lower()
    if any(bad in compact for bad in ("儲存遊戲", "載入遊戲", "savegame", "loadgame")):
        return False
    if "此操作無法復原" in compact:
        return True
    if re.search(r"要以.{0,18}出售嗎", compact):
        return True
    return False


def _compute_q_drive(
    crashes_per_min: float,
    flips_per_sec: float,
    mean_cruise_speed: float,
    dist_closed_km: float,
    driving_sec: float,
) -> float:
    """Scoreboard V2 driving quality multiplier Q_drive in [0.65, 1.25] (neutral 1.00 if driving < 15s)."""
    if driving_sec < 15.0:
        return 1.0
    cpm = max(0.0, _safe_float(crashes_per_min, 0.0))
    fps = max(0.0, _safe_float(flips_per_sec, 0.0))
    spd = max(0.0, _safe_float(mean_cruise_speed, 0.0))
    dkm = max(0.0, _safe_float(dist_closed_km, 0.0))

    # 1. Crash / scrape cleanliness [-0.22 .. +0.08]
    if cpm <= 0.5:
        crash_adj = 0.08
    elif cpm <= 2.0:
        crash_adj = 0.08 * (2.0 - cpm) / 1.5
    else:
        crash_adj = max(-0.22, -0.06 * (cpm - 2.0))

    # 2. Vehicle-only steering smoothness [-0.15 .. +0.07]
    if fps <= 0.15:
        wobble_adj = 0.07
    elif fps <= 0.35:
        wobble_adj = 0.07 * (0.35 - fps) / 0.20
    else:
        wobble_adj = max(-0.15, -0.35 * (fps - 0.35))

    # 3. Cruise pace [-0.05 .. +0.06]
    if spd >= 0.55:
        speed_adj = 0.06
    elif spd >= 0.30:
        speed_adj = 0.06 * (spd - 0.30) / 0.25
    elif spd >= 0.15:
        speed_adj = -0.05 * (0.30 - spd) / 0.15
    else:
        speed_adj = -0.05

    # 4. Real goal-approach progress [0.00 .. +0.04]
    prog_adj = 0.04 * _clamp(dkm / 1.0, 0.0, 1.0)

    return round(_clamp(1.0 + crash_adj + wobble_adj + speed_adj + prog_adj, 0.65, 1.25), 4)


class EpochScoreEngine:
    """Honest, monotonic base-value B(t) + survival multiplier A(t) + quality Q_drive + derivative dS/dt engine (Scoreboard V2)."""

    def __init__(
        self,
        epoch_id: int,
        duration_sec: int = 600,
        started_at_iso: Optional[str] = None,
        driving_mode: str = "sf_100pct",
        takeover_act_conf: float = 1.01,
        takeover_ood_conf: float = 1.01,
        v41_nav_cond_active: bool = False,
        entry_skill: str = "main_loop",
        entry_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.epoch_id = int(epoch_id)
        self.duration_sec = int(duration_sec)
        self.started_at_iso = started_at_iso or datetime.now().astimezone().isoformat(timespec="seconds")
        self.driving_mode: str = str(driving_mode or "sf_100pct")
        self.takeover_act_conf: float = float(takeover_act_conf)
        self.takeover_ood_conf: float = float(takeover_ood_conf)
        self.v41_nav_cond_active: bool = bool(v41_nav_cond_active)
        self.entry_skill: str = str(entry_skill or "main_loop").strip() or "main_loop"
        self.entry_cfg: Dict[str, Any] = dict(entry_cfg) if isinstance(entry_cfg, dict) else {}
        self.phase = "RUNNING"
        self.score_version: int = 2

        # Cumulative state
        self.B: float = 0.0
        self.S: float = 0.0
        self.legacy_S: float = 0.0
        self.Q_drive: float = 1.0
        self.dS: float = 0.0
        self.dS_raw: float = 0.0
        self.peak_S: float = 0.0
        self.min_S: float = 0.0
        self.clean_streak: int = 0
        self.M_combo: float = 1.0
        self.T_dead_min: float = 0.0
        self.A: float = 5.0

        # Scoreboard V2: Goal-approach distance, driving quality & tiered sells
        self.dist_closed_km: float = 0.0
        self.hud_dist_reads: int = 0
        self._cycle_initial_dist_km: Optional[float] = None
        self._cycle_best_min_dist_km: Optional[float] = None
        self._last_accepted_dist_km: Optional[float] = None
        self._last_accepted_dist_t: float = -999.0
        self._pending_jump_dist_km: Optional[float] = None
        self._cycle_has_dist_reading: bool = False
        self._last_waypoint_dist_km: Optional[float] = None
        self.sells_over_1km: int = 0
        self.sells_short_1km: int = 0
        self.sell_events: List[Dict[str, Any]] = []
        self._sell_modal_seen_t: float = -999.0
        self._sell_modal_cross_t: float = -999.0
        self._pre_sell_cash_usd: Optional[int] = None
        self._latest_hud_cash_usd: Optional[int] = None
        self._crash_events: int = 0
        self._last_crash_t: float = -999.0
        self._ego_speed_hist_1s: List[Tuple[float, float]] = []
        self._prev_l5_contact_locked: bool = False
        self._vehicle_active_sec: float = 0.0
        self._steer_flip_count: int = 0
        self._prev_steer_sign: int = 0
        self._cruise_speed_sum: float = 0.0
        self._cruise_speed_n: int = 0

        # Elapsed / productive accounting
        self.elapsed_sec: float = 0.0
        self.productive_sec: float = 0.0
        self.driving_sec: float = 0.0
        self.gps_driving_sec: float = 0.0
        self.mission_sf_sec: float = 0.0
        self.env_interrupt_sec: float = 0.0

        # Honest T_dead breakdown (seconds)
        self.dead_breakdown_sec: Dict[str, float] = {
            "busted_wasted": 0.0,
            "water": 0.0,
            "wall_pin": 0.0,
            "stationary_stall": 0.0,
            "unintended_pause": 0.0,
            "tri_leak": 0.0,
        }

        # Continuous condition trackers
        self._water_cont_sec: float = 0.0
        self._wall_pin_cont_sec: float = 0.0
        self._burnout_pin_cont_sec: float = 0.0
        self._burnout_pin_clear_sec: float = 0.0
        self._stationary_cont_sec: float = 0.0
        self._no_disp_cont_sec: float = 0.0
        self._no_disp_total_sec: float = 0.0
        self._cutscene_cont_sec: float = 0.0
        self._loading_cont_sec: float = 0.0
        self._fsm_halt_cont_sec: float = 0.0
        self._last_in_vehicle_t: float = -999.0
        self._pause_cont_sec: float = 0.0
        self._mission_menu_cont_sec: float = 0.0
        self._last_mission_menu_t: float = -999.0
        self._drive_motion_window: List[Tuple[float, float]] = []  # rolling 20s (t_sec, motion) in driving context
        self._last_minimap_diff: Optional[float] = None
        self._approach_cont_sec: float = 0.0
        self._onfoot_steal_cont_sec: float = 0.0
        self._onfoot_steal_clear_sec: float = 0.0
        self._on_foot_cont_sec: float = 0.0
        self._genuine_on_foot_walk_sec: float = 0.0
        self._in_vehicle_cont_sec: float = 0.0
        self._s1_in_vehicle_cont_sec: float = 0.0
        self._gps_cont_sec: float = 0.0
        self._gps_was_locked: bool = False
        self._wp_ret_pending_t: float = -999.0
        self._was_in_vehicle: bool = False
        self._had_vehicle_in_cycle: bool = False
        self._was_on_foot: bool = False
        self._was_engine_running: bool = False
        self._last_step_count: int = -1
        self._last_fsm_loaded_at: float = 0.0
        self.midrun_patches: int = 0
        self.water_reloads: int = 0
        self._last_busted_incident_t: float = -999.0
        self._last_busted_seen_t: float = -999.0
        self._last_neg_cash_ocr_t: float = -999.0
        self._last_real_shop_ocr_t: float = -999.0
        self._last_tutorial_tip_t: float = -999.0
        self._last_tri_leak_t: float = -999.0
        self._last_real_water_t: float = -999.0
        self._last_survival_active_t: float = -999.0
        self._last_survival_skill: str = ""
        self._surv_fast_motion_sec: float = 0.0
        self._sell_menu_confirmed_t: float = -999.0
        self._sell_return_confirmed_t: float = -999.0
        self._last_dest_in_minimap_t: float = -999.0
        self._last_live_gameplay_t: float = -999.0
        self._cycle_start_t: float = 0.0
        self._cycle_gps_drive_sec: float = 0.0

        # Anti-inflation one-per-cycle milestone caps (re-armed ONLY on car_sold or >=25s genuine on-foot walking)
        self._cycle_awarded: set[str] = set()
        self._need_fresh_steal_for_waypoint: bool = False
        self._cycle_survival_count: int = 0

        # Cooldowns & deduplication for discrete milestones
        self._milestone_last_t: Dict[str, float] = {}
        self._seen_transition_keys: set[str] = set()

        # Counts & event logs
        self.milestones: List[Dict[str, Any]] = []
        self.milestone_counts: Dict[str, int] = {
            "car_stolen": 0,
            "ignite_or_seat": 0,
            "waypoint_set": 0,
            "survival_escape": 0,
            "car_sold": 0,
        }
        self.checklist: Dict[str, Dict[str, Any]] = {
            key: {"id": key, "label": label, "done": False, "active": False, "tsSec": None, "count": 0}
            for key, label in CHECKLIST_STAGES
        }
        self.series: List[Dict[str, Any]] = []
        self.clips: List[Dict[str, Any]] = []
        self.last_obs_summary: Dict[str, Any] = {}
        self._tick_count: int = 0

        # Active-Perception & Spatial-Memory Telemetry (`#2045`)
        self._ap_pitch_min_deg: Optional[float] = None
        self._ap_pitch_max_deg: Optional[float] = None
        self._ap_topdown_sec: float = 0.0
        self._ap_parallax_active_sec: float = 0.0
        self._ap_parallax_max_frames: int = 0
        self._ap_parallax_peak_gain: float = 0.0
        self._ap_parallax_gain_sum: float = 0.0
        self._ap_parallax_gain_n: int = 0
        self._ap_mem_spots: int = 0
        self._ap_mem_checked: int = 0
        self._ap_mem_consistent: int = 0
        self._ap_mem_conflicts: int = 0
        self._ap_mem_corrected: int = 0
        self._ap_mem_consistency_pct: Optional[float] = None
        self._ap_wall_pin_start_t: Optional[float] = None
        self._ap_wall_pin_reacted: bool = False
        self._ap_wall_reaction_latencies: List[float] = []

    def _update_active_perception_metrics(
        self,
        v3_status: Dict[str, Any],
        fsm: Dict[str, Any],
        t_sec: float,
        dt: float,
        r2_val: float,
        l2_val: float,
        last_tag: str,
        recent_transitions: List[Any],
    ) -> None:
        bev = v3_status.get("bev25cm") if isinstance(v3_status.get("bev25cm"), dict) else (
            v3_status.get("bev") if isinstance(v3_status.get("bev"), dict) else {}
        )
        if bev:
            if "pitchDeg" in bev and bev.get("pitchDeg") is not None:
                p_deg = _safe_float(bev.get("pitchDeg"), 0.0)
                if math.isfinite(p_deg):
                    if self._ap_pitch_min_deg is None or p_deg < self._ap_pitch_min_deg:
                        self._ap_pitch_min_deg = p_deg
                    if self._ap_pitch_max_deg is None or p_deg > self._ap_pitch_max_deg:
                        self._ap_pitch_max_deg = p_deg
                    if bool(bev.get("topDownActive")) or p_deg <= -25.0:
                        self._ap_topdown_sec += dt
            elif bool(bev.get("topDownActive")):
                self._ap_topdown_sec += dt

            if bool(bev.get("parallaxFusionActive")):
                self._ap_parallax_active_sec += dt
                pf = _safe_int(bev.get("parallaxFramesFused"), 0)
                if pf > self._ap_parallax_max_frames:
                    self._ap_parallax_max_frames = pf
                pg = _safe_float(bev.get("voxelConfidenceGain"), 0.0)
                if math.isfinite(pg) and pg >= 0.0:
                    if pg > self._ap_parallax_peak_gain:
                        self._ap_parallax_peak_gain = pg
                    self._ap_parallax_gain_sum += pg
                    self._ap_parallax_gain_n += 1

            # Measure wall-pin / blocked-arc reaction latency (seconds until r2==0 cut or reverse/l2 breakout)
            wall_hazard = bool(bev.get("l5ContactLocked")) or (
                bool(bev.get("cmdArcBlocked")) and _safe_float(bev.get("cmdArcClearM"), 99.0) <= 1.50
            )
            if wall_hazard:
                if self._ap_wall_pin_start_t is None:
                    self._ap_wall_pin_start_t = t_sec
                    self._ap_wall_pin_reacted = False
                if (not self._ap_wall_pin_reacted) and (r2_val <= 0.05 or l2_val >= 0.15 or "ego_stuck_rev" in last_tag):
                    lat = max(0.0, t_sec - float(self._ap_wall_pin_start_t))
                    self._ap_wall_reaction_latencies.append(round(lat, 3))
                    if len(self._ap_wall_reaction_latencies) > 200:
                        self._ap_wall_reaction_latencies = self._ap_wall_reaction_latencies[-200:]
                    self._ap_wall_pin_reacted = True
            else:
                self._ap_wall_pin_start_t = None
                self._ap_wall_pin_reacted = False

        # Parse spatial memory consistency stats from structured fsm fields OR lastTag / recentTransitions tokens
        def _absorb_mem_dict(d: Dict[str, Any]) -> None:
            if not isinstance(d, dict):
                return
            for k, attr in (
                ("memSpots", "_ap_mem_spots"),
                ("memChecked", "_ap_mem_checked"),
                ("memConsistent", "_ap_mem_consistent"),
                ("memConflicts", "_ap_mem_conflicts"),
                ("memCorrected", "_ap_mem_corrected"),
            ):
                if k in d and d.get(k) is not None:
                    setattr(self, attr, max(getattr(self, attr), _safe_int(d.get(k), 0)))
            if "memConsistencyPct" in d and d.get("memConsistencyPct") is not None:
                v = _safe_float(d.get("memConsistencyPct"), -1.0)
                if 0.0 <= v <= 100.0:
                    self._ap_mem_consistency_pct = round(v, 2)

        for key in ("spatialMemory", "memoryStats", "activeSpatialExplore"):
            if isinstance(fsm.get(key), dict):
                _absorb_mem_dict(fsm[key])

        def _absorb_mem_text(txt: str) -> None:
            if not txt or "mem" not in txt.lower():
                return
            for pat, attr in (
                (r"memSpots[=:](\d+)", "_ap_mem_spots"),
                (r"memChecked[=:](\d+)", "_ap_mem_checked"),
                (r"memConsistent[=:](\d+)", "_ap_mem_consistent"),
                (r"memConflicts[=:](\d+)", "_ap_mem_conflicts"),
                (r"memCorrected[=:](\d+)", "_ap_mem_corrected"),
            ):
                m = re.search(pat, txt, re.IGNORECASE)
                if m:
                    setattr(self, attr, max(getattr(self, attr), int(m.group(1))))
            m_pct = re.search(r"memConsistencyPct[=:]([0-9]+(?:\.[0-9]+)?)", txt, re.IGNORECASE)
            if m_pct:
                v = _safe_float(m_pct.group(1), -1.0)
                if 0.0 <= v <= 100.0:
                    self._ap_mem_consistency_pct = round(v, 2)

        _absorb_mem_text(str(fsm.get("lastTag") or ""))
        for tr in recent_transitions[-6:]:
            if isinstance(tr, dict):
                _absorb_mem_text(str(tr.get("reason") or ""))
                _absorb_mem_text(str(tr.get("tag") or ""))

    def active_perception_summary(self) -> Dict[str, Any]:
        lats = sorted(self._ap_wall_reaction_latencies)
        p50_lat = round(lats[len(lats) // 2], 3) if lats else None
        max_lat = round(lats[-1], 3) if lats else None
        if self._ap_mem_consistency_pct is not None:
            cons_pct: Optional[float] = self._ap_mem_consistency_pct
        elif self._ap_mem_checked > 0:
            cons_pct = round(100.0 * self._ap_mem_consistent / float(self._ap_mem_checked), 2)
        else:
            cons_pct = None
        mean_gain = round(self._ap_parallax_gain_sum / float(self._ap_parallax_gain_n), 4) if self._ap_parallax_gain_n > 0 else 0.0
        return {
            "entrySkill": self.entry_skill,
            "entryCfg": dict(self.entry_cfg),
            "pitchMinDeg": round(self._ap_pitch_min_deg, 2) if self._ap_pitch_min_deg is not None else None,
            "pitchMaxDeg": round(self._ap_pitch_max_deg, 2) if self._ap_pitch_max_deg is not None else None,
            "topDownSec": round(self._ap_topdown_sec, 1),
            "parallaxActiveSec": round(self._ap_parallax_active_sec, 1),
            "parallaxMaxFramesFused": int(self._ap_parallax_max_frames),
            "parallaxPeakConfGain": round(self._ap_parallax_peak_gain, 4),
            "parallaxMeanConfGain": mean_gain,
            "wallReactionCount": len(lats),
            "wallReactionP50Sec": p50_lat,
            "wallReactionMaxSec": max_lat,
            "memSpots": int(self._ap_mem_spots),
            "memChecked": int(self._ap_mem_checked),
            "memConsistent": int(self._ap_mem_consistent),
            "memConflicts": int(self._ap_mem_conflicts),
            "memCorrected": int(self._ap_mem_corrected),
            "memConsistencyPct": cons_pct,
        }

    def _mark_checklist(self, stage_id: str, t_sec: float, done: bool = True, active: bool = False) -> None:
        item = self.checklist.get(stage_id)
        if not item:
            return
        if done:
            if not item["done"]:
                item["tsSec"] = round(t_sec, 1)
            item["done"] = True
            item["count"] = int(item.get("count", 0)) + 1
        item["active"] = active

    def _record_milestone(
        self,
        kind: str,
        label: str,
        delta_b: float,
        t_sec: float,
        detail: str = "",
        cooldown_sec: float = 20.0,
        is_incident: bool = False,
        increment_combo: bool = False,
    ) -> bool:
        last_t = self._milestone_last_t.get(kind, -999.0)
        if (t_sec - last_t) < cooldown_sec:
            return False
        self._milestone_last_t[kind] = t_sec
        if not is_incident:
            self.B += delta_b
            if increment_combo:
                self.clean_streak += 1
            if kind in self.milestone_counts:
                self.milestone_counts[kind] += 1
        self.milestones.append(
            {
                "t": round(t_sec, 1),
                "kind": kind,
                "label": label,
                "deltaB": round(delta_b, 2),
                "detail": detail,
                "isIncident": is_incident,
                "scoreAtEvent": round(self.S, 2),
            }
        )
        return True

    def _reset_cycle_distance(self, clear_waypoint_hint: bool = False) -> None:
        self._cycle_initial_dist_km = None
        self._cycle_best_min_dist_km = None
        self._last_accepted_dist_km = None
        self._last_accepted_dist_t = -999.0
        self._pending_jump_dist_km = None
        self._cycle_has_dist_reading = False
        if clear_waypoint_hint:
            self._last_waypoint_dist_km = None

    def crashes_per_min(self) -> float:
        if self._crash_events <= 0:
            return 0.0
        denom_min = max(self._vehicle_active_sec / 60.0, 0.5)
        return round(self._crash_events / denom_min, 2)

    def flips_per_sec(self) -> float:
        if self._steer_flip_count <= 0 or self.driving_sec < 5.0:
            return 0.0
        return round(self._steer_flip_count / self.driving_sec, 3)

    def mean_cruise_speed(self) -> float:
        if self._cruise_speed_n <= 0:
            return 0.0
        return round(self._cruise_speed_sum / self._cruise_speed_n, 3)

    def _rearm_cycle_milestones(self, include_waypoint: bool = False) -> None:
        if include_waypoint:
            self._cycle_awarded.clear()
            self._need_fresh_steal_for_waypoint = False
            self._cycle_survival_count = 0
            self._reset_cycle_distance(clear_waypoint_hint=True)
        else:
            # NEVER re-arm waypoint_set or survival_escape on on-foot walking alone — ONLY after car_sold or a fresh car_stolen!
            if "waypoint_set" in self._cycle_awarded:
                self._need_fresh_steal_for_waypoint = True
            self._cycle_awarded.discard("car_stolen")
            self._cycle_awarded.discard("ignite_or_seat")
        self._genuine_on_foot_walk_sec = 0.0

    def _clear_sell_and_cycle_on_busted(self) -> None:
        """Clear stale sell/GPS/vehicle cycle latches on busted/wasted/respawn so post-arrest screens can NEVER false-sell."""
        self._sell_menu_confirmed_t = -999.0
        self._sell_return_confirmed_t = -999.0
        self._sell_modal_seen_t = -999.0
        self._sell_modal_cross_t = -999.0
        self._last_real_shop_ocr_t = -999.0
        self._last_dest_in_minimap_t = -999.0
        self._had_vehicle_in_cycle = False
        self._cycle_gps_drive_sec = 0.0
        self._gps_was_locked = False

    def _reset_combo(self, reason: str, t_sec: float) -> None:
        if self.clean_streak > 0:
            self.clean_streak = 0
        self.M_combo = 1.0

    def record_reconnect_event(self, detail: str = "chiaki_self_heal") -> bool:
        """Record an automatic Chiaki Remote Play self-healing reconnect (deltaB=0, does not affect combo or T_dead)."""
        return self._record_milestone(
            "env_reconnect",
            "RECONN",
            0.0,
            self.elapsed_sec,
            detail=detail,
            cooldown_sec=25.0,
            is_incident=False,
            increment_combo=False,
        )

    def record_k2_stop_incident(self, detail: str = "K2_ZERO_MOTION_STOP") -> bool:
        """Honestly record a K2 emergencyStop / FSM halt before auto-healing MinimalFSM (resets combo, deltaB=0)."""
        self._reset_combo("k2_emergency_stop", self.elapsed_sec)
        return self._record_milestone(
            "incident_k2_stop",
            "K2 Stop (Auto-Heal)",
            0.0,
            self.elapsed_sec,
            detail=detail,
            cooldown_sec=30.0,
            is_incident=True,
            increment_combo=False,
        )

    def record_water_reload_slot2(
        self,
        slot: int = WATER_TRAP_RELOAD_SLOT,
        water_sec: float = 0.0,
        detail: str = "",
    ) -> bool:
        """#2577 Record a safe read-only Slot 2 reload after >=45s continuous water trap (deltaB=0, resets combo & water timer)."""
        self._reset_combo("water_reload_slot2", self.elapsed_sec)
        self._rearm_cycle_milestones(include_waypoint=True)
        self._water_cont_sec = 0.0
        tag_detail = detail or f"slot={int(slot)} waterSec={water_sec:.1f}s"
        recorded = self._record_milestone(
            "water_reload_slot2",
            f"Water Reload (S{int(slot)})",
            0.0,
            self.elapsed_sec,
            detail=tag_detail,
            cooldown_sec=40.0,
            is_incident=False,
            increment_combo=False,
        )
        if recorded:
            self.water_reloads += 1
        return recorded

    def step(
        self,
        v3_status: Dict[str, Any],
        fsm_status: Dict[str, Any],
        dt_sec: float = 1.0,
        minimap_diff: Optional[float] = None,
        banner_event: Optional[str] = None,
        hud_dist_km: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Process one 1 Hz telemetry tick and return the instantaneous sample dict."""
        dt = _clamp(dt_sec, 0.2, 5.0)
        self.elapsed_sec += dt
        t_sec = self.elapsed_sec
        self._tick_count += 1

        # Resolve traffic-immune physical minimap odometer (explicit arg > v3_status field)
        if minimap_diff is None and "minimapDiff" in v3_status and v3_status.get("minimapDiff") is not None:
            minimap_diff = _safe_float(v3_status.get("minimapDiff"), 0.0)
        if minimap_diff is not None and v3_status.get("minimapVisible") is False:
            minimap_diff = 0.0
        if minimap_diff is not None and not math.isfinite(minimap_diff):
            minimap_diff = 0.0
        self._last_minimap_diff = minimap_diff
        has_odom = minimap_diff is not None

        # Extract merged FSM status (prefer explicit fsm_status, fallback to v3_status.minimalFSM)
        fsm = fsm_status if (fsm_status and fsm_status.get("ok", True)) else (v3_status.get("minimalFSM") or {})
        if not fsm and isinstance(v3_status.get("minimalFSM"), dict):
            fsm = v3_status["minimalFSM"]

        # Overnight Safeguard: connected == false is an env_interrupt, NEVER AI T_dead!
        if v3_status.get("connected") is False or v3_status.get("ok") is False:
            self.env_interrupt_sec += dt
            self.dS_raw = 0.0
            self.dS = 0.70 * self.dS
            sample = {
                "t": round(t_sec, 1),
                "S": round(self.S, 2),
                "dS": round(self.dS, 3),
                "dS_raw": 0.0,
                "B": round(self.B, 2),
                "A": round(self.A, 4),
                "M_combo": round(self.M_combo, 2),
                "cleanStreak": self.clean_streak,
                "T_dead_min": round(self.T_dead_min, 4),
                "motion": 0.0,
                "egoSpeed": 0.0,
                "rawFrameDiff": 0.0,
                "s1": "env_interrupt",
                "gps": False,
                "deadCause": "env_interrupt",
                "tag": "env_interrupt:disconnected",
                "incident": False,
            }
            self.series.append(sample)
            self.last_obs_summary = {
                "s1State": "env_interrupt",
                "motionEma": 0.0,
                "egoSpeed": 0.0,
                "gpsDetected": False,
                "activeCallStack": [],
                "lastTag": "env_interrupt:disconnected",
                "deadCause": "env_interrupt",
                "fullSFTakeover": False,
                "aiRunning": bool(v3_status.get("aiRunning", False)),
                "connected": False,
                "liveScore": 0.0,
            }
            return sample

        s1_state = str(v3_status.get("s1State") or "unknown").lower()
        s1_active = [str(x).lower() for x in (v3_status.get("s1ActiveStates") or [])]
        motion = _safe_float(v3_status.get("motionEma"), 0.0)
        ego_speed = _safe_float(v3_status.get("egoSpeed"), 0.0)
        has_raw_frame_diff = ("rawFrameDiff" in v3_status) and (v3_status.get("rawFrameDiff") is not None)
        raw_frame_diff = _safe_float(v3_status.get("rawFrameDiff"), 0.0)
        veh_frac = _safe_float(v3_status.get("vehFrac"), -1.0)
        lower_veh_frac = _safe_float(v3_status.get("lowerCenterVehFrac"), -1.0)
        semseg_no_car = (veh_frac >= 0.0 and lower_veh_frac >= 0.0 and veh_frac < 0.08 and lower_veh_frac < 0.08)
        has_minimap_gps_conf = ("minimapGpsConf" in v3_status) and (v3_status.get("minimapGpsConf") is not None)
        gps_conf = _safe_float(v3_status.get("minimapGpsConf"), -1.0) if has_minimap_gps_conf else -1.0
        # Anti-Ghost-GPS Gate: when native 60Hz minimapGpsConf is present, strictly trust minimapGpsConf >= 0.35
        # (prevents legacy VisionV31 hasGpsAux/gpsDetected purple-icon blips from spoofing GPS driving or waypoint_set!).
        if has_minimap_gps_conf:
            gps_detected = gps_conf >= 0.35
        else:
            gps_detected = bool(v3_status.get("gpsDetected") or v3_status.get("hasGpsAux"))
        waypoint_confirmed = bool(
            gps_detected
            if has_minimap_gps_conf
            else (v3_status.get("waypointConfirmed") or v3_status.get("hasMarkedSprayShop") or gps_detected)
        )
        active_intent = str(v3_status.get("activeIntentNode") or "").lower()
        ocr_lines = [str(x) for x in (v3_status.get("v3LiveOCRSample") or [])]
        ocr_sample = " ".join(ocr_lines).lower()
        ocr_compact = re.sub(r"\s+", "", ocr_sample)
        ocr_dist_km = _parse_hud_distance_km(ocr_lines)
        if ocr_dist_km is None and hud_dist_km is not None and math.isfinite(float(hud_dist_km)) and float(hud_dist_km) > 0.0:
            ocr_dist_km = round(float(hud_dist_km), 4)
        hud_cash_now = _parse_hud_cash_usd(ocr_lines)
        neg_cash_hit, _neg_cash_usd = _detect_negative_cash_delta_ocr(ocr_lines)
        if neg_cash_hit:
            self._last_neg_cash_ocr_t = t_sec
        payout_toast_hit, payout_toast_usd = _parse_payout_toast_usd(ocr_lines)
        sell_modal_now = _detect_sell_confirm_modal(ocr_lines)
        real_shop_ocr_now = _has_real_paynspray_menu_ocr(ocr_compact)
        is_tutorial_tip_only = (
            _is_paynspray_tutorial_tip_ocr(ocr_compact)
            and (not sell_modal_now)
            and (not real_shop_ocr_now)
        )
        if sell_modal_now or real_shop_ocr_now:
            self._last_real_shop_ocr_t = t_sec
        if is_tutorial_tip_only:
            self._last_tutorial_tip_t = t_sec
        route_obj = v3_status.get("route") if isinstance(v3_status.get("route"), dict) else {}
        if not route_obj and isinstance(v3_status.get("minimapNav"), dict):
            nav_route = v3_status["minimapNav"].get("route")
            if isinstance(nav_route, dict):
                route_obj = nav_route
        dest_in_minimap_now = bool(route_obj.get("destInMinimap"))
        if dest_in_minimap_now:
            self._last_dest_in_minimap_t = t_sec
        audio_obj = v3_status.get("audio") if isinstance(v3_status.get("audio"), dict) else {}
        crash_impact = _safe_float(audio_obj.get("crashImpact"), 0.0)
        crash_impact_peak_500ms = _safe_float(audio_obj.get("crashImpactPeak500ms"), 0.0)
        crash_impact_peak_1s = _safe_float(audio_obj.get("crashImpactPeak1s"), 0.0)
        crash_peak = max(crash_impact, crash_impact_peak_500ms, crash_impact_peak_1s)
        scrape_val = _safe_float(audio_obj.get("scrape"), 0.0)
        scrape_peak_500ms = _safe_float(audio_obj.get("scrapePeak500ms"), 0.0)
        scrape_peak_1s = _safe_float(audio_obj.get("scrapePeak1s"), 0.0)
        scrape_peak = max(scrape_val, scrape_peak_500ms, scrape_peak_1s)
        bev_for_crash = v3_status.get("bev25cm") if isinstance(v3_status.get("bev25cm"), dict) else (
            v3_status.get("bev") if isinstance(v3_status.get("bev"), dict) else {}
        )
        l5_contact_locked = bool(bev_for_crash.get("l5ContactLocked", False))
        fresh_l5_onset = l5_contact_locked and (not self._prev_l5_contact_locked)
        self._prev_l5_contact_locked = l5_contact_locked

        call_stack = [str(x).lower() for x in (fsm.get("activeCallStack") or [])]
        last_tag = str(fsm.get("lastTag") or "").lower()
        stop_reason = str(fsm.get("stopReason") or "").lower()
        guard_flags = fsm.get("guardFlags") if isinstance(fsm.get("guardFlags"), dict) else {}
        step_count = _safe_int(fsm.get("stepCount"), 0)
        fsm_loaded_at = _safe_float(fsm.get("lastLoadedAt"), 0.0)
        recent_transitions = fsm.get("recentTransitions") if isinstance(fsm.get("recentTransitions"), list) else []
        last_action = fsm.get("lastAction") if isinstance(fsm.get("lastAction"), dict) else {}
        act_cont = v3_status.get("actCont") if isinstance(v3_status.get("actCont"), dict) else {}
        r2_val = max(_safe_float(last_action.get("r2"), 0.0), _safe_float(act_cont.get("r2"), 0.0) / 255.0)
        l2_val = max(_safe_float(last_action.get("l2"), 0.0), _safe_float(act_cont.get("l2"), 0.0) / 255.0)
        self._update_active_perception_metrics(
            v3_status=v3_status,
            fsm=fsm,
            t_sec=t_sec,
            dt=dt,
            r2_val=r2_val,
            l2_val=l2_val,
            last_tag=last_tag,
            recent_transitions=recent_transitions,
        )
        if "lx" in last_action and last_action.get("lx") is not None:
            lx_val = _clamp(_safe_float(last_action.get("lx"), 0.0), -1.0, 1.0)
        elif "lx" in act_cont and act_cont.get("lx") is not None:
            raw_lx = _safe_float(act_cont.get("lx"), 0.0)
            lx_val = _clamp(raw_lx / 1000.0 if abs(raw_lx) > 1.5 else raw_lx, -1.0, 1.0)
        else:
            lx_val = 0.0
        buttons_now: set[str] = set()
        if isinstance(last_action.get("buttons"), list):
            for b in last_action["buttons"]:
                buttons_now.add(str(b).strip().lower())
        if isinstance(act_cont.get("activeKeys"), list):
            for b in act_cont["activeKeys"]:
                buttons_now.add(str(b).strip().lower())
        engine_running = bool(
            v3_status.get("engineRunning", False)
            or guard_flags.get("engineRunning", False)
            or (s1_state == "in_vehicle" and motion >= 0.6)
        )

        fsm_stack_joined = " ".join(call_stack) + " " + last_tag
        stack_joined = fsm_stack_joined + " " + active_intent

        # Context classifications
        busted_ocr_tokens = ("wasted", "busted", "落網", "落网", "被捕", "被逮", "浪費", "死亡", "陣亡", "你死了", "投降")
        busted_ocr_hit = any(tok in ocr_compact for tok in busted_ocr_tokens)
        busted_banner_hit = banner_event in ("busted_banner", "wasted_banner")
        is_busted_wasted = (
            "is_busted" in s1_active
            or "is_wasted" in s1_active
            or s1_state in ("busted", "wasted")
            or busted_ocr_hit
            or busted_banner_hit
            or any(tok in stop_reason for tok in ("busted", "wasted", "落網", "浪費"))
        )
        water_frac_now = _safe_float(v3_status.get("waterFrac"), 0.0)
        not_in_veh_or_overlay = (
            s1_state not in ("in_vehicle", "menu", "map", "loading", "cutscene")
            and ("is_in_vehicle" not in s1_active)
        )
        is_water_swim_ocr = (
            any(tok in ocr_compact for tok in WATER_SWIM_OCR_TOKENS)
            and (not is_tutorial_tip_only)
            and not_in_veh_or_overlay
        )
        # #2700/#2702 E321 P0 #1: Never treat uncorroborated multi-label `"is_in_water" in s1_active`
        # as water when `s1_state != "in_water"` unless corroborated by `waterFrac >= 0.20` (or swim OCR / `waterFrac >= 0.35` on foot).
        is_in_water = (
            s1_state in ("in_water", "water")
            or (not_in_veh_or_overlay and "is_in_water" in s1_active and water_frac_now >= 0.20)
            or (not_in_veh_or_overlay and water_frac_now >= 0.35)
            or water_frac_now >= 0.65
            or is_water_swim_ocr
        )
        is_tri_leak = bool(
            guard_flags.get("triLeak")
            or guard_flags.get("tri_leak")
            or "trileak" in stop_reason
            or "tri_leak" in stop_reason
            or "trileak" in last_tag
        )
        is_mission_menu = any(tok in fsm_stack_joined for tok in MISSION_MENU_TOKENS)
        if is_mission_menu:
            self._last_mission_menu_t = t_sec
        is_menu_or_map = (
            s1_state in ("menu", "map")
            or "is_menu" in s1_active
            or "is_map" in s1_active
        )
        is_loading_state = (s1_state == "loading") or ("is_loading" in s1_active)
        is_mission_menu_tag = any(tok in last_tag for tok in ("menu_atlas", "waypoint", "paynspray_map", "pause_menu"))
        # Grace window (2s) covers brief 1-tick map open/close handoffs without hiding real pauses.
        # Also cover dark Pause/Map screens that S1 transiently tags as "loading" while intentionally inside menu_atlas/waypoint!
        is_legit_mission_menu_frame = (
            (is_menu_or_map and (is_mission_menu or is_mission_menu_tag or (t_sec - self._last_mission_menu_t) <= 2.0))
            or (is_loading_state and (is_mission_menu or is_mission_menu_tag))
        )
        is_unintended_pause = is_menu_or_map and (not is_legit_mission_menu_frame)
        # Strictly require live FSM sell_car_menu call stack or sell_menu_* tag (NEVER legacy Swift activeIntentNode!)
        is_sell_menu_active = (
            ("sell_car_menu" in call_stack or "sell_menu_" in last_tag)
            and (not any(tok in ocr_sample for tok in ("儲存遊戲", "save game", "載入遊戲", "load game", "設定")))
        )
        is_cutscene_state = (s1_state == "cutscene") or ("is_cutscene" in s1_active)
        is_idle_cutscene = (
            is_cutscene_state
            and (not is_sell_menu_active)
            and ((t_sec - self._sell_menu_confirmed_t) > 6.0)
        )
        is_survival_sf_active = any(tok in stack_joined for tok in SURVIVAL_SF_TOKENS)
        is_mission_sf_active = any(tok in stack_joined for tok in MISSION_SF_TOKENS)
        is_approach_sf_active = "lock_and_approach" in stack_joined
        is_s1_vehicle = (s1_state == "in_vehicle") or ("is_in_vehicle" in s1_active)
        is_vehicle_latched = (
            (not is_idle_cutscene)
            and (not semseg_no_car)
            and (
                is_s1_vehicle
                or (any(tok in stack_joined for tok in VEHICLE_DRIVE_TAGS) and not is_menu_or_map and not is_in_water)
            )
        )
        is_on_foot = (s1_state == "on_foot" or "is_on_foot" in s1_active or (semseg_no_car and not is_menu_or_map and not is_in_water)) and (not is_vehicle_latched) and (not is_idle_cutscene)
        is_onfoot_steal_qte = (not is_vehicle_latched) and (not is_menu_or_map) and any(tok in stack_joined for tok in ("steal_car", "qte_lockpick", "qte_mash"))
        steps_advanced = (self._last_step_count >= 0 and step_count > self._last_step_count) or (
            self._last_step_count < 0 and step_count > 0
        )
        self._last_step_count = step_count

        # Track survival SF activation for clean-escape verification
        if is_survival_sf_active:
            self._last_survival_active_t = t_sec
            for tok in SURVIVAL_SF_TOKENS:
                if tok in stack_joined:
                    self._last_survival_skill = tok
                    break

        # Detect live mid-run FSM hot-swap (fsm.lastLoadedAt advancing after epoch baseline) -> plot distinct PATCH marker (deltaB=0)!
        if fsm_loaded_at > 0.0:
            if self._last_fsm_loaded_at <= 0.0:
                self._last_fsm_loaded_at = fsm_loaded_at
            elif fsm_loaded_at > self._last_fsm_loaded_at + 0.05:
                self._last_fsm_loaded_at = fsm_loaded_at
                if self._record_milestone(
                    "hotfix_patch",
                    "PATCH",
                    0.0,
                    t_sec,
                    detail=f"fsm_reload@{fsm_loaded_at:.0f}",
                    cooldown_sec=5.0,
                    is_incident=False,
                    increment_combo=False,
                ):
                    self.midrun_patches += 1

        # Update checklist active flags
        for item in self.checklist.values():
            item["active"] = False
        if is_on_foot or "lock_and_approach" in stack_joined or "find_car" in stack_joined:
            self.checklist["find_car"]["active"] = True
            if motion >= 0.4 or "lock_and_approach" in stack_joined:
                self._mark_checklist("find_car", t_sec, done=True, active=True)
        if "steal_car" in stack_joined:
            self.checklist["steal"]["active"] = True
        if any(k in stack_joined for k in ("switch_seat", "k3_hotwire", "qte_lockpick")):
            self.checklist["ignite_seat"]["active"] = True
        if "set_paynspray_waypoint" in stack_joined or "navigate_menu_atlas" in stack_joined:
            self.checklist["gps"]["active"] = True
        if is_vehicle_latched and motion >= 0.5:
            self.checklist["drive"]["active"] = True
            if self.driving_sec >= 5.0:
                self._mark_checklist("drive", t_sec, done=True, active=True)
        recent_busted_pre = is_busted_wasted or (
            max(self._last_busted_incident_t, self._last_busted_seen_t) > -100.0
            and ((t_sec - max(self._last_busted_incident_t, self._last_busted_seen_t)) <= 60.0)
        )
        has_paynspray_evidence = (
            (is_sell_menu_active and not is_tutorial_tip_only)
            or "enter_garage" in fsm_stack_joined
            or ((t_sec - self._last_dest_in_minimap_t) <= 20.0)
            or real_shop_ocr_now
        )
        if (
            (not recent_busted_pre)
            and (not is_tutorial_tip_only)
            and (
                is_sell_menu_active
                or "enter_garage" in fsm_stack_joined
                or ("paynspray_bay_settle" in last_tag and has_paynspray_evidence)
            )
        ):
            self.checklist["enter_garage"]["active"] = True
            self._mark_checklist("enter_garage", t_sec, done=True, active=True)
            self._sell_menu_confirmed_t = t_sec

        # ---- 1. Honest Dead-Time T_dead(t) Tracking ----
        dead_cause_this_tick: Optional[str] = None
        incident_triggered = False

        if is_busted_wasted:
            self._last_busted_seen_t = t_sec
            self._clear_sell_and_cycle_on_busted()
            self.dead_breakdown_sec["busted_wasted"] += dt
            dead_cause_this_tick = "busted_wasted"
            if (t_sec - self._last_busted_incident_t) >= 15.0:
                self._last_busted_incident_t = t_sec
                # +1.5 min (+90s) incident surcharge per arrest/death
                self.dead_breakdown_sec["busted_wasted"] += 90.0
                self._reset_combo("busted_wasted", t_sec)
                self._rearm_cycle_milestones(include_waypoint=True)
                busted_src = (
                    str(banner_event)
                    if busted_banner_hit
                    else ("ocr" if busted_ocr_hit else f"s1={s1_state}")
                )
                self._record_milestone(
                    "incident_busted",
                    "Busted/Wasted (+1.5m)",
                    0.0,
                    t_sec,
                    detail=f"s1={s1_state},src={busted_src}",
                    cooldown_sec=15.0,
                    is_incident=True,
                )
                incident_triggered = True

        if is_tri_leak:
            self.dead_breakdown_sec["tri_leak"] += dt
            if dead_cause_this_tick is None:
                dead_cause_this_tick = "tri_leak"
            if (t_sec - self._last_tri_leak_t) >= 10.0:
                self._last_tri_leak_t = t_sec
                self._reset_combo("tri_leak", t_sec)
                self._record_milestone(
                    "incident_tri_leak",
                    "TriLeak Bailout",
                    0.0,
                    t_sec,
                    detail=stop_reason or last_tag,
                    cooldown_sec=10.0,
                    is_incident=True,
                )
                incident_triggered = True

        # Water > 5s (also track last real water immersion timestamp for honest swim_to_shore escape verification)
        if is_in_water:
            self._last_real_water_t = t_sec
            self._water_cont_sec += dt
            if self._water_cont_sec > 5.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["water"] += dt
                dead_cause_this_tick = "water"
                self._reset_combo("water", t_sec)
        else:
            self._water_cont_sec = 0.0

        # Unintended non-mission pause menu > 5s, OR legitimate waypoint/mission menu stuck > 25s
        if is_legit_mission_menu_frame:
            self._mission_menu_cont_sec += dt
            self._pause_cont_sec = 0.0
            if self._mission_menu_cont_sec > 25.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["unintended_pause"] += dt
                dead_cause_this_tick = "unintended_pause"
                self._reset_combo("mission_menu_timeout", t_sec)
        elif is_unintended_pause:
            self._pause_cont_sec += dt
            self._mission_menu_cont_sec = 0.0
            if self._pause_cont_sec > 5.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["unintended_pause"] += dt
                dead_cause_this_tick = "unintended_pause"
                self._reset_combo("unintended_pause", t_sec)
        else:
            self._pause_cont_sec = 0.0
            self._mission_menu_cont_sec = 0.0

        # Track last credible in_vehicle & active live-gameplay timestamps for police/hospital respawn loading detection
        if is_s1_vehicle and (not semseg_no_car) and (not is_idle_cutscene):
            self._last_in_vehicle_t = t_sec
        if (s1_state in ("in_vehicle", "on_foot", "in_water", "in_combat")) and (not is_idle_cutscene):
            self._last_live_gameplay_t = t_sec

        # Police/Hospital Respawn Loading Screen: s1 == "loading" lasting >= 5s after live gameplay (in-vehicle OR on-foot)
        # (strictly outside sell fade, initial boot, AND intentional Pause/Map menu_atlas / set_paynspray_waypoint skills!)
        is_respawn_loading = (
            is_loading_state
            and (not is_sell_menu_active)
            and (not is_mission_menu)
            and (not is_mission_menu_tag)
            and ((t_sec - self._last_mission_menu_t) > 3.0)
            and ((t_sec - self._sell_menu_confirmed_t) > 6.0)
            and (t_sec >= 15.0)
            and (((t_sec - self._last_in_vehicle_t) <= 35.0) or ((t_sec - self._last_live_gameplay_t) <= 30.0))
        )
        if is_respawn_loading:
            self._loading_cont_sec += dt
            if self._loading_cont_sec >= 5.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["busted_wasted"] += dt
                dead_cause_this_tick = "busted_wasted"
                self._reset_combo("respawn_loading", t_sec)
                if (t_sec - self._last_busted_incident_t) >= 25.0:
                    self._last_busted_incident_t = t_sec
                    self._last_busted_seen_t = t_sec
                    self._clear_sell_and_cycle_on_busted()
                    self.dead_breakdown_sec["busted_wasted"] += 90.0
                    self._rearm_cycle_milestones(include_waypoint=True)
                    self._record_milestone(
                        "incident_respawn",
                        "Respawn (Busted/Wasted)",
                        0.0,
                        t_sec,
                        detail=f"loading>={self._loading_cont_sec:.0f}s post-vehicle",
                        cooldown_sec=30.0,
                        is_incident=True,
                    )
                    incident_triggered = True
        else:
            self._loading_cont_sec = 0.0

        # Silent FSM Halt / Idle AI Guard (Anti-Cheat #20 — Pit Stop #74):
        # If connected & AI/FSM halts silently (fsm.active==False, OR activeCallStack==[] with empty tag / frozen stepCount,
        # OR aiRunning==False mid-run >=5s) for >= 6.0s -> honestly charge stationary_stall T_dead & reset combo!
        is_ai_running_now = bool(v3_status.get("aiRunning", True))
        fsm_explicit_inactive = ("active" in fsm) and (fsm.get("active") is False)
        fsm_empty_stack = (
            ("activeCallStack" in fsm)
            and (len(call_stack) == 0)
            and ((not last_tag) or (not steps_advanced))
        )
        is_silent_fsm_halt = (
            ((not is_ai_running_now) and (t_sec >= 5.0))
            or (is_ai_running_now and (fsm_explicit_inactive or fsm_empty_stack))
        )
        if is_silent_fsm_halt:
            self._fsm_halt_cont_sec += dt
            if self._fsm_halt_cont_sec >= 6.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["stationary_stall"] += dt
                dead_cause_this_tick = "stationary_stall"
                self._reset_combo("silent_fsm_halt", t_sec)
                self._record_milestone(
                    "incident_fsm_halt",
                    "FSM Halt (>6s)",
                    0.0,
                    t_sec,
                    detail=f"ai={is_ai_running_now} act={fsm.get('active')} stk={len(call_stack)} stp={step_count}",
                    cooldown_sec=30.0,
                    is_incident=True,
                )
        else:
            self._fsm_halt_cont_sec = 0.0

        # Idle cinematic camera / non-sell cutscene lasting > 5s -> counts honestly into stationary_stall T_dead!
        if is_idle_cutscene:
            self._cutscene_cont_sec += dt
            if self._cutscene_cont_sec > 5.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["stationary_stall"] += dt
                dead_cause_this_tick = "stationary_stall"
                self._reset_combo("idle_cutscene_stall", t_sec)
                if self._cutscene_cont_sec <= 6.5:
                    self._record_milestone(
                        "incident_idle_cutscene",
                        "Idle Cutscene (>5s)",
                        0.0,
                        t_sec,
                        detail=f"s1={s1_state} dur={self._cutscene_cont_sec:.1f}s",
                        cooldown_sec=20.0,
                        is_incident=True,
                    )
        else:
            self._cutscene_cont_sec = 0.0

        # Wall/pillar pin vs Stationary passenger/un-ignited stall (> 10s continuous motion < 0.35)
        is_low_motion = motion < 0.35
        in_stationary_unignited = (
            is_vehicle_latched
            and is_low_motion
            and (not engine_running)
            and (r2_val < 0.15)
            and (not is_mission_sf_active)
            and (not is_menu_or_map)
        )
        in_wall_pin = (
            is_low_motion
            and (not is_menu_or_map)
            and (not is_mission_sf_active)
            and (not in_stationary_unignited)
            and (is_vehicle_latched or is_on_foot)
        )

        if in_stationary_unignited:
            self._stationary_cont_sec += dt
            self._wall_pin_cont_sec = 0.0
            if self._stationary_cont_sec > 10.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["stationary_stall"] += dt
                dead_cause_this_tick = "stationary_stall"
                self._reset_combo("stationary_stall", t_sec)
        elif in_wall_pin:
            self._wall_pin_cont_sec += dt
            self._stationary_cont_sec = 0.0
            if self._wall_pin_cont_sec > 10.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["wall_pin"] += dt
                dead_cause_this_tick = "wall_pin"
                self._reset_combo("wall_pin", t_sec)
                if self._wall_pin_cont_sec <= 11.5:
                    self._record_milestone(
                        "incident_wall_pin",
                        "Wall/Pillar Pin (>10s)",
                        0.0,
                        t_sec,
                        detail=f"motion={motion:.2f}",
                        cooldown_sec=20.0,
                        is_incident=True,
                    )
        else:
            self._wall_pin_cont_sec = 0.0
            self._stationary_cont_sec = 0.0

        # Burnout-smoke stationary wall-pin anti-cheat guard (Pit Stop #37 + 30fps-in-54Hz fix Pit Stop #38):
        # Tire burnout smoke + pedestrians can spoof egoSpeed (~0.18) and low motionEma while rawFrameDiff stays < 2.2!
        # IMPORTANT (Zero-Leak 54Hz vs 30fps GTA VI): ~50% of 1Hz samples land on a duplicate 30fps video frame
        # (rawFrameDiff=0.04..0.47) while actually driving at full speed (motionEma>=3.5 or 2s minimapDiff>=3.0)!
        # Therefore:
        #   - Any real translation signal (minimapDiff>=3.0 OR motionEma>=3.5 OR rawFrameDiff>=3.2) immediately resets
        #     the burnout pin counter to 0.0 (ZERO false penalties on 30fps-in-54Hz active driving!).
        #   - Require >= 4.0s continuous burnout-pin ticks (r2>=0.35, rawFrameDiff<2.2, motion<3.5, minimapDiff<3.0)
        #     before blocking driving B(t), and >= 8.0s before charging EVERY second honestly into wall_pin T_dead!
        in_burnout_context = (
            is_vehicle_latched
            and (not is_menu_or_map)
            and (not is_mission_sf_active)
            and (not is_in_water)
            and (not is_busted_wasted)
            and (not is_idle_cutscene)
        )
        minimap_clearly_moving = has_odom and (float(minimap_diff) >= 3.0)
        ema_clearly_moving = motion >= 3.5
        frame_clearly_moving = has_raw_frame_diff and (raw_frame_diff >= 3.2)
        burnout_pin_tick = (
            has_raw_frame_diff
            and in_burnout_context
            and (r2_val >= 0.35)
            and (raw_frame_diff < 2.2)
            and (not ema_clearly_moving)
            and (not minimap_clearly_moving)
        )
        if not in_burnout_context:
            self._burnout_pin_cont_sec = 0.0
            self._burnout_pin_clear_sec = 0.0
        elif minimap_clearly_moving or ema_clearly_moving or frame_clearly_moving:
            self._burnout_pin_cont_sec = 0.0
            self._burnout_pin_clear_sec = 0.0
        elif burnout_pin_tick:
            self._burnout_pin_cont_sec += dt
            self._burnout_pin_clear_sec = 0.0
            if self._burnout_pin_cont_sec >= 8.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["wall_pin"] += dt
                dead_cause_this_tick = "wall_pin"
                self._reset_combo("burnout_wall_pin", t_sec)
                if self._burnout_pin_cont_sec <= 9.5:
                    self._record_milestone(
                        "incident_wall_pin",
                        "Burnout Wall Pin (>=8s)",
                        0.0,
                        t_sec,
                        detail=f"r2={r2_val:.2f} rawDiff={raw_frame_diff:.2f} ego={ego_speed:.2f}",
                        cooldown_sec=20.0,
                        is_incident=True,
                    )
        elif r2_val < 0.20 and (not has_raw_frame_diff or raw_frame_diff >= 2.2):
            self._burnout_pin_cont_sec = max(0.0, self._burnout_pin_cont_sec - 0.5 * dt)
            self._burnout_pin_clear_sec = 0.0

        # Rolling 20s zero-progress check in driving context (catches un-ignited / ping-pong loops even when reverse resets 10s timer!)
        in_driving_progress_window = (
            is_vehicle_latched
            and (not is_menu_or_map)
            and (not is_mission_sf_active)
            and (not is_idle_cutscene)
            and (not is_in_water)
            and (not is_busted_wasted)
        )
        if in_driving_progress_window:
            self._drive_motion_window.append((t_sec, motion))
            cutoff_t = t_sec - 20.0
            self._drive_motion_window = [(ts, m) for (ts, m) in self._drive_motion_window if ts >= cutoff_t]
            # If the car genuinely broke free (2 consecutive seconds at motion >= 1.2), clear stale pre-escape stall history
            if len(self._drive_motion_window) >= 2 and self._drive_motion_window[-1][1] >= 1.2 and self._drive_motion_window[-2][1] >= 1.2:
                self._drive_motion_window = self._drive_motion_window[-2:]
            win_span = (self._drive_motion_window[-1][0] - self._drive_motion_window[0][0]) if len(self._drive_motion_window) >= 2 else 0.0
            if len(self._drive_motion_window) >= 18 and win_span >= 19.0 and motion < 0.80:
                sorted_m = sorted(m for (_, m) in self._drive_motion_window)
                mid = len(sorted_m) // 2
                med_motion = sorted_m[mid] if (len(sorted_m) % 2 == 1) else 0.5 * (sorted_m[mid - 1] + sorted_m[mid])
                if med_motion < 0.40 and dead_cause_this_tick is None:
                    self.dead_breakdown_sec["stationary_stall"] += dt
                    dead_cause_this_tick = "stationary_stall"
                    self._reset_combo("rolling_20s_zero_progress", t_sec)
                    self._record_milestone(
                        "incident_pingpong_stall",
                        "Zero-Progress Loop (>20s)",
                        0.0,
                        t_sec,
                        detail=f"med_motion={med_motion:.2f}<0.40",
                        cooldown_sec=30.0,
                        is_incident=True,
                    )
        else:
            self._drive_motion_window.clear()

        # Traffic-immune physical minimap odometer stall (NO_DISP) — applies to BOTH driving AND on-foot (outside QTE/menus)!
        # If in vehicle OR on foot for >= 15s with minimapDiff < 1.0 (parked in traffic, railing pin, or screensaver!),
        # award ZERO B(t) / U_eff and charge EVERY wasted second honestly into stationary_stall T_dead!
        in_qte_or_menu = is_menu_or_map or any(k in stack_joined for k in ("qte_lockpick", "switch_seat", "k3_hotwire", "qte_mash"))
        in_odom_tracked_locomotion = (
            has_odom
            and (is_vehicle_latched or is_on_foot)
            and (not in_qte_or_menu)
            and (not is_in_water)
            and (not is_busted_wasted)
            and (not is_idle_cutscene)
        )
        if in_odom_tracked_locomotion:
            if float(minimap_diff) < 1.0:
                self._no_disp_cont_sec += dt
                if self._no_disp_cont_sec >= 15.0 and dead_cause_this_tick is None:
                    self.dead_breakdown_sec["stationary_stall"] += dt
                    self._no_disp_total_sec += dt
                    dead_cause_this_tick = "stationary_stall"
                    self._reset_combo("no_disp_stall", t_sec)
                    self._record_milestone(
                        "incident_no_disp",
                        "NO_DISP (>15s)",
                        0.0,
                        t_sec,
                        detail=f"{'veh' if is_vehicle_latched else 'foot'} mmDiff={float(minimap_diff):.2f}<1.0",
                        cooldown_sec=30.0,
                        is_incident=True,
                    )
            elif (is_vehicle_latched and float(minimap_diff) >= 1.2) or (is_on_foot and float(minimap_diff) >= 1.0):
                self._no_disp_cont_sec = 0.0
        else:
            self._no_disp_cont_sec = 0.0

        # Anti-farming Balcony/Railing Trap Detector for on-foot lock_and_approach:
        # Cap productive approach credit at 30s; if stuck in lock_and_approach >45s without boarding a real car,
        # charge excess seconds honestly into wall_pin T_dead!
        if is_approach_sf_active and (not is_vehicle_latched) and (not is_menu_or_map):
            self._approach_cont_sec += dt
            if self._approach_cont_sec > 45.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["wall_pin"] += dt
                dead_cause_this_tick = "wall_pin"
                self._reset_combo("approach_trap", t_sec)
                self._record_milestone(
                    "incident_approach_trap",
                    "Approach Trap (>45s)",
                    0.0,
                    t_sec,
                    detail=f"dur={self._approach_cont_sec:.0f}s",
                    cooldown_sec=45.0,
                    is_incident=True,
                )
        elif is_vehicle_latched:
            self._approach_cont_sec = 0.0

        # Anti-farming Empty-Air steal_car / qte_lockpick loop on foot (e.g. sidewalk barricade):
        # Cap on-foot steal/lockpick missionSfSec credit at <= 25s; after > 35s without boarding a real car,
        # charge excess wasted seconds honestly into stationary_stall T_dead!
        odom_foot_ok_now = (not has_odom) or (float(minimap_diff) >= 1.0)
        if is_vehicle_latched:
            self._onfoot_steal_cont_sec = 0.0
            self._onfoot_steal_clear_sec = 0.0
        elif is_onfoot_steal_qte:
            self._onfoot_steal_cont_sec += dt
            self._onfoot_steal_clear_sec = 0.0
            if self._onfoot_steal_cont_sec > 35.0 and dead_cause_this_tick is None:
                self.dead_breakdown_sec["stationary_stall"] += dt
                dead_cause_this_tick = "stationary_stall"
                self._reset_combo("empty_air_steal_loop", t_sec)
                self._record_milestone(
                    "incident_empty_steal",
                    "Empty-Air Steal (>35s)",
                    0.0,
                    t_sec,
                    detail=f"dur={self._onfoot_steal_cont_sec:.0f}s",
                    cooldown_sec=40.0,
                    is_incident=True,
                )
        else:
            # Brief 2s bounces back to lock_and_approach do NOT reset the counter; only genuine >=12s walk-away resets it!
            if is_on_foot and odom_foot_ok_now and motion >= 0.4:
                self._onfoot_steal_clear_sec += dt
                if self._onfoot_steal_clear_sec >= 12.0:
                    self._onfoot_steal_cont_sec = 0.0
            else:
                self._onfoot_steal_clear_sec = 0.0

        # ---- 2. Honest Base Value B(t) Continuous Accrual + Scoreboard V2 Quality & Goal-Approach ----
        # NEVER count dead-wall spinning, burnout-smoke stationary pins, parked-in-traffic fake motion, balcony railing pinning, empty-air steal loops, idle cutscenes, or stalled frames as progress!
        is_dead_tick = dead_cause_this_tick is not None
        odom_drive_ok = (not has_odom) or (float(minimap_diff) >= 1.2)
        odom_foot_ok = (not has_odom) or (float(minimap_diff) >= 1.0)
        burnout_drive_blocked = (
            (self._burnout_pin_cont_sec >= 4.0)
            and has_raw_frame_diff
            and (raw_frame_diff < 2.2)
            and (not ema_clearly_moving)
            and (not minimap_clearly_moving)
        )

        # Capture Pay 'n' Spray branch card distance while selecting waypoint on Pause Map
        if is_mission_menu and ocr_dist_km is not None:
            self._last_waypoint_dist_km = ocr_dist_km

        # V2/V3.4 Driving Quality Sensors: WAV-calibrated peak-hold + kinematic-corroborated crashes, steer flips, cruise speed
        self._ego_speed_hist_1s.append((t_sec, ego_speed))
        cutoff_sp_t = t_sec - 1.5
        self._ego_speed_hist_1s = [(ts, sp) for (ts, sp) in self._ego_speed_hist_1s if ts >= cutoff_sp_t]
        max_sp_1s = max((sp for (_, sp) in self._ego_speed_hist_1s), default=ego_speed)
        ego_speed_drop_1s = max(0.0, max_sp_1s - ego_speed)
        if is_vehicle_latched and (not is_menu_or_map) and (not is_idle_cutscene):
            self._vehicle_active_sec += dt
            audio_kinematic_hit = (
                (crash_peak >= 0.40 or scrape_peak >= 0.25)
                and (fresh_l5_onset or ego_speed_drop_1s >= 0.10)
            )
            strong_audio_hit = (crash_peak >= 0.75) and (max_sp_1s >= 0.10 or l5_contact_locked)
            hard_l5_wall_hit = l5_contact_locked and (max_sp_1s >= 0.18) and (ego_speed_drop_1s >= 0.15)
            if (audio_kinematic_hit or strong_audio_hit or hard_l5_wall_hit) and (t_sec - self._last_crash_t) >= 4.0:
                self._crash_events += 1
                self._last_crash_t = t_sec

        if (
            is_vehicle_latched
            and (not is_on_foot)
            and (not is_menu_or_map)
            and (not is_idle_cutscene)
            and (not is_dead_tick)
            and motion >= 0.5
            and odom_drive_ok
            and (not burnout_drive_blocked)
        ):
            cur_sign = 1 if lx_val >= 0.12 else (-1 if lx_val <= -0.12 else 0)
            if cur_sign != 0:
                if self._prev_steer_sign != 0 and cur_sign != self._prev_steer_sign:
                    self._steer_flip_count += 1
                self._prev_steer_sign = cur_sign
        elif not is_vehicle_latched:
            # Strictly exclude on-foot sprint from vehicle steering wobble!
            self._prev_steer_sign = 0

        cruise_mode_tokens = (
            "corridor_sf_drive",
            "evade_police_drive",
            "corridor_drive",
            "corner_trail_brake",
            "final_garage_homing",
        )
        in_cruise_sf = (
            is_vehicle_latched
            and (not is_menu_or_map)
            and (not is_idle_cutscene)
            and (not is_dead_tick)
            and odom_drive_ok
            and (not burnout_drive_blocked)
            and any(tok in fsm_stack_joined for tok in cruise_mode_tokens)
        )
        if in_cruise_sf and ego_speed > 0.01:
            self._cruise_speed_sum += ego_speed
            self._cruise_speed_n += 1

        # V2 True Goal-Approach Progress (distClosedKm): HUD OCR distance primary + destDistNorm minimap fallback
        cur_dist_km: Optional[float] = None
        if is_vehicle_latched and gps_detected and (not is_menu_or_map) and (not is_idle_cutscene) and (not is_dead_tick):
            if ocr_dist_km is not None:
                cur_dist_km = ocr_dist_km
            elif dest_in_minimap_now and ("destDistNorm" in route_obj):
                ddn = _safe_float(route_obj.get("destDistNorm"), 1.0)
                if 0.0 <= ddn < 0.99:
                    cand_km = round(ddn * 0.20, 4)
                    if self._last_accepted_dist_km is None or self._last_accepted_dist_km <= 0.30:
                        cur_dist_km = cand_km

        accepted_dist_km: Optional[float] = None
        if cur_dist_km is not None:
            if self._last_accepted_dist_km is None or (t_sec - self._last_accepted_dist_t) > 15.0:
                accepted_dist_km = cur_dist_km
                self._pending_jump_dist_km = None
            else:
                dt_dist = max(1.0, t_sec - self._last_accepted_dist_t)
                max_delta = max(0.15, 0.12 * dt_dist)
                if abs(cur_dist_km - self._last_accepted_dist_km) <= max_delta:
                    accepted_dist_km = cur_dist_km
                    self._pending_jump_dist_km = None
                elif self._pending_jump_dist_km is not None and abs(cur_dist_km - self._pending_jump_dist_km) <= 0.12:
                    accepted_dist_km = cur_dist_km
                    self._pending_jump_dist_km = None
                else:
                    self._pending_jump_dist_km = cur_dist_km
        if accepted_dist_km is not None:
            self._last_accepted_dist_km = accepted_dist_km
            self._last_accepted_dist_t = t_sec
            self.hud_dist_reads += 1

        delta_closed_this_tick = 0.0
        if not is_dead_tick and not is_idle_cutscene:
            if is_vehicle_latched and motion >= 0.5 and odom_drive_ok and (not burnout_drive_blocked) and (not is_menu_or_map):
                drive_gain = 2.0 * _clamp(motion / 3.0, 0.0, 1.5) * dt
                if gps_detected:
                    self.gps_driving_sec += dt
                    self._cycle_gps_drive_sec += dt
                    if accepted_dist_km is not None:
                        self._cycle_has_dist_reading = True
                        if self._cycle_initial_dist_km is None:
                            if (
                                self._last_waypoint_dist_km is not None
                                and abs(self._last_waypoint_dist_km - accepted_dist_km) <= 0.35
                            ):
                                self._cycle_initial_dist_km = max(accepted_dist_km, self._last_waypoint_dist_km)
                            else:
                                self._cycle_initial_dist_km = accepted_dist_km
                            self._cycle_best_min_dist_km = accepted_dist_km
                        elif self._cycle_best_min_dist_km is None:
                            self._cycle_best_min_dist_km = accepted_dist_km
                        elif accepted_dist_km < self._cycle_best_min_dist_km:
                            delta_closed_this_tick = self._cycle_best_min_dist_km - accepted_dist_km
                            self._cycle_best_min_dist_km = accepted_dist_km
                            self.dist_closed_km += delta_closed_this_tick
                            # True Goal-Approach Reward (+800 B per km genuinely closed; 0 for circling!)
                            drive_gain += 800.0 * delta_closed_this_tick
                    elif not self._cycle_has_dist_reading:
                        # Legacy headless fallback when no distance OCR / route sensor is present
                        drive_gain += 0.40 * dt
                self.B += drive_gain
                self.driving_sec += dt
                self.productive_sec += dt
            elif is_mission_sf_active and (steps_advanced or motion >= 0.35 or is_mission_menu):
                if is_approach_sf_active:
                    if odom_foot_ok and (self._approach_cont_sec <= 30.0):
                        self.B += 1.2 * dt
                        self.mission_sf_sec += dt
                        self.productive_sec += dt
                elif is_onfoot_steal_qte:
                    if self._onfoot_steal_cont_sec <= 25.0:
                        self.B += 1.2 * dt
                        self.mission_sf_sec += dt
                        self.productive_sec += dt
                else:
                    self.B += 1.2 * dt
                    self.mission_sf_sec += dt
                    self.productive_sec += dt

        # Re-arm steal/ignite caps after >=25s continuous genuine on-foot walking (NEVER re-arms waypoint_set or survival_escape until fresh car_stolen or car_sold!)
        if is_on_foot and motion >= 0.4 and (not is_dead_tick):
            self._genuine_on_foot_walk_sec += dt
            if self._genuine_on_foot_walk_sec >= 25.0 and (
                "car_stolen" in self._cycle_awarded
                or "ignite_or_seat" in self._cycle_awarded
                or "waypoint_set" in self._cycle_awarded
            ):
                self._rearm_cycle_milestones(include_waypoint=False)
        else:
            self._genuine_on_foot_walk_sec = 0.0

        # ---- 3. Verified Discrete Milestones (Deduplicated + Cooldowns) ----
        # Parse new fsm.recentTransitions first
        new_returns: List[Dict[str, Any]] = []
        for tr in recent_transitions:
            if not isinstance(tr, dict):
                continue
            tr_key = f"{tr.get('step','')}:{tr.get('type','')}:{tr.get('from','')}:{tr.get('to','')}:{tr.get('callee','')}:{tr.get('reason','')}"
            if tr_key in self._seen_transition_keys:
                continue
            self._seen_transition_keys.add(tr_key)
            if str(tr.get("type") or "").lower() in ("return", "ret", "done", "complete"):
                new_returns.append(tr)

        # Keep dedup set bounded
        if len(self._seen_transition_keys) > 2000:
            self._seen_transition_keys = set(list(self._seen_transition_keys)[-1000:])

        # Helper to inspect transition return success
        def _return_succeeded(tr: Dict[str, Any], skill_tokens: Tuple[str, ...]) -> bool:
            who = (
                str(tr.get("from") or "")
                + " "
                + str(tr.get("callee") or "")
                + " "
                + str(tr.get("to") or "")
            ).lower()
            reason = str(tr.get("reason") or "").lower()
            if not any(tok in who for tok in skill_tokens):
                return False
            if any(bad in reason for bad in ("throw:", "fail", "error", "timeout", "abort", "false", "cancel")):
                return False
            return True

        # 3a. car_stolen (+150): AT MOST ONCE per unsold cycle, strictly requiring >= 4.0 consecutive sec of s1=="in_vehicle"
        # (OR explicit FSM steal_car/car_stolen ok return) & not semseg_no_car! Eliminates 1-frame balcony blips.
        if is_s1_vehicle and (not semseg_no_car) and (not is_idle_cutscene):
            self._s1_in_vehicle_cont_sec += dt
        else:
            self._s1_in_vehicle_cont_sec = 0.0

        if is_on_foot:
            self._on_foot_cont_sec += dt
            self._in_vehicle_cont_sec = 0.0
            if self._on_foot_cont_sec >= 2.0:
                self._was_on_foot = True
        elif is_vehicle_latched:
            self._in_vehicle_cont_sec += dt
            self._on_foot_cont_sec = 0.0
        steal_ret = any(_return_succeeded(tr, ("steal_car", "car_stolen")) for tr in new_returns)
        if (
            ("car_stolen" not in self._cycle_awarded)
            and is_s1_vehicle
            and (not semseg_no_car)
            and (
                (self._was_on_foot and self._s1_in_vehicle_cont_sec >= 4.0 and not is_dead_tick)
                or (steal_ret and is_vehicle_latched)
            )
        ):
            if self._record_milestone("car_stolen", "Steal Car", 150.0, t_sec, detail="in_vehicle>=4s" if not steal_ret else "fsm_steal_ret", cooldown_sec=25.0):
                self._cycle_awarded.add("car_stolen")
                self._cycle_survival_count = 0
                self._reset_cycle_distance(clear_waypoint_hint=True)
                # Fresh car stolen after an abandoned cycle cleanly re-arms waypoint_set for this new vehicle!
                if self._need_fresh_steal_for_waypoint:
                    self._cycle_awarded.discard("waypoint_set")
                    self._need_fresh_steal_for_waypoint = False
                self._mark_checklist("steal", t_sec, done=True)
                self._was_on_foot = False

        # 3b. switch_seat or k3_hotwire success (+200): AT MOST ONCE per unsold cycle (delta requires >=4s in_vehicle & minimap move!)
        ignite_ret = any(_return_succeeded(tr, ("switch_seat", "k3_hotwire", "qte_lockpick")) for tr in new_returns)
        engine_started_delta = (
            is_s1_vehicle
            and (not semseg_no_car)
            and (self._s1_in_vehicle_cont_sec >= 4.0)
            and odom_drive_ok
            and (not self._was_engine_running)
            and engine_running
            and motion >= 0.8
            and (t_sec > 3.0)
        )
        if ("ignite_or_seat" not in self._cycle_awarded) and ((ignite_ret and not semseg_no_car) or engine_started_delta) and not is_dead_tick:
            src = "fsm_return" if ignite_ret else "engine_ignited"
            if self._record_milestone("ignite_or_seat", "Ignite / Seat", 200.0, t_sec, detail=src, cooldown_sec=25.0):
                self._cycle_awarded.add("ignite_or_seat")
                self._mark_checklist("ignite_seat", t_sec, done=True)
        self._was_engine_running = engine_running

        # 3c. waypoint_set (+400): Pay 'n' Spray GPS locked — strictly requires s1=="in_vehicle" >= 3s WITH real minimapGpsConf >= 0.35
        # OR explicit set_paynspray_waypoint ok return verified by minimapGpsConf >= 0.35 within 8s! Eliminates ghost GPS blips.
        credible_gps_in_car = is_s1_vehicle and (not semseg_no_car) and gps_detected
        if credible_gps_in_car:
            self._gps_cont_sec += dt
        else:
            self._gps_cont_sec = 0.0
            self._gps_was_locked = False
        wp_ret = any(_return_succeeded(tr, ("set_paynspray_waypoint",)) for tr in new_returns)
        if wp_ret:
            self._wp_ret_pending_t = t_sec
        wp_ret_verified = (
            ((t_sec - self._wp_ret_pending_t) <= 8.0 and gps_detected)
            if has_minimap_gps_conf
            else (wp_ret and (gps_detected or waypoint_confirmed))
        )
        if (
            ("waypoint_set" not in self._cycle_awarded)
            and (not semseg_no_car)
            and (
                (credible_gps_in_car and not self._gps_was_locked and self._s1_in_vehicle_cont_sec >= 3.0 and self._gps_cont_sec >= 3.0)
                or wp_ret_verified
            )
            and not is_dead_tick
        ):
            if self._record_milestone("waypoint_set", "GPS Locked", 400.0, t_sec, detail="Pay 'n' Spray GPS", cooldown_sec=30.0):
                self._cycle_awarded.add("waypoint_set")
                self._mark_checklist("gps", t_sec, done=True)
                self._gps_was_locked = True
                self._wp_ret_pending_t = -999.0
                if self._cycle_initial_dist_km is None and self._last_waypoint_dist_km is not None:
                    self._cycle_initial_dist_km = self._last_waypoint_dist_km
                    self._cycle_best_min_dist_km = self._last_waypoint_dist_km
                    self._cycle_has_dist_reading = True

        # 3d. Survival SF verified escape (+120): max 2x per vehicle cycle, >=25s cooldown, requires motion >= 1.5 for >= 2.0s!
        # Honest swim_to_shore precondition: NEVER credit dry-land swim_to_shore false triggers (must have been in real water within 25s)!
        surv_ret = any(_return_succeeded(tr, SURVIVAL_SF_TOKENS) for tr in new_returns)
        if surv_ret:
            self._last_survival_active_t = t_sec
        swim_water_ok = (self._last_survival_skill != "swim_to_shore") or ((t_sec - self._last_real_water_t) <= 25.0)
        surv_window_ok = (
            ((t_sec - self._last_survival_active_t) <= 12.0)
            and swim_water_ok
            and motion >= 1.5
            and (not is_dead_tick)
            and (not burnout_drive_blocked)
            and (not is_in_water)
            and (not is_busted_wasted)
            and (not is_unintended_pause)
            and (not is_idle_cutscene)
        )
        if surv_window_ok:
            self._surv_fast_motion_sec += dt
        else:
            self._surv_fast_motion_sec = 0.0

        if self._surv_fast_motion_sec >= 2.0 and self._cycle_survival_count < 2:
            if self._record_milestone(
                "survival_escape",
                "Survival Escape",
                120.0,
                t_sec,
                detail=f"{self._last_survival_skill or 'survival_sf'} (m>1.5 x2s)",
                cooldown_sec=25.0,
            ):
                self._cycle_survival_count += 1
                self._last_survival_active_t = -999.0
                self._surv_fast_motion_sec = 0.0

        # 3e. Scoreboard V2 Bulletproof Real SELL Detection + >= 1.0 km Distance Tiering
        # Triggers car_sold (debounced 45s per sale, ZERO false positives on busted/respawn/tutorial-tip/bail-fine/pause menus!) on ANY of:
        #   (a) Verified payout toast OCR (`已元交您` / `已付款` / `已支付`) without negative bail fine,
        #   (b) Explicit FSM `sell_car_menu` return (`car_sold` / `sell_confirmed_done`) + clean on-foot exit (`not gps_detected`),
        #       OR explicit FSM tag (`car_sold` / `sell_confirmed_done`) — STRICTLY triple-locked by:
        #       (1) >60s post-busted/respawn refractory, (2) no negative cash delta / `-$NNN` bail fine,
        #       (3) real Pay 'n' Spray / GPS / sell-modal / positive-cash corroboration (never uncorroborated tutorial tooltips!),
        #   (c) Confirmed `sellConfirmModal` (`要以.*出售嗎` / `此操作無法復原` + `cross` press) -> clean on-foot exit + HUD Δcash > 0!
        if is_vehicle_latched and (not is_busted_wasted):
            self._had_vehicle_in_cycle = True

        if sell_modal_now:
            self._sell_modal_seen_t = t_sec
            self._sell_menu_confirmed_t = t_sec
            self._mark_checklist("enter_garage", t_sec, done=True)
        if (t_sec - self._sell_modal_seen_t) <= 6.0 and ("cross" in buttons_now):
            self._sell_modal_cross_t = t_sec

        valid_hud_cash_now = None if (is_sell_menu_active or sell_modal_now or real_shop_ocr_now) else hud_cash_now
        prev_hud_cash = self._latest_hud_cash_usd
        if valid_hud_cash_now is not None:
            if prev_hud_cash is not None and 0 < (prev_hud_cash - valid_hud_cash_now) <= 5000:
                self._last_neg_cash_ocr_t = t_sec
            self._latest_hud_cash_usd = valid_hud_cash_now

        delta_cash_usd = (
            (self._latest_hud_cash_usd - self._pre_sell_cash_usd)
            if (self._latest_hud_cash_usd is not None and self._pre_sell_cash_usd is not None)
            else 0
        )
        # Only treat realistic bail/hospital fine drops (<= $5,000) as a negative cash bail fine, never shop-menu artifacts.
        if 0 < (-delta_cash_usd) <= 5000:
            self._last_neg_cash_ocr_t = t_sec

        if valid_hud_cash_now is not None:
            if (
                (not is_sell_menu_active)
                and (not sell_modal_now)
                and (not is_menu_or_map)
                and ((t_sec - self._sell_modal_cross_t) > 25.0)
                and ((t_sec - self._sell_return_confirmed_t) > 15.0)
            ):
                self._pre_sell_cash_usd = valid_hud_cash_now

        last_bust_t = max(self._last_busted_incident_t, self._last_busted_seen_t)
        recent_busted_veto = (last_bust_t > -100.0) and ((t_sec - last_bust_t) <= 60.0)
        bail_fine_veto = (
            (0 < (-delta_cash_usd) <= 5000)
            or neg_cash_hit
            or (
                (self._last_neg_cash_ocr_t > -100.0)
                and ((t_sec - self._last_neg_cash_ocr_t) <= 45.0)
                and (delta_cash_usd <= 0)
            )
        )
        recent_tip_uncorroborated = (
            (self._last_tutorial_tip_t > -100.0)
            and ((t_sec - self._last_tutorial_tip_t) <= 20.0)
            and (self._last_real_shop_ocr_t < self._last_tutorial_tip_t)
            and (self._sell_modal_seen_t < self._last_tutorial_tip_t)
            and (delta_cash_usd <= 0)
        )
        has_shop_or_gps_corroboration = (
            (self._cycle_gps_drive_sec >= 1.0)
            or ("waypoint_set" in self._cycle_awarded)
            or ((t_sec - self._last_dest_in_minimap_t) <= 90.0)
            or ((t_sec - self._last_real_shop_ocr_t) <= 45.0)
            or ((t_sec - self._sell_modal_seen_t) <= 45.0)
            or (delta_cash_usd > 0)
        )

        def _is_explicit_car_sold_return(tr: Dict[str, Any]) -> bool:
            src_who = (str(tr.get("from") or "") + " " + str(tr.get("callee") or "")).lower()
            if "sell_car_menu" not in src_who:
                return False
            reason = str(tr.get("reason") or "").strip().lower()
            return reason in ("car_sold", "sell_confirmed_done", "ok:car_sold")

        sell_ret = any(_is_explicit_car_sold_return(tr) for tr in new_returns)
        if (
            sell_ret
            and (not recent_busted_veto)
            and (not bail_fine_veto)
            and (not recent_tip_uncorroborated)
            and has_shop_or_gps_corroboration
        ):
            self._sell_menu_confirmed_t = t_sec
            self._sell_return_confirmed_t = t_sec
            self._mark_checklist("enter_garage", t_sec, done=True)

        non_sell_tag_block = any(
            bad in last_tag
            for bad in ("abandon_stubborn_car", "main_loop_next_round", "lock_approach", "lock_sidestep", "lock_vault")
        )
        sell_safety_ok = (not is_busted_wasted) and (not is_unintended_pause) and (not is_in_water)
        fsm_sell_triple_lock_ok = (
            self._had_vehicle_in_cycle
            and (not recent_busted_veto)
            and (not bail_fine_veto)
            and (not recent_tip_uncorroborated)
            and has_shop_or_gps_corroboration
        )

        # Verified GTA VI Pay 'n' Spray payout toast ('已移交您'/'已元交您 $X') is ground-truth sale proof;
        # never let stale pre-shop cash deltas veto it (only veto if simultaneous red -$NNN fine on the same frame).
        # If OCR missed the $ amount (payout_toast_usd is None), require shop/GPS corroboration and block lockpick/steal tags
        # so uncorroborated fee/toast OCR hallucinations can never award a ghost sell.
        payout_amount_or_corroborated = (
            (payout_toast_usd is not None and payout_toast_usd >= 500)
            or (
                (
                    has_shop_or_gps_corroboration
                    or (t_sec - self._sell_menu_confirmed_t) <= 30.0
                    or (t_sec - self._sell_modal_seen_t) <= 30.0
                )
                and (not any(bad in last_tag for bad in ("lockpick", "steal_target", "lock_acquire")))
            )
        )
        sell_sig_a = payout_toast_hit and payout_amount_or_corroborated and sell_safety_ok and (not neg_cash_hit)
        # If payout toast arrives a few seconds after fsm_car_sold already logged with payoutUsd=None, backfill exact USD!
        if (
            sell_sig_a
            and payout_toast_usd is not None
            and self.sell_events
            and self.sell_events[-1].get("payoutUsd") is None
            and 0.0 <= (t_sec - float(self.sell_events[-1].get("t", -999.0))) <= 25.0
        ):
            self.sell_events[-1]["payoutUsd"] = payout_toast_usd
            self.sell_events[-1]["source"] = "ocr_payout_toast"
            for m_ev in reversed(self.milestones):
                if m_ev.get("kind") == "car_sold":
                    if f"${payout_toast_usd:,}" not in str(m_ev.get("detail") or ""):
                        m_ev["detail"] = f"{m_ev.get('detail', '')} ${payout_toast_usd:,}".strip()
                    break
        sell_sig_b_exit = (
            (t_sec - self._sell_return_confirmed_t) <= 15.0
            and is_on_foot
            and (not gps_detected)
            and (not non_sell_tag_block)
            and sell_safety_ok
            and fsm_sell_triple_lock_ok
        )
        sell_sig_b_tag = (
            ("car_sold" in last_tag or "sell_confirmed_done" in last_tag)
            and (not gps_detected)
            and (not non_sell_tag_block)
            and sell_safety_ok
            and fsm_sell_triple_lock_ok
        )
        sell_sig_c = (
            (t_sec - self._sell_modal_cross_t) <= 25.0
            and is_on_foot
            and (not gps_detected)
            and (not non_sell_tag_block)
            and sell_safety_ok
            and (not neg_cash_hit)
            and (delta_cash_usd > 0)
        )

        if sell_sig_a or sell_sig_b_exit or sell_sig_b_tag or sell_sig_c:
            sells_before = int(self.milestone_counts.get("car_sold", 0))
            t_cycle = max(t_sec - self._cycle_start_t, 30.0)
            steal_dist_km: Optional[float] = self._cycle_initial_dist_km
            if steal_dist_km is None and self._last_waypoint_dist_km is not None:
                steal_dist_km = self._last_waypoint_dist_km
            if steal_dist_km is not None and steal_dist_km >= 1.0:
                sell_tier = ">=1km"
                sell_bonus = 10000.0 + min(2000.0, 1000.0 * max(0.0, steal_dist_km - 1.0))
                sell_label = "CAR SOLD (>=1km)!"
            else:
                sell_tier = "<1km"
                sell_bonus = 3000.0
                sell_label = "CAR SOLD (<1km)!"
            sell_source = (
                "ocr_payout_toast"
                if sell_sig_a
                else ("modal_cross_cash_delta" if sell_sig_c else "fsm_car_sold")
            )
            payout_usd = payout_toast_usd if payout_toast_usd is not None else (delta_cash_usd if delta_cash_usd > 0 else None)
            dist_txt = f"{steal_dist_km:.2f}km" if steal_dist_km is not None else "n/a"
            pay_txt = f" ${payout_usd:,}" if payout_usd is not None else ""
            if self._record_milestone(
                "car_sold",
                sell_label,
                sell_bonus,
                t_sec,
                detail=f"{sell_tier} {dist_txt} {sell_source}{pay_txt} T={t_cycle:.0f}s (+{sell_bonus:.0f})",
                cooldown_sec=45.0,
                increment_combo=True,
            ):
                if sell_tier == ">=1km":
                    self.sells_over_1km += 1
                else:
                    self.sells_short_1km += 1
                self.sell_events.append(
                    {
                        "t": round(t_sec, 1),
                        "shopIndex": sells_before + 1,
                        "stealToSellDistKm": round(steal_dist_km, 3) if steal_dist_km is not None else None,
                        "tier": sell_tier,
                        "source": sell_source,
                        "payoutUsd": payout_usd,
                        "bonusB": round(sell_bonus, 1),
                    }
                )
                self._mark_checklist("enter_garage", t_sec, done=True)
                self._mark_checklist("sell", t_sec, done=True)
                if self._latest_hud_cash_usd is not None:
                    self._pre_sell_cash_usd = self._latest_hud_cash_usd
                self._cycle_start_t = t_sec
                self._cycle_gps_drive_sec = 0.0
                self._sell_menu_confirmed_t = -999.0
                self._sell_return_confirmed_t = -999.0
                self._sell_modal_seen_t = -999.0
                self._sell_modal_cross_t = -999.0
                self._had_vehicle_in_cycle = False
                self._rearm_cycle_milestones(include_waypoint=True)

        self._was_in_vehicle = is_vehicle_latched

        # ---- 4. Exact V2 Cumulative Score S(t) (with Q_drive + Legacy S) & Smoothed Derivative dS/dt ----
        self.T_dead_min = sum(self.dead_breakdown_sec.values()) / 60.0
        self.A = max(0.0, 5.0 - self.T_dead_min)
        self.M_combo = 1.0 + 0.25 * self.clean_streak
        cpm_now = self.crashes_per_min()
        fps_now = self.flips_per_sec()
        spd_now = self.mean_cruise_speed()
        self.Q_drive = _compute_q_drive(cpm_now, fps_now, spd_now, self.dist_closed_km, self.driving_sec)

        prev_S = self.S
        over_pen = 400.0 * (max(0.0, self.T_dead_min - 5.0) ** 2)
        raw_legacy_S = (self.A * self.B * self.M_combo) - over_pen
        self.legacy_S = raw_legacy_S if math.isfinite(raw_legacy_S) else self.legacy_S
        new_S = (self.A * self.B * self.M_combo * self.Q_drive) - over_pen
        self.S = new_S if math.isfinite(new_S) else prev_S

        if self._tick_count == 1:
            self.dS_raw = self.S
            self.dS = self.dS_raw
            self.peak_S = self.S
            self.min_S = self.S
        else:
            self.dS_raw = (self.S - prev_S) / dt
            self.dS = 0.70 * self.dS + 0.30 * self.dS_raw
            self.peak_S = max(self.peak_S, self.S)
            self.min_S = min(self.min_S, self.S)

        # Backfill exact scoreAtEvent on milestones created this tick
        for m in reversed(self.milestones):
            if abs(m["t"] - round(t_sec, 1)) < 0.05:
                m["scoreAtEvent"] = round(self.S, 2)
            else:
                break

        sample = {
            "t": round(t_sec, 1),
            "S": round(self.S, 2),
            "legacyS": round(self.legacy_S, 2),
            "Q_drive": round(self.Q_drive, 3),
            "distClosedKm": round(self.dist_closed_km, 3),
            "hudDistKm": round(float(accepted_dist_km), 3) if accepted_dist_km is not None else None,
            "dS": round(self.dS, 3),
            "dS_raw": round(self.dS_raw, 3),
            "B": round(self.B, 2),
            "A": round(self.A, 4),
            "M_combo": round(self.M_combo, 2),
            "cleanStreak": self.clean_streak,
            "T_dead_min": round(self.T_dead_min, 4),
            "motion": round(motion, 3),
            "minimapDiff": round(float(minimap_diff), 3) if has_odom else None,
            "egoSpeed": round(ego_speed, 3),
            "rawFrameDiff": round(raw_frame_diff, 2),
            "s1": s1_state,
            "gps": gps_detected,
            "deadCause": dead_cause_this_tick or "",
            "tag": last_tag[:48],
            "incident": incident_triggered,
        }
        self.series.append(sample)
        self.last_obs_summary = {
            "s1State": s1_state,
            "motionEma": round(motion, 3),
            "minimapDiff": round(float(minimap_diff), 3) if has_odom else None,
            "egoSpeed": round(ego_speed, 3),
            "gpsDetected": gps_detected,
            "activeCallStack": call_stack[:6],
            "lastTag": last_tag[:64],
            "deadCause": dead_cause_this_tick or "",
            "fullSFTakeover": bool(fsm.get("fullSFTakeover") or v3_status.get("fullSFTakeover")),
            "aiRunning": bool(v3_status.get("aiRunning", False)),
            "connected": bool(v3_status.get("connected", False)),
            "liveScore": round(_safe_float(v3_status.get("liveScore"), 0.0), 1),
        }
        return sample

    def top_failure_cause(self) -> str:
        nonzero = [(k, v) for k, v in self.dead_breakdown_sec.items() if v > 0.01]
        if not nonzero:
            return "none (clean)"
        nonzero.sort(key=lambda kv: kv[1], reverse=True)
        k, v = nonzero[0]
        labels = {
            "busted_wasted": "Busted/Wasted",
            "water": "Water (>5s)",
            "wall_pin": "Wall/Pillar Pin",
            "stationary_stall": "Stationary Stall",
            "unintended_pause": "Unintended Pause",
            "tri_leak": "TriLeak Bailout",
        }
        return f"{labels.get(k, k)} ({v:.0f}s)"

    def u_eff_pct(self) -> float:
        if self.elapsed_sec <= 0:
            return 0.0
        return round(_clamp((self.productive_sec / self.elapsed_sec) * 100.0, 0.0, 100.0), 1)

    def to_live_payload(self) -> Dict[str, Any]:
        return {
            "schemaVersion": 2,
            "scoreVersion": self.score_version,
            "epochId": self.epoch_id,
            "entrySkill": self.entry_skill,
            "entryCfg": dict(self.entry_cfg),
            "drivingMode": self.driving_mode,
            "v41NavCondActive": bool(self.v41_nav_cond_active),
            "takeoverActConf": round(self.takeover_act_conf, 4),
            "takeoverOodConf": round(self.takeover_ood_conf, 4),
            "phase": self.phase,
            "startedAt": self.started_at_iso,
            "updatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
            "durationSec": self.duration_sec,
            "elapsedSec": round(self.elapsed_sec, 1),
            "remainingSec": round(max(0.0, self.duration_sec - self.elapsed_sec), 1),
            "current": {
                "S": round(self.S, 2),
                "legacyScore": round(self.legacy_S, 2),
                "Q_drive": round(self.Q_drive, 3),
                "dS": round(self.dS, 3),
                "dS_raw": round(self.dS_raw, 3),
                "peakS": round(self.peak_S, 2),
                "minS": round(self.min_S, 2),
                "B": round(self.B, 2),
                "A": round(self.A, 4),
                "M_combo": round(self.M_combo, 2),
                "cleanStreak": self.clean_streak,
                "T_dead_min": round(self.T_dead_min, 4),
                "U_eff_pct": self.u_eff_pct(),
                "drivingSec": round(self.driving_sec, 1),
                "gpsDrivingSec": round(self.gps_driving_sec, 1),
                "missionSfSec": round(self.mission_sf_sec, 1),
                "distClosedKm": round(self.dist_closed_km, 3),
                "hudDistKm": round(float(self._last_accepted_dist_km), 3) if self._last_accepted_dist_km is not None else None,
                "hudDistReads": int(self.hud_dist_reads),
                "crashesPerMin": self.crashes_per_min(),
                "crashEvents": int(self._crash_events),
                "flipsPerSec": self.flips_per_sec(),
                "meanCruiseSpeed": self.mean_cruise_speed(),
                "sellsOver1km": int(self.sells_over_1km),
                "sellsShort1km": int(self.sells_short_1km),
                "noDispSec": round(self._no_disp_total_sec, 1),
                "minimapDiff": round(float(self._last_minimap_diff), 3) if self._last_minimap_diff is not None else None,
                "midrunPatches": int(self.midrun_patches),
                "waterReloads": int(self.water_reloads),
                "envInterruptSec": round(self.env_interrupt_sec, 1),
                "topFailureCause": self.top_failure_cause(),
            },
            "deadBreakdownSec": {k: round(v, 1) for k, v in self.dead_breakdown_sec.items()},
            "milestoneCounts": dict(self.milestone_counts),
            "sellEvents": list(self.sell_events),
            "checklist": [self.checklist[k] for k, _ in CHECKLIST_STAGES],
            "milestones": self.milestones[-80:],
            "clips": self.clips[-20:],
            "activePerception": self.active_perception_summary(),
            "lastObs": self.last_obs_summary,
            "series": self.series[-650:],
        }

    def to_history_entry(self, chart_path: Optional[Path] = None) -> Dict[str, Any]:
        return {
            "scoreVersion": self.score_version,
            "epochId": self.epoch_id,
            "entrySkill": self.entry_skill,
            "entryCfg": dict(self.entry_cfg),
            "drivingMode": self.driving_mode,
            "v41NavCondActive": bool(self.v41_nav_cond_active),
            "takeoverActConf": round(self.takeover_act_conf, 4),
            "takeoverOodConf": round(self.takeover_ood_conf, 4),
            "startedAt": self.started_at_iso,
            "endedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
            "durationSec": round(self.elapsed_sec, 1),
            "finalScore": round(self.S, 2),
            "legacyScore": round(self.legacy_S, 2),
            "Q_drive": round(self.Q_drive, 3),
            "peakScore": round(self.peak_S, 2),
            "minScore": round(self.min_S, 2),
            "B": round(self.B, 2),
            "T_dead_min": round(self.T_dead_min, 3),
            "A": round(self.A, 3),
            "M_combo": round(self.M_combo, 2),
            "U_eff_pct": self.u_eff_pct(),
            "distClosedKm": round(self.dist_closed_km, 3),
            "crashesPerMin": self.crashes_per_min(),
            "flipsPerSec": self.flips_per_sec(),
            "meanCruiseSpeed": self.mean_cruise_speed(),
            "sells": int(self.milestone_counts.get("car_sold", 0)),
            "sellsOver1km": int(self.sells_over_1km),
            "sellsShort1km": int(self.sells_short_1km),
            "sellEvents": list(self.sell_events),
            "steals": int(self.milestone_counts.get("car_stolen", 0)),
            "gpsLocks": int(self.milestone_counts.get("waypoint_set", 0)),
            "survivals": int(self.milestone_counts.get("survival_escape", 0)),
            "midrunPatches": int(self.midrun_patches),
            "waterReloads": int(self.water_reloads),
            "clipsCount": len(self.clips),
            "clipPaths": [c.get("clipPath", "") for c in self.clips if c.get("clipPath")],
            "topFailureCause": self.top_failure_cause(),
            "deadBreakdownSec": {k: round(v, 1) for k, v in self.dead_breakdown_sec.items()},
            "activePerception": self.active_perception_summary(),
            "chartPath": str(chart_path) if chart_path else "",
            "chartFile": chart_path.name if chart_path else "",
        }


# ==============================================================================
# High-DPI Dark-Mode Chart Renderer (PIL primary + pure-Python PNG fallback)
# ==============================================================================

def _load_pil_font(size: int, bold: bool = False, mono: bool = False):
    from PIL import ImageFont

    candidates: List[str] = []
    if mono:
        candidates = [
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _write_pure_python_png(path: Path, width: int, height: int, rgb_bytes: bytearray) -> None:
    """Pure-stdlib RGB PNG encoder fallback if PIL is unavailable."""
    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)  # filter type 0
        start = y * stride
        raw_rows.extend(rgb_bytes[start : start + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _find_pil_python() -> Optional[Path]:
    """Return the first workspace virtualenv Python interpreter that has Pillow (PIL) installed."""
    candidates = [
        PROJECT_ROOT / "world_model" / ".venv_v40" / "bin" / "python",
        PROJECT_ROOT / "local_d1" / ".venv" / "bin" / "python",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    ]
    cur_real = os.path.realpath(sys.executable) if sys.executable else ""
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            if os.path.realpath(str(cand)) != cur_real:
                return cand
    return None


def _ensure_pil_interpreter() -> None:
    """Auto-reexec into workspace venv Python when invoked via system python3 without Pillow (fixes both MinimapOdometer & PNG charts!)."""
    try:
        from PIL import Image, ImageDraw  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("PS5_SCOREBOARD_REEXEC") == "1":
        return
    venv_py = _find_pil_python()
    if venv_py is None:
        return
    os.environ["PS5_SCOREBOARD_REEXEC"] = "1"
    os.execv(str(venv_py), [str(venv_py), *sys.argv])


def render_epoch_chart_png(
    live_payload: Dict[str, Any],
    history_entries: List[Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Render crystal-clear 1800x1320 dark-mode 3-panel Epoch Scoreboard PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1800, 1320

    try:
        from PIL import Image, ImageDraw
    except ImportError:
        # Subprocess handoff to workspace Pillow venv if imported directly from system python3
        venv_py = _find_pil_python()
        if venv_py is not None and os.environ.get("PS5_SCOREBOARD_CHART_SUBPROC") != "1":
            with tempfile.TemporaryDirectory() as td:
                bundle_path = Path(td) / "chart_bundle.json"
                bundle_path.write_text(
                    json.dumps({"live": live_payload, "history": history_entries}, allow_nan=False),
                    encoding="utf-8",
                )
                env = dict(os.environ)
                env["PS5_SCOREBOARD_CHART_SUBPROC"] = "1"
                res = subprocess.run(
                    [
                        str(venv_py),
                        str(Path(__file__).resolve()),
                        "--render-bundle",
                        str(bundle_path),
                        "--rerender-chart",
                        str(output_path),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 20000:
                    return output_path
        print(
            "[epoch_scoreboard_runner] WARNING: Pillow (PIL) unavailable in interpreter and no venv fallback succeeded; writing blank placeholder PNG!",
            file=sys.stderr,
        )
        # Pure stdlib minimal raster fallback (guaranteed valid PNG)
        buf = bytearray(W * H * 3)
        for i in range(0, len(buf), 3):
            buf[i], buf[i + 1], buf[i + 2] = 9, 14, 26
        _write_pure_python_png(output_path, W, H, buf)
        return output_path

    img = Image.new("RGB", (W, H), (7, 11, 20))
    draw = ImageDraw.Draw(img, "RGBA")

    f_title = _load_pil_font(30, bold=True)
    f_sub = _load_pil_font(18, bold=False)
    f_sec = _load_pil_font(20, bold=True)
    f_kpi_v = _load_pil_font(28, bold=True, mono=True)
    f_kpi_l = _load_pil_font(14, bold=True)
    f_axis = _load_pil_font(14, mono=True)
    f_tbl = _load_pil_font(16, mono=True)
    f_tbl_b = _load_pil_font(16, bold=True, mono=True)
    f_tag = _load_pil_font(13, bold=True)

    cur = live_payload.get("current") or {}
    series = live_payload.get("series") or []
    milestones = live_payload.get("milestones") or []
    dead_bd = live_payload.get("deadBreakdownSec") or {}
    epoch_id = live_payload.get("epochId", 1)
    started_at = str(live_payload.get("startedAt") or "")
    dur_sec = max(float(live_payload.get("durationSec") or 600), max((float(p.get("t", 0)) for p in series), default=60.0), 10.0)

    # Colors
    BG_CARD = (13, 21, 38, 255)
    BORDER = (36, 53, 84, 255)
    GRID = (30, 44, 70, 220)
    TXT_MAIN = (232, 240, 255, 255)
    TXT_DIM = (148, 163, 184, 255)
    CYAN = (34, 211, 238, 255)
    GREEN = (34, 197, 94, 255)
    AMBER = (250, 204, 21, 255)
    RED = (239, 68, 68, 255)
    PURPLE = (192, 132, 252, 255)

    # Header card
    is_v2_payload = int(live_payload.get("scoreVersion") or (2 if "Q_drive" in cur else 1)) >= 2
    draw.rounded_rectangle((28, 20, W - 28, 140), radius=14, fill=BG_CARD, outline=BORDER, width=2)
    draw.text(
        (52, 32),
        f"PS5 AI STUDIO  |  EPOCH SCOREBOARD {'V2 ' if is_v2_payload else ''}— #{epoch_id:02d}",
        fill=TXT_MAIN,
        font=f_title,
    )
    draw.text(
        (52, 74),
        f"Started: {started_at}   •   Elapsed: {live_payload.get('elapsedSec', 0)}s / {int(dur_sec)}s",
        fill=TXT_DIM,
        font=f_sub,
    )
    sub_line2 = (
        f"Q_drive: {_safe_float(cur.get('Q_drive'), 1.0):.2f}x   •   Δdist: {_safe_float(cur.get('distClosedKm'), 0.0):.2f} km   •   Top Failure: {str(cur.get('topFailureCause', 'none'))[:28]}"
        if is_v2_payload
        else f"Top Failure: {str(cur.get('topFailureCause', 'none'))[:42]}"
    )
    draw.text((52, 102), sub_line2, fill=TXT_DIM, font=f_sub)

    # KPI pills on right of header
    def _fmt_rate(v: float) -> str:
        if abs(v) >= 1000.0:
            return f"{v/1000.0:+.1f}k/s"
        return f"{v:+.1f}/s"

    def _fmt_score(v: float) -> str:
        if abs(v) >= 100000.0:
            return f"{v/1000.0:.1f}k"
        return f"{v:,.1f}"

    kpis = [
        ("FINAL S(t)", _fmt_score(_safe_float(cur.get("S"))), GREEN if _safe_float(cur.get("S")) >= 0 else RED),
        ("dS/dt", _fmt_rate(_safe_float(cur.get("dS"))), GREEN if _safe_float(cur.get("dS")) >= 0 else RED),
        ("BASE B(t)", _fmt_score(_safe_float(cur.get("B"))), CYAN),
        ("T_dead", f"{_safe_float(cur.get('T_dead_min')):.2f}m", AMBER if _safe_float(cur.get("T_dead_min")) < 3 else RED),
        ("MULT A(t)", f"{_safe_float(cur.get('A')):.2f}x", GREEN if _safe_float(cur.get("A")) >= 3 else AMBER),
        (
            "Q_DRIVE" if is_v2_payload else "COMBO",
            f"{_safe_float(cur.get('Q_drive'), 1.0):.2f}x" if is_v2_payload else f"{_safe_float(cur.get('M_combo')):.2f}x",
            (GREEN if _safe_float(cur.get("Q_drive"), 1.0) >= 1.05 else (AMBER if _safe_float(cur.get("Q_drive"), 1.0) >= 0.90 else RED))
            if is_v2_payload
            else PURPLE,
        ),
        ("U_eff", f"{_safe_float(cur.get('U_eff_pct')):.1f}%", CYAN),
    ]
    kx = 980
    for lbl, val, col in kpis:
        draw.rounded_rectangle((kx, 34, kx + 106, 126), radius=10, fill=(9, 15, 28, 255), outline=(42, 62, 98, 255), width=1)
        draw.text((kx + 10, 44), lbl, fill=TXT_DIM, font=f_kpi_l)
        draw.text((kx + 10, 74), val, fill=col, font=f_tbl_b)
        kx += 112

    # ---- PANEL 1: Cumulative Score S(t) Curve ----
    p1 = (28, 158, W - 28, 560)
    draw.rounded_rectangle(p1, radius=14, fill=BG_CARD, outline=BORDER, width=2)
    p1_formula = (
        "PANEL 1  •  10-MIN V2 SCORE  S(t) = A(t) · B(t) · M_combo · Q_drive - 400 · max(0, T_dead - 5)^2"
        if is_v2_payload
        else "PANEL 1  •  10-MIN CUMULATIVE SCORE  S(t) = A(t) · B(t) · M_combo - 400 · max(0, T_dead - 5)^2"
    )
    draw.text((50, 172), p1_formula, fill=CYAN, font=f_sec)

    # Legend top-right of panel 1
    leg_items = [
        ("STEAL", (56, 189, 248, 255)),
        ("IGNITE", (192, 132, 252, 255)),
        ("GPS", (34, 211, 238, 255)),
        ("SURV", (74, 222, 128, 255)),
        ("SELL", (250, 204, 21, 255)),
        ("PATCH", (244, 114, 182, 255)),
        ("DEAD", (248, 113, 113, 255)),
    ]
    lx = W - 592
    for txt, col in leg_items:
        draw.ellipse((lx, 178, lx + 12, 190), fill=col)
        draw.text((lx + 17, 175), txt, fill=TXT_DIM, font=f_tag)
        lx += 80

    px0, py0, px1, py1 = 116, 214, W - 64, 514
    pw, ph = px1 - px0, py1 - py0
    draw.rectangle((px0, py0, px1, py1), fill=(8, 13, 24, 255), outline=(30, 45, 74, 255), width=1)

    s_vals = [_safe_float(p.get("S"), 0.0) for p in series] or [0.0]
    s_min = min(0.0, min(s_vals))
    s_max = max(100.0, max(s_vals) * 1.12)
    if s_max - s_min < 1e-3:
        s_max = s_min + 100.0

    def _sx(t: float) -> int:
        return int(px0 + _clamp(t / dur_sec, 0.0, 1.0) * pw)

    def _sy(s: float) -> int:
        return int(py1 - _clamp((s - s_min) / (s_max - s_min), 0.0, 1.0) * ph)

    # Y gridlines
    for gi in range(5):
        yv = s_min + (s_max - s_min) * (gi / 4.0)
        yy = _sy(yv)
        draw.line((px0, yy, px1, yy), fill=GRID, width=1)
        draw.text((38, yy - 8), f"{yv:8.0f}", fill=TXT_DIM, font=f_axis)

    # X gridlines (every 60s or dur/6)
    step_x = 60.0 if dur_sec >= 180 else max(10.0, round(dur_sec / 6.0))
    tx = 0.0
    while tx <= dur_sec + 0.1:
        xx = _sx(tx)
        draw.line((xx, py0, xx, py1), fill=GRID, width=1)
        lbl_t = f"{int(tx//60)}:{int(tx%60):02d}"
        draw.text((xx - 16, py1 + 8), lbl_t, fill=TXT_DIM, font=f_axis)
        tx += step_x

    # Zero line
    y_zero = _sy(0.0)
    draw.line((px0, y_zero, px1, y_zero), fill=(100, 116, 139, 180), width=2)

    # Area fill + glowing curve
    if len(series) >= 2:
        pts = [(_sx(_safe_float(p.get("t"))), _sy(_safe_float(p.get("S")))) for p in series]
        poly = [(pts[0][0], y_zero)] + pts + [(pts[-1][0], y_zero)]
        draw.polygon(poly, fill=(34, 211, 238, 38))
        draw.line(pts, fill=(34, 211, 238, 95), width=7)
        draw.line(pts, fill=CYAN, width=3)
        # End dot
        ex, ey = pts[-1]
        draw.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), fill=GREEN if s_vals[-1] >= 0 else RED, outline=(255, 255, 255, 255), width=2)

    # Milestone markers on Panel 1
    m_styles = {
        "car_stolen": ("STEAL", (56, 189, 248, 255)),
        "ignite_or_seat": ("IGNITE", (192, 132, 252, 255)),
        "waypoint_set": ("GPS", (34, 211, 238, 255)),
        "survival_escape": ("SURV", (74, 222, 128, 255)),
        "car_sold": ("SELL!", (250, 204, 21, 255)),
        "hotfix_patch": ("PATCH", (244, 114, 182, 255)),
        "env_reconnect": ("RECONN", (56, 189, 248, 255)),
        "water_reload_slot2": ("W_LOAD2", (251, 146, 60, 255)),
        "incident_busted": ("BUSTED", (248, 113, 113, 255)),
        "incident_respawn": ("RESPAWN", (248, 113, 113, 255)),
        "incident_wall_pin": ("STALL", (248, 113, 113, 255)),
        "incident_idle_cutscene": ("IDLE", (248, 113, 113, 255)),
        "incident_pingpong_stall": ("LOOP", (248, 113, 113, 255)),
        "incident_no_disp": ("NO_DISP", (248, 113, 113, 255)),
        "incident_approach_trap": ("TRAP", (248, 113, 113, 255)),
        "incident_empty_steal": ("AIR_STL", (248, 113, 113, 255)),
        "incident_k2_stop": ("K2_STOP", (248, 113, 113, 255)),
        "incident_fsm_halt": ("FSM_HLT", (248, 113, 113, 255)),
        "incident_tri_leak": ("TRILEAK", (248, 113, 113, 255)),
    }
    used_label_x: List[Tuple[int, int]] = []
    for m in milestones:
        mt = _safe_float(m.get("t"))
        ms = _safe_float(m.get("scoreAtEvent"))
        kind = str(m.get("kind") or "")
        tag_txt, col = m_styles.get(kind, ("EVT", AMBER))
        mx, my = _sx(mt), _sy(ms)
        if kind in ("hotfix_patch", "water_reload_slot2"):
            # Full-height dashed vertical divider for mid-run SF hot-swap or safe Slot-2 water-trap reload!
            dash_col = (244, 114, 182, 210) if kind == "hotfix_patch" else (251, 146, 60, 210)
            for dy in range(py0 + 4, py1 - 4, 12):
                draw.line((mx, dy, mx, min(py1 - 2, dy + 7)), fill=dash_col, width=2)
            draw.polygon([(mx, my - 7), (mx + 7, my), (mx, my + 7), (mx - 7, my)], fill=col, outline=(255, 255, 255, 255))
        else:
            draw.line((mx, my, mx, py0 + 18), fill=(col[0], col[1], col[2], 95), width=1)
            draw.ellipse((mx - 6, my - 6, mx + 6, my + 6), fill=col, outline=(7, 11, 20, 255), width=2)
        # Avoid overlapping marker labels
        ly = max(py0 + 6, my - 30)
        for ux, uy in used_label_x:
            if abs(mx - ux) < 74 and abs(ly - uy) < 22:
                ly = min(py1 - 24, uy + 22)
        used_label_x.append((mx, ly))
        bx0 = max(px0 + 4, min(px1 - 74, mx - 30))
        draw.rounded_rectangle((bx0, ly, bx0 + 68, ly + 19), radius=4, fill=(10, 16, 30, 230), outline=col, width=1)
        draw.text((bx0 + 6, ly + 2), tag_txt, fill=col, font=f_tag)

    # ---- PANEL 2: Derivative Momentum Bars dS/dt ----
    p2 = (28, 578, W - 28, 862)
    draw.rounded_rectangle(p2, radius=14, fill=BG_CARD, outline=BORDER, width=2)
    draw.text((50, 592), "PANEL 2  •  DERIVATIVE MOMENTUM BARS  dS/dt  (EMA 0.70/0.30 — Green = Progress / Red = Bleeding)", fill=GREEN, font=f_sec)

    m_px0, m_py0, m_px1, m_py1 = 116, 632, W - 64, 822
    m_pw, m_ph = m_px1 - m_px0, m_py1 - m_py0
    draw.rectangle((m_px0, m_py0, m_px1, m_py1), fill=(8, 13, 24, 255), outline=(30, 45, 74, 255), width=1)

    ds_vals = [_safe_float(p.get("dS"), 0.0) for p in series] or [0.0]
    ds_abs = max(5.0, max(abs(v) for v in ds_vals) * 1.15)
    m_zero = m_py0 + m_ph // 2
    draw.line((m_px0, m_zero, m_px1, m_zero), fill=(148, 163, 184, 180), width=1)
    draw.text((38, m_py0 - 4), f"+{ds_abs:6.1f}/s", fill=GREEN, font=f_axis)
    draw.text((38, m_zero - 7), "    0.0/s", fill=TXT_DIM, font=f_axis)
    draw.text((38, m_py1 - 12), f"-{ds_abs:6.1f}/s", fill=RED, font=f_axis)

    if series:
        bar_w = max(2, int(m_pw / max(len(series), 1)) - 1)
        for p in series:
            bx = _sx(_safe_float(p.get("t")))
            dv = _safe_float(p.get("dS"))
            bh = int(_clamp(abs(dv) / ds_abs, 0.0, 1.0) * (m_ph / 2.0 - 4))
            if dv >= 0:
                draw.rectangle((bx - bar_w // 2, m_zero - bh, bx + max(1, bar_w // 2), m_zero), fill=(34, 197, 94, 210))
            else:
                draw.rectangle((bx - bar_w // 2, m_zero, bx + max(1, bar_w // 2), m_zero + bh), fill=(239, 68, 68, 220))

    # Overlay matching dashed vertical PATCH / W_LOAD2 lines onto Panel 2 (dS/dt) for instant before/after momentum comparison!
    for m in milestones:
        mk = str(m.get("kind") or "")
        if mk in ("hotfix_patch", "water_reload_slot2"):
            px_m = _sx(_safe_float(m.get("t")))
            dash_col2 = (244, 114, 182, 200) if mk == "hotfix_patch" else (251, 146, 60, 200)
            for dy in range(m_py0 + 4, m_py1 - 4, 10):
                draw.line((px_m, dy, px_m, min(m_py1 - 2, dy + 6)), fill=dash_col2, width=2)

    # ---- PANEL 3: Bottom Split — Left: Epoch Trend | Right: Honest Breakdown Table ----
    p3l = (28, 880, 960, H - 26)
    p3r = (978, 880, W - 28, H - 26)
    draw.rounded_rectangle(p3l, radius=14, fill=BG_CARD, outline=BORDER, width=2)
    draw.rounded_rectangle(p3r, radius=14, fill=BG_CARD, outline=BORDER, width=2)

    draw.text((50, 896), "PANEL 3A  •  EPOCH TREND  (Slate E01–05 Legacy | Bright E06+ Strict Anti-Cheat)", fill=AMBER, font=f_sec)
    t_px0, t_py0, t_px1, t_py1 = 104, 938, 932, H - 68
    t_pw, t_ph = t_px1 - t_px0, t_py1 - t_py0
    draw.rectangle((t_px0, t_py0, t_px1, t_py1), fill=(8, 13, 24, 255), outline=(30, 45, 74, 255), width=1)

    LEGACY_MAX_EPOCH = 5
    trend = list(history_entries[-16:])
    if not trend or trend[-1].get("epochId") != epoch_id:
        trend.append({"epochId": epoch_id, "finalScore": round(_safe_float(cur.get("S")), 2), "sells": int((live_payload.get("milestoneCounts") or {}).get("car_sold", 0))})
    strict_scores = [_safe_float(e.get("finalScore"), 0.0) for e in trend if _safe_int(e.get("epochId"), 0) > LEGACY_MAX_EPOCH]
    all_scores = [_safe_float(e.get("finalScore"), 0.0) for e in trend] or [0.0]
    scale_scores = strict_scores if strict_scores else all_scores
    t_min = min(0.0, min(scale_scores))
    t_max = max(100.0, max(scale_scores) * 1.22)
    if t_max - t_min < 1e-3:
        t_max = t_min + 100.0
    t_zero = int(t_py1 - _clamp((0.0 - t_min) / (t_max - t_min), 0.0, 1.0) * t_ph)
    draw.line((t_px0, t_zero, t_px1, t_zero), fill=(100, 116, 139, 170), width=1)
    draw.text((34, t_py0 - 4), f"{t_max:7.0f}", fill=TXT_DIM, font=f_axis)
    draw.text((34, t_py1 - 12), f"{t_min:7.0f}", fill=TXT_DIM, font=f_axis)

    n_ep = len(trend)
    slot_w = t_pw / max(n_ep, 1)
    bar_ew = max(16, min(52, int(slot_w * 0.56)))
    strict_line_pts: List[Tuple[int, int]] = []
    boundary_x: Optional[int] = None
    for idx, ep in enumerate(trend):
        eid = _safe_int(ep.get("epochId"), idx + 1)
        is_legacy = eid <= LEGACY_MAX_EPOCH and bool(strict_scores)
        cx = int(t_px0 + (idx + 0.5) * slot_w)
        if boundary_x is None and eid > LEGACY_MAX_EPOCH and idx > 0 and _safe_int(trend[idx - 1].get("epochId"), 0) <= LEGACY_MAX_EPOCH:
            boundary_x = int(t_px0 + idx * slot_w)
        sc = _safe_float(ep.get("finalScore"), 0.0)
        sc_clipped = _clamp(sc, t_min, t_max)
        was_capped = is_legacy and (sc > t_max or sc < t_min)
        cy = int(t_py1 - _clamp((sc_clipped - t_min) / (t_max - t_min), 0.0, 1.0) * t_ph)
        if is_legacy:
            col = (100, 116, 139, 210)
            fill_col = (71, 85, 105, 115)
        else:
            col = GREEN if sc >= 0 else RED
            fill_col = (col[0], col[1], col[2], 155)
        y_top, y_bot = min(cy, t_zero), max(cy, t_zero)
        draw.rounded_rectangle((cx - bar_ew // 2, y_top, cx + bar_ew // 2, max(y_top + 3, y_bot)), radius=4, fill=fill_col, outline=col, width=1)
        if not is_legacy:
            strict_line_pts.append((cx, cy))
        lbl_e = f"E{eid:02d}*" if is_legacy else f"E{eid:02d}"
        draw.text((cx - 15, t_py1 + 6), lbl_e, fill=(100, 116, 139, 220) if is_legacy else TXT_MAIN, font=f_axis)
        sc_txt = (f"^{sc/1000.0:.0f}k" if abs(sc) >= 10000 else f"^{sc:.0f}") if was_capped else (f"{sc/1000.0:.1f}k" if abs(sc) >= 10000 else f"{sc:.0f}")
        draw.text((cx - 20, max(t_py0 + 4, y_top - 17)), sc_txt, fill=(148, 163, 184, 210) if is_legacy else TXT_MAIN, font=f_tag)
    if boundary_x is not None:
        for dy in range(t_py0 + 4, t_py1 - 4, 10):
            draw.line((boundary_x, dy, boundary_x, min(t_py1 - 2, dy + 5)), fill=(34, 211, 238, 220), width=2)
        bx_pill = min(t_px1 - 150, boundary_x + 6)
        draw.rounded_rectangle((bx_pill, t_py0 + 5, bx_pill + 144, t_py0 + 25), radius=5, fill=(8, 30, 48, 235), outline=CYAN, width=1)
        draw.text((bx_pill + 8, t_py0 + 8), "Strict Anti-Cheat ->", fill=CYAN, font=f_tag)
    if len(strict_line_pts) >= 2:
        draw.line(strict_line_pts, fill=AMBER, width=3)

    # Panel 3B: Honest Breakdown Table
    draw.text((1000, 896), "PANEL 3B  •  HONEST EPOCH BREAKDOWN", fill=PURPLE, font=f_sec)
    mc = live_payload.get("milestoneCounts") or {}
    sells_ge1 = _safe_int(cur.get("sellsOver1km"), 0)
    sells_lt1 = _safe_int(cur.get("sellsShort1km"), 0)
    sell_summary = (
        f"SELL:{mc.get('car_sold',0)} (>=1k:{sells_ge1} <1k:{sells_lt1})"
        if is_v2_payload
        else f"SELL:{mc.get('car_sold',0)}"
    )
    rows = [
        ("Base Value B(t)", f"{_safe_float(cur.get('B')):,.1f} pts", CYAN),
        ("Survival Mult A(t)", f"{_safe_float(cur.get('A')):.2f}x  (T_dead={_safe_float(cur.get('T_dead_min')):.2f}m)", GREEN if _safe_float(cur.get("A")) >= 3 else RED),
        (
            "Combo & Q_drive" if is_v2_payload else "Combo M_combo",
            f"M={_safe_float(cur.get('M_combo')):.2f}x  Q={_safe_float(cur.get('Q_drive'), 1.0):.2f}x  Δdist={_safe_float(cur.get('distClosedKm'), 0.0):.2f}km"
            if is_v2_payload
            else f"{_safe_float(cur.get('M_combo')):.2f}x  (streak={int(cur.get('cleanStreak', 0))})",
            PURPLE,
        ),
        (
            "V2 Skill Quality",
            f"crash={_safe_float(cur.get('crashesPerMin'), 0.0):.1f}/m  flip={_safe_float(cur.get('flipsPerSec'), 0.0):.2f}/s  spd={_safe_float(cur.get('meanCruiseSpeed'), 0.0):.2f}",
            GREEN if _safe_float(cur.get("Q_drive"), 1.0) >= 1.0 else AMBER,
        ),
        ("Effective Util U_eff", f"{_safe_float(cur.get('U_eff_pct')):.1f}%  (drv={_safe_float(cur.get('drivingSec')):.0f}s, gps={_safe_float(cur.get('gpsDrivingSec')):.0f}s)", CYAN),
        ("Milestones", f"Stl:{mc.get('car_stolen',0)} Ign:{mc.get('ignite_or_seat',0)} GPS:{mc.get('waypoint_set',0)} Srv:{mc.get('survival_escape',0)} {sell_summary}", AMBER),
        ("T_dead: Busted/Wasted", f"{_safe_float(dead_bd.get('busted_wasted')):.1f}s", RED if _safe_float(dead_bd.get("busted_wasted")) > 0 else TXT_DIM),
        ("T_dead: Wall/Pillar Pin", f"{_safe_float(dead_bd.get('wall_pin')):.1f}s", RED if _safe_float(dead_bd.get("wall_pin")) > 0 else TXT_DIM),
        ("T_dead: Stationary Stall", f"{_safe_float(dead_bd.get('stationary_stall')):.1f}s", AMBER if _safe_float(dead_bd.get("stationary_stall")) > 0 else TXT_DIM),
        ("T_dead: Water/Pause/Tri", f"{_safe_float(dead_bd.get('water')):.0f}s / {_safe_float(dead_bd.get('unintended_pause')):.0f}s / {_safe_float(dead_bd.get('tri_leak')):.0f}s", TXT_DIM),
        ("Clips Recorded", f"{len(live_payload.get('clips') or [])} bounded 0%-HUD chunks", TXT_MAIN),
        ("Top Failure Cause", f"{cur.get('topFailureCause', 'none')}", RED if "none" not in str(cur.get("topFailureCause", "")) else GREEN),
    ]
    if not is_v2_payload:
        rows = [r for r in rows if r[0] != "V2 Skill Quality"]
    ry = 934
    r_step = 29 if len(rows) >= 12 else 31
    for k_lbl, v_txt, v_col in rows:
        draw.line((1000, ry + r_step - 2, W - 48, ry + r_step - 2), fill=(26, 38, 62, 220), width=1)
        draw.text((1004, ry + 3), k_lbl, fill=TXT_DIM, font=f_tbl)
        draw.text((1268, ry + 3), v_txt[:46], fill=v_col, font=f_tbl_b)
        ry += r_step

    img.save(output_path, format="PNG", optimize=True)
    return output_path


# ==============================================================================
# Live Runner (:8766 orchestration + bounded 60Hz 0%-HUD clip rotation)
# ==============================================================================

def _detect_v41_nav_cond8(status_obj: Optional[Dict[str, Any]]) -> bool:
    """Return True when /api/v3/status reports V4.1 nav_cond8 capability (`caps.navCond8 == true`)."""
    if not isinstance(status_obj, dict):
        return False
    caps = status_obj.get("caps")
    if isinstance(caps, dict) and caps.get("navCond8") is True:
        return True
    cfg = status_obj.get("config")
    if isinstance(cfg, dict):
        cfg_caps = cfg.get("caps")
        if isinstance(cfg_caps, dict) and cfg_caps.get("navCond8") is True:
            return True
    return False


def _resolve_hybrid_takeover_act_conf(
    cli_takeover_act_conf: Optional[float],
    v41_nav_cond8: bool = False,
) -> float:
    """Resolve Hybrid takeoverActConf: explicit CLI value wins; else 0.48 for V4.1 navCond8, 0.60 for V4.0."""
    if cli_takeover_act_conf is not None:
        return round(float(cli_takeover_act_conf), 4)
    return 0.48 if v41_nav_cond8 else 0.60


def _build_driving_overrides_payload(
    cur_ov: Optional[Dict[str, Any]],
    hybrid_gf: bool = False,
    takeover_act_conf: Optional[float] = None,
    takeover_ood_conf: float = 0.35,
    v41_nav_cond8: bool = False,
) -> Tuple[Dict[str, Any], str, float, float]:
    """Build merged /api/v3/fsm/overrides payload for default 100% SF (1.01/1.01) or --hybrid-gf (V4.0 0.60/0.35, V4.1 navCond8 0.48/0.35 + v41NavCondActive)."""
    driving_mode = "hybrid_gf_sf" if hybrid_gf else "sf_100pct"
    v41_active = bool(hybrid_gf and v41_nav_cond8)
    resolved_act = _resolve_hybrid_takeover_act_conf(takeover_act_conf, v41_nav_cond8=v41_nav_cond8)
    eff_act = resolved_act if hybrid_gf else 1.01
    eff_ood = round(float(takeover_ood_conf), 4) if hybrid_gf else 1.01
    ov_body: Dict[str, Any] = {}
    if isinstance(cur_ov, dict):
        for k, v in cur_ov.items():
            if k not in ("ok", "minimalFSM"):
                ov_body[k] = json.loads(json.dumps(v))
    ov_body["v41NavCondActive"] = v41_active
    node_params = ov_body.setdefault("nodeParams", {})
    if isinstance(node_params, dict):
        for k in ("opt_a_toggle_shield", "opt_a_driving_shield"):
            sub = node_params.setdefault(k, {})
            if isinstance(sub, dict):
                sub["takeoverActConf"] = eff_act
                sub["takeoverOodConf"] = eff_ood
                sub["v41NavCondActive"] = v41_active
    return ov_body, driving_mode, eff_act, eff_ood


def _ensure_100pct_sf_and_main_loop(
    base_url: str,
    hotload_manifest: bool = True,
    hybrid_gf: bool = False,
    takeover_act_conf: Optional[float] = None,
    takeover_ood_conf: float = 0.35,
    v41_nav_cond8: Optional[bool] = None,
    entry_skill: str = "main_loop",
    entry_cfg: Optional[Dict[str, Any]] = None,
    http_fn: Any = _http_json,
) -> Dict[str, Any]:
    clean_entry_skill = str(entry_skill or "main_loop").strip() or "main_loop"
    clean_entry_cfg: Dict[str, Any] = dict(entry_cfg) if isinstance(entry_cfg, dict) else {}
    if v41_nav_cond8 is None:
        st_cap, v3_cap = http_fn(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        v41_nav_cond8 = _detect_v41_nav_cond8(v3_cap if st_cap == 200 else None)
    v41_active = bool(hybrid_gf and v41_nav_cond8)
    driving_mode = "hybrid_gf_sf" if hybrid_gf else "sf_100pct"
    resolved_act = _resolve_hybrid_takeover_act_conf(takeover_act_conf, v41_nav_cond8=bool(v41_nav_cond8))
    eff_act = resolved_act if hybrid_gf else 1.01
    eff_ood = round(float(takeover_ood_conf), 4) if hybrid_gf else 1.01
    report: Dict[str, Any] = {
        "ok": True,
        "entrySkill": clean_entry_skill,
        "entryCfg": clean_entry_cfg,
        "drivingMode": driving_mode,
        "v41NavCondActive": v41_active,
        "takeoverActConf": eff_act,
        "takeoverOodConf": eff_ood,
        "steps": [],
    }

    # 1. Ensure autoStartMinimalFSM + defaultMinimalFSMEntrySkill = clean_entry_skill
    st, res = http_fn(
        f"{base_url}/api/v3/config",
        method="POST",
        body={"autoStartMinimalFSM": True, "defaultMinimalFSMEntrySkill": clean_entry_skill},
        timeout=3.0,
    )
    report["steps"].append({"step": "config", "entrySkill": clean_entry_skill, "status": st, "ok": bool(res.get("ok"))})

    # 2. Merge & enforce driving mode overrides (default 100% SF 1.01/1.01, or --hybrid-gf Hybrid 2.0/2.5 thresholds)
    st_get, cur_ov = http_fn(f"{base_url}/api/v3/fsm/overrides", method="GET", timeout=3.0)
    ov_body, driving_mode, eff_act, eff_ood = _build_driving_overrides_payload(
        cur_ov if (st_get == 200 and isinstance(cur_ov, dict)) else None,
        hybrid_gf=hybrid_gf,
        takeover_act_conf=takeover_act_conf,
        takeover_ood_conf=takeover_ood_conf,
        v41_nav_cond8=bool(v41_nav_cond8),
    )
    st_post, res_ov = http_fn(f"{base_url}/api/v3/fsm/overrides", method="POST", body=ov_body, timeout=3.0)
    report["steps"].append(
        {
            "step": "overrides_hybrid_gf_sf" if hybrid_gf else "overrides_100pct_sf",
            "drivingMode": driving_mode,
            "v41NavCondActive": v41_active,
            "takeoverActConf": eff_act,
            "takeoverOodConf": eff_ood,
            "status": st_post,
            "ok": bool(res_ov.get("ok")),
        }
    )

    # 3. Optional hot-load from config/fsm/fsm_bundle_manifest.json if present (overriding entrySkill + entryCfg cleanly!)
    if hotload_manifest and BUNDLE_MANIFEST_PATH.exists():
        manifest = _load_json_safe(BUNDLE_MANIFEST_PATH, {})
        if isinstance(manifest, dict):
            req_body = manifest.get("hotReloadRequestBody")
            if isinstance(req_body, dict) and isinstance(req_body.get("scriptPaths"), list) and req_body["scriptPaths"]:
                load_body = dict(req_body)
                load_body["entrySkill"] = clean_entry_skill
                if clean_entry_cfg:
                    load_body["entryCfg"] = clean_entry_cfg
                st_ld, res_ld = http_fn(
                    f"{base_url}/api/v3/fsm/load",
                    method="POST",
                    body=load_body,
                    timeout=4.0,
                )
                report["steps"].append({
                    "step": "hotload_manifest",
                    "entrySkill": clean_entry_skill,
                    "hasEntryCfg": bool(clean_entry_cfg),
                    "status": st_ld,
                    "ok": bool(res_ld.get("ok")),
                    "scripts": len(load_body["scriptPaths"]),
                })
            elif isinstance(manifest.get("scriptPaths"), list) and manifest["scriptPaths"]:
                load_body: Dict[str, Any] = {
                    "entrySkill": clean_entry_skill,
                    "scriptPaths": list(manifest["scriptPaths"]),
                    "active": True,
                    "dryRun": False,
                }
                if clean_entry_cfg:
                    load_body["entryCfg"] = clean_entry_cfg
                st_ld, res_ld = http_fn(
                    f"{base_url}/api/v3/fsm/load",
                    method="POST",
                    body=load_body,
                    timeout=4.0,
                )
                report["steps"].append({
                    "step": "hotload_manifest",
                    "entrySkill": clean_entry_skill,
                    "hasEntryCfg": bool(clean_entry_cfg),
                    "status": st_ld,
                    "ok": bool(res_ld.get("ok")),
                    "scripts": len(load_body["scriptPaths"]),
                })

    return report


def _auto_heal_halted_fsm(
    base_url: str,
    *,
    was_ai_running: bool,
    no_hotload: bool,
    hybrid_gf: bool = False,
    takeover_act_conf: Optional[float] = None,
    takeover_ood_conf: float = 0.35,
    v41_nav_cond8: Optional[bool] = None,
    entry_skill: str = "main_loop",
    entry_cfg: Optional[Dict[str, Any]] = None,
    http_fn: Any = _http_json,
    sleep_fn: Any = time.sleep,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Actually restart a K5/K2-halted MinimalFSM run cleanly (fixing E359 `#3171/#3173` no-op!).
    Root cause in `NativeChiakiSession.swift:1339`: `startAI()` early-returns if `isAIRunning == true`.
    When `--no-hotload` is set (so `/api/v3/fsm/load` is skipped), posting `start_ai` alone left
    `minimalFSM.isActive == false` indefinitely. Calling `stop_ai` -> brief 0.35s settle -> `start_ai`
    cleanly invokes `minimalFSM.activateCurrentScript()` on the already-loaded in-memory bundle without
    overwriting it from disk, clearing `emergencyStop`/`stopReason` and resuming `main_loop`!
    """
    heal_rep = _ensure_100pct_sf_and_main_loop(
        base_url,
        hotload_manifest=(not no_hotload),
        hybrid_gf=hybrid_gf,
        takeover_act_conf=takeover_act_conf,
        takeover_ood_conf=takeover_ood_conf,
        v41_nav_cond8=v41_nav_cond8,
        entry_skill=entry_skill,
        entry_cfg=entry_cfg,
        http_fn=http_fn,
    )

    restart_method = "start_ai"
    need_stop_bounce = False
    if was_ai_running:
        if no_hotload:
            need_stop_bounce = True
        else:
            st_chk, fsm_chk = http_fn(f"{base_url}/api/v3/fsm/status", method="GET", timeout=2.0)
            hotload_active = (
                st_chk == 200
                and isinstance(fsm_chk, dict)
                and fsm_chk.get("active") is True
                and fsm_chk.get("emergencyStop") is not True
                and not str(fsm_chk.get("stopReason") or "").strip()
            )
            if hotload_active:
                restart_method = "hotload_reactivated"
            else:
                need_stop_bounce = True

    if need_stop_bounce:
        restart_method = "stop_ai+start_ai"
        st_stop, res_stop = http_fn(f"{base_url}/api/action", method="POST", body={"action": "stop_ai"}, timeout=4.0)
        heal_rep["steps"].append({"step": "stop_ai_for_restart", "status": st_stop, "ok": bool(res_stop.get("ok"))})
        sleep_fn(0.35)
        st_start, res_start = http_fn(f"{base_url}/api/action", method="POST", body={"action": "start_ai"}, timeout=4.0)
        heal_rep["steps"].append({"step": "start_ai_after_stop", "status": st_start, "ok": bool(res_start.get("ok"))})
    elif not was_ai_running:
        st_start, res_start = http_fn(f"{base_url}/api/action", method="POST", body={"action": "start_ai"}, timeout=4.0)
        heal_rep["steps"].append({"step": "start_ai", "status": st_start, "ok": bool(res_start.get("ok"))})

    st_fsm, fsm_after = http_fn(f"{base_url}/api/v3/fsm/status", method="GET", timeout=2.0)
    fsm_out = fsm_after if (st_fsm == 200 and isinstance(fsm_after, dict)) else {}
    heal_rep["restartMethod"] = restart_method
    heal_rep["restartedActive"] = bool(fsm_out.get("active") is True and fsm_out.get("emergencyStop") is not True)
    heal_rep["postStopReason"] = str(fsm_out.get("stopReason") or "")
    return heal_rep, fsm_out


def _next_epoch_id(history_path: Path) -> int:
    hist = _load_json_safe(history_path, [])
    if isinstance(hist, dict):
        hist = hist.get("epochs") or []
    if not isinstance(hist, list) or not hist:
        return 1
    return max(_safe_int(e.get("epochId"), 0) for e in hist if isinstance(e, dict)) + 1


def _load_history_list(history_path: Path) -> List[Dict[str, Any]]:
    raw = _load_json_safe(history_path, [])
    if isinstance(raw, dict):
        raw = raw.get("epochs") or []
    return [e for e in raw if isinstance(e, dict)] if isinstance(raw, list) else []


def _extract_stream_frame_id(v3_data: Dict[str, Any]) -> Optional[int]:
    """Extract monotonically increasing Chiaki/S0 frameId from /api/v3/status (top-level or nested v3Telemetry)."""
    if not isinstance(v3_data, dict):
        return None
    for cand in (
        v3_data.get("frameId"),
        (v3_data.get("v3Telemetry") or {}).get("frameId") if isinstance(v3_data.get("v3Telemetry"), dict) else None,
        (v3_data.get("v3WorldModel") or {}).get("frameId") if isinstance(v3_data.get("v3WorldModel"), dict) else None,
    ):
        if cand is not None:
            val = _safe_int(cand, -1)
            if val >= 0:
                return val
    return None


class StreamFreezeTracker:
    """Detects silent Chiaki Remote Play video freezes where connected==True but frameId stops advancing (>= 12s)."""

    def __init__(self, stale_threshold_sec: float = 12.0) -> None:
        self.stale_threshold_sec = max(4.0, float(stale_threshold_sec))
        self.last_frame_id: Optional[int] = None
        self.stale_sec: float = 0.0

    def reset(self) -> None:
        self.last_frame_id = None
        self.stale_sec = 0.0

    def update(self, v3_data: Dict[str, Any], dt: float) -> Tuple[bool, Optional[int], float]:
        if not isinstance(v3_data, dict) or v3_data.get("connected") is not True:
            self.reset()
            return False, None, 0.0
        fid = _extract_stream_frame_id(v3_data)
        if fid is not None:
            if self.last_frame_id is not None and fid == self.last_frame_id:
                self.stale_sec += max(0.0, float(dt))
            else:
                self.last_frame_id = fid
                self.stale_sec = 0.0
        elif "streamFPS" in v3_data and _safe_float(v3_data.get("streamFPS"), -1.0) == 0.0:
            self.stale_sec += max(0.0, float(dt))
        else:
            self.stale_sec = 0.0
        return (self.stale_sec >= self.stale_threshold_sec), fid, self.stale_sec


def _detect_chiaki_rp_crash(base_url: str) -> Tuple[bool, str]:
    """Query /api/status for PS5 console-side Remote Play daemon crash ('Remote Play on Console has crashed')."""
    st, data = _http_json(f"{base_url}/api/status", method="GET", timeout=2.0)
    if st != 200 or not isinstance(data, dict):
        return False, ""
    err = str(data.get("errorMessage") or "")
    err_low = err.lower()
    is_crash = ("remote play on console has crashed" in err_low) or ("rp_crash" in err_low)
    return is_crash, err


def _attempt_chiaki_reconnect(base_url: str, reason: str = "disconnected") -> Dict[str, Any]:
    """Overnight self-healing: disconnect -> 2s -> connect to recover dropped or frozen-frameId PS5 Remote Play cleanly."""
    t0 = time.monotonic()
    st_pre, v3_pre = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
    fid_before = _extract_stream_frame_id(v3_pre) if st_pre == 200 else None
    st_d, _ = _http_json(f"{base_url}/api/action", method="POST", body={"action": "disconnect"}, timeout=4.0)
    time.sleep(2.0)
    st_c, _ = _http_json(f"{base_url}/api/action", method="POST", body={"action": "connect"}, timeout=5.0)
    reconnected = False
    rp_crashed = False
    err_msg = ""
    fid_after: Optional[int] = None
    stream_advancing = False
    for poll_idx in range(12):
        time.sleep(0.6)
        st_s, v3 = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        if st_s == 200 and bool(v3.get("connected", False)):
            reconnected = True
            fid_after = _extract_stream_frame_id(v3)
            sfps = _safe_float(v3.get("streamFPS"), -1.0)
            if (fid_after is not None and (fid_before is None or fid_after != fid_before)) or sfps > 0.5:
                stream_advancing = True
                break
            if poll_idx >= 4:
                break
        elif poll_idx >= 2:
            rp_crashed, err_msg = _detect_chiaki_rp_crash(base_url)
            if rp_crashed:
                break
    if not reconnected and not rp_crashed:
        rp_crashed, err_msg = _detect_chiaki_rp_crash(base_url)
    return {
        "ok": reconnected and (stream_advancing or fid_before is None),
        "connected": reconnected,
        "streamAdvancing": stream_advancing,
        "frameIdBefore": fid_before,
        "frameIdAfter": fid_after,
        "rpCrashed": rp_crashed,
        "errorMessage": err_msg,
        "reason": reason,
        "disconnectStatus": st_d,
        "connectStatus": st_c,
        "elapsedSec": round(time.monotonic() - t0, 2),
    }


def _is_clean_gameplay_status(v3: Dict[str, Any]) -> bool:
    s1 = str(v3.get("s1State") or "").lower()
    active = [str(x).lower() for x in (v3.get("s1ActiveStates") or [])]
    if any(k in active for k in ("is_menu", "is_map", "is_pause", "is_loading", "is_cutscene")):
        return False
    return s1 in ("on_foot", "in_vehicle", "in_water")


def _is_menu_or_pause_status(v3: Dict[str, Any]) -> bool:
    s1 = str(v3.get("s1State") or "").lower()
    active = [str(x).lower() for x in (v3.get("s1ActiveStates") or [])]
    return s1 in ("menu", "map", "pause", "menu_persisted") or any(
        k in active for k in ("is_menu", "is_map", "is_pause")
    )


def _ensure_clean_gameplay_before_slot_load(
    base_url: str,
    max_circle_taps: int = 4,
    max_options_taps: int = 2,
    tap_sleep_sec: float = 0.85,
    http_fn: Any = _http_json,
    sleep_fn: Any = time.sleep,
) -> Dict[str, Any]:
    """#1957 Pre-load menu exit: exit ANY Pause/Map menu via safe circle/options taps until clean gameplay (on_foot/in_vehicle/in_water).
    Unlike _safe_exit_pause_menu_if_needed, does NOT preserve '給點顏色噴漆店' OCR because Pause Map POI legends contain that token
    and load_ai_slot is intentionally loading a fresh read-only AI fixture slot (NEVER presses cross/save!)."""
    circle_taps = 0
    options_taps = 0
    last_state = "unknown"
    total_steps = max_circle_taps + max_options_taps + 1
    for step_idx in range(total_steps):
        st, v3 = http_fn(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        if st != 200 or not isinstance(v3, dict) or not v3.get("connected", False):
            return {
                "ok": False,
                "state": "disconnected",
                "circleTaps": circle_taps,
                "optionsTaps": options_taps,
            }
        last_state = str(v3.get("s1State") or "unknown").lower()
        if _is_clean_gameplay_status(v3):
            return {
                "ok": True,
                "state": last_state,
                "circleTaps": circle_taps,
                "optionsTaps": options_taps,
            }
        if step_idx >= max_circle_taps + max_options_taps:
            break
        if _is_menu_or_pause_status(v3):
            if circle_taps < max_circle_taps:
                btn = "circle"
                circle_taps += 1
            elif options_taps < max_options_taps:
                btn = "options"
                options_taps += 1
            else:
                break
            http_fn(
                f"{base_url}/api/control",
                method="POST",
                body={"buttons": [btn], "duration": 0.14},
                timeout=2.5,
            )
        sleep_fn(tap_sleep_sec)
    return {
        "ok": False,
        "state": last_state or "menu_persisted",
        "circleTaps": circle_taps,
        "optionsTaps": options_taps,
    }


def _wait_for_ai_slot_load_complete(
    base_url: str,
    min_wait_sec: float = 14.0,
    max_wait_sec: float = 34.0,
    poll_interval_sec: float = 1.0,
    http_fn: Any = _http_json,
    sleep_fn: Any = time.sleep,
    clock_fn: Any = time.monotonic,
) -> Dict[str, Any]:
    """Wait for async POST /api/v3/fixture/load_ai_slot macro + loading screen to finish cleanly before any circle taps."""
    t0 = clock_fn()
    saw_menu_or_loading = False
    saw_loading = False
    gameplay_streak = 0
    last_s1 = "unknown"
    while True:
        elapsed = clock_fn() - t0
        st, v3 = http_fn(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        if st == 200 and isinstance(v3, dict):
            s1 = str(v3.get("s1State") or "unknown").lower()
            active = [str(x).lower() for x in (v3.get("s1ActiveStates") or [])]
            last_s1 = s1
            if s1 in ("loading", "cutscene") or any(k in active for k in ("is_loading", "is_cutscene")):
                saw_loading = True
                saw_menu_or_loading = True
                gameplay_streak = 0
            elif s1 in ("menu", "map", "pause") or any(k in active for k in ("is_menu", "is_map", "is_pause")):
                saw_menu_or_loading = True
                gameplay_streak = 0
            elif s1 in ("on_foot", "in_vehicle", "in_water"):
                if elapsed >= min_wait_sec:
                    gameplay_streak += 1
                    if gameplay_streak >= 2:
                        return {
                            "ok": True,
                            "settled": True,
                            "elapsedSec": round(elapsed, 2),
                            "s1State": last_s1,
                            "sawMenuOrLoading": saw_menu_or_loading,
                            "sawLoading": saw_loading,
                        }
            else:
                gameplay_streak = 0
        if elapsed >= max_wait_sec:
            return {
                "ok": False,
                "settled": False,
                "elapsedSec": round(elapsed, 2),
                "s1State": last_s1,
                "sawMenuOrLoading": saw_menu_or_loading,
                "sawLoading": saw_loading,
            }
        sleep_fn(poll_interval_sec)


def _load_ai_slot_with_verify(
    base_url: str,
    slot: int,
    epoch_id: int = 0,
    min_wait_sec: float = 14.0,
    max_wait_sec: float = 34.0,
    poll_interval_sec: float = 1.0,
    tap_sleep_sec: float = 0.85,
    retry_suspicious_sec: float = 20.0,
    http_fn: Any = _http_json,
    sleep_fn: Any = time.sleep,
    clock_fn: Any = time.monotonic,
) -> Dict[str, Any]:
    """#1957 Hardened read-only AI slot loader:
    1) Exits any Pause/Map menu via safe circle/options taps until clean gameplay (on_foot/in_vehicle/in_water).
    2) Triggers POST /api/v3/fixture/load_ai_slot and waits for settle.
    3) If settle finishes in < 20.0s without a real loading screen (or fails to settle), ensures clean gameplay and retries ONCE!"""
    if not (2 <= int(slot) <= 6):
        return {"ok": False, "error": f"forbidden_slot_{slot}", "attempts": 0, "retried": False}

    pre_exit = _ensure_clean_gameplay_before_slot_load(
        base_url,
        tap_sleep_sec=tap_sleep_sec,
        http_fn=http_fn,
        sleep_fn=sleep_fn,
    )
    print(f"[epoch {epoch_id:02d}] load_ai_slot pre-exit: {json.dumps(pre_exit)}")

    st_slot, res_slot = http_fn(
        f"{base_url}/api/v3/fixture/load_ai_slot",
        method="POST",
        body={"slot": int(slot)},
        timeout=10.0,
    )
    print(f"[epoch {epoch_id:02d}] load_ai_slot({slot}) attempt 1 -> HTTP {st_slot} ok={res_slot.get('ok')}")
    settle_rep: Dict[str, Any] = {}
    if st_slot == 200 and res_slot.get("ok"):
        settle_rep = _wait_for_ai_slot_load_complete(
            base_url,
            min_wait_sec=min_wait_sec,
            max_wait_sec=max_wait_sec,
            poll_interval_sec=poll_interval_sec,
            http_fn=http_fn,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        print(f"[epoch {epoch_id:02d}] load_ai_slot settle (attempt 1): {json.dumps(settle_rep)}")

    # #1957 Post-Load Sanity Check: if settled in < 20.0s without a real loading screen (or failed to settle), retry ONCE!
    elapsed1 = float(settle_rep.get("elapsedSec") or 0.0)
    saw_loading1 = bool(settle_rep.get("sawLoading", False))
    settled1 = bool(settle_rep.get("settled", False))
    needs_retry = (st_slot == 200 and bool(res_slot.get("ok"))) and (
        (not settled1) or (elapsed1 < retry_suspicious_sec and not saw_loading1)
    )

    retried = False
    retry_pre_exit: Optional[Dict[str, Any]] = None
    retry_settle: Optional[Dict[str, Any]] = None
    if needs_retry:
        retried = True
        print(
            f"[epoch {epoch_id:02d}] load_ai_slot({slot}) suspicious settle "
            f"(settled={settled1}, elapsedSec={elapsed1:.2f}s < {retry_suspicious_sec:.1f}s, sawLoading={saw_loading1}) -> retrying ONCE after clean gameplay check"
        )
        retry_pre_exit = _ensure_clean_gameplay_before_slot_load(
            base_url,
            tap_sleep_sec=tap_sleep_sec,
            http_fn=http_fn,
            sleep_fn=sleep_fn,
        )
        print(f"[epoch {epoch_id:02d}] load_ai_slot retry pre-exit: {json.dumps(retry_pre_exit)}")
        st_r, res_r = http_fn(
            f"{base_url}/api/v3/fixture/load_ai_slot",
            method="POST",
            body={"slot": int(slot)},
            timeout=10.0,
        )
        print(f"[epoch {epoch_id:02d}] load_ai_slot({slot}) attempt 2 -> HTTP {st_r} ok={res_r.get('ok')}")
        if st_r == 200 and res_r.get("ok"):
            retry_settle = _wait_for_ai_slot_load_complete(
                base_url,
                min_wait_sec=min_wait_sec,
                max_wait_sec=max_wait_sec,
                poll_interval_sec=poll_interval_sec,
                http_fn=http_fn,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            print(f"[epoch {epoch_id:02d}] load_ai_slot settle (attempt 2): {json.dumps(retry_settle)}")

    final_settle = retry_settle if retry_settle is not None else settle_rep
    return {
        "ok": bool(final_settle.get("settled", False)),
        "slot": int(slot),
        "attempts": 2 if retried else 1,
        "retried": retried,
        "preExit": pre_exit,
        "settle": settle_rep,
        "retryPreExit": retry_pre_exit,
        "retrySettle": retry_settle,
    }


def _fetch_frame_jpeg(base_url: str, timeout: float = 1.5) -> Optional[bytes]:
    """Best-effort read-only GET /api/frame.jpg for dry-land frame verification (never raises)."""
    req = urllib.request.Request(f"{base_url.rstrip('/')}/api/frame.jpg", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if int(resp.status) == 200:
                data = resp.read()
                return data if data else None
    except Exception:
        return None
    return None


def _inspect_frame_for_dry_land(jpeg_bytes: Optional[bytes]) -> Dict[str, Any]:
    """Verify a JPEG frame is neither a black loading fade nor an ocean-water swim view."""
    if not jpeg_bytes:
        return {"checked": False, "ok": True, "reason": "no_frame_bytes"}
    try:
        from PIL import Image

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            rgb = im.convert("RGB").resize((64, 36))
            raw = rgb.tobytes()
        pixels = [(raw[i], raw[i + 1], raw[i + 2]) for i in range(0, len(raw), 3)]
        n_total = len(pixels)
        if n_total == 0:
            return {"checked": False, "ok": True, "reason": "empty_frame"}
        lumas = [0.299 * r + 0.587 * g + 0.114 * b for (r, g, b) in pixels]
        mean_luma = sum(lumas) / n_total
        var_luma = sum((lv - mean_luma) ** 2 for lv in lumas) / n_total
        std_luma = math.sqrt(max(0.0, var_luma))
        if mean_luma < 12.0 and std_luma < 8.0:
            return {
                "checked": True,
                "ok": False,
                "reason": "frame_black_fade",
                "meanLuma": round(mean_luma, 2),
                "stdLuma": round(std_luma, 2),
            }
        # Lower 55% of frame (y >= 16 on 64x36): reject dominant tropical blue/teal ocean water
        lower_px = pixels[16 * 64 :]
        water_px = sum(1 for (r, g, b) in lower_px if b >= 60 and (b - r) >= 18 and (g - r) >= 6)
        water_blue_frac = water_px / max(1, len(lower_px))
        if water_blue_frac >= 0.55:
            return {
                "checked": True,
                "ok": False,
                "reason": "frame_ocean_water",
                "meanLuma": round(mean_luma, 2),
                "stdLuma": round(std_luma, 2),
                "waterBlueFrac": round(water_blue_frac, 3),
            }
        return {
            "checked": True,
            "ok": True,
            "reason": "frame_dry_ok",
            "meanLuma": round(mean_luma, 2),
            "stdLuma": round(std_luma, 2),
            "waterBlueFrac": round(water_blue_frac, 3),
        }
    except Exception as exc:
        return {"checked": False, "ok": True, "reason": f"frame_decode_skipped:{type(exc).__name__}"}


def _is_dry_land_status(v3: Dict[str, Any]) -> Tuple[bool, str]:
    """Strictly verify /api/v3/status represents live dry-land gameplay (NOT water, NOT loading splash, NOT pause/menu)."""
    if not isinstance(v3, dict) or v3.get("connected") is False:
        return False, "disconnected"
    s1 = str(v3.get("s1State") or "unknown").lower()
    active = [str(x).lower() for x in (v3.get("s1ActiveStates") or [])]
    if s1 in ("loading", "cutscene") or any(k in active for k in ("is_loading", "is_cutscene")):
        return False, f"still_{s1 or 'loading'}"
    if s1 in ("menu", "map", "pause") or any(k in active for k in ("is_menu", "is_map", "is_pause")):
        return False, f"still_menu_{s1}"
    water_frac = _safe_float(v3.get("waterFrac"), 0.0)
    if s1 in ("in_water", "water") or ("is_in_water" in active and water_frac >= 0.20) or water_frac >= 0.35:
        return False, "still_in_water"
    ocr_lines = [str(x) for x in (v3.get("v3LiveOCRSample") or [])]
    ocr_joined = " ".join(ocr_lines).lower()
    ocr_compact = re.sub(r"\s+", "", ocr_joined)
    if any(tok in ocr_compact for tok in WATER_SWIM_OCR_TOKENS):
        return False, "ocr_swim_prompt"
    if any(tok in ocr_joined or tok in ocr_compact for tok in LOADING_SPLASH_OCR_TOKENS):
        return False, "ocr_loading_splash"
    if v3.get("minimapVisible") is False:
        return False, "minimap_hidden_loading"
    if s1 not in ("on_foot", "in_vehicle"):
        return False, f"non_gameplay_{s1}"
    return True, f"dry_{s1}"


def _verify_dry_land_after_slot_load(
    base_url: str,
    required_streak: int = 2,
    max_wait_sec: float = 25.0,
    poll_interval_sec: float = 1.0,
    http_fn: Any = _http_json,
    sleep_fn: Any = time.sleep,
    clock_fn: Any = time.monotonic,
    frame_bytes_fn: Any = None,
) -> Dict[str, Any]:
    """Poll status + OCR + optional JPEG frame until genuine dry-land gameplay persists for required_streak polls."""
    t0 = clock_fn()
    dry_streak = 0
    last_reason = "not_checked"
    last_s1 = "unknown"
    last_water_frac = 0.0
    last_frame_check: Dict[str, Any] = {"checked": False, "ok": True, "reason": "not_requested"}
    while True:
        elapsed = clock_fn() - t0
        st, v3 = http_fn(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        if st == 200 and isinstance(v3, dict):
            last_s1 = str(v3.get("s1State") or "unknown").lower()
            last_water_frac = _safe_float(v3.get("waterFrac"), 0.0)
            status_ok, status_reason = _is_dry_land_status(v3)
            if status_ok:
                frame_ok = True
                if frame_bytes_fn is not None:
                    f_bytes = frame_bytes_fn(base_url)
                    last_frame_check = _inspect_frame_for_dry_land(f_bytes)
                    frame_ok = bool(last_frame_check.get("ok", True))
                if frame_ok:
                    dry_streak += 1
                    last_reason = status_reason
                    if dry_streak >= max(1, int(required_streak)):
                        return {
                            "ok": True,
                            "dryLandVerified": True,
                            "reason": last_reason,
                            "s1State": last_s1,
                            "waterFrac": round(last_water_frac, 3),
                            "streak": dry_streak,
                            "frameCheck": last_frame_check,
                            "elapsedSec": round(elapsed, 2),
                        }
                else:
                    dry_streak = 0
                    last_reason = str(last_frame_check.get("reason") or "frame_rejected")
            else:
                dry_streak = 0
                last_reason = status_reason
        else:
            dry_streak = 0
            last_reason = f"status_http_{st}"
        if elapsed >= max_wait_sec:
            return {
                "ok": False,
                "dryLandVerified": False,
                "reason": last_reason,
                "s1State": last_s1,
                "waterFrac": round(last_water_frac, 3),
                "streak": dry_streak,
                "frameCheck": last_frame_check,
                "elapsedSec": round(elapsed, 2),
            }
        sleep_fn(poll_interval_sec)


def _maybe_handle_water_trap_reload(
    base_url: str,
    engine: EpochScoreEngine,
    v3_data: Dict[str, Any],
    st_v3: int,
    *,
    epoch_id: int = 0,
    now_monotonic: float = 0.0,
    remaining_epoch_sec: float = 999.0,
    reload_count: int = 0,
    last_reload_monotonic: float = -999.0,
    slot: int = WATER_TRAP_RELOAD_SLOT,
    trigger_water_sec: float = WATER_TRAP_RELOAD_SEC,
    max_reloads: int = WATER_TRAP_RELOAD_MAX_PER_EPOCH,
    cooldown_sec: float = WATER_TRAP_RELOAD_COOLDOWN_SEC,
    min_remaining_sec: float = WATER_TRAP_RELOAD_MIN_REMAINING_SEC,
    load_min_wait_sec: float = 14.0,
    load_max_wait_sec: float = 42.0,
    dry_verify_max_wait_sec: float = 25.0,
    poll_interval_sec: float = 1.0,
    tap_sleep_sec: float = 0.85,
    pause_settle_sec: float = 0.4,
    retry_suspicious_sec: float = 20.0,
    http_fn: Any = _http_json,
    sleep_fn: Any = time.sleep,
    clock_fn: Any = time.monotonic,
    frame_bytes_fn: Any = _fetch_frame_jpeg,
    stop_clip_fn: Any = None,
    start_clip_fn: Any = None,
    ensure_fsm_fn: Any = None,
    stop_flag: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """#2577 Safe Water-Trap Auto-Reload Watchdog:
    1) Lets FSM swim_to_shore_sf attempt natural water escape for up to trigger_water_sec (45.0s).
    2) If STILL trapped in real water at >= 45.0s (within max_reloads=2 & cooldown_sec=60.0s):
       - Stops current clip chunk cleanly,
       - Pauses AI (stop_ai + /api/control/release),
       - Triggers strictly read-only load_ai_slot(2) (NEVER saves, NEVER slot 1 or >= 7),
       - Verifies genuinely back on dry land via status/OCR/frame before resuming AI,
       - Logs explicit water_reload_slot2 event on scoreboard timeline & resumes AI cleanly."""
    if not (2 <= int(slot) <= 6):
        return {"triggered": False, "ok": False, "reason": f"forbidden_slot_{slot}", "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}
    if stop_flag and stop_flag.get("stop"):
        return {"triggered": False, "ok": True, "reason": "stop_requested", "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}
    if st_v3 != 200 or not isinstance(v3_data, dict) or v3_data.get("connected") is not True:
        return {"triggered": False, "ok": True, "reason": "not_connected", "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}
    water_sec_now = float(engine._water_cont_sec)
    if water_sec_now < float(trigger_water_sec):
        return {"triggered": False, "ok": True, "reason": "below_water_threshold", "waterSec": round(water_sec_now, 2), "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}
    if int(reload_count) >= int(max_reloads):
        return {"triggered": False, "ok": True, "reason": "max_reloads_reached", "waterSec": round(water_sec_now, 2), "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}
    if (float(now_monotonic) - float(last_reload_monotonic)) < float(cooldown_sec):
        return {"triggered": False, "ok": True, "reason": "cooldown_active", "waterSec": round(water_sec_now, 2), "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}
    if float(remaining_epoch_sec) < float(min_remaining_sec):
        return {"triggered": False, "ok": True, "reason": "epoch_ending_soon", "waterSec": round(water_sec_now, 2), "reloadCount": reload_count, "lastReloadMonotonic": last_reload_monotonic}

    t_reload_start = clock_fn()
    if stop_clip_fn is not None:
        try:
            stop_clip_fn()
        except Exception as exc:
            print(f"[epoch {epoch_id:02d}] water_reload stop_clip error: {exc}", file=sys.stderr)

    # 1) Pause AI + release all held controller buttons before read-only load_ai_slot(2)
    st_stop, res_stop = http_fn(f"{base_url}/api/action", method="POST", body={"action": "stop_ai"}, timeout=5.0)
    st_rel, res_rel = http_fn(f"{base_url}/api/control/release", method="POST", body={}, timeout=3.0)
    if pause_settle_sec > 0.0:
        sleep_fn(pause_settle_sec)

    # 2) Trigger strictly read-only load_ai_slot(slot) (Slots 2..6 ONLY — NEVER saves!)
    load_rep = _load_ai_slot_with_verify(
        base_url,
        int(slot),
        epoch_id=epoch_id,
        min_wait_sec=load_min_wait_sec,
        max_wait_sec=load_max_wait_sec,
        poll_interval_sec=poll_interval_sec,
        tap_sleep_sec=tap_sleep_sec,
        retry_suspicious_sec=retry_suspicious_sec,
        http_fn=http_fn,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
    )

    # 3) Verify genuinely back on dry land via status + OCR + frame (reject water & loading splash!)
    dry_rep = _verify_dry_land_after_slot_load(
        base_url,
        required_streak=2,
        max_wait_sec=dry_verify_max_wait_sec,
        poll_interval_sec=poll_interval_sec,
        http_fn=http_fn,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
        frame_bytes_fn=frame_bytes_fn,
    )

    t_reload_end = clock_fn()
    reload_elapsed = max(0.0, float(t_reload_end) - float(t_reload_start))
    engine.env_interrupt_sec += reload_elapsed
    detail = (
        f"slot={int(slot)} waterSec={water_sec_now:.1f}s "
        f"dryLand={bool(dry_rep.get('dryLandVerified'))} reason={dry_rep.get('reason')} "
        f"s1={dry_rep.get('s1State')} attempts={load_rep.get('attempts', 1)} elapsed={reload_elapsed:.1f}s"
    )
    engine.record_water_reload_slot2(slot=int(slot), water_sec=water_sec_now, detail=detail)

    # 4) Re-ensure clean FSM config & resume AI (unless SIGINT/SIGTERM requested stop!)
    resumed_ai = False
    ensure_rep: Optional[Dict[str, Any]] = None
    if not (stop_flag and stop_flag.get("stop")):
        if ensure_fsm_fn is not None:
            ensure_rep = ensure_fsm_fn()
        st_start, res_start = http_fn(f"{base_url}/api/action", method="POST", body={"action": "start_ai"}, timeout=5.0)
        resumed_ai = (st_start == 200 and bool(res_start.get("ok", True)))
        if start_clip_fn is not None and (float(remaining_epoch_sec) - reload_elapsed) >= 10.0:
            try:
                start_clip_fn("water_reload_slot2")
            except Exception as exc:
                print(f"[epoch {epoch_id:02d}] water_reload start_clip error: {exc}", file=sys.stderr)

    return {
        "triggered": True,
        "ok": bool(dry_rep.get("dryLandVerified", False)),
        "slot": int(slot),
        "waterSecBefore": round(water_sec_now, 2),
        "reloadCount": int(reload_count) + 1,
        "lastReloadMonotonic": float(t_reload_end),
        "reloadElapsedSec": round(reload_elapsed, 2),
        "stopAiStatus": st_stop,
        "releaseStatus": st_rel,
        "loadReport": load_rep,
        "dryLandReport": dry_rep,
        "ensureFsmReport": ensure_rep,
        "resumedAi": resumed_ai,
        "detail": detail,
    }


def _safe_exit_pause_menu_if_needed(base_url: str, max_taps: int = 3) -> Dict[str, Any]:
    """Overnight safeguard: safely exit accidental Pause/Map menu via circle tap before epoch start (NEVER touches Save!)."""
    taps = 0
    for _ in range(max_taps):
        st, v3 = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        if st != 200 or not v3.get("connected", False):
            return {"checked": True, "taps": taps, "state": "disconnected"}
        s1 = str(v3.get("s1State") or "").lower()
        active = [str(x).lower() for x in (v3.get("s1ActiveStates") or [])]
        ocr_joined = "".join(str(x) for x in (v3.get("v3LiveOCRSample") or []))
        if any(tok in ocr_joined for tok in ("給點顏色噴漆店", "存放的載具", "重新噴漆", "出售")):
            return {"checked": True, "taps": taps, "state": "paynspray_shop_preserved"}
        if s1 not in ("menu", "map") and "is_menu" not in active and "is_map" not in active:
            return {"checked": True, "taps": taps, "state": s1 or "clear"}
        # Safe circle back tap only — NEVER cross/confirm so 儲存遊戲 can never be touched!
        _http_json(
            f"{base_url}/api/control",
            method="POST",
            body={"buttons": ["circle"], "duration": 0.14},
            timeout=2.5,
        )
        taps += 1
        time.sleep(0.85)
    return {"checked": True, "taps": taps, "state": "menu_persisted"}


def run_live_epoch(args: argparse.Namespace) -> int:
    base_url = args.base_url.rstrip("/")
    epoch_id = args.epoch_id if args.epoch_id > 0 else _next_epoch_id(HISTORY_JSON_PATH)
    duration_sec = int(args.duration_sec)
    clip_chunk_sec = max(15, min(90, int(args.clip_chunk_sec)))

    if args.load_ai_slot is not None:
        if not (2 <= args.load_ai_slot <= 6):
            print(f"[ERROR] Forbidden save slot {args.load_ai_slot}! Only read-only AI Slots 2..6 allowed.", file=sys.stderr)
            return 2
        st_chk, v3_chk = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
        if st_chk == 200 and v3_chk.get("connected") is False:
            rc_slot = _attempt_chiaki_reconnect(base_url, reason="pre_slot_load_disconnected")
            print(f"[epoch {epoch_id:02d}] Pre-slot Chiaki RECONN: {json.dumps(rc_slot)}")
        _load_ai_slot_with_verify(base_url, int(args.load_ai_slot), epoch_id=epoch_id)

    hybrid_gf = bool(getattr(args, "hybrid_gf", False))
    cli_takeover_act_conf = getattr(args, "takeover_act_conf", None)
    takeover_ood_conf = float(getattr(args, "takeover_ood_conf", 0.35))
    entry_skill = str(getattr(args, "entry_skill", None) or "main_loop").strip() or "main_loop"
    entry_cfg_raw = getattr(args, "entry_cfg_json", None)
    entry_cfg: Dict[str, Any] = {}
    if entry_cfg_raw:
        try:
            parsed_cfg = json.loads(entry_cfg_raw)
        except Exception as exc:
            print(f"[ERROR] Invalid --entry-cfg-json: {exc}", file=sys.stderr)
            return 2
        if not isinstance(parsed_cfg, dict):
            print("[ERROR] --entry-cfg-json must decode to a JSON object (dict)", file=sys.stderr)
            return 2
        entry_cfg = parsed_cfg

    st_cap, v3_cap = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
    v41_nav_cond8 = _detect_v41_nav_cond8(v3_cap if st_cap == 200 else None)
    v41_nav_cond_active = bool(hybrid_gf and v41_nav_cond8)
    resolved_act_conf = _resolve_hybrid_takeover_act_conf(cli_takeover_act_conf, v41_nav_cond8=v41_nav_cond8)
    driving_mode = "hybrid_gf_sf" if hybrid_gf else "sf_100pct"
    eff_act_conf = resolved_act_conf if hybrid_gf else 1.01
    eff_ood_conf = round(takeover_ood_conf, 4) if hybrid_gf else 1.01

    engine = EpochScoreEngine(
        epoch_id=epoch_id,
        duration_sec=duration_sec,
        driving_mode=driving_mode,
        takeover_act_conf=eff_act_conf,
        takeover_ood_conf=eff_ood_conf,
        v41_nav_cond_active=v41_nav_cond_active,
        entry_skill=entry_skill,
        entry_cfg=entry_cfg,
    )
    stop_flag = {"stop": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    clip_active = False
    clip_chunk_idx = 0
    clip_started_monotonic = 0.0

    def _start_clip_chunk(reason_tag: str) -> None:
        nonlocal clip_active, clip_chunk_idx, clip_started_monotonic
        if args.no_clips:
            return
        clip_chunk_idx += 1
        label = f"epoch{epoch_id:02d}_c{clip_chunk_idx:02d}_{reason_tag}"
        st_c, res_c = _http_json(
            f"{base_url}/api/v3/clip/record",
            method="POST",
            body={
                "durationSec": float(clip_chunk_sec),
                "fps": 60,
                "label": label,
                "sampleMode": "epoch",
                "stepMode": False,
            },
            timeout=4.0,
        )
        if st_c == 200 and res_c.get("ok"):
            clip_active = True
            clip_started_monotonic = time.monotonic()
            engine.clips.append(
                {
                    "chunk": clip_chunk_idx,
                    "label": label,
                    "clipPath": str(res_c.get("clipPath") or ""),
                    "startedSec": round(engine.elapsed_sec, 1),
                    "reason": reason_tag,
                }
            )

    def _stop_clip_chunk() -> None:
        nonlocal clip_active
        if args.no_clips:
            return
        st_s, res_s = _http_json(f"{base_url}/api/v3/clip/stop", method="POST", body={}, timeout=5.0)
        clip_active = False
        if st_s == 200 and engine.clips and res_s.get("clipPath"):
            engine.clips[-1]["clipPath"] = str(res_s.get("clipPath") or engine.clips[-1].get("clipPath", ""))
            engine.clips[-1]["durationSec"] = _safe_float(res_s.get("durationSec"), 0.0)
            engine.clips[-1]["frameCount"] = _safe_int(res_s.get("frameCount"), 0)

    print(
        f"[epoch {epoch_id:02d}] Configuring {driving_mode} "
        f"(takeoverActConf={eff_act_conf:.2f}, takeoverOodConf={eff_ood_conf:.2f}, v41NavCondActive={v41_nav_cond_active}) "
        f"+ entrySkill={entry_skill} entryCfg={json.dumps(entry_cfg)} on {base_url} ..."
    )
    setup_rep = _ensure_100pct_sf_and_main_loop(
        base_url,
        hotload_manifest=(not args.no_hotload),
        hybrid_gf=hybrid_gf,
        takeover_act_conf=cli_takeover_act_conf,
        takeover_ood_conf=takeover_ood_conf,
        v41_nav_cond8=v41_nav_cond8,
        entry_skill=entry_skill,
        entry_cfg=entry_cfg,
    )
    print(f"[epoch {epoch_id:02d}] Setup: {json.dumps(setup_rep)}")

    # Pre-start Chiaki self-healing: if connected == false at launch, auto disconnect -> 2s -> connect!
    st_pre, v3_pre = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
    if st_pre == 200 and v3_pre.get("connected") is False:
        rc_pre = _attempt_chiaki_reconnect(base_url, reason="pre_start_disconnected")
        print(f"[epoch {epoch_id:02d}] Pre-start Chiaki RECONN: {json.dumps(rc_pre)}")
        engine.record_reconnect_event(detail=f"pre_start ok={rc_pre.get('connected')}")
        if rc_pre.get("rpCrashed"):
            print(f"[epoch {epoch_id:02d}] ABORT: PS5 Remote Play on Console has crashed ({rc_pre.get('errorMessage')}); refusing to launch blind epoch!")
            return 3

    # Overnight safeguard: exit Pause Menu safely via circle tap if currently paused
    if getattr(args, "skip_pause_exit", False):
        pause_rep = {"checked": True, "taps": 0, "state": "skipped_in_shop"}
    else:
        pause_rep = _safe_exit_pause_menu_if_needed(base_url)
    print(f"[epoch {epoch_id:02d}] Pre-start pause check: {json.dumps(pause_rep)}")

    # Ensure clean stop of any lingering clip before starting
    if not args.no_clips:
        _http_json(f"{base_url}/api/v3/clip/stop", method="POST", body={}, timeout=3.0)

    t_start = time.monotonic()
    last_tick = t_start
    last_milestone_count = 0
    odometer = MinimapOdometer()
    compass_ocr = HudCompassDistOcr()
    compass_ocr._ensure_loaded()
    last_odom_poll_t = -999.0
    latest_minimap_diff: Optional[float] = None
    latest_hud_dist_km: Optional[float] = None
    latest_hud_dist_ts: float = -999.0
    disconn_cont_sec = 0.0
    last_reconn_monotonic = -999.0
    freeze_tracker = StreamFreezeTracker(stale_threshold_sec=12.0)
    rp_crash_consecutive = 0
    k2_halted_cont_sec = 0.0
    last_k2_heal_monotonic = -999.0
    last_heal_seen_step = -1
    water_reload_count = 0
    last_water_reload_monotonic = -999.0
    fast_reload_count = 0
    last_fast_reload_monotonic = -999.0
    last_fast_busted_t = -999.0
    cadence_offset_sec = 0.0

    try:
        # Start AI inside rock-solid try/finally so AI & clip ALWAYS stop on exit!
        st_ai, res_ai = _http_json(f"{base_url}/api/action", method="POST", body={"action": "start_ai"}, timeout=5.0)
        print(f"[epoch {epoch_id:02d}] start_ai -> HTTP {st_ai} ok={res_ai.get('ok')}")
        _start_clip_chunk("start")

        while not stop_flag["stop"]:
            now = time.monotonic()
            elapsed = now - t_start
            if elapsed >= duration_sec:
                break

            dt = max(0.5, now - last_tick)
            last_tick = now

            st_v3, v3_data = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
            st_fsm, fsm_data = _http_json(f"{base_url}/api/v3/fsm/status", method="GET", timeout=2.0)
            if st_v3 != 200:
                v3_data = {"ok": False, "s1State": "unknown", "motionEma": 0.0}
            if st_fsm != 200:
                fsm_data = v3_data.get("minimalFSM") if isinstance(v3_data.get("minimalFSM"), dict) else {}

            # Automatic Chiaki Self-Healing (#1591):
            # Trigger disconnect -> 2s -> connect if EITHER:
            #   (a) connected == false persists >= 10s, OR
            #   (b) connected == true BUT stream frameId is frozen / stale >= 12s (catches silent Chiaki freeze before K2 loops!).
            stream_frozen, cur_fid, stale_fid_sec = (
                freeze_tracker.update(v3_data, dt) if st_v3 == 200 else (False, None, 0.0)
            )
            if st_v3 == 200 and v3_data.get("connected") is False:
                disconn_cont_sec += dt
            elif st_v3 == 200 and v3_data.get("connected") is True:
                disconn_cont_sec = 0.0

            need_chiaki_reconn = (disconn_cont_sec >= 10.0) or stream_frozen
            if need_chiaki_reconn and (now - last_reconn_monotonic) >= 30.0:
                last_reconn_monotonic = now
                reconn_reason = (
                    f"frozen_frameId_{cur_fid}_stale_{stale_fid_sec:.0f}s"
                    if stream_frozen
                    else f"mid_run_disconnect_{disconn_cont_sec:.0f}s"
                )
                rc = _attempt_chiaki_reconnect(base_url, reason=reconn_reason)
                print(f"[epoch {epoch_id:02d}] Mid-run Chiaki RECONN ({reconn_reason}): {json.dumps(rc)}")
                engine.record_reconnect_event(detail=f"mid_run {reconn_reason} ok={rc.get('connected')} adv={rc.get('streamAdvancing')} {rc.get('elapsedSec')}s")
                if rc.get("connected") and (not stream_frozen or rc.get("streamAdvancing")):
                    disconn_cont_sec = 0.0
                    rp_crash_consecutive = 0
                    freeze_tracker.reset()
                    # Ensure AI resumes seamlessly if reconnect paused it
                    _http_json(f"{base_url}/api/action", method="POST", body={"action": "start_ai"}, timeout=4.0)
                    st_v3, v3_data = _http_json(f"{base_url}/api/v3/status", method="GET", timeout=2.0)
                    st_fsm, fsm_data = _http_json(f"{base_url}/api/v3/fsm/status", method="GET", timeout=2.0)
                    if st_v3 != 200:
                        v3_data = {"ok": False, "s1State": "unknown", "motionEma": 0.0}
                    if st_fsm != 200:
                        fsm_data = v3_data.get("minimalFSM") if isinstance(v3_data.get("minimalFSM"), dict) else {}
                elif rc.get("rpCrashed"):
                    rp_crash_consecutive += 1
                    print(f"[epoch {epoch_id:02d}] WARNING: PS5 Remote Play crashed on console ({rp_crash_consecutive}/2): {rc.get('errorMessage')}")
                    if rp_crash_consecutive >= 2:
                        print(f"[epoch {epoch_id:02d}] ABORTING EPOCH EARLY: PS5 console RP-Server crashed across 2 reconnects — stopping cleanly instead of burning blind minutes!")
                        break

            # Automatic K2_EMERGENCY_STOP / Silent FSM-Halt Self-Healing Recovery (Pit Stop #74):
            # If MinimalFSM halts (emergencyStop==true, active==false, empty activeCallStack with empty tag or frozen stepCount,
            # OR aiRunning drops to false mid-epoch) for >= 6s -> honestly log incident AND hot-reload manifest + start_ai!
            cur_fsm_step = _safe_int(fsm_data.get("stepCount"), -1) if isinstance(fsm_data, dict) else -1
            step_frozen = (last_heal_seen_step >= 0) and (cur_fsm_step == last_heal_seen_step)
            if cur_fsm_step >= 0:
                last_heal_seen_step = cur_fsm_step
            cur_fsm_stack = fsm_data.get("activeCallStack") if isinstance(fsm_data, dict) else None
            cur_fsm_tag = str(fsm_data.get("lastTag") or "").strip() if isinstance(fsm_data, dict) else ""
            fsm_empty_stack_halted = (
                isinstance(cur_fsm_stack, list)
                and len(cur_fsm_stack) == 0
                and ((not cur_fsm_tag) or step_frozen)
            )
            cur_fsm_stop_reason = str(fsm_data.get("stopReason") or "").strip() if isinstance(fsm_data, dict) else ""
            fsm_is_halted = (
                st_v3 == 200
                and v3_data.get("connected") is True
                and (
                    (v3_data.get("aiRunning") is False and elapsed >= 5.0)
                    or (
                        isinstance(fsm_data, dict)
                        and (
                            fsm_data.get("emergencyStop") is True
                            or fsm_data.get("active") is False
                            or bool(cur_fsm_stop_reason)
                            or fsm_empty_stack_halted
                        )
                    )
                )
            )
            if fsm_is_halted:
                k2_halted_cont_sec += dt
                if k2_halted_cont_sec >= 6.0 and (now - last_k2_heal_monotonic) >= 15.0:
                    last_k2_heal_monotonic = now
                    was_ai_running_now = (v3_data.get("aiRunning") is True)
                    if v3_data.get("aiRunning") is False:
                        stop_r = "ai_stopped_mid_epoch"
                    elif isinstance(fsm_data, dict) and fsm_data.get("emergencyStop") is True:
                        stop_r = str(fsm_data.get("stopReason") or "emergency_stop")
                    elif isinstance(fsm_data, dict) and fsm_data.get("active") is False:
                        stop_r = str(fsm_data.get("stopReason") or "fsm_inactive")
                    elif cur_fsm_stop_reason:
                        stop_r = cur_fsm_stop_reason
                    else:
                        stop_r = "empty_call_stack_halt"
                    engine.record_k2_stop_incident(detail=f"{stop_r} ({k2_halted_cont_sec:.0f}s)")
                    heal_rep, fsm_after = _auto_heal_halted_fsm(
                        base_url,
                        was_ai_running=was_ai_running_now,
                        no_hotload=bool(args.no_hotload),
                        hybrid_gf=hybrid_gf,
                        takeover_act_conf=cli_takeover_act_conf,
                        takeover_ood_conf=takeover_ood_conf,
                        v41_nav_cond8=v41_nav_cond8,
                        entry_skill=entry_skill,
                        entry_cfg=entry_cfg,
                    )
                    print(f"[epoch {epoch_id:02d}] FSM Auto-Heal ({stop_r}): {json.dumps(heal_rep)}")
                    k2_halted_cont_sec = 0.0
                    last_heal_seen_step = -1
                    if fsm_after:
                        fsm_data = fsm_after
                    else:
                        fsm_data = v3_data.get("minimalFSM") if isinstance(v3_data.get("minimalFSM"), dict) else {}
            else:
                k2_halted_cont_sec = 0.0

            # Sample traffic-immune bottom-left minimap odometer every 2.0s from :8766/api/frame.jpg
            # + Reuse the EXACT same JPEG bytes for top-center HUD compass distance OCR when in_vehicle && gpsDetected!
            has_gps_conf_now = ("minimapGpsConf" in v3_data) and (v3_data.get("minimapGpsConf") is not None)
            gps_active_now = (
                (_safe_float(v3_data.get("minimapGpsConf"), 0.0) >= 0.35)
                if has_gps_conf_now
                else bool(v3_data.get("gpsDetected") or v3_data.get("hasGpsAux"))
            )
            s1_now_low = str(v3_data.get("s1State") or "").lower()
            s1_act_low = [str(x).lower() for x in (v3_data.get("s1ActiveStates") or [])]
            in_veh_now = (s1_now_low == "in_vehicle") or ("is_in_vehicle" in s1_act_low)
            if v3_data.get("connected") is False or v3_data.get("ok") is False:
                odometer.reset()
                latest_minimap_diff = None
                latest_hud_dist_km = None
                latest_hud_dist_ts = -999.0
            elif (now - last_odom_poll_t) >= 2.0:
                last_odom_poll_t = now
                polled_diff = odometer.poll_url(f"{base_url}/api/frame.jpg", timeout=1.0)
                if polled_diff is not None:
                    latest_minimap_diff = polled_diff
                elif odometer.last_diff is not None and (now - odometer.last_sample_ts) <= 6.0:
                    latest_minimap_diff = odometer.last_diff
                else:
                    latest_minimap_diff = None
                # Scoreboard V2 HUD Compass Distance OCR (0% :8766 overhead — runs only when driving with active GPS!)
                if gps_active_now and in_veh_now and odometer.last_jpeg_bytes:
                    live_ocr_lines = [str(x) for x in (v3_data.get("v3LiveOCRSample") or [])]
                    if _parse_hud_distance_km(live_ocr_lines) is None:
                        d_km_ocr, _ = compass_ocr.read_distance_km(odometer.last_jpeg_bytes)
                        if d_km_ocr is not None:
                            latest_hud_dist_km = d_km_ocr
                            latest_hud_dist_ts = now

            if (not gps_active_now) or ((now - latest_hud_dist_ts) > 6.5):
                latest_hud_dist_km = None

            latest_banner_event = (
                odometer.last_banner_event
                if (odometer.last_banner_event is not None and (now - odometer.last_banner_ts) <= 2.5)
                else None
            )
            sample = engine.step(
                v3_data,
                fsm_data,
                dt_sec=1.0 if engine._tick_count == 0 else dt,
                minimap_diff=latest_minimap_diff,
                banner_event=latest_banner_event,
                hud_dist_km=latest_hud_dist_km,
            )
            _atomic_write_json(LIVE_JSON_PATH, engine.to_live_payload())

            # #2577 Safe Water-Trap Auto-Reload Watchdog ("掉到水裡，記得逃脫，或是讀檔"):
            # Let FSM swim_to_shore_sf escape naturally for 45.0s; if STILL trapped at >=45.0s ->
            # pause AI + control/release + strictly read-only load_ai_slot(2) + verify dry land + log water_reload_slot2 + resume AI!
            water_rep = _maybe_handle_water_trap_reload(
                base_url,
                engine,
                v3_data,
                st_v3,
                epoch_id=epoch_id,
                now_monotonic=now,
                remaining_epoch_sec=max(0.0, duration_sec - (time.monotonic() - t_start)),
                reload_count=water_reload_count,
                last_reload_monotonic=last_water_reload_monotonic,
                slot=WATER_TRAP_RELOAD_SLOT,
                trigger_water_sec=WATER_TRAP_RELOAD_SEC,
                max_reloads=WATER_TRAP_RELOAD_MAX_PER_EPOCH,
                cooldown_sec=WATER_TRAP_RELOAD_COOLDOWN_SEC,
                min_remaining_sec=WATER_TRAP_RELOAD_MIN_REMAINING_SEC,
                stop_clip_fn=_stop_clip_chunk,
                start_clip_fn=_start_clip_chunk,
                ensure_fsm_fn=lambda: _ensure_100pct_sf_and_main_loop(
                    base_url,
                    hotload_manifest=(not args.no_hotload),
                    hybrid_gf=hybrid_gf,
                    takeover_act_conf=cli_takeover_act_conf,
                    takeover_ood_conf=takeover_ood_conf,
                    v41_nav_cond8=v41_nav_cond8,
                    entry_skill=entry_skill,
                    entry_cfg=entry_cfg,
                ),
                stop_flag=stop_flag,
            )
            if water_rep.get("triggered"):
                water_reload_count = int(water_rep["reloadCount"])
                last_water_reload_monotonic = float(water_rep["lastReloadMonotonic"])
                cadence_offset_sec += float(water_rep.get("reloadElapsedSec", 0.0))
                last_tick = time.monotonic()
                k2_halted_cont_sec = 0.0
                last_heal_seen_step = -1
                freeze_tracker.reset()
                odometer.reset()
                latest_minimap_diff = None
                latest_hud_dist_km = None
                latest_hud_dist_ts = -999.0
                last_milestone_count = len(engine.milestones)
                _atomic_write_json(LIVE_JSON_PATH, engine.to_live_payload())
                print(
                    f"[epoch {epoch_id:02d}] WATER-TRAP AUTO-RELOAD ({water_reload_count}/{WATER_TRAP_RELOAD_MAX_PER_EPOCH}): "
                    f"{water_rep.get('detail')} | resumedAi={water_rep.get('resumedAi')}"
                )
            elif getattr(args, "fast_reload_slot2", False):
                # Opt-in Fast Slot-2 Auto-Reload ("被捕／死亡／徒步太久直接讀檔重來"):
                # Strictly read-only load_ai_slot(2) (NEVER saves!) when busted/wasted OR stuck on foot >= threshold.
                rem_fast = max(0.0, duration_sec - (time.monotonic() - t_start))
                fast_onfoot_lim = float(getattr(args, "fast_reload_onfoot_sec", 135.0) or 135.0)
                fast_max_reloads = int(getattr(args, "fast_reload_max", 4) or 4)
                busted_trig = bool(
                    (latest_banner_event in ("busted_banner", "wasted_banner"))
                    or (engine._last_busted_incident_t > last_fast_busted_t)
                )
                fsm_tag_fast = str((fsm_data or {}).get("lastTag") or (v3_data or {}).get("fsmTag") or "").lower()
                active_steal_or_menu = any(k in fsm_tag_fast for k in ("steal_", "lockpick", "menu_atlas", "waypoint", "sell_"))
                onfoot_trig = bool(engine._on_foot_cont_sec >= fast_onfoot_lim and not in_veh_now and not active_steal_or_menu)
                if (
                    (busted_trig or onfoot_trig)
                    and st_v3 == 200
                    and isinstance(v3_data, dict)
                    and v3_data.get("connected") is True
                    and fast_reload_count < fast_max_reloads
                    and (now - last_fast_reload_monotonic) >= 45.0
                    and rem_fast >= 60.0
                    and not stop_flag["stop"]
                ):
                    fast_reason = "busted_or_wasted" if busted_trig else f"onfoot_{engine._on_foot_cont_sec:.0f}s"
                    t_fr0 = time.monotonic()
                    _stop_clip_chunk()
                    _http_json(f"{base_url}/api/action", method="POST", body={"action": "stop_ai"}, timeout=5.0)
                    _http_json(f"{base_url}/api/control/release", method="POST", body={}, timeout=3.0)
                    time.sleep(4.0 if busted_trig else 0.5)
                    _ensure_clean_gameplay_before_slot_load(base_url, tap_sleep_sec=0.85)
                    st_fr, res_fr = _http_json(
                        f"{base_url}/api/v3/fixture/load_ai_slot",
                        method="POST",
                        body={"slot": 2},
                        timeout=10.0,
                    )
                    load_fr = {"ok": bool(st_fr == 200 and res_fr.get("ok"))}
                    # Wait full 9s macro + ~25s GTA VI loading screen (s1State pauses while aiRunning=False, so
                    # NEVER trigger a premature retry at 15s that cancels the in-flight Slot 2 load!).
                    if load_fr["ok"]:
                        time.sleep(32.0)
                    dry_fr = _verify_dry_land_after_slot_load(base_url, required_streak=1, max_wait_sec=12.0)
                    fr_elapsed = max(0.0, time.monotonic() - t_fr0)
                    engine.env_interrupt_sec += fr_elapsed
                    engine._on_foot_cont_sec = 0.0
                    engine._genuine_on_foot_walk_sec = 0.0
                    engine._water_cont_sec = 0.0
                    engine._reset_combo("fast_reload_slot2", engine.elapsed_sec)
                    engine._rearm_cycle_milestones(include_waypoint=True)
                    last_fast_busted_t = max(last_fast_busted_t, float(engine._last_busted_incident_t))
                    fast_reload_count += 1
                    last_fast_reload_monotonic = time.monotonic()
                    cadence_offset_sec += fr_elapsed
                    if not stop_flag["stop"]:
                        _ensure_100pct_sf_and_main_loop(
                            base_url,
                            hotload_manifest=(not args.no_hotload),
                            hybrid_gf=hybrid_gf,
                            takeover_act_conf=cli_takeover_act_conf,
                            takeover_ood_conf=takeover_ood_conf,
                            v41_nav_cond8=v41_nav_cond8,
                            entry_skill=entry_skill,
                            entry_cfg=entry_cfg,
                        )
                        _http_json(f"{base_url}/api/action", method="POST", body={"action": "start_ai"}, timeout=5.0)
                        if (rem_fast - fr_elapsed) >= 10.0:
                            _start_clip_chunk(f"fast_reload_{fast_reason}")
                    last_tick = time.monotonic()
                    k2_halted_cont_sec = 0.0
                    last_heal_seen_step = -1
                    freeze_tracker.reset()
                    odometer.reset()
                    latest_minimap_diff = None
                    latest_hud_dist_km = None
                    latest_hud_dist_ts = -999.0
                    last_milestone_count = len(engine.milestones)
                    _atomic_write_json(LIVE_JSON_PATH, engine.to_live_payload())
                    print(
                        f"[epoch {epoch_id:02d}] FAST-RELOAD SLOT 2 ({fast_reload_count}/{fast_max_reloads}) "
                        f"reason={fast_reason} loadOk={load_fr.get('ok')} dryLand={dry_fr.get('dryLandVerified')} elapsed={fr_elapsed:.1f}s"
                    )

            # Rotate bounded 60Hz clip chunk on chunk expiry, major milestone, or failure incident
            if not args.no_clips:
                chunk_age = time.monotonic() - clip_started_monotonic
                new_major = False
                rot_reason = "rotate"
                if len(engine.milestones) > last_milestone_count:
                    newest = engine.milestones[-1]
                    last_milestone_count = len(engine.milestones)
                    if newest.get("kind") in ("car_sold", "waypoint_set", "incident_busted", "incident_respawn", "incident_wall_pin", "incident_tri_leak"):
                        new_major = True
                        rot_reason = str(newest.get("kind") or "event")
                if (chunk_age >= clip_chunk_sec - 2.0) or (new_major and chunk_age >= 8.0):
                    _stop_clip_chunk()
                    if (duration_sec - (time.monotonic() - t_start)) >= 8.0:
                        _start_clip_chunk(rot_reason)

            # Sleep to maintain clean 1.0 Hz cadence
            next_due = t_start + cadence_offset_sec + engine._tick_count * 1.0
            sleep_s = next_due - time.monotonic()
            if sleep_s > 0.02:
                time.sleep(min(sleep_s, 1.0))
    finally:
        # Rock-solid cleanup: ALWAYS stop clip recorder + set aiRunning: false on exit!
        try:
            _stop_clip_chunk()
        except Exception as exc:
            print(f"[epoch {epoch_id:02d}] clip stop error: {exc}", file=sys.stderr)
        try:
            st_stop, res_stop = _http_json(f"{base_url}/api/action", method="POST", body={"action": "stop_ai"}, timeout=5.0)
            print(f"[epoch {epoch_id:02d}] stop_ai -> HTTP {st_stop} ok={res_stop.get('ok')}")
        except Exception as exc:
            print(f"[epoch {epoch_id:02d}] stop_ai error: {exc}", file=sys.stderr)

    engine.phase = "COMPLETED"
    live_payload = engine.to_live_payload()
    _atomic_write_json(LIVE_JSON_PATH, live_payload)

    history = _load_history_list(HISTORY_JSON_PATH)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M")
    chart_path = CHARTS_DIR / f"epoch_{epoch_id:02d}_{stamp}.png"
    render_epoch_chart_png(live_payload, history, chart_path)

    entry = engine.to_history_entry(chart_path=chart_path)
    history.append(entry)
    _atomic_write_json(HISTORY_JSON_PATH, history)

    print(
        f"[epoch {epoch_id:02d}] COMPLETE | Final S={entry['finalScore']:.1f} | Peak={entry['peakScore']:.1f} "
        f"| B={entry['B']:.1f} | T_dead={entry['T_dead_min']:.2f}m | A={entry['A']:.2f} "
        f"| U_eff={entry['U_eff_pct']:.1f}% | Sells={entry['sells']} | Chart={chart_path}"
    )
    return 0


# ==============================================================================
# Self-Test (Synthetic 60s Run + PNG Rendering + Strict JSON allow_nan=False)
# ==============================================================================

def run_self_test(save_chart_path: Optional[str] = None) -> int:
    eng = EpochScoreEngine(epoch_id=1, duration_sec=60, started_at_iso="2026-12-25T18:55:00+08:00")
    step_counter = 100
    transitions: List[Dict[str, Any]] = []

    for sec in range(1, 61):
        step_counter += 60
        v3: Dict[str, Any] = {
            "ok": True,
            "connected": True,
            "aiRunning": True,
            "fullSFTakeover": True,
            "s1State": "on_foot",
            "s1ActiveStates": ["is_on_foot"],
            "motionEma": 1.2,
            "egoSpeed": 0.0,
            "rawFrameDiff": 8.0,
            "gpsDetected": False,
            "waypointConfirmed": False,
            "engineRunning": False,
            "v3LiveOCRSample": [],
            "liveScore": 72.0,
        }
        fsm: Dict[str, Any] = {
            "ok": True,
            "active": True,
            "fullSFTakeover": True,
            "stepCount": step_counter,
            "activeCallStack": ["main_loop", "steal_and_sell_car"],
            "lastTag": "pos:search",
            "guardFlags": {},
            "recentTransitions": list(transitions),
            "lastAction": {"r2": 0.0, "l2": 0.0},
        }

        if 1 <= sec <= 6:
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "lock_and_approach_target"]
            fsm["lastTag"] = "sf:lock_and_approach"
        elif 7 <= sec <= 10:
            v3["s1State"] = "in_vehicle"
            v3["s1ActiveStates"] = ["is_in_vehicle"]
            v3["motionEma"] = 0.6
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "k3_hotwire"]
            fsm["lastTag"] = "sf:k3_hotwire"
            if sec == 10:
                transitions.append({"step": step_counter, "type": "return", "from": "k3_hotwire", "to": "steal_and_sell_car", "callee": "k3_hotwire", "reason": "ok:ignited"})
                fsm["recentTransitions"] = list(transitions)
        elif 11 <= sec <= 14:
            v3["s1State"] = "in_vehicle"
            v3["s1ActiveStates"] = ["is_in_vehicle"]
            v3["engineRunning"] = True
            v3["motionEma"] = 0.2
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "set_paynspray_waypoint"]
            fsm["lastTag"] = "sf:set_paynspray_waypoint"
            if sec == 14:
                v3["gpsDetected"] = True
                v3["waypointConfirmed"] = True
                transitions.append({"step": step_counter, "type": "return", "from": "set_paynspray_waypoint", "to": "steal_and_sell_car", "callee": "set_paynspray_waypoint", "reason": "ok:waypoint_locked"})
                fsm["recentTransitions"] = list(transitions)
        elif 15 <= sec <= 28:
            # Active GPS corridor driving
            v3["s1State"] = "in_vehicle"
            v3["s1ActiveStates"] = ["is_in_vehicle"]
            v3["engineRunning"] = True
            v3["gpsDetected"] = True
            v3["motionEma"] = 3.6
            v3["egoSpeed"] = 0.72
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"]
            fsm["lastTag"] = "sf:corridor_drive"
            fsm["lastAction"] = {"r2": 0.65, "l2": 0.0}
        elif 29 <= sec <= 42:
            # 14s wall-pin stall -> triggers T_dead after 10s & combo reset + negative dS/dt
            v3["s1State"] = "in_vehicle"
            v3["s1ActiveStates"] = ["is_in_vehicle"]
            v3["engineRunning"] = True
            v3["gpsDetected"] = True
            v3["motionEma"] = 0.08
            v3["egoSpeed"] = 0.01
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"]
            fsm["lastTag"] = "sf:wall_pin"
            fsm["lastAction"] = {"r2": 0.55, "l2": 0.0}
        elif 43 <= sec <= 46:
            # Survival SF escape!
            v3["s1State"] = "in_vehicle"
            v3["s1ActiveStates"] = ["is_in_vehicle"]
            v3["engineRunning"] = True
            v3["gpsDetected"] = True
            v3["motionEma"] = 1.8 if sec >= 45 else 0.7
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "ego_stuck_rev"]
            fsm["lastTag"] = "sf:ego_stuck_rev"
        elif 47 <= sec <= 54:
            # Final GPS drive into Pay 'n' Spray
            v3["s1State"] = "in_vehicle"
            v3["s1ActiveStates"] = ["is_in_vehicle"]
            v3["engineRunning"] = True
            v3["gpsDetected"] = True
            v3["motionEma"] = 3.2
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"]
            fsm["lastTag"] = "sf:corridor_drive"
        elif 55 <= sec <= 57:
            # Sell Car Menu
            v3["s1State"] = "menu"
            v3["s1ActiveStates"] = ["is_menu"]
            v3["motionEma"] = 0.0
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car", "sell_car_menu"]
            fsm["lastTag"] = "sf:sell_car_menu"
            if sec == 57:
                transitions.append({"step": step_counter, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
                fsm["recentTransitions"] = list(transitions)
        else:
            # Exited to on-foot cleanly -> CAR SOLD! (GPS clears on sale)
            v3["s1State"] = "on_foot"
            v3["s1ActiveStates"] = ["is_on_foot"]
            v3["gpsDetected"] = False
            v3["motionEma"] = 1.4
            fsm["activeCallStack"] = ["main_loop", "steal_and_sell_car"]
            fsm["lastTag"] = "pos:post_sell_foot"

        eng.step(v3, fsm, dt_sec=1.0)

    eng.phase = "COMPLETED"
    payload = eng.to_live_payload()

    # Strict assertions
    assert len(payload["series"]) == 60, f"Expected 60 samples, got {len(payload['series'])}"
    assert payload["milestoneCounts"]["car_stolen"] == 1, f"Expected 1 steal: {payload['milestoneCounts']}"
    assert payload["milestoneCounts"]["ignite_or_seat"] == 1, f"Expected 1 ignite: {payload['milestoneCounts']}"
    assert payload["milestoneCounts"]["waypoint_set"] == 1, f"Expected 1 gps: {payload['milestoneCounts']}"
    assert payload["milestoneCounts"]["survival_escape"] == 1, f"Expected 1 survival: {payload['milestoneCounts']}"
    assert payload["milestoneCounts"]["car_sold"] == 1, f"Expected 1 sell: {payload['milestoneCounts']}"
    assert payload["current"]["M_combo"] == 1.25, f"Expected M_combo=1.25 (ONLY from 1 real sell), got {payload['current']['M_combo']}"
    assert payload["deadBreakdownSec"]["wall_pin"] >= 3.0, f"Expected wall_pin T_dead > 0: {payload['deadBreakdownSec']}"
    assert payload["current"]["B"] > 3500.0, f"Expected monotonic B > 3500, got {payload['current']['B']}"
    assert payload["current"]["S"] > 10000.0, f"Expected positive high final S, got {payload['current']['S']}"
    # Check dead-wall tick caused negative dS_raw at stall threshold
    stall_ds = [p["dS_raw"] for p in payload["series"] if p["deadCause"] == "wall_pin"]
    assert stall_ds and min(stall_ds) < 0.0, f"Expected negative dS_raw during wall_pin, got {stall_ds}"

    # Anti-inflation + Idle-Cutscene Zero-Cheat Audit (Sells=0 garage-loop stress test)
    eng2 = EpochScoreEngine(epoch_id=2, duration_sec=120, started_at_iso="2026-12-25T19:15:00+08:00")
    tr2: List[Dict[str, Any]] = []
    sc2 = 200
    for sec in range(1, 106):
        sc2 += 60
        v3_2 = {
            "ok": True, "connected": True, "aiRunning": True, "fullSFTakeover": True,
            "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"],
            "motionEma": 0.8, "egoSpeed": 0.1, "rawFrameDiff": 5.0,
            "gpsDetected": True, "waypointConfirmed": True, "engineRunning": True,
            "v3LiveOCRSample": [], "liveScore": 50.0,
        }
        fsm_2 = {
            "ok": True, "active": True, "fullSFTakeover": True, "stepCount": sc2,
            "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
            "lastTag": "sf:garage_loop", "guardFlags": {}, "recentTransitions": list(tr2),
            "lastAction": {"r2": 0.4, "l2": 0.0},
        }
        # Repeated fake steal/ignite/gps returns across 90s without selling or >=25s on-foot walking
        if sec in (5, 35, 65):
            tr2.append({"step": sc2, "type": "return", "from": "steal_car", "to": "steal_and_sell_car", "callee": "steal_car", "reason": "ok"})
            tr2.append({"step": sc2 + 1, "type": "return", "from": "k3_hotwire", "to": "steal_and_sell_car", "callee": "k3_hotwire", "reason": "ok"})
            tr2.append({"step": sc2 + 2, "type": "return", "from": "set_paynspray_waypoint", "to": "steal_and_sell_car", "callee": "set_paynspray_waypoint", "reason": "ok"})
            fsm_2["recentTransitions"] = list(tr2)
        # 3x survival escapes with motion>=1.5 for 3s each -> MUST cap at 2x per cycle!
        if sec in (10, 40, 70):
            fsm_2["activeCallStack"] = ["main_loop", "steal_and_sell_car", "ego_stuck_rev"]
            fsm_2["lastTag"] = "sf:ego_stuck_rev"
            v3_2["motionEma"] = 0.6
        elif sec in (11, 12, 13, 41, 42, 43, 71, 72, 73):
            v3_2["motionEma"] = 1.8
        # 9s idle cutscene camera (sec 95..103) -> MUST add >= 4s to stationary_stall T_dead!
        if 95 <= sec <= 103:
            v3_2["s1State"] = "cutscene"
            v3_2["s1ActiveStates"] = ["is_cutscene"]
            v3_2["motionEma"] = 2.0  # cinematic camera pan must NOT earn driving points!
        eng2.step(v3_2, fsm_2, dt_sec=1.0)
    p2 = eng2.to_live_payload()
    assert p2["milestoneCounts"]["car_stolen"] == 1, f"Unsold steal must cap at 1: {p2['milestoneCounts']}"
    assert p2["milestoneCounts"]["ignite_or_seat"] == 1, f"Unsold ignite must cap at 1: {p2['milestoneCounts']}"
    assert p2["milestoneCounts"]["waypoint_set"] == 1, f"Unsold gps must cap at 1: {p2['milestoneCounts']}"
    assert p2["milestoneCounts"]["survival_escape"] == 2, f"Unsold survival must cap at 2: {p2['milestoneCounts']}"
    assert p2["milestoneCounts"]["car_sold"] == 0, f"Expected 0 sells: {p2['milestoneCounts']}"
    assert p2["current"]["M_combo"] == 1.0, f"Sells=0 must keep M_combo==1.0, got {p2['current']['M_combo']}"
    assert p2["deadBreakdownSec"]["stationary_stall"] >= 4.0, f"Idle cutscene >5s must hit stationary_stall: {p2['deadBreakdownSec']}"
    assert p2["current"]["B"] < 2500.0, f"Sells=0 B(t) must stay honest (<2500), got {p2['current']['B']}"

    # Pit Stop 2 Audit: (a) 20s rolling ping-pong stall (reverse twitch every 2s never hits 10s cont wall-pin)
    #                   (b) legitimate waypoint menu <25s = 0 pause penalty; >25s = penalized; non-mission >5s = penalized
    eng3 = EpochScoreEngine(epoch_id=3, duration_sec=90, started_at_iso="2026-12-25T19:30:00+08:00")
    sc3 = 300
    for sec in range(1, 29):
        sc3 += 60
        # Every 3rd tick brief motion=0.55 twitch (resets 10s wall-pin!), rest motion=0.10 -> 20s median == 0.10 < 0.40!
        mot = 0.55 if (sec % 3 == 0) else 0.10
        eng3.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": mot, "engineRunning": True, "gpsDetected": False},
            {"ok": True, "active": True, "stepCount": sc3, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "sf:ego_stuck_rev", "lastAction": {"r2": 0.4, "l2": 0.0}},
            dt_sec=1.0,
        )
    assert eng3.dead_breakdown_sec["stationary_stall"] >= 7.0, f"20s ping-pong loop must hit stationary_stall: {eng3.dead_breakdown_sec}"
    # Legitimate 20s waypoint menu -> 0 unintended_pause
    for sec in range(29, 49):
        sc3 += 60
        eng3.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "map", "s1ActiveStates": ["is_map"], "motionEma": 0.0},
            {"ok": True, "active": True, "stepCount": sc3, "activeCallStack": ["main_loop", "steal_and_sell_car", "set_paynspray_waypoint"], "lastTag": "sf:set_paynspray_waypoint"},
            dt_sec=1.0,
        )
    assert eng3.dead_breakdown_sec["unintended_pause"] == 0.0, f"Legit 20s waypoint menu must NOT incur unintended_pause: {eng3.dead_breakdown_sec}"
    # Waypoint menu continuing past 25s (sec 49..58 -> 30s total -> >=5s over 25s)
    for sec in range(49, 59):
        sc3 += 60
        eng3.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "map", "s1ActiveStates": ["is_map"], "motionEma": 0.0},
            {"ok": True, "active": True, "stepCount": sc3, "activeCallStack": ["main_loop", "steal_and_sell_car", "set_paynspray_waypoint"], "lastTag": "sf:set_paynspray_waypoint"},
            dt_sec=1.0,
        )
    assert eng3.dead_breakdown_sec["unintended_pause"] >= 4.0, f"Stuck >25s waypoint menu must incur unintended_pause: {eng3.dead_breakdown_sec}"

    # Pit Stop 3 Audit: Traffic-immune physical MinimapOdometer (JPEG crop + parked-in-traffic NO_DISP check!)
    from PIL import Image, ImageDraw
    def _make_frame_jpeg(road_bright: int, map_shift: int) -> bytes:
        im = Image.new("RGB", (320, 180), (road_bright, road_bright, road_bright))
        dr = ImageDraw.Draw(im)
        # Draw bottom-left minimap pattern inside [x:0.03..0.21, y:0.78..0.94] -> x=9..67, y=140..169
        dr.rectangle((9, 140, 67, 169), fill=(25, 35, 45))
        for gx in range(12, 66, 10):
            dr.line(((gx + map_shift) % 58 + 9, 140, (gx + map_shift) % 58 + 9, 169), fill=(210, 220, 230), width=2)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    odom = MinimapOdometer()
    assert odom.feed_jpeg(_make_frame_jpeg(40, 0), now_ts=0.0) is None  # first frame primes reference
    # Massive passing truck changes upper road brightness 40 -> 240 while minimap stays static!
    diff_traffic_only = odom.feed_jpeg(_make_frame_jpeg(240, 0), now_ts=2.0)
    assert diff_traffic_only is not None and diff_traffic_only < 0.8, f"Passing traffic must NOT move minimapDiff: {diff_traffic_only}"
    # Actual vehicle movement shifts minimap streets by 4px!
    diff_real_move = odom.feed_jpeg(_make_frame_jpeg(240, 4), now_ts=4.0)
    assert diff_real_move is not None and diff_real_move >= 5.0, f"Real car displacement must raise minimapDiff >= 5: {diff_real_move}"

    eng4 = EpochScoreEngine(epoch_id=4, duration_sec=60, started_at_iso="2026-12-25T19:45:00+08:00")
    sc4 = 400
    # 25s parked in minivan while passing cars spike motionEma=3.2 (minimapDiff=0.2 < 1.0!) -> 0 driving B, >=10s NO_DISP!
    for sec in range(1, 26):
        sc4 += 60
        eng4.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.2, "engineRunning": True, "gpsDetected": True},
            {"ok": True, "active": True, "stepCount": sc4, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"r2": 0.57, "l2": 0.0}},
            dt_sec=1.0,
            minimap_diff=0.22,
        )
    assert eng4.driving_sec == 0.0, f"Parked-in-traffic must earn 0.0s drivingSec: {eng4.driving_sec}"
    assert eng4.dead_breakdown_sec["stationary_stall"] >= 10.0, f"Parked >=15s with minimapDiff<1.0 must charge NO_DISP stationary_stall: {eng4.dead_breakdown_sec}"
    b_before_move = eng4.B
    # 10s real displacement (minimapDiff=4.8 >= 1.2) -> earns real driving credit & resets NO_DISP!
    for sec in range(26, 36):
        sc4 += 60
        eng4.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.2, "engineRunning": True, "gpsDetected": True},
            {"ok": True, "active": True, "stepCount": sc4, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"r2": 0.65, "l2": 0.0}},
            dt_sec=1.0,
            minimap_diff=4.8,
        )
    assert eng4.driving_sec == 10.0 and eng4.B > b_before_move + 25.0, f"Real minimap displacement must accrue driving B: drv={eng4.driving_sec} dB={eng4.B - b_before_move}"

    # Pit Stop 4 Audit: waypoint_set MUST NOT re-arm on >=25s on-foot walk alone (only on car_sold or fresh car_stolen!)
    eng5 = EpochScoreEngine(epoch_id=5, duration_sec=90, started_at_iso="2026-12-25T20:00:00+08:00")
    sc5 = 500
    # 3s in vehicle with GPS -> awards 1st waypoint_set
    for sec in range(1, 4):
        sc5 += 60
        eng5.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.5, "engineRunning": True, "gpsDetected": True, "waypointConfirmed": True},
            {"ok": True, "active": True, "stepCount": sc5, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0,
            minimap_diff=4.0,
        )
    assert eng5.milestone_counts["waypoint_set"] == 1
    # 28s genuine on-foot walk with NO car_stolen and NO car_sold -> followed by GPS blip 35s later MUST NOT re-award waypoint_set!
    for sec in range(4, 38):
        sc5 += 60
        eng5.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": False},
            {"ok": True, "active": True, "stepCount": sc5, "activeCallStack": ["main_loop", "steal_and_sell_car", "lock_and_approach_target"], "lastTag": "sf:lock_and_approach"},
            dt_sec=1.0,
        )
    for sec in range(38, 42):
        sc5 += 60
        eng5.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": True, "waypointConfirmed": True},
            {"ok": True, "active": True, "stepCount": sc5, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:search"},
            dt_sec=1.0,
        )
    assert eng5.milestone_counts["waypoint_set"] == 1, f"GPS must NOT double-award without fresh car_stolen/car_sold: {eng5.milestone_counts}"
    # Now steal a fresh car (>=4s in_vehicle + >=3s GPS) -> waypoint_set cleanly re-arms and awards 2nd GPS lock!
    for sec in range(42, 49):
        sc5 += 60
        eng5.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.5, "engineRunning": True, "gpsDetected": True, "waypointConfirmed": True},
            {"ok": True, "active": True, "stepCount": sc5, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0,
            minimap_diff=4.0,
        )
    assert eng5.milestone_counts["car_stolen"] == 1 and eng5.milestone_counts["waypoint_set"] == 2, f"Fresh steal must re-arm waypoint_set: {eng5.milestone_counts}"

    # Pit Stop 5 Audit A: On-foot balcony railing NO_DISP (minimapDiff=0.35 < 1.0 for 22s) -> 0 B, 0% U_eff, >=7s stationary_stall!
    # Plus 2-second false in_vehicle + GPS blips MUST award 0 steals & 0 GPS!
    eng6a = EpochScoreEngine(epoch_id=6, duration_sec=60, started_at_iso="2026-12-25T20:15:00+08:00")
    sc6a = 600
    for sec in range(1, 25):
        sc6a += 60
        # Inject a 2s false in_vehicle + gps blip at sec 10..11 (<4s steal, <3s GPS!)
        is_blip = sec in (10, 11)
        eng6a.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle" if is_blip else "on_foot", "s1ActiveStates": ["is_in_vehicle" if is_blip else "is_on_foot"], "motionEma": 1.8, "gpsDetected": is_blip, "waypointConfirmed": is_blip},
            {"ok": True, "active": True, "stepCount": sc6a, "activeCallStack": ["main_loop", "steal_and_sell_car", "lock_and_approach_target"], "lastTag": "pos:lock_approach_flank"},
            dt_sec=1.0,
            minimap_diff=0.35,
        )
    assert eng6a.B == 0.0 and eng6a.u_eff_pct() == 0.0, f"On-foot NO_DISP railing pin must earn 0 B & 0% U_eff: B={eng6a.B}, U={eng6a.u_eff_pct()}"
    assert eng6a.dead_breakdown_sec["stationary_stall"] >= 7.0, f"On-foot NO_DISP >=15s must charge stationary_stall: {eng6a.dead_breakdown_sec}"
    assert eng6a.milestone_counts["car_stolen"] == 0 and eng6a.milestone_counts["waypoint_set"] == 0, f"2s blip must award 0 steal/GPS: {eng6a.milestone_counts}"

    # Pit Stop 5 Audit B: Balcony Railing lock_and_approach camera-wiggle farming (60s) + Cyan Swimming Pool false car/GPS (vehFrac=0.05)
    eng6 = EpochScoreEngine(epoch_id=6, duration_sec=80, started_at_iso="2026-12-25T20:15:00+08:00")
    sc6 = 600
    for sec in range(1, 61):
        sc6 += 60
        # 50s stuck behind balcony railing in lock_and_approach + 10s false corridor_sf_drive over cyan pool (vehFrac=0.04)
        if sec <= 50:
            eng6.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.6, "vehFrac": 0.04, "lowerCenterVehFrac": 0.02, "gpsDetected": False},
                {"ok": True, "active": True, "stepCount": sc6, "activeCallStack": ["main_loop", "steal_and_sell_car", "lock_and_approach_target"], "lastTag": "pos:lock_approach_flank"},
                dt_sec=1.0,
                minimap_diff=1.8,
            )
        else:
            eng6.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.6, "vehFrac": 0.05, "lowerCenterVehFrac": 0.04, "gpsDetected": True, "waypointConfirmed": True},
                {"ok": True, "active": True, "stepCount": sc6, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
                dt_sec=1.0,
                minimap_diff=2.0,
            )
    assert eng6.mission_sf_sec <= 30.0, f"Balcony lock_and_approach must cap productive credit at <=30s: {eng6.mission_sf_sec}"
    assert eng6.dead_breakdown_sec["wall_pin"] >= 5.0, f"Balcony lock_and_approach >45s must hit wall_pin T_dead: {eng6.dead_breakdown_sec}"
    assert eng6.milestone_counts["car_stolen"] == 0, f"Cyan pool on balcony (vehFrac=0.05) must award 0 steals: {eng6.milestone_counts}"
    assert eng6.milestone_counts["waypoint_set"] == 0, f"Cyan pool on balcony (vehFrac=0.05) must award 0 GPS: {eng6.milestone_counts}"
    assert eng6.driving_sec == 0.0 and eng6.B <= 40.0, f"Balcony trap must stay near-zero honest B (<=40): drv={eng6.driving_sec}, B={eng6.B}"

    # Pit Stop 6 Audit: Live Mid-Run SF Hot-Patch marker via fsm.lastLoadedAt (deltaB == 0.0!)
    #                   + Police/Hospital Respawn loading >= 5s after in_vehicle
    eng7 = EpochScoreEngine(epoch_id=7, duration_sec=60, started_at_iso="2026-12-25T20:30:00+08:00")
    sc7 = 700
    for sec in range(1, 27):
        sc7 += 60
        loaded_ts = 1766665800.0 if sec < 12 else 1766665812.5
        is_respawn_ld = (20 <= sec <= 25)
        eng7.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "loading" if is_respawn_ld else "in_vehicle", "s1ActiveStates": ["is_loading" if is_respawn_ld else "is_in_vehicle"], "motionEma": 0.0 if is_respawn_ld else 2.4, "engineRunning": not is_respawn_ld, "gpsDetected": False},
            {"ok": True, "active": True, "stepCount": sc7, "lastLoadedAt": loaded_ts, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0,
            minimap_diff=0.0 if is_respawn_ld else 4.0,
        )
    patch_events = [m for m in eng7.milestones if m.get("kind") == "hotfix_patch"]
    assert len(patch_events) == 1 and eng7.midrun_patches == 1, f"Expected exactly 1 mid-run PATCH event: {patch_events}"
    assert patch_events[0]["label"] == "PATCH" and patch_events[0]["deltaB"] == 0.0 and eng7.M_combo == 1.0, f"PATCH marker mismatch: {patch_events[0]}"
    respawn_events = [m for m in eng7.milestones if m.get("kind") == "incident_respawn"]
    assert len(respawn_events) == 1 and eng7.dead_breakdown_sec["busted_wasted"] >= 90.0, f"Expected respawn incident + surcharge: {respawn_events}, dead={eng7.dead_breakdown_sec}"

    # Pit Stop 7 Audit: Repeated on-foot steal_car / qte_lockpick on empty air (barricade) capped <=25s credit, >35s -> stationary_stall!
    eng8 = EpochScoreEngine(epoch_id=8, duration_sec=70, started_at_iso="2026-12-25T20:45:00+08:00")
    sc8 = 800
    for cycle in range(5):
        # Each cycle: 2s lock_and_approach (stationary) + 4s steal_car + 6s qte_lockpick = 10s steal/qte per cycle (50s total!)
        for sub in range(12):
            sc8 += 60
            if sub < 2:
                stack = ["main_loop", "steal_and_sell_car", "lock_and_approach_target"]
                tag = "pos:lock_docked"
            elif sub < 6:
                stack = ["main_loop", "steal_and_sell_car", "steal_car"]
                tag = "sf:steal_car"
            else:
                stack = ["main_loop", "steal_and_sell_car", "steal_car", "qte_lockpick"]
                tag = "sf:qte_lockpick"
            eng8.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 2.0, "vehFrac": 0.02, "lowerCenterVehFrac": 0.01},
                {"ok": True, "active": True, "stepCount": sc8, "activeCallStack": stack, "lastTag": tag},
                dt_sec=1.0,
                minimap_diff=0.3,
            )
    assert eng8.mission_sf_sec <= 25.0, f"On-foot empty-air steal/qte must cap <=25s credit: {eng8.mission_sf_sec}"
    assert eng8.dead_breakdown_sec["stationary_stall"] >= 14.0, f"On-foot empty-air steal/qte >35s must hit stationary_stall: {eng8.dead_breakdown_sec}"
    assert any(m.get("kind") == "incident_empty_steal" for m in eng8.milestones), f"Expected incident_empty_steal: {eng8.milestones}"

    # Pit Stop 9 Audit: env_interrupt (connected==false) charges 0 T_dead & RECONN logs cleanly with deltaB==0
    eng9 = EpochScoreEngine(epoch_id=9, duration_sec=60, started_at_iso="2026-12-25T21:15:00+08:00")
    for sec in range(1, 13):
        eng9.step({"ok": True, "connected": False, "aiRunning": False, "s1State": "unknown", "motionEma": 0.0}, {}, dt_sec=1.0)
    assert eng9.T_dead_min == 0.0 and eng9.env_interrupt_sec == 12.0, f"Disconnect must be env_interrupt not T_dead: T_dead={eng9.T_dead_min}"
    assert eng9.record_reconnect_event(detail="mid_run ok=True 3.2s") is True
    reconn_evts = [m for m in eng9.milestones if m.get("kind") == "env_reconnect"]
    assert len(reconn_evts) == 1 and reconn_evts[0]["label"] == "RECONN" and reconn_evts[0]["deltaB"] == 0.0 and eng9.M_combo == 1.0

    # Hour #4 + Scoreboard V2 Audit: Distance-Tiered Pay 'n' Spray Sells (<1.0 km = +3,000 vs >=1.0 km = +10,000+)
    eng10 = EpochScoreEngine(epoch_id=10, duration_sec=600, started_at_iso="2026-12-25T22:00:00+08:00")
    sc10 = 1000
    tr10: List[Dict[str, Any]] = []
    # Shop #1 (short hop 0.45 mi = 0.72 km < 1.0 km -> +3,000 pts, sellsShort1km=1)
    for sec in range(1, 181):
        sc10 += 60
        if sec <= 176:
            ocr_d1 = [f"{max(0.02, 0.45 - 0.01 * max(0, sec - 136)):.2f} 英里"] if sec > 136 else []
            eng10.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.0, "engineRunning": True, "gpsDetected": sec > 136, "v3LiveOCRSample": ocr_d1},
                {"ok": True, "active": True, "stepCount": sc10, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr10)},
                dt_sec=1.0, minimap_diff=4.5,
            )
        elif sec <= 179:
            if sec == 179:
                tr10.append({"step": sc10, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
            eng10.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "menu", "s1ActiveStates": ["is_menu"], "motionEma": 0.0, "gpsDetected": False},
                {"ok": True, "active": True, "stepCount": sc10, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "sf:sell_car_menu", "recentTransitions": list(tr10)},
                dt_sec=1.0, minimap_diff=0.0,
            )
        else:
            eng10.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": False},
                {"ok": True, "active": True, "stepCount": sc10, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell", "recentTransitions": list(tr10)},
                dt_sec=1.0, minimap_diff=1.5,
            )
    # Shop #2 (farther shop 0.85 mi = 1.37 km >= 1.0 km -> >= +10,000 pts, sellsOver1km=1, M_combo == 1.50!)
    for sec in range(181, 406):
        sc10 += 60
        if sec <= 401:
            ocr_d2 = [f"{max(0.02, 0.85 - 0.007 * max(0, sec - 281)):.2f} 英里"] if sec > 281 else []
            eng10.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.0, "engineRunning": True, "gpsDetected": sec > 281, "v3LiveOCRSample": ocr_d2},
                {"ok": True, "active": True, "stepCount": sc10, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr10)},
                dt_sec=1.0, minimap_diff=4.5,
            )
        elif sec <= 404:
            if sec == 404:
                tr10.append({"step": sc10, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
            eng10.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "menu", "s1ActiveStates": ["is_menu"], "motionEma": 0.0, "gpsDetected": False},
                {"ok": True, "active": True, "stepCount": sc10, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "sf:sell_car_menu", "recentTransitions": list(tr10)},
                dt_sec=1.0, minimap_diff=0.0,
            )
        else:
            eng10.step(
                {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": False},
                {"ok": True, "active": True, "stepCount": sc10, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell", "recentTransitions": list(tr10)},
                dt_sec=1.0, minimap_diff=1.5,
            )
    sells10 = [m for m in eng10.milestones if m.get("kind") == "car_sold"]
    assert len(sells10) == 2 and eng10.M_combo == 1.50, f"Expected 2 sells & M_combo=1.50: {sells10}, combo={eng10.M_combo}"
    assert sells10[0]["deltaB"] == 3000.0 and eng10.sells_short_1km == 1, f"Short <1km sell must earn 3000: {sells10[0]}"
    assert sells10[1]["deltaB"] >= 10000.0 and eng10.sells_over_1km == 1, f"Long >=1km sell must earn >=10000: {sells10[1]}"
    assert sells10[1]["deltaB"] > sells10[0]["deltaB"], f"Farther Shop #2 >=1km must earn > Shop #1 <1km: {sells10}"

    # Pit Stop 16 Zero-Cheating Regression Audit (12/12):
    # abandon_stubborn_car -> main_loop_next_round -> lock_approach_flank (even with legacy activeIntentNode="sell_car_menu" or non-car_sold menu_exited) MUST award 0 sells!
    eng11 = EpochScoreEngine(epoch_id=16, duration_sec=60, started_at_iso="2026-12-25T22:45:00+08:00")
    sc11 = 1100
    tr11: List[Dict[str, Any]] = []
    for sec in range(1, 10):
        sc11 += 60
        eng11.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.5, "engineRunning": True, "gpsDetected": True, "activeIntentNode": "sell_car_menu"},
            {"ok": True, "active": True, "stepCount": sc11, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr11)},
            dt_sec=1.0, minimap_diff=4.0,
        )
    # Simulate abandon_stubborn_car -> main_loop_next_round + false menu_exited return + on_foot lock_approach_flank with GPS still True
    tr11.append({"step": sc11 + 10, "type": "return", "from": "steal_and_sell_car", "to": "main_loop", "callee": "steal_and_sell_car", "reason": "abandon_stubborn_car"})
    tr11.append({"step": sc11 + 20, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "menu_exited"})
    for sec in range(10, 22):
        sc11 += 60
        tag = "main_loop_next_round" if sec == 10 else "pos:lock_approach_flank"
        eng11.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": True, "activeIntentNode": "sell_car_menu"},
            {"ok": True, "active": True, "stepCount": sc11, "activeCallStack": ["main_loop", "steal_and_sell_car", "lock_and_approach_target"], "lastTag": tag, "recentTransitions": list(tr11)},
            dt_sec=1.0, minimap_diff=0.5,
        )
    assert eng11.milestone_counts["car_sold"] == 0, f"abandon_stubborn_car / legacy activeIntentNode / menu_exited MUST award 0 sells: {eng11.milestone_counts}"
    # Even explicit car_sold return MUST NOT fire while gpsDetected is still True!
    tr11.append({"step": sc11 + 30, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
    eng11.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": True},
        {"ok": True, "active": True, "stepCount": sc11 + 60, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot", "recentTransitions": list(tr11)},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng11.milestone_counts["car_sold"] == 0, f"car_sold MUST NOT fire while gpsDetected==True: {eng11.milestone_counts}"
    # Only once gpsDetected clears (False) + clean post-sell on_foot -> awards 1 genuine car_sold!
    eng11.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.2, "gpsDetected": False},
        {"ok": True, "active": True, "stepCount": sc11 + 120, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot", "recentTransitions": list(tr11)},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng11.milestone_counts["car_sold"] == 1, f"Explicit car_sold return + gpsDetected=False + clean on_foot must award 1 sell: {eng11.milestone_counts}"

    # Pit Stop 17 Audit (13/13): K2_EMERGENCY_STOP honest incident logging + combo reset
    eng12 = EpochScoreEngine(epoch_id=17, duration_sec=60, started_at_iso="2026-12-25T23:15:00+08:00")
    eng12.clean_streak = 2
    eng12.M_combo = 1.5
    eng12.elapsed_sec = 47.0
    assert eng12.record_k2_stop_incident(detail="K2_ZERO_MOTION_STOP (6s)") is True
    k2_evts = [m for m in eng12.milestones if m.get("kind") == "incident_k2_stop"]
    assert len(k2_evts) == 1 and k2_evts[0]["isIncident"] is True and k2_evts[0]["deltaB"] == 0.0 and eng12.M_combo == 1.0

    # Pit Stop 19 Anti-Ghost-GPS Audit (14/14):
    # When minimapGpsConf is present and < 0.35 (e.g. 0.0), legacy gpsDetected=True/hasGpsAux=True MUST earn 0 gpsDrivingSec & 0 waypoint_set!
    eng13 = EpochScoreEngine(epoch_id=19, duration_sec=60, started_at_iso="2026-12-25T23:45:00+08:00")
    sc13 = 1300
    tr13: List[Dict[str, Any]] = []
    for sec in range(1, 12):
        sc13 += 60
        if sec == 2:
            tr13.append({"step": sc13, "type": "return", "from": "set_paynspray_waypoint", "to": "steal_and_sell_car", "callee": "set_paynspray_waypoint", "reason": "ok"})
        eng13.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.0, "engineRunning": True, "gpsDetected": True, "hasGpsAux": True, "waypointConfirmed": True, "minimapGpsConf": 0.0},
            {"ok": True, "active": True, "stepCount": sc13, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr13)},
            dt_sec=1.0, minimap_diff=4.5,
        )
    assert eng13.gps_driving_sec == 0.0 and eng13.milestone_counts["waypoint_set"] == 0, f"Ghost GPS (minimapGpsConf=0.0) must earn 0 GPS: drv={eng13.gps_driving_sec}, wp={eng13.milestone_counts}"
    # Now real Mint-Cyan GPS turns on (minimapGpsConf=0.85 for 4s) -> honestly accrues gpsDrivingSec & awards 1 waypoint_set!
    for sec in range(12, 16):
        sc13 += 60
        eng13.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.0, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.85},
            {"ok": True, "active": True, "stepCount": sc13, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr13)},
            dt_sec=1.0, minimap_diff=4.5,
        )
    assert eng13.gps_driving_sec == 4.0 and eng13.milestone_counts["waypoint_set"] == 1, f"Real minimapGpsConf=0.85 must accrue GPS & award 1 waypoint_set: drv={eng13.gps_driving_sec}, wp={eng13.milestone_counts}"

    # Pit Stop 37/38 Burnout-Smoke Stationary Wall-Pin Anti-Cheat Audit (15/16):
    # Pressing throttle (r2>=0.35) against a palm tree with rawFrameDiff<2.2, motion<3.5, minimapDiff<3.0
    # (even when burnout smoke spoofs egoSpeed=0.18, motionEma=1.6, and minimapDiff=1.4!) MUST block driving after
    # 3s debounce (<=3s total), reset combo, and charge >=12s into wall_pin T_dead over 20s!
    eng14 = EpochScoreEngine(epoch_id=38, duration_sec=60, started_at_iso="2026-12-26T04:15:00+08:00")
    eng14.clean_streak = 2
    eng14.M_combo = 1.5
    sc14 = 1400
    for sec in range(1, 21):
        sc14 += 60
        eng14.step(
            {
                "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
                "s1ActiveStates": ["is_in_vehicle"], "motionEma": 1.6, "egoSpeed": 0.1816,
                "rawFrameDiff": 0.99, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.85,
            },
            {
                "ok": True, "active": True, "stepCount": sc14,
                "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                "lastTag": "pos:gps_uturn_turn", "lastAction": {"r2": 0.48, "l2": 0.0},
            },
            dt_sec=1.0, minimap_diff=1.4,
        )
    assert eng14.driving_sec <= 3.0 and eng14.gps_driving_sec <= 3.0, f"Burnout pin must block driving after 3s debounce: drv={eng14.driving_sec}, gps={eng14.gps_driving_sec}"
    assert eng14.dead_breakdown_sec["wall_pin"] >= 12.0, f"20s burnout pin must charge >=12s wall_pin T_dead: {eng14.dead_breakdown_sec}"
    assert eng14.M_combo == 1.0, f"Burnout pin must reset combo to 1.0: M={eng14.M_combo}"
    assert any(m.get("kind") == "incident_wall_pin" for m in eng14.milestones), f"Expected burnout incident_wall_pin: {eng14.milestones}"
    # Verify breaking free cleanly (rawFrameDiff=6.5 >= 3.2) resumes honest driving accrual immediately!
    drv_before_escape14 = eng14.driving_sec
    b_before_escape14 = eng14.B
    wall_before_escape14 = eng14.dead_breakdown_sec["wall_pin"]
    for sec in range(21, 29):
        sc14 += 60
        eng14.step(
            {
                "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
                "s1ActiveStates": ["is_in_vehicle"], "motionEma": 3.0, "egoSpeed": 0.55,
                "rawFrameDiff": 6.5, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.85,
            },
            {
                "ok": True, "active": True, "stepCount": sc14,
                "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                "lastTag": "pos:corridor_sf_drive", "lastAction": {"r2": 0.58, "l2": 0.0},
            },
            dt_sec=1.0, minimap_diff=4.8,
        )
    assert (eng14.driving_sec - drv_before_escape14) == 8.0 and eng14.B > b_before_escape14 + 15.0, f"Clean escape (rawDiff=6.5) must resume honest driving B: drv={eng14.driving_sec - drv_before_escape14}, dB={eng14.B - b_before_escape14}"
    assert eng14.dead_breakdown_sec["wall_pin"] == wall_before_escape14, f"Clean escape must stop wall_pin T_dead: {eng14.dead_breakdown_sec}"

    # Pit Stop 38 30fps-in-54Hz Duplicate-Frame Driving Immunity Audit (16/16):
    # At 54 Hz sampling on 30 FPS GTA VI, >50% of 1Hz ticks land on duplicate frames (rawFrameDiff=0.04..0.47)
    # while actively driving (minimapDiff=9.5..15.3 OR motionEma>=3.5 OR alternating rawFrameDiff>=3.2)!
    # MUST earn 100% honest drivingSec (20/20s) and ZERO false wall_pin T_dead!
    eng15 = EpochScoreEngine(epoch_id=39, duration_sec=60, started_at_iso="2026-12-26T04:30:00+08:00")
    sc15 = 1500
    for sec in range(1, 21):
        sc15 += 60
        if sec <= 12:
            # High-speed driving with 75% duplicate 30fps rawFrameDiff samples (0.04..0.47) & real minimapDiff=10.2!
            raw_d = 0.11 if (sec % 4 != 0) else 6.4
            mot = 1.3 if (sec % 3 == 0) else 9.5
            mm_d = 10.2
        else:
            # Slow-speed driving (motion=2.1, minimapDiff=2.2) alternating 1 duplicate (0.11) + 1 real frame (4.4)
            raw_d = 0.11 if (sec % 2 == 1) else 4.4
            mot = 2.1
            mm_d = 2.2
        eng15.step(
            {
                "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
                "s1ActiveStates": ["is_in_vehicle"], "motionEma": mot, "egoSpeed": 0.35,
                "rawFrameDiff": raw_d, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.85,
            },
            {
                "ok": True, "active": True, "stepCount": sc15,
                "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                "lastTag": "pos:corridor_sf_drive", "lastAction": {"r2": 0.58, "l2": 0.0},
            },
            dt_sec=1.0, minimap_diff=mm_d,
        )
    assert eng15.driving_sec == 20.0, f"30fps-in-54Hz active driving must earn 20/20s honest drivingSec: drv={eng15.driving_sec}"
    assert eng15.dead_breakdown_sec["wall_pin"] == 0.0, f"30fps-in-54Hz active driving must incur 0.0s wall_pin: {eng15.dead_breakdown_sec}"

    # Pit Stop 39 Dry-Land Swim Farming & On-Foot Survival Re-Arm Audit (17/17):
    # Dry-land swim_to_shore_sf false trigger (never actually in_water) MUST award 0 survival_escape,
    # AND on-foot walking >=25s MUST NEVER re-arm _cycle_survival_count without a fresh car_stolen/car_sold!
    eng16 = EpochScoreEngine(epoch_id=40, duration_sec=120, started_at_iso="2026-12-26T04:45:00+08:00")
    sc16 = 1600
    for sec in range(1, 61):
        sc16 += 60
        is_swim_call = (sec % 10 in (1, 2, 3))
        eng16.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 2.2, "waterFrac": 0.0},
            {"ok": True, "active": True, "stepCount": sc16, "activeCallStack": ["main_loop", "swim_to_shore_sf" if is_swim_call else "steal_and_sell_car"], "lastTag": "pos:swim_to_shore" if is_swim_call else "pos:search"},
            dt_sec=1.0, minimap_diff=1.5,
        )
    assert eng16.milestone_counts["survival_escape"] == 0, f"Dry-land swim_to_shore must award 0 survival_escape: {eng16.milestone_counts}"
    # Now real water immersion (3s) -> genuine swim_to_shore escape onto shore (3s) -> earns exactly 1 honest survival_escape!
    for sec in range(61, 67):
        sc16 += 60
        in_w = (sec <= 63)
        eng16.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_water" if in_w else "on_foot", "s1ActiveStates": ["is_in_water" if in_w else "is_on_foot"], "motionEma": 2.0, "waterFrac": 0.85 if in_w else 0.0},
            {"ok": True, "active": True, "stepCount": sc16, "activeCallStack": ["main_loop", "swim_to_shore_sf"], "lastTag": "pos:swim_to_shore"},
            dt_sec=1.0, minimap_diff=1.5,
        )
    assert eng16.milestone_counts["survival_escape"] == 1, f"Real water -> shore escape must earn 1 survival_escape: {eng16.milestone_counts}"
    # 30s on-foot walk must NOT reset _cycle_survival_count!
    for sec in range(67, 97):
        sc16 += 60
        eng16.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.4, "waterFrac": 0.0},
            {"ok": True, "active": True, "stepCount": sc16, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:search"},
            dt_sec=1.0, minimap_diff=1.5,
        )
    assert eng16._cycle_survival_count == 1, f"On-foot walking alone must NOT reset _cycle_survival_count: {eng16._cycle_survival_count}"

    # Pit Stop 68 Police-Flash Stationary Spoof Immunity Audit (18/18):
    # 1★+ blue/red flashing minimap (both uniform additive AND spatial alpha-tinted red/blue vignette!)
    # while stationary MUST keep MinimapOdometer diff < 0.6 (< 1.0 NO_DISP), award 0 drivingSec, and charge >= 10s stationary_stall!
    # Real vehicle displacement WITH 1★+ flash active MUST still report diff >= 5.0!
    def _make_flash_frame_jpeg(map_shift: int, flash_mode: str = "none") -> bytes:
        im = Image.new("RGB", (320, 180), (45, 48, 55))
        dr = ImageDraw.Draw(im)
        # Draw crisp bottom-left minimap inside [x:0.03..0.21, y:0.78..0.94] -> x=9..67, y=140..169
        dr.rectangle((9, 140, 67, 169), fill=(30, 38, 48))
        for gx in range(12, 66, 10):
            xx = (gx + map_shift) % 58 + 9
            dr.line((xx, 140, xx, 169), fill=(180, 188, 195), width=2)
        for gy in (146, 155, 164):
            dr.line((9, gy, 67, gy), fill=(175, 182, 190), width=2)
        if flash_mode != "none":
            px = im.load()
            for yy in range(140, 170):
                for xx in range(9, 68):
                    r, g, b = px[xx, yy]
                    if flash_mode == "uniform_add":
                        px[xx, yy] = (min(255, r + 45), min(255, g + 45), min(255, b + 45))
                    elif flash_mode == "police_red":
                        # Spatial alpha-blended red siren tint (stronger on left half)
                        a = 0.30 + 0.12 * ((67 - xx) / 58.0)
                        px[xx, yy] = (int(r * (1 - a) + 235 * a), int(g * (1 - a) + 24 * a), int(b * (1 - a) + 28 * a))
                    elif flash_mode == "police_blue":
                        # Spatial alpha-blended blue siren tint (stronger on right half)
                        a = 0.30 + 0.12 * ((xx - 9) / 58.0)
                        px[xx, yy] = (int(r * (1 - a) + 24 * a), int(g * (1 - a) + 60 * a), int(b * (1 - a) + 245 * a))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    odom_pf = MinimapOdometer()
    assert odom_pf.feed_jpeg(_make_flash_frame_jpeg(0, "none"), now_ts=0.0) is None
    diff_uni = odom_pf.feed_jpeg(_make_flash_frame_jpeg(0, "uniform_add"), now_ts=2.0)
    assert diff_uni is not None and diff_uni < 0.25, f"Uniform additive flash must yield ~0 diff: {diff_uni}"
    diff_red = odom_pf.feed_jpeg(_make_flash_frame_jpeg(0, "police_red"), now_ts=4.0)
    assert diff_red is not None and diff_red < 0.60, f"1★ red siren tint while stationary must yield < 0.60: {diff_red}"
    diff_blue = odom_pf.feed_jpeg(_make_flash_frame_jpeg(0, "police_blue"), now_ts=6.0)
    assert diff_blue is not None and diff_blue < 0.60, f"1★ red->blue siren flash while stationary must yield < 0.60: {diff_blue}"
    diff_move_flash = odom_pf.feed_jpeg(_make_flash_frame_jpeg(4, "police_red"), now_ts=8.0)
    assert diff_move_flash is not None and diff_move_flash >= 5.0, f"Real displacement WITH 1★ flash must still yield >= 5.0: {diff_move_flash}"

    eng17 = EpochScoreEngine(epoch_id=69, duration_sec=60, started_at_iso="2026-12-26T12:00:00+08:00")
    eng17.clean_streak = 2
    eng17.M_combo = 1.5
    odom_e17 = MinimapOdometer()
    odom_e17.feed_jpeg(_make_flash_frame_jpeg(0, "police_red"), now_ts=0.0)
    sc17 = 1700
    for sec in range(1, 26):
        sc17 += 60
        mode = "police_blue" if (sec % 2 == 1) else "police_red"
        mm_d = odom_e17.feed_jpeg(_make_flash_frame_jpeg(0, mode), now_ts=float(sec))
        assert mm_d is not None and mm_d < 0.60, f"E68 c06 replay stationary flash diff too high: {mm_d}"
        eng17.step(
            {
                "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
                "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.4, "engineRunning": True,
                "gpsDetected": True, "minimapGpsConf": 0.85,
            },
            {
                "ok": True, "active": True, "stepCount": sc17,
                "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"],
                "lastTag": "pos:corridor_sf_drive", "lastAction": {"r2": 0.55, "l2": 0.0},
            },
            dt_sec=1.0,
            minimap_diff=mm_d,
        )
    assert eng17.driving_sec == 0.0, f"1★ flashing stationary planter-wedged van must earn 0.0s drivingSec: {eng17.driving_sec}"
    assert eng17.dead_breakdown_sec["stationary_stall"] >= 10.0, f"1★ flashing stationary van >=15s must charge NO_DISP stationary_stall: {eng17.dead_breakdown_sec}"
    assert eng17.M_combo == 1.0, f"1★ flashing stationary van must reset combo to 1.0: {eng17.M_combo}"

    # Pit Stop 69 False Respawn-Loading Guard Audit (19/19):
    # Intentional Pause/Map waypoint skills (menu_atlas / set_paynspray_waypoint) where S1 briefly tags dark pause screen
    # as s1=="loading" >= 5s MUST NOT false-charge busted_wasted or incident_respawn!
    # Real post-vehicle death/arrest loading (outside mission menu) MUST still charge >= 90s busted_wasted!
    eng18 = EpochScoreEngine(epoch_id=70, duration_sec=90, started_at_iso="2026-12-26T12:15:00+08:00")
    sc18 = 1800
    for sec in range(1, 20):
        sc18 += 60
        eng18.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.6, "engineRunning": True, "gpsDetected": False},
            {"ok": True, "active": True, "stepCount": sc18, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0, minimap_diff=4.0,
        )
    # 8s dark Pause/Map menu misclassified by S1 as "loading" while inside set_paynspray_waypoint / navigate_menu_atlas -> 0 busted_wasted!
    for sec in range(20, 28):
        sc18 += 60
        eng18.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "motionEma": 0.0, "engineRunning": False},
            {"ok": True, "active": True, "stepCount": sc18, "activeCallStack": ["main_loop", "steal_and_sell_car", "set_paynspray_waypoint", "navigate_menu_atlas"], "lastTag": "menu_atlas:pause_map"},
            dt_sec=1.0, minimap_diff=0.0,
        )
    assert eng18.dead_breakdown_sec["busted_wasted"] == 0.0, f"Intentional menu_atlas loading must NOT false-charge busted_wasted: {eng18.dead_breakdown_sec}"
    assert not any(m.get("kind") == "incident_respawn" for m in eng18.milestones), f"Intentional menu_atlas must NOT log incident_respawn: {eng18.milestones}"
    # Resume driving 6s, then real post-vehicle crash/arrest respawn loading (6s, NO mission menu!) -> MUST charge >= 90s busted_wasted!
    for sec in range(28, 34):
        sc18 += 60
        eng18.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.4, "engineRunning": True},
            {"ok": True, "active": True, "stepCount": sc18, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0, minimap_diff=4.0,
        )
    for sec in range(34, 41):
        sc18 += 60
        eng18.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "motionEma": 0.0, "engineRunning": False},
            {"ok": True, "active": True, "stepCount": sc18, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:wait_respawn"},
            dt_sec=1.0, minimap_diff=0.0,
        )
    assert eng18.dead_breakdown_sec["busted_wasted"] >= 90.0, f"Real post-vehicle respawn loading must charge >=90s busted_wasted: {eng18.dead_breakdown_sec}"
    assert any(m.get("kind") == "incident_respawn" for m in eng18.milestones), f"Real post-vehicle respawn must log incident_respawn: {eng18.milestones}"

    # Pit Stop 74 Silent FSM Halt Anti-Cheat Audit (20/20):
    # Exact Epoch #74 c04->c05 failure: aiRunning==True, fsm.active==False, activeCallStack==[], frozen stepCount=14930,
    # stale lastTag="pos:menu_atlas_wait_open", passing traffic spoofing motionEma=1.0 & minimapDiff=1.7!
    # MUST earn 0 B/driving after halt, honestly charge >= 20s stationary_stall T_dead, reset combo, and log incident_fsm_halt!
    eng19 = EpochScoreEngine(epoch_id=75, duration_sec=90, started_at_iso="2026-12-26T13:30:00+08:00")
    eng19.clean_streak = 2
    eng19.M_combo = 1.5
    sc19 = 14800
    for sec in range(1, 11):
        sc19 += 60
        eng19.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "motionEma": 2.8, "engineRunning": True},
            {"ok": True, "active": True, "stepCount": sc19, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0, minimap_diff=4.5,
        )
    b_before_halt = eng19.B
    # 30s silent FSM halt (active=False, activeCallStack=[], stepCount frozen at 14930, stale tag, fake motion=1.0!)
    for sec in range(11, 41):
        eng19.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 1.0, "engineRunning": False},
            {"ok": True, "active": False, "stepCount": 14930, "activeCallStack": [], "lastTag": "pos:menu_atlas_wait_open"},
            dt_sec=1.0, minimap_diff=1.7,
        )
    assert eng19.dead_breakdown_sec["stationary_stall"] >= 24.0, f"30s silent FSM halt must charge >=24s stationary_stall T_dead: {eng19.dead_breakdown_sec}"
    assert eng19.M_combo == 1.0, f"Silent FSM halt must reset combo to 1.0: M={eng19.M_combo}"
    assert eng19.B == b_before_halt, f"Silent FSM halt must earn 0 B(t): before={b_before_halt} after={eng19.B}"
    assert any(m.get("kind") == "incident_fsm_halt" for m in eng19.milestones), f"Silent FSM halt must log incident_fsm_halt: {eng19.milestones}"
    # Also test empty callStack + empty lastTag while active==True (10s -> >= 4s more stationary_stall!)
    stall_before_empty = eng19.dead_breakdown_sec["stationary_stall"]
    for sec in range(41, 51):
        eng19.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "motionEma": 0.9},
            {"ok": True, "active": True, "stepCount": 14930, "activeCallStack": [], "lastTag": ""},
            dt_sec=1.0, minimap_diff=1.7,
        )
    assert eng19.dead_breakdown_sec["stationary_stall"] >= stall_before_empty + 9.0, f"Empty callStack+lastTag must continue charging stationary_stall: {eng19.dead_breakdown_sec}"

    # Pit Stop 122 Busted/Wasted Honesty Audit (21/21):
    # 1) Traditional Chinese `落網` (incl. spaced `落 網`), `浪費`, `死亡`, `WASTED`, `BUSTED` OCR -> honest >= 90s busted_wasted!
    for idx_tok, tok_str in enumerate(["落網", "落 網", "浪費", "死亡", "WASTED", "BUSTED"]):
        eng20 = EpochScoreEngine(epoch_id=122 + idx_tok, duration_sec=60, started_at_iso="2026-12-27T01:25:00+08:00")
        eng20.clean_streak = 2
        eng20.M_combo = 1.5
        eng20.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 0.2, "v3LiveOCRSample": [tok_str]},
            {"ok": True, "active": True, "stepCount": 60, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:evade_police_drive"},
            dt_sec=1.0,
        )
        assert eng20.dead_breakdown_sec["busted_wasted"] >= 90.0, f"OCR token {tok_str!r} must charge >=90s busted_wasted: {eng20.dead_breakdown_sec}"
        assert eng20.M_combo == 1.0, f"OCR token {tok_str!r} must reset combo"
        assert any(m.get("kind") == "incident_busted" for m in eng20.milestones), f"OCR token {tok_str!r} must log incident_busted"

    # 2) Exact E122 c06 Replay: on-foot police chase -> 6s black s1=loading where opt_a emits `pos:paynspray_bay_settle`
    #    with destInMinimap=False & ocr=[] -> MUST NOT poison _sell_menu_confirmed_t or check enter_garage, MUST charge >= 90s busted_wasted!
    eng21 = EpochScoreEngine(epoch_id=122, duration_sec=90, started_at_iso="2026-12-27T01:25:00+08:00")
    sc21 = 0
    for sec in range(1, 20):
        sc21 += 60
        eng21.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 3.0, "route": {"destInMinimap": False}},
            {"ok": True, "active": True, "stepCount": sc21, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:evade_police_sprint"},
            dt_sec=1.0, minimap_diff=6.0,
        )
    for sec in range(20, 27):
        sc21 += 60
        tag_ld = "pos:loading_transition_wait" if sec < 24 else "pos:paynspray_bay_settle"
        eng21.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "motionEma": 0.0, "route": {"destInMinimap": False}},
            {"ok": True, "active": True, "stepCount": sc21, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": tag_ld},
            dt_sec=1.0, minimap_diff=0.0,
        )
    assert not eng21.checklist["enter_garage"]["done"], f"False paynspray_bay_settle on black arrest fade must NOT mark enter_garage done!"
    assert eng21.dead_breakdown_sec["busted_wasted"] >= 90.0, f"E122 c06 arrest respawn fade must charge >=90s busted_wasted: {eng21.dead_breakdown_sec}"
    assert any(m.get("kind") == "incident_respawn" for m in eng21.milestones), f"E122 c06 arrest respawn must log incident_respawn"

    # 3) Visual Center-Banner Detector (`落網` Busted + `WASTED` + 0% FP on normal daylight / garage frames)
    from PIL import Image, ImageDraw
    def _pil_to_jpeg(im_obj: Any) -> bytes:
        buf = io.BytesIO()
        im_obj.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    # Synthetic GTA VI cyan `落網` banner with dark vignette
    im_busted = Image.new("RGB", (320, 180), (14, 58, 86))
    dr_b = ImageDraw.Draw(im_busted)
    dr_b.rectangle([0, 0, 320, 28], fill=(8, 18, 26))
    dr_b.rectangle([0, 152, 320, 180], fill=(8, 18, 26))
    dr_b.rectangle([0, 0, 40, 180], fill=(8, 18, 26))
    dr_b.rectangle([280, 0, 320, 180], fill=(8, 18, 26))
    dr_b.rectangle([126, 78, 194, 102], fill=(235, 250, 255))
    odom_b = MinimapOdometer()
    odom_b.feed_jpeg(_pil_to_jpeg(im_busted), now_ts=10.0)
    assert odom_b.last_banner_event == "busted_banner", f"Expected busted_banner, got {odom_b.last_banner_event}"
    eng22 = EpochScoreEngine(epoch_id=122, duration_sec=60, started_at_iso="2026-12-27T01:25:00+08:00")
    eng22.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 2.0},
        {"ok": True, "active": True, "stepCount": 60, "activeCallStack": ["main_loop"], "lastTag": "pos:evade_police_drive"},
        dt_sec=1.0, banner_event=odom_b.last_banner_event,
    )
    assert eng22.dead_breakdown_sec["busted_wasted"] >= 90.0, f"Visual busted_banner must charge >=90s busted_wasted: {eng22.dead_breakdown_sec}"

    # Synthetic bright daylight frame -> MUST return None (0% FP)
    im_day = Image.new("RGB", (320, 180), (145, 165, 190))
    odom_b.feed_jpeg(_pil_to_jpeg(im_day), now_ts=12.0)
    assert odom_b.last_banner_event is None, f"Daylight frame must NOT trigger banner: {odom_b.last_banner_event}"

    # Real E122 c06 `落網` frame check (when present on disk)
    real_busted_p = Path("/tmp/e122_c06_busted_28p0.jpg")
    if real_busted_p.exists():
        odom_b.feed_jpeg(real_busted_p.read_bytes(), now_ts=14.0)
        assert odom_b.last_banner_event == "busted_banner", f"Real E122 c06 落網 frame must detect busted_banner, got {odom_b.last_banner_event}"

    # Scoreboard V2 Comprehensive Audit (22/22):
    # (a) Payout toast OCR (`已元交您` / `已付款` / `已支付`) -> verified sell (even without sell_car_menu return!)
    for idx_p, toast_line in enumerate(["給點顏色噴漆店 已元交您 $3,340", "已付款 $2,100", "已支付 $1,850"]):
        eng_v2a = EpochScoreEngine(epoch_id=153 + idx_p, duration_sec=60, started_at_iso="2026-12-27T09:00:00+08:00")
        eng_v2a.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 2.5, "gpsDetected": True, "v3LiveOCRSample": ["0.75 英里"]},
            {"ok": True, "active": True, "stepCount": 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0, minimap_diff=4.0,
        )
        eng_v2a.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.0, "gpsDetected": False, "v3LiveOCRSample": [toast_line]},
            {"ok": True, "active": True, "stepCount": 120, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot"},
            dt_sec=1.0, minimap_diff=1.5,
        )
        assert eng_v2a.milestone_counts["car_sold"] == 1 and eng_v2a.sells_over_1km == 1, f"Payout toast {toast_line!r} must trigger >=1km sell: {eng_v2a.sell_events}"

    # (b) Explicit FSM tag `pos:sell_confirmed_done` -> verified sell!
    eng_v2b = EpochScoreEngine(epoch_id=156, duration_sec=60, started_at_iso="2026-12-27T09:00:00+08:00")
    eng_v2b.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 2.0, "gpsDetected": True, "v3LiveOCRSample": ["156 英尺"]},
        {"ok": True, "active": True, "stepCount": 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
        dt_sec=1.0, minimap_diff=3.5,
    )
    eng_v2b.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.0, "gpsDetected": False},
        {"ok": True, "active": True, "stepCount": 120, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:sell_confirmed_done"},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng_v2b.milestone_counts["car_sold"] == 1 and eng_v2b.sells_short_1km == 1 and eng_v2b.sell_events[0]["tier"] == "<1km"

    # (c) Confirmed `sellConfirmModal` (`要以$3,340 出售嗎？ | 此操作無法復原。` + `cross`) -> exit on_foot + HUD Δcash > 0!
    eng_v2c = EpochScoreEngine(epoch_id=157, duration_sec=60, started_at_iso="2026-12-27T09:00:00+08:00")
    # Pre-sell cash $89,530 while driving 0.72 mi (1.16 km >= 1.0 km)
    eng_v2c.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 2.6, "gpsDetected": True, "v3LiveOCRSample": ["$89,530", "0.72 英里"]},
        {"ok": True, "active": True, "stepCount": 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
        dt_sec=1.0, minimap_diff=4.0,
    )
    # 2nd-step modal + cross press
    eng_v2c.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 0.0, "gpsDetected": False, "v3LiveOCRSample": ["給點顏色噴漆店 - 市中心", "要以$3,340 出售嗎？", "此操作無法復原。", "是", "否◎"]},
        {"ok": True, "active": True, "stepCount": 120, "activeCallStack": ["main_loop", "sell_car_menu"], "lastTag": "pos:sell_menu_confirm", "lastAction": {"buttons": ["cross"], "lx": 0.0, "r2": 0.0}},
        dt_sec=1.0, minimap_diff=0.0,
    )
    # Exit on_foot with unchanged cash ($89,530 -> Δcash == 0) MUST NOT fire!
    eng_v2c.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.0, "gpsDetected": False, "v3LiveOCRSample": ["$89,530"]},
        {"ok": True, "active": True, "stepCount": 180, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot"},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng_v2c.milestone_counts["car_sold"] == 0, "Modal+cross without Δcash>0 must NOT fire Signal C"
    # Cash ticks up to $92,870 (Δcash = +$3,340 > 0) -> FIRES verified >=1km sell!
    eng_v2c.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.0, "gpsDetected": False, "v3LiveOCRSample": ["$92,870"]},
        {"ok": True, "active": True, "stepCount": 240, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot"},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng_v2c.milestone_counts["car_sold"] == 1 and eng_v2c.sells_over_1km == 1 and eng_v2c.sell_events[0]["payoutUsd"] == 3340

    # (d) True Goal-Approach `distClosedKm` (Anti-Looping + OCR Glitch Rejection)
    eng_v2d = EpochScoreEngine(epoch_id=158, duration_sec=60, started_at_iso="2026-12-27T09:00:00+08:00")
    # Drive 1.20 km -> 0.50 km in 0.10 km steps (exact 0.70 km closed -> +560 B goal-approach bonus!)
    for i, d_km in enumerate([1.20, 1.10, 1.00, 0.90, 0.80, 0.70, 0.60, 0.50]):
        eng_v2d.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 3.0, "egoSpeed": 0.58, "gpsDetected": True, "v3LiveOCRSample": [f"{d_km:.2f} 公里"]},
            {"ok": True, "active": True, "stepCount": (i + 1) * 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"lx": 0.05, "r2": 0.65}},
            dt_sec=1.0, minimap_diff=5.0,
        )
    assert abs(eng_v2d.dist_closed_km - 0.70) < 0.01, f"Expected 0.70km closed, got {eng_v2d.dist_closed_km}"
    b_at_closest = eng_v2d.B
    # Inject single-tick OCR glitch (15.0 km) + idle loop driving 0.55 -> 0.70 -> 0.60 -> 0.55 km -> 0.00 km added & 0 flat GPS bonus!
    for j, d_txt in enumerate(["15.0 公里", "0.58 公里", "0.66 公里", "0.60 公里", "0.55 公里"]):
        eng_v2d.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 3.0, "egoSpeed": 0.58, "gpsDetected": True, "v3LiveOCRSample": [d_txt]},
            {"ok": True, "active": True, "stepCount": (10 + j) * 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"lx": 0.05, "r2": 0.65}},
            dt_sec=1.0, minimap_diff=5.0,
        )
    assert abs(eng_v2d.dist_closed_km - 0.70) < 0.01, f"Looping & OCR spike must NOT increase distClosedKm: {eng_v2d.dist_closed_km}"
    # Each loop tick earns ONLY base driving (2.0 * 1.0 = 2.0/s) and ZERO flat GPS bonus -> 5 ticks == exact +10.0 B!
    assert abs((eng_v2d.B - b_at_closest) - 10.0) < 0.5, f"Looping must earn 0 flat GPS bonus (expected ~10.0 B base, got {eng_v2d.B - b_at_closest:.2f})"

    # (e) Driving Quality Q_drive: Clean Smooth Fast vs Crashy Wobbly Slow + On-Foot Sprint Flip Exclusion!
    eng_clean = EpochScoreEngine(epoch_id=159, duration_sec=60, started_at_iso="2026-12-27T09:00:00+08:00")
    eng_sloppy = EpochScoreEngine(epoch_id=160, duration_sec=60, started_at_iso="2026-12-27T09:00:00+08:00")
    # 10s violent on-foot sprint lx flips (±0.9) on eng_clean MUST yield 0.000 vehicle flipsPerSec!
    for s in range(1, 11):
        eng_clean.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 2.0, "egoSpeed": 0.0},
            {"ok": True, "active": True, "stepCount": s * 60, "activeCallStack": ["main_loop", "lock_and_approach_target"], "lastTag": "pos:evade_police_sprint", "lastAction": {"lx": 0.9 if (s % 2 == 0) else -0.9, "r2": 0.0}},
            dt_sec=1.0, minimap_diff=2.0,
        )
    assert eng_clean.flips_per_sec() == 0.0, f"On-foot sprint must NEVER count as vehicle flipsPerSec: {eng_clean.flips_per_sec()}"
    for s in range(11, 36):
        d_km = max(0.05, 1.30 - 0.05 * (s - 11))
        eng_clean.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 3.5, "egoSpeed": 0.62, "gpsDetected": True, "audio": {"crashImpact": 0.05, "scrape": 0.0}, "v3LiveOCRSample": [f"{d_km:.2f} 公里"]},
            {"ok": True, "active": True, "stepCount": s * 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"lx": 0.05, "r2": 0.68}},
            dt_sec=1.0, minimap_diff=6.0,
        )
        eng_sloppy.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 1.2, "egoSpeed": 0.14, "gpsDetected": True, "audio": {"crashImpact": 0.85 if (s % 5 == 0) else 0.1, "scrape": 0.60 if (s % 5 == 2) else 0.0}, "v3LiveOCRSample": ["1.20 公里"]},
            {"ok": True, "active": True, "stepCount": s * 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"lx": 0.55 if (s % 2 == 0) else -0.55, "r2": 0.35}},
            dt_sec=1.0, minimap_diff=2.0,
        )
    assert eng_clean.Q_drive >= 1.20 and eng_clean.flips_per_sec() == 0.0 and eng_clean.crashes_per_min() == 0.0, f"Clean fast smooth drive expected Q_drive>=1.20: Q={eng_clean.Q_drive}"
    assert eng_sloppy.Q_drive <= 0.72 and eng_sloppy.crashes_per_min() >= 6.0 and eng_sloppy.flips_per_sec() >= 0.8, f"Crashy wobbly slow drive expected Q_drive<=0.72: Q={eng_sloppy.Q_drive} cpm={eng_sloppy.crashes_per_min()} fps={eng_sloppy.flips_per_sec()}"
    assert eng_clean.S > eng_clean.legacy_S and eng_sloppy.S < eng_sloppy.legacy_S, "Q_drive must uplift clean score & penalize sloppy score vs legacyScore"

    # (f) Real E149 c04 telemetry modal check (when present on disk)
    e149_tel = Path("/tmp/e149_c04_tel.jsonl")
    if e149_tel.exists():
        modal_hits = 0
        dist_hits = 0
        with e149_tel.open("r", encoding="utf-8") as fh:
            for idx_l, ln in enumerate(fh):
                if idx_l % 10 != 0:
                    continue
                row = json.loads(ln)
                ocrs = row.get("v3LiveOCRSample") or []
                if _detect_sell_confirm_modal(ocrs):
                    modal_hits += 1
                if _parse_hud_distance_km(ocrs) is not None:
                    dist_hits += 1
        assert modal_hits >= 50 and dist_hits >= 20, f"Real E149 c04 replay expected >=50 modal & >=20 dist hits: modal={modal_hits}, dist={dist_hits}"

    # Scoreboard V2 Audit #23: Offline-Runner HUD Compass Distance OCR (`HudCompassDistOcr` -> 0% :8766 cruise OCR overhead!)
    assert abs((_parse_hud_distance_km(["0.40-英里"]) or 0.0) - 0.6437) < 0.001, "Hyphen-noise '0.40-英里' must parse to 0.6437 km"
    assert abs((_parse_hud_distance_km(["0.77 英量"]) or 0.0) - 1.2392) < 0.001, "426x240 CJK glyph confusion '0.77 英量' must parse to 1.2392 km"
    assert abs((_parse_hud_distance_km(["450 英只"]) or 0.0) - 0.1372) < 0.001, "426x240 CJK feet confusion '450 英只' must parse to 0.1372 km"
    compass_test = HudCompassDistOcr()
    real_e158_p = Path("/tmp/e158_live_end.jpg")
    if real_e158_p.exists():
        d_e158, ln_e158 = compass_test.read_distance_km(real_e158_p.read_bytes())
        assert d_e158 is not None and abs(d_e158 - 0.6437) < 0.02, f"Real E158 frame must read 0.40 mi (~0.644 km), got {d_e158} ({ln_e158})"
    real_e163_p = Path("/tmp/e163_live_end.jpg")
    if real_e163_p.exists():
        d_e163, ln_e163 = compass_test.read_distance_km(real_e163_p.read_bytes())
        assert d_e163 is not None and abs(d_e163 - 1.2392) < 0.02, f"Real E163 frame must read 0.77 mi (~1.239 km), got {d_e163} ({ln_e163})"
    for ref_p_str, exp_km in (
        ("/tmp/e145_day_sunlit_720p.png", 0.6920),
        ("/tmp/e143_night_dark_720p.png", 0.7242),
    ):
        rp = Path(ref_p_str)
        if rp.exists():
            d_ref, ln_ref = compass_test.read_distance_km(rp.read_bytes())
            assert d_ref is not None and abs(d_ref - exp_km) < 0.02, f"{rp.name} expected ~{exp_km} km, got {d_ref} ({ln_ref})"
    neg_p = Path("/tmp/e110_check_42s.jpg")
    if neg_p.exists():
        d_neg, ln_neg = compass_test.read_distance_km(neg_p.read_bytes())
        assert d_neg is None, f"Non-GPS frame {neg_p.name} must return None (0% FP), got {d_neg} ({ln_neg})"

    # Simulate E158 highway approach (`0.64 mi -> 0.11 mi = 0.853 km`) with EMPTY `v3LiveOCRSample=[]` fed via `hud_dist_km`!
    eng_hud = EpochScoreEngine(epoch_id=160, duration_sec=60, started_at_iso="2026-12-27T11:30:00+08:00")
    for idx_h, mi_val in enumerate([0.64, 0.58, 0.52, 0.46, 0.40, 0.34, 0.28, 0.22, 0.16, 0.11]):
        eng_hud.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 3.4, "egoSpeed": 0.56, "gpsDetected": True, "minimapGpsConf": 0.90, "v3LiveOCRSample": []},
            {"ok": True, "active": True, "stepCount": (idx_h + 1) * 60, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "lastAction": {"lx": 0.04, "r2": 0.68}},
            dt_sec=1.0,
            minimap_diff=5.2,
            hud_dist_km=round(mi_val * 1.60934, 4),
        )
    assert abs(eng_hud.dist_closed_km - 0.853) < 0.01, f"E158 hud_dist_km replay must close ~0.853 km with empty v3LiveOCRSample, got {eng_hud.dist_closed_km}"
    assert eng_hud.hud_dist_reads == 10 and eng_hud.to_live_payload()["current"]["hudDistReads"] == 10 and eng_hud.series[-1]["hudDistKm"] is not None, "hudDistKm / hudDistReads telemetry must be logged"
    # Confirm stealToSellDistKm captured 0.64 mi = 1.03 km (>= 1.0 km full tier!) when sold!
    eng_hud.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.0, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["給點顏色噴漆店 已元交您 $2,950"]},
        {"ok": True, "active": True, "stepCount": 700, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot"},
        dt_sec=1.0,
        minimap_diff=1.5,
    )
    assert eng_hud.sells_over_1km == 1 and eng_hud.sell_events[0]["stealToSellDistKm"] >= 1.02, f"Expected >=1km sell from hud_dist_km initial 0.64mi: {eng_hud.sell_events}"

    # Scoreboard V2 Audit #24 (E205 c17->c18 False-Sell Regression Guard — Triple-Lock):
    # 1) OCR parsers: -$671 bail fine must NEVER parse as positive cash, MUST detect negative cash delta,
    #    and tutorial tooltip '提示：在給點顏色噴漆店日 登記載具會移除它的追蹤器。' must NOT count as real Pay 'n' Spray shop UI!
    assert _parse_hud_cash_usd(["$88,059", "-$671"]) == 88059
    assert _parse_hud_cash_usd(["$88,059 -$671"]) == 88059
    assert _parse_hud_cash_usd(["-$671"]) is None
    assert _detect_negative_cash_delta_ocr(["$88,059", "-$671"]) == (True, 671)
    assert _detect_negative_cash_delta_ocr(["$88,059"]) == (False, None)
    e205_tip = ["提示：在給點顏色噴漆", "店日 登記載具會移除它的", "追蹤器。"]
    e205_tip_compact = re.sub(r"\s+", "", " ".join(e205_tip)).lower()
    assert _is_paynspray_tutorial_tip_ocr(e205_tip_compact) is True
    assert _has_real_paynspray_menu_ocr(e205_tip_compact) is False
    assert _has_real_paynspray_menu_ocr("給點顏色噴漆店-市中心存放的載具出售載具賺錢") is True

    # 2) Exact E205 c17->c18 Replay: GPS drive ($88,730) -> busted ('落網') -> 6s loading -> respawn on_foot with
    #    $88,059 + '-$671' + tutorial tooltip -> FSM blind sell_car_menu returns car_sold at +19s -> pos:marina_pier_escape -> 0 sells!
    eng_e205 = EpochScoreEngine(epoch_id=205, duration_sec=200, started_at_iso="2026-12-27T23:30:00+08:00")
    sc205 = 0
    tr205: List[Dict[str, Any]] = []
    for sec in range(1, 11):
        sc205 += 60
        eng_e205.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 2.8, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.9, "v3LiveOCRSample": ["$88,730"]},
            {"ok": True, "active": True, "stepCount": sc205, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr205)},
            dt_sec=1.0, minimap_diff=4.0,
        )
    # t=11..12: Busted!
    for sec in range(11, 13):
        sc205 += 60
        eng_e205.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 0.1, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["落網"]},
            {"ok": True, "active": True, "stepCount": sc205, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr205)},
            dt_sec=1.0, minimap_diff=0.0,
        )
    # t=13..18: Black loading fade
    for sec in range(13, 19):
        sc205 += 60
        eng_e205.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "motionEma": 0.0, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": []},
            {"ok": True, "active": True, "stepCount": sc205, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:loading_transition_wait", "recentTransitions": list(tr205)},
            dt_sec=1.0, minimap_diff=0.0,
        )
    # t=19..28: Respawned at police station on_foot with RED -$671 bail fine + Pay 'n' Spray tutorial tooltip -> blind sell_car_menu!
    for sec in range(19, 29):
        sc205 += 60
        ocr_r = ["$88,059", "-$671"] + e205_tip if sec <= 22 else e205_tip
        if sec == 28:
            tr205.append({"step": sc205, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
        eng_e205.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.2, "gpsDetected": False, "minimapGpsConf": 0.0, "route": {"destInMinimap": False}, "v3LiveOCRSample": ocr_r},
            {"ok": True, "active": True, "stepCount": sc205, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "pos:sell_menu_confirm" if sec >= 24 else "pos:sell_menu_wait", "recentTransitions": list(tr205)},
            dt_sec=1.0, minimap_diff=1.0,
        )
    # t=29..31: Marina pier on_foot escape right after blind sell_car_menu return -> MUST award 0 sells & NOT check enter_garage!
    for sec in range(29, 32):
        sc205 += 60
        eng_e205.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.5, "gpsDetected": False, "minimapGpsConf": 0.0, "route": {"destInMinimap": False}, "v3LiveOCRSample": ["$88,059"]},
            {"ok": True, "active": True, "stepCount": sc205, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:marina_pier_escape", "recentTransitions": list(tr205)},
            dt_sec=1.0, minimap_diff=1.5,
        )
    assert eng_e205.milestone_counts["car_sold"] == 0, f"E205 c17->c18 post-busted -$671 tooltip false sell MUST award 0 sells: {eng_e205.sell_events}"
    assert not eng_e205.checklist["enter_garage"]["done"], "Post-busted tutorial tooltip must NOT mark enter_garage done"

    # 3) Recovery >60s after busted: genuine steal + GPS drive + Pay 'n' Spray menu + car_sold return -> MUST still award 1 real sell!
    for sec in range(32, 95):
        sc205 += 60
        eng_e205.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 3.0, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.9, "route": {"destInMinimap": sec >= 88}, "v3LiveOCRSample": ["$88,059"]},
            {"ok": True, "active": True, "stepCount": sc205, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr205)},
            dt_sec=1.0, minimap_diff=4.5,
        )
    tr205.append({"step": sc205 + 60, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
    eng_e205.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "menu", "motionEma": 0.0, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["給點顏色噴漆店 - 市中心", "存放的載具", "出售載具賺錢"]},
        {"ok": True, "active": True, "stepCount": sc205 + 60, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "pos:sell_menu_confirm", "recentTransitions": list(tr205)},
        dt_sec=1.0, minimap_diff=0.0,
    )
    eng_e205.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.3, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["$91,400"]},
        {"ok": True, "active": True, "stepCount": sc205 + 120, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot", "recentTransitions": list(tr205)},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng_e205.milestone_counts["car_sold"] == 1 and eng_e205.sell_events[0]["payoutUsd"] == 3341, f"Genuine post-recovery sale (>60s after busted) must award 1 sell: {eng_e205.sell_events}"

    # 4) Even WITHOUT busted (>60s), uncorroborated fsm_car_sold (gpsLocks=0, destInMinimap=False, no shop OCR, deltaCash<=0) MUST award 0 sells!
    eng_uncorr = EpochScoreEngine(epoch_id=206, duration_sec=120, started_at_iso="2026-12-27T23:55:00+08:00")
    tr_u: List[Dict[str, Any]] = []
    for sec in range(1, 5):
        eng_uncorr.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 1.8, "gpsDetected": False, "minimapGpsConf": 0.0, "route": {"destInMinimap": False}, "v3LiveOCRSample": ["$88,059"]},
            {"ok": True, "active": True, "stepCount": sec * 60, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:steal_getaway", "recentTransitions": list(tr_u)},
            dt_sec=1.0, minimap_diff=2.0,
        )
    tr_u.append({"step": 300, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
    eng_uncorr.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.0, "gpsDetected": False, "minimapGpsConf": 0.0, "route": {"destInMinimap": False}, "v3LiveOCRSample": e205_tip},
        {"ok": True, "active": True, "stepCount": 300, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "pos:sell_confirmed_done", "recentTransitions": list(tr_u)},
        dt_sec=1.0, minimap_diff=1.0,
    )
    eng_uncorr.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.2, "gpsDetected": False, "minimapGpsConf": 0.0, "route": {"destInMinimap": False}, "v3LiveOCRSample": ["$88,059"]},
        {"ok": True, "active": True, "stepCount": 360, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot", "recentTransitions": list(tr_u)},
        dt_sec=1.0, minimap_diff=1.2,
    )
    assert eng_uncorr.milestone_counts["car_sold"] == 0, f"Uncorroborated fsm_car_sold without GPS/shop/cash proof MUST award 0 sells: {eng_uncorr.sell_events}"

    # 5) Negative cash drop ($88,730 -> $88,059 bail fine, even WITHOUT busted detection & WITH prior GPS!) MUST veto fsm_car_sold!
    eng_bail = EpochScoreEngine(epoch_id=207, duration_sec=120, started_at_iso="2026-12-27T23:55:00+08:00")
    tr_b: List[Dict[str, Any]] = []
    for sec in range(1, 6):
        eng_bail.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 2.5, "gpsDetected": True, "minimapGpsConf": 0.9, "v3LiveOCRSample": ["$88,730"]},
            {"ok": True, "active": True, "stepCount": sec * 60, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive", "recentTransitions": list(tr_b)},
            dt_sec=1.0, minimap_diff=4.0,
        )
    tr_b.append({"step": 360, "type": "return", "from": "sell_car_menu", "to": "steal_and_sell_car", "callee": "sell_car_menu", "reason": "car_sold"})
    eng_bail.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.1, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["$88,059", "-$671"]},
        {"ok": True, "active": True, "stepCount": 360, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:post_sell_foot", "recentTransitions": list(tr_b)},
        dt_sec=1.0, minimap_diff=1.0,
    )
    assert eng_bail.milestone_counts["car_sold"] == 0, f"Negative bail fine (-$671 / cash drop) MUST veto fsm_car_sold: {eng_bail.sell_events}"

    # Scoreboard V2 Audit #25 (Exact Epoch #211 SELL #3 c19 False-Negative Regression Guard):
    # Shop menu standalone '$405' (repair) and '2+$3,060 $3745' (retail value) MUST NOT poison _latest_hud_cash_usd
    # from $85,579 -> $405/$3745 (which caused delta_cash_usd = -81,834 < 0 to veto '已元交您 $3,060'!)
    c19_repair_ocr = ["給點顏色噴漆店 - 市中心", "u", "服務", "存放的載具", "RI", "修理", "重新噴漆", "登記", "出售", "$405", "修復引擎和碰撞損傷。", "評級", "317", "購買 X", "511", "離開"]
    c19_sell_ocr = ["給點顏色噴漆店 - 市中心", "u", "服務", "存放的載具", "修理", "重新噴漆", "登記", "出售", "2+$3,060 $3745", "出售載具賺錢", "可出售", "評級", "317", "X", "5111", "離開"]
    assert _parse_hud_cash_usd(c19_repair_ocr) is None, "Shop menu standalone $405 repair price must NOT parse as HUD cash"
    assert _parse_hud_cash_usd(c19_sell_ocr) is None, "Shop menu $3745 retail price must NOT parse as HUD cash"
    assert _parse_payout_toast_usd(["YG", "給點顏色噴漆店", "已元交您 $3,060"]) == (True, 3060)
    assert _parse_payout_toast_usd(["給點顏色噴漆店", "已移交您 $3,060"]) == (True, 3060)

    eng_e211 = EpochScoreEngine(epoch_id=211, duration_sec=120, started_at_iso="2026-12-28T02:33:22+08:00")
    for sec in range(1, 6):
        eng_e211.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 2.6, "engineRunning": True, "gpsDetected": True, "minimapGpsConf": 0.92, "v3LiveOCRSample": ["$85,579", "0.27 英里"]},
            {"ok": True, "active": True, "stepCount": sec * 60, "activeCallStack": ["main_loop", "steal_and_sell_car", "opt_a_toggle_shield"], "lastTag": "pos:corridor_sf_drive"},
            dt_sec=1.0, minimap_diff=4.0,
        )
    # Enter Pay 'n' Spray shop menu with $405 repair & $3745 value & confirm modal
    eng_e211.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 0.0, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": c19_repair_ocr},
        {"ok": True, "active": True, "stepCount": 360, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "pos:sell_menu_nav"},
        dt_sec=1.0, minimap_diff=0.0,
    )
    eng_e211.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 0.0, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": c19_sell_ocr},
        {"ok": True, "active": True, "stepCount": 420, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "pos:sell_menu_confirm"},
        dt_sec=1.0, minimap_diff=0.0,
    )
    eng_e211.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 0.0, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["給點顏色噴漆店 - 市中心", "要以$3,060 出售嗎？", "此操作無法復原。"]},
        {"ok": True, "active": True, "stepCount": 480, "activeCallStack": ["main_loop", "steal_and_sell_car", "sell_car_menu"], "lastTag": "pos:sell_menu_confirm", "lastAction": {"buttons": ["cross"]}},
        dt_sec=1.0, minimap_diff=0.0,
    )
    # Exit on foot -> 5s later payout toast '給點顏色噴漆店 已元交您 $3,060' arrives without HUD balance in OCR!
    eng_e211.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.2, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": []},
        {"ok": True, "active": True, "stepCount": 540, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:lock_acquire_target"},
        dt_sec=1.0, minimap_diff=1.5,
    )
    eng_e211.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.2, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["YG", "給點顏色噴漆店", "已元交您 $3,060"]},
        {"ok": True, "active": True, "stepCount": 600, "activeCallStack": ["main_loop", "steal_and_sell_car"], "lastTag": "pos:lock_acquire_target"},
        dt_sec=1.0, minimap_diff=1.5,
    )
    assert eng_e211.milestone_counts["car_sold"] == 1 and eng_e211.sells_short_1km == 1 and eng_e211.sell_events[0]["payoutUsd"] == 3060, f"E211 SELL #3 exact replay must record 1 sell ($3,060): {eng_e211.sell_events}"
    assert eng_e211.M_combo == 1.25, f"E211 SELL #3 must lift M_combo to 1.25, got {eng_e211.M_combo}"

    # Scoreboard V2 Audit #26 (#1591 Frozen-frameId >= 12s Chiaki Freeze Watchdog):
    assert _extract_stream_frame_id({"frameId": 1261068}) == 1261068
    assert _extract_stream_frame_id({"v3Telemetry": {"frameId": 1261068}}) == 1261068
    ft = StreamFreezeTracker(stale_threshold_sec=12.0)
    # Normal advancing frames -> never frozen
    for fid in (1261000, 1261030, 1261068):
        is_frz, got_fid, stale_s = ft.update({"connected": True, "v3Telemetry": {"frameId": fid}}, 1.0)
        assert (not is_frz) and got_fid == fid and stale_s == 0.0
    # Frozen at 1261068 for 11s -> not yet frozen; at 12s -> triggers frozen self-heal!
    for sec in range(1, 12):
        is_frz, _, stale_s = ft.update({"connected": True, "v3Telemetry": {"frameId": 1261068}}, 1.0)
        assert not is_frz and abs(stale_s - sec) < 1e-6
    is_frz, got_fid, stale_s = ft.update({"connected": True, "v3Telemetry": {"frameId": 1261068}}, 1.0)
    assert is_frz and got_fid == 1261068 and stale_s >= 12.0, f"Expected frozen at 12s: {is_frz}, {stale_s}"
    # Frame resumes -> immediately clears stale counter
    is_frz, got_fid, stale_s = ft.update({"connected": True, "v3Telemetry": {"frameId": 1261128}}, 1.0)
    assert (not is_frz) and got_fid == 1261128 and stale_s == 0.0
    # Disconnected -> resets cleanly
    is_frz, _, stale_s = ft.update({"connected": False}, 1.0)
    assert (not is_frz) and stale_s == 0.0

    # Scoreboard V2 Audit #27 & #28 (#1607 --hybrid-gf / --takeover-act-conf / --takeover-ood-conf CLI + Override Builder):
    # 27) Default (no --hybrid-gf) preserves 100% SF (takeoverActConf=1.01, takeoverOodConf=1.01, drivingMode="sf_100pct", v41NavCondActive=False)
    a_def = parse_args([])
    assert a_def.hybrid_gf is False and a_def.takeover_act_conf is None and abs(a_def.takeover_ood_conf - 0.35) < 1e-6
    sample_ov = {
        "ok": True,
        "version": 1,
        "stageMasks": {"driving": True},
        "v41NavCondActive": True,
        "nodeParams": {
            "opt_a_toggle_shield": {"wRoad": 0.34, "takeoverActConf": 0.48, "takeoverOodConf": 0.35, "v41NavCondActive": True},
            "opt_a_driving_shield": {"wRoad": 0.34, "takeoverActConf": 0.48, "takeoverOodConf": 0.35, "v41NavCondActive": True},
        },
    }
    ov_sf, mode_sf, act_sf, ood_sf = _build_driving_overrides_payload(sample_ov, hybrid_gf=False, v41_nav_cond8=True)
    assert mode_sf == "sf_100pct" and act_sf == 1.01 and ood_sf == 1.01 and ov_sf["v41NavCondActive"] is False
    assert "ok" not in ov_sf and ov_sf["stageMasks"] == {"driving": True}
    for k_node in ("opt_a_toggle_shield", "opt_a_driving_shield"):
        assert ov_sf["nodeParams"][k_node]["takeoverActConf"] == 1.01
        assert ov_sf["nodeParams"][k_node]["takeoverOodConf"] == 1.01
        assert ov_sf["nodeParams"][k_node]["v41NavCondActive"] is False
        assert ov_sf["nodeParams"][k_node]["wRoad"] == 0.34
    assert payload["drivingMode"] == "sf_100pct" and payload["v41NavCondActive"] is False and payload["takeoverActConf"] == 1.01 and payload["takeoverOodConf"] == 1.01
    hist_def = eng.to_history_entry()
    assert hist_def["drivingMode"] == "sf_100pct" and hist_def["v41NavCondActive"] is False and hist_def["takeoverActConf"] == 1.01 and hist_def["takeoverOodConf"] == 1.01

    # 28) --hybrid-gf on V4.0 (v41_nav_cond8=False) pushes Hybrid 2.0 thresholds (0.60/0.35 default & custom overrides, v41NavCondActive=False)
    a_hyb = parse_args(["--hybrid-gf"])
    assert a_hyb.hybrid_gf is True and a_hyb.takeover_act_conf is None and abs(a_hyb.takeover_ood_conf - 0.35) < 1e-6
    ov_hyb, mode_hyb, act_hyb, ood_hyb = _build_driving_overrides_payload(
        sample_ov, hybrid_gf=a_hyb.hybrid_gf, takeover_act_conf=a_hyb.takeover_act_conf, takeover_ood_conf=a_hyb.takeover_ood_conf, v41_nav_cond8=False
    )
    assert mode_hyb == "hybrid_gf_sf" and act_hyb == 0.60 and ood_hyb == 0.35 and ov_hyb["v41NavCondActive"] is False
    for k_node in ("opt_a_toggle_shield", "opt_a_driving_shield"):
        assert ov_hyb["nodeParams"][k_node]["takeoverActConf"] == 0.60
        assert ov_hyb["nodeParams"][k_node]["takeoverOodConf"] == 0.35
        assert ov_hyb["nodeParams"][k_node]["v41NavCondActive"] is False
        assert ov_hyb["nodeParams"][k_node]["wRoad"] == 0.34
    a_cust = parse_args(["--hybrid-gf", "--takeover-act-conf", "0.55", "--takeover-ood-conf", "0.30"])
    ov_cust, mode_cust, act_cust, ood_cust = _build_driving_overrides_payload(
        sample_ov, hybrid_gf=a_cust.hybrid_gf, takeover_act_conf=a_cust.takeover_act_conf, takeover_ood_conf=a_cust.takeover_ood_conf, v41_nav_cond8=False
    )
    assert mode_cust == "hybrid_gf_sf" and act_cust == 0.55 and ood_cust == 0.30 and ov_cust["v41NavCondActive"] is False
    assert ov_cust["nodeParams"]["opt_a_toggle_shield"]["takeoverActConf"] == 0.55
    assert ov_cust["nodeParams"]["opt_a_driving_shield"]["takeoverOodConf"] == 0.30
    eng_hyb = EpochScoreEngine(epoch_id=221, duration_sec=60, driving_mode="hybrid_gf_sf", takeover_act_conf=0.60, takeover_ood_conf=0.35)
    p_hyb = eng_hyb.to_live_payload()
    h_hyb = eng_hyb.to_history_entry()
    assert p_hyb["drivingMode"] == "hybrid_gf_sf" and p_hyb["v41NavCondActive"] is False and p_hyb["takeoverActConf"] == 0.60 and p_hyb["takeoverOodConf"] == 0.35
    assert h_hyb["drivingMode"] == "hybrid_gf_sf" and h_hyb["v41NavCondActive"] is False and h_hyb["takeoverActConf"] == 0.60 and h_hyb["takeoverOodConf"] == 0.35
    json.dumps(p_hyb, allow_nan=False)
    json.dumps(h_hyb, allow_nan=False)

    # Scoreboard V2 Audit #29 (#1740 Exact E236 c16/c17 TOPFUN RC Drone Van Fee False-Sell Regression Guard):
    # Paying the $250 RC Drone Van entry fee triggers '頂趣無人機1/4 費用已支付' ('Fee paid'), which previously
    # matched generic '已支付' with payoutUsd=None! Must return (False, None) and award 0 sells while preserving
    # genuine Pay 'n' Spray payout toasts ('已移交您 $3,060', '已元交您 $3,060', '已付款 $2,100', '已支付 $1,850').
    e236_rc_c16 = ["TURFLV", "WONLINE！", "碩頂趣無人機1/4", "費用已支付", "LEONIDA'S #1 RC", "& MODEL STORE"]
    e236_rc_c17 = ["FUIE", "1-999-TOPFUN", "頂趣無人機1/4", "費用已支付、", "LEONIDA'S #1RC", "& MODEL STORE"]
    e236_rc_fee_prompt = ["支付入場費（$250）", "頂趣無人機1/4"]
    assert _parse_payout_toast_usd(e236_rc_c16) == (False, None), "E236 c16 RC Drone Van '費用已支付' MUST be rejected"
    assert _parse_payout_toast_usd(e236_rc_c17) == (False, None), "E236 c17 TOPFUN RC Drone Van '費用已支付' MUST be rejected"
    assert _parse_payout_toast_usd(e236_rc_fee_prompt) == (False, None), "RC entry fee prompt MUST be rejected"
    assert _parse_payout_toast_usd(["費用已支付"]) == (False, None), "Bare '費用已支付' fee toast MUST be rejected"
    assert _parse_payout_toast_usd(["已支付"]) == (False, None), "Bare '已支付' without USD/shop context MUST be rejected"
    assert _parse_payout_toast_usd(["已支付 $250"]) == (False, None), "Small $250 generic fee payment MUST be rejected"
    assert _parse_payout_toast_usd(["給點顏色噴漆店", "已元交您 $3,060"]) == (True, 3060)
    assert _parse_payout_toast_usd(["給點顏色噴漆店", "已移交您 $3,060"]) == (True, 3060)
    assert _parse_payout_toast_usd(["已付款 $2,100"]) == (True, 2100)
    assert _parse_payout_toast_usd(["已支付 $1,850"]) == (True, 1850)

    eng_e236 = EpochScoreEngine(epoch_id=236, duration_sec=60, started_at_iso="2026-12-28T15:02:00+08:00")
    for sec, ocr_rows in enumerate([e236_rc_fee_prompt, e236_rc_c16, e236_rc_c17, ["費用已支付"], ["已支付"]], start=1):
        eng_e236.step(
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 1.1, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ocr_rows},
            {"ok": True, "active": True, "stepCount": sec * 60, "activeCallStack": ["main_loop", "steal_and_sell_car", "qte_lockpick"], "lastTag": "pos:lockpick_wait_ring"},
            dt_sec=1.0, minimap_diff=1.0,
        )
    # Even an unambiguous token with payoutUsd=None during on_foot lockpick without GPS/shop corroboration MUST award 0 sells!
    eng_e236.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "motionEma": 0.9, "gpsDetected": False, "minimapGpsConf": 0.0, "v3LiveOCRSample": ["已移交您"]},
        {"ok": True, "active": True, "stepCount": 360, "activeCallStack": ["main_loop", "steal_and_sell_car", "qte_lockpick"], "lastTag": "pos:lockpick_wait_ring"},
        dt_sec=1.0, minimap_diff=0.8,
    )
    assert eng_e236.milestone_counts["car_sold"] == 0 and not eng_e236.sell_events, (
        f"E236 RC Drone Van / uncorroborated payoutUsd=None MUST award 0 sells: {eng_e236.sell_events}"
    )

    # Scoreboard V2 Audit #30 (#1744 V4.1 Hybrid 2.5 Auto-Wiring — caps.navCond8 == true -> v41NavCondActive=True & takeoverActConf=0.48 default):
    assert _detect_v41_nav_cond8({"caps": {"navCond8": True, "singleAxisPedal": True}}) is True
    assert _detect_v41_nav_cond8({"config": {"caps": {"navCond8": True}}}) is True
    assert _detect_v41_nav_cond8({"caps": {"navCond8": False}}) is False
    assert _detect_v41_nav_cond8({}) is False
    assert _detect_v41_nav_cond8(None) is False
    assert _resolve_hybrid_takeover_act_conf(None, v41_nav_cond8=True) == 0.48
    assert _resolve_hybrid_takeover_act_conf(None, v41_nav_cond8=False) == 0.60
    assert _resolve_hybrid_takeover_act_conf(0.52, v41_nav_cond8=True) == 0.52
    assert _resolve_hybrid_takeover_act_conf(0.52, v41_nav_cond8=False) == 0.52

    ov_v41, mode_v41, act_v41, ood_v41 = _build_driving_overrides_payload(
        sample_ov, hybrid_gf=True, takeover_act_conf=a_hyb.takeover_act_conf, takeover_ood_conf=a_hyb.takeover_ood_conf, v41_nav_cond8=True
    )
    assert mode_v41 == "hybrid_gf_sf" and act_v41 == 0.48 and ood_v41 == 0.35 and ov_v41["v41NavCondActive"] is True
    for k_node in ("opt_a_toggle_shield", "opt_a_driving_shield"):
        assert ov_v41["nodeParams"][k_node]["v41NavCondActive"] is True
        assert ov_v41["nodeParams"][k_node]["takeoverActConf"] == 0.48
        assert ov_v41["nodeParams"][k_node]["takeoverOodConf"] == 0.35
        assert ov_v41["nodeParams"][k_node]["wRoad"] == 0.34
    # Explicit CLI --takeover-act-conf still wins on V4.1 while preserving v41NavCondActive=True!
    a_v41_cli = parse_args(["--hybrid-gf", "--takeover-act-conf", "0.52", "--takeover-ood-conf", "0.30"])
    ov_v41_cli, mode_v41_cli, act_v41_cli, ood_v41_cli = _build_driving_overrides_payload(
        sample_ov, hybrid_gf=a_v41_cli.hybrid_gf, takeover_act_conf=a_v41_cli.takeover_act_conf, takeover_ood_conf=a_v41_cli.takeover_ood_conf, v41_nav_cond8=True
    )
    assert mode_v41_cli == "hybrid_gf_sf" and act_v41_cli == 0.52 and ood_v41_cli == 0.30 and ov_v41_cli["v41NavCondActive"] is True
    assert ov_v41_cli["nodeParams"]["opt_a_toggle_shield"]["takeoverActConf"] == 0.52
    assert ov_v41_cli["nodeParams"]["opt_a_toggle_shield"]["v41NavCondActive"] is True
    eng_v41 = EpochScoreEngine(
        epoch_id=238, duration_sec=60, driving_mode="hybrid_gf_sf", takeover_act_conf=0.48, takeover_ood_conf=0.35, v41_nav_cond_active=True
    )
    p_v41 = eng_v41.to_live_payload()
    h_v41 = eng_v41.to_history_entry()
    assert p_v41["v41NavCondActive"] is True and p_v41["takeoverActConf"] == 0.48 and p_v41["takeoverOodConf"] == 0.35
    assert h_v41["v41NavCondActive"] is True and h_v41["takeoverActConf"] == 0.48 and h_v41["takeoverOodConf"] == 0.35
    json.dumps(p_v41, allow_nan=False)
    json.dumps(h_v41, allow_nan=False)

    # Scoreboard V2 Audit #31 (#1957 Hardened load_ai_slot: pre-load Pause/Map exit even with '給點顏色噴漆店' legend + <20s no-loading retry ONCE!)
    # Case A: Stuck on Pause Map with '給點顏色噴漆店' legend -> circle tap exits to on_foot BEFORE load_ai_slot;
    #         Attempt 1 settles fast at 15.0s (< 20.0s) WITHOUT loading -> triggers retry ONCE -> Attempt 2 sees loading screen & settles!
    sim_t = {"now": 0.0}
    sim_calls: List[Tuple[str, Any]] = []
    sim_status_queue = (
        [
            # Pre-exit check 1: stuck on Pause Map with Pay 'n' Spray legend token!
            {"connected": True, "s1State": "map", "s1ActiveStates": ["is_map"], "v3LiveOCRSample": ["給點顏色噴漆店"]},
            # Pre-exit check 2 (after circle tap): back in clean gameplay!
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": []},
        ]
        # Attempt 1 settle (1s/poll): menu for 4s, then on_foot -> hits min_wait_sec=14.0 at t=14s (streak=1) and t=15s (streak=2) -> elapsed=15.0 < 20.0!
        + [{"connected": True, "s1State": "menu", "s1ActiveStates": ["is_menu"]}] * 4
        + [{"connected": True, "s1State": "on_foot", "s1ActiveStates": []}] * 12
        # Retry pre-exit check: already clean gameplay (in_water counts as clean gameplay -> 0 taps!)
        + [{"connected": True, "s1State": "in_water", "s1ActiveStates": []}]
        # Attempt 2 settle (1s/poll): menu 4s -> real loading screen 14s -> on_foot -> settles at 20s with sawLoading=True!
        + [{"connected": True, "s1State": "menu", "s1ActiveStates": ["is_menu"]}] * 4
        + [{"connected": True, "s1State": "loading", "s1ActiveStates": ["is_loading"]}] * 14
        + [{"connected": True, "s1State": "on_foot", "s1ActiveStates": []}] * 4
    )
    sim_idx = {"i": 0}
    def _mock_http_retry(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        sim_calls.append((url.split("/api/")[-1], body))
        if url.endswith("/api/v3/status"):
            j = min(sim_idx["i"], len(sim_status_queue) - 1)
            sim_idx["i"] += 1
            return 200, sim_status_queue[j]
        if url.endswith("/api/v3/fixture/load_ai_slot"):
            return 200, {"ok": True}
        return 200, {"ok": True}
    def _mock_sleep(sec: float) -> None:
        sim_t["now"] += float(sec)
    rep_retry = _load_ai_slot_with_verify(
        "http://127.0.0.1:8766", 6, epoch_id=258,
        min_wait_sec=14.0, max_wait_sec=34.0, poll_interval_sec=1.0, tap_sleep_sec=0.0,
        retry_suspicious_sec=20.0, http_fn=_mock_http_retry, sleep_fn=_mock_sleep, clock_fn=lambda: sim_t["now"],
    )
    assert rep_retry["preExit"]["ok"] is True and rep_retry["preExit"]["circleTaps"] == 1, f"Expected 1 pre-exit circle tap: {rep_retry}"
    assert rep_retry["retried"] is True and rep_retry["attempts"] == 2, f"Expected 1 retry on <20s no-loading settle: {rep_retry}"
    assert rep_retry["settle"]["sawLoading"] is False and rep_retry["settle"]["elapsedSec"] < 20.0
    assert rep_retry["retryPreExit"]["ok"] is True and rep_retry["retryPreExit"]["circleTaps"] == 0, "in_water must be treated as clean gameplay (0 taps)"
    assert rep_retry["retrySettle"]["sawLoading"] is True and rep_retry["ok"] is True
    # Verify circle tap happened BEFORE the first load_ai_slot POST!
    first_ctrl_i = next(i for i, (ep, _) in enumerate(sim_calls) if ep == "control")
    first_slot_i = next(i for i, (ep, _) in enumerate(sim_calls) if ep == "v3/fixture/load_ai_slot")
    assert first_ctrl_i < first_slot_i, "Pre-load circle exit MUST run BEFORE load_ai_slot!"

    # Case B: Clean normal load with real loading screen settles on attempt 1 with ZERO retry!
    sim_t2 = {"now": 0.0}
    sim_q2 = (
        [{"connected": True, "s1State": "on_foot", "s1ActiveStates": []}]
        + [{"connected": True, "s1State": "loading", "s1ActiveStates": ["is_loading"]}] * 14
        + [{"connected": True, "s1State": "on_foot", "s1ActiveStates": []}] * 4
    )
    sim_i2 = {"i": 0}
    def _mock_http_ok(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        if url.endswith("/api/v3/status"):
            j = min(sim_i2["i"], len(sim_q2) - 1)
            sim_i2["i"] += 1
            return 200, sim_q2[j]
        return 200, {"ok": True}
    def _mock_sleep2(sec: float) -> None:
        sim_t2["now"] += float(sec)
    rep_ok = _load_ai_slot_with_verify(
        "http://127.0.0.1:8766", 6, epoch_id=258,
        min_wait_sec=14.0, max_wait_sec=34.0, poll_interval_sec=1.0, tap_sleep_sec=0.0,
        retry_suspicious_sec=20.0, http_fn=_mock_http_ok, sleep_fn=_mock_sleep2, clock_fn=lambda: sim_t2["now"],
    )
    assert rep_ok["ok"] is True and rep_ok["attempts"] == 1 and rep_ok["retried"] is False and rep_ok["settle"]["sawLoading"] is True

    # Audit #32: Active-Perception CLI (--entry-skill & --entry-cfg-json) + FSM load forwarding + Spatial-Memory / Pitch / Parallax / Wall-Reaction telemetry
    parsed_ap_args = parse_args([
        "--entry-skill", "active_spatial_explore",
        "--entry-cfg-json", '{"mode":"mixed","roundIndex":3}',
        "--hybrid-gf",
    ])
    assert parsed_ap_args.entry_skill == "active_spatial_explore"
    assert json.loads(parsed_ap_args.entry_cfg_json) == {"mode": "mixed", "roundIndex": 3}

    ap_calls: List[Tuple[str, Any]] = []
    def _mock_ap_http(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        ap_calls.append((url.split("/api/")[-1], body))
        if url.endswith("/api/v3/fsm/overrides") and method == "GET":
            return 200, {"overrides": {}}
        return 200, {"ok": True}

    ap_setup = _ensure_100pct_sf_and_main_loop(
        "http://127.0.0.1:8766",
        hotload_manifest=True,
        hybrid_gf=True,
        v41_nav_cond8=True,
        entry_skill="active_spatial_explore",
        entry_cfg={"mode": "mixed", "roundIndex": 3},
        http_fn=_mock_ap_http,
    )
    assert ap_setup["entrySkill"] == "active_spatial_explore"
    assert ap_setup["entryCfg"] == {"mode": "mixed", "roundIndex": 3}
    cfg_posts = [b for ep, b in ap_calls if ep == "v3/config" and isinstance(b, dict)]
    assert cfg_posts and cfg_posts[0]["defaultMinimalFSMEntrySkill"] == "active_spatial_explore"
    load_posts = [b for ep, b in ap_calls if ep == "v3/fsm/load" and isinstance(b, dict)]
    if BUNDLE_MANIFEST_PATH.exists():
        assert load_posts and load_posts[0]["entrySkill"] == "active_spatial_explore"
        assert load_posts[0]["entryCfg"] == {"mode": "mixed", "roundIndex": 3}

    # Verify E359 (#3171/#3173) K5 auto-heal actually restarts halted FSM via stop_ai -> start_ai when --no-hotload & aiRunning==True
    heal_log: List[str] = []
    mock_state = {"aiRunning": True, "fsmActive": False, "stopReason": "K5_STATE_OVER_30S:mission_continuous_idle"}
    def _mock_k5_http(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        ep = url.split("/api/")[-1]
        if ep == "v3/fsm/overrides" and method == "GET":
            return 200, {"overrides": {}}
        if ep == "action" and isinstance(body, dict):
            act = str(body.get("action") or "")
            heal_log.append(f"action:{act}")
            if act == "stop_ai":
                mock_state["aiRunning"] = False
                mock_state["fsmActive"] = False
            elif act == "start_ai":
                # Faithful to NativeChiakiSession.swift:1339 (`guard !isAIRunning else { return }`)!
                if not mock_state["aiRunning"]:
                    mock_state["aiRunning"] = True
                    mock_state["fsmActive"] = True
                    mock_state["stopReason"] = ""
            return 200, {"ok": True}
        if ep == "v3/fsm/status" and method == "GET":
            return 200, {"active": mock_state["fsmActive"], "emergencyStop": False, "stopReason": mock_state["stopReason"]}
        heal_log.append(f"{method}:{ep}")
        return 200, {"ok": True}

    k5_rep, k5_fsm = _auto_heal_halted_fsm(
        "http://127.0.0.1:8766",
        was_ai_running=True,
        no_hotload=True,
        entry_skill="main_loop",
        http_fn=_mock_k5_http,
        sleep_fn=lambda _s: None,
    )
    assert k5_rep["restartMethod"] == "stop_ai+start_ai", f"Expected stop_ai+start_ai, got {k5_rep}"
    assert k5_rep["restartedActive"] is True and k5_fsm.get("active") is True and k5_rep["postStopReason"] == ""
    assert "POST:v3/fsm/load" not in heal_log, "no_hotload=True MUST NOT call /api/v3/fsm/load!"
    assert heal_log.index("action:stop_ai") < heal_log.index("action:start_ai"), f"stop_ai MUST precede start_ai: {heal_log}"

    # Verify aiRunning==False skips redundant stop_ai and calls start_ai directly
    heal_log2: List[str] = []
    mock_state2 = {"aiRunning": False, "fsmActive": False, "stopReason": "ai_stopped_mid_epoch"}
    def _mock_k5_http2(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        ep = url.split("/api/")[-1]
        if ep == "v3/fsm/overrides" and method == "GET":
            return 200, {"overrides": {}}
        if ep == "action" and isinstance(body, dict):
            act = str(body.get("action") or "")
            heal_log2.append(f"action:{act}")
            if act == "start_ai":
                mock_state2["aiRunning"] = True
                mock_state2["fsmActive"] = True
                mock_state2["stopReason"] = ""
            return 200, {"ok": True}
        if ep == "v3/fsm/status" and method == "GET":
            return 200, {"active": mock_state2["fsmActive"], "emergencyStop": False, "stopReason": mock_state2["stopReason"]}
        return 200, {"ok": True}

    k5_rep2, _ = _auto_heal_halted_fsm(
        "http://127.0.0.1:8766",
        was_ai_running=False,
        no_hotload=True,
        http_fn=_mock_k5_http2,
        sleep_fn=lambda _s: None,
    )
    assert k5_rep2["restartMethod"] == "start_ai" and k5_rep2["restartedActive"] is True
    assert "action:stop_ai" not in heal_log2 and "action:start_ai" in heal_log2

    eng_ap = EpochScoreEngine(
        epoch_id=999, duration_sec=60,
        entry_skill="active_spatial_explore",
        entry_cfg={"mode": "mixed", "roundIndex": 3},
    )
    for t_i in range(6):
        pitch_v = -48.0 if t_i < 2 else (6.5 if t_i == 2 else -2.0)
        p_active = (t_i in (1, 2))
        wall_hit = (t_i in (3, 4))
        eng_ap.step(
            {
                "connected": True, "aiRunning": True, "s1State": "in_vehicle", "motionEma": 1.2,
                "bev25cm": {
                    "pitchDeg": pitch_v, "topDownActive": pitch_v <= -25.0,
                    "parallaxFusionActive": p_active, "parallaxFramesFused": 8 if p_active else 0,
                    "voxelConfidenceGain": 0.24 if p_active else 0.0,
                    "l5ContactLocked": wall_hit, "cmdArcBlocked": wall_hit, "cmdArcClearM": 0.9 if wall_hit else 9.0,
                },
            },
            {
                "active": True, "stepCount": t_i + 1,
                "activeCallStack": ["active_spatial_explore"],
                "lastTag": "ap:scan memSpots=4 memChecked=30 memConsistent=27 memConflicts=3 memCorrected=3 memConsistencyPct=90.0" if t_i >= 4 else "ap:scan",
                "lastAction": {"r2": 0.65 if t_i == 3 else 0.0, "l2": 0.45 if t_i == 4 else 0.0},
            },
            dt_sec=1.0,
        )
    ap_live = eng_ap.to_live_payload()
    ap_hist = eng_ap.to_history_entry()
    ap_sum = ap_live["activePerception"]
    assert ap_live["entrySkill"] == "active_spatial_explore" and ap_hist["entrySkill"] == "active_spatial_explore"
    assert ap_sum["pitchMinDeg"] == -48.0 and ap_sum["pitchMaxDeg"] == 6.5 and ap_sum["topDownSec"] == 2.0
    assert ap_sum["parallaxActiveSec"] == 2.0 and ap_sum["parallaxMaxFramesFused"] == 8 and ap_sum["parallaxPeakConfGain"] == 0.24
    assert ap_sum["wallReactionCount"] == 1 and ap_sum["wallReactionP50Sec"] == 1.0
    assert ap_sum["memSpots"] == 4 and ap_sum["memChecked"] == 30 and ap_sum["memConflicts"] == 3 and ap_sum["memCorrected"] == 3 and ap_sum["memConsistencyPct"] == 90.0
    assert json.loads(json.dumps(ap_live, allow_nan=False))["activePerception"]["memConsistencyPct"] == 90.0

    # Audit #33: V3.4 Honest Crash Counting (1s peak-hold + Audio/Kinematic corroboration + radio-drowned L5 hit + 0 FP EDM radio straight)
    eng_honest_crash = EpochScoreEngine(epoch_id=97, duration_sec=30)
    # 1) Clean EDM radio straight (`crashImpactPeak1s=0.48` kick drum with steady `egoSpeed=0.45`, no L5) -> MUST be 0 crashes!
    for s_i in range(6):
        eng_honest_crash.step(
            {
                "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
                "motionEma": 3.8, "egoSpeed": 0.45, "gpsDetected": True,
                "audio": {"crashImpact": 0.12, "crashImpactPeak1s": 0.48, "scrape": 0.0, "scrapePeak1s": 0.05},
                "bev25cm": {"l5ContactLocked": False},
            },
            {"active": True, "stepCount": s_i + 1, "activeCallStack": ["main_loop", "corridor_sf_drive"]},
            dt_sec=1.0,
        )
    assert eng_honest_crash._crash_events == 0, f"Steady EDM kick straight must log 0 crashes, got {eng_honest_crash._crash_events}"
    # 2) Real SELL #11 42.7ms wall bang (`crashImpact=0.08` decayed at 1Hz poll, `crashImpactPeak1s=0.46` + speed drop 0.45->0.18) -> MUST count 1 crash!
    eng_honest_crash.step(
        {
            "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
            "motionEma": 1.1, "egoSpeed": 0.18, "gpsDetected": True,
            "audio": {"crashImpact": 0.08, "crashImpactPeak1s": 0.46, "scrape": 0.0, "scrapePeak1s": 0.10},
            "bev25cm": {"l5ContactLocked": False},
        },
        {"active": True, "stepCount": 7, "activeCallStack": ["main_loop", "corridor_sf_drive"]},
        dt_sec=1.0,
    )
    assert eng_honest_crash._crash_events == 1, f"1s peak-hold + speed-drop hit must count 1 crash, got {eng_honest_crash._crash_events}"
    # 3) Hard wall impact while radio drowns audio (`crashPeak=0.10`, `l5ContactLocked=True`, speed drop 0.30->0.04 after 4s cooldown) -> MUST count 2nd crash!
    for s_i in range(4):
        eng_honest_crash.step(
            {
                "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
                "motionEma": 2.4, "egoSpeed": 0.30, "gpsDetected": True,
                "audio": {"crashImpact": 0.05, "crashImpactPeak1s": 0.10, "scrape": 0.0, "scrapePeak1s": 0.0},
                "bev25cm": {"l5ContactLocked": False},
            },
            {"active": True, "stepCount": 8 + s_i, "activeCallStack": ["main_loop", "corridor_sf_drive"]},
            dt_sec=1.0,
        )
    eng_honest_crash.step(
        {
            "ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle",
            "motionEma": 0.4, "egoSpeed": 0.04, "gpsDetected": True,
            "audio": {"crashImpact": 0.05, "crashImpactPeak1s": 0.10, "scrape": 0.0, "scrapePeak1s": 0.0},
            "bev25cm": {"l5ContactLocked": True},
        },
        {"active": True, "stepCount": 12, "activeCallStack": ["main_loop", "corridor_sf_drive"]},
        dt_sec=1.0,
    )
    assert eng_honest_crash._crash_events == 2, f"Radio-drowned L5 wall hit must count 2nd crash, got {eng_honest_crash._crash_events}"

    # Audit #34 (#2577 Safe Water-Trap Auto-Reload Watchdog: 45s natural swim escape -> pause+release -> read-only load_ai_slot(2)
    # -> dry-land OCR/status/frame verification -> water_reload_slot2 timeline marker -> max 2/epoch + 60s cooldown + forbidden slot guard!)
    from PIL import Image as _PilImage

    def _make_solid_jpeg(rgb: Tuple[int, int, int]) -> bytes:
        buf = io.BytesIO()
        _PilImage.new("RGB", (64, 36), color=rgb).save(buf, format="JPEG")
        return buf.getvalue()

    jpeg_ocean = _make_solid_jpeg((18, 92, 148))
    jpeg_black = _make_solid_jpeg((2, 2, 2))
    jpeg_dry_street = _make_solid_jpeg((136, 128, 118))

    eng_wt = EpochScoreEngine(epoch_id=313, duration_sec=720)
    wt_v3_water = {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_water", "s1ActiveStates": ["is_in_water"], "waterFrac": 0.82, "motionEma": 0.7}
    wt_fsm_swim = {"ok": True, "active": True, "stepCount": 100, "activeCallStack": ["main_loop", "swim_to_shore_sf"], "lastTag": "pos:swim_shore"}

    # 34A: 44s real water -> MUST NOT reload yet (lets FSM swim_to_shore_sf escape naturally!); escaping at t=45s resets timer to 0!
    for s_i in range(44):
        eng_wt.step(wt_v3_water, {**wt_fsm_swim, "stepCount": 100 + s_i * 60}, dt_sec=1.0)
    assert eng_wt._water_cont_sec == 44.0
    wt_http_unused: List[str] = []
    def _mock_unused_http(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        wt_http_unused.append(url)
        return 200, {"ok": True}
    rep_44 = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
        epoch_id=313, now_monotonic=44.0, remaining_epoch_sec=650.0,
        reload_count=0, last_reload_monotonic=-999.0,
        http_fn=_mock_unused_http, sleep_fn=lambda _s: None, clock_fn=lambda: 44.0, frame_bytes_fn=None,
    )
    assert rep_44["triggered"] is False and rep_44["reason"] == "below_water_threshold" and not wt_http_unused
    # Natural escape onto shore resets _water_cont_sec cleanly!
    eng_wt.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.04, "motionEma": 1.1},
        {"ok": True, "active": True, "stepCount": 3000, "activeCallStack": ["main_loop", "find_car"], "lastTag": "pos:on_shore"},
        dt_sec=1.0,
    )
    assert eng_wt._water_cont_sec == 0.0

    # 34B: Dark-pier '潛水' OCR counts as real water on foot (NOT in_vehicle), and forbidden slots (1, 7) are strictly rejected!
    eng_wt.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle"], "waterFrac": 0.0, "v3LiveOCRSample": ["潛水"]},
        {"ok": True, "active": True, "stepCount": 3060, "activeCallStack": ["main_loop", "corridor_sf_drive"]},
        dt_sec=1.0,
    )
    assert eng_wt._water_cont_sec == 0.0, "in_vehicle must never trigger swim OCR water timer"
    for s_i in range(45):
        # Mix open-water + dark-pier '潛水' OCR frames so both paths are verified!
        v3_tick = (
            {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.0, "v3LiveOCRSample": ["R1", "潛水"], "motionEma": 0.4}
            if s_i >= 40
            else wt_v3_water
        )
        eng_wt.step(v3_tick, {**wt_fsm_swim, "stepCount": 3120 + s_i * 60}, dt_sec=1.0)
    assert eng_wt._water_cont_sec == 45.0
    for bad_slot in (0, 1, 7, 9):
        rep_bad = _maybe_handle_water_trap_reload(
            "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
            epoch_id=313, now_monotonic=120.0, remaining_epoch_sec=600.0,
            slot=bad_slot, http_fn=_mock_unused_http, sleep_fn=lambda _s: None, clock_fn=lambda: 120.0, frame_bytes_fn=None,
        )
        assert rep_bad["triggered"] is False and rep_bad["reason"] == f"forbidden_slot_{bad_slot}" and not wt_http_unused

    # 34C: Continuous 45s water trap -> stop_ai -> control/release -> load_ai_slot(2) -> rejects splash OCR, hidden minimap, ocean & black frames
    # -> verifies 2 consecutive dry-land frames -> logs water_reload_slot2 -> ensure_fsm -> start_ai -> fresh clip!
    wt_clock = {"now": 120.0}
    wt_events: List[Tuple[str, Any]] = []
    wt_status_q = (
        # Pre-exit check (in_water is clean gameplay -> 0 circle taps)
        [{"connected": True, "s1State": "in_water", "s1ActiveStates": ["is_in_water"], "waterFrac": 0.80}]
        # _wait_for_ai_slot_load_complete: 15s loading + 2s on_foot settle
        + [{"connected": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "waterFrac": 0.0}] * 15
        + [{"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.0}] * 2
        # _verify_dry_land_after_slot_load:
        + [
            # 1) Cal Hampton loading splash tip OCR -> rejected!
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.0, "minimapVisible": True, "v3LiveOCRSample": ["提示：使用 L2 煞車"]},
            # 2) Minimap hidden during splash art -> rejected!
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.0, "minimapVisible": False, "v3LiveOCRSample": []},
            # 3) Status looks on_foot, but frame is solid ocean water -> rejected!
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.05, "minimapVisible": True, "v3LiveOCRSample": []},
            # 4) Status looks on_foot, but frame is solid black fade -> rejected!
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.05, "minimapVisible": True, "v3LiveOCRSample": []},
            # 5 & 6) Genuine Slot 2 sunny Brickell dry land x2 -> verified!
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.02, "minimapVisible": True, "v3LiveOCRSample": []},
            {"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.02, "minimapVisible": True, "v3LiveOCRSample": []},
        ]
    )
    wt_frame_q = [jpeg_ocean, jpeg_black, jpeg_dry_street, jpeg_dry_street]
    wt_si = {"i": 0}
    wt_fi = {"i": 0}
    def _mock_wt_http(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        ep = url.split("/api/")[-1]
        wt_events.append((ep, body))
        if ep == "v3/status":
            j = min(wt_si["i"], len(wt_status_q) - 1)
            wt_si["i"] += 1
            return 200, wt_status_q[j]
        return 200, {"ok": True}
    def _mock_wt_frame(_base_url: str) -> bytes:
        j = min(wt_fi["i"], len(wt_frame_q) - 1)
        wt_fi["i"] += 1
        return wt_frame_q[j]
    def _mock_wt_sleep(sec: float) -> None:
        wt_clock["now"] += float(sec)

    rep_wt1 = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
        epoch_id=313, now_monotonic=wt_clock["now"], remaining_epoch_sec=550.0,
        reload_count=0, last_reload_monotonic=-999.0,
        tap_sleep_sec=0.0, pause_settle_sec=0.4,
        http_fn=_mock_wt_http, sleep_fn=_mock_wt_sleep, clock_fn=lambda: wt_clock["now"],
        frame_bytes_fn=_mock_wt_frame,
        stop_clip_fn=lambda: wt_events.append(("clip_stop", None)),
        start_clip_fn=lambda tag: wt_events.append(("clip_start", tag)),
        ensure_fsm_fn=lambda: (wt_events.append(("ensure_fsm", None)) or {"ok": True}),
    )
    assert rep_wt1["triggered"] is True and rep_wt1["ok"] is True and rep_wt1["slot"] == 2
    assert rep_wt1["reloadCount"] == 1 and rep_wt1["resumedAi"] is True
    assert rep_wt1["dryLandReport"]["dryLandVerified"] is True and rep_wt1["dryLandReport"]["streak"] == 2
    assert eng_wt._water_cont_sec == 0.0 and eng_wt.water_reloads == 1
    wt_milestones = [m for m in eng_wt.milestones if m.get("kind") == "water_reload_slot2"]
    assert len(wt_milestones) == 1 and wt_milestones[0]["deltaB"] == 0.0 and "dryLand=True" in wt_milestones[0]["detail"]
    # Verify exact strict call ordering: clip_stop -> stop_ai -> control/release -> load_ai_slot(2) -> ensure_fsm -> start_ai -> clip_start!
    idx_cstop = next(i for i, e in enumerate(wt_events) if e == ("clip_stop", None))
    idx_stop_ai = next(i for i, e in enumerate(wt_events) if e == ("action", {"action": "stop_ai"}))
    idx_rel = next(i for i, e in enumerate(wt_events) if e[0] == "control/release")
    idx_load2 = next(i for i, e in enumerate(wt_events) if e == ("v3/fixture/load_ai_slot", {"slot": 2}))
    idx_ens = next(i for i, e in enumerate(wt_events) if e == ("ensure_fsm", None))
    idx_start_ai = next(i for i, e in enumerate(wt_events) if e == ("action", {"action": "start_ai"}))
    idx_cstart = next(i for i, e in enumerate(wt_events) if e == ("clip_start", "water_reload_slot2"))
    assert idx_cstop < idx_stop_ai < idx_rel < idx_load2 < idx_ens < idx_start_ai < idx_cstart, f"Bad watchdog sequence: {wt_events}"
    # Verify chart renderer + strict JSON serialize cleanly with water_reload_slot2 marker!
    wt_live_p = eng_wt.to_live_payload()
    wt_hist_p = eng_wt.to_history_entry()
    assert wt_live_p["current"]["waterReloads"] == 1 and wt_hist_p["waterReloads"] == 1
    json.dumps(wt_live_p, allow_nan=False)
    json.dumps(wt_hist_p, allow_nan=False)

    # 34D: Cooldown (<60s blocked), 2nd reload allowed (>=60s), 3rd reload blocked (max 2/epoch), and epoch-ending-soon blocked!
    for s_i in range(45):
        eng_wt.step(wt_v3_water, {**wt_fsm_swim, "stepCount": 9000 + s_i * 60}, dt_sec=1.0)
    assert eng_wt._water_cont_sec == 45.0
    rep_cd = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
        epoch_id=313, now_monotonic=rep_wt1["lastReloadMonotonic"] + 45.0, remaining_epoch_sec=400.0,
        reload_count=1, last_reload_monotonic=rep_wt1["lastReloadMonotonic"],
        http_fn=_mock_unused_http, sleep_fn=lambda _s: None, clock_fn=lambda: rep_wt1["lastReloadMonotonic"] + 45.0, frame_bytes_fn=None,
    )
    assert rep_cd["triggered"] is False and rep_cd["reason"] == "cooldown_active" and not wt_http_unused

    rep_end = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
        epoch_id=313, now_monotonic=rep_wt1["lastReloadMonotonic"] + 65.0, remaining_epoch_sec=20.0,
        reload_count=1, last_reload_monotonic=rep_wt1["lastReloadMonotonic"],
        http_fn=_mock_unused_http, sleep_fn=lambda _s: None, clock_fn=lambda: rep_wt1["lastReloadMonotonic"] + 65.0, frame_bytes_fn=None,
    )
    assert rep_end["triggered"] is False and rep_end["reason"] == "epoch_ending_soon" and not wt_http_unused

    # Advance past 60s cooldown -> Reload #2 fires cleanly!
    wt_clock2 = {"now": rep_wt1["lastReloadMonotonic"] + 65.0}
    wt_q2 = (
        [{"connected": True, "s1State": "in_water", "s1ActiveStates": ["is_in_water"], "waterFrac": 0.85}]
        + [{"connected": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "waterFrac": 0.0}] * 15
        + [{"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.02, "minimapVisible": True}] * 6
    )
    wt_i2 = {"i": 0}
    def _mock_wt_http2(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        if url.endswith("/api/v3/status"):
            j = min(wt_i2["i"], len(wt_q2) - 1)
            wt_i2["i"] += 1
            return 200, wt_q2[j]
        return 200, {"ok": True}
    def _mock_wt_sleep2(sec: float) -> None:
        wt_clock2["now"] += float(sec)
    rep_wt2 = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
        epoch_id=313, now_monotonic=wt_clock2["now"], remaining_epoch_sec=350.0,
        reload_count=1, last_reload_monotonic=rep_wt1["lastReloadMonotonic"],
        tap_sleep_sec=0.0, pause_settle_sec=0.0,
        http_fn=_mock_wt_http2, sleep_fn=_mock_wt_sleep2, clock_fn=lambda: wt_clock2["now"],
        frame_bytes_fn=lambda _u: jpeg_dry_street,
    )
    assert rep_wt2["triggered"] is True and rep_wt2["ok"] is True and rep_wt2["reloadCount"] == 2 and eng_wt.water_reloads == 2

    # 3rd water trap after >=60s cooldown MUST be blocked by max-2-per-epoch cap!
    for s_i in range(45):
        eng_wt.step(wt_v3_water, {**wt_fsm_swim, "stepCount": 14000 + s_i * 60}, dt_sec=1.0)
    rep_cap = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt, wt_v3_water, 200,
        epoch_id=313, now_monotonic=rep_wt2["lastReloadMonotonic"] + 90.0, remaining_epoch_sec=200.0,
        reload_count=2, last_reload_monotonic=rep_wt2["lastReloadMonotonic"],
        http_fn=_mock_unused_http, sleep_fn=lambda _s: None, clock_fn=lambda: rep_wt2["lastReloadMonotonic"] + 90.0, frame_bytes_fn=None,
    )
    assert rep_cap["triggered"] is False and rep_cap["reason"] == "max_reloads_reached" and not wt_http_unused

    # 34E: Failed reload (stays in water) honestly logs dryLand=False while still consuming 1 reload & setting cooldown (no loop),
    #      AND stop_flag["stop"]=True mid-reload MUST NOT resume start_ai!
    eng_wt_fail = EpochScoreEngine(epoch_id=314, duration_sec=720)
    for s_i in range(45):
        eng_wt_fail.step(wt_v3_water, {**wt_fsm_swim, "stepCount": 100 + s_i * 60}, dt_sec=1.0)
    wt_fail_clk = {"now": 200.0}
    wt_fail_calls: List[Tuple[str, Any]] = []
    wt_fail_stop = {"stop": False}
    def _mock_fail_http(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0) -> Tuple[int, Dict[str, Any]]:
        ep = url.split("/api/")[-1]
        wt_fail_calls.append((ep, body))
        if ep == "v3/fixture/load_ai_slot":
            # Simulate SIGINT arriving mid-reload!
            wt_fail_stop["stop"] = True
            return 200, {"ok": True}
        if ep == "v3/status":
            return 200, {"connected": True, "s1State": "in_water", "s1ActiveStates": ["is_in_water"], "waterFrac": 0.85}
        return 200, {"ok": True}
    def _mock_fail_sleep(sec: float) -> None:
        wt_fail_clk["now"] += float(sec)
    rep_fail = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_wt_fail, wt_v3_water, 200,
        epoch_id=314, now_monotonic=wt_fail_clk["now"], remaining_epoch_sec=500.0,
        reload_count=0, last_reload_monotonic=-999.0,
        load_min_wait_sec=2.0, load_max_wait_sec=4.0, dry_verify_max_wait_sec=3.0,
        tap_sleep_sec=0.0, pause_settle_sec=0.0, retry_suspicious_sec=1.0,
        http_fn=_mock_fail_http, sleep_fn=_mock_fail_sleep, clock_fn=lambda: wt_fail_clk["now"],
        frame_bytes_fn=None, stop_flag=wt_fail_stop,
    )
    assert rep_fail["triggered"] is True and rep_fail["ok"] is False and rep_fail["reloadCount"] == 1
    assert rep_fail["dryLandReport"]["dryLandVerified"] is False and rep_fail["dryLandReport"]["reason"] == "still_in_water"
    assert rep_fail["resumedAi"] is False and ("action", {"action": "start_ai"}) not in wt_fail_calls, "SIGINT mid-reload must NOT resume start_ai!"
    assert eng_wt_fail.water_reloads == 1 and "dryLand=False" in eng_wt_fail.milestones[-1]["detail"]

    with tempfile.TemporaryDirectory() as td_wt:
        wt_png = Path(td_wt) / "selftest_water_reload.png"
        render_epoch_chart_png(eng_wt.to_live_payload(), [eng_wt.to_history_entry()], wt_png)
        assert wt_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # ---- Regression 35 (#2702 / E321 P0 #1 + E317 c08 '投降' busted OCR) ----
    # 35A: Dry-concrete E321 c01/c07 (`s1State="on_foot", s1ActiveStates=["is_in_water"], waterFrac=0.032, ocr=[]`)
    #      MUST emit 0 water seconds, 0 W_LOAD2 reloads, AND pass _is_dry_land_status!
    eng_dry_fp = EpochScoreEngine(epoch_id=321, duration_sec=720)
    e321_dry_v3 = {
        "ok": True, "connected": True, "aiRunning": True,
        "s1State": "on_foot", "s1ActiveStates": ["is_on_foot", "is_in_water"],
        "waterFrac": 0.032, "motionEma": 1.6, "minimapVisible": True, "v3LiveOCRSample": [],
    }
    e321_dry_fsm = {"ok": True, "active": True, "stepCount": 100, "activeCallStack": ["main_loop", "lock_and_approach_target"], "lastTag": "pos:lock_approach"}
    for s_i in range(60):
        eng_dry_fp.step(e321_dry_v3, {**e321_dry_fsm, "stepCount": 100 + s_i * 60}, dt_sec=1.0)
    assert eng_dry_fp._water_cont_sec == 0.0, f"Dry concrete multi-label is_in_water leaked _water_cont_sec={eng_dry_fp._water_cont_sec}"
    assert eng_dry_fp.dead_breakdown_sec["water"] == 0.0, f"Dry concrete leaked water dead_sec={eng_dry_fp.dead_breakdown_sec['water']}"
    rep_dry_fp = _maybe_handle_water_trap_reload(
        "http://127.0.0.1:8766", eng_dry_fp, e321_dry_v3, 200,
        epoch_id=321, now_monotonic=60.0, remaining_epoch_sec=600.0,
        http_fn=_mock_unused_http, sleep_fn=lambda _s: None, clock_fn=lambda: 60.0, frame_bytes_fn=None,
    )
    assert rep_dry_fp["triggered"] is False and rep_dry_fp["reason"] == "below_water_threshold" and not wt_http_unused
    dry_ok_e321, dry_reason_e321 = _is_dry_land_status(e321_dry_v3)
    assert dry_ok_e321 is True and dry_reason_e321 == "dry_on_foot", f"Dry concrete misclassified by _is_dry_land_status: {(dry_ok_e321, dry_reason_e321)}"

    # 35B: Coastal bridge driving (`s1State="in_vehicle", waterFrac=0.40`) MUST NOT count as swimming!
    eng_dry_fp.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_vehicle", "s1ActiveStates": ["is_in_vehicle", "is_in_water"], "waterFrac": 0.40, "motionEma": 4.5},
        {"ok": True, "active": True, "stepCount": 4000, "activeCallStack": ["main_loop", "opt_a_toggle_shield"], "lastTag": "pos:mpc_drive"},
        dt_sec=1.0,
    )
    assert eng_dry_fp._water_cont_sec == 0.0 and eng_dry_fp.dead_breakdown_sec["water"] == 0.0

    # 35C: Genuine ocean swimming via ALL paths (s1State="in_water", waterFrac=0.45, ocr=["潛水 R1"], corroborated active+waterFrac=0.22)
    #      MUST still accumulate water & trigger 45s W_LOAD2 reload cleanly!
    for path_name, tick_v3 in (
        ("s1_in_water_night", {"ok": True, "connected": True, "aiRunning": True, "s1State": "in_water", "s1ActiveStates": ["is_in_water"], "waterFrac": 0.0, "motionEma": 0.6}),
        ("waterFrac_045", {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.45, "motionEma": 0.6, "v3LiveOCRSample": []}),
        ("ocr_dive_r1", {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.0, "motionEma": 0.5, "v3LiveOCRSample": ["潛水 R1"]}),
    ):
        eng_swim = EpochScoreEngine(epoch_id=322, duration_sec=720)
        for s_i in range(45):
            eng_swim.step(tick_v3, {**wt_fsm_swim, "stepCount": 200 + s_i * 60}, dt_sec=1.0)
        assert eng_swim._water_cont_sec == 45.0, f"{path_name}: expected 45s water, got {eng_swim._water_cont_sec}"
        assert eng_swim.dead_breakdown_sec["water"] == 40.0, f"{path_name}: expected 40s water dead_sec (>5s), got {eng_swim.dead_breakdown_sec['water']}"
        sw_clk = {"now": 100.0}
        sw_q = (
            [{"connected": True, "s1State": "in_water", "s1ActiveStates": ["is_in_water"], "waterFrac": 0.80}]
            + [{"connected": True, "s1State": "loading", "s1ActiveStates": ["is_loading"], "waterFrac": 0.0}] * 15
            + [{"connected": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.02, "minimapVisible": True}] * 4
        )
        sw_i = {"i": 0}
        def _sw_http(url: str, method: str = "GET", body: Any = None, timeout: float = 2.0, _q=sw_q, _idx=sw_i) -> Tuple[int, Dict[str, Any]]:
            if url.endswith("/api/v3/status"):
                j = min(_idx["i"], len(_q) - 1)
                _idx["i"] += 1
                return 200, _q[j]
            return 200, {"ok": True}
        def _sw_sleep(sec: float, _clk=sw_clk) -> None:
            _clk["now"] += float(sec)
        rep_sw = _maybe_handle_water_trap_reload(
            "http://127.0.0.1:8766", eng_swim, tick_v3, 200,
            epoch_id=322, now_monotonic=sw_clk["now"], remaining_epoch_sec=500.0,
            tap_sleep_sec=0.0, pause_settle_sec=0.0,
            http_fn=_sw_http, sleep_fn=_sw_sleep, clock_fn=lambda _clk=sw_clk: _clk["now"],
            frame_bytes_fn=lambda _u: jpeg_dry_street,
        )
        assert rep_sw["triggered"] is True and rep_sw["ok"] is True and eng_swim.water_reloads == 1, f"{path_name}: W_LOAD2 failed: {rep_sw}"

    # Corroborated multi-label is_in_water + waterFrac=0.22 counts as water & rejects dry-land verification!
    corr_water_v3 = {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot", "is_in_water"], "waterFrac": 0.22, "motionEma": 0.6, "minimapVisible": True}
    eng_corr = EpochScoreEngine(epoch_id=322, duration_sec=720)
    eng_corr.step(corr_water_v3, wt_fsm_swim, dt_sec=1.0)
    assert eng_corr._water_cont_sec == 1.0
    corr_dry_ok, corr_dry_reason = _is_dry_land_status(corr_water_v3)
    assert corr_dry_ok is False and corr_dry_reason == "still_in_water"

    # 35D: E317 c08 gunpoint arrest OCR `["投降"]` triggers busted detection & +1.5m incident cleanly!
    eng_surrender = EpochScoreEngine(epoch_id=317, duration_sec=720)
    pt_sur = eng_surrender.step(
        {"ok": True, "connected": True, "aiRunning": True, "s1State": "on_foot", "s1ActiveStates": ["is_on_foot"], "waterFrac": 0.0, "motionEma": 0.2, "v3LiveOCRSample": ["投降"]},
        {"ok": True, "active": True, "stepCount": 500, "activeCallStack": ["main_loop"], "lastTag": "pos:on_foot"},
        dt_sec=1.0,
    )
    assert pt_sur["deadCause"] == "busted_wasted", f"Expected busted_wasted on '投降' OCR, got {pt_sur}"
    assert eng_surrender.dead_breakdown_sec["busted_wasted"] >= 91.0
    assert any(m.get("kind") == "incident_busted" and "src=ocr" in str(m.get("detail")) for m in eng_surrender.milestones)

    # Verify allow_nan=False strict JSON round-trip
    raw_json = json.dumps(payload, allow_nan=False)
    reparsed = json.loads(raw_json)
    assert reparsed["epochId"] == 1 and reparsed["scoreVersion"] == 2

    # Render PNG chart and verify magic bytes + dimensions
    fake_hist = [
        {"epochId": 0, "finalScore": 1420.5, "sells": 0},
        eng.to_history_entry(),
    ]
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(save_chart_path) if save_chart_path else (Path(td) / "selftest_epoch_01.png")
        render_epoch_chart_png(payload, fake_hist, out_png)
        png_bytes = out_png.read_bytes()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG header"
        assert len(png_bytes) > 15000, f"PNG suspiciously small: {len(png_bytes)} bytes"

    print(
        f"[SELF-TEST PASS] Scoreboard V2 (35/35 audits OK) | B={payload['current']['B']:.1f} | "
        f"S={payload['current']['S']:.1f} (legacy={payload['current']['legacyScore']:.1f}, Q={payload['current']['Q_drive']:.2f}x) | "
        f"dS={payload['current']['dS']:+.2f}/s | T_dead={payload['current']['T_dead_min']:.3f}m | A={payload['current']['A']:.3f} | "
        f"milestones={payload['milestoneCounts']} | PNG={len(png_bytes)} bytes"
    )
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PS5 AI Studio 15-Min Epoch Scoreboard Live Runner")
    p.add_argument("--base-url", default="http://127.0.0.1:8766", help="Upstream Swift server URL")
    p.add_argument("--duration-sec", type=int, default=600, help="Epoch active duration in seconds (default 600 = 10 min)")
    p.add_argument("--epoch-id", type=int, default=0, help="Explicit epoch number (0 = auto increment from history)")
    p.add_argument("--clip-chunk-sec", type=int, default=90, help="Max bounded 60Hz clip chunk length in seconds (<= 90)")
    p.add_argument("--no-clips", action="store_true", help="Disable 60Hz clip recording")
    p.add_argument("--no-hotload", action="store_true", help="Skip auto hot-loading fsm_bundle_manifest.json")
    p.add_argument("--entry-skill", default="main_loop", help="FSM entry skill name (default: main_loop; e.g. active_spatial_explore)")
    p.add_argument("--entry-cfg-json", default=None, help="Optional JSON object string passed as entryCfg to /api/v3/fsm/load")
    p.add_argument("--hybrid-gf", action="store_true", help="Enable Hybrid 2.0/2.5 GF+SF driving mode (auto-sets v41NavCondActive=true + 0.48 default when caps.navCond8==true, else 0.60)")
    p.add_argument("--takeover-act-conf", type=float, default=None, help="Hybrid takeoverActConf threshold when --hybrid-gf is set (auto: 0.48 for V4.1 navCond8, 0.60 for V4.0)")
    p.add_argument("--takeover-ood-conf", type=float, default=0.35, help="Hybrid takeoverOodConf threshold when --hybrid-gf is set (default 0.35)")
    p.add_argument("--skip-pause-exit", action="store_true", help="Preserve active interior shop UI at epoch start")
    p.add_argument("--load-ai-slot", type=int, default=None, help="Optional read-only AI fixture slot 2..6 to load before epoch (NEVER saves)")
    p.add_argument("--fast-reload-slot2", action="store_true", help="Auto-reload read-only Slot 2 mid-epoch on busted/wasted or prolonged on-foot walk")
    p.add_argument("--fast-reload-onfoot-sec", type=float, default=135.0, help="Continuous on-foot seconds before --fast-reload-slot2 triggers (default 135)")
    p.add_argument("--fast-reload-max", type=int, default=4, help="Max --fast-reload-slot2 reloads per epoch (default 4)")
    p.add_argument("--self-test", action="store_true", help="Run synthetic 60s self-test + PNG render + JSON audit")
    p.add_argument("--self-test-png", default=None, help="Optional output PNG path during --self-test for visual inspection")
    p.add_argument("--rerender-chart", default=None, help="Re-render chart PNG from live+history JSON (or --render-bundle) and exit")
    p.add_argument("--render-bundle", default=None, help="Optional JSON bundle {live, history} for --rerender-chart")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        _ensure_pil_interpreter()
    args = parse_args(argv)
    if args.rerender_chart:
        out_p = Path(args.rerender_chart)
        if args.render_bundle:
            bundle = _load_json_safe(Path(args.render_bundle), {})
            live = bundle.get("live") or {}
            hist = bundle.get("history") or []
        else:
            live = _load_json_safe(LIVE_JSON_PATH, {})
            hist = _load_history_list(HISTORY_JSON_PATH)
        render_epoch_chart_png(live, hist, out_p)
        print(f"[RERENDER OK] {out_p} ({out_p.stat().st_size} bytes)")
        return 0
    if args.self_test:
        return run_self_test(save_chart_path=args.self_test_png)
    return run_live_epoch(args)


if __name__ == "__main__":
    raise SystemExit(main())
