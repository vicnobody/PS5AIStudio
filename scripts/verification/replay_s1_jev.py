#!/usr/bin/env python3
"""S1 本地 Jev（d1-omni-600M /v1/decisions）離線逐幀重播工具。

讀取 verification/manifest.jsonl，逐幀呼叫 http://127.0.0.1:8787/v1/decisions，
每次送 2 題（避開 server.py >2 題時的文字輪詢與快取機制，確保每題都實際看該幀畫面），
將每幀的 frame_id、原始回傳 (raw)、J10 後處理結果 (post)、觸發規則與延遲 (latency_ms)
寫入 verification/results/s1_jev.jsonl。支援 --resume 斷點續跑；單幀失敗記錄 error 並繼續。
"""
import argparse
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlib import default_root, die, load_manifest, vdir  # noqa

# 與 Sources/PS5GeminiAgent/AI/GeminiDecisionsClient.swift 完全一致的題庫定義
QUESTIONS = {
    "active_cl": {
        "type": "choice",
        "instructions": "Which Context Library (CL) ruleset matches the screen NOW?",
        "criteria": {
            "ps5_home_menu": "ONLY PS5 Home dashboard (OCR>=3, not gameplay)",
            "gta6_driving": "Inside a car, bike, or boat driving on road/water",
            "gta6_on_foot": "Walking, running, exploring, or interacting on foot",
            "gta6_combat": "Active shootout, aiming gun, taking gunfire, or melee fight",
            "gta6_qte_lockpick": "QTE button mash prompt or L/R stick lockpicking/cracking ring",
            "gta6_map_menu": "In-game pause menu, full-screen map, waypoint setup, or phone UI",
        },
    },
    "protagonist_visible": {
        "type": "choice",
        "instructions": "ROOT QUESTION: Is the human protagonist visible on screen right now?",
        "criteria": {
            "on_foot_visible": "YES — human protagonist standing, walking, running, or fighting on foot",
            "inside_vehicle": "IN VEHICLE — protagonist is sitting inside a car, bike, or boat",
            "not_visible_menu": "NO — PS5 Home menu, full-screen map, pause menu, or cutscene",
        },
    },
    "scene": {
        "type": "choice",
        "instructions": "Current game mode (check [MODE_CV])?",
        "criteria": {
            "driving": "Inside car/bike/boat",
            "flying": "Helicopter / airplane in sky",
            "on_foot": "Walking/running on foot",
            "cracking_minigame": "Lockpick L/R ring puzzle",
            "combat": "Active shootout/fight",
            "menu_or_cutscene": "Menu/loading/cutscene",
        },
    },
    "route": {
        "type": "choice",
        "instructions": "Which controller should handle NOW?",
        "criteria": {
            "fast_driving_cv": "ONLY when sitting INSIDE a car/bike driving on a road",
            "local_general_cv": "On foot walking, exploring, or interacting",
            "combat_action": "Active shootout, aiming weapon, fighting, or under gunfire",
            "qte_reflex": "Lockpick L/R or mash square QTE prompt",
            "ps5_home_nav": "ONLY PS5 Home menu (OCR>=3, not gameplay)",
            "escalate_cloud": "Paused menu, dialog, stuck, or complex puzzle",
        },
    },
    "activity": {
        "type": "choice",
        "instructions": "Current high-level situation?",
        "criteria": {
            "roaming": "Free roaming / exploring casually",
            "driving_cruising": "Driving vehicle along road",
            "completing_objective": "Actively progressing mission goal",
            "fleeing_pursuit": "Escaping police or chasing enemies",
            "hiding_stealth": "Hiding in alley/cover waiting out alert",
            "need_disguise_swap": "Need clothing disguise or vehicle swap",
            "combat_engagement": "Active shootout or melee fight",
            "menu_planning": "Paused menu / map waypoint setup",
            "cutscene_watching": "Cutscene or dialogue",
        },
    },
    "perception_hz": {
        "type": "choice",
        "instructions": "Required vision Hz for next 2s?",
        "criteria": {
            "30hz_urgent": "High-speed driving, combat, or fleeing",
            "10hz_normal": "Normal walking or moderate cruising",
            "5hz_idle": "Standing still or slow movement",
            "0hz_menu_ocr": "Paused menu, map, or cutscene (OCR only)",
        },
    },
    "threat_level": {
        "type": "choice",
        "instructions": "Threat level (check DAMAGE & POLICE)?",
        "criteria": {
            "safe": "DAMAGE=NONE & POLICE=NO",
            "traffic_hazard": "NEAR car/wall in [OBJECTS_BBOX]",
            "police_pursuit": "POLICE=ALERT / sirens",
            "taking_fire": "DAMAGE=TAKING_FIRE / combat",
            "stuck_danger": "MOTION=STUCK or FRONT=BLOCKED",
        },
    },
    "button": {
        "type": "choice",
        "instructions": "Face button? Default: none",
        "criteria": {
            "none": "DEFAULT: no button (driving/walking/normal)",
            "triangle": "ONLY on PROMPT=triangle or stopped to enter car",
            "cross": "Jump / climb / handbrake / confirm (if needed)",
            "circle": "Crouch / duck / cancel (if needed)",
            "square": "Melee / QTE mash (if needed)",
            "r_rotate_cw": "Lockpick R RED_GLOW=NO",
            "r_hold_here": "Lockpick R RED_GLOW=YES",
        },
    },
    "throttle": {
        "type": "choice",
        "instructions": "Throttle from [3D_DEPTH]?",
        "criteria": {
            "full_gas": "FRONT=OPEN & SAFE",
            "cruise_half": "TIGHT / curve / default",
            "tap_brake": "IMMINENT / SHARP",
            "reverse": "ONLY BLOCKED & STUCK",
            "none": "Stop / cutscene",
        },
    },
    "steer": {
        "type": "choice",
        "instructions": "Steer from [GPS_NAV] & [3D_DEPTH]?",
        "criteria": {
            "straight": "FRONT=OPEN & BEARING=STRAIGHT",
            "slight_left": "BEARING=LEFT or CLEAREST=LEFT",
            "hard_left": "HARD_LEFT or FRONT=BLOCKED&LEFT=OPEN",
            "slight_right": "BEARING=RIGHT or CLEAREST=RIGHT",
            "hard_right": "HARD_RIGHT or FRONT=BLOCKED&RIGHT=OPEN",
            "l_sweep_cw": "Lockpick L RED_GLOW=NO",
            "l_hold_here": "Lockpick L RED_GLOW=YES",
        },
    },
    "obstacle": {
        "type": "choice",
        "instructions": "3D Obstacle status?",
        "criteria": {
            "clear": "FRONT=OPEN & COLLISION=SAFE",
            "blocked_wall": "FRONT=BLOCKED or MOTION=STUCK",
            "veering_off_road": "Off road / sidewalk / off GPS",
        },
    },
    "situation": {
        "type": "choice",
        "instructions": "Cognitive spatial situation?",
        "criteria": {
            "clear_road_driving": "Driving & FRONT=OPEN",
            "approaching_turn": "CURVE=SHARP or GPS turn",
            "obstacle_or_stuck": "FRONT=BLOCKED or MOTION=STUCK",
            "off_route_or_sidewalk": "Off road / off GPS",
            "on_foot_exploring": "Walking on foot",
            "interact_prompt": "PROMPT detected on screen",
            "lockpick_searching": "Lockpick RED_GLOW=NO",
            "lockpick_red_sweetspot": "Lockpick RED_GLOW=YES",
            "combat_threat": "Active combat",
            "menu_or_cutscene": "Menu or cutscene",
        },
    },
    "intent": {
        "type": "choice",
        "instructions": "Action intent?",
        "criteria": {
            "accelerate_follow_gps": "Accelerate along open road",
            "slow_and_steer_turn": "Brake & steer into open gap",
            "brake_or_reverse_unstuck": "Reverse away from wall",
            "walk_toward_objective": "Walk toward open path/goal",
            "trigger_interaction": "Press PROMPT button",
            "sweep_stick_find_red": "Sweep stick for red glow",
            "freeze_stick_on_red": "Hold stick on red glow",
            "engage_or_take_cover": "Fight or take cover",
            "wait_and_observe": "Wait / observe",
        },
    },
    "expected_benefit": {
        "type": "choice",
        "instructions": "Expected benefit?",
        "criteria": {
            "closer_to_destination": "Closer to goal",
            "avoid_crash_stay_on_road": "Stay in lane",
            "escape_stuck_state": "Escape wall",
            "complete_interaction_or_enter": "Enter car / interact",
            "unlock_safe_or_door": "Unlock target",
            "survive_or_eliminate_threat": "Survive / fight",
            "prevent_misclick_during_cutscene": "Avoid misclick",
        },
    },
    "environment": {
        "type": "choice",
        "instructions": "Environment (check [FLOW_HUD] SKY & [DEPTH_3x3])?",
        "criteria": {
            "city_street": "Urban road / buildings / traffic",
            "highway_open": "Wide open highway",
            "indoor_tunnel": "INDOOR_OR_TUNNEL / garage / interior",
            "offroad_beach": "Dirt / beach / grass / sidewalk",
            "sky_air": "WIDE_SKY / helicopter / plane",
            "menu_ui": "Menu / map / pause UI",
        },
    },
    "target_priority": {
        "type": "choice",
        "instructions": "Top priority from [OBJECTS_BBOX] & [GOAL]?",
        "criteria": {
            "follow_gps": "Follow GPS road route",
            "enter_nearby_car": "Car NEAR in bbox / on foot",
            "interact_prompt": "PROMPT detected -> press button",
            "explore_poi": "Move toward POI1 / open space",
            "evade_danger": "Avoid crash / flee police",
            "unlock_puzzle": "Lockpick / safe minigame",
        },
    },
    "vehicle_maneuver": {
        "type": "choice",
        "instructions": "Maneuver from [3D_DEPTH] & [OBJECTS_BBOX]?",
        "criteria": {
            "cruise_straight": "Center open, no near obstacle",
            "overtake_left": "Car@C NEAR & LEFT=OPEN",
            "overtake_right": "Car@C NEAR & RIGHT=OPEN",
            "brake_corner": "CURVE=SHARP or COLLISION=IMMINENT",
            "reverse_3pt_turn": "FRONT=BLOCKED & MOTION=STUCK",
            "hover_or_climb": "Flying / adjust altitude",
        },
    },
    "camera_action": {
        "type": "choice",
        "instructions": "Camera pan from [ENTITY] CHAR & [FLOW_HUD]?",
        "criteria": {
            "keep_steady": "CHAR=CENTER or driving straight",
            "pan_left": "Look left / CHAR=LEFT",
            "pan_right": "Look right / CHAR=RIGHT",
            "recenter_behind": "Reset camera behind player",
        },
    },
}

CORE_BATCHES = [
    ["active_cl", "protagonist_visible"],
    ["scene", "route"],
    ["activity", "perception_hz"],
    ["threat_level", "button"],
    ["throttle", "steer"],
    ["obstacle", "situation"],
]

EXTRA_J9_BATCHES = [
    ["intent", "expected_benefit"],
    ["environment", "target_priority"],
    ["vehicle_maneuver", "camera_action"],
]


def _top_answer(ans, fallback):
    if not isinstance(ans, dict):
        return fallback, 0.0
    choice = ans.get("best_choice") or ans.get("choice") or ""
    conf = float(ans.get("confidence") or 0.0)
    probs = ans.get("probabilities") or {}
    if not choice and isinstance(probs, dict) and probs:
        choice, conf = max(probs.items(), key=lambda kv: float(kv[1]))
    if not choice:
        return fallback, 0.0
    return str(choice), float(conf)


def apply_j10_postprocess(raw_answers):
    """精確對應 GeminiDecisionsClient.swift lines 719–835 的後處理規則（純視覺離線配置）。"""
    rules = []

    protag_choice, protag_conf = _top_answer(raw_answers.get("protagonist_visible"), "on_foot_visible")
    scene_choice, scene_conf = _top_answer(raw_answers.get("scene"), "on_foot")

    # 規則 1：standingProtagonistVeto（根問題 protagonist_visible Gate）
    standing_veto = (protag_choice == "on_foot_visible" and protag_conf >= 0.55)
    if standing_veto:
        protag_choice = "on_foot_visible"
        if scene_choice == "driving":
            scene_choice = "on_foot"
            rules.append("standingProtagonistVeto:scene->on_foot")

    default_activity = "driving_cruising" if scene_choice == "driving" else (
        "menu_planning" if scene_choice == "menu_or_cutscene" else "roaming"
    )
    activity_choice, activity_conf = _top_answer(raw_answers.get("activity"), default_activity)

    default_hz = "30hz_urgent" if scene_choice == "driving" else (
        "0hz_menu_ocr" if scene_choice == "menu_or_cutscene" else "10hz_normal"
    )
    hz_choice, hz_conf = _top_answer(raw_answers.get("perception_hz"), default_hz)

    if scene_choice == "combat" or activity_choice in ("combat", "combat_engagement"):
        default_route = "combat_action"
    elif scene_choice == "driving":
        default_route = "fast_driving_cv"
    elif scene_choice == "cracking_minigame":
        default_route = "qte_reflex"
    elif scene_choice == "menu_or_cutscene":
        default_route = "escalate_cloud"
    else:
        default_route = "local_general_cv"

    route_choice, route_conf = _top_answer(raw_answers.get("route"), default_route)
    if standing_veto and route_choice == "fast_driving_cv":
        route_choice = "local_general_cv"
        rules.append("standingProtagonistVeto:route->local_general_cv")

    # 規則 2：ps5_home_nav 閘（純視覺配置下 ocrTextCount 視為 0 < 3）
    is_active_gameplay_no_menu = (scene_choice != "menu_or_cutscene")
    if is_active_gameplay_no_menu and route_choice == "ps5_home_nav":
        route_choice = default_route
        rules.append(f"ps5_home_nav_gate:route->{default_route}")

    # 規則 3：reverse 偏差抑制閘
    throttle_choice, throttle_conf = _top_answer(raw_answers.get("throttle"), "none")
    steer_choice, steer_conf = _top_answer(raw_answers.get("steer"), "straight")
    obstacle_choice, obstacle_conf = _top_answer(raw_answers.get("obstacle"), "clear")
    is_blocked_or_stuck = (obstacle_choice == "blocked_wall")
    if throttle_choice == "reverse" and not is_blocked_or_stuck:
        throttle_choice = "full_gas"
        rules.append("reverse_bias_gate:throttle->full_gas")

    # 規則 4：triangle 防誤觸閘
    button_choice, button_conf = _top_answer(raw_answers.get("button"), "none")
    if button_choice == "triangle":
        is_in_vehicle = (scene_choice == "driving" or protag_choice == "inside_vehicle")
        is_moving_at_speed = throttle_choice in ("full_gas", "cruise_half")
        if button_conf < 0.72 or (is_in_vehicle and is_moving_at_speed):
            button_choice = "none"
            rules.append("triangle_spam_gate:button->none")

    # 規則 5：active_cl 決議 + standingProtagonistVeto + ps5_home_nav 級聯
    if route_choice == "ps5_home_nav":
        default_cl = "ps5_home_menu"
    elif scene_choice == "combat" or route_choice == "combat_action" or activity_choice == "combat_engagement":
        default_cl = "gta6_combat"
    elif scene_choice == "cracking_minigame" or route_choice == "qte_reflex":
        default_cl = "gta6_qte_lockpick"
    elif scene_choice == "driving" or route_choice == "fast_driving_cv":
        default_cl = "gta6_driving"
    elif scene_choice == "menu_or_cutscene" or activity_choice == "menu_planning":
        default_cl = "gta6_map_menu"
    else:
        default_cl = "gta6_on_foot"

    active_cl_choice, active_cl_conf = _top_answer(raw_answers.get("active_cl"), default_cl)
    if standing_veto and active_cl_choice == "gta6_driving":
        active_cl_choice = "gta6_on_foot"
        rules.append("standingProtagonistVeto:active_cl->gta6_on_foot")
    if is_active_gameplay_no_menu and active_cl_choice == "ps5_home_menu":
        active_cl_choice = default_cl
        rules.append(f"ps5_home_nav_gate:active_cl->{default_cl}")
    # 已依 GeminiDecisionsClient.swift L832-835 (#168) 移除 cl_cascade:active_cl->ps5_home_menu 級聯覆寫

    threat_choice, threat_conf = _top_answer(raw_answers.get("threat_level"), "safe")
    sit_choice, sit_conf = _top_answer(raw_answers.get("situation"), "clear_road_driving")

    return {
        "active_cl": active_cl_choice,
        "active_cl_conf": round(active_cl_conf, 4),
        "protagonist_visible": protag_choice,
        "protagonist_visible_conf": round(protag_conf, 4),
        "scene": scene_choice,
        "scene_conf": round(scene_conf, 4),
        "route": route_choice,
        "route_conf": round(route_conf, 4),
        "activity": activity_choice,
        "activity_conf": round(activity_conf, 4),
        "perception_hz": hz_choice,
        "perception_hz_conf": round(hz_conf, 4),
        "threat_level": threat_choice,
        "threat_level_conf": round(threat_conf, 4),
        "throttle": throttle_choice,
        "throttle_conf": round(throttle_conf, 4),
        "steer": steer_choice,
        "steer_conf": round(steer_conf, 4),
        "obstacle": obstacle_choice,
        "obstacle_conf": round(obstacle_conf, 4),
        "button": button_choice,
        "button_conf": round(button_conf, 4),
        "situation": sit_choice,
        "situation_conf": round(sit_conf, 4),
        "standing_protagonist_veto": standing_veto,
        "rules_triggered": rules,
    }


def encode_image(path: Path, max_side: int) -> str:
    img = Image.open(path).convert("RGB")
    if max_side > 0 and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_decisions(endpoint: str, img_b64: str, q_keys: list[str], timeout: float) -> tuple[dict, float]:
    q_dict = {k: QUESTIONS[k] for k in q_keys}
    payload = {
        "model": "local-d1-omni-600m",
        "input": [
            {"type": "text", "text": "[IMG] Fullscreen PS5 View\nFrame NOW:"},
            {"type": "image", "data": img_b64, "mime_type": "image/jpeg", "resolution": "medium"},
        ],
        "questions": q_dict,
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(3):
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if body.get("skipped") and attempt < 2:
            time.sleep(0.25)
            continue
        return body, wall_ms
    return body, wall_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(default_root()), help="repo 根目錄")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8787/v1/decisions", help="S1 Jev 端點 URL")
    ap.add_argument("--out", help="輸出 JSONL（預設 verification/results/s1_jev.jsonl）")
    ap.add_argument("--max-side", type=int, default=384, help="送出前縮圖長邊上限 px（預設 384；server 上限 448）")
    ap.add_argument("--timeout", type=float, default=20.0, help="單次 HTTP 逾時秒數（預設 20）")
    ap.add_argument("--full-j9", action="store_true", help="額外重播 J9 輔助題（intent/expected_benefit/environment/target_priority/vehicle_maneuver/camera_action）")
    ap.add_argument("--resume", action="store_true", help="跳過輸出檔中已成功的 frame_id")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 幀（測試用，0=全部）")
    args = ap.parse_args()

    root = Path(args.root)
    man = load_manifest(root)
    if args.limit > 0:
        man = man[:args.limit]
    out_path = Path(args.out) if args.out else vdir(root) / "results" / "s1_jev.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_fids = set()
    if args.resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if not obj.get("error"):
                        done_fids.add(obj.get("frame_id"))
                except Exception:
                    pass

    batches = list(CORE_BATCHES) + (list(EXTRA_J9_BATCHES) if args.full_j9 else [])
    mode = "a" if args.resume and out_path.exists() else "w"
    ok_cnt = err_cnt = skip_cnt = 0
    all_batch_ms = []
    all_frame_ms = []
    t_start = time.perf_counter()

    with open(out_path, mode, encoding="utf-8") as fout:
        for i, m in enumerate(man, 1):
            fid = m["frame_id"]
            if fid in done_fids:
                skip_cnt += 1
                continue
            img_path = vdir(root) / m["img"]
            if not img_path.exists():
                rec = {"frame_id": fid, "clip": m["clip"], "set": m["set"], "t_sec": m.get("t_sec"),
                       "error": f"找不到圖片：{img_path}", "latency_ms": 0.0}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                err_cnt += 1
                continue
            try:
                img_b64 = encode_image(img_path, args.max_side)
                raw_answers = {}
                batch_latencies = {}
                server_latencies = {}
                model_name = ""
                skipped_any = False
                ft0 = time.perf_counter()
                for b in batches:
                    resp, w_ms = call_decisions(args.endpoint, img_b64, b, args.timeout)
                    model_name = resp.get("model", model_name)
                    if resp.get("skipped"):
                        skipped_any = True
                    ans = resp.get("answers") or {}
                    for k in b:
                        if k in ans:
                            raw_answers[k] = ans[k]
                    bkey = "+".join(b)
                    batch_latencies[bkey] = round(w_ms, 1)
                    server_latencies[bkey] = resp.get("latency_ms")
                    all_batch_ms.append(w_ms)
                frame_ms = (time.perf_counter() - ft0) * 1000.0
                all_frame_ms.append(frame_ms)
                post = apply_j10_postprocess(raw_answers)
                rec = {
                    "frame_id": fid,
                    "clip": m["clip"],
                    "set": m["set"],
                    "t_sec": m.get("t_sec"),
                    "model": model_name,
                    "config": "image_only_offline",
                    "skipped": skipped_any,
                    "latency_ms": round(frame_ms, 1),
                    "batch_latencies_ms": batch_latencies,
                    "server_latencies_ms": server_latencies,
                    "raw": raw_answers,
                    "post": post,
                    "error": None,
                }
                ok_cnt += 1
            except Exception as exc:
                rec = {
                    "frame_id": fid,
                    "clip": m["clip"],
                    "set": m["set"],
                    "t_sec": m.get("t_sec"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency_ms": 0.0,
                }
                err_cnt += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 25 == 0 or i == len(man):
                el = time.perf_counter() - t_start
                print(f"[{i}/{len(man)}] 成功={ok_cnt} 失敗={err_cnt} 續跑略過={skip_cnt} 累計={el:.1f}s", flush=True)

    total_s = time.perf_counter() - t_start
    print(f"完成：{out_path}（成功 {ok_cnt}、失敗 {err_cnt}、略過 {skip_cnt}，總耗時 {total_s:.1f}s）")
    if all_batch_ms:
        s_b = sorted(all_batch_ms)
        s_f = sorted(all_frame_ms)
        p50_b = s_b[len(s_b) // 2]
        p95_b = s_b[min(len(s_b) - 1, int(len(s_b) * 0.95))]
        p50_f = s_f[len(s_f) // 2]
        p95_f = s_f[min(len(s_f) - 1, int(len(s_f) * 0.95))]
        print(f"單次呼叫延遲（2 題+圖）：p50={p50_b:.1f}ms, p95={p95_b:.1f}ms；整幀（{len(batches)} 批）：p50={p50_f:.1f}ms, p95={p95_f:.1f}ms")


if __name__ == "__main__":
    main()
