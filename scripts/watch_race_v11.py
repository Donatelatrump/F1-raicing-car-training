"""
Le Mans RL V11.2 - Carrera 8 IAs con multiprocessing.

Uso desde la raíz del proyecto:
    python scripts/watch_race_v11_2_mp8.py

Pista corta en PowerShell:
    $env:LEMANS_SHORT_TRACK="1"
    $env:LEMANS_SHORT_TRACK_LENGTH_M="3000"
    python scripts/watch_race_v11_2_mp8.py

Qué hace:
- Lanza 8 coches usando el mismo modelo PPO.
- Cada coche vive en su propio proceso de CPU.
- El proceso principal solo dibuja, calcula choques entre coches y manda estados públicos.
- Los coches rivales se inyectan en los sensores como paredes móviles.
- Si dos coches chocan después del ghost start, ambos quedan DNF.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame
from stable_baselines3 import PPO

from lemans_rl.envs.lemans_env import LeMansF1Env
from lemans_rl.envs.constants import (
    SENSOR_ANGLES_DEG,
    SENSOR_RANGE_M,
    N_SENSORS,
    SENSOR_DANGER_POWER,
    CAR_LENGTH_M,
    CAR_WIDTH_M,
)

try:
    from lemans_rl.envs.constants import WATCH_ANTICIPATION_DISTANCES_M
except Exception:
    WATCH_ANTICIPATION_DISTANCES_M = (45.0, 90.0, 135.0)

try:
    from lemans_rl.envs.geometry import polygons_intersect
except Exception:
    polygons_intersect = None


# --------------------------- Visual ---------------------------
WINDOW_W = 1440
WINDOW_H = 900
START_ZOOM = 3.3
CAMERA_LERP = 0.16
TRAIL_POINTS = 500
FPS = 60

# --------------------------- Carrera ---------------------------
N_CARS = 8
GRID_COLS = 2
GRID_LATERAL_OFFSETS_M = (-2.6, 2.6)
GRID_ROW_GAP_M = 30.0
START_GRID_PROGRESS_M = 180.0
START_DELAY_FRAMES_STEP = 16
COLLISION_GRACE_FRAMES = 300

# Tráfico / rivales como paredes móviles
TRAFFIC_FRONT_DANGER_M = 34.0
TRAFFIC_FRONT_CRITICAL_M = 16.0
TRAFFIC_SIDE_DANGER_M = 4.6
TRAFFIC_HARD_BRAKE_SPEED_MPS = 10.0
TRAFFIC_RAY_PADDING_M = 0.45

DEFAULT_STOCHASTIC_POLICY = True
WORKER_JOIN_TIMEOUT_S = 2.0

COLORS = [
    (245, 45, 45),
    (60, 150, 255),
    (255, 190, 60),
    (80, 220, 120),
    (220, 90, 255),
    (255, 120, 60),
    (120, 230, 230),
    (230, 230, 80),
]

MODEL_CANDIDATES = [
    "models/ppo_lemans_v10_6_open_curve_best.zip",
    "models/ppo_lemans_v10_6_open_curve_latest.zip",
    "models/ppo_lemans_v10_2_wall_soft_best.zip",
    "models/ppo_lemans_v10_2_wall_soft_latest.zip",
    "models/ppo_lemans_v10_2_stable_10_8M.zip",
    "models/ppo_lemans_v10_2_best_10_8M.zip",
    "models/ppo_lemans_v8_survival_drag_best.zip",
    "models/ppo_lemans_v8_survival_drag_latest.zip",
]


# --------------------------- Datos main ---------------------------
@dataclass
class CarState:
    idx: int
    name: str
    color: Tuple[int, int, int]
    alive: bool = True
    dnf_reason: str = ""
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    angle: float = 0.0
    speed_mps: float = 0.0
    laps: int = 0
    lap_distance_m: float = 0.0
    race_progress_m: float = 0.0
    progress_score: float = 0.0
    total_reward: float = 0.0
    last_reward: float = 0.0
    raw_action: int = 0
    effective_action: int = 0
    traffic_shielded: bool = False
    traffic_reason: str = "none"
    traffic_front_m: float = SENSOR_RANGE_M
    traffic_left_m: float = SENSOR_RANGE_M
    traffic_right_m: float = SENSOR_RANGE_M
    terminated_reason: str = ""
    trail: deque = field(default_factory=lambda: deque(maxlen=TRAIL_POINTS))

    @property
    def speed_kmh(self) -> float:
        return self.speed_mps * 3.6


def state_from_payload(payload: dict, old: Optional[CarState] = None) -> CarState:
    st = old or CarState(
        idx=int(payload["idx"]),
        name=str(payload.get("name", f"AI-{int(payload['idx']) + 1:02d}")),
        color=COLORS[int(payload["idx"]) % len(COLORS)],
    )
    st.idx = int(payload["idx"])
    st.name = str(payload.get("name", st.name))
    st.alive = bool(payload.get("alive", True))
    st.dnf_reason = str(payload.get("dnf_reason", ""))
    st.pos = np.asarray(payload.get("pos", st.pos), dtype=float)
    st.angle = float(payload.get("angle", st.angle))
    st.speed_mps = float(payload.get("speed_mps", st.speed_mps))
    st.laps = int(payload.get("laps", st.laps))
    st.lap_distance_m = float(payload.get("lap_distance_m", st.lap_distance_m))
    st.race_progress_m = float(payload.get("race_progress_m", st.race_progress_m))
    st.progress_score = float(payload.get("progress_score", st.progress_score))
    st.total_reward = float(payload.get("total_reward", st.total_reward))
    st.last_reward = float(payload.get("last_reward", st.last_reward))
    st.raw_action = int(payload.get("raw_action", st.raw_action))
    st.effective_action = int(payload.get("effective_action", st.effective_action))
    st.traffic_shielded = bool(payload.get("traffic_shielded", st.traffic_shielded))
    st.traffic_reason = str(payload.get("traffic_reason", st.traffic_reason))
    st.traffic_front_m = float(payload.get("traffic_front_m", st.traffic_front_m))
    st.traffic_left_m = float(payload.get("traffic_left_m", st.traffic_left_m))
    st.traffic_right_m = float(payload.get("traffic_right_m", st.traffic_right_m))
    st.terminated_reason = str(payload.get("terminated_reason", st.terminated_reason))
    if len(st.trail) == 0 or np.linalg.norm(st.trail[-1] - st.pos) > 0.05:
        st.trail.append(st.pos.copy())
    return st


def public_payload(states: List[CarState]) -> List[dict]:
    return [
        {
            "idx": s.idx,
            "alive": s.alive,
            "pos": s.pos.tolist(),
            "angle": float(s.angle),
        }
        for s in states
    ]


# --------------------------- Geometría compartida ---------------------------
def find_model_path() -> str:
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            print(f"Modelo seleccionado: {path}")
            return path
    raise FileNotFoundError(
        "No encontré modelo entrenado en models/. Busca uno de estos nombres:\n"
        + "\n".join(f"  - {p}" for p in MODEL_CANDIDATES)
    )


def car_polygon_from_state(pos, angle: float, inflate: float = 0.0) -> np.ndarray:
    pos = np.asarray(pos, dtype=float)
    c = math.cos(float(angle))
    s = math.sin(float(angle))
    forward = np.array([c, s], dtype=float)
    right = np.array([-s, c], dtype=float)
    half_l = CAR_LENGTH_M * 0.5 + inflate
    half_w = CAR_WIDTH_M * 0.5 + inflate
    return np.asarray(
        [
            pos + forward * half_l + right * half_w,
            pos + forward * half_l - right * half_w,
            pos - forward * half_l - right * half_w,
            pos - forward * half_l + right * half_w,
        ],
        dtype=float,
    )


def action_to_int(action) -> int:
    return int(np.asarray(action).item())


def action_to_controls(action: int) -> tuple[bool, bool, int]:
    action = int(action)
    throttle = action in (1, 5, 6)
    brake = action in (2, 7, 8)
    steer = 0
    if action in (3, 5, 7):
        steer -= 1
    if action in (4, 6, 8):
        steer += 1
    return throttle, brake, steer


def controls_to_action(throttle: bool, brake: bool, steer: int) -> int:
    steer = int(np.clip(steer, -1, 1))
    if brake:
        if steer < 0:
            return 7
        if steer > 0:
            return 8
        return 2
    if throttle:
        if steer < 0:
            return 5
        if steer > 0:
            return 6
        return 1
    if steer < 0:
        return 3
    if steer > 0:
        return 4
    return 0


def ray_segment_distance(ray_origin: np.ndarray, ray_dir: np.ndarray, a: np.ndarray, b: np.ndarray) -> Optional[float]:
    p = ray_origin.astype(float)
    r = ray_dir.astype(float)
    q = a.astype(float)
    seg = (b - a).astype(float)
    denom = r[0] * seg[1] - r[1] * seg[0]
    if abs(denom) < 1e-9:
        return None
    qp = q - p
    t = (qp[0] * seg[1] - qp[1] * seg[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return float(t)
    return None


def ray_polygon_distance(ray_origin: np.ndarray, ray_angle: float, polygon: np.ndarray, max_dist: float) -> float:
    direction = np.array([math.cos(ray_angle), math.sin(ray_angle)], dtype=float)
    best = float(max_dist)
    n = len(polygon)
    for i in range(n):
        a = np.asarray(polygon[i], dtype=float)
        b = np.asarray(polygon[(i + 1) % n], dtype=float)
        d = ray_segment_distance(ray_origin, direction, a, b)
        if d is not None and 0.0 <= d < best:
            best = d
    return best


def polygons_overlap(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    if polygons_intersect is not None:
        return bool(polygons_intersect(poly_a, poly_b))

    def axes(poly):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            normal = np.array([-edge[1], edge[0]], dtype=float)
            norm = np.linalg.norm(normal)
            if norm > 1e-9:
                yield normal / norm

    for axis in list(axes(poly_a)) + list(axes(poly_b)):
        a_proj = poly_a @ axis
        b_proj = poly_b @ axis
        if a_proj.max() < b_proj.min() or b_proj.max() < a_proj.min():
            return False
    return True


def draw_text(surface, font, text, x, y, color=(235, 235, 235)):
    surface.blit(font.render(str(text), True, color), (x, y))


# --------------------------- Worker por coche ---------------------------
def place_env_on_grid(env: LeMansF1Env, grid_idx: int):
    col = grid_idx % GRID_COLS
    row = grid_idx // GRID_COLS
    progress_m = max(5.0, START_GRID_PROGRESS_M - row * GRID_ROW_GAP_M) % env.track.length_m
    requested_lateral = float(GRID_LATERAL_OFFSETS_M[col])
    safe_half = max(1.2, float(getattr(env.track, "width_m", 14.0)) * 0.26)
    lateral = float(np.clip(requested_lateral, -safe_half, safe_half))

    center = env.track.point_at_progress_m(progress_m)
    tangent = env.track.tangent_at_progress_m(progress_m)
    normal = np.array([-math.sin(tangent), math.cos(tangent)], dtype=float)
    pos = center + normal * lateral

    env.car.reset(pos[0], pos[1], tangent)
    env.car.v = 0.0
    env.car.alive = True
    if hasattr(env.car, "car_hits"):
        env.car.car_hits = 0
    env.race_progress_m = float(progress_m)
    env.episode_start_progress_m = float(progress_m)
    env.lap_distance_m = 0.0
    env.last_progress = 0.0
    env.completed_lap = False
    env.laps_completed = 0
    env.next_checkpoint_idx = 1
    env.steps_since_checkpoint = 0
    env.steps_since_tile = 0
    env.last_checkpoint_step = 0
    env.last_tile_idx = env.track.tile_index_at_progress_m(env.race_progress_m)
    if hasattr(env.track, "brake_plan_at_progress_m"):
        env._last_speed_plan = env.track.brake_plan_at_progress_m(env.race_progress_m, current_speed_mps=0.0)


def payload_from_env(idx: int, env: LeMansF1Env, *, name: str, alive: bool, reason: str, total_reward: float,
                     last_reward: float, raw_action: int, effective_action: int, traffic_shielded: bool,
                     traffic_reason: str, traffic_front_m: float, traffic_left_m: float, traffic_right_m: float,
                     terminated_reason: str = "") -> dict:
    laps = int(getattr(env, "laps_completed", 0))
    lap_dist = float(getattr(env, "lap_distance_m", 0.0))
    progress_score = laps * float(env.track.length_m) + lap_dist
    return {
        "idx": idx,
        "name": name,
        "alive": bool(alive),
        "dnf_reason": str(reason),
        "pos": np.asarray(env.car.pos, dtype=float).tolist(),
        "angle": float(env.car.angle),
        "speed_mps": float(env.car.v),
        "laps": laps,
        "lap_distance_m": lap_dist,
        "race_progress_m": float(getattr(env, "race_progress_m", 0.0)),
        "progress_score": progress_score,
        "total_reward": float(total_reward),
        "last_reward": float(last_reward),
        "raw_action": int(raw_action),
        "effective_action": int(effective_action),
        "traffic_shielded": bool(traffic_shielded),
        "traffic_reason": str(traffic_reason),
        "traffic_front_m": float(traffic_front_m),
        "traffic_left_m": float(traffic_left_m),
        "traffic_right_m": float(traffic_right_m),
        "terminated_reason": str(terminated_reason),
    }


def worker_dynamic_sensor_distances(env: LeMansF1Env, idx: int, public_states: List[dict]) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(env.car.pos, dtype=float)
    combined = []
    traffic_only = []
    rival_polys = []
    for other in public_states:
        if int(other["idx"]) == idx or not bool(other.get("alive", True)):
            continue
        rival_polys.append(
            car_polygon_from_state(other["pos"], float(other["angle"]), inflate=TRAFFIC_RAY_PADDING_M)
        )

    for deg in SENSOR_ANGLES_DEG:
        ang = env.car.angle + math.radians(float(deg))
        track_d = env.track.ray_distance_to_wall_local(pos, ang, center_progress_m=env.race_progress_m)
        car_d = float(SENSOR_RANGE_M)
        for poly in rival_polys:
            car_d = min(car_d, ray_polygon_distance(pos, ang, poly, SENSOR_RANGE_M))
        combined.append(min(float(track_d), car_d))
        traffic_only.append(car_d)

    return np.asarray(combined, dtype=np.float32), np.asarray(traffic_only, dtype=np.float32)


def obs_with_dynamic_cars(env: LeMansF1Env, obs: np.ndarray, idx: int, public_states: List[dict]) -> tuple[np.ndarray, tuple[float, float, float]]:
    out = np.asarray(obs, dtype=np.float32).copy()
    combined, traffic_only = worker_dynamic_sensor_distances(env, idx, public_states)
    for i, d in enumerate(combined[:N_SENSORS]):
        ratio = float(np.clip(d / SENSOR_RANGE_M, 0.0, 1.0))
        scaled = ratio ** SENSOR_DANGER_POWER
        out[i] = np.float32(scaled * 2.0 - 1.0)

    front = [i for i, deg in enumerate(SENSOR_ANGLES_DEG) if abs(float(deg)) <= 15]
    left = [i for i, deg in enumerate(SENSOR_ANGLES_DEG) if float(deg) < -15]
    right = [i for i, deg in enumerate(SENSOR_ANGLES_DEG) if float(deg) > 15]
    traffic_front_m = float(np.min(traffic_only[front])) if front else float(np.min(traffic_only))
    traffic_left_m = float(np.min(traffic_only[left])) if left else float(SENSOR_RANGE_M)
    traffic_right_m = float(np.min(traffic_only[right])) if right else float(SENSOR_RANGE_M)
    return out, (traffic_front_m, traffic_left_m, traffic_right_m)


def apply_traffic_safety(action: int, speed_mps: float, traffic_front_m: float, traffic_left_m: float, traffic_right_m: float) -> tuple[int, bool, str]:
    throttle, brake, steer = action_to_controls(action)
    shielded = False
    reasons = []

    if traffic_front_m < TRAFFIC_FRONT_CRITICAL_M:
        throttle = False
        brake = True
        shielded = True
        reasons.append("traffic_hard_brake")
    elif traffic_front_m < TRAFFIC_FRONT_DANGER_M and speed_mps > TRAFFIC_HARD_BRAKE_SPEED_MPS:
        throttle = False
        brake = True
        shielded = True
        reasons.append("traffic_brake")
    elif traffic_front_m < TRAFFIC_FRONT_DANGER_M:
        throttle = False
        shielded = True
        reasons.append("traffic_no_throttle")

    if traffic_left_m < TRAFFIC_SIDE_DANGER_M and steer < 0:
        steer = 1
        throttle = False
        shielded = True
        reasons.append("away_left_car")
    if traffic_right_m < TRAFFIC_SIDE_DANGER_M and steer > 0:
        steer = -1
        throttle = False
        shielded = True
        reasons.append("away_right_car")

    new_action = controls_to_action(throttle, brake, steer)
    return new_action, shielded, "+".join(reasons) if reasons else "none"


def car_worker(conn, idx: int, model_path: str, env_vars: dict):
    # Reinyecta variables importantes en el proceso hijo, especialmente pista corta.
    os.environ.update({str(k): str(v) for k, v in env_vars.items()})
    name = f"AI-{idx + 1:02d}"
    model = PPO.load(model_path, device="cpu")
    env = LeMansF1Env(render_mode=None, terminate_on_lap=False)
    obs, _ = env.reset()
    place_env_on_grid(env, idx)
    obs = env._obs()

    alive = True
    reason = ""
    total_reward = 0.0
    last_reward = 0.0
    raw_action = 0
    effective_action = 0
    traffic_shielded = False
    traffic_reason = "none"
    traffic_front_m = SENSOR_RANGE_M
    traffic_left_m = SENSOR_RANGE_M
    traffic_right_m = SENSOR_RANGE_M
    start_delay_frames = idx * START_DELAY_FRAMES_STEP

    def current_payload(terminated_reason=""):
        return payload_from_env(
            idx, env, name=name, alive=alive, reason=reason, total_reward=total_reward,
            last_reward=last_reward, raw_action=raw_action, effective_action=effective_action,
            traffic_shielded=traffic_shielded, traffic_reason=traffic_reason,
            traffic_front_m=traffic_front_m, traffic_left_m=traffic_left_m,
            traffic_right_m=traffic_right_m, terminated_reason=terminated_reason,
        )

    conn.send({"type": "ready", "state": current_payload()})

    while True:
        msg = conn.recv()
        cmd = msg.get("cmd")
        if cmd == "shutdown":
            conn.send({"type": "shutdown_ack", "idx": idx})
            break
        if cmd == "reset":
            obs, _ = env.reset()
            place_env_on_grid(env, idx)
            obs = env._obs()
            alive = True
            reason = ""
            total_reward = 0.0
            last_reward = 0.0
            raw_action = 0
            effective_action = 0
            traffic_shielded = False
            traffic_reason = "none"
            traffic_front_m = SENSOR_RANGE_M
            traffic_left_m = SENSOR_RANGE_M
            traffic_right_m = SENSOR_RANGE_M
            conn.send({"type": "state", "state": current_payload()})
            continue
        if cmd == "kill":
            alive = False
            reason = str(msg.get("reason", "DNF"))
            env.car.alive = False
            env.car.v = 0.0
            conn.send({"type": "state", "state": current_payload(reason)})
            continue
        if cmd != "step":
            conn.send({"type": "error", "idx": idx, "error": f"unknown cmd: {cmd}"})
            continue

        race_frame = int(msg.get("race_frame", 0))
        public_states = msg.get("states", [])
        stochastic = bool(msg.get("stochastic", DEFAULT_STOCHASTIC_POLICY))

        if not alive:
            conn.send({"type": "state", "state": current_payload()})
            continue

        if race_frame < start_delay_frames:
            raw_action = 2
            effective_action = 2
            traffic_shielded = False
            traffic_reason = "start_delay"
        else:
            dyn_obs, traffic = obs_with_dynamic_cars(env, obs, idx, public_states)
            traffic_front_m, traffic_left_m, traffic_right_m = traffic
            action, _ = model.predict(dyn_obs, deterministic=not stochastic)
            raw_action = action_to_int(action)
            effective_action, traffic_shielded, traffic_reason = apply_traffic_safety(
                raw_action,
                float(env.car.v),
                traffic_front_m,
                traffic_left_m,
                traffic_right_m,
            )

        obs, reward, terminated, truncated, info = env.step(effective_action)
        last_reward = float(reward)
        total_reward += float(reward)
        terminated_reason = str(info.get("terminated_reason", ""))
        if terminated or truncated or not env.car.alive:
            alive = False
            reason = terminated_reason or "wall/truncated"
            env.car.v = 0.0

        conn.send({"type": "state", "state": current_payload(terminated_reason)})


# --------------------------- Main / Pygame ---------------------------
def start_workers(model_path: str, n_cars: int = N_CARS):
    ctx = mp.get_context("spawn")
    env_vars = {
        "LEMANS_SHORT_TRACK": os.environ.get("LEMANS_SHORT_TRACK", "0"),
        "LEMANS_SHORT_TRACK_LENGTH_M": os.environ.get("LEMANS_SHORT_TRACK_LENGTH_M", "3000"),
    }
    workers = []
    states: List[Optional[CarState]] = [None] * n_cars
    for i in range(n_cars):
        parent_conn, child_conn = ctx.Pipe()
        proc = ctx.Process(target=car_worker, args=(child_conn, i, model_path, env_vars), daemon=True)
        proc.start()
        workers.append((proc, parent_conn))

    for i, (_proc, conn) in enumerate(workers):
        msg = conn.recv()
        if msg.get("type") != "ready":
            raise RuntimeError(f"Worker {i} no inició correctamente: {msg}")
        states[i] = state_from_payload(msg["state"])
    return workers, [s for s in states if s is not None]


def stop_workers(workers):
    for proc, conn in workers:
        try:
            if proc.is_alive():
                conn.send({"cmd": "shutdown"})
        except Exception:
            pass
    deadline = time.time() + WORKER_JOIN_TIMEOUT_S
    for proc, conn in workers:
        try:
            if conn.poll(max(0.0, deadline - time.time())):
                conn.recv()
        except Exception:
            pass
    for proc, _conn in workers:
        proc.join(timeout=0.2)
        if proc.is_alive():
            proc.terminate()


def reset_workers(workers, states: List[CarState]) -> List[CarState]:
    for _proc, conn in workers:
        conn.send({"cmd": "reset"})
    new_states = []
    for old, (_proc, conn) in zip(states, workers):
        msg = conn.recv()
        new_states.append(state_from_payload(msg["state"], old))
        new_states[-1].trail.clear()
        new_states[-1].trail.append(new_states[-1].pos.copy())
    return new_states


def step_workers(workers, states: List[CarState], race_frame: int, stochastic: bool) -> List[CarState]:
    public = public_payload(states)
    for st, (_proc, conn) in zip(states, workers):
        if st.alive:
            conn.send({"cmd": "step", "race_frame": race_frame, "states": public, "stochastic": stochastic})
    for i, (st, (_proc, conn)) in enumerate(zip(states, workers)):
        if st.alive:
            msg = conn.recv()
            if msg.get("type") == "state":
                states[i] = state_from_payload(msg["state"], st)
    return states


def kill_worker(workers, states: List[CarState], idx: int, reason: str):
    st = states[idx]
    if not st.alive:
        return
    st.alive = False
    st.dnf_reason = reason
    st.speed_mps = 0.0
    proc, conn = workers[idx]
    try:
        conn.send({"cmd": "kill", "reason": reason})
        if conn.poll(0.05):
            msg = conn.recv()
            if msg.get("type") == "state":
                states[idx] = state_from_payload(msg["state"], st)
    except Exception:
        pass


def check_car_collisions(workers, states: List[CarState], race_frame: int):
    if race_frame < COLLISION_GRACE_FRAMES:
        return
    for i, a in enumerate(states):
        if not a.alive:
            continue
        poly_a = car_polygon_from_state(a.pos, a.angle, inflate=0.0)
        for j in range(i + 1, len(states)):
            b = states[j]
            if not b.alive:
                continue
            poly_b = car_polygon_from_state(b.pos, b.angle, inflate=0.0)
            if polygons_overlap(poly_a, poly_b):
                kill_worker(workers, states, i, f"choque con {b.name}")
                kill_worker(workers, states, j, f"choque con {a.name}")
                break


def ranking(states: List[CarState]) -> List[CarState]:
    return sorted(states, key=lambda r: (r.alive, r.progress_score, r.total_reward), reverse=True)


def main():
    mp.freeze_support()
    model_path = find_model_path()
    print(f"Iniciando {N_CARS} procesos de coche. Esto puede tardar porque cada proceso carga el modelo...")
    workers, states = start_workers(model_path, N_CARS)

    # Entorno solo para dibujar pista en el proceso principal.
    draw_env = LeMansF1Env(render_mode=None, terminate_on_lap=False)
    draw_env.reset()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Le Mans RL V11.2 - 8 AI Race / Multiprocessing")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 17)
    small_font = pygame.font.SysFont("consolas", 14)
    big_font = pygame.font.SysFont("consolas", 28, bold=True)

    selected_idx = 0
    camera = np.array(states[selected_idx].pos, dtype=np.float64)
    zoom = START_ZOOM
    paused = False
    show_sensors = False  # desactivado por defecto para ganar FPS
    show_overview = False
    stochastic_policy = DEFAULT_STOCHASTIC_POLICY
    race_frame = 0
    fps_avg = deque(maxlen=80)

    def selected() -> CarState:
        return states[selected_idx % len(states)]

    def to_screen(p):
        p = np.asarray(p, dtype=np.float64)
        if show_overview:
            pts = draw_env.track.points
            min_xy = pts.min(axis=0)
            max_xy = pts.max(axis=0)
            size = np.maximum(max_xy - min_xy, 1.0)
            margin = 70
            scale = min((WINDOW_W - margin * 2) / size[0], (WINDOW_H - margin * 2) / size[1])
            x = (p[0] - min_xy[0]) * scale + margin
            y = (p[1] - min_xy[1]) * scale + margin
            return int(x), int(y)
        x = (p[0] - camera[0]) * zoom + WINDOW_W / 2
        y = (p[1] - camera[1]) * zoom + WINDOW_H / 2
        return int(x), int(y)

    def draw_track():
        polygons = draw_env.track.road_polygons[::2] if show_overview else draw_env.track.road_polygons
        for poly in polygons:
            pts = [to_screen(p) for p in poly]
            if not show_overview and all((x < -120 or x > WINDOW_W + 120 or y < -120 or y > WINDOW_H + 120) for x, y in pts):
                continue
            pygame.draw.polygon(screen, (58, 58, 64), pts)
        pts = [to_screen(p) for p in draw_env.track.points]
        pygame.draw.lines(screen, (225, 225, 225), True, pts, 2 if not show_overview else 1)
        pygame.draw.circle(screen, (0, 235, 60), to_screen(draw_env.track.start_pos), 7)

    def draw_car(st: CarState):
        poly = car_polygon_from_state(st.pos, st.angle, inflate=0.0)
        pts = [to_screen(p) for p in poly]
        color = st.color if st.alive else (95, 95, 95)
        pygame.draw.polygon(screen, color, pts)
        border = (255, 255, 255) if st.idx == selected_idx else (25, 25, 25)
        pygame.draw.polygon(screen, border, pts, 2 if st.idx == selected_idx else 1)
        nose = st.pos + np.array([math.cos(st.angle), math.sin(st.angle)]) * 8.0
        pygame.draw.line(screen, (255, 240, 0), to_screen(st.pos), to_screen(nose), 2)
        draw_text(screen, small_font, str(st.idx + 1), *to_screen(st.pos), color=(255, 255, 255))

    def draw_sensors_for_selected():
        # Para no matar FPS, se dibujan sensores aproximados: solo debug de tráfico reportado.
        if not show_sensors or show_overview:
            return
        st = selected()
        if not st.alive:
            return
        pos = st.pos
        for dist, deg, color in [
            (st.traffic_front_m, 0.0, (255, 80, 80)),
            (st.traffic_left_m, -45.0, (255, 180, 0)),
            (st.traffic_right_m, 45.0, (255, 180, 0)),
        ]:
            d = min(float(dist), SENSOR_RANGE_M)
            ang = st.angle + math.radians(deg)
            end = pos + np.array([math.cos(ang), math.sin(ang)]) * d
            pygame.draw.line(screen, color, to_screen(pos), to_screen(end), 2)

    def draw_anticipation_for_selected():
        if show_overview:
            return
        st = selected()
        for dist in WATCH_ANTICIPATION_DISTANCES_M:
            p = draw_env.track.point_at_progress_m(st.race_progress_m + dist)
            pygame.draw.circle(screen, (60, 150, 255), to_screen(p), 5, 1)

    def draw_hud():
        r = selected()
        ordered = ranking(states)
        alive_count = sum(1 for x in states if x.alive)
        fps_text = sum(fps_avg) / max(1, len(fps_avg))
        pygame.draw.rect(screen, (10, 10, 14), (10, 10, 550, 300), border_radius=8)
        pygame.draw.rect(screen, (80, 80, 90), (10, 10, 550, 300), 1, border_radius=8)

        draw_text(screen, big_font, "Le Mans RL V11.2 - 8 AI Race MP", 22, 18, (80, 200, 255))
        draw_text(screen, font, f"Coche: {r.name} | {'RUNNING' if r.alive else 'DNF: ' + r.dnf_reason}", 22, 55, r.color if r.alive else (255, 120, 80))
        draw_text(screen, font, f"Vel: {r.speed_kmh:6.1f} km/h | Vueltas: {r.laps} | FPS: {fps_text:5.1f}", 22, 78)
        draw_text(screen, font, f"Progreso: {r.progress_score:8.1f} m | Reward: {r.total_reward:8.1f}", 22, 101)
        draw_text(screen, font, f"Traffic F/L/R: {r.traffic_front_m:4.1f} / {r.traffic_left_m:4.1f} / {r.traffic_right_m:4.1f} m", 22, 124)
        draw_text(screen, font, f"Action raw->eff: {r.raw_action}->{r.effective_action} | Shield: {'ON' if r.traffic_shielded else 'off'} {r.traffic_reason}", 22, 147, (255, 190, 80) if r.traffic_shielded else (170, 220, 170))
        draw_text(screen, font, f"Vivos: {alive_count}/{len(states)} | Policy: {'stochastic' if stochastic_policy else 'deterministic'} | Ghost: {max(0, COLLISION_GRACE_FRAMES - race_frame)}f", 22, 170)
        draw_text(screen, font, "Controles: SPACE pausa | TAB mapa | S sensores | C coche | D policy | R reinicia | 1-8 selecciona", 22, 193, (190, 190, 190))
        draw_text(screen, font, "Modo: 8 procesos, uno por coche. Render y choques en proceso principal.", 22, 216, (150, 210, 255))

        x0 = WINDOW_W - 405
        pygame.draw.rect(screen, (10, 10, 14), (x0, 10, 395, 300), border_radius=8)
        pygame.draw.rect(screen, (80, 80, 90), (x0, 10, 395, 300), 1, border_radius=8)
        draw_text(screen, big_font, "Ranking", x0 + 16, 18, (255, 220, 120))
        y = 58
        for pos, rr in enumerate(ordered[:8], start=1):
            status = "OK" if rr.alive else "DNF"
            color = rr.color if rr.alive else (135, 135, 135)
            draw_text(screen, small_font, f"{pos:02d}. {rr.name} {status:3s} lap={rr.laps:2d} prog={rr.progress_score:7.0f}m v={rr.speed_kmh:5.0f}", x0 + 16, y, color)
            y += 26

    running = True
    try:
        while running:
            t0 = time.perf_counter()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_TAB:
                        show_overview = not show_overview
                    elif event.key == pygame.K_s:
                        show_sensors = not show_sensors
                    elif event.key == pygame.K_d:
                        stochastic_policy = not stochastic_policy
                    elif event.key == pygame.K_c:
                        selected_idx = (selected_idx + 1) % len(states)
                    elif event.key == pygame.K_r:
                        states = reset_workers(workers, states)
                        race_frame = 0
                    elif pygame.K_1 <= event.key <= pygame.K_8:
                        selected_idx = min(event.key - pygame.K_1, len(states) - 1)

            if not paused:
                states = step_workers(workers, states, race_frame, stochastic_policy)
                check_car_collisions(workers, states, race_frame)
                race_frame += 1

            target = selected().pos
            camera = (1.0 - CAMERA_LERP) * camera + CAMERA_LERP * target

            screen.fill((15, 15, 20))
            draw_track()
            for st in states:
                if len(st.trail) > 2:
                    pygame.draw.lines(screen, st.color if st.alive else (70, 70, 70), False, [to_screen(p) for p in st.trail], 1)
            draw_anticipation_for_selected()
            draw_sensors_for_selected()
            for st in states:
                draw_car(st)
            draw_hud()
            pygame.display.flip()
            clock.tick(FPS)
            dt = max(time.perf_counter() - t0, 1e-6)
            fps_avg.append(1.0 / dt)
    finally:
        pygame.quit()
        stop_workers(workers)


if __name__ == "__main__":
    main()
