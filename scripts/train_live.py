"""Entrenamiento infinito con visor Pygame interactivo.

Controles durante entrenamiento:
    ESPACIO / P  Pausar o continuar
    S            Guardar modelo manualmente
    ESC / Q      Guardar y salir
    +/-          Zoom
    TAB          Vista completa / cámara del coche
    V            Activar/desactivar render para entrenar más rápido
    T            Activar/desactivar sensores
    [ / ]        Menos/más frames renderizados (render skip)

Este script entrena en un solo entorno para que puedas ver el episodio real
que PPO está usando para aprender. Para entrenar más rápido sin visualización,
usa scripts/train_fast.py.
"""

from __future__ import annotations

import os
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pygame
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from lemans_rl.envs.constants import SENSOR_ANGLES_DEG, SENSOR_RANGE_M
from lemans_rl.envs.lemans_env import LeMansF1Env


MODEL_BASE = os.environ.get("LEMANS_MODEL_BASE", "models/ppo_lemans_v8_survival_drag_live")
LATEST_PATH = MODEL_BASE + "_latest"
BEST_PATH = MODEL_BASE + "_best"
MANUAL_PATH = MODEL_BASE + "_manual_save"
CHECKPOINT_DIR = Path("models/checkpoints_live_v8_survival_drag")
RUNS_DIR = Path("runs")
FORCE_CUDA = os.environ.get("LEMANS_FORCE_CUDA", "0") == "1"
DEVICE = "cuda" if FORCE_CUDA and torch.cuda.is_available() else "cpu"

# Entrenamiento infinito en bloques. Al terminar cada bloque guarda checkpoint
# y continúa automáticamente hasta que presiones ESC/Q o Ctrl+C.
CHUNK_STEPS = 25_000
SAVE_EVERY_STEPS = 25_000
BEST_WINDOW_EPISODES = 20
MAX_STEPS_PER_EPISODE = int(os.environ.get("LEMANS_MAX_STEPS", "1000000"))

WINDOW_W = 1320
WINDOW_H = 860
START_ZOOM = 4.2
CAMERA_LERP = 0.18
TRAIL_POINTS = 1200


def make_env(seed: int = 0):
    def _init():
        env = LeMansF1Env(render_mode=None, max_steps=MAX_STEPS_PER_EPISODE)
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def unwrap_single_env(vec_env):
    """Obtiene el LeMansF1Env real desde DummyVecEnv/Vec wrappers/Monitor."""
    env = vec_env
    if hasattr(env, "venv"):
        env = env.venv
    if hasattr(env, "envs"):
        env = env.envs[0]
    # Monitor/Wrapper
    while hasattr(env, "env"):
        env = env.env
    return env


class LiveTrainingCallback(BaseCallback):
    def __init__(self, save_every_steps: int = SAVE_EVERY_STEPS, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.save_every_steps = save_every_steps
        self.next_save_at = save_every_steps
        self.stop_requested = False
        self.manual_save_requested = False
        self.paused = False
        self.render_enabled = True
        self.render_skip = 1
        self.frame_counter = 0

        self.screen = None
        self.clock = None
        self.font = None
        self.big_font = None
        self.camera = None
        self.zoom = START_ZOOM
        self.show_overview = False
        self.show_sensors = True
        self.trajectory = deque(maxlen=TRAIL_POINTS)

        self.episode_idx = 1
        self.current_ep_reward = 0.0
        self.current_ep_len = 0
        self.last_reward = 0.0
        self.recent_rewards = deque(maxlen=BEST_WINDOW_EPISODES)
        self.recent_lengths = deque(maxlen=BEST_WINDOW_EPISODES)
        self.recent_progress_m = deque(maxlen=BEST_WINDOW_EPISODES)
        self.recent_laps = deque(maxlen=BEST_WINDOW_EPISODES)
        self.best_score = -float("inf")
        self.last_info = {}
        self.last_save_message = ""
        self.last_save_time = 0.0
        self.start_time = time.time()

    def _init_callback(self) -> None:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        Path("models").mkdir(exist_ok=True)
        self._init_pygame()

    def _init_pygame(self):
        if self.screen is not None:
            return
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Le Mans RL V8 - supervivencia + drag")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.big_font = pygame.font.SysFont("consolas", 28, bold=True)
        raw_env = unwrap_single_env(self.training_env)
        self.camera = np.array(raw_env.car.pos, dtype=np.float64)

    def _save_model(self, path: str, message: str):
        self.model.save(path)
        self.last_save_message = f"{message}: {path}.zip"
        self.last_save_time = time.time()
        print(self.last_save_message)

    def _on_step(self) -> bool:
        # Datos del paso real que acaba de usar el entrenamiento.
        rewards = self.locals.get("rewards", [0.0])
        dones = self.locals.get("dones", [False])
        infos = self.locals.get("infos", [{}])

        self.last_reward = float(np.asarray(rewards)[0])
        self.current_ep_reward += self.last_reward
        self.current_ep_len += 1
        self.last_info = infos[0] if len(infos) else {}

        if bool(np.asarray(dones)[0]):
            ep_info = self.last_info.get("episode") if isinstance(self.last_info, dict) else None
            if ep_info:
                ep_reward = float(ep_info.get("r", self.current_ep_reward))
                ep_len = int(ep_info.get("l", self.current_ep_len))
            else:
                ep_reward = self.current_ep_reward
                ep_len = self.current_ep_len

            ep_progress_m = float(self.last_info.get("lap_distance_m", 0.0)) if isinstance(self.last_info, dict) else 0.0
            ep_lap = 1.0 if isinstance(self.last_info, dict) and bool(self.last_info.get("completed_lap", False)) else 0.0

            self.recent_rewards.append(ep_reward)
            self.recent_lengths.append(ep_len)
            self.recent_progress_m.append(ep_progress_m)
            self.recent_laps.append(ep_lap)

            mean_reward = float(np.mean(self.recent_rewards)) if self.recent_rewards else ep_reward
            mean_len = float(np.mean(self.recent_lengths)) if self.recent_lengths else ep_len
            mean_progress_m = float(np.mean(self.recent_progress_m)) if self.recent_progress_m else ep_progress_m
            lap_rate = float(np.mean(self.recent_laps)) if self.recent_laps else ep_lap
            score = mean_reward + 0.03 * mean_progress_m + 80.0 * lap_rate

            print(
                f"[episodio {self.episode_idx:05d}] "
                f"reward={ep_reward:8.1f} len={ep_len:5d} "
                f"media{BEST_WINDOW_EPISODES}={mean_reward:8.1f} "
                f"progreso={mean_progress_m:7.0f}m score={score:8.1f} "
                f"len_media={mean_len:6.1f} steps={self.model.num_timesteps}"
            )

            if len(self.recent_rewards) >= max(5, BEST_WINDOW_EPISODES // 2) and score > self.best_score:
                self.best_score = score
                self._save_model(
                    BEST_PATH,
                    f"Nuevo mejor modelo score={score:.1f} media{BEST_WINDOW_EPISODES}={mean_reward:.1f} progreso={mean_progress_m:.0f}m"
                )

            self.episode_idx += 1
            self.current_ep_reward = 0.0
            self.current_ep_len = 0
            self.trajectory.clear()

        # Guardado automático por pasos.
        if self.model.num_timesteps >= self.next_save_at:
            ckpt = CHECKPOINT_DIR / f"ppo_lemans_v8_live_step_{self.model.num_timesteps}"
            self._save_model(str(ckpt), "Checkpoint automático")
            self._save_model(LATEST_PATH, "Último modelo")
            self.next_save_at += self.save_every_steps

        # Eventos + render.
        self._handle_events()
        if self.paused:
            self._pause_loop()

        self.frame_counter += 1
        if self.render_enabled and (self.frame_counter % self.render_skip == 0):
            self._draw()

        return not self.stop_requested

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._save_model(LATEST_PATH, "Guardado antes de cerrar")
                self.stop_requested = True
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    self._save_model(LATEST_PATH, "Guardado antes de salir")
                    self.stop_requested = True
                elif event.key in (pygame.K_SPACE, pygame.K_p):
                    self.paused = not self.paused
                    if self.paused:
                        self._save_model(LATEST_PATH, "Guardado al pausar")
                elif event.key == pygame.K_s:
                    self._save_model(MANUAL_PATH, "Guardado manual")
                    self._save_model(LATEST_PATH, "Último modelo")
                elif event.key == pygame.K_v:
                    self.render_enabled = not self.render_enabled
                    print(f"Render {'activado' if self.render_enabled else 'desactivado'}")
                elif event.key == pygame.K_TAB:
                    self.show_overview = not self.show_overview
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    self.zoom = min(14.0, self.zoom + 0.4)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.zoom = max(1.0, self.zoom - 0.4)
                elif event.key == pygame.K_t:
                    self.show_sensors = not self.show_sensors
                elif event.key == pygame.K_LEFTBRACKET:
                    self.render_skip = max(1, self.render_skip - 1)
                elif event.key == pygame.K_RIGHTBRACKET:
                    self.render_skip = min(20, self.render_skip + 1)

    def _pause_loop(self):
        while self.paused and not self.stop_requested:
            self._handle_events()
            self._draw(paused=True)
            self.clock.tick(30)

    def _to_screen_factory(self, raw_env):
        if self.camera is None:
            self.camera = np.array(raw_env.car.pos, dtype=np.float64)

        car_pos = np.array(raw_env.car.pos, dtype=np.float64)
        self.camera = (1.0 - CAMERA_LERP) * self.camera + CAMERA_LERP * car_pos

        def to_screen(p):
            p = np.asarray(p, dtype=np.float64)
            if self.show_overview:
                pts = raw_env.track.points
                min_xy = pts.min(axis=0)
                max_xy = pts.max(axis=0)
                size = np.maximum(max_xy - min_xy, 1.0)
                margin = 70
                scale = min((WINDOW_W - margin * 2) / size[0], (WINDOW_H - margin * 2) / size[1])
                x = (p[0] - min_xy[0]) * scale + margin
                y = (p[1] - min_xy[1]) * scale + margin
                return int(x), int(y)

            x = (p[0] - self.camera[0]) * self.zoom + WINDOW_W / 2
            y = (p[1] - self.camera[1]) * self.zoom + WINDOW_H / 2
            return int(x), int(y)

        return to_screen

    def _draw(self, paused: bool = False):
        if self.screen is None:
            return

        raw_env = unwrap_single_env(self.training_env)
        to_screen = self._to_screen_factory(raw_env)
        self.screen.fill((17, 17, 22))

        # Tiles/pista.
        if self.show_overview:
            polys = raw_env.track.road_polygons[::2]
        else:
            polys = raw_env.track.road_polygons
        for poly in polys:
            pts = [to_screen(p) for p in poly]
            if not self.show_overview and all(
                (x < -100 or x > WINDOW_W + 100 or y < -100 or y > WINDOW_H + 100) for x, y in pts
            ):
                continue
            pygame.draw.polygon(self.screen, (58, 58, 64), pts)

        centerline = [to_screen(p) for p in raw_env.track.points]
        pygame.draw.lines(self.screen, (215, 215, 220), True, centerline, 2 if not self.show_overview else 1)
        pygame.draw.circle(self.screen, (0, 235, 80), to_screen(raw_env.track.start_pos), 8)

        # Trayectoria del episodio.
        self.trajectory.append(np.array(raw_env.car.pos, dtype=np.float64))
        if len(self.trajectory) > 2:
            pygame.draw.lines(self.screen, (65, 150, 255), False, [to_screen(p) for p in self.trajectory], 3)

        # Checkpoint objetivo.
        info = self.last_info if isinstance(self.last_info, dict) else {}
        cp = int(info.get("checkpoint", getattr(raw_env, "next_checkpoint_idx", 1)))
        if cp >= raw_env.num_checkpoints:
            target_progress_m = raw_env.track.length_m * 0.988
        else:
            target_progress_m = (cp / max(raw_env.num_checkpoints, 1)) * raw_env.track.length_m
        cp_pos = raw_env.track.point_at_progress_m(target_progress_m)
        pygame.draw.circle(self.screen, (255, 170, 0), to_screen(cp_pos), 10)
        pygame.draw.circle(self.screen, (255, 245, 120), to_screen(cp_pos), 4)

        # Sensores.
        if self.show_sensors and not self.show_overview:
            pos = raw_env.car.pos
            for deg in SENSOR_ANGLES_DEG:
                angle = raw_env.car.angle + np.deg2rad(deg)
                d = raw_env.track.ray_distance_to_wall_local(pos, angle, center_progress_m=raw_env.race_progress_m)
                end = pos + np.array([np.cos(angle), np.sin(angle)]) * d
                color = (0, 230, 120) if d > SENSOR_RANGE_M * 0.45 else (255, 180, 0)
                pygame.draw.line(self.screen, color, to_screen(pos), to_screen(end), 1)
                pygame.draw.circle(self.screen, color, to_screen(end), 3)

        # Coche.
        car_pts = [to_screen(p) for p in raw_env.car.polygon()]
        pygame.draw.polygon(self.screen, (245, 45, 45), car_pts)
        pygame.draw.polygon(self.screen, (255, 255, 255), car_pts, 2)
        nose = raw_env.car.pos + np.array([np.cos(raw_env.car.angle), np.sin(raw_env.car.angle)]) * 10.0
        pygame.draw.line(self.screen, (255, 240, 0), to_screen(raw_env.car.pos), to_screen(nose), 3)

        self._draw_hud(raw_env, paused=paused)
        pygame.display.flip()
        self.clock.tick(60)

    def _draw_text(self, text, x, y, color=(235, 235, 235), big=False):
        font = self.big_font if big else self.font
        self.screen.blit(font.render(str(text), True, color), (x, y))

    def _draw_hud(self, raw_env, paused: bool = False):
        info = self.last_info if isinstance(self.last_info, dict) else {}
        speed_kmh = raw_env.car.v * 3.6
        target_kmh = float(info.get("target_speed_mps", 0.0)) * 3.6
        progress_pct = float(info.get("progress", 0.0)) * 100.0
        curve = float(info.get("curve_ahead", 0.0))
        dist_curve = float(info.get("distance_to_curve_m", 0.0))
        brake_dist = float(info.get("braking_distance_m", 0.0))
        brake_zone = bool(info.get("in_brake_zone", False))
        mean_reward = float(np.mean(self.recent_rewards)) if self.recent_rewards else 0.0
        mean_len = float(np.mean(self.recent_lengths)) if self.recent_lengths else 0.0
        elapsed = time.time() - self.start_time

        pygame.draw.rect(self.screen, (8, 8, 12), (10, 10, 840, 238), border_radius=8)
        pygame.draw.rect(self.screen, (85, 85, 95), (10, 10, 840, 238), 1, border_radius=8)
        self._draw_text("Le Mans RL V8/V9 - entrenamiento infinito en vivo", 22, 18, big=True)
        self._draw_text(f"Steps: {self.model.num_timesteps:,} | tiempo: {elapsed/60:.1f} min | render cada {self.render_skip} step(s)", 22, 55)
        self._draw_text(f"Episodio: {self.episode_idx} | reward ep: {self.current_ep_reward:8.1f} | último reward: {self.last_reward:7.2f}", 22, 78)
        mean_progress_m = float(np.mean(self.recent_progress_m)) if self.recent_progress_m else 0.0
        score_now = mean_reward + 0.03 * mean_progress_m
        self._draw_text(f"Media{BEST_WINDOW_EPISODES}: {mean_reward:8.1f} | progreso: {mean_progress_m:7.0f}m | score: {score_now:8.1f} | mejor: {self.best_score:8.1f}", 22, 101)
        self._draw_text(f"Velocidad: {speed_kmh:6.1f} km/h | objetivo: {target_kmh:6.1f} km/h | progreso: {progress_pct:6.2f}%", 22, 124)
        self._draw_text(f"Checkpoint: {info.get('checkpoint', '?')} | tile: {info.get('tile', '?')} | choques: {info.get('wall_hits', 0)}", 22, 147)
        self._draw_text(f"Curva: {curve:.2f} | dist curva: {dist_curve:5.0f} m | frenado: {brake_dist:5.0f} m | zona: {brake_zone}", 22, 170)
        self._draw_text("ESP/P pausa | S guardar | ESC/Q salir | V render | T sensores | TAB mapa | +/- zoom | [/ ] render", 22, 201, (190, 190, 195))

        if self.last_save_message and (time.time() - self.last_save_time) < 6.0:
            self._draw_text(self.last_save_message, 22, 225, (120, 255, 150))

        if paused or self.paused:
            text = self.big_font.render("PAUSADO - modelo guardado. ESP/P para continuar", True, (255, 230, 80))
            self.screen.blit(text, (WINDOW_W // 2 - text.get_width() // 2, 30))


def lr_schedule(progress_remaining: float) -> float:
    return 2.5e-4 * max(float(progress_remaining), 0.1)


def load_or_create_model(env):
    Path("models").mkdir(exist_ok=True)

    # V8 cambió el espacio de observación. Solo reanuda modelos V8 para evitar
    # cargar políticas V5/V6/V7 con entradas incompatibles.
    candidates = [LATEST_PATH + ".zip"]
    for path in candidates:
        if os.path.exists(path):
            try:
                print(f"Reanudando desde: {path}")
                model = PPO.load(path, env=env, device=DEVICE, tensorboard_log=str(RUNS_DIR))
                model.ent_coef = 0.050
                model.vf_coef = 0.8
                model.max_grad_norm = 0.4
                return model
            except ValueError as exc:
                print(f"Modelo incompatible con V8, se entrenará desde cero: {path}")
                print(f"Detalle: {exc}")

    print("No encontré modelo V8 compatible; creando modelo nuevo.")
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=lr_schedule,
        n_steps=1024,
        batch_size=512,
        gamma=0.995,
        gae_lambda=0.95,
        ent_coef=0.050,
        device=DEVICE,
        tensorboard_log=str(RUNS_DIR),
    )


def main():
    torch.set_num_threads(1)
    env = DummyVecEnv([make_env(0)])
    model = load_or_create_model(env)
    callback = LiveTrainingCallback()

    print(f"Entrenamiento infinito en vivo iniciado. DEVICE={DEVICE}")
    print("Controles: ESP/P pausa, S guardar, ESC/Q guardar y salir, V render on/off.")

    try:
        while not callback.stop_requested:
            model.learn(
                total_timesteps=CHUNK_STEPS,
                reset_num_timesteps=False,
                callback=callback,
                tb_log_name="lemans_v8_live_survival_drag",
            )
            model.save(LATEST_PATH)
            print(f"Bloque terminado. Guardado: {LATEST_PATH}.zip | steps={model.num_timesteps}")
    except KeyboardInterrupt:
        print("\nCtrl+C detectado. Guardando antes de salir...")
        model.save(LATEST_PATH)
        model.save(MANUAL_PATH)
    finally:
        model.save(LATEST_PATH)
        print(f"Modelo final guardado en: {LATEST_PATH}.zip")
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
