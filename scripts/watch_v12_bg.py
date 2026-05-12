import os
import json
from collections import deque
from typing import Tuple

import numpy as np
import pygame
from stable_baselines3 import PPO

from lemans_rl.envs.lemans_env import LeMansF1Env
from lemans_rl.envs import constants as C

SENSOR_ANGLES_DEG = getattr(C, "SENSOR_ANGLES_DEG", [-60, -35, -18, 0, 18, 35, 60])
SENSOR_RANGE_M = float(getattr(C, "SENSOR_RANGE_M", 140.0))
WATCH_ANTICIPATION_DISTANCES_M = tuple(getattr(C, "WATCH_ANTICIPATION_DISTANCES_M", (45.0, 90.0, 135.0)))
CAR_SPRITE_PATH = "assets/f1_car_top.png"
CAR_SPRITE_LENGTH_PX = 64
CAR_SPRITE_WIDTH_PX = 32
WINDOW_W = 1280
WINDOW_H = 820
START_ZOOM = 2.8
CAMERA_LERP = 0.18
TRAIL_POINTS = 500
FPS = 60

TRACK_BG_PATH = os.path.join("assets", "tracks", "lemans_f1_bg.png")
BG_CALIBRATION_PATH = os.path.join("assets", "tracks", "lemans_f1_bg_exact_calibration.json")

# Rendimiento: el fondo en FOLLOW se dibuja con un crop pequeño del PNG,
# no escalando una imagen gigante en cada frame.
USE_IMAGE_BACKGROUND_DEFAULT = True
SHOW_OVERLAY_DEFAULT = 0  # 0=off, 1=centerline only, 2=road polygons full
SHOW_SENSORS_DEFAULT = False
# V12.7: cachea el fondo en modo FOLLOW para no reescalar la imagen gigante cada frame.
# Sube este número para más FPS; bájalo si notas que el fondo se ve con retraso.
BG_REFRESH_FRAMES_DEFAULT = int(os.environ.get("LEMANS_BG_REFRESH_FRAMES", "30"))


def load_best_model():
    candidates = [
        "models/ppo_lemans_v10_6_open_curve_best.zip",
        "models/ppo_lemans_v10_6_open_curve_latest.zip",
        "models/ppo_lemans_v10_3_wall_shield_best.zip",
        "models/ppo_lemans_v10_2_wall_soft_latest.zip",
        "models/ppo_lemans_v10_2_stable_10_8M.zip",
        "models/ppo_lemans_v9_2_8M_best.zip",
        "models/ppo_lemans_v9_2_8M_latest.zip",
        "models/ppo_lemans_v9_first_good_1120m.zip",
        "models/ppo_lemans_v8_survival_drag_best.zip",
        "models/ppo_lemans_v8_survival_drag_latest.zip",
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"Modelo cargado: {path}")
            return PPO.load(path, device="cpu")
    raise FileNotFoundError("No encontré modelo entrenado en la carpeta models/.")


def action_to_int(action):
    return int(np.asarray(action).item())


def draw_text(surface, font, text, x, y, color=(235, 235, 235)):
    surface.blit(font.render(str(text), True, color), (x, y))


class ExactImageMapper:
    """Mapea mundo <-> imagen usando el transform exacto expuesto por track.py V12.5.

    Esto elimina el problema viejo de BG_TRACK_RECT: antes alineábamos por caja
    envolvente, lo cual hacía que unas curvas cayeran bien y otras no. Ahora la
    geometría conserva su coordenada original de imagen y el visor usa esa misma
    conversión.
    """

    def __init__(self, track, bg_surface: pygame.Surface):
        self.track = track
        self.bg_surface = bg_surface
        self.bg_w = int(bg_surface.get_width())
        self.bg_h = int(bg_surface.get_height())
        self.bg_rect = pygame.Rect(0, 0, self.bg_w, self.bg_h)

        # Calibración fina opcional, por si quieres mover/escala global unos px.
        self.offset = np.array([0.0, 0.0], dtype=np.float64)
        self.scale = 1.0
        self.center_px = np.array([self.bg_w / 2.0, self.bg_h / 2.0], dtype=np.float64)
        self.load_calibration()
        self._follow_cache = None
        self._follow_cache_frame = 999999
        self._follow_cache_camera = None
        self._follow_cache_zoom = None
        self._follow_cache_offset = self.offset.copy()
        self._follow_cache_scale = self.scale

        if not hasattr(track, "world_to_source_px") or not hasattr(track, "source_px_per_m"):
            raise RuntimeError(
                "Tu lemans_rl/envs/track.py no es V12.5. Reemplázalo por track_v12_4_image_exact.py"
            )

    def load_calibration(self):
        if not os.path.exists(BG_CALIBRATION_PATH):
            return
        try:
            with open(BG_CALIBRATION_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.offset = np.array([float(data.get("offset_x", 0.0)), float(data.get("offset_y", 0.0))])
            self.scale = float(data.get("scale", 1.0))
            print(f"Calibración exacta cargada: {BG_CALIBRATION_PATH}")
        except Exception as exc:
            print(f"No pude cargar calibración exacta: {exc}")

    def save_calibration(self):
        os.makedirs(os.path.dirname(BG_CALIBRATION_PATH), exist_ok=True)
        data = {"offset_x": float(self.offset[0]), "offset_y": float(self.offset[1]), "scale": float(self.scale)}
        with open(BG_CALIBRATION_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"Calibración exacta guardada: {BG_CALIBRATION_PATH} -> {data}")

    def invalidate_cache(self):
        self._follow_cache = None
        self._follow_cache_frame = 999999

    def reset_calibration(self):
        self.offset[:] = 0.0
        self.scale = 1.0
        self.invalidate_cache()

    def move(self, dx, dy):
        self.offset += np.array([dx, dy], dtype=np.float64)
        self.invalidate_cache()

    def zoom_calibration(self, factor):
        self.scale = float(np.clip(self.scale * factor, 0.85, 1.15))
        self.invalidate_cache()

    def world_to_bg(self, p):
        src = np.asarray(self.track.world_to_source_px(p), dtype=np.float64)
        # escala alrededor del centro de la imagen + offset fino
        src = self.center_px + (src - self.center_px) * self.scale + self.offset
        return src

    def bg_to_overview_screen(self, bg_p):
        bg_p = np.asarray(bg_p, dtype=np.float64)
        return np.array([bg_p[0] * WINDOW_W / self.bg_w, bg_p[1] * WINDOW_H / self.bg_h], dtype=np.float64)

    def world_to_overview_screen(self, p):
        return self.bg_to_overview_screen(self.world_to_bg(p))

    @property
    def source_px_per_m(self):
        return float(self.track.source_px_per_m) * self.scale

    def draw_overview(self, screen, bg_overview):
        screen.blit(bg_overview, (0, 0))

    def draw_follow_fast(self, screen, camera, zoom, refresh_frames=BG_REFRESH_FRAMES_DEFAULT):
        """Dibuja el fondo en FOLLOW usando cache.

        V12.7: el coste alto era reescalar el PNG grande en cada frame.
        Ahora solo se recalcula cada N frames, cuando cambia el zoom, o cuando la
        cámara se mueve demasiado. Eso sacrifica un poquito de exactitud visual,
        pero sube mucho los FPS.
        """
        cam = np.asarray(camera, dtype=np.float64)
        zoom = float(np.clip(zoom, 0.35, 18.0))
        refresh_frames = max(1, int(refresh_frames))

        camera_changed = True
        if self._follow_cache_camera is not None:
            # Umbral en metros: cuanto más zoom, menos permitimos que se mueva el cache.
            move_threshold_m = max(0.35, 8.0 / max(zoom, 0.5))
            camera_changed = float(np.linalg.norm(cam - self._follow_cache_camera)) > move_threshold_m

        zoom_changed = self._follow_cache_zoom is None or abs(float(self._follow_cache_zoom) - zoom) > 1e-6
        calib_changed = (
            self._follow_cache_offset is None
            or float(np.linalg.norm(self.offset - self._follow_cache_offset)) > 1e-6
            or abs(float(self.scale) - float(self._follow_cache_scale)) > 1e-6
        )

        if (
            self._follow_cache is not None
            and self._follow_cache_frame < refresh_frames
            and not camera_changed
            and not zoom_changed
            and not calib_changed
        ):
            screen.blit(self._follow_cache, (0, 0))
            self._follow_cache_frame += 1
            return

        bg_cam = self.world_to_bg(cam)
        px_per_m = max(self.source_px_per_m, 1e-9)

        crop_w = max(8.0, WINDOW_W * px_per_m / max(zoom, 1e-6))
        crop_h = max(8.0, WINDOW_H * px_per_m / max(zoom, 1e-6))
        src_left = bg_cam[0] - crop_w / 2.0
        src_top = bg_cam[1] - crop_h / 2.0

        src_rect = pygame.Rect(
            int(round(src_left)),
            int(round(src_top)),
            max(1, int(round(crop_w))),
            max(1, int(round(crop_h))),
        )
        clipped = src_rect.clip(self.bg_rect)
        screen.fill((42, 62, 30))
        if clipped.width <= 0 or clipped.height <= 0:
            self._follow_cache = screen.copy()
            self._follow_cache_frame = 0
            self._follow_cache_camera = cam.copy()
            self._follow_cache_zoom = zoom
            self._follow_cache_offset = self.offset.copy()
            self._follow_cache_scale = self.scale
            return

        scale_x = WINDOW_W / max(src_rect.width, 1)
        scale_y = WINDOW_H / max(src_rect.height, 1)
        dest = pygame.Rect(
            int(round((clipped.left - src_rect.left) * scale_x)),
            int(round((clipped.top - src_rect.top) * scale_y)),
            max(1, int(round(clipped.width * scale_x))),
            max(1, int(round(clipped.height * scale_y))),
        )
        sub = self.bg_surface.subsurface(clipped)
        scaled = pygame.transform.scale(sub, (dest.width, dest.height))
        screen.blit(scaled, dest)

        self._follow_cache = screen.copy()
        self._follow_cache_frame = 0
        self._follow_cache_camera = cam.copy()
        self._follow_cache_zoom = zoom
        self._follow_cache_offset = self.offset.copy()
        self._follow_cache_scale = self.scale


def main():
    env = LeMansF1Env(render_mode=None, terminate_on_lap=False)
    model = load_best_model()
    obs, info = env.reset()

    pygame.init()
    flags = pygame.HWSURFACE | pygame.DOUBLEBUF
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H), flags)
    pygame.display.set_caption("Le Mans RL V12.7 - Fast geometry + cached background")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)
    big_font = pygame.font.SysFont("consolas", 27, bold=True)
    car_sprite = None
    if os.path.exists(CAR_SPRITE_PATH):
        try:
            car_sprite = pygame.image.load(CAR_SPRITE_PATH).convert_alpha()
            car_sprite = pygame.transform.smoothscale(
                car_sprite,
                (CAR_SPRITE_LENGTH_PX, CAR_SPRITE_WIDTH_PX),
            )
            print(f"Sprite de F1 cargado: {CAR_SPRITE_PATH}")
        except Exception as exc:
            print(f"No pude cargar sprite de F1: {exc}")
    else:
        print(f"No encontré sprite de F1: {CAR_SPRITE_PATH}")
    
    bg_surface = None
    bg_overview = None
    bg_mapper = None
    if os.path.exists(TRACK_BG_PATH):
        bg_surface = pygame.image.load(TRACK_BG_PATH).convert()
        bg_overview = pygame.transform.scale(bg_surface, (WINDOW_W, WINDOW_H))
        bg_mapper = ExactImageMapper(env.track, bg_surface)
        print(f"Fondo cargado: {TRACK_BG_PATH} ({bg_surface.get_width()}x{bg_surface.get_height()})")
    else:
        print(f"No encontré fondo: {TRACK_BG_PATH}. Usaré vectorial.")

    camera = np.array(env.car.pos, dtype=np.float64)
    zoom = START_ZOOM
    paused = False
    show_sensors = SHOW_SENSORS_DEFAULT
    show_overview = False
    use_image_background = USE_IMAGE_BACKGROUND_DEFAULT and bg_mapper is not None
    overlay_mode = SHOW_OVERLAY_DEFAULT
    bg_refresh_frames = BG_REFRESH_FRAMES_DEFAULT
    trajectory = deque(maxlen=TRAIL_POINTS)

    episode_reward = 0.0
    episode = 1
    last_reward = 0.0
    last_done_reason = ""
    last_reset_reason = ""
    lap_flash_timer = 0

    def to_screen(p):
        p = np.asarray(p, dtype=np.float64)
        if use_image_background and bg_mapper is not None and show_overview:
            sp = bg_mapper.world_to_overview_screen(p)
            return int(sp[0]), int(sp[1])
        x = (p[0] - camera[0]) * zoom + WINDOW_W / 2
        y = (p[1] - camera[1]) * zoom + WINDOW_H / 2
        return int(x), int(y)

    def draw_vector_overlay():
        if overlay_mode <= 0:
            return
        # Overlay rápido: solo línea central + bordes aproximados si overlay_mode=1.
        pts = [to_screen(p) for p in env.track.points]
        if overlay_mode >= 2:
            # Full road polygon debug, más pesado. Úsalo solo para calibrar.
            overlay = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
            for poly in env.track.road_polygons[::2 if show_overview else 1]:
                sp = [to_screen(p) for p in poly]
                if not show_overview and all((x < -100 or x > WINDOW_W + 100 or y < -100 or y > WINDOW_H + 100) for x, y in sp):
                    continue
                pygame.draw.polygon(overlay, (255, 255, 255, 35), sp)
            screen.blit(overlay, (0, 0))
        pygame.draw.lines(screen, (30, 220, 255), True, pts, 2)
        pygame.draw.circle(screen, (0, 235, 60), to_screen(env.track.start_pos), 7)

    def draw_background_or_track():
        if use_image_background and bg_mapper is not None and bg_surface is not None:
            if show_overview:
                bg_mapper.draw_overview(screen, bg_overview)
            else:
                bg_mapper.draw_follow_fast(screen, camera, zoom, refresh_frames=bg_refresh_frames)
            draw_vector_overlay()
            return

        screen.fill((15, 15, 20))
        for poly in env.track.road_polygons:
            sp = [to_screen(p) for p in poly]
            if not show_overview and all((x < -100 or x > WINDOW_W + 100 or y < -100 or y > WINDOW_H + 100) for x, y in sp):
                continue
            pygame.draw.polygon(screen, (58, 58, 64), sp)
        pts = [to_screen(p) for p in env.track.points]
        pygame.draw.lines(screen, (225, 225, 225), True, pts, 2)

    def draw_car():
     if car_sprite is not None:
        angle_deg = -np.degrees(env.car.angle)

        sprite = pygame.transform.rotozoom(
            car_sprite,
            angle_deg,
            max(0.35, zoom / START_ZOOM),
        )

        rect = sprite.get_rect(center=to_screen(env.car.pos))
        screen.blit(sprite, rect)
        return

    pts = [to_screen(p) for p in env.car.polygon()]
    pygame.draw.polygon(screen, (245, 45, 45), pts)
    pygame.draw.polygon(screen, (255, 255, 255), pts, 2)
    pos = env.car.pos
    nose = pos + np.array([np.cos(env.car.angle), np.sin(env.car.angle)]) * 10.0
    pygame.draw.line(screen, (255, 240, 0), to_screen(pos), to_screen(nose), 3)

    def draw_sensors():
        if not show_sensors:
            return
        pos = env.car.pos
        for deg in SENSOR_ANGLES_DEG:
            angle = env.car.angle + np.deg2rad(deg)
            d = env.track.ray_distance_to_wall_local(pos, angle, center_progress_m=env.race_progress_m)
            end = pos + np.array([np.cos(angle), np.sin(angle)]) * d
            color = (0, 230, 120) if d > SENSOR_RANGE_M * 0.45 else (255, 180, 0)
            pygame.draw.line(screen, color, to_screen(pos), to_screen(end), 1)

    def draw_anticipation():
        if show_overview:
            return
        for dist in WATCH_ANTICIPATION_DISTANCES_M:
            p = env.track.point_at_progress_m(env.race_progress_m + dist)
            pygame.draw.circle(screen, (60, 150, 255), to_screen(p), 4, 1)

    def draw_hud(fps_value):
        speed_kmh = env.car.v * 3.6
        progress_pct = (env.lap_distance_m / env.track.length_m) * 100.0
        target_kmh = float(info.get("target_speed_mps", 0.0)) * 3.6
        wall_danger = info.get("wall_danger", 0.0)
        shield_active = info.get("action_shield_active", False)
        shield_reason = info.get("action_shield_reason", "none")

        pygame.draw.rect(screen, (10, 10, 14), (8, 8, 1010, 220), border_radius=8)
        pygame.draw.rect(screen, (80, 80, 90), (8, 8, 1010, 220), 1, border_radius=8)
        draw_text(screen, big_font, "Le Mans RL V12.9 - No Fake Reset + Fast BG", 20, 18, (80, 200, 255))
        draw_text(screen, font, f"Episodio: {episode}     FPS: {fps_value:5.1f}", 20, 55)
        draw_text(screen, font, f"Velocidad: {speed_kmh:6.1f} km/h     Vel. objetivo: {target_kmh:6.1f} km/h", 20, 78)
        draw_text(screen, font, f"Reward Total: {episode_reward:8.1f}   Ultimo reward: {last_reward:7.3f}", 20, 101)
        draw_text(screen, font, f"Progreso vuelta: {progress_pct:6.2f}%   Vueltas: {getattr(env, 'completed_laps', 0)}", 20, 124)
        draw_text(screen, font, f"Shield: {'ON' if shield_active else 'off'} | {shield_reason} | Wall danger: {wall_danger:.2f}", 20, 147, (150, 255, 150) if shield_active else (180, 180, 180))
        warn = info.get("watch_warning_reason", "")
        draw_text(screen, font, f"Done: {last_done_reason or '-'} | Reset: {last_reset_reason or '-'} | Warn: {warn or '-'}", 20, 170, (255, 210, 120) if (last_done_reason or warn) else (160, 160, 160))
        draw_text(screen, font, f"Vista: {'OVERVIEW' if show_overview else 'FOLLOW'} | Fondo: {'ON' if use_image_background else 'off'} | Overlay: {overlay_mode} | Zoom: {zoom:.2f} | Cache: {bg_refresh_frames}f | Cal: off=({bg_mapper.offset[0]:.1f},{bg_mapper.offset[1]:.1f}) scale={bg_mapper.scale:.4f}" if bg_mapper else "", 20, 193, (210, 210, 210))

        if lap_flash_timer > 0:
            draw_text(screen, big_font, "VUELTA COMPLETADA - CONTINUA", WINDOW_W - 480, 24, (80, 255, 120))

    running = True
    nonlocal_vars = {"lap_flash_timer": 0}
    while running:
        shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEWHEEL:
                # Zoom con rueda del mouse. Arriba acerca, abajo aleja.
                zoom = float(np.clip(zoom * (1.12 ** event.y), 0.35, 18.0))
                if bg_mapper is not None:
                    bg_mapper.invalidate_cache()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_TAB:
                    show_overview = not show_overview
                elif event.key == pygame.K_b:
                    use_image_background = not use_image_background and bg_mapper is not None
                elif event.key == pygame.K_o:
                    overlay_mode = (overlay_mode + 1) % 3
                elif event.key == pygame.K_s:
                    show_sensors = not show_sensors
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS, pygame.K_PAGEUP):
                    zoom = float(np.clip(zoom * 1.18, 0.35, 18.0))
                    if bg_mapper is not None:
                        bg_mapper.invalidate_cache()
                elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE, pygame.K_KP_MINUS, pygame.K_PAGEDOWN):
                    zoom = float(np.clip(zoom / 1.18, 0.35, 18.0))
                    if bg_mapper is not None:
                        bg_mapper.invalidate_cache()
                elif event.key == pygame.K_f:
                    # Cicla cache de fondo: 1 = más suave, 6/10 = mucho más FPS.
                    bg_refresh_frames = {1: 3, 3: 6, 6: 10, 10: 1}.get(bg_refresh_frames, 6)
                    if bg_mapper is not None:
                        bg_mapper.invalidate_cache()
                elif event.key == pygame.K_r:
                    obs, info = env.reset()
                    episode_reward = 0.0
                    last_done_reason = "manual_reset"
                    last_reset_reason = "manual_reset"
                    trajectory.clear()
                    camera = np.array(env.car.pos, dtype=np.float64)
                    if bg_mapper is not None:
                        bg_mapper.invalidate_cache()
                elif bg_mapper is not None and event.key == pygame.K_F5:
                    bg_mapper.save_calibration()
                elif bg_mapper is not None and event.key == pygame.K_F9:
                    bg_mapper.reset_calibration()
                elif bg_mapper is not None and event.key == pygame.K_LEFTBRACKET:
                    bg_mapper.zoom_calibration(0.997 if not shift else 0.985)
                elif bg_mapper is not None and event.key == pygame.K_RIGHTBRACKET:
                    bg_mapper.zoom_calibration(1.003 if not shift else 1.015)

        # Calibración continua con flechas: mueve la imagen respecto a la física.
        if bg_mapper is not None:
            keys = pygame.key.get_pressed()
            step = 4.0 if shift else 1.0
            if keys[pygame.K_LEFT]:
                bg_mapper.move(-step, 0.0)
            if keys[pygame.K_RIGHT]:
                bg_mapper.move(step, 0.0)
            if keys[pygame.K_UP]:
                bg_mapper.move(0.0, -step)
            if keys[pygame.K_DOWN]:
                bg_mapper.move(0.0, step)

        # Zoom continuo: útil porque algunos teclados no mandan KEYDOWN para +/-.
        keys_now = pygame.key.get_pressed()
        if keys_now[pygame.K_KP_PLUS] or keys_now[pygame.K_PAGEUP]:
            zoom = float(np.clip(zoom * 1.025, 0.35, 18.0))
            if bg_mapper is not None:
                bg_mapper.invalidate_cache()
        if keys_now[pygame.K_KP_MINUS] or keys_now[pygame.K_PAGEDOWN]:
            zoom = float(np.clip(zoom / 1.025, 0.35, 18.0))
            if bg_mapper is not None:
                bg_mapper.invalidate_cache()

        if not paused:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action_to_int(action))
            last_reward = float(reward)
            episode_reward += float(reward)
            trajectory.append(env.car.pos.copy())
            camera = (1.0 - CAMERA_LERP) * camera + CAMERA_LERP * env.car.pos

            if info.get("lap_completed", False) or info.get("completed_lap", False):
                nonlocal_vars["lap_flash_timer"] = 80

            # En watch continuo solo reinicia por choque real o por max_steps.
            # Antes se reiniciaba también por stall_checkpoint/stall_tile y parecía
            # que el coche se teletransportaba aunque no hubiera chocado.
            reason = info.get("terminated_reason", "") or info.get("watch_warning_reason", "")
            if terminated or truncated:
                last_done_reason = reason or ("truncated" if truncated else "unknown")
                hard_reset = bool(truncated or info.get("crashed", False) or info.get("terminated_reason", "") == "wall_collision")
                if info.get("terminated_reason", "") in ("lap_completed", "completed_lap", "lap_complete"):
                    hard_reset = False
                if hard_reset:
                    last_reset_reason = last_done_reason
                    obs, info = env.reset()
                    episode += 1
                    episode_reward = 0.0
                    trajectory.clear()
                    camera = np.array(env.car.pos, dtype=np.float64)
                else:
                    # Ignora terminaciones suaves del visor: stall/tile/checkpoint/lap.
                    # El estado físico del coche sigue siendo válido y puede continuar.
                    last_reset_reason = "ignored_soft_done"

        if nonlocal_vars["lap_flash_timer"] > 0:
            nonlocal_vars["lap_flash_timer"] -= 1
        lap_flash_timer = nonlocal_vars["lap_flash_timer"]

        draw_background_or_track()
        if len(trajectory) > 2:
            pygame.draw.lines(screen, (60, 150, 255), False, [to_screen(p) for p in trajectory], 2)
        draw_anticipation()
        draw_sensors()
        draw_car()
        draw_hud(clock.get_fps())
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
