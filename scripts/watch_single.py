import os
from collections import deque

import numpy as np
import pygame
from stable_baselines3 import PPO

from lemans_rl.envs.lemans_env import LeMansF1Env
from lemans_rl.envs.constants import SENSOR_ANGLES_DEG, SENSOR_RANGE_M, WATCH_ANTICIPATION_DISTANCES_M


WINDOW_W = 1280
WINDOW_H = 820
START_ZOOM = 4.0
CAMERA_LERP = 0.18
TRAIL_POINTS = 900
FPS = 60


def load_best_model():
    """
    Carga el mejor modelo disponible.
    Mantengo compatibilidad con los nombres viejos v8 porque tu entrenamiento V9
    todavía está guardando con esos nombres.
    """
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

    raise FileNotFoundError(
        "No encontré modelo entrenado en la carpeta models/. "
        "Revisa que exista ppo_lemans_v8_survival_drag_best.zip o latest.zip."
    )


def action_to_int(action):
    return int(np.asarray(action).item())


def draw_text(surface, font, text, x, y, color=(235, 235, 235)):
    surface.blit(font.render(str(text), True, color), (x, y))


def main():
    env = LeMansF1Env(render_mode=None, terminate_on_lap=False)
    model = load_best_model()

    obs, info = env.reset()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Le Mans RL V10.6 - Open Curve Speed + Continuous Laps")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 18)
    big_font = pygame.font.SysFont("consolas", 28, bold=True)

    camera = np.array(env.car.pos, dtype=np.float64)
    zoom = START_ZOOM
    paused = False
    show_sensors = True
    show_overview = False
    trajectory = deque(maxlen=TRAIL_POINTS)

    episode_reward = 0.0
    episode = 1
    last_reward = 0.0
    done_timer = 0
    episode_done = False
    last_done_reason = ""
    lap_flash_timer = 0

    def to_screen(p):
        p = np.asarray(p, dtype=np.float64)
        if show_overview:
            pts = env.track.points
            min_xy = pts.min(axis=0)
            max_xy = pts.max(axis=0)
            size = np.maximum(max_xy - min_xy, 1.0)
            margin = 60
            scale = min((WINDOW_W - margin * 2) / size[0], (WINDOW_H - margin * 2) / size[1])
            x = (p[0] - min_xy[0]) * scale + margin
            y = (p[1] - min_xy[1]) * scale + margin
            return int(x), int(y)

        x = (p[0] - camera[0]) * zoom + WINDOW_W / 2
        y = (p[1] - camera[1]) * zoom + WINDOW_H / 2
        return int(x), int(y)

    def draw_track():
        polygons = env.track.road_polygons[::2] if show_overview else env.track.road_polygons

        for poly in polygons:
            pts = [to_screen(p) for p in poly]
            if not show_overview and all(
                (x < -100 or x > WINDOW_W + 100 or y < -100 or y > WINDOW_H + 100)
                for x, y in pts
            ):
                continue
            pygame.draw.polygon(screen, (58, 58, 64), pts)

        pts = [to_screen(p) for p in env.track.points]
        pygame.draw.lines(screen, (225, 225, 225), True, pts, 2 if not show_overview else 1)
        pygame.draw.circle(screen, (0, 235, 60), to_screen(env.track.start_pos), 7)

    def draw_car():
        pts = [to_screen(p) for p in env.car.polygon()]
        color = (245, 45, 45) if not episode_done else (120, 120, 120)
        pygame.draw.polygon(screen, color, pts)
        pygame.draw.polygon(screen, (255, 255, 255), pts, 2)

        pos = env.car.pos
        nose = pos + np.array([np.cos(env.car.angle), np.sin(env.car.angle)]) * 10.0
        pygame.draw.line(screen, (255, 240, 0), to_screen(pos), to_screen(nose), 3)

    def draw_anticipation():
        if show_overview:
            return

        for dist in WATCH_ANTICIPATION_DISTANCES_M:
            p = env.track.point_at_progress_m(env.race_progress_m + dist)
            pygame.draw.circle(screen, (60, 150, 255), to_screen(p), 5, 1)

    def draw_sensors():
        if not show_sensors or show_overview:
            return

        pos = env.car.pos
        for deg in SENSOR_ANGLES_DEG:
            angle = env.car.angle + np.deg2rad(deg)
            d = env.track.ray_distance_to_wall_local(
                pos,
                angle,
                center_progress_m=env.race_progress_m,
            )
            end = pos + np.array([np.cos(angle), np.sin(angle)]) * d
            color = (0, 230, 120) if d > SENSOR_RANGE_M * 0.45 else (255, 180, 0)
            pygame.draw.line(screen, color, to_screen(pos), to_screen(end), 1)

    def draw_hud():
        speed_kmh = env.car.v * 3.6
        progress_pct = (env.lap_distance_m / env.track.length_m) * 100.0
        progress_m = env.race_progress_m
        target_kmh = info.get("target_speed_mps", 0.0) * 3.6
        laps = getattr(env, "laps_completed", 0)

        pygame.draw.rect(screen, (10, 10, 14), (10, 10, 910, 325), border_radius=8)
        pygame.draw.rect(screen, (80, 80, 90), (10, 10, 910, 325), 1, border_radius=8)

        draw_text(screen, big_font, "Le Mans RL V10.6 - Open Curve Speed", 22, 18, (80, 200, 255))
        draw_text(screen, font, f"Episodio: {episode}", 22, 55)
        draw_text(screen, font, f"Velocidad: {speed_kmh:6.1f} km/h", 22, 78)
        draw_text(screen, font, f"Vel. objetivo: {target_kmh:6.1f} km/h", 22, 101)
        draw_text(screen, font, f"Reward Total: {episode_reward:8.1f}", 292, 78)
        draw_text(screen, font, f"Último reward: {last_reward:8.3f}", 292, 101)
        draw_text(screen, font, f"Progreso vuelta: {progress_pct:6.2f}%", 22, 124)
        draw_text(screen, font, f"Progreso total: {progress_m:8.1f} m", 22, 147)
        draw_text(screen, font, f"Vueltas: {laps}", 292, 124)
        draw_text(screen, font, f"Lateral Acc: {env.car.lateral_acc:.1f} m/s²", 292, 147)
        draw_text(screen, font, f"Slip: {env.car.slip:.2f}", 292, 170)
        draw_text(screen, font, f"Inputs: {len(obs)} dims", 22, 170, (150, 150, 150))

        shielded = bool(info.get("action_shielded", False))
        shield_reason = info.get("shield_reason", "none")
        overspeed_kmh = info.get("shield_overspeed_mps", 0.0) * 3.6
        wall_danger = info.get("wall_danger", info.get("shield_wall_danger", 0.0))
        effective_action = info.get("effective_action", "-")
        raw_action = info.get("raw_action", "-")
        shield_color = (255, 190, 80) if shielded else (150, 220, 150)
        raw_target_kmh = info.get("raw_target_speed_mps", info.get("shield_raw_target_speed_mps", 0.0)) * 3.6
        raw_wall_danger = info.get("raw_wall_danger", info.get("shield_raw_wall_danger", wall_danger))
        open_unlock = bool(info.get("open_curve_unlock", info.get("shield_open_curve_unlock", False)))
        open_relief = info.get("open_curve_relief", info.get("shield_open_curve_relief", 0.0))
        unlock_color = (80, 220, 255) if open_unlock else (150, 150, 150)

        draw_text(screen, font, f"Shield: {'ON' if shielded else 'off'} | {shield_reason}", 22, 193, shield_color)
        draw_text(screen, font, f"Overspeed: {overspeed_kmh:6.1f} km/h | wall: {wall_danger:.2f} raw:{raw_wall_danger:.2f}", 292, 193, shield_color)
        draw_text(screen, font, f"Action raw->eff: {raw_action}->{effective_action}", 22, 216, shield_color)
        draw_text(screen, font, f"Raw target: {raw_target_kmh:6.1f} km/h | OpenCurve: {'ON' if open_unlock else 'off'} relief={open_relief:.2f}", 292, 216, unlock_color)

        mode = "OVERVIEW" if show_overview else "FOLLOW"
        draw_text(screen, font, f"Vista: {mode} | vueltas continuas | TAB cambia | SPACE pausa | S sensores | R reinicia", 22, 246, (190, 190, 190))

        if lap_flash_timer > 0:
            draw_text(screen, big_font, "VUELTA COMPLETADA - CONTINUA", 420, 55, (120, 255, 140))

        if episode_done:
            draw_text(screen, big_font, f"EPISODIO TERMINADO: {last_done_reason}", 22, 286, (255, 120, 80))

    running = True
    while running:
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
                elif event.key == pygame.K_r:
                    obs, info = env.reset()
                    episode_reward = 0.0
                    last_reward = 0.0
                    trajectory.clear()
                    episode_done = False
                    done_timer = 0
                    last_done_reason = ""
                    lap_flash_timer = 0

        if not paused and not episode_done:
            # deterministic=True muestra el rendimiento real de la política aprendida.
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action_to_int(action))

            last_reward = float(reward)
            episode_reward += float(reward)
            trajectory.append(env.car.pos.copy())

            if info.get("completed_lap", False):
                lap_flash_timer = 90

            target = env.car.pos
            camera = (1.0 - CAMERA_LERP) * camera + CAMERA_LERP * target

            if terminated or truncated:
                episode_done = True
                last_done_reason = info.get("terminated_reason", "truncated" if truncated else "done")

        if episode_done:
            done_timer += 1
            if done_timer > 60:
                obs, info = env.reset()
                episode_reward = 0.0
                last_reward = 0.0
                trajectory.clear()
                episode_done = False
                done_timer = 0
                episode += 1
                last_done_reason = ""

        if lap_flash_timer > 0:
            lap_flash_timer -= 1

        screen.fill((15, 15, 20))
        draw_track()

        if len(trajectory) > 2:
            pygame.draw.lines(screen, (60, 150, 255), False, [to_screen(p) for p in trajectory], 2)

        draw_anticipation()
        draw_sensors()
        draw_car()
        draw_hud()

        pygame.display.flip()
        clock.tick(FPS)

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
