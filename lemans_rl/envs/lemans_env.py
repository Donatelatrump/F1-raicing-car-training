import math
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import os
from .track import LeMansTrack
from .car import Car
from .constants import (
    N_SENSORS,
    SENSOR_ANGLES_DEG,
    SENSOR_RANGE_M,
    DT,
    MAX_SPEED_MPS,
    REWARD_PROGRESS_SCALE,
    REWARD_TIME_PENALTY,
    REWARD_CENTER_PENALTY,
    REWARD_HEADING_PENALTY,
    REWARD_WALL_HIT,
    REWARD_LAP_COMPLETE,
    GRIP_LIMIT_MPS2,
    REWARD_CHECKPOINT,
    REWARD_STALL_PENALTY,
    REWARD_TILE_STALL_PENALTY,
    REWARD_OFF_TRACK,
    REWARD_SPEED,
    REWARD_STALL,
    MIN_PROGRESS_PER_STEP,
    NO_PROGRESS_PENALTY,
    CURVE_PROFILE_NEAR_MIN_M,
    CURVE_PROFILE_NEAR_MAX_M,
    CURVE_PROFILE_SPEED_GAIN,
    CURVE_PROFILE_MID_MULT,
    CURVE_PROFILE_RAW_LOOKAHEAD_M,
    WALL_FRONT_DANGER_START_M,
    WALL_FRONT_CRITICAL_M,
    WALL_EDGE_DANGER_RATIO,
    WALL_EDGE_CRITICAL_RATIO,
    WALL_TARGET_SPEED_MIN_MPS,
    WALL_TARGET_SPEED_REDUCTION,
    WALL_DANGER_PENALTY,
    WALL_CRITICAL_PENALTY,
    WALL_SPEED_PENALTY,
    WALL_THROTTLE_PENALTY,
    WALL_BRAKE_REWARD,
    WALL_STEER_PENALTY,
    SENSOR_DANGER_POWER,
    ACTION_SHIELD_ENABLED,
    ACTION_SHIELD_OVERSPEED_MPS,
    ACTION_SHIELD_HARD_OVERSPEED_MPS,
    ACTION_SHIELD_WALL_DANGER,
    ACTION_SHIELD_CURVE_AHEAD,
    ACTION_SHIELD_LOW_TARGET_SPEED_MPS,
    ACTION_SHIELD_EDGE_RATIO,
    ACTION_SHIELD_SIDE_MARGIN_M,
    ACTION_SHIELD_PENALTY,
    ACTION_SHIELD_THROTTLE_PENALTY,
    WALL_AWAY_STEER_REWARD,
    WALL_INTO_STEER_PENALTY,
    WALL_SIDE_IMBALANCE_START_M,
    OPEN_CURVE_UNLOCK_ENABLED,
    OPEN_CURVE_RAW_TARGET_MIN_MPS,
    OPEN_CURVE_FRONT_CLEAR_M,
    OPEN_CURVE_EDGE_RELIEF_RATIO,
    OPEN_CURVE_DANGER_RELIEF,
    OPEN_CURVE_MIN_TARGET_SPEED_MPS,
    OPEN_CURVE_SHIELD_DANGER_MULT,
    OPEN_CURVE_REWARD_SPEED_BOOST,
    OPEN_CURVE_THROTTLE_REWARD,
    OPEN_CURVE_BRAKE_PENALTY,
)


class LeMansF1Env(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, max_steps=100000, terminate_on_lap=True):
        super().__init__()
        self.render_mode = render_mode
        self.track = LeMansTrack()
        self.car = Car(*self.track.start_pos, self.track.start_angle)

        self.action_space = spaces.Discrete(9)

        # sensores + velocidad sensible en rango alto + error_angulo + progreso
        # + distancia_centro + curvatura_proxima + velocidad_objetivo
        # + error_velocidad + distancia_a_curva + zona_de_frenado
        # + aceleración lateral firmada + perfil de curvatura futuro.
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(N_SENSORS + 13,), # V10.6: misma dimensión, open curve speed unlock
            dtype=np.float32,
        )
        

        self.max_steps = max_steps
        self.steps = 0

        # V5: avance secuencial tipo tile track.
        # El progreso no se calcula con closest global; se actualiza desde una
        # ventana local alrededor del progreso anterior.
        self.race_progress_m = 0.0
        self.episode_start_progress_m = 0.0
        self.lap_distance_m = 0.0
        self.progress_search_window_m = 520.0
        self.last_progress = 0.0
        self._last_speed_plan = None

        self.num_checkpoints = 64
        self.next_checkpoint_idx = 1
        self.steps_since_checkpoint = 0
        self.steps_since_tile = 0
        self.last_checkpoint_step = 0
        self.stall_limit_steps = 900
        self.completed_lap = False
        self.last_tile_idx = 0

        self.window = None
        self.clock = None
        self.px_per_m = 0.12

        # Por defecto, entrenamiento termina el episodio al completar vuelta.
        # En el visor se puede poner terminate_on_lap=False para correr vueltas continuas.
        self.terminate_on_lap = bool(terminate_on_lap)
        self.laps_completed = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        # V12.10: salida fija en la línea de meta/salida.
        # Antes aparecía en un punto aleatorio de la pista, lo cual servía para
        # entrenamiento, pero en watch daba la sensación de teletransporte.
        #
        # Por defecto SIEMPRE empieza en track.start_progress_m = 0.0.
        # Si algún día quieres volver al spawn aleatorio para entrenamiento:
        #   PowerShell: $env:LEMANS_RANDOM_START="1"
        # También puedes forzar un punto concreto con:
        #   $env:LEMANS_START_PROGRESS_M="1234"
        random_start = bool(options.get("random_start", False)) or os.getenv("LEMANS_RANDOM_START", "0") == "1"
        fixed_progress_env = os.getenv("LEMANS_START_PROGRESS_M", "").strip()

        if random_start:
            start_progress_m = float(self.np_random.uniform(0.0, self.track.length_m))
        elif fixed_progress_env:
            try:
                start_progress_m = float(fixed_progress_env) % float(self.track.length_m)
            except ValueError:
                start_progress_m = float(getattr(self.track, "start_progress_m", 0.0))
        else:
            start_progress_m = float(getattr(self.track, "start_progress_m", 0.0))

        start_pos = self.track.point_at_progress_m(start_progress_m)
        start_angle = self.track.tangent_at_progress_m(start_progress_m)

        # Sin jitter por defecto: el coche nace exactamente en la línea de meta.
        # Para entrenamiento con variación puedes activar jitter con:
        #   $env:LEMANS_START_JITTER_M="0.25"
        try:
            jitter_m = float(os.getenv("LEMANS_START_JITTER_M", "0.0"))
        except ValueError:
            jitter_m = 0.0
        if jitter_m > 0.0:
            jitter = self.np_random.normal(0.0, jitter_m, size=2)
        else:
            jitter = np.zeros(2, dtype=np.float64)

        self.car.reset(
            start_pos[0] + jitter[0],
            start_pos[1] + jitter[1],
            start_angle,
        )

        self.steps = 0
        self.race_progress_m = start_progress_m
        self.episode_start_progress_m = start_progress_m
        self.lap_distance_m = 0.0
        self.last_progress = 0.0
        self.completed_lap = False
        self.laps_completed = 0

        self.next_checkpoint_idx = 1
        self.steps_since_checkpoint = 0
        self.steps_since_tile = 0
        self.last_checkpoint_step = 0
        self.last_tile_idx = self.track.tile_index_at_progress_m(self.race_progress_m)

        self._last_speed_plan = self.track.brake_plan_at_progress_m(
            self.race_progress_m,
            current_speed_mps=max(self.car.v, 0.0),
        )

        return self._obs(), {}

    def _local_track_state(self):
        return self.track.closest_window(
            self.car.pos,
            self.race_progress_m,
            window_m=self.progress_search_window_m,
        )

    def step(self, action):
        action = int(action)
        self.steps += 1
        self.steps_since_checkpoint += 1
        self.steps_since_tile += 1

        prev_progress_m = self.race_progress_m
        prev_wall_hits = self.car.wall_hits
        prev_tile_idx = self.last_tile_idx
        prev_speed = max(self.car.v, 0.0)

        raw_action = action
        action, action_shielded, shield_reason, shield_debug = self._safety_action_shield(action)

        self.car.step_physics(action, DT)
        hit_wall = self.car.collide_wall(self.track, progress_m=prev_progress_m)
        wall_collision = hit_wall or self.car.wall_hits > prev_wall_hits

        # Restricción crítica V8: una pared termina el episodio en este mismo
        # step y NO puede sumar progreso, tiles ni checkpoints. Esto evita que
        # el agente aprenda a compensar REWARD_WALL_HIT con progreso posterior
        # al rebote/respawn.
        if wall_collision:
            self.race_progress_m = prev_progress_m
            self.car.alive = False

            _, center_dist, _, tangent, seg_idx = self._local_track_state()
            heading_error_signed = math.atan2(
                math.sin(self.car.angle - tangent),
                math.cos(self.car.angle - tangent),
            )
            heading_error = abs(heading_error_signed)
            speed = max(self.car.v, 0.0)

            self._last_speed_plan = self.track.brake_plan_at_progress_m(
                self.race_progress_m,
                current_speed_mps=speed,
            )
            speed_plan = self._last_speed_plan
            current_tile_idx = self.track.tile_index_at_progress_m(self.race_progress_m)

            reward = REWARD_WALL_HIT
            reward -= REWARD_TIME_PENALTY
            reward -= min(center_dist, self.track.width_m) * REWARD_CENTER_PENALTY
            reward -= heading_error * REWARD_HEADING_PENALTY

            truncated = self.steps >= self.max_steps
            info = {
                "progress": self.lap_distance_m / self.track.length_m,
                "progress_m": 0.0,
                "race_progress_m": self.race_progress_m,
                "episode_start_progress_m": self.episode_start_progress_m,
                "lap_distance_m": self.lap_distance_m,
                "speed_mps": self.car.v,
                "target_speed_mps": speed_plan["target_speed_mps"],
                "speed_error_mps": speed - speed_plan["target_speed_mps"],
                "curve_ahead": speed_plan["curve_ahead"],
                "distance_to_curve_m": speed_plan["distance_to_curve_m"],
                "braking_distance_m": speed_plan["braking_distance_m"],
                "in_brake_zone": speed_plan["in_brake_zone"],
                "curve_speed_mps": speed_plan["curve_speed_mps"],
                "slip": self.car.slip,
                "lateral_acc": self.car.lateral_acc,
                "lateral_acc_signed": self.car.lateral_acc_signed,
                "wall_hits": self.car.wall_hits,
                "checkpoint": self.next_checkpoint_idx,
                "steps_since_checkpoint": self.steps_since_checkpoint,
                "steps_since_tile": self.steps_since_tile,
                "tile": current_tile_idx,
                "center_dist": center_dist,
                "heading_error": heading_error,
                "completed_lap": False,
                "laps_completed": self.laps_completed,
                "terminated_reason": "wall_collision",
                "crashed": True,
                "raw_action": raw_action,
                "effective_action": action,
                "action_shielded": action_shielded,
                "shield_reason": shield_reason,
                **shield_debug,
            }

            return self._obs(), float(reward), True, truncated, info

        # V5: progreso local secuencial con límite físico por step.
        max_step_m = max(8.0, abs(self.car.v) * DT * 4.0 + 2.0)
        new_progress_m, progress_m, center_dist, tangent, seg_idx = self.track.sequential_progress_delta(
            self.car.pos,
            previous_progress_m=prev_progress_m,
            window_m=self.progress_search_window_m,
            max_step_m=max_step_m,
        )
        self.race_progress_m = new_progress_m
        if progress_m > 0.0:
            self.lap_distance_m += progress_m
        progress = self.lap_distance_m / self.track.length_m
        self.last_progress = progress

        heading_error_signed = math.atan2(
            math.sin(self.car.angle - tangent),
            math.cos(self.car.angle - tangent),
        )
        heading_error = abs(heading_error_signed)

        speed = max(self.car.v, 0.0)
        self._last_speed_plan = self.track.brake_plan_at_progress_m(
            self.race_progress_m,
            current_speed_mps=speed,
        )
        speed_plan = self._last_speed_plan

        # V10.2: sensores de pared como capa de seguridad suave.
        # El plan de curva sigue existiendo, pero si los sensores frontales ven
        # pared cerca o el coche va pegado al borde, bajamos target_speed y
        # hacemos que el reward castigue acelerar hacia la pared.
        sensor_distances = self._wall_sensor_distances()
        raw_wall_danger, front_wall_dist_m, edge_ratio = self._wall_danger_from_values(
            sensor_distances,
            center_dist,
        )
        left_wall_dist_m, right_wall_dist_m, wall_side_bias = self._wall_side_distances(sensor_distances)

        raw_target_speed = float(speed_plan["target_speed_mps"])
        wall_danger, open_curve_unlock, open_curve_relief = self._open_curve_wall_relief(
            raw_wall_danger=raw_wall_danger,
            raw_target_speed=raw_target_speed,
            curve_ahead=float(speed_plan["curve_ahead"]),
            front_wall_dist_m=front_wall_dist_m,
            edge_ratio=edge_ratio,
        )
        target_speed = self._target_speed_with_wall_safety(
            raw_target_speed,
            wall_danger,
            open_curve_unlock=open_curve_unlock,
        )
        curve_ahead = max(float(speed_plan["curve_ahead"]), float(wall_danger) * 0.50)
        distance_to_curve_m = min(float(speed_plan["distance_to_curve_m"]), float(front_wall_dist_m))
        braking_distance_m = speed_plan["braking_distance_m"]
        in_brake_zone = bool(speed_plan["in_brake_zone"] or (wall_danger > 0.42 and not open_curve_unlock))
        speed_error = speed - target_speed

        is_braking = action in (2, 7, 8)
        is_throttle = action in (1, 5, 6)
        is_steering = action in (3, 4, 5, 6, 7, 8)

        reward = 0.0
        half_width = self.track.width_m / 2.0

        # V10.2) Zona de peligro de pared suavizada.
        # No debe destruir la recompensa por progreso; solo empuja a frenar/corregir
        # cuando el coche realmente se aproxima a la pared.
        if wall_danger > 0.0:
            speed_ratio_for_wall = float(np.clip(speed / MAX_SPEED_MPS, 0.0, 1.25))
            reward -= WALL_DANGER_PENALTY * (wall_danger ** 2)
            reward -= WALL_SPEED_PENALTY * wall_danger * (speed_ratio_for_wall ** 2)

            if is_throttle and speed > 6.0:
                reward -= WALL_THROTTLE_PENALTY * wall_danger
            if is_braking and speed > 8.0:
                reward += WALL_BRAKE_REWARD * wall_danger
            if is_steering and speed > 18.0 and wall_danger > 0.55:
                reward -= WALL_STEER_PENALTY * wall_danger
            if wall_danger > 0.82 and speed > target_speed + 3.0:
                reward -= WALL_CRITICAL_PENALTY * wall_danger

            # V10.3: si está pegado a un lado, no basta con frenar; debe dejar
            # de girar hacia la pared. left_wall_dist < right_wall_dist => pared
            # izquierda más cerca, por lo tanto conviene volante a la derecha.
            steer_dir = self._action_steer_dir(action)
            side_gap = abs(right_wall_dist_m - left_wall_dist_m)
            if side_gap > WALL_SIDE_IMBALANCE_START_M and wall_danger > 0.36 and speed > 7.0:
                desired_steer = 1 if left_wall_dist_m < right_wall_dist_m else -1
                if steer_dir == desired_steer:
                    reward += WALL_AWAY_STEER_REWARD * wall_danger
                elif steer_dir == -desired_steer:
                    reward -= WALL_INTO_STEER_PENALTY * wall_danger

        if action_shielded:
            reward -= ACTION_SHIELD_PENALTY
            if raw_action in (1, 5, 6):
                reward -= ACTION_SHIELD_THROTTLE_PENALTY

        # 1) Recompensa base por avanzar secuencialmente sobre los tiles.
        # Es la señal principal: si no avanza, no gana. V9 sube el peso para
        # evitar la política conservadora de solo sobrevivir sin recorrer pista.
        reward += progress_m * REWARD_PROGRESS_SCALE

        # 1.1) Premio pequeño por velocidad útil, solo si va orientado y centrado.
        # No debe reemplazar al progreso; solo empuja a no manejar con miedo.
        if progress_m >= MIN_PROGRESS_PER_STEP and heading_error < 0.55 and center_dist < half_width * 0.82:
            useful_speed_ratio = float(np.clip(speed / max(target_speed, 1e-6), 0.0, 1.0))
            reward += REWARD_SPEED * useful_speed_ratio

        # 1.2) Anti-vicio: si está vivo pero casi no avanza y va lento, castigo
        # por paso. Esto corta la estrategia de quedarse seguro/atorado.
        if progress_m < 0.01 and speed < 8.0:
            reward += REWARD_STALL
            reward += NO_PROGRESS_PENALTY

        # 2) Penalización de tiempo moderada.
        reward -= REWARD_TIME_PENALTY

        # 3) Centro y orientación. Castigo suave para no impedir exploración.
        reward -= center_dist * REWARD_CENTER_PENALTY
        reward -= heading_error * REWARD_HEADING_PENALTY

        # 4) Mantenerse dentro de la pista. V10.2 lo suaviza:
        # V10.1 empezó demasiado pronto y hundió el reward aunque el coche siguiera
        # recorriendo >2 km. Ahora solo castiga fuerte cuando está realmente al borde.
        if center_dist > half_width * 0.78:
            edge_over = center_dist - half_width * 0.78
            reward -= 0.10 + edge_over * 0.035
        if center_dist > half_width * 0.90:
            reward -= 0.18
        if center_dist > half_width * 0.96:
            reward += REWARD_OFF_TRACK

        # 5) V6: aceleración/F1 con frenado por distancia real.
        # El target no baja solo porque haya una curva lejos. Baja cuando la
        # curva entra a distancia de frenado. Así evitamos que frene a 0 en
        # plena recta cuando el objetivo debería seguir alto.
        speed_delta = speed - prev_speed
        straight_fast_zone = (
            target_speed > 68.0       # ~245 km/h o más: recta rápida
            and not in_brake_zone
            and heading_error < 0.52
            and center_dist < half_width * 0.80
        )

        if straight_fast_zone:
            speed_ratio = float(np.clip(speed / max(target_speed, 1e-6), 0.0, 1.12))

            # Premia ir rápido y acelerando, pero sin romper el entrenamiento.
            reward += 0.45 * speed_ratio

            if is_throttle and speed < target_speed * 0.98:
                reward += 0.28 + 0.20 * (1.0 - min(speed_ratio, 1.0))

            # Penaliza claramente frenar en recta cuando la curva NO está en
            # zona de frenado. Esto ataca el problema observado: frenar de 240
            # a 0 aunque la velocidad objetivo siga en 320 km/h.
            if is_braking and speed > 16.0:
                reward -= 0.55
            if is_braking and speed > 35.0:
                reward -= 0.65

            # Penaliza caídas fuertes de velocidad en recta rápida.
            if speed_delta < -0.28 and speed > 20.0:
                reward -= min(0.75, abs(speed_delta) * 0.32)

            # Si va demasiado lento en recta larga, castigo suave y continuo.
            if speed < target_speed * 0.55 and speed > 3.0:
                reward -= 0.16

        elif in_brake_zone:
            # Zona real de frenado: ahora sí conviene reducir velocidad.
            # Se premia frenar solo si va pasado respecto al objetivo planeado.
            if speed_error > 0:
                reward -= (speed_error ** 2) * 0.012
            if is_braking and speed > target_speed:
                reward += 0.45
            if speed > target_speed + 4.0:
                if is_braking:
                    reward += 0.60
                else:
                    reward -= 0.30

            # Si frena demasiado y queda lentísimo antes de llegar a la curva,
            # también se penaliza para evitar llegar a 0 km/h.
            if speed < max(7.0, target_speed * 0.55):
                reward -= 0.20
            else:
                reward += 0.08

        elif curve_ahead < 0.20 and heading_error < 0.55:
            # Rectas o curvas muy suaves.
            reward += min(speed, target_speed) * 0.006
            if is_throttle and speed < target_speed * 0.94:
                reward += 0.24
            if is_braking and speed < target_speed * 0.90 and speed > 12.0:
                reward -= 0.22
            if speed < 10.0:
                reward -= 0.08
        else:
            # Curva real: controlar exceso de velocidad y mantener objetivo.
            if speed_error > 4.0:
                reward -= (speed_error - 4.0) * (0.032 + curve_ahead * 0.060)
            else:
                reward += 0.10

            if is_braking and speed > target_speed + 3.0:
                reward += 0.35 + curve_ahead * 0.45
            if (not is_braking) and speed > target_speed + 13.0:
                reward -= 0.65 + curve_ahead * 0.70

        # V10.6: si es curva abierta y hay margen, que no maneje con miedo.
        # No se activa en horquillas ni cuando va pegado a la pared.
        if open_curve_unlock and progress_m >= MIN_PROGRESS_PER_STEP and heading_error < 0.62:
            open_speed_ratio = float(np.clip(speed / max(raw_target_speed, 1e-6), 0.0, 1.15))
            reward += OPEN_CURVE_REWARD_SPEED_BOOST * open_speed_ratio
            if is_throttle and speed < raw_target_speed * 0.96:
                reward += OPEN_CURVE_THROTTLE_REWARD
            if is_braking and speed < raw_target_speed * 0.88 and speed > 15.0:
                reward -= OPEN_CURVE_BRAKE_PENALTY

        # 6) Girar parado o girar demasiado sin avanzar suele causar trompos.
        if is_steering and speed < 2.0:
            reward -= 0.06

        # 7) Slip/inercia. Castigo pequeño: que aprenda a evitarlo, pero que no
        # tenga miedo de entrar a curvas.
        if self.car.slip > 0.05:
            reward -= 0.85 * self.car.slip

        # 8) Retroceso.
        if progress_m < -0.10:
            reward += progress_m * 0.55

        # 9) Parado mucho tiempo.
        if abs(self.car.v) < 1.0:
            reward -= 0.12

        # 10) Choque contra pared. En entrenamiento V6, un golpe fuerte
        # termina el episodio para que no aprenda a usar el respawn/rebote.
        wall_collision = hit_wall or self.car.wall_hits > prev_wall_hits
        if wall_collision:
            reward += REWARD_WALL_HIT

        # 11) Premio por cruzar tiles nuevos. Esto está inspirado en CarRacing:
        # el agente progresa al visitar segmentos secuenciales, no por cercanía
        # global a cualquier punto del circuito.
        current_tile_idx = self.track.tile_index_at_progress_m(self.race_progress_m)
        tile_delta = max(0, current_tile_idx - prev_tile_idx)
        if progress_m > 0.0 and current_tile_idx < prev_tile_idx:
            tile_delta = max(tile_delta, 1)
        if tile_delta > 0:
            reward += tile_delta * 1.10
            self.steps_since_tile = 0
            self.last_tile_idx = current_tile_idx

        # 12) Checkpoints secuenciales más espaciados.
        while self.next_checkpoint_idx < self.num_checkpoints:
            checkpoint_progress_m = (self.next_checkpoint_idx / self.num_checkpoints) * self.track.length_m
            if self.lap_distance_m >= checkpoint_progress_m and progress_m > -0.2:
                reward += REWARD_CHECKPOINT
                self.next_checkpoint_idx += 1
                self.steps_since_checkpoint = 0
                self.last_checkpoint_step = self.steps
            else:
                break

        terminated = bool(wall_collision)

        # 13) Vuelta completa real: solo cuando el avance secuencial llegó a 98.8%.
        completed_lap = (
            self.next_checkpoint_idx >= self.num_checkpoints
            and self.lap_distance_m >= self.track.length_m * 0.988
            and self.steps > 260
        )
        if completed_lap:
            reward += REWARD_LAP_COMPLETE
            self.completed_lap = True
            self.laps_completed += 1

            if self.terminate_on_lap:
                terminated = True
            else:
                # Modo visor/vueltas continuas: no cerramos episodio al completar vuelta.
                # Reiniciamos contadores de vuelta para que pueda seguir a la siguiente.
                self.lap_distance_m = max(0.0, self.lap_distance_m - self.track.length_m)
                self.next_checkpoint_idx = 1
                self.steps_since_checkpoint = 0
                self.steps_since_tile = 0
                self.last_checkpoint_step = self.steps

        # 14) Anti-estancamiento.
        # En entrenamiento normal (terminate_on_lap=True), sigue cerrando el
        # episodio si no cruza checkpoints/tiles.
        #
        # En modo visor/vueltas continuas (terminate_on_lap=False), NO debe
        # reiniciar/teletransportar el coche por un falso stall. En la geometría
        # V12 extraída de imagen puede haber micro-desfases de tile/checkpoint
        # aunque el coche siga avanzando visualmente. Por eso, en watch lo
        # tratamos solo como advertencia y reiniciamos el contador interno.
        stall_checkpoint_now = self.steps_since_checkpoint > self.stall_limit_steps
        stall_tile_now = self.steps_since_tile > 420
        watch_warning_reason = ""

        if not terminated and (stall_checkpoint_now or stall_tile_now):
            if self.terminate_on_lap:
                if stall_checkpoint_now:
                    reward += REWARD_STALL_PENALTY
                    terminated = True
                elif stall_tile_now:
                    reward += REWARD_TILE_STALL_PENALTY
                    terminated = True
            else:
                if stall_checkpoint_now and stall_tile_now:
                    watch_warning_reason = "stall_checkpoint_tile_ignored"
                elif stall_checkpoint_now:
                    watch_warning_reason = "stall_checkpoint_ignored"
                else:
                    watch_warning_reason = "stall_tile_ignored"

                # Evita que la advertencia se repita cada frame y cause resets
                # visuales en scripts viejos. No modifica posición ni velocidad.
                if stall_checkpoint_now:
                    self.steps_since_checkpoint = 0
                    self.last_checkpoint_step = self.steps
                if stall_tile_now:
                    self.steps_since_tile = 0

        truncated = self.steps >= self.max_steps

        info = {
            "progress": progress,
            "progress_m": progress_m,
            "race_progress_m": self.race_progress_m,
            "episode_start_progress_m": self.episode_start_progress_m,
            "lap_distance_m": self.lap_distance_m,
            "speed_mps": self.car.v,
            "target_speed_mps": target_speed,
            "speed_error_mps": speed_error,
            "curve_ahead": curve_ahead,
            "distance_to_curve_m": distance_to_curve_m,
            "braking_distance_m": braking_distance_m,
            "in_brake_zone": in_brake_zone,
            "curve_speed_mps": speed_plan["curve_speed_mps"],
            "slip": self.car.slip,
            "lateral_acc": self.car.lateral_acc,
            "lateral_acc_signed": self.car.lateral_acc_signed,
            "wall_hits": self.car.wall_hits,
            "checkpoint": self.next_checkpoint_idx,
            "steps_since_checkpoint": self.steps_since_checkpoint,
            "steps_since_tile": self.steps_since_tile,
            "tile": current_tile_idx,
            "center_dist": center_dist,
            "heading_error": heading_error,
            "wall_danger": wall_danger,
            "raw_wall_danger": raw_wall_danger,
            "front_wall_dist_m": front_wall_dist_m,
            "edge_ratio": edge_ratio,
            "open_curve_unlock": open_curve_unlock,
            "open_curve_relief": open_curve_relief,
            "raw_target_speed_mps": raw_target_speed,
            "completed_lap": completed_lap,
            "laps_completed": self.laps_completed,
            "terminated_reason": "lap_complete" if (completed_lap and self.terminate_on_lap) else ("stall_checkpoint" if (self.terminate_on_lap and stall_checkpoint_now) else ("stall_tile" if (self.terminate_on_lap and stall_tile_now) else "")),
            "watch_warning_reason": watch_warning_reason,
            "stall_checkpoint_now": bool(stall_checkpoint_now),
            "stall_tile_now": bool(stall_tile_now),
        }

        return self._obs(), float(reward), terminated, truncated, info


    @staticmethod
    def _action_steer_dir(action):
        """-1 = izquierda, +1 = derecha, 0 = sin volante."""
        action = int(action)
        if action in (3, 5, 7):
            return -1
        if action in (4, 6, 8):
            return 1
        return 0

    @staticmethod
    def _action_has_brake(action):
        return int(action) in (2, 7, 8)

    @staticmethod
    def _action_has_throttle(action):
        return int(action) in (1, 5, 6)

    @staticmethod
    def _action_from_controls(throttle=False, brake=False, steer_dir=0):
        """Construye una acción discreta preservando la intención de volante."""
        steer_dir = int(np.sign(steer_dir))
        if brake:
            if steer_dir < 0:
                return 7
            if steer_dir > 0:
                return 8
            return 2
        if throttle:
            if steer_dir < 0:
                return 5
            if steer_dir > 0:
                return 6
            return 1
        if steer_dir < 0:
            return 3
        if steer_dir > 0:
            return 4
        return 0

    def _wall_side_distances(self, sensor_distances):
        """
        Devuelve distancia mínima izquierda/derecha y sesgo lateral.
        wall_side_bias > 0 => pared izquierda más cerca; conviene girar derecha.
        wall_side_bias < 0 => pared derecha más cerca; conviene girar izquierda.
        """
        arr = np.asarray(sensor_distances, dtype=np.float32)
        left = float(np.min(arr[:3])) if len(arr) >= 3 else float(np.min(arr))
        right = float(np.min(arr[-3:])) if len(arr) >= 3 else float(np.min(arr))
        bias = float(np.clip((right - left) / max(SENSOR_RANGE_M, 1e-6), -1.0, 1.0))
        return left, right, bias

    def _safety_action_shield(self, action):
        """
        V10.3: capa de seguridad inmediata.

        La velocidad objetivo por sí sola no controla el coche; solo es una
        entrada para la red y parte del reward. Si target_speed cae a 20 km/h
        y el modelo sigue a 80 km/h, esta capa cambia throttle por freno y
        evita girar hacia la pared más cercana. No cambia la dimensión de la
        observación ni invalida el modelo entrenado.
        """
        action = int(action)
        if not ACTION_SHIELD_ENABLED:
            return action, False, "off", {}

        speed = max(float(self.car.v), 0.0)
        _, center_dist, _, _, _ = self._local_track_state()
        sensor_distances = self._wall_sensor_distances()
        raw_wall_danger, front_wall_dist_m, edge_ratio = self._wall_danger_from_values(
            sensor_distances,
            center_dist,
        )
        left_wall_dist_m, right_wall_dist_m, wall_side_bias = self._wall_side_distances(sensor_distances)

        speed_plan = self.track.brake_plan_at_progress_m(
            self.race_progress_m,
            current_speed_mps=speed,
        )
        raw_target_speed = float(speed_plan["target_speed_mps"])
        wall_danger, open_curve_unlock, open_curve_relief = self._open_curve_wall_relief(
            raw_wall_danger=raw_wall_danger,
            raw_target_speed=raw_target_speed,
            curve_ahead=float(speed_plan["curve_ahead"]),
            front_wall_dist_m=front_wall_dist_m,
            edge_ratio=edge_ratio,
        )
        shield_wall_threshold = ACTION_SHIELD_WALL_DANGER
        if open_curve_unlock:
            shield_wall_threshold = min(0.95, ACTION_SHIELD_WALL_DANGER / max(OPEN_CURVE_SHIELD_DANGER_MULT, 1e-6))
        target_speed = self._target_speed_with_wall_safety(
            raw_target_speed,
            wall_danger,
            open_curve_unlock=open_curve_unlock,
        )
        curve_ahead = max(float(speed_plan["curve_ahead"]), float(wall_danger) * 0.50)
        overspeed = speed - target_speed

        steer_dir = self._action_steer_dir(action)
        throttle = self._action_has_throttle(action)
        brake = self._action_has_brake(action)

        reason = "none"
        shielded = False
        new_steer = steer_dir
        side_gap = abs(right_wall_dist_m - left_wall_dist_m)

        # Si un lado está mucho más cerca que el otro y el modelo gira hacia esa
        # pared, corregimos el volante hacia el lado libre.
        if wall_danger > shield_wall_threshold and side_gap > ACTION_SHIELD_SIDE_MARGIN_M:
            desired_steer = 1 if left_wall_dist_m < right_wall_dist_m else -1
            if steer_dir == -desired_steer:
                new_steer = desired_steer
                shielded = True
                reason = "steer_away_from_wall"

        curve_or_wall_risk = (
            wall_danger > shield_wall_threshold
            or (bool(speed_plan["in_brake_zone"]) and not open_curve_unlock)
            or curve_ahead > ACTION_SHIELD_CURVE_AHEAD
            or target_speed <= ACTION_SHIELD_LOW_TARGET_SPEED_MPS
            or edge_ratio > ACTION_SHIELD_EDGE_RATIO
        )

        # Si va claramente más rápido que el objetivo en zona de riesgo, el
        # throttle queda prohibido y se fuerza freno. Ejemplo directo: target
        # ~20 km/h y coche ~80 km/h.
        force_brake = curve_or_wall_risk and overspeed > ACTION_SHIELD_OVERSPEED_MPS
        hard_force = overspeed > ACTION_SHIELD_HARD_OVERSPEED_MPS and (
            (wall_danger > 0.25 and not open_curve_unlock)
            or curve_ahead > 0.55
            or target_speed <= ACTION_SHIELD_LOW_TARGET_SPEED_MPS
        )
        if force_brake or hard_force:
            shielded = True
            if reason == "none":
                reason = "overspeed_brake"
            elif "overspeed" not in reason:
                reason += "+overspeed_brake"
            return self._action_from_controls(throttle=False, brake=True, steer_dir=new_steer), True, reason, {
                "shield_target_speed_mps": target_speed,
                "shield_raw_target_speed_mps": raw_target_speed,
                "shield_overspeed_mps": overspeed,
                "shield_wall_danger": wall_danger,
                "shield_raw_wall_danger": raw_wall_danger,
                "shield_open_curve_unlock": open_curve_unlock,
                "shield_open_curve_relief": open_curve_relief,
                "shield_front_wall_dist_m": front_wall_dist_m,
                "shield_left_wall_dist_m": left_wall_dist_m,
                "shield_right_wall_dist_m": right_wall_dist_m,
            }

        # Si no hace falta frenar, pero sí estaba girando hacia la pared,
        # quitamos throttle cerca de pared para evitar seguir pegándose.
        if shielded:
            safe_brake = brake or (wall_danger > 0.60 and speed > 8.0)
            safe_throttle = throttle and wall_danger < 0.50 and overspeed < 0.0
            return self._action_from_controls(throttle=safe_throttle, brake=safe_brake, steer_dir=new_steer), True, reason, {
                "shield_target_speed_mps": target_speed,
                "shield_raw_target_speed_mps": raw_target_speed,
                "shield_overspeed_mps": overspeed,
                "shield_wall_danger": wall_danger,
                "shield_raw_wall_danger": raw_wall_danger,
                "shield_open_curve_unlock": open_curve_unlock,
                "shield_open_curve_relief": open_curve_relief,
                "shield_front_wall_dist_m": front_wall_dist_m,
                "shield_left_wall_dist_m": left_wall_dist_m,
                "shield_right_wall_dist_m": right_wall_dist_m,
            }

        return action, False, "none", {
            "shield_target_speed_mps": target_speed,
            "shield_raw_target_speed_mps": raw_target_speed,
            "shield_overspeed_mps": overspeed,
            "shield_wall_danger": wall_danger,
            "shield_raw_wall_danger": raw_wall_danger,
            "shield_open_curve_unlock": open_curve_unlock,
            "shield_open_curve_relief": open_curve_relief,
            "shield_front_wall_dist_m": front_wall_dist_m,
            "shield_left_wall_dist_m": left_wall_dist_m,
            "shield_right_wall_dist_m": right_wall_dist_m,
        }

    def _wall_sensor_distances(self):
        """Distancias crudas de sensores a pared en metros."""
        values = []
        for deg in SENSOR_ANGLES_DEG:
            ang = self.car.angle + math.radians(deg)
            d = self.track.ray_distance_to_wall_local(
                self.car.pos,
                ang,
                center_progress_m=self.race_progress_m,
            )
            values.append(float(d))
        return np.asarray(values, dtype=np.float32)

    def _wall_danger_from_values(self, sensor_distances, center_dist):
        """Devuelve peligro de pared en [0, 1].

        Separamos dos peligros:
        - frontal: sensores -15/0/+15 ven una pared/curva demasiado cerca.
        - lateral: el coche va muy pegado al borde de la pista.

        No usamos el mínimo de TODOS los sensores porque los laterales siempre
        ven el borde aun cuando el coche está perfectamente centrado.
        """
        half_width = max(self.track.width_m / 2.0, 1e-6)

        front_indices = [i for i, deg in enumerate(SENSOR_ANGLES_DEG) if abs(deg) <= 15]
        if front_indices:
            front_dist = float(np.min(sensor_distances[front_indices]))
        else:
            front_dist = float(np.min(sensor_distances))

        front_span = max(WALL_FRONT_DANGER_START_M - WALL_FRONT_CRITICAL_M, 1e-6)
        front_danger = float(np.clip(
            (WALL_FRONT_DANGER_START_M - front_dist) / front_span,
            0.0,
            1.0,
        ))

        edge_ratio = float(center_dist / half_width)
        edge_span = max(WALL_EDGE_CRITICAL_RATIO - WALL_EDGE_DANGER_RATIO, 1e-6)
        edge_danger = float(np.clip(
            (edge_ratio - WALL_EDGE_DANGER_RATIO) / edge_span,
            0.0,
            1.0,
        ))

        return max(front_danger, edge_danger), front_dist, edge_ratio


    def _open_curve_wall_relief(
        self,
        raw_wall_danger,
        raw_target_speed,
        curve_ahead,
        front_wall_dist_m,
        edge_ratio,
    ):
        """Reduce wall_danger only for open curves/fast sweepers.

        The wall shield is intentionally strict in tight corners. However, on
        open curves the side/front sensors may see the outside wall and lower
        target speed even though the racing line can be much faster. We use the
        existing brake plan: if raw_target_speed is high, front clearance is
        decent, and the car is not already at the edge, danger is softened.
        """
        danger = float(np.clip(raw_wall_danger, 0.0, 1.0))
        if not OPEN_CURVE_UNLOCK_ENABLED:
            return danger, False, 0.0

        raw_target_speed = float(raw_target_speed)
        curve_ahead = float(np.clip(curve_ahead, 0.0, 1.0))
        front_wall_dist_m = float(front_wall_dist_m)
        edge_ratio = float(edge_ratio)

        if raw_target_speed < OPEN_CURVE_RAW_TARGET_MIN_MPS:
            return danger, False, 0.0
        if front_wall_dist_m < OPEN_CURVE_FRONT_CLEAR_M:
            return danger, False, 0.0
        if edge_ratio > OPEN_CURVE_EDGE_RELIEF_RATIO:
            return danger, False, 0.0

        target_factor = float(np.clip(
            (raw_target_speed - OPEN_CURVE_RAW_TARGET_MIN_MPS)
            / max(MAX_SPEED_MPS - OPEN_CURVE_RAW_TARGET_MIN_MPS, 1e-6),
            0.0,
            1.0,
        ))
        clearance_factor = float(np.clip(
            (front_wall_dist_m - OPEN_CURVE_FRONT_CLEAR_M)
            / max(WALL_FRONT_DANGER_START_M - OPEN_CURVE_FRONT_CLEAR_M, 1e-6),
            0.0,
            1.0,
        ))
        center_factor = float(np.clip(
            (OPEN_CURVE_EDGE_RELIEF_RATIO - edge_ratio)
            / max(OPEN_CURVE_EDGE_RELIEF_RATIO - 0.48, 1e-6),
            0.0,
            1.0,
        ))

        # Si curve_ahead es bajo/medio y raw_target_speed es alto, es una curva
        # abierta o recta con pared visible. No anulamos el peligro, solo lo
        # suavizamos para no forzar 80 km/h donde caben 180-250 km/h.
        curve_factor = float(np.clip(1.0 - curve_ahead * 0.55, 0.25, 1.0))
        relief = OPEN_CURVE_DANGER_RELIEF * target_factor * clearance_factor * center_factor * curve_factor
        adjusted = danger * (1.0 - relief)
        unlocked = relief > 0.10
        return float(np.clip(adjusted, 0.0, 1.0)), bool(unlocked), float(np.clip(relief, 0.0, 1.0))

    def _target_speed_with_wall_safety(self, target_speed, wall_danger, open_curve_unlock=False):
        """Capa de seguridad: baja velocidad objetivo cerca de paredes.

        V10.6: en curvas abiertas no dejamos que el cap caiga demasiado por
        sensores laterales/frontal lejanos. En horquillas o si va pegado al
        borde, se mantiene el cap estricto de pared.
        """
        danger = float(np.clip(wall_danger, 0.0, 1.0))
        cap = MAX_SPEED_MPS * (1.0 - WALL_TARGET_SPEED_REDUCTION * danger)
        if open_curve_unlock:
            cap = max(OPEN_CURVE_MIN_TARGET_SPEED_MPS, cap)
        cap = max(WALL_TARGET_SPEED_MIN_MPS, cap)
        return min(float(target_speed), float(cap))


    def _curve_profile_distances(self):
        """Distancias V10 para curvatura futura sin mirar más allá del ápice.

        La distancia se adapta a la velocidad: en curvas lentas mira corto;
        en rectas rápidas mira algo más adelante, pero sin volver al horizonte
        largo de 160-240m que confundía las curvas cerradas.
        """
        speed = max(float(self.car.v), 0.0)
        near = float(np.clip(
            CURVE_PROFILE_NEAR_MIN_M + speed * CURVE_PROFILE_SPEED_GAIN,
            CURVE_PROFILE_NEAR_MIN_M,
            CURVE_PROFILE_NEAR_MAX_M,
        ))
        mid = near * CURVE_PROFILE_MID_MULT
        return (0.0, near, mid)

    def _obs(self):
        sensor_vals = []

        # V10.2: mantiene 7 sensores; escala suavizada para no romper el modelo ya entrenado.
        # una pared está cerca. No cambia la dimensión del modelo.
        sensor_distances = self._wall_sensor_distances()
        for d in sensor_distances:
            ratio = float(np.clip(d / SENSOR_RANGE_M, 0.0, 1.0))
            danger_scaled = ratio ** SENSOR_DANGER_POWER
            sensor_vals.append(danger_scaled * 2.0 - 1.0)

        _, center_dist, _, tangent, _ = self._local_track_state()
        heading_error = math.atan2(
            math.sin(self.car.angle - tangent),
            math.cos(self.car.angle - tangent),
        )
        
        # Normalización sensible a alta velocidad:
        # signo(v) * |v/max|² aumenta la pendiente cerca de 200-340 km/h,
        # que es donde el agente realmente decide cuánto frenar.
        speed_ratio = float(np.clip(self.car.v / MAX_SPEED_MPS, -1.0, 1.0))
        speed_norm = math.copysign(abs(speed_ratio) ** 2, speed_ratio)
        lateral_acc_norm = float(np.clip(
            self.car.lateral_acc_signed / max(GRIP_LIMIT_MPS2 * 3.0, 1e-6),
            -1.0,
            1.0,
        ))
        heading = np.clip(heading_error / math.pi, -1.0, 1.0)
        progress = (np.clip(self.lap_distance_m / self.track.length_m, 0.0, 1.0) * 2.0) - 1.0
        center = np.clip(
            center_dist / (self.track.width_m / 2.0),
            0.0,
            1.0,
        ) * 2.0 - 1.0

        speed_obs = max(self.car.v, 0.0)
        if self._last_speed_plan is None:
            self._last_speed_plan = self.track.brake_plan_at_progress_m(
                self.race_progress_m,
                current_speed_mps=speed_obs,
            )
            # V10: perfil de curvatura futura más corto y dinámico.
        # Antes el modelo recibía aprox. 0/80/160m; en curvas cerradas el
        # punto lejano podía quedar después del ápice y empujar al agente tarde.
        curve_profile = []
        for dist in self._curve_profile_distances():
            _, severity = self.track.raw_curve_speed_at_progress_m(
                self.race_progress_m + dist,
                lookahead_m=CURVE_PROFILE_RAW_LOOKAHEAD_M,
            )
            curve_profile.append(float(severity))
        curve_profile_norm = [float(c * 2.0 - 1.0) for c in curve_profile]
        speed_plan = self._last_speed_plan
        raw_wall_danger, front_wall_dist_m, edge_ratio = self._wall_danger_from_values(sensor_distances, center_dist)
        wall_danger, open_curve_unlock, _ = self._open_curve_wall_relief(
            raw_wall_danger=raw_wall_danger,
            raw_target_speed=float(speed_plan["target_speed_mps"]),
            curve_ahead=float(speed_plan["curve_ahead"]),
            front_wall_dist_m=front_wall_dist_m,
            edge_ratio=edge_ratio,
        )
        target_speed = self._target_speed_with_wall_safety(
            speed_plan["target_speed_mps"],
            wall_danger,
            open_curve_unlock=open_curve_unlock,
        )
        curve_ahead = max(float(speed_plan["curve_ahead"]), float(wall_danger) * 0.50)
        target_speed_norm = np.clip(target_speed / MAX_SPEED_MPS, 0.0, 1.0) * 2.0 - 1.0
        speed_error_norm = np.clip((self.car.v - target_speed) / MAX_SPEED_MPS, -1.0, 1.0)
        curve_norm = curve_ahead * 2.0 - 1.0
        dist_curve_m = min(float(speed_plan["distance_to_curve_m"]), float(front_wall_dist_m))
        dist_curve_norm = np.clip(dist_curve_m / 620.0, 0.0, 1.0) * 2.0 - 1.0
        brake_zone_norm = 1.0 if (speed_plan["in_brake_zone"] or (wall_danger > 0.42 and not open_curve_unlock)) else -1.0

        return np.array(
            sensor_vals + [
                speed_norm,
                heading,
                progress,
                center,
                curve_norm,
                target_speed_norm,
                speed_error_norm,
                dist_curve_norm,
                brake_zone_norm,
                lateral_acc_norm,
            ] + curve_profile_norm, # Perfil de curvatura futura
            dtype=np.float32,
        )

    def render(self):
        import pygame

        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((1200, 800))
            pygame.display.set_caption("Le Mans RL V10.3 - wall safety shield")
            self.clock = pygame.time.Clock()

        self.window.fill((18, 18, 22))
        self._draw_track(self.window)
        self._draw_car(self.window, self.car, (240, 40, 40))

        pygame.display.flip()
        self.clock.tick(60)

    def _to_screen(self, p):
        return int(p[0] * self.px_per_m + 60), int(p[1] * self.px_per_m + 30)

    def _draw_track(self, surf):
        import pygame

        for poly in self.track.road_polygons[::2]:
            pygame.draw.polygon(surf, (58, 58, 64), [self._to_screen(p) for p in poly])

        pts = [self._to_screen(p) for p in self.track.points]
        pygame.draw.lines(surf, (220, 220, 220), True, pts, 1)
        pygame.draw.circle(surf, (0, 220, 0), self._to_screen(self.track.start_pos), 5)

    def _draw_car(self, surf, car, color):
        import pygame

        pts = [self._to_screen(p) for p in car.polygon()]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.polygon(surf, (255, 255, 255), pts, 1)

    def close(self):
        if self.window is not None:
            import pygame
            pygame.quit()
            self.window = None
