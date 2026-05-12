import math
import numpy as np
from .constants import (
    CAR_LENGTH_M, CAR_WIDTH_M, MAX_SPEED_MPS, MAX_REVERSE_MPS,
    ENGINE_ACCEL_MPS2, BRAKE_ACCEL_MPS2, FRICTION_PER_SEC, AIR_DRAG_COEFF,
    TURN_RATE_RAD_S, DT, CAR_BOUNCE, GRIP_LIMIT_MPS2,
    SLIP_SPEED_LOSS, SLIP_TURN_LOSS
)
from .geometry import oriented_box_corners, polygons_intersect


class Car:
    def __init__(self, x=0.0, y=0.0, angle=0.0, name="car"):
        self.name = name
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle)
        self.v = 0.0
        self.alive = True
        self.lap = 0
        self.last_progress = 0.0
        self.total_progress = 0.0
        self.wall_hits = 0
        self.car_hits = 0

        # Debug/física para reward y HUD.
        self.last_throttle = False
        self.last_brake = False
        self.last_steer = 0
        self.slip = 0.0
        self.lateral_acc = 0.0
        self.lateral_acc_signed = 0.0

    @property
    def pos(self):
        return np.array([self.x, self.y], dtype=float)

    def reset(self, x, y, angle):
        self.x = float(x)
        self.y = float(y)
        self.angle = float(angle)
        self.v = 0.0
        self.alive = True
        self.lap = 0
        self.last_progress = 0.0
        self.total_progress = 0.0
        self.wall_hits = 0
        self.car_hits = 0
        self.last_throttle = False
        self.last_brake = False
        self.last_steer = 0
        self.slip = 0.0
        self.lateral_acc = 0.0
        self.lateral_acc_signed = 0.0

    def polygon(self):
        return oriented_box_corners(self.x, self.y, self.angle, CAR_LENGTH_M, CAR_WIDTH_M)

    def step_physics(self, action, dt=DT):
        # 0 nada, 1 acelerar, 2 frenar, 3 izq, 4 der,
        # 5 acel+izq, 6 acel+der, 7 freno+izq, 8 freno+der.
        throttle = action in (1, 5, 6)
        brake = action in (2, 7, 8)
        steer_left = action in (3, 5, 7)
        steer_right = action in (4, 6, 8)

        self.last_throttle = throttle
        self.last_brake = brake

        if throttle:
            # Aceleración fuerte, pero cae un poco al acercarse a la velocidad máxima.
            speed_ratio = max(0.0, min(abs(self.v) / MAX_SPEED_MPS, 1.0))
            self.v += ENGINE_ACCEL_MPS2 * (1.0 - 0.35 * speed_ratio) * dt
        if brake:
            self.v -= BRAKE_ACCEL_MPS2 * dt

        # Resistencia aerodinámica cuadrática. A alta velocidad el aire pesa
        # mucho más que una fricción constante, así el coche encuentra una
        # velocidad natural de crucero y no necesita alternar acelerar/frenar.
        drag_accel = AIR_DRAG_COEFF * self.v * abs(self.v)
        self.v -= drag_accel * dt

        # Fricción mecánica/rodadura pequeña, separada del drag aerodinámico.
        self.v *= FRICTION_PER_SEC ** (dt * 60.0)
        self.v = float(np.clip(self.v, MAX_REVERSE_MPS, MAX_SPEED_MPS))

        steer = 0
        if steer_left:
            steer -= 1
        if steer_right:
            steer += 1
        self.last_steer = steer

        speed_factor = min(abs(self.v) / 22.0, 1.0)
        raw_omega = steer * TURN_RATE_RAD_S * speed_factor

        # Inercia/agarre: si intenta girar demasiado rápido para su velocidad,
        # el coche no gira todo lo pedido y tiende a irse recto.
        self.lateral_acc_signed = self.v * raw_omega
        self.lateral_acc = abs(self.lateral_acc_signed)
        self.slip = 0.0
        speed_sq = self.v ** 2
        dynamic_grip = GRIP_LIMIT_MPS2 + (speed_sq * 0.005)
        if self.lateral_acc > dynamic_grip and steer != 0:
            self.slip = float(np.clip((self.lateral_acc - dynamic_grip) / dynamic_grip, 0.0, 1.0))
            raw_omega *= 1.0 - (SLIP_TURN_LOSS * 0.75) * self.slip # Más control en el deslizamiento
            self.v *= 1.0 - SLIP_SPEED_LOSS * self.slip

        self.angle += raw_omega * dt
        self.x += math.cos(self.angle) * self.v * dt
        self.y += math.sin(self.angle) * self.v * dt

    def collide_wall(self, track, progress_m=None):
        corners = self.polygon()

        if progress_m is None:
            outside = any(not track.is_on_track(c) for c in corners)
        else:
            outside = any(not track.is_on_track_local(c, progress_m, window_m=900.0) for c in corners)

        if outside:
            self.wall_hits += 1

            # Restricción crítica V8: tocar pared mata el episodio.
            # Antes el rebote podía regalar progreso después del golpe; eso
            # enseña al agente a usar la pared como herramienta. Aquí el coche
            # queda sin velocidad y marcado como muerto. El entorno termina el
            # episodio en ese mismo step sin sumar progreso/tile/checkpoint.
            self.alive = False
            self.v = 0.0

            if progress_m is None:
                closest, _, _, _, _ = track.closest(self.pos)
            else:
                closest, _, _, _, _ = track.closest_window(self.pos, progress_m, window_m=900.0)

            direction = closest - self.pos
            norm = np.linalg.norm(direction)
            if norm > 1e-9:
                # Empuje suave solo para que la observación final no quede
                # demasiado fuera de la pista. No es un rebote jugable.
                push_dist = min(1.2, max(0.35, track.width_m / 10.0))
                self.x += direction[0] / norm * push_dist
                self.y += direction[1] / norm * push_dist
            return True
        return False

    def collide_with_car(self, other):
        if polygons_intersect(self.polygon(), other.polygon()):
            self.car_hits += 1
            other.car_hits += 1
            dx = self.x - other.x
            dy = self.y - other.y
            dist = math.hypot(dx, dy) or 1.0
            nx, ny = dx / dist, dy / dist
            self.x += nx * 1.4
            self.y += ny * 1.4
            other.x -= nx * 1.4
            other.y -= ny * 1.4
            self.v *= CAR_BOUNCE
            other.v *= CAR_BOUNCE
            return True
        return False
