import math
import numpy as np
from .track import LeMansTrack
from .car import Car
from .constants import DT, SENSOR_ANGLES_DEG, SENSOR_RANGE_M, MAX_SPEED_MPS


class MultiCarRace:
    def __init__(self, n_cars=15):
        self.track = LeMansTrack()
        self.cars = []
        self.n_cars = n_cars
        self.steps = 0
        self.px_per_m = 0.12
        self.window = None
        self.clock = None
        self.reset()

    def reset(self):
        self.cars = []
        start = self.track.start_pos
        angle = self.track.start_angle
        forward = np.array([math.cos(angle), math.sin(angle)])
        side = np.array([-math.sin(angle), math.cos(angle)])
        for i in range(self.n_cars):
            row = i // 2
            col = -1 if i % 2 == 0 else 1
            pos = start - forward * (row * 8.2) + side * (col * 2.3)
            car = Car(pos[0], pos[1], angle, name=f"car_{i}")
            car.last_progress = self.track.progress_normalized(car.pos)
            self.cars.append(car)
        self.steps = 0

    def observation_for(self, car):
        vals = []
        for deg in SENSOR_ANGLES_DEG:
            ang = car.angle + math.radians(deg)
            d = self.track.ray_distance_to_wall(car.pos, ang)
            vals.append((d / SENSOR_RANGE_M) * 2.0 - 1.0)

        speed = np.clip(car.v / MAX_SPEED_MPS, -1.0, 1.0)
        heading = np.clip(self.track.heading_error(car.pos, car.angle) / math.pi, -1.0, 1.0)
        progress = self.track.progress_normalized(car.pos) * 2.0 - 1.0
        _, center_dist, _, _, _ = self.track.closest(car.pos)
        center = np.clip(center_dist / (self.track.width_m / 2.0), 0.0, 1.0) * 2.0 - 1.0

        target_speed, curve_ahead = self.track.target_speed_ahead(car.pos)
        target_speed_norm = np.clip(target_speed / MAX_SPEED_MPS, 0.0, 1.0) * 2.0 - 1.0
        speed_error_norm = np.clip((car.v - target_speed) / MAX_SPEED_MPS, -1.0, 1.0)
        curve_norm = curve_ahead * 2.0 - 1.0

        return np.array(
            vals + [speed, heading, progress, center, curve_norm, target_speed_norm, speed_error_norm],
            dtype=np.float32,
        )

    def step(self, actions):
        self.steps += 1
        rewards = np.zeros(self.n_cars, dtype=float)
        for i, car in enumerate(self.cars):
            prev = car.last_progress
            car.step_physics(int(actions[i]), DT)
            hit = car.collide_wall(self.track)
            progress = self.track.progress_normalized(car.pos)
            delta = progress - prev
            if delta < -0.5:
                delta += 1.0
                car.lap += 1
            elif delta > 0.5:
                delta -= 1.0
            car.total_progress += max(0.0, delta)
            car.last_progress = progress

            target_speed, curve_ahead = self.track.target_speed_ahead(car.pos)
            speed = max(car.v, 0.0)
            speed_error = speed - target_speed

            rewards[i] += delta * self.track.length_m * 0.05
            if speed_error > 0 and curve_ahead > 0.18:
                rewards[i] -= speed_error * 0.08
            if hit:
                rewards[i] -= 6.0
            if car.slip > 0.05:
                rewards[i] -= car.slip * 1.2

        for i in range(self.n_cars):
            for j in range(i + 1, self.n_cars):
                if self.cars[i].collide_with_car(self.cars[j]):
                    rewards[i] -= 8.0
                    rewards[j] -= 8.0
        return rewards

    def standings(self):
        data = []
        for i, car in enumerate(self.cars):
            progress = car.lap + self.track.progress_normalized(car.pos)
            data.append((i, progress, car.wall_hits, car.car_hits))
        return sorted(data, key=lambda x: x[1], reverse=True)

    def render(self):
        import pygame
        if self.window is None:
            pygame.init()
            self.window = pygame.display.set_mode((1200, 800))
            pygame.display.set_caption("Le Mans RL V2 - 15 coches")
            self.clock = pygame.time.Clock()
        self.window.fill((18, 18, 22))
        self._draw_track(self.window)
        colors = [(230,40,40),(40,180,255),(255,220,40),(120,255,120),(220,80,255),
                  (255,130,40),(40,255,220),(220,220,220),(150,90,40),(100,120,255),
                  (255,80,140),(160,255,60),(60,160,100),(180,180,40),(80,80,255)]
        for i, car in enumerate(self.cars):
            self._draw_car(self.window, car, colors[i % len(colors)])
        font = pygame.font.SysFont(None, 24)
        standings = self.standings()[:5]
        text = "Top: " + " | ".join([f"#{i} {p:.2f}" for i,p,_,_ in standings])
        self.window.blit(font.render(text, True, (255,255,255)), (20, 15))
        pygame.display.flip()
        self.clock.tick(60)

    def _to_screen(self, p):
        return int(p[0] * self.px_per_m + 60), int(p[1] * self.px_per_m + 30)

    def _draw_track(self, surf):
        import pygame
        pts = [self._to_screen(p) for p in self.track.points]
        pygame.draw.lines(surf, (75, 75, 75), True, pts, max(2, int(self.track.width_m * self.px_per_m)))
        pygame.draw.lines(surf, (210, 210, 210), True, pts, 1)
        pygame.draw.circle(surf, (0, 220, 0), self._to_screen(self.track.start_pos), 5)

    def _draw_car(self, surf, car, color):
        import pygame
        pts = [self._to_screen(p) for p in car.polygon()]
        pygame.draw.polygon(surf, color, pts)
        pygame.draw.polygon(surf, (255,255,255), pts, 1)

    def close(self):
        if self.window is not None:
            import pygame
            pygame.quit()
            self.window = None
