import os
import random

import pygame
from stable_baselines3 import PPO

from lemans_rl.envs.multi_race import MultiCarRace


def load_best_model_or_none():
    candidates = [
        "models/ppo_lemans_v6_brake_timing.zip",
        "models/ppo_lemans_v5_tiles_speed_reward_soft.zip",
        "models/ppo_lemans_v5_tiles.zip",
        "models/ppo_lemans_single_fast.zip",
        "models/ppo_lemans_single.zip",
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"Modelo cargado: {path}")
            return PPO.load(path, device="cpu")
    print("No hay modelo entrenado. Usando acciones aleatorias.")
    return None


if __name__ == "__main__":
    race = MultiCarRace(n_cars=15)
    model = load_best_model_or_none()

    race.render()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        actions = []
        for car in race.cars:
            obs = race.observation_for(car)
            if model:
                action, _ = model.predict(obs, deterministic=False)
                actions.append(int(action))
            else:
                actions.append(random.randint(0, 8))

        race.step(actions)
        race.render()

    print("Resultados:")
    for pos, (i, prog, wall, hits) in enumerate(race.standings(), 1):
        print(f"{pos}. car_{i}: progreso={prog:.3f}, golpes_pared={wall}, golpes_carro={hits}")

    race.close()
