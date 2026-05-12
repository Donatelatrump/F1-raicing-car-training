"""Entrenamiento infinito headless para dejarlo corriendo muchas horas.

No muestra gráficos. Guarda automáticamente:
  - models/ppo_lemans_v10_2_wall_soft_latest.zip
  - models/checkpoints_v10_2_wall_soft/ppo_lemans_v10_2_step_<N>.zip
  - models/ppo_lemans_v10_2_wall_soft_best.zip cuando mejora score mixto.

Detén con Ctrl+C; guardará antes de salir.
Para entrenamiento visual usa: python scripts/train_live.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from lemans_rl.envs.lemans_env import LeMansF1Env


N_ENVS = int(os.environ.get("LEMANS_N_ENVS", "4"))
CHUNK_STEPS = int(os.environ.get("LEMANS_CHUNK_STEPS", "50000"))
SAVE_FREQ = int(os.environ.get("LEMANS_SAVE_FREQ", "50000"))
USE_SUBPROC = os.environ.get("LEMANS_SUBPROC", "1") != "0"
MAX_STEPS_PER_EPISODE = int(os.environ.get("LEMANS_MAX_STEPS", "1000000"))

MODEL_BASE = os.environ.get("LEMANS_MODEL_BASE", "models/ppo_lemans_v10_2_wall_soft")
LATEST_PATH = MODEL_BASE + "_latest"
BEST_PATH = MODEL_BASE + "_best"
CHECKPOINT_DIR = "models/checkpoints_v10_2_wall_soft"
FORCE_CUDA = os.environ.get("LEMANS_FORCE_CUDA", "0") == "1"
DEVICE = "cuda" if FORCE_CUDA and torch.cuda.is_available() else "cpu"
MIN_BEST_SCORE = float(os.environ.get("LEMANS_MIN_BEST_SCORE", "0"))


def make_env(seed: int):
    def _init():
        env = LeMansF1Env(render_mode=None, max_steps=MAX_STEPS_PER_EPISODE)
        env.reset(seed=seed)
        return env

    return _init


class BestMeanRewardCallback(BaseCallback):
    def __init__(self, window: int = 40, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.window = window
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_progress_m = []
        self.episode_laps = []
        self.best_score = MIN_BEST_SCORE

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode") if isinstance(info, dict) else None
            if ep is not None:
                ep_reward = float(ep["r"])
                ep_len = int(ep.get("l", 0))
                ep_progress_m = float(info.get("lap_distance_m", 0.0))
                ep_lap = 1.0 if bool(info.get("completed_lap", False)) else 0.0

                self.episode_rewards.append(ep_reward)
                self.episode_lengths.append(ep_len)
                self.episode_progress_m.append(ep_progress_m)
                self.episode_laps.append(ep_lap)

                if len(self.episode_rewards) >= min(10, self.window):
                    n = min(len(self.episode_rewards), self.window)
                    mean_reward = sum(self.episode_rewards[-n:]) / n
                    mean_len = sum(self.episode_lengths[-n:]) / n
                    mean_progress_m = sum(self.episode_progress_m[-n:]) / n
                    lap_rate = sum(self.episode_laps[-n:]) / n

                    # V10.2: mejor modelo por score mixto, protegido contra resets.
                    # MIN_BEST_SCORE evita sobrescribir un best bueno con modelos malos
                    # cuando cambiamos la escala de recompensa.
                    score = mean_reward + 0.03 * mean_progress_m + 80.0 * lap_rate
                    if score > self.best_score:
                        self.best_score = score
                        self.model.save(BEST_PATH)
                        print(
                            f"Nuevo mejor modelo: score={score:.1f} | "
                            f"media{self.window}={mean_reward:.1f} | "
                            f"progreso={mean_progress_m:.0f}m | "
                            f"len={mean_len:.0f} | vueltas={lap_rate:.2f} -> {BEST_PATH}.zip"
                        )
        return True


def make_vec_env():
    if USE_SUBPROC:
        start_method = "spawn" if os.name == "nt" else "fork"
        env = SubprocVecEnv([make_env(i) for i in range(N_ENVS)], start_method=start_method)
    else:
        env = DummyVecEnv([make_env(i) for i in range(N_ENVS)])
    return VecMonitor(env)


def lr_schedule(progress_remaining: float) -> float:
    # Decae suavemente, pero mantiene al menos 10% del LR inicial.
    return 2.5e-4 * max(float(progress_remaining), 0.1)


def load_or_create_model(env):
    Path("models").mkdir(exist_ok=True)
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    # V10.2 mantiene la misma dimensión de observación que V8/V9/V10.
    # Primero intenta continuar V10.2; si no existe, arranca desde el mejor
    # respaldo disponible. Puedes forzar uno con:
    #   $env:LEMANS_RESUME_MODEL="models\tu_modelo.zip"
    forced = os.environ.get("LEMANS_RESUME_MODEL", "").strip()
    candidates = []
    if forced:
        candidates.append(forced)
    candidates += [
        LATEST_PATH + ".zip",
        BEST_PATH + ".zip",
        "models/ppo_lemans_v10_best_2072m.zip",
        "models/ppo_lemans_v10_2_8M_best.zip",
        "models/ppo_lemans_v9_2_8M_best.zip",
        "models/ppo_lemans_v8_survival_drag_latest.zip",
    ]
    # Nota: no cargamos automáticamente ppo_lemans_v8_survival_drag_best.zip
    # porque pudo haberse sobrescrito con scores negativos durante V10.1.
    for path in candidates:
        if os.path.exists(path):
            try:
                print(f"Reanudando desde: {path}")
                model = PPO.load(path, env=env, device=DEVICE, tensorboard_log="runs")
                model.ent_coef = 0.050
                model.vf_coef = 0.8
                model.max_grad_norm = 0.4
                return model
            except ValueError as exc:
                print(f"Modelo incompatible, se probará otro o se entrenará desde cero: {path}")
                print(f"Detalle: {exc}")

    print("No encontré modelo compatible; creando uno nuevo.")
    return PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=lr_schedule,
        n_steps=1024,
        batch_size=4096,
        gamma=0.995,
        gae_lambda=0.95,
        ent_coef=0.03,
        vf_coef=0.8,
        max_grad_norm=0.4,
        device=DEVICE,
        tensorboard_log="runs",
    )


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("runs", exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    torch.set_num_threads(1)
    env = make_vec_env()
    model = load_or_create_model(env)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(1, SAVE_FREQ // max(1, N_ENVS)),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_lemans_v10_2_step",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    best_callback = BestMeanRewardCallback(window=40)

    print("Entrenamiento infinito headless V10.2 iniciado.")
    print(f"N_ENVS={N_ENVS} | CHUNK_STEPS={CHUNK_STEPS} | SUBPROC={USE_SUBPROC} | DEVICE={DEVICE}")
    print("Detén con Ctrl+C; se guardará el modelo latest.")

    start = time.time()
    try:
        while True:
            model.learn(
                total_timesteps=CHUNK_STEPS,
                reset_num_timesteps=False,
                callback=[checkpoint_callback, best_callback],
                tb_log_name="lemans_v10_2_wall_soft",
            )
            model.save(LATEST_PATH)
            elapsed = (time.time() - start) / 60.0
            print(f"Bloque terminado. Steps={model.num_timesteps:,} | tiempo={elapsed:.1f} min | guardado={LATEST_PATH}.zip")
    except KeyboardInterrupt:
        print("\nCtrl+C detectado. Guardando modelo...")
        model.save(LATEST_PATH)
        print(f"Guardado: {LATEST_PATH}.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
