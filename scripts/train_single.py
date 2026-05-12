import os

from stable_baselines3 import PPO
from lemans_rl.envs.lemans_env import LeMansF1Env


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("runs", exist_ok=True)

    env = LeMansF1Env(render_mode=None, max_steps=4200)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=2.5e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.995,
        ent_coef=0.015,
        device="cpu",
        tensorboard_log="runs",
    )

    model.learn(total_timesteps=1_000_000)
    model.save("models/ppo_lemans_v6_brake_timing_single")
    env.close()
