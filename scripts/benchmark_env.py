import random
import time

from lemans_rl.envs.lemans_env import LeMansF1Env


if __name__ == "__main__":
    env = LeMansF1Env(render_mode=None, max_steps=3000)
    obs, info = env.reset()

    steps = 20_000
    t0 = time.perf_counter()
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step(random.randint(0, 8))
        if terminated or truncated:
            obs, info = env.reset()
    dt = time.perf_counter() - t0
    env.close()

    print(f"steps={steps}")
    print(f"seconds={dt:.2f}")
    print(f"env_fps={steps / dt:.1f}")
