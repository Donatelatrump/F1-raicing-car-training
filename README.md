f1-raicing-car-training

AI-powered Formula 1 reinforcement learning simulator inspired by Le Mans and modern F1 driving dynamics.

The project trains an autonomous racing agent using PPO (Proximal Policy Optimization) with Gymnasium, Stable-Baselines3, and PyTorch.
The agent learns to drive using only virtual sensors, braking logic, track geometry, and reward shaping.

Features
Reinforcement Learning with PPO
Sensor-based autonomous driving
Dynamic braking zones
Adaptive target speed system
Realistic acceleration and cornering behavior
Long and compressed track modes
Randomized spawn positions
GPU / Google Colab training support
Real-time live visualization
Procedural track scaling
Wall collision handling
Track-following reward system
Curvature-based speed planning
Multi-environment parallel training
TensorBoard support
Project Structure
lemans_rl_project/
│
├── assets/                # Sprites, backgrounds, track images
├── lemans_rl/
│   └── envs/
│       ├── car.py
│       ├── constants.py
│       ├── geometry.py
│       ├── lemans_env.py
│       ├── multi_race.py
│       └── track.py
│
├── models/                # Trained PPO models
├── runs/                  # TensorBoard logs
├── scripts/
│   ├── train_fast.py
│   ├── train_live.py
│   ├── watch_v12_bg.py
│   ├── benchmark_env.py
│   └── preview_track.py
│
├── requirements.txt
├── pyproject.toml
└── README.md
Installation
Clone repository
git clone https://github.com/Donatelatrump/f1-raicing-car-training.git
cd f1-raicing-car-training
Create virtual environment
Windows
python -m venv .venv
.venv\Scripts\activate
Linux / Arch
python -m venv .venv
source .venv/bin/activate
Install dependencies
pip install -r requirements.txt
Training
Fast headless training
python scripts/train_fast.py
Live visualization training
python scripts/train_live.py
Watch trained model
python scripts/watch_v12_bg.py
Google Colab / CUDA

This project supports Google Colab GPU training.

Recommended environment:

%env LEMANS_SHORT_TRACK=0
%env LEMANS_N_ENVS=16
%env LEMANS_SUBPROC=1
%env LEMANS_N_STEPS=1024
%env LEMANS_BATCH_SIZE=2048
%env LEMANS_ENT_COEF=0.050
%env LEMANS_VF_COEF=0.80

Run:

python scripts/train_colab_gpu_heavy.py
Controls (Live Viewer)
Key	Action
SPACE	Pause
TAB	Toggle overview
B	Toggle image background
O	Toggle overlay
S	Toggle sensors
Mouse Wheel	Zoom
R	Manual reset
Reinforcement Learning Details

The agent learns through:

Sequential track progress
Tile traversal rewards
Speed optimization
Dynamic braking rewards
Curvature-aware speed targets
Wall collision penalties
Anti-stall logic
Centerline tracking
Sensor-based navigation
Physics & Driving

The simulator includes:

Tire slip simulation
Lateral acceleration
Dynamic steering
Curvature anticipation
Progressive braking zones
Speed planning based on track severity
Adaptive racing line behavior
Training Philosophy

The project intentionally avoids map memorization.

The agent learns using:

Virtual sensors
Relative geometry
Curvature prediction
Braking anticipation
Dynamic observations

Instead of:

Absolute map coordinates
Hardcoded racing lines
Scripted driving paths
Recommended Hardware
Local Training
Modern CPU
16GB+ RAM
NVIDIA GPU optional
Colab
Tesla T4 or better
High RAM runtime recommended
Future Goals
Multi-agent racing
Procedural track generation
GPU-native physics
Torch/JAX environment backend
Realistic tire degradation
Pit stop strategy
Dynamic weather
Slipstream mechanics
Full F1 telemetry
License

This project is currently provided without a license.