# F1 Racing Car Training

Simulador de carreras tipo Fórmula 1 entrenado con **Aprendizaje por Refuerzo** usando **PPO**, **Gymnasium**, **Stable-Baselines3** y **PyTorch**.

El objetivo del proyecto es entrenar un agente autónomo capaz de manejar en una pista inspirada en Le Mans usando sensores virtuales, control de velocidad, zonas de frenado, detección de curvas y recompensas por progreso.

---

# Características

* Entrenamiento con PPO.
* Simulación de coche tipo F1.
* Sensores virtuales para detectar paredes y curvas.
* Sistema de velocidad objetivo.
* Frenado dinámico según la curvatura de la pista.
* Entrenamiento rápido sin interfaz gráfica.
* Modo visual para ver al agente manejando.
* Soporte para pistas largas y pistas reescaladas.
* Spawn aleatorio para evitar memorización del mapa.
* Compatibilidad con Google Colab y CUDA.
* Visualización en tiempo real.
* Fondo visual de pista real.
* Soporte para TensorBoard.

---

# Estructura del Proyecto

```text
lemans_rl_project/
│
├── assets/                 # Imágenes, sprites y fondos
├── lemans_rl/
│   └── envs/
│       ├── car.py
│       ├── constants.py
│       ├── geometry.py
│       ├── lemans_env.py
│       ├── multi_race.py
│       └── track.py
│
├── models/                 # Modelos PPO entrenados
├── runs/                   # Logs de TensorBoard
├── scripts/
│   ├── train_fast.py
│   ├── train_live.py
│   ├── watch_single.py
│   ├── watch_v12_bg.py
│   ├── benchmark_env.py
│   └── preview_track.py
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

# Instalación

## 1. Clonar repositorio

```bash
git clone https://github.com/Donatelatrump/F1-raicing-car-training.git
cd F1-raicing-car-training
```

---

## 2. Crear entorno virtual

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Linux / Arch

```bash
python -m venv .venv
source .venv/bin/activate
```

---

## 3. Instalar dependencias

```bash
pip install -r requirements.txt

python -m pip install -e .
```

---

# Cómo entrenar

## Entrenamiento rápido sin interfaz gráfica

```bash
python scripts/train_fast.py
```

Ideal para entrenamientos largos.

---

## Entrenamiento visual en tiempo real

```bash
python scripts/train_live.py
```

Permite ver cómo aprende el agente mientras entrena.

---

# Ver modelo entrenado

```bash
python scripts/watch_single.py
```

O usando fondo visual:

```bash
python scripts/watch_v12_bg.py
```

---

# Variables de entorno

## Windows PowerShell

```powershell
$env:LEMANS_N_ENVS="4"
$env:LEMANS_SUBPROC="1"
$env:LEMANS_CHUNK_STEPS="100000"

python scripts/train_fast.py
```

---

## Linux / Arch

```bash
LEMANS_N_ENVS=4 \
LEMANS_SUBPROC=1 \
LEMANS_CHUNK_STEPS=100000 \
python scripts/train_fast.py
```

---

# Pista corta o pista larga

## Pista larga normal

```powershell
$env:LEMANS_SHORT_TRACK="0"
python scripts/train_fast.py
```

---

## Pista corta reescalada

```powershell
$env:LEMANS_SHORT_TRACK="1"
$env:LEMANS_SHORT_TRACK_LENGTH_M="3000"

python scripts/train_fast.py
```

La pista corta conserva el ancho del carril, pero reduce la longitud total para crear curvas más exigentes y mejorar el aprendizaje de frenado.

---

# Google Colab

Configuración recomendada:

```python
%env LEMANS_SHORT_TRACK=0
%env LEMANS_N_ENVS=8
%env LEMANS_SUBPROC=1
%env LEMANS_N_STEPS=1024
%env LEMANS_BATCH_SIZE=2048
%env LEMANS_ENT_COEF=0.050
%env LEMANS_VF_COEF=0.80
%env LEMANS_CHUNK_STEPS=262144
```

Ejecutar entrenamiento:

```bash
!python scripts/train_fast.py
```

---

# TensorBoard

Para monitorear el entrenamiento:

```bash
tensorboard --logdir runs
```

Abrir en navegador:

```text
http://localhost:6006
```

---

# Controles del visor

| Tecla       | Acción                   |
| ----------- | ------------------------ |
| ESPACIO     | Pausar                   |
| TAB         | Cambiar vista            |
| S           | Mostrar sensores         |
| B           | Activar/desactivar fondo |
| O           | Cambiar overlay          |
| R           | Reiniciar                |
| Mouse Wheel | Zoom                     |

---

# Modelos entrenados

Los modelos se guardan en:

```text
models/
```

Ejemplos:

```text
ppo_lemans_v10_2_wall_soft_best.zip
ppo_lemans_v10_2_wall_soft_latest.zip
```

Se recomienda subir al repositorio únicamente los modelos `best`.

---

# Objetivo del Agente

El agente aprende a:

* mantenerse dentro del carril,
* acelerar en rectas,
* frenar antes de curvas,
* tomar curvas según su severidad,
* evitar paredes,
* completar vueltas,
* conducir usando sensores en lugar de memorizar el mapa.

---

# Tecnologías

* Python
* PyTorch
* Gymnasium
* Stable-Baselines3
* NumPy
* Pygame
* TensorBoard

---


```text
F1 Racing Car Training
Reinforcement Learning + PPO + Gymnasium + PyTorch
```
