REAL_TRACK_LENGTH_M = 13626.0

# Medidas aproximadas de un F1 moderno.
CAR_LENGTH_M = 5.5
CAR_WIDTH_M = 1.9

# Ancho del carril/pista en metros. Se mantiene igual aunque la pista se escale
# a modo corto.
TRACK_WIDTH_M = 15.0

FPS = 60
DT = 1.0 / FPS

# Física simplificada tipo F1.
MAX_SPEED_MPS = 95.0          # 342 km/h aprox.
MAX_REVERSE_MPS = -8.0
ENGINE_ACCEL_MPS2 = 26.0
BRAKE_ACCEL_MPS2 = 42.0
FRICTION_PER_SEC = 0.9975
# Resistencia aerodinámica cuadrática: a_drag = k * v².
# Calibrado para que el coche tenga una velocidad de crucero natural cerca
# del límite de 340 km/h en rectas largas, en vez de oscilar sin resistencia.
AIR_DRAG_COEFF = 0.00185
TURN_RATE_RAD_S = 2.30
WALL_BOUNCE = 0.18
CAR_BOUNCE = 0.42

# Agarre lateral.
GRIP_LIMIT_MPS2 = 34.0
SLIP_SPEED_LOSS = 0.030
SLIP_TURN_LOSS = 0.62

# Sensores.
SENSOR_RANGE_M = 85.0
N_SENSORS = 7
SENSOR_ANGLES_DEG = [-55, -32, -15, 0, 15, 32, 55]
RAYCAST_STEP_M = 8.0

# Curvas / conducción anticipada.
CURVE_LOOKAHEAD_M = 85.0
MIN_TARGET_SPEED_MPS = 8.0       # 28.8 km/h para curvas muy cerradas
MAX_TARGET_SPEED_MPS = 88.89     # 320 km/h en rectas

# V10: anticipación de curvas más corta.
# Antes el perfil miraba aprox. 0/80/160m y el visor 80/160/240m;
# en curvas cerradas eso hacía que el punto futuro ya estuviera después del ápice.
CURVE_PROFILE_NEAR_MIN_M = 32.0
CURVE_PROFILE_NEAR_MAX_M = 58.0
CURVE_PROFILE_SPEED_GAIN = 0.24
CURVE_PROFILE_MID_MULT = 1.85
CURVE_PROFILE_RAW_LOOKAHEAD_M = 50.0
WATCH_ANTICIPATION_DISTANCES_M = (50.0, 100.0, 150.0)

# Planeación de frenado.
BRAKE_PLAN_LOOKAHEAD_M = 620.0
BRAKE_SAFETY_MARGIN_M = 35.0
CURVE_DETECTION_THRESHOLD = 0.18
EFFECTIVE_BRAKE_MPS2 = 27.0

# Reward: valores principales centralizados para ajustar sin editar step().
REWARD_PROGRESS_SCALE = 0.30
REWARD_TIME_PENALTY = 0.012
REWARD_CENTER_PENALTY = 0.010
REWARD_HEADING_PENALTY = 0.070
REWARD_WALL_HIT = -120.0
REWARD_LAP_COMPLETE = 300.0
REWARD_CHECKPOINT = 30.0
REWARD_STALL_PENALTY = -45.0
REWARD_TILE_STALL_PENALTY = -25.0

# V9: evita que el agente aprenda a sobrevivir lento/sin avanzar.
REWARD_OFF_TRACK = -0.35
REWARD_SPEED = 0.035
REWARD_STALL = -0.08
MIN_PROGRESS_PER_STEP = 0.02
NO_PROGRESS_PENALTY = -0.15

# V10.7: wall danger bajado un poco.
# Mantiene seguridad en curvas cerradas, pero deja acelerar más en rectas/curvas abiertas.
# V10.1: seguridad de pared/sensores.
# Los sensores son observación, pero estas constantes hacen que el reward y la
# velocidad objetivo también respeten cercanía real a pared.
WALL_FRONT_DANGER_START_M = 40.0
WALL_FRONT_CRITICAL_M = 12.0
WALL_EDGE_DANGER_RATIO = 0.76       # center_dist / half_width donde inicia peligro
WALL_EDGE_CRITICAL_RATIO = 0.94
WALL_TARGET_SPEED_MIN_MPS = 10.0
WALL_TARGET_SPEED_REDUCTION = 0.52
WALL_DANGER_PENALTY = 0.22
WALL_CRITICAL_PENALTY = 0.90
WALL_SPEED_PENALTY = 0.42
WALL_THROTTLE_PENALTY = 0.18
WALL_BRAKE_REWARD = 0.12
WALL_STEER_PENALTY = 0.08
SENSOR_DANGER_POWER = 1.05

# V10.3: action safety shield.
# Target speed alone was only an observation/reward hint; the policy could still
# keep 80 km/h when target_speed dropped to ~20 km/h. This shield converts
# throttle into braking when the car is clearly overspeeding near a wall or
# tight curve, while preserving/forcing steering away from the closest wall.
ACTION_SHIELD_ENABLED = True
ACTION_SHIELD_OVERSPEED_MPS = 3.0          # ~7.2 km/h sobre target: inicia intervención
ACTION_SHIELD_HARD_OVERSPEED_MPS = 5.8     # ~16.2 km/h sobre target: intervención fuerte
ACTION_SHIELD_WALL_DANGER = 0.36
ACTION_SHIELD_CURVE_AHEAD = 0.40
ACTION_SHIELD_LOW_TARGET_SPEED_MPS = 15.0  # ~39.6 km/h; includes 20 km/h hairpins
ACTION_SHIELD_EDGE_RATIO = 0.82
ACTION_SHIELD_SIDE_MARGIN_M = 1.4
ACTION_SHIELD_PENALTY = 0.08
ACTION_SHIELD_THROTTLE_PENALTY = 0.16

# V10.3: steering away from wall reward shaping.
WALL_AWAY_STEER_REWARD = 0.13
WALL_INTO_STEER_PENALTY = 0.22
WALL_SIDE_IMBALANCE_START_M = 1.8


# V10.6: liberar velocidad en curvas abiertas.
# V10.5 subió mucho el wall danger y eso ayuda en horquillas, pero en curvas
# abiertas los sensores laterales pueden ver pared cerca y bajar el target de
# forma innecesaria. Estas constantes reducen el peligro efectivo SOLO cuando
# el plan de curva permite alta velocidad y hay margen frontal/lateral.
OPEN_CURVE_UNLOCK_ENABLED = True
OPEN_CURVE_RAW_TARGET_MIN_MPS = 42.0      # ~151 km/h: desde aquí puede considerarse curva abierta
OPEN_CURVE_FRONT_CLEAR_M = 24.0           # si hay pared frontal más cerca, no se libera velocidad
OPEN_CURVE_EDGE_RELIEF_RATIO = 0.82       # si va más pegado que esto, no se libera
OPEN_CURVE_DANGER_RELIEF = 0.72           # reduce wall_danger efectivo en curvas abiertas
OPEN_CURVE_MIN_TARGET_SPEED_MPS = 42.0    # ~137 km/h: piso de target si la curva es abierta
OPEN_CURVE_SHIELD_DANGER_MULT = 0.45      # shield menos nervioso en curvas abiertas
OPEN_CURVE_REWARD_SPEED_BOOST = 0.30
OPEN_CURVE_THROTTLE_REWARD = 0.22
OPEN_CURVE_BRAKE_PENALTY = 0.38
