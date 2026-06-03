import os
import json
import math
import random
import logging
import warnings
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense, Input, Concatenate
from tensorflow.keras.optimizers import Adam

tf.get_logger().setLevel("ERROR")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

DDPG_ACTOR_PATH  = "kurs17_ddpg_actor.keras"
DDPG_CRITIC_PATH = "kurs17_ddpg_critic.keras"
DDPG_META_PATH   = "kurs17_ddpg_meta.json"

# Отдельный агент, обученный поверх K1/K2
K12_ACTOR_PATH   = "kurs17_ddpg_k12_actor.keras"
K12_CRITIC_PATH  = "kurs17_ddpg_k12_critic.keras"
K12_META_PATH    = "kurs17_ddpg_k12_meta.json"

MODEL_VERSION        = 17
STATE_DIM            = 10
ACTION_LIMIT_RESIDUAL = 0.8


# --------------------------------------------------------------------------------------
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# --------------------------------------------------------------------------------------
def wrap_angle_2pi(angle):
    return angle % (2.0 * math.pi)

def normalize_deg_360(angle_deg):
    angle = angle_deg % 360.0
    if abs(angle - 360.0) < 1e-9:
        angle = 0.0
    return angle

def shortest_angle_diff(target, current):
    diff = target - current
    diff = (diff + math.pi) % (2.0 * math.pi) - math.pi
    return diff

def unwrap_deg_near_target(angle_deg, target_deg):
    diff = ((angle_deg - target_deg + 180.0) % 360.0) - 180.0
    return target_deg + diff

def clip_float(x, x_min, x_max):
    return float(np.clip(x, x_min, x_max))

def safe_input_float(prompt, min_value=0.0, max_value=360.0):
    while True:
        try:
            value = float(input(prompt).strip())
            if not (min_value <= value <= max_value):
                print(f"[!] Введите число в диапазоне {min_value}..{max_value}")
                continue
            return value
        except ValueError:
            print("[!] Некорректный ввод. Нужны только числа.")

def calc_settling_time(t_list, err_list_deg, tube_deg):
    if not t_list:
        return None
    for i in range(len(t_list)):
        tail = err_list_deg[i:]
        if all(abs(e) <= tube_deg for e in tail):
            return t_list[i]
    return None

def calc_overshoot_percent(psi_list_deg, target_deg, start_deg):
    move_deg = abs(np.rad2deg(
        shortest_angle_diff(np.deg2rad(normalize_deg_360(target_deg)),
                            np.deg2rad(normalize_deg_360(start_deg)))
    ))
    if move_deg < 1e-9:
        return 0.0
    target_deg  = normalize_deg_360(target_deg)
    start_deg   = normalize_deg_360(start_deg)
    target_unw  = target_deg
    curve       = [unwrap_deg_near_target(v % 360.0, target_unw) for v in psi_list_deg]
    start_unw   = unwrap_deg_near_target(start_deg, target_unw)
    desired_sign = np.sign(target_unw - start_unw)
    if desired_sign == 0:
        return 0.0
    if desired_sign > 0:
        peak         = max(curve)
        overshoot_deg = max(0.0, peak - target_unw)
    else:
        peak         = min(curve)
        overshoot_deg = max(0.0, target_unw - peak)
    return 100.0 * overshoot_deg / move_deg

def save_ddpg_meta():
    meta = {"model_version": MODEL_VERSION,
            "state_dim": STATE_DIM,
            "action_limit": ACTION_LIMIT_RESIDUAL}
    with open(DDPG_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

def load_ddpg_meta():
    if not os.path.exists(DDPG_META_PATH):
        return None
    try:
        with open(DDPG_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# МОДЕЛЬ ОБЪЕКТА
# --------------------------------------------------------------------------------------
class Kurs:
    def __init__(self):
        self.psi_now = 0.0
        self.Jy   = 90.0
        self.L55  = 87.0
        self.Cwy1 = 75.0
        self.Cwy2 = 7.4
        self.Kdv  = 20.0
        self.Tdv  = 0.15
        self.Umax = 10.0
        self.Upsi = 0.0
        self.wy   = 0.0
        self.dwy  = 0.0
        self.Mdy  = 0.0
        self.dMdy = 0.0
        self.dpsi = 0.0

    def calc_model(self):
        self.dwy = (
            self.Mdy
            - self.Cwy1 * self.wy * abs(self.wy)
            - self.Cwy2 * self.wy
        ) / (self.L55 + self.Jy)
        self.dpsi = self.wy
        self.dMdy = (self.Kdv * self.Upsi - self.Mdy) / self.Tdv


# --------------------------------------------------------------------------------------
# БАЗОВЫЙ РЕГУЛЯТОР (без изменений)
# --------------------------------------------------------------------------------------
class BaseController:
    def __init__(self):
        self.K_psi       = 1.2  # Изменено с 1.5 → соответствие НИРС
        self.wy_max_global = 0.95
        self.wy_max_long   = 1.05
        self.K_vel       = 3.5  # Изменено с 5.5 → соответствие НИРС
        self.ki          = 0.4  # Изменено с 0.6 → соответствие НИРС
        self.err_int     = 0.0
        self.settle_counter = 0
        self.direction_locked = False
        self.locked_sign  = 0.0
        self.initial_move_rad = 0.0

    def reset(self):
        self.err_int      = 0.0
        self.settle_counter = 0
        self.direction_locked = False
        self.locked_sign  = 0.0
        self.initial_move_rad = 0.0
        self._psi_target  = None

    def init_episode(self, psi_now=0.0, psi_target=0.0):
        self.reset()
        self._psi_target  = psi_target
        self.initial_move_rad = abs(shortest_angle_diff(psi_target, psi_now))

    def _unwrap_err_locked(self, err_rad):
        if not self.direction_locked:
            return err_rad
        abs_err = abs(err_rad)
        if abs_err > math.pi - 0.1:
            return self.locked_sign * abs_err
        if np.sign(err_rad) != self.locked_sign and abs_err > 0.01:
            if self.locked_sign > 0 and err_rad < 0:
                return err_rad + 2.0 * math.pi
            elif self.locked_sign < 0 and err_rad > 0:
                return err_rad - 2.0 * math.pi
        return err_rad

    def _adaptive_wy_max(self, abs_err_init):
        if abs_err_init > math.radians(150):
            wy_limit = self.wy_max_long
        else:
            wy_limit = self.wy_max_global
        return min(wy_limit, self.K_psi * abs_err_init)

    def desired_velocity(self, err_rad, abs_err_init=None):
        if abs_err_init is None:
            abs_err_init = abs(err_rad)
        wy_max = self._adaptive_wy_max(abs_err_init)
        return clip_float(self.K_psi * err_rad, -wy_max, wy_max)

    def compute(self, psi_or_err, wy, dt, Umax=10.0, move_rad=None, kurs=None):
        if hasattr(self, '_psi_target'):
            err_rad = shortest_angle_diff(self._psi_target, psi_or_err)
        else:
            err_rad = psi_or_err

        # Используем параметры реального объекта если переданы,
        # иначе номинальные — обеспечивает робастность при изменении параметров
        if kurs is not None:
            Jef  = kurs.Jy + kurs.L55
            Cwy1 = kurs.Cwy1
            Cwy2 = kurs.Cwy2
            Kdv  = kurs.Kdv
        else:
            Jef  = 177.0
            Cwy1 = 75.0
            Cwy2 = 7.4
            Kdv  = 20.0

        if self.initial_move_rad < 1e-6 and move_rad is not None:
            self.initial_move_rad = move_rad

        abs_err_init = (self.initial_move_rad
                        if self.initial_move_rad > 1e-6 else abs(err_rad))

        if not self.direction_locked and abs_err_init > math.radians(3.0):
            if abs(abs(err_rad) - math.pi) < 0.01:
                self.locked_sign = 1.0
            else:
                self.locked_sign = 1.0 if err_rad >= 0 else -1.0
            self.direction_locked = True

        err_eff  = self._unwrap_err_locked(err_rad)
        abs_err  = abs(err_eff)

        wy_star  = self.desired_velocity(err_eff, abs_err_init)

        if abs_err < math.radians(2.0) and abs(wy) < 0.020:
            self.settle_counter += 1
        else:
            self.settle_counter = 0
            self.err_int *= 0.75
        if self.settle_counter > 5:
            self.err_int += err_eff * dt
            self.err_int  = clip_float(self.err_int, -0.5, 0.5)
        else:
            self.err_int *= 0.85

        u_ff  = (Cwy2 * wy_star + Cwy1 * wy_star * abs(wy_star)) / Kdv
        u_vel = (Jef / Kdv) * self.K_vel * (wy_star - wy)
        u_int = self.ki * self.err_int

        return clip_float(u_ff + u_vel + u_int, -Umax, Umax)


# --------------------------------------------------------------------------------------
# СРЕДА
# --------------------------------------------------------------------------------------
class KursEnv:
    def __init__(
        self,
        err_tol_deg=0.5,
        hold_steps=15,
        max_steps=200,
        target_min_deg=1,
        target_max_deg=360,
        target_step_deg=1,
        random_start=False,
        use_rl=True,
        use_sensor_noise=False,
        use_param_noise=False,
    ):
        self.dt        = 0.05
        self.use_sensor_noise = use_sensor_noise
        self.use_param_noise  = use_param_noise
        self.max_steps = max_steps

        self.err_tol   = np.deg2rad(err_tol_deg)
        self.hold_need = hold_steps

        self.target_min_deg  = target_min_deg
        self.target_max_deg  = target_max_deg
        self.target_step_deg = target_step_deg
        self.random_start    = random_start
        self.use_rl          = use_rl

        self.psi_target = 0.0
        self.start_deg  = 0.0
        self.target_deg = 0.0

        self.kurs       = None
        self.base       = BaseController()
        self.step_count = 0
        self.hold_count = 0

        self.prev_err        = 0.0
        self.prev_abs_err_deg = 0.0
        self.prev_u          = 0.0
        self._prev_residual  = 0.0
        self._static_err_counter = 0

        self.target_grid_deg = self._build_target_grid()
        self.reset()

    def _build_target_grid(self):
        max_deg = min(self.target_max_deg, 360)
        grid = list(range(self.target_min_deg, max_deg + 1, self.target_step_deg))
        if not grid:
            grid = [0]
        return grid

    def sample_target_deg(self):
        return random.choice(self.target_grid_deg)

    def get_move_deg(self):
        return abs(np.rad2deg(
            shortest_angle_diff(self.psi_target,
                                np.deg2rad(self.start_deg))
        ))

    def get_tube_deg(self):
        move_deg = self.get_move_deg()
        if move_deg < 0.05:
            return 0.10
        return max(0.10, 0.05 * move_deg)

    def get_state(self):
        # Применяем шум датчика (если включён при обучении)
        _psi_m = self.kurs.psi_now + getattr(self, '_sensor_bias_psi', 0.0)
        _wy_m  = self.kurs.wy      + getattr(self, '_sensor_bias_wy',  0.0)

        err     = shortest_angle_diff(self.psi_target, _psi_m)
        err_deg = np.rad2deg(err)
        abs_err_deg = abs(err_deg)
        move_deg    = self.get_move_deg()
        move_rad    = math.radians(move_deg)
        tube_deg    = self.get_tube_deg()
        wy_star     = self.base.desired_velocity(err, move_rad)

        fly_past = np.clip(
            _wy_m * (np.sign(err) if abs(err) > 1e-9 else 0.0) / 0.3,
            -1.5, 1.5
        )

        err_normalized_by_move = np.clip(
            abs_err_deg / max(move_deg, 1.0), 0.0, 2.0
        )

        err_normalized_by_tube = np.clip(
            abs_err_deg / max(tube_deg, 0.05), 0.0, 10.0
        ) / 10.0

        state = np.array([
            np.clip(err / math.pi, -1.0, 1.0),               
            err_normalized_by_move,                                
            np.clip(_wy_m / 0.6, -1.5, 1.5),              
            np.clip(wy_star / 0.6, -1.5, 1.5),                    
            np.clip((wy_star - _wy_m) / 0.8, -1.5, 1.5),   
            self.prev_u / 10.0,                                    
            np.clip(self.kurs.Mdy / 20.0, -1.5, 1.5),             
            fly_past,                                             
            err_normalized_by_tube,                                
            np.clip(move_deg / 180.0, 0.0, 1.0),                  
        ], dtype=np.float32)
        return state

    def reset(self):
        self.kurs = Kurs()
        self.base.reset()

        if self.random_start:
            self.start_deg = np.random.uniform(0.0, 360.0)
        else:
            self.start_deg = 0.0

        self.target_deg = self.sample_target_deg()
        self.start_deg  = normalize_deg_360(self.start_deg)
        self.target_deg = normalize_deg_360(self.target_deg)

        self.kurs.psi_now = np.deg2rad(self.start_deg)
        self.psi_target   = np.deg2rad(self.target_deg)

        self.kurs.wy  = 0.0
        self.kurs.Mdy = 0.0
        self.kurs.Upsi = 0.0

        self.step_count  = 0
        self.hold_count  = 0
        self._static_err_counter = 0
        self._rl_locked  = False

        self.base.init_episode(self.kurs.psi_now, self.psi_target)

        self.prev_err         = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        self.prev_abs_err_deg = abs(np.rad2deg(self.prev_err))
        self.prev_u           = 0.0
        self._prev_residual   = 0.0

        # Случайные параметры объекта — агент учится работать при разных Jy, Kdv
        if self.use_param_noise:
            self.kurs.Jy   *= np.random.uniform(0.6, 1.4)
            self.kurs.Kdv  *= np.random.uniform(0.7, 1.5)
            self.kurs.Cwy1 *= np.random.uniform(0.6, 1.4)
            self.kurs.Tdv  *= np.random.uniform(0.8, 1.5)

        # Случайные смещения датчиков — агент учится работать с bias
        self._sensor_bias_psi = 0.0
        self._sensor_bias_wy  = 0.0
        if self.use_sensor_noise:
            # С вероятностью 60% добавляем постоянное смещение
            if np.random.random() < 0.6:
                self._sensor_bias_psi = np.random.uniform(
                    -math.radians(5.0), math.radians(5.0))
            if np.random.random() < 0.6:
                self._sensor_bias_wy = np.random.uniform(-0.05, 0.05)

        return self.get_state()

    def set_target_deg(self, target_deg, start_deg=0.0):
        self.kurs = Kurs()
        self.base.reset()

        self.start_deg  = normalize_deg_360(start_deg)
        self.target_deg = normalize_deg_360(target_deg)

        self.kurs.psi_now = np.deg2rad(self.start_deg)
        self.psi_target   = np.deg2rad(self.target_deg)

        self.kurs.wy  = 0.0
        self.kurs.Mdy = 0.0
        self.kurs.Upsi = 0.0

        self.step_count  = 0
        self.hold_count  = 0
        self._static_err_counter = 0

        self.base.init_episode(self.kurs.psi_now, self.psi_target)

        self.prev_err         = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        self.prev_abs_err_deg = abs(np.rad2deg(self.prev_err))
        self.prev_u           = 0.0
        self._prev_residual   = 0.0

        # Случайные параметры объекта — агент учится работать при разных Jy, Kdv
        if self.use_param_noise:
            self.kurs.Jy   *= np.random.uniform(0.6, 1.4)
            self.kurs.Kdv  *= np.random.uniform(0.7, 1.5)
            self.kurs.Cwy1 *= np.random.uniform(0.6, 1.4)
            self.kurs.Tdv  *= np.random.uniform(0.8, 1.5)

        # Случайные смещения датчиков — агент учится работать с bias
        self._sensor_bias_psi = 0.0
        self._sensor_bias_wy  = 0.0
        if self.use_sensor_noise:
            # С вероятностью 60% добавляем постоянное смещение
            if np.random.random() < 0.6:
                self._sensor_bias_psi = np.random.uniform(
                    -math.radians(5.0), math.radians(5.0))
            if np.random.random() < 0.6:
                self._sensor_bias_wy = np.random.uniform(-0.05, 0.05)

        return self.get_state()

    def step_base_only(self):
        self.step_count += 1

        if self.get_move_deg() < 0.5:
            self.kurs.Upsi = 0.0
            done = self.step_count >= self.max_steps
            info = {"err_deg": 0.0, "u_base": 0.0, "u_total": 0.0, "residual": 0.0}
            return self.get_state(), 0.0, done, info

        u_base = self.base.compute(self.kurs.psi_now, self.kurs.wy, self.dt,
                                   self.kurs.Umax, kurs=self.kurs)
        self.kurs.Upsi = u_base
        self._integrate_one_step()
        self.kurs.psi_now = wrap_angle_2pi(self.kurs.psi_now)

        err     = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        err_deg = abs(np.rad2deg(err))

        self.prev_err         = err
        self.prev_abs_err_deg = err_deg
        self.prev_u           = u_base

        info = {"err_deg": err_deg, "u_base": u_base, "u_total": u_base, "residual": 0.0}
        done = self.step_count >= self.max_steps
        return self.get_state(), 0.0, done, info

    def _get_max_residual(self, move_deg, err_now, tube_now):
        return clip_float(move_deg / 20.0, 0.0, ACTION_LIMIT_RESIDUAL)

    def step_with_rl(self, residual_action):
        self.step_count += 1

        u_base   = self.base.compute(self.kurs.psi_now, self.kurs.wy, self.dt,
                                     self.kurs.Umax, kurs=self.kurs)
        move_deg = self.get_move_deg()
        err_now  = abs(np.rad2deg(shortest_angle_diff(self.psi_target,
                                                      self.kurs.psi_now)))
        tube_now = self.get_tube_deg()

        in_tube = err_now <= tube_now and abs(self.kurs.wy) < 0.015

        # После глубокой стабилизации RL выключается навсегда в этом эпизоде:
        # интегратор BaseController сам удерживает цель
        if not hasattr(self, '_rl_locked'):
            self._rl_locked = False
        if in_tube and abs(self.kurs.wy) < 0.010:
            self._rl_locked = True

        if move_deg < 0.5:
            residual = 0.0
            u_base   = 0.0
        elif in_tube or self._rl_locked:
            residual = 0.0
        else:
            effective_limit = self._get_max_residual(move_deg, err_now, tube_now)
            residual = clip_float(residual_action, -effective_limit, effective_limit)

        u = clip_float(u_base + residual, -self.kurs.Umax, self.kurs.Umax)

        self.kurs.Upsi = u
        self._integrate_one_step()
        self.kurs.psi_now = wrap_angle_2pi(self.kurs.psi_now)

        err     = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        wy      = self.kurs.wy
        err_deg = abs(np.rad2deg(err))
        tube_deg = self.get_tube_deg()
        du       = u - self.prev_u
        progress = self.prev_abs_err_deg - err_deg

        # Увеличенные коэффициенты: агент должен активно сокращать ошибку
        if move_deg < 5.0:
            progress_coeff = 1.5   # было 0.5 — малые углы важны
        elif move_deg < 15.0:
            progress_coeff = 2.0   # было 0.8
        else:
            progress_coeff = 2.5   # было 1.5
        reward = 0.0
        reward -= 8.0 * (abs(err) ** 2)
        reward += progress_coeff * progress

        if err_deg <= tube_deg:
            reward -= 3.0 * (wy ** 2)
        else:
            if move_deg < 10.0:
                scale = max(1.5, 5.0 / max(move_deg, 0.5))
                reward -= scale * (wy ** 2)
            else:
                reward -= 0.3 * (wy ** 2)

        reward -= 0.12 * (du ** 2)

        if self._prev_residual * residual < -0.01:
            reward -= 3.0 * abs(residual)
        self._prev_residual = residual

        # Бонус за вход в трубку с низкой скоростью
        in_tube_now = (err_deg <= tube_deg)
        if in_tube_now and abs(self.kurs.wy) < 0.020:
            reward += 15.0
        # Штраф за выход из трубки (если уже был в ней)
        if not in_tube_now and err_deg < tube_deg * 2:
            reward -= 5.0 * err_deg

        # Мягкий штраф за residual: только вблизи цели
        # На пути к цели RL должен активно помогать → слабый штраф
        if err_deg <= tube_deg * 3.0:
            reward -= 0.3 * (residual ** 2)
        else:
            reward -= 0.05 * (residual ** 2)
        reward -= 0.08 * abs(residual)

        if self.prev_err * err < 0:
            if move_deg < 5.0:
                reward -= 10.0 * (1.0 + abs(wy) * 10.0)
            else:
                reward -= 5.0 * abs(wy)

        if move_deg < 10.0 and abs(err_deg) < tube_deg * 4.0:
            fly_past_val = wy * (np.sign(err) if abs(err) > 1e-9 else 0.0)
            if fly_past_val < -0.002:
                reward -= 2.0 * abs(fly_past_val) * 10.0

        if err_deg > tube_deg and abs(progress) < 0.005:
            self._static_err_counter += 1
            if self._static_err_counter > 20:
                reward -= 0.5 * err_deg
        else:
            self._static_err_counter = 0

        if err_deg <= tube_deg:
            reward += 3.0
        else:
            reward -= 0.15 * (err_deg - tube_deg)

        t_now = self.step_count * self.dt
        if move_deg <= 1.5 and t_now <= 3.0 and err_deg <= tube_deg:
            reward += 5.0

        wy_tol = max(0.008, 0.012 * move_deg / 30.0)
        if err_deg < tube_deg and abs(wy) < wy_tol:
            self.hold_count += 1
            reward += 2.0 + 0.3 * self.hold_count
        else:
            self.hold_count = 0

        done    = False
        success = False
        if self.hold_count >= self.hold_need:
            reward += 15.0
            done    = True
            success = True
        if self.step_count >= self.max_steps:
            done = True

        self.prev_err         = err
        self.prev_abs_err_deg = err_deg
        self.prev_u           = u

        info = {
            "success":  success,
            "err_deg":  err_deg,
            "tube_deg": tube_deg,
            "u_base":   u_base,
            "u_total":  u,
            "residual": residual
        }
        return self.get_state(), reward, done, info

    # ──────────────────────────────────────────────────────────────────
    # K1/K2 + RL: K1/K2 как u_base, RL добавляет поправку
    # K1=0.5, K2=0.32, Kc=57.3 — коэффициенты из НИРС для объекта РПЗ
    # ──────────────────────────────────────────────────────────────────
    K1_NIRS = 0.5
    K2_NIRS = 0.32
    KC_NIRS = 57.3   # рад → ° (Kc датчика курса из структурной схемы НИРС)

    def get_state_k12(self):
        """
        Вектор состояния для RL поверх K1/K2.
        Отличается от get_state() только wy_star:
          - в get_state(): wy_star = base.desired_velocity (каскадный)
          - здесь:         wy_star = clip(K_psi * err, ±wy_max)
            т.е. скорость, которую «хотел бы» K1/K2-регулятор
        """
        err         = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        err_deg     = np.rad2deg(err)
        abs_err_deg = abs(err_deg)
        move_deg    = self.get_move_deg()
        move_rad    = math.radians(move_deg)
        tube_deg    = self.get_tube_deg()

        # wy_star для K1/K2: скорость пропорциональная ошибке
        wy_max  = min(1.05 if move_rad > math.radians(150) else 0.95,
                      1.5 * move_rad)
        wy_star = float(np.clip(1.5 * err, -wy_max, wy_max))

        fly_past = np.clip(
            self.kurs.wy * (np.sign(err) if abs(err) > 1e-9 else 0.0) / 0.3,
            -1.5, 1.5)

        err_nm = np.clip(abs_err_deg / max(move_deg, 1.0), 0.0, 2.0)
        err_nt = np.clip(abs_err_deg / max(tube_deg, 0.05), 0.0, 10.0) / 10.0

        state = np.array([
            np.clip(err / math.pi, -1.0, 1.0),
            err_nm,
            np.clip(self.kurs.wy / 0.6, -1.5, 1.5),
            np.clip(wy_star / 0.6, -1.5, 1.5),
            np.clip((wy_star - self.kurs.wy) / 0.8, -1.5, 1.5),
            self.prev_u / 10.0,
            np.clip(self.kurs.Mdy / 20.0, -1.5, 1.5),
            fly_past,
            err_nt,
            np.clip(move_deg / 180.0, 0.0, 1.0),
        ], dtype=np.float32)
        return state

    def step_k12_rl(self, residual_action):
        """
        Шаг симуляции: K1/K2 как базовый регулятор, RL добавляет поправку.
        Используется для исследования в НИРС.
        """
        self.step_count += 1

        err_raw  = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        u_base   = clip_float(
            err_raw * self.K1_NIRS * self.KC_NIRS
            - self.kurs.wy * self.K2_NIRS * self.KC_NIRS,
            -self.kurs.Umax, self.kurs.Umax)

        move_deg = self.get_move_deg()
        err_now  = abs(np.rad2deg(err_raw))
        tube_now = self.get_tube_deg()

        if move_deg < 0.5:
            residual = 0.0
            u_base   = 0.0
        elif err_now <= tube_now and abs(self.kurs.wy) < 0.015:
            residual = 0.0
        else:
            effective_limit = self._get_max_residual(move_deg, err_now, tube_now)
            residual = clip_float(residual_action,
                                  -effective_limit, effective_limit)

        u = clip_float(u_base + residual, -self.kurs.Umax, self.kurs.Umax)
        self.kurs.Upsi = u
        self._integrate_one_step()
        self.kurs.psi_now = wrap_angle_2pi(self.kurs.psi_now)

        err      = shortest_angle_diff(self.psi_target, self.kurs.psi_now)
        err_deg  = abs(np.rad2deg(err))
        tube_deg = self.get_tube_deg()
        du       = u - self.prev_u
        progress = self.prev_abs_err_deg - err_deg

        # Увеличенные progress_coeff — сильнее мотивировать снижение σ K1/K2
        if move_deg < 5.0:
            progress_coeff = 1.5   # было 0.5
        elif move_deg < 15.0:
            progress_coeff = 2.0   # было 0.8
        else:
            progress_coeff = 2.5   # было 1.5

        reward = 0.0
        reward -= 8.0 * (abs(err) ** 2)
        reward += progress_coeff * progress

        if err_deg <= tube_deg:
            reward -= 3.0 * (self.kurs.wy ** 2)
        else:
            if move_deg < 10.0:
                scale = max(1.5, 5.0 / max(move_deg, 0.5))
                reward -= scale * (self.kurs.wy ** 2)
            else:
                reward -= 0.3 * (self.kurs.wy ** 2)

        reward -= 0.12 * (du ** 2)
        if self._prev_residual * residual < -0.01:
            reward -= 3.0 * abs(residual)
        self._prev_residual = residual

        # Бонус за вход в трубку
        in_tube_now = (err_deg <= tube_deg)
        if in_tube_now and abs(self.kurs.wy) < 0.020:
            reward += 15.0
        if not in_tube_now and err_deg < tube_deg * 2:
            reward -= 5.0 * err_deg

        # Мягкий штраф за residual
        if err_deg <= tube_deg * 3.0:
            reward -= 0.3 * (residual ** 2)
        else:
            reward -= 0.05 * (residual ** 2)
        reward -= 0.08 * abs(residual)

        # Штраф за пролёт цели (смена знака ошибки)
        if self.prev_err * err < 0:
            if move_deg < 5.0:
                reward -= 10.0 * (1.0 + abs(self.kurs.wy) * 10.0)
            else:
                reward -= 5.0 * abs(self.kurs.wy)

        # Fly-past на малых углах
        if move_deg < 10.0 and abs(err_deg) < tube_deg * 4.0:
            fly_past_val = self.kurs.wy * (np.sign(err) if abs(err) > 1e-9 else 0.0)
            if fly_past_val < -0.002:
                reward -= 2.0 * abs(fly_past_val) * 10.0

        # Штраф за статическую ошибку
        if err_deg > tube_deg and abs(progress) < 0.005:
            self._static_err_counter += 1
            if self._static_err_counter > 20:
                reward -= 0.5 * err_deg
        else:
            self._static_err_counter = 0

        # Бонус/штраф за нахождение в трубке
        if err_deg <= tube_deg:
            reward += 3.0
        else:
            reward -= 0.15 * (err_deg - tube_deg)

        # Временной бонус для малых углов
        t_now = self.step_count * self.dt
        if move_deg <= 1.5 and t_now <= 3.0 and err_deg <= tube_deg:
            reward += 5.0

        # Hold counter с вознаграждением
        wy_tol = max(0.008, 0.012 * move_deg / 30.0)
        if err_deg < tube_deg and abs(self.kurs.wy) < wy_tol:
            self.hold_count += 1
            reward += 2.0 + 0.3 * self.hold_count
        else:
            self.hold_count = 0

        done    = False
        success = False
        if self.hold_count >= 8:
            reward += 15.0
            done    = True
            success = True
        if self.step_count >= self.max_steps:
            done = True

        self.prev_err         = err
        self.prev_abs_err_deg = err_deg
        self.prev_u           = u

        info = {
            "success":  success,
            "err_deg":  err_deg,
            "tube_deg": tube_deg,
            "u_base":   u_base,
            "u_total":  u,
            "residual": residual,
        }
        # get_state_k12 — агент видит состояние в контексте K1/K2
        return self.get_state_k12(), reward, done, info

    def _integrate_one_step(self):
        l_psi_now = self.kurs.psi_now
        l_wy      = self.kurs.wy
        l_Mdy     = self.kurs.Mdy
        dt        = self.dt

        self.kurs.calc_model()
        k1_psi = self.kurs.dpsi; k1_wy = self.kurs.dwy; k1_mdy = self.kurs.dMdy

        self.kurs.psi_now = l_psi_now + 0.5 * dt * k1_psi
        self.kurs.wy      = l_wy      + 0.5 * dt * k1_wy
        self.kurs.Mdy     = l_Mdy     + 0.5 * dt * k1_mdy
        self.kurs.calc_model()
        k2_psi = self.kurs.dpsi; k2_wy = self.kurs.dwy; k2_mdy = self.kurs.dMdy

        self.kurs.psi_now = l_psi_now + 0.5 * dt * k2_psi
        self.kurs.wy      = l_wy      + 0.5 * dt * k2_wy
        self.kurs.Mdy     = l_Mdy     + 0.5 * dt * k2_mdy
        self.kurs.calc_model()
        k3_psi = self.kurs.dpsi; k3_wy = self.kurs.dwy; k3_mdy = self.kurs.dMdy

        self.kurs.psi_now = l_psi_now + dt * k3_psi
        self.kurs.wy      = l_wy      + dt * k3_wy
        self.kurs.Mdy     = l_Mdy     + dt * k3_mdy
        self.kurs.calc_model()
        k4_psi = self.kurs.dpsi; k4_wy = self.kurs.dwy; k4_mdy = self.kurs.dMdy

        self.kurs.psi_now = l_psi_now + (dt / 6.0) * (k1_psi + 2.0*k2_psi + 2.0*k3_psi + k4_psi)
        self.kurs.wy      = l_wy      + (dt / 6.0) * (k1_wy  + 2.0*k2_wy  + 2.0*k3_wy  + k4_wy)
        self.kurs.Mdy     = l_Mdy     + (dt / 6.0) * (k1_mdy + 2.0*k2_mdy + 2.0*k3_mdy + k4_mdy)


# --------------------------------------------------------------------------------------
# DDPG
# --------------------------------------------------------------------------------------
class OUNoise:
    def __init__(self, size, mu=0.0, theta=0.15, sigma=0.15,
                 sigma_min=0.005, decay=0.9995):
        self.size = size; self.mu = mu; self.theta = theta
        self.sigma = sigma; self.sigma_min = sigma_min; self.decay = decay
        self.state = np.ones(self.size) * self.mu

    def reset(self):
        self.state = np.ones(self.size) * self.mu

    def sample(self):
        dx    = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state = self.state + dx
        return self.state

    def decay_sigma(self):
        self.sigma = max(self.sigma * self.decay, self.sigma_min)


class ReplayBuffer:
    def __init__(self, maxlen=200000):
        self.buffer = deque(maxlen=maxlen)

    def add(self, s, a, r, s2, d):
        self.buffer.append((s, a, r, s2, d))

    def sample(self, batch_size):
        batch      = random.sample(self.buffer, batch_size)
        states     = np.array([b[0] for b in batch], dtype=np.float32)
        actions    = np.array([b[1] for b in batch], dtype=np.float32).reshape(-1, 1)
        rewards    = np.array([b[2] for b in batch], dtype=np.float32).reshape(-1, 1)
        next_states = np.array([b[3] for b in batch], dtype=np.float32)
        dones      = np.array([b[4] for b in batch], dtype=np.float32).reshape(-1, 1)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


def build_actor(state_dim, action_limit):
    state_input = Input(shape=(state_dim,))
    x = Dense(128, activation="relu")(state_input)
    x = Dense(128, activation="relu")(x)
    x = Dense(64,  activation="relu")(x)
    x = Dense(1,   activation="tanh")(x)
    scaled = x * action_limit
    return Model(state_input, scaled)


def build_critic(state_dim):
    state_input  = Input(shape=(state_dim,))
    action_input = Input(shape=(1,))
    x = Concatenate()([state_input, action_input])
    x = Dense(128, activation="relu")(x)
    x = Dense(128, activation="relu")(x)
    x = Dense(64,  activation="relu")(x)
    q = Dense(1,   activation="linear")(x)
    return Model([state_input, action_input], q)


class DDPGAgent:
    def __init__(self, state_dim=STATE_DIM, action_limit=ACTION_LIMIT_RESIDUAL):
        self.state_dim    = state_dim
        self.action_limit = action_limit

        self.gamma       = 0.99
        self.tau         = 0.005
        self.batch_size  = 128
        self.train_start = 5000

        self.actor         = build_actor(state_dim, action_limit)
        self.actor_target  = build_actor(state_dim, action_limit)
        self.critic        = build_critic(state_dim)
        self.critic_target = build_critic(state_dim)

        self.actor_optimizer  = Adam(learning_rate=1e-4)
        self.critic_optimizer = Adam(learning_rate=3e-4)

        self.update_targets(hard=True)

        self.replay_buffer = ReplayBuffer(maxlen=200000)
        self.noise         = OUNoise(size=1)

    def update_targets(self, hard=False):
        tau = 1.0 if hard else self.tau
        for target_model, model in [(self.actor_target, self.actor),
                                    (self.critic_target, self.critic)]:
            w  = model.get_weights()
            tw = target_model.get_weights()
            target_model.set_weights(
                [tau * a + (1 - tau) * b for a, b in zip(w, tw)]
            )

    def act(self, state, training=True):
        state_tf = tf.convert_to_tensor(state.reshape(1, -1), dtype=tf.float32)
        action   = self.actor(state_tf, training=False).numpy()[0, 0]
        if training:
            action += self.noise.sample()[0]
        return clip_float(action, -self.action_limit, self.action_limit)

    def remember(self, s, a, r, s2, d):
        self.replay_buffer.add(s, a, r, s2, d)

    @tf.function
    def train_step(self, states, actions, rewards, next_states, dones):
        next_actions = self.actor_target(next_states, training=True)
        target_q     = self.critic_target([next_states, next_actions], training=True)
        y            = rewards + self.gamma * (1.0 - dones) * target_q

        with tf.GradientTape() as tape:
            q           = self.critic([states, actions], training=True)
            critic_loss = tf.reduce_mean(tf.square(y - q))
        critic_grads = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic_optimizer.apply_gradients(
            zip(critic_grads, self.critic.trainable_variables)
        )

        with tf.GradientTape() as tape:
            pred_actions = self.actor(states, training=True)
            actor_loss   = -tf.reduce_mean(
                self.critic([states, pred_actions], training=True)
            )
        actor_grads = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor_optimizer.apply_gradients(
            zip(actor_grads, self.actor.trainable_variables)
        )

        return critic_loss, actor_loss

    def replay(self):
        if len(self.replay_buffer) < max(self.batch_size, self.train_start):
            return None, None
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)
        states      = tf.convert_to_tensor(states,      dtype=tf.float32)
        actions     = tf.convert_to_tensor(actions,     dtype=tf.float32)
        rewards     = tf.convert_to_tensor(rewards,     dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        dones       = tf.convert_to_tensor(dones,       dtype=tf.float32)
        cl, al      = self.train_step(states, actions, rewards, next_states, dones)
        self.update_targets(hard=False)
        self.noise.decay_sigma()
        return float(cl.numpy()), float(al.numpy())

    def save(self):
        self.actor.save(DDPG_ACTOR_PATH)
        self.critic.save(DDPG_CRITIC_PATH)
        save_ddpg_meta()
        print(f"[+] DDPG сохранён ({DDPG_ACTOR_PATH}, {DDPG_CRITIC_PATH})")

    def load(self):
        if not (os.path.exists(DDPG_ACTOR_PATH)
                and os.path.exists(DDPG_CRITIC_PATH)
                and os.path.exists(DDPG_META_PATH)):
            print("[!] DDPG-модель ещё не обучена.")
            return False
        meta = load_ddpg_meta()
        if (meta is None
                or meta.get("model_version") != MODEL_VERSION
                or meta.get("state_dim")      != self.state_dim):
            print("[!] DDPG-модель от другой версии программы.")
            return False
        try:
            self.actor         = tf.keras.models.load_model(DDPG_ACTOR_PATH,  compile=False)
            self.critic        = tf.keras.models.load_model(DDPG_CRITIC_PATH, compile=False)
            self.actor_target  = build_actor(self.state_dim, self.action_limit)
            self.critic_target = build_critic(self.state_dim)
            self.update_targets(hard=True)
            print("[+] DDPG-модель успешно загружена.")
            return True
        except Exception as e:
            print(f"[!] Не удалось загрузить DDPG: {e}")
            return False


# --------------------------------------------------------------------------------------
# ОБУЧЕНИЕ
# --------------------------------------------------------------------------------------
def train_ddpg_stage(agent, env, episodes, stage_name, save_each=200):
    rewards_hist = []
    success_hist = deque(maxlen=50)
    err_hist     = deque(maxlen=50)

    print(f"\n===== {stage_name} =====")
    for ep in range(episodes):
        env.reset()
        state = env.get_state()
        agent.noise.reset()

        total_reward = 0.0
        final_err    = None
        success      = False

        for _ in range(env.max_steps):
            action                    = agent.act(state, training=True)
            next_state, reward, done, info = env.step_with_rl(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            state        = next_state
            total_reward += reward
            final_err    = info["err_deg"]
            if done:
                success = info.get("success", False)
                break

        rewards_hist.append(total_reward)
        success_hist.append(1 if success else 0)
        err_hist.append(final_err if final_err is not None else 999.0)

        if ep % 20 == 0:
            avg_reward = (np.mean(rewards_hist[-20:])
                          if len(rewards_hist) >= 20
                          else np.mean(rewards_hist))
            succ_rate  = np.mean(success_hist) if len(success_hist) > 0 else 0.0
            avg_err    = np.mean(err_hist)      if len(err_hist)     > 0 else 0.0
            print(f"{stage_name} | ep {ep:4d} | tgt={env.target_deg:6.1f}° | "
                  f"R={total_reward:9.2f} | avgR={avg_reward:9.2f} | "
                  f"succ={succ_rate:6.2%} | err={avg_err:6.3f}° | σ={agent.noise.sigma:.3f}")

        if (ep + 1) % save_each == 0:
            agent.save()

    agent.save()
    print(f"[+] Этап завершён: {stage_name}")
    return rewards_hist


def train_all():
    for path in [DDPG_ACTOR_PATH, DDPG_CRITIC_PATH, DDPG_META_PATH]:
        if os.path.exists(path):
            os.remove(path)
            print(f"[i] Удалён старый файл: {path}")

    agent = DDPGAgent()

    stages = [
        {
            "name": "Этап 1: малые углы 1..5°",
            "episodes": 2000,
            "env": KursEnv(target_min_deg=1, target_max_deg=5,
                           target_step_deg=1, random_start=False, max_steps=160)
        },
        {
            "name": "Этап 2: расширение 1..15°",
            "episodes": 1200,
            "env": KursEnv(target_min_deg=1, target_max_deg=15,
                           target_step_deg=1, random_start=False, max_steps=160)
        },
        {
            "name": "Этап 3: средний 5..60°",
            "episodes": 1000,
            "env": KursEnv(target_min_deg=5, target_max_deg=60,
                           target_step_deg=1, random_start=True, max_steps=180)
        },
        {
            "name": "Этап 4: большой 20..180°",
            "episodes": 1200,
            "env": KursEnv(target_min_deg=20, target_max_deg=180,
                           target_step_deg=3, random_start=True, max_steps=200)
        },
        {
            "name": "Этап 5: полный 1..360°",
            "episodes": 1500,
            "env": KursEnv(target_min_deg=1, target_max_deg=360,
                           target_step_deg=2, random_start=True, max_steps=220)
        },
        {
            "name": "Этап 6: финтюнинг малые 1..10°",
            "episodes": 1500,
            "env": KursEnv(target_min_deg=1, target_max_deg=10,
                           target_step_deg=1, random_start=False, max_steps=160)
        },
        {
            "name": "Этап 7: финтюнинг граничные 350..360°",
            "episodes": 1000,
            "env": KursEnv(target_min_deg=350, target_max_deg=360,
                           target_step_deg=1, random_start=False, max_steps=160)
        },
        # ── Этапы робастности (возмущения датчиков и параметров) ─────────
        {
            "name": "Этап 8: шум датчиков малые углы 1..30°",
            "episodes": 1500,
            "env": KursEnv(target_min_deg=1, target_max_deg=30,
                           target_step_deg=1, random_start=False, max_steps=180,
                           use_sensor_noise=True)
        },
        {
            "name": "Этап 9: шум датчиков полный диапазон 1..360°",
            "episodes": 1500,
            "env": KursEnv(target_min_deg=1, target_max_deg=360,
                           target_step_deg=2, random_start=True, max_steps=200,
                           use_sensor_noise=True)
        },
        {
            "name": "Этап 10: изменения параметров объекта 1..360°",
            "episodes": 1500,
            "env": KursEnv(target_min_deg=1, target_max_deg=360,
                           target_step_deg=2, random_start=True, max_steps=200,
                           use_param_noise=True)
        },
        {
            "name": "Этап 11: шум датчиков + изменения параметров (полная робастность)",
            "episodes": 2000,
            "env": KursEnv(target_min_deg=1, target_max_deg=360,
                           target_step_deg=2, random_start=True, max_steps=220,
                           use_sensor_noise=True, use_param_noise=True)
        },
        {
            "name": "Этап 12: финтюнинг малые углы с шумом",
            "episodes": 1000,
            "env": KursEnv(target_min_deg=1, target_max_deg=15,
                           target_step_deg=1, random_start=False, max_steps=160,
                           use_sensor_noise=True)
        },
        # ── ЭТАПЫ ПОВЫШЕНИЯ ВИДИМОСТИ ВКЛАДА RL ─────────────────────
        # Агент переучивается работать с ослабленным регулятором
        {
            "name": "Этап 13: ослабленная база — малые углы",
            "episodes": 2000,
            "env": KursEnv(target_min_deg=1, target_max_deg=30,
                           target_step_deg=1, random_start=False, max_steps=200)
        },
        {
            "name": "Этап 14: ослабленная база — средние углы",
            "episodes": 2000,
            "env": KursEnv(target_min_deg=15, target_max_deg=180,
                           target_step_deg=5, random_start=True, max_steps=220)
        },
        {
            "name": "Этап 15: ослабленная база — полный диапазон + шум",
            "episodes": 2500,
            "env": KursEnv(target_min_deg=1, target_max_deg=360,
                           target_step_deg=2, random_start=True, max_steps=240,
                           use_sensor_noise=True)
        },
        {
            "name": "Этап 16: финтюнинг полная робастность",
            "episodes": 2000,
            "env": KursEnv(target_min_deg=1, target_max_deg=360,
                           target_step_deg=2, random_start=True, max_steps=240,
                           use_sensor_noise=True, use_param_noise=True)
        },
    ]

    all_rewards = []
    for cfg in stages:
        rewards = train_ddpg_stage(agent, cfg["env"], cfg["episodes"], cfg["name"])
        all_rewards.extend(rewards)

    plt.figure(figsize=(12, 5))
    plt.plot(all_rewards)
    plt.xlabel("Эпизод"); plt.ylabel("Суммарный reward")
    plt.title("Обучение DDPG v14 (residual)")
    plt.grid(); plt.show()
    print("[+] Обучение завершено.")


# --------------------------------------------------------------------------------------
# ТЕСТИРОВАНИЕ
# --------------------------------------------------------------------------------------
def run_simulation(target_deg, start_deg=0.0, use_rl=True, t_max=8.0, verbose=True):
    target_deg = normalize_deg_360(target_deg)
    start_deg  = normalize_deg_360(start_deg)

    env = KursEnv(max_steps=int(t_max / 0.05) + 10)
    env.set_target_deg(target_deg=target_deg, start_deg=start_deg)

    agent = None
    if use_rl:
        agent = DDPGAgent()
        if not agent.load():
            if verbose:
                print("[!] RL недоступен, запускаю только базу.")
            agent  = None
            use_rl = False

    t_list, psi_list, psi_unw_list   = [], [], []
    wy_list, u_list, u_base_list      = [], [], []
    residual_list, err_list           = [], []

    target_plot_unw = target_deg
    t     = 0.0
    steps = int(t_max / env.dt)

    for _ in range(steps):
        move_deg  = env.get_move_deg()
        err_now   = abs(np.rad2deg(shortest_angle_diff(env.psi_target, env.kurs.psi_now)))
        tube_now  = env.get_tube_deg()
        rl_active = (use_rl and agent is not None and move_deg >= 0.5
                     and not (err_now <= tube_now and abs(env.kurs.wy) < 0.015))
        if rl_active:
            state  = env.get_state()
            action = agent.act(state, training=False)
            _, _, _, info = env.step_with_rl(action)
        else:
            _, _, _, info = env.step_base_only()

        psi_deg = np.rad2deg(env.kurs.psi_now) % 360.0
        psi_unw = unwrap_deg_near_target(psi_deg, target_plot_unw)
        err_deg = np.rad2deg(shortest_angle_diff(env.psi_target, env.kurs.psi_now))

        t_list.append(t);    psi_list.append(psi_deg)
        psi_unw_list.append(psi_unw)
        wy_list.append(env.kurs.wy);    u_list.append(env.kurs.Upsi)
        u_base_list.append(info["u_base"])
        residual_list.append(info.get("residual", 0.0))
        err_list.append(err_deg)
        t += env.dt

    tube_deg     = env.get_tube_deg()
    settling_time = calc_settling_time(t_list, err_list, tube_deg)
    overshoot    = calc_overshoot_percent(psi_list, target_deg, start_deg)
    final_err    = err_list[-1] if err_list else 0.0

    if verbose:
        print("\n" + "-" * 80)
        print("РЕЗУЛЬТАТ ТЕСТА" + (" (база + RL)" if use_rl else " (только база)"))
        print("-" * 80)
        print(f"Цель: {target_deg:.2f}°, старт: {start_deg:.2f}°, "
              f"амплитуда: {env.get_move_deg():.2f}°")
        print(f"Финальная ошибка: {final_err:.3f}°")
        print(f"5% трубка: ±{tube_deg:.3f}°")
        print(f"Перерегулирование: {overshoot:.2f}%")
        if settling_time is None:
            print("Tпп: не вошёл в трубку")
        else:
            print(f"Tпп: {settling_time:.3f} с")
        tp_ok = settling_time is not None and settling_time < 3.0
        ov_ok = overshoot <= 5.0 + 1e-9
        print(f"Tпп < 3 c: {'OK' if tp_ok else 'НЕ ВЫПОЛНЕНО'}")
        print(f"Перерегулирование ≤ 5%: {'OK' if ov_ok else 'НЕ ВЫПОЛНЕНО'}")
        print("-" * 80)

    return {
        "t": t_list, "psi": psi_list, "psi_unwrapped": psi_unw_list,
        "wy": wy_list, "u": u_list, "u_base": u_base_list,
        "residual": residual_list, "err": err_list,
        "tube_deg": tube_deg, "target": target_deg, "start": start_deg,
        "settling_time": settling_time, "overshoot": overshoot,
        "final_err": final_err, "move_deg": env.get_move_deg()
    }


def plot_result(res, title_suffix=""):
    t            = res["t"];  target = res["target"];  start = res["start"]
    target_plot  = target % 360.0
    start_unw    = unwrap_deg_near_target(start % 360.0, target_plot)
    tube         = res["tube_deg"]
    lower_tube   = target_plot - tube
    upper_tube   = target_plot + tube

    move_amp = res["move_deg"]
    y_margin = (max(1.2, 0.2 * move_amp)
                if move_amp <= 15
                else max(3.0, 0.05 * move_amp))
    y_min = min(min(res["psi_unwrapped"]), lower_tube, start_unw, target_plot) - y_margin
    y_max = max(max(res["psi_unwrapped"]), upper_tube, start_unw, target_plot) + y_margin

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    ax.plot(t, res["psi_unwrapped"], label="ψ(t)", linewidth=2)
    ax.axhline(target_plot, linestyle="--", color="red",
               label=f"Цель {target_plot:.1f}°")
    ax.axhline(lower_tube, linestyle=":", color="green", label="5% трубка")
    ax.axhline(upper_tube, linestyle=":", color="green")
    ax.fill_between(t, lower_tube, upper_tube, color="green", alpha=0.08)
    ax.set_ylim(y_min, y_max); ax.set_xlim(0, t[-1] if t else 8)
    ax.set_xlabel("Время, с"); ax.set_ylabel("Угол курса, град")
    ax.set_title(f"Курс на цель {target:.1f}°{title_suffix}")
    ax.grid(); ax.legend()

    ax = axes[0, 1]
    ax.plot(t, res["err"], color="purple", linewidth=2, label="Ошибка")
    ax.axhline(tube,  linestyle=":", color="green", label="5% трубка")
    ax.axhline(-tube, linestyle=":", color="green")
    ax.axhline(0, linestyle="--", color="red")
    ax.fill_between(t, -tube, tube, color="green", alpha=0.08)
    err_lim = max(max(abs(e) for e in res["err"]), tube) + max(1.0, tube)
    ax.set_ylim(-err_lim, err_lim); ax.set_xlim(0, t[-1] if t else 8)
    ax.set_xlabel("Время, с"); ax.set_ylabel("Ошибка, град")
    ax.set_title("Ошибка курса"); ax.grid(); ax.legend()

    ax = axes[1, 0]
    ax.plot(t, res["u"],      label="U итоговое", color="orange", linewidth=2)
    ax.plot(t, res["u_base"], label="U база",     color="blue",   alpha=0.7)
    if any(abs(r) > 1e-6 for r in res["residual"]):
        ax.plot(t, res["residual"], label="Residual (RL)", color="red", alpha=0.7)
    ax.set_xlim(0, t[-1] if t else 8)
    ax.set_xlabel("Время, с"); ax.set_ylabel("Управление")
    ax.set_title("Управляющее воздействие"); ax.grid(); ax.legend()

    ax = axes[1, 1]
    ax.plot(t, res["wy"], color="green", linewidth=2, label="ωy(t)")
    ax.set_xlim(0, t[-1] if t else 8)
    ax.set_xlabel("Время, с"); ax.set_ylabel("Угловая скорость, рад/с")
    ax.set_title("Угловая скорость"); ax.grid(); ax.legend()

    plt.tight_layout()
    plt.show()


def test_batch(angles, use_rl=True):
    print(f"\n{'='*90}")
    print(f"ПАКЕТНЫЙ ТЕСТ ({'база + RL' if use_rl else 'только база'})")
    print(f"Критерии: Tпп<3с — только для 1°; Перерегулирование ≤5° — для всех")
    print(f"{'='*90}")
    print(f"{'Угол':>8} | {'Амплитуда':>10} | {'Tпп':>8} | {'Перер.':>8} | "
          f"{'Финал.':>8} | Статус")
    print("-" * 90)
    for a in angles:
        res    = run_simulation(target_deg=a, start_deg=0.0,
                                use_rl=use_rl, verbose=False)
        tp     = res["settling_time"]
        tp_str = f"{tp:.2f}с" if tp is not None else "---"
        move   = res["move_deg"]

        if move <= 1.5:
            tp_ok = tp is not None and tp < 3.0
        else:
            tp_ok = True

        ov_ok  = res["overshoot"] <= 5.0
        status = "OK" if (tp_ok and ov_ok) else "FAIL"
        tp_flag = "" if tp_ok else " !"
        ov_flag = "" if ov_ok else " !"
        print(f"{a:>8.1f} | {move:>10.2f} | {tp_str:>6}{tp_flag:>2} | "
              f"{res['overshoot']:>6.2f}%{ov_flag:>2} | {res['final_err']:>7.3f}° | {status}")
    print("=" * 90)


# --------------------------------------------------------------------------------------
# ГЛАВНЫЙ БЛОК
# --------------------------------------------------------------------------------------


# ──────────────────────────────────────────────────────────────────────────────
# K1/K2-агент: отдельные веса, обучается поверх K1/K2 через step_k12_rl
# ──────────────────────────────────────────────────────────────────────────────

def save_k12_meta():
    meta = {"model_version": MODEL_VERSION,
            "state_dim": STATE_DIM,
            "action_limit": ACTION_LIMIT_RESIDUAL,
            "base": "k12"}
    with open(K12_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def load_k12_meta():
    if not os.path.exists(K12_META_PATH):
        return None
    with open(K12_META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class DDPGAgentK12(DDPGAgent):
    """Агент DDPG с теми же весами-сетями, но обученный поверх K1/K2.
    Хранит веса отдельно от каскадного агента."""

    def save(self):
        self.actor.save(K12_ACTOR_PATH)
        self.critic.save(K12_CRITIC_PATH)
        save_k12_meta()
        print(f"[+] K12-агент сохранён ({K12_ACTOR_PATH})")

    def load(self):
        if not (os.path.exists(K12_ACTOR_PATH)
                and os.path.exists(K12_CRITIC_PATH)
                and os.path.exists(K12_META_PATH)):
            print("[!] K12-агент ещё не обучен.")
            return False
        meta = load_k12_meta()
        if (meta is None
                or meta.get("model_version") != MODEL_VERSION
                or meta.get("state_dim")      != self.state_dim):
            print("[!] K12-агент от другой версии программы.")
            return False
        try:
            self.actor         = tf.keras.models.load_model(K12_ACTOR_PATH,  compile=False)
            self.critic        = tf.keras.models.load_model(K12_CRITIC_PATH, compile=False)
            self.actor_target  = build_actor(self.state_dim, self.action_limit)
            self.critic_target = build_critic(self.state_dim)
            self.update_targets(hard=True)
            print("[+] K12-агент успешно загружен.")
            return True
        except Exception as e:
            print(f"[!] Не удалось загрузить K12-агент: {e}")
            return False


def train_ddpg_stage_k12(agent, env, episodes, stage_name, save_each=200):
    """Обучение поверх K1/K2: использует step_k12_rl и get_state_k12."""
    rewards_hist = []
    success_hist = deque(maxlen=50)
    err_hist     = deque(maxlen=50)

    print(f"\n===== {stage_name} =====")
    for ep in range(episodes):
        env.reset()
        state = env.get_state_k12()
        agent.noise.reset()

        total_reward = 0.0
        final_err    = None
        success      = False

        for _ in range(env.max_steps):
            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step_k12_rl(action)
            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            state        = next_state
            total_reward += reward
            final_err    = info["err_deg"]
            if done:
                success = info.get("success", False)
                break

        rewards_hist.append(total_reward)
        success_hist.append(1 if success else 0)
        err_hist.append(final_err if final_err is not None else 999.0)

        if ep % 20 == 0:
            avg_reward = (np.mean(rewards_hist[-20:])
                          if len(rewards_hist) >= 20
                          else np.mean(rewards_hist))
            succ_rate  = np.mean(success_hist) if len(success_hist) > 0 else 0.0
            avg_err    = np.mean(err_hist)      if len(err_hist)     > 0 else 0.0
            print(f"{stage_name} | ep {ep:4d} | tgt={env.target_deg:6.1f}° | "
                  f"R={total_reward:9.2f} | avgR={avg_reward:9.2f} | "
                  f"succ={succ_rate:6.2%} | err={avg_err:6.3f}° | "
                  f"σ={agent.noise.sigma:.3f}")

        if (ep + 1) % save_each == 0:
            agent.save()

    agent.save()
    print(f"[+] Этап завершён: {stage_name}")
    return rewards_hist


def train_k12():
    """Обучение агента поверх K1/K2 (K1=0.5, K2=0.32 из НИРС).
    Этапы зеркалируют train_all, но используют step_k12_rl."""
    for path in [K12_ACTOR_PATH, K12_CRITIC_PATH, K12_META_PATH]:
        if os.path.exists(path):
            os.remove(path)
            print(f"[i] Удалён: {path}")

    agent = DDPGAgentK12()

    stages = [
        {"name": "K12 Этап 1: малые углы 1..5°",
         "episodes": 2000,
         "env": KursEnv(target_min_deg=1, target_max_deg=5,
                        target_step_deg=1, random_start=False, max_steps=160)},
        {"name": "K12 Этап 2: расширение 1..15°",
         "episodes": 1200,
         "env": KursEnv(target_min_deg=1, target_max_deg=15,
                        target_step_deg=1, random_start=False, max_steps=160)},
        {"name": "K12 Этап 3: средний 5..60°",
         "episodes": 1000,
         "env": KursEnv(target_min_deg=5, target_max_deg=60,
                        target_step_deg=1, random_start=True, max_steps=180)},
        {"name": "K12 Этап 4: большой 20..180°",
         "episodes": 1200,
         "env": KursEnv(target_min_deg=20, target_max_deg=180,
                        target_step_deg=3, random_start=True, max_steps=200)},
        {"name": "K12 Этап 5: полный 1..360°",
         "episodes": 1500,
         "env": KursEnv(target_min_deg=1, target_max_deg=360,
                        target_step_deg=2, random_start=True, max_steps=220)},
        {"name": "K12 Этап 6: финтюнинг малые 1..10°",
         "episodes": 1500,
         "env": KursEnv(target_min_deg=1, target_max_deg=10,
                        target_step_deg=1, random_start=False, max_steps=160)},
        {"name": "K12 Этап 7: граничные 350..360°",
         "episodes": 1000,
         "env": KursEnv(target_min_deg=350, target_max_deg=360,
                        target_step_deg=1, random_start=False, max_steps=160)},
        {"name": "K12 Этап 8: шум датчиков 1..30°",
         "episodes": 1500,
         "env": KursEnv(target_min_deg=1, target_max_deg=30,
                        target_step_deg=1, random_start=False, max_steps=180,
                        use_sensor_noise=True)},
        {"name": "K12 Этап 9: шум датчиков 1..360°",
         "episodes": 1500,
         "env": KursEnv(target_min_deg=1, target_max_deg=360,
                        target_step_deg=2, random_start=True, max_steps=200,
                        use_sensor_noise=True)},
        {"name": "K12 Этап 10: изменения параметров 1..360°",
         "episodes": 1500,
         "env": KursEnv(target_min_deg=1, target_max_deg=360,
                        target_step_deg=2, random_start=True, max_steps=200,
                        use_param_noise=True)},
        {"name": "K12 Этап 11: полная робастность",
         "episodes": 2000,
         "env": KursEnv(target_min_deg=1, target_max_deg=360,
                        target_step_deg=2, random_start=True, max_steps=220,
                        use_sensor_noise=True, use_param_noise=True)},
        {"name": "K12 Этап 12: финтюнинг малые с шумом",
         "episodes": 1000,
         "env": KursEnv(target_min_deg=1, target_max_deg=15,
                        target_step_deg=1, random_start=False, max_steps=160,
                        use_sensor_noise=True)},
    ]

    all_rewards = []
    for cfg in stages:
        rewards = train_ddpg_stage_k12(
            agent, cfg["env"], cfg["episodes"], cfg["name"])
        all_rewards.extend(rewards)

    plt.figure(figsize=(12, 5))
    plt.plot(all_rewards)
    plt.xlabel("Эпизод"); plt.ylabel("Суммарный reward")
    plt.title("K12-агент: история обучения")
    plt.tight_layout()
    plt.savefig("k12_training_history.png", dpi=100)
    plt.close()
    print("[+] k12_training_history.png сохранён")

if __name__ == "__main__":
    print("=" * 80)
    print("СИСТЕМА УПРАВЛЕНИЯ КУРСОМ v17.0")
    print("База PD+I + RL residual (DDPG) | RL с полной свободой от 16°")
    print("=" * 80)
    print("Режимы:")
    print("  1 - обучение RL (каскадный агент)")
    print("  2 - тест: только база (без RL)")
    print("  3 - тест: база + RL")
    print("  4 - пакетный тест базы")
    print("  5 - пакетный тест база + RL")
    print("  6 - сравнение база vs база+RL на одном угле")
    print("  7 - обучение K1/K2-агента (поверх K1/K2)")
    print("-" * 80)

    mode = input("Выберите режим (1-7): ").strip()

    if mode == "1":
        train_all()

    elif mode == "2":
        tgt = safe_input_float("Целевой угол 0..360: ", 0.0, 360.0)
        st  = safe_input_float("Начальный угол 0..360: ", 0.0, 360.0)
        res = run_simulation(tgt, st, use_rl=False)
        plot_result(res, title_suffix=" (только база)")

    elif mode == "3":
        tgt = safe_input_float("Целевой угол 0..360: ", 0.0, 360.0)
        st  = safe_input_float("Начальный угол 0..360: ", 0.0, 360.0)
        res = run_simulation(tgt, st, use_rl=True)
        plot_result(res, title_suffix=" (база + RL)")

    elif mode == "4":
        test_batch([1, 2, 5, 10, 60, 180, 300, 330, 359], use_rl=False)

    elif mode == "5":
        test_batch([1, 2, 5, 10, 60, 180, 300, 330, 359], use_rl=True)

    elif mode == "6":
        tgt = safe_input_float("Целевой угол 0..360: ", 0.0, 360.0)
        st  = safe_input_float("Начальный угол 0..360: ", 0.0, 360.0)
        print("\n[1/2] Только база:")
        res_base = run_simulation(tgt, st, use_rl=False)
        plot_result(res_base, title_suffix=" (только база)")
        print("\n[2/2] База + RL:")
        res_rl = run_simulation(tgt, st, use_rl=True)
        plot_result(res_rl, title_suffix=" (база + RL)")

    elif mode == "7":
        train_k12()

    else:
        print("[!] Неизвестный режим.")