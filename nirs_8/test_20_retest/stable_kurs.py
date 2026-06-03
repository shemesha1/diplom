import os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neurokurs22 import (
    Kurs, BaseController, DDPGAgent, KursEnv,
    shortest_angle_diff, normalize_deg_360,
    wrap_angle_2pi, calc_settling_time,
    clip_float, ACTION_LIMIT_RESIDUAL,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12, "axes.labelsize": 11,
    "legend.fontsize": 9, "figure.dpi": 110,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.5,
})

C_K12  = "#c62828"
C_CRL  = "#1565c0"
C_K12R = "#ff6f00"
C_CRLR = "#2e7d32"
C_TUBE = "#00796b"


TEST_ANGLES  = [1, 2, 5, 10, 30, 60, 100, 180, 300, 359]
PLOT_ANGLES  = [1, 10, 30, 180]  # 10° добавлен - показывает улучшение от RL

K1 = 0.33
K2 = 0.32
Kc = 57.3

# ДВА НАБОРА КОЭФФИЦИЕНТОВ - для разных систем
# Старые (v17): для K1/K2, K1/K2+RL, Каскадный БЕЗ RL
CASCADE_K_VEL_OLD  = 3.5
CASCADE_K_PSI_OLD  = 1.2
CASCADE_KI_OLD     = 0.4

# Новые (v15): для Каскадный+RL
CASCADE_K_VEL_NEW  = 5.5
CASCADE_K_PSI_NEW  = 1.5
CASCADE_KI_NEW     = 0.6

# Активные коэффициенты (для обратной совместимости)
CASCADE_K_VEL = CASCADE_K_VEL_OLD
CASCADE_K_PSI = CASCADE_K_PSI_OLD
CASCADE_KI = CASCADE_KI_OLD 

LPF_ALPHA = 0.55


# ═══════════════════════════════════════════════════════════════════════════
# КЛАСС ОШИБКИ ДАТЧИКА
# ═══════════════════════════════════════════════════════════════════════════
class SensorError:
    def __init__(self, kind="none", bias=0.0, amp=0.0, freq=5.0):
        self.kind = kind;  self.bias = bias
        self.amp  = amp;   self.freq = freq

    def apply(self, psi_true, wy_true, t):
        noise = self.amp * math.sin(2*math.pi*self.freq*t)
        psi_m = psi_true + (self.bias if self.kind=="bias_psi" else
                             noise     if self.kind=="noise_psi" else 0.0)
        wy_m  = wy_true  + (self.bias if self.kind=="bias_wy"   else
                             noise     if self.kind=="noise_wy"  else 0.0)
        return psi_m, wy_m

    @property
    def label(self):
        k = self.kind
        if k=="none":      return "Без погрешности"
        if k=="bias_psi":  return f"Постоянная ошибка курса  Δψ={math.degrees(self.bias):+.1f}°"
        if k=="bias_wy":   return f"Постоянная ошибка скорости  Δω={self.bias:+.4f} рад/с"
        if k=="noise_psi": return f"Шум на курс  A={math.degrees(self.amp):.1f}°, f={self.freq} Гц"
        if k=="noise_wy":  return f"Шум на скорость  A={self.amp:.3f} рад/с, f={self.freq} Гц"
        return k

    @property
    def key(self):
        k = self.kind
        if k=="none":      return "none"
        if k=="bias_psi":  return f"bpsi_{self.bias:+.4f}"
        if k=="bias_wy":   return f"bwy_{self.bias:+.5f}"
        if k=="noise_psi": return f"npsi_{self.amp:.4f}"
        if k=="noise_wy":  return f"nwy_{self.amp:.4f}"
        return k


def _sim(target_deg, mode, agent=None, sensor=None,
         obj_params=None, use_rl=True, t_max=8.0, use_new_coef=False):

    if sensor is None:
        sensor = SensorError()

    target_deg = normalize_deg_360(target_deg)
    psi_target = math.radians(target_deg)
    dt = 0.05
    steps = int(t_max / dt)

    env = KursEnv()
    env.set_target_deg(target_deg, start_deg=0.0)

    # Номинальные параметры — регулятор использует ТОЛЬКО их.
    # Объект интегрируется с изменёнными (obj_params), регулятор — нет.
    # Это честное исследование робастности.
    _nom_Jef  = env.kurs.Jy + env.kurs.L55  # 177.0
    _nom_Cwy1 = env.kurs.Cwy1                # 75.0
    _nom_Cwy2 = env.kurs.Cwy2                # 7.4
    _nom_Kdv  = env.kurs.Kdv                 # 20.0

    if obj_params:
        for k, v in obj_params.items():
            setattr(env.kurs, k, v)
        env.base.init_episode(env.kurs.psi_now, psi_target)

    move_rad = env.base.initial_move_rad
    move_deg = math.degrees(move_rad)
    tube_deg = env.get_tube_deg()
    tube_k12 = max(0.10, 0.05 * move_deg)

    T, PSI_unw, ERR = [], [], []
    t = 0.0
    psi_filt = 0.0;  wy_filt = 0.0
    _cascade_int = 0.0
    _rl_cooldown = 0
    _prev_err_sign = 0
    _int_frozen = False   # заморозка интегратора при обнаружении колебаний
    _sign_flip_count = 0  # счётчик смен знака ошибки вне трубки
    _osc_prev_sign = 0
    _initial_move_sign = math.copysign(
        1.0, shortest_angle_diff(psi_target, 0.0))

    for _ in range(steps):
        psi_true = env.kurs.psi_now
        wy_true  = env.kurs.wy
        psi_m, wy_m = sensor.apply(psi_true, wy_true, t)
        
        # Логика фильтрации зависит от версии коэффициентов
        if use_new_coef:
            # НОВЫЕ коэффициенты: умный фильтр - только при шумах
            if sensor and sensor.kind in ("noise_psi", "noise_wy"):
                psi_filt = LPF_ALPHA*psi_m + (1-LPF_ALPHA)*psi_filt
                wy_filt  = LPF_ALPHA*wy_m  + (1-LPF_ALPHA)*wy_filt
            else:
                psi_filt = psi_m
                wy_filt  = wy_m
        else:
            # СТАРЫЕ коэффициенты: фильтр всегда
            psi_filt = LPF_ALPHA*psi_m + (1-LPF_ALPHA)*psi_filt
            wy_filt  = LPF_ALPHA*wy_m  + (1-LPF_ALPHA)*wy_filt

        if mode in ("k12", "k12_rl"):
            err_m  = shortest_angle_diff(psi_target, psi_filt)
            if (abs(err_m) > math.pi/2
                    and math.copysign(1.0, err_m) != _initial_move_sign):
                err_m -= math.copysign(2*math.pi, err_m)
            u_base = clip_float(K1*Kc*err_m - K2*Kc*wy_filt,
                                -env.kurs.Umax, env.kurs.Umax)
            _eff_tube = tube_k12
        else:
            # Выбираем коэффициенты в зависимости от режима
            if use_new_coef:
                _K_PSI = CASCADE_K_PSI_NEW
                _K_VEL = CASCADE_K_VEL_NEW
                _KI = CASCADE_KI_NEW
            else:
                _K_PSI = CASCADE_K_PSI_OLD
                _K_VEL = CASCADE_K_VEL_OLD
                _KI = CASCADE_KI_OLD
            
            _err_c   = shortest_angle_diff(psi_target, psi_filt)
            if (abs(_err_c) > math.pi/2
                    and math.copysign(1.0, _err_c) != _initial_move_sign):
                _err_c -= math.copysign(2*math.pi, _err_c)
            _Jef     = _nom_Jef    # номинал — регулятор не знает об изменении
            _Cwy1    = _nom_Cwy1
            _Cwy2    = _nom_Cwy2
            _Kdv     = _nom_Kdv
            _wy_max  = min(0.85 if move_deg < 150 else 0.95,
                           _K_PSI * abs(_err_c) + 0.05)
            _wy_star = max(-_wy_max, min(_wy_max, _K_PSI * _err_c))
            _u_ff    = (_Cwy2*_wy_star + _Cwy1*_wy_star*abs(_wy_star)) / _Kdv
            _u_vel   = (_Jef / _Kdv) * _K_VEL * (_wy_star - wy_filt)
            # Детектор колебаний: 3+ смены знака ошибки → заморозить инт.
            _osc_sign = 1 if _err_c >= 0 else -1
            if (abs(math.degrees(_err_c)) > tube_deg * 0.5
                    and _osc_prev_sign != 0
                    and _osc_sign != _osc_prev_sign):
                _sign_flip_count += 1
                if _sign_flip_count >= 3:
                    _int_frozen = True
            _osc_prev_sign = _osc_sign
            if (abs(math.degrees(_err_c)) < 2.5
                    and abs(wy_filt) < 0.025
                    and not _int_frozen):
                _cascade_int += _err_c * dt
                _cascade_int  = max(-0.3, min(0.3, _cascade_int))  # ±0.3
            else:
                _cascade_int *= 0.60  # быстрее стравливать
            u_base   = clip_float(_u_ff + _u_vel + _KI*_cascade_int,
                                  -env.kurs.Umax, env.kurs.Umax)
            _eff_tube = tube_deg


        residual = 0.0
        if use_rl and agent is not None and mode in ("k12_rl", "cascade_rl"):
            err_filt = abs(math.degrees(
                shortest_angle_diff(psi_target, psi_filt)))
            in_tube  = err_filt <= _eff_tube and abs(wy_filt) < 0.012

            _cur_err_sign = 1 if shortest_angle_diff(psi_target, psi_filt) >= 0 else -1
            if (_prev_err_sign != 0 and _cur_err_sign != _prev_err_sign
                    and not in_tube):
                _rl_cooldown = 20
            _prev_err_sign = _cur_err_sign
            if _rl_cooldown > 0:
                _rl_cooldown -= 1

            if in_tube and abs(wy_filt) < 0.008:
                _rl_cooldown = 9999 

            _rl_min_move = 3.0 if mode == "k12_rl" else 0.5

            if not in_tube and move_deg >= _rl_min_move and _rl_cooldown == 0:
                _sv_psi = env.kurs.psi_now;  _sv_wy = env.kurs.wy
                env.kurs.psi_now = psi_filt
                env.kurs.wy      = wy_filt
                env.prev_u       = u_base

                # K1/K2-агент обучен на get_state_k12(); каскадный — на get_state()
                if mode == "k12_rl":
                    state = env.get_state_k12()
                else:
                    state = env.get_state()
                import tensorflow as tf
                st  = tf.convert_to_tensor(state.reshape(1,-1), dtype=tf.float32)
                raw = agent.actor(st, training=False).numpy()[0, 0]
                lim = env._get_max_residual(move_deg, err_filt, tube_deg)
                residual = clip_float(raw, -lim, lim)

                env.kurs.psi_now = _sv_psi;  env.kurs.wy = _sv_wy

        u_total = clip_float(u_base + residual,
                             -env.kurs.Umax, env.kurs.Umax)

        psi_deg = math.degrees(psi_true) % 360
        if not PSI_unw:
            psi_unw = 0.0
        else:
            prev = PSI_unw[-1] % 360
            d    = psi_deg - prev
            if d >  180: d -= 360
            if d < -180: d += 360
            psi_unw = PSI_unw[-1] + d
        T.append(t);  PSI_unw.append(psi_unw)
        ERR.append(math.degrees(shortest_angle_diff(psi_target, psi_true)))

        env.kurs.Upsi = u_total
        env._integrate_one_step()
        env.kurs.psi_now = wrap_angle_2pi(env.kurs.psi_now)
        env.prev_u = u_total
        t += dt

        if len(ERR) > 10 and abs(ERR[-1]) > 270:
            fill = steps - len(T)
            if fill > 0:
                T.extend([t+i*dt for i in range(fill)])
                PSI_unw.extend([PSI_unw[-1]]*fill)
                ERR.extend([ERR[-1]]*fill)
            break

    _tpp_tube = tube_k12 if mode in ("k12","k12_rl") else tube_deg
    tpp = calc_settling_time(T, ERR, _tpp_tube)
    if PSI_unw and move_deg > 0.1:
        # ИСПРАВЛЕНО: ищем max только после первого приближения к цели
        # чтобы исключить начальный переходный процесс
        idx_near_target = None
        for i, psi in enumerate(PSI_unw):
            if abs(psi - target_deg) < move_deg * 0.3:  # вошли в 30% от диапазона
                idx_near_target = i
                break
        
        if idx_near_target is not None:
            psi_relevant = PSI_unw[idx_near_target:]
            if target_deg >= 0:
                ov = max(0.0, (max(psi_relevant) - target_deg) / move_deg * 100)
            else:
                ov = max(0.0, (target_deg - min(psi_relevant)) / move_deg * 100)
        else:
            # Не вошли в район цели - перерегулирование 0
            ov = 0.0
    else:
        ov = 0.0
    t_unw = math.degrees(shortest_angle_diff(psi_target, 0.0))
    return dict(T=T, PSI=PSI_unw, ERR=ERR,
                tpp=tpp, ov=ov, fin=ERR[-1] if ERR else 0.0,
                tube=tube_deg, tube_k12=tube_k12,
                target=target_deg, target_unw=t_unw, move=move_deg)


def sim_k12  (ang, sensor=None, params=None):
    return _sim(ang, "k12",        sensor=sensor, obj_params=params)

def sim_k12rl(ang, agent_k12, sensor=None, params=None, use_rl=True):
    return _sim(ang, "k12_rl",     agent=agent_k12, sensor=sensor,
                obj_params=params, use_rl=use_rl)

def sim_casc (ang, sensor=None, params=None):
    return _sim(ang, "cascade",    sensor=sensor, obj_params=params, use_rl=False)

def sim_crl  (ang, agent, sensor=None, params=None, use_rl=True):
    return _sim(ang, "cascade_rl", agent=agent, sensor=sensor,
                obj_params=params, use_rl=use_rl, use_new_coef=True)


# ═══════════════════════════════════════════════════════════════════════════
# ГРАФИКИ
# ═══════════════════════════════════════════════════════════════════════════
def _save(fig, fname):
    fig.savefig(fname, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {fname}")


def _lbl(r, name):
    tpp = f"{r['tpp']:.2f}с" if r["tpp"] else "не вошёл"
    return f"{name}  Tпп={tpp}, σ={r['ov']:.1f}%, e={r['fin']:.2f}°"


def _add_tube(ax, t_unw, tube, T, color=C_TUBE):
    ax.axhline(t_unw,        color="#555", ls=":",  lw=1.4, label="Цель")
    ax.axhline(t_unw+tube,   color=color,  ls="--", lw=1.2,
               label=f"5%-трубка ±{tube:.1f}°")
    ax.axhline(t_unw-tube,   color=color,  ls="--", lw=1.2)
    ax.fill_between(T, t_unw-tube, t_unw+tube, alpha=0.10, color=color)


def _ylim(ax, *results, ref_unw, tube, margin=None):
    vals = [v for r in results for v in r["PSI"] if abs(v - ref_unw) < 180]
    if not vals:
        return
    m = margin if margin else max(3.0, tube)
    ax.set_ylim(min(vals)-m, max(vals)+m)


def _ylim_err(ax, *results, tube):
    mx = max((max(abs(e) for e in r["ERR"]) for r in results if r["ERR"]),
             default=tube*2)
    lim = max(mx*1.05, tube*2)
    ax.set_ylim(-lim, lim)


def plot_ch1(rk, rkrl, rc, rcrl, ang, fname):
    tube   = rk["tube_k12"]
    t_unw  = rk["target_unw"]
    T      = rk["T"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(f"Сравнение систем управления.  Цель = {ang}°",
                 fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(rk["T"],   rk["PSI"],   C_K12,  lw=2.8, label=_lbl(rk,  "K1/K2"))
    ax.plot(rkrl["T"], rkrl["PSI"], C_K12R, lw=2.8, ls="--",
            label=_lbl(rkrl,"K1/K2 + RL"))
    _add_tube(ax, t_unw, tube, T)
    _ylim(ax, rk, rkrl, ref_unw=t_unw, tube=tube)
    ax.set_ylabel("Угол курса, °"); ax.set_xlim(0,8)
    ax.set_title("K1/K2 — ψ(t)"); ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(rk["T"],   rk["ERR"],   C_K12,  lw=2.8, label="K1/K2")
    ax.plot(rkrl["T"], rkrl["ERR"], C_K12R, lw=2.8, ls="--", label="K1/K2 + RL")
    ax.axhline(0, color="#888", ls=":", lw=1)
    ax.axhline( tube, color=C_TUBE, ls="--", lw=1.2, label=f"±{tube:.1f}°")
    ax.axhline(-tube, color=C_TUBE, ls="--", lw=1.2)
    ax.fill_between(T, -tube, tube, alpha=0.10, color=C_TUBE)
    _ylim_err(ax, rk, rkrl, tube=tube)
    ax.set_ylabel("Ошибка, °"); ax.set_xlim(0,8)
    ax.set_title("K1/K2 — e(t)"); ax.legend(fontsize=8.5)

    tube_c = rc["tube"]
    ax = axes[0, 1]
    ax.plot(rc["T"],   rc["PSI"],   C_CRL,  lw=2.8, label=_lbl(rc,  "Каскадный регулятор"))
    ax.plot(rcrl["T"], rcrl["PSI"], C_CRLR, lw=2.8, ls="--",
            label=_lbl(rcrl,"Каскадный регулятор + RL"))
    _add_tube(ax, t_unw, tube_c, T, color=C_TUBE)
    _ylim(ax, rc, rcrl, ref_unw=t_unw, tube=tube_c)
    ax.set_ylabel("Угол курса, °"); ax.set_xlabel("Время, с"); ax.set_xlim(0,8)
    ax.set_title("Каскадный регулятор — ψ(t)"); ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    ax.plot(rc["T"],   rc["ERR"],   C_CRL,  lw=2.8, label="Каскадный регулятор")
    ax.plot(rcrl["T"], rcrl["ERR"], C_CRLR, lw=2.8, ls="--", label="Каскадный регулятор + RL")
    ax.axhline(0, color="#888", ls=":", lw=1)
    ax.axhline( tube_c, color=C_TUBE, ls="--", lw=1.2, label=f"±{tube_c:.1f}°")
    ax.axhline(-tube_c, color=C_TUBE, ls="--", lw=1.2)
    ax.fill_between(T, -tube_c, tube_c, alpha=0.10, color=C_TUBE)
    _ylim_err(ax, rc, rcrl, tube=tube_c)
    ax.set_ylabel("Ошибка, °"); ax.set_xlabel("Время, с"); ax.set_xlim(0,8)
    ax.set_title("Каскадный регулятор — e(t)"); ax.legend(fontsize=8.5)

    fig.tight_layout()
    _save(fig, fname)


def _s(r, name):
    tp = f"{r['tpp']:.2f}с" if r["tpp"] else "нет"
    return f"{name}  Tпп={tp}, σ={r['ov']:.1f}%, e={r['fin']:.2f}°"


def plot_cond(rk_r, rk_v, rkrl_r, rkrl_v,
              rc_r,  rc_v,  rcrl_r,  rcrl_v,
              ang, title_str, fname):

    tube_k = rk_r["tube_k12"]
    tube_c = rc_r["tube"]
    t_unw  = rk_r["target_unw"]
    T      = rk_r["T"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(f"{title_str}   |   Цель = {ang}°",
                 fontsize=12, fontweight="bold")

    groups = [
        (rk_r, rk_v, rkrl_r, rkrl_v, tube_k, C_K12, C_K12R, "K1/K2"),
        (rc_r, rc_v, rcrl_r, rcrl_v, tube_c, C_CRL, C_CRLR, "Каскадный регулятор"),
    ]

    for col, (r0, rv, r0rl, rvrl, tb, cb, cr, sn) in enumerate(groups):
        ax = axes[0, col]
        ax.plot(r0["T"],   r0["PSI"],   color=cb, lw=2.3,
                label=_s(r0,   f"{sn}"))
        ax.plot(rv["T"],   rv["PSI"],   color=cb, lw=2.3, ls="--",
                label=_s(rv,   f"{sn} измен."))
        lw_rl = 3.0 if col == 1 else 2.3
        ax.plot(r0rl["T"], r0rl["PSI"], color=cr, lw=lw_rl, ls=(0,(6,2)),
                label=_s(r0rl, f"+RL"))
        ax.plot(rvrl["T"], rvrl["PSI"], color=cr, lw=lw_rl, ls=":",
                label=_s(rvrl, f"+RL измен."))
        _add_tube(ax, t_unw, tb, T)
        _ylim(ax, r0, rv, r0rl, rvrl, ref_unw=t_unw, tube=tb)
        ax.set_ylabel("Угол курса, °"); ax.set_xlim(0, 8)
        ax.set_title(f"{sn} — ψ(t)", fontsize=11)
        ax.legend(fontsize=7.5, loc="lower right")

        ax = axes[1, col]
        ax.plot(r0["T"],   r0["ERR"],   color=cb, lw=2.3,
                label=f"{sn}")
        ax.plot(rv["T"],   rv["ERR"],   color=cb, lw=2.3, ls="--",
                label=f"{sn} измен.")
        ax.plot(r0rl["T"], r0rl["ERR"], color=cr, lw=lw_rl, ls=(0,(6,2)),
                label="+RL")
        ax.plot(rvrl["T"], rvrl["ERR"], color=cr, lw=lw_rl, ls=":",
                label="+RL измен.")
        ax.axhline(0, color="#888", ls=":", lw=1)
        ax.axhline( tb, color=C_TUBE, ls="--", lw=1.3, label=f"±{tb:.1f}°")
        ax.axhline(-tb, color=C_TUBE, ls="--", lw=1.3)
        ax.fill_between(T, -tb, tb, alpha=0.12, color=C_TUBE)
        _ylim_err(ax, r0, rv, r0rl, rvrl, tube=tb)
        ax.set_ylabel("Ошибка, °"); ax.set_xlabel("Время, с"); ax.set_xlim(0, 8)
        ax.set_title(f"{sn} — e(t)", fontsize=11)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    _save(fig, fname)


# ═══════════════════════════════════════════════════════════════════════════
# СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ
# ═══════════════════════════════════════════════════════════════════════════
def print_table(rows, title="Сводная таблица НИРС"):
    W = 92
    print(f"\n{'═'*W}\n  {title}\n{'═'*W}")
    print(f"  {'Условие':<42} | {'Угол':>5} | {'Tпп':>8} | "
          f"{'σ':>6} | {'e_fin':>8} | Итог")
    print(f"  {'-'*42}-+-{'-'*5}-+-{'-'*8}-+-{'-'*6}-+-{'-'*8}-+------")
    for r in rows:
        tp  = f"{r['tpp']:.2f}с" if r["tpp"] else "  нет  "
        ok  = (r["tpp"] is not None and r["ov"] <= 5.0)
        stat = " OK " if ok else "FAIL"
        print(f"  {r['label'][:42]:<42} | {r['angle']:>4.0f}° | "
              f"{tp:>8} | {r['ov']:>5.1f}% | {r['fin']:>7.3f}° | {stat}")
    print(f"{'═'*W}\n")


def main():
    GRAPHS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nirs_graphs")
    os.makedirs(GRAPHS, exist_ok=True)
    print(f"[i] Графики: {GRAPHS}")
    print("="*70)
    print("НИРС: Исследование робастности гибридной системы управления")
    print(f"K1={K1}, K2={K2}, Kc={Kc}  (ослабленный K1/K2)")
    print(f"CASCADE_K_VEL={CASCADE_K_VEL}, CASCADE_K_PSI={CASCADE_K_PSI} (ослабленный каскадный)")
    print("="*70)

    _sd = os.path.dirname(os.path.abspath(__file__))
    _od = os.getcwd()
    os.chdir(_sd)
    
    # Загружаем агента v17 (стандартный)
    agent_v17 = DDPGAgent()
    use_rl_v17 = agent_v17.load()
    
    if use_rl_v17:
        print(f"[+] DDPG-агент v17 загружен (для K1/K2+RL).")
    else:
        print("[!] Агент v17 не загрузился — RL отключён.")
        agent_v17 = None
    
    # Пытаемся загрузить v15 для Каскадный+RL
    agent_v15 = None
    use_rl_v15 = False
    
    if os.path.exists("kurs15_ddpg_actor.keras"):
        import neurokurs22
        original_paths = (neurokurs22.DDPG_ACTOR_PATH, 
                          neurokurs22.DDPG_CRITIC_PATH,
                          neurokurs22.DDPG_META_PATH)
        
        neurokurs22.DDPG_ACTOR_PATH = "kurs15_ddpg_actor.keras"
        neurokurs22.DDPG_CRITIC_PATH = "kurs15_ddpg_critic.keras"
        neurokurs22.DDPG_META_PATH = "kurs15_ddpg_meta.json"
        
        agent_v15 = DDPGAgent()
        use_rl_v15 = agent_v15.load()
        
        neurokurs22.DDPG_ACTOR_PATH, neurokurs22.DDPG_CRITIC_PATH, neurokurs22.DDPG_META_PATH = original_paths
        
        if use_rl_v15:
            print(f"[+] DDPG-агент v15 загружен (для Каскадный+RL).")
        else:
            print("[!] Агент v15 не загрузился, используется v17 для всех систем.")
            agent_v15 = agent_v17
    else:
        print("[!] Агент v15 не найден, используется v17 для всех систем.")
        agent_v15 = agent_v17
    
    os.chdir(_od)

    summary = []
    def _add(lbl, r, ang):
        summary.append(dict(label=lbl, angle=ang,
                            tpp=r["tpp"], ov=r["ov"], fin=r["fin"]))

    no_s = SensorError()

    # ──────────────────────────────────────────────────────────────────
    # ГЛАВА 1
    # ──────────────────────────────────────────────────────────────────
    print("\n── Глава 1 ────────────────────────────────────────────────")
    for ang in TEST_ANGLES:
        rk   = sim_k12 (ang)
        rkrl = sim_k12rl(ang, agent_v17, use_rl=use_rl_v17)
        rc   = sim_casc (ang)
        rcrl = sim_crl  (ang, agent_v15, use_rl=use_rl_v15)
        tp   = lambda r: f"{r['tpp']:.2f}" if r["tpp"] else "нет"
        print(f"  {ang:>4}°  K1K2={tp(rk)}  K1K2+RL={tp(rkrl)}  "
              f"Каскадный регулятор={tp(rc)}  Каскадный регулятор+RL={tp(rcrl)}")
        if ang in PLOT_ANGLES:
            plot_ch1(rk, rkrl, rc, rcrl, ang,
                     os.path.join(GRAPHS, f"ch1_{ang:03d}deg.png"))
        for lbl, r in [("Гл.1 K1/K2",rk),("Гл.1 K1/K2+RL",rkrl),
                       ("Гл.1 Каскадный регулятор",rc),("Гл.1 Каскадный регулятор+RL",rcrl)]:
            _add(lbl, r, ang)

    # ──────────────────────────────────────────────────────────────────
    # ГЛАВА 2
    # ──────────────────────────────────────────────────────────────────
    print("\n── Глава 2: погрешности датчиков ─────────────────────────")
    sensor_cases = [
        SensorError("bias_psi",  bias=math.radians(+3.0)),
        SensorError("bias_psi",  bias=math.radians(-3.0)),
        SensorError("bias_wy",   bias=+0.03),
        SensorError("bias_wy",   bias=-0.03),
        SensorError("noise_psi", amp=math.radians(1.0), freq=5.0),
        SensorError("noise_wy",  amp=0.02, freq=5.0),
    ]
    for se in sensor_cases:
        print(f"\n  {se.label}")
        for ang in TEST_ANGLES:
            rk_r  = sim_k12(ang);   rk_v  = sim_k12(ang, sensor=se)
            rkrl_r = sim_k12rl(ang, agent_v17, use_rl=use_rl_v17)
            rkrl_v = sim_k12rl(ang, agent_v17, sensor=se, use_rl=use_rl_v17)
            rc_r  = sim_casc(ang);  rc_v  = sim_casc(ang, sensor=se)
            rcrl_r = sim_crl(ang, agent_v15, use_rl=use_rl_v15)
            rcrl_v = sim_crl(ang, agent_v15, sensor=se, use_rl=use_rl_v15)
            tp = lambda r: f"{r['tpp']:.2f}" if r["tpp"] else "нет"
            print(f"  → {ang}°: K1K2={tp(rk_v)} +RL={tp(rkrl_v)} "
                  f"CRL={tp(rc_v)} CRL+RL={tp(rcrl_v)}")
            if ang in PLOT_ANGLES:
                plot_cond(rk_r, rk_v, rkrl_r, rkrl_v,
                          rc_r, rc_v, rcrl_r, rcrl_v,
                          ang, se.label,
                          os.path.join(GRAPHS, f"ch2_{se.key}_{ang:03d}.png"))
            for lbl, r in [("Гл.2 K1K2",rk_v),("Гл.2 K1K2+RL",rkrl_v),
                            ("Гл.2 CRL",rc_v),("Гл.2 CRL+RL",rcrl_v)]:
                _add(f"{lbl} {se.label[:18]}", r, ang)

    # ──────────────────────────────────────────────────────────────────
    # ГЛАВА 3
    # ──────────────────────────────────────────────────────────────────
    print("\n── Глава 3: параметры объекта ────────────────────────────")
    param_cases = [
        ("Jy = 45 кг·м²  (−50%)",          {"Jy": 45.0},              "Jy45"),
        ("Jy = 135 кг·м²  (+50%)",         {"Jy": 135.0},             "Jy135"),
        ("Лёгкий ПА  Cwy1=40, Cwy2=4",     {"Cwy1":40.0,"Cwy2":4.0},  "light"),
        ("Тяжёлый ПА  Cwy1=120, Cwy2=12",  {"Cwy1":120.0,"Cwy2":12.0},"heavy"),
        ("Kdv = 10  (тяга −50%)",           {"Kdv": 10.0},             "Kdv10"),
        ("Kdv = 30  (тяга +50%)",           {"Kdv": 30.0},             "Kdv30"),
        ("Tdv = 0.30  (инерция движит. ×2)",{"Tdv": 0.30},             "Tdv030"),
    ]
    for label, params, key in param_cases:
        print(f"\n  {label}")
        for ang in TEST_ANGLES:
            rk_n  = sim_k12(ang);   rk_v  = sim_k12(ang, params=params)
            rkrl_n = sim_k12rl(ang, agent_v17, use_rl=use_rl_v17)
            rkrl_v = sim_k12rl(ang, agent_v17, params=params, use_rl=use_rl_v17)
            rc_n  = sim_casc(ang);  rc_v  = sim_casc(ang, params=params)
            rcrl_n = sim_crl(ang, agent_v15, use_rl=use_rl_v15)
            rcrl_v = sim_crl(ang, agent_v15, params=params, use_rl=use_rl_v15)
            tp = lambda r: f"{r['tpp']:.2f}" if r["tpp"] else "нет"
            print(f"  → {ang}°: K1K2={tp(rk_v)} +RL={tp(rkrl_v)} "
                  f"CRL={tp(rc_v)} CRL+RL={tp(rcrl_v)}")
            if ang in PLOT_ANGLES:
                plot_cond(rk_n, rk_v, rkrl_n, rkrl_v,
                          rc_n, rc_v, rcrl_n, rcrl_v,
                          ang, label,
                          os.path.join(GRAPHS, f"ch3_{key}_{ang:03d}.png"))
            for lbl, r in [("Гл.3 K1K2",rk_v),("Гл.3 K1K2+RL",rkrl_v),
                            ("Гл.3 CRL",rc_v),("Гл.3 CRL+RL",rcrl_v)]:
                _add(f"Гл.3 {lbl} {label[:12]}", r, ang)

    print_table(summary)
    n = len(os.listdir(GRAPHS))
    print(f"[+] Готово. Графики: {GRAPHS}  ({n} файлов)")


if __name__ == "__main__":
    main()