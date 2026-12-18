"""
pk_core.py - Lõi NLME / SAEM cho Mini Monolix (không phụ thuộc Streamlit).

Mô hình:  y_ij = f(t_ij, psi_i) + g(f) * eps,   g = sqrt(a^2 + b^2 f^2)
          log psi_i = X_i @ beta + eta_i,       eta_i ~ N(0, diag(omega^2))
SAEM:     E-step = MCMC 3 kernel (prior, random-walk từng thành phần, random-walk toàn phần)
          M-step = thống kê đủ (SA) cho beta/omega, tối ưu likelihood cho (a, b).
Sau SAEM: EBE (mode), -2LL (importance sampling), SE/RSE (FIM tuyến tính hoá),
          PRED/IPRED/IWRES/PWRES/NPDE, shrinkage, VPC.
"""
import math
import re
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm, t as student_t, chi2, linregress, f_oneway, shapiro, wilcoxon, skew, kurtosis, kstest

LOG2PI = np.log(2 * np.pi)
COVARIATES = ["WT", "AGE", "SEX"]


# ───────────────────────── Structural models (closed-form, vector hoá) ─────────────────────────
# t: [M,T]; dose: [M,1] hoặc scalar; tham số: [M,1]  ->  nồng độ [M,T]
def model_1cpt_oral(t, dose, ka, V, CL):
    k = CL / V
    d = ka - k
    x = d * t
    small = np.abs(x) < 1e-6                      # ka ~ k: dùng khai triển thay vì chia ~0
    f = np.where(small, t * np.exp(-k * t) * (1 - x / 2),
                 (np.exp(-k * t) - np.exp(-ka * t)) / np.where(small, 1.0, d))
    return dose * ka / V * f


def model_1cpt_iv(t, dose, V, CL):
    return dose / V * np.exp(-CL / V * t)


def model_2cpt_oral(t, dose, ka, V1, CL, Q, V2):
    k10, k12, k21 = CL / V1, Q / V1, Q / V2
    S, Pr = k10 + k12 + k21, k10 * k21
    disc = np.sqrt(np.maximum(S * S - 4 * Pr, 1e-30))
    al, be = (S + disc) / 2, (S - disc) / 2
    for r in (al, be):                            # ka trùng nghiệm macro-constant thì mẫu số = 0
        ka = np.where(np.abs(ka - r) < 1e-5 * r, ka * (1 + 1e-4), ka)
    A = (k21 - al) / ((ka - al) * (be - al))
    B = (k21 - be) / ((ka - be) * (al - be))
    Cc = (k21 - ka) / ((al - ka) * (be - ka))
    return dose * ka / V1 * (A * np.exp(-al * t) + B * np.exp(-be * t) + Cc * np.exp(-ka * t))


def model_mm(t, dose, V, Vmax, Km):
    """IV bolus, thải trừ Michaelis-Menten, Vmax [mg/h]. Nghiệm Lambert-W: w + ln w = x, w = C/Km."""
    c0 = dose / V
    x = np.log(c0 / Km) + c0 / Km - Vmax * t / (V * Km)
    u = np.where(x > 1, np.log(np.maximum(x, 1e-300)), x)   # bắt đầu bên phải nghiệm -> Newton đơn điệu
    with np.errstate(over="ignore", under="ignore"):
        for _ in range(30):                       # giải e^u + u = x, u = ln w
            eu = np.exp(u)
            u = u - (eu + u - x) / (eu + 1)
        return Km * np.exp(u)


def model_2cpt_iv(t, dose, V1, CL, Q, V2):
    """IV 2-ngăn đơn liều (bolus / truyền ngắn)."""
    k10 = CL / np.maximum(V1, 1e-6)
    k12 = Q / np.maximum(V1, 1e-6)
    k21 = Q / np.maximum(V2, 1e-6)
    S = k10 + k12 + k21
    P = k10 * k21
    disc = np.sqrt(np.maximum(S * S - 4 * P, 1e-30))
    al = (S + disc) / 2.0
    be = (S - disc) / 2.0
    diff = np.where(np.abs(be - al) < 1e-9, 1e-9, be - al)
    A = (k21 - al) / diff
    B = (k21 - be) / (-diff)
    return (dose / V1) * (A * np.exp(-al * t) + B * np.exp(-be * t))


def solve_2cpt_iv_multidose(doses, default_tinf, t_obs, V1, CL, Q, V2):
    """
    Bộ giải đa liều giải tích chính xác cho 2-ngăn IV (Bolus và Infusion) — vector hóa NumPy.
    Áp dụng nguyên lý xếp chồng nồng độ giải tích (Analytical Superposition).
    """
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    if not doses:
        return 0.0 if scalar else np.zeros(len(t_obs), dtype=float)
    k10 = CL / max(V1, 1e-6)
    k12 = Q / max(V1, 1e-6)
    k21 = Q / max(V2, 1e-6)
    S = k10 + k12 + k21
    P = k10 * k21
    disc = np.sqrt(max(S * S - 4.0 * P, 1e-30))
    al = max((S + disc) / 2.0, 1e-9)
    be = max((S - disc) / 2.0, 1e-9)
    diff = be - al if abs(be - al) >= 1e-9 else 1e-9
    A = (k21 - al) / diff
    B = (k21 - be) / (-diff)

    td = np.array([float(d[0]) for d in doses], dtype=float)[:, None]
    amt = np.array([float(d[1]) for d in doses], dtype=float)[:, None]
    ti = np.maximum(np.array([float(d[2]) if len(d) > 2 else float(default_tinf) for d in doses], dtype=float), 0.001)[:, None]
    R = amt / ti

    dt = t_obs[None, :] - td
    active = dt >= 0.0
    dt_pos = np.where(active, dt, 0.0)
    in_inf = dt_pos <= ti
    t_el = np.where(in_inf, 0.0, dt_pos - ti)
    t_dur = np.where(in_inf, dt_pos, ti)

    term_a = (A / al) * (1.0 - np.exp(-al * t_dur)) * np.exp(-al * t_el)
    term_b = (B / be) * (1.0 - np.exp(-be * t_dur)) * np.exp(-be * t_el)
    contrib = np.where(active, (R / V1) * (term_a + term_b), 0.0)
    out = contrib.sum(axis=0)
    return float(out[0]) if scalar else out


def solve_1cpt_oral_multidose(doses, t_obs, ka, V, CL):
    """Bộ giải đa liều giải tích chính xác cho 1-ngăn đường uống (Oral hấp thu bậc 1) — vector hóa NumPy."""
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    if not doses:
        return 0.0 if scalar else np.zeros(len(t_obs), dtype=float)
    k = CL / max(V, 1e-6)
    d = ka - k
    td = np.array([float(x[0]) for x in doses], dtype=float)[:, None]
    amt = np.array([float(x[1]) for x in doses], dtype=float)[:, None]
    dt = t_obs[None, :] - td
    active = dt >= 0.0
    dt_pos = np.where(active, dt, 0.0)
    if abs(d) < 1e-6:
        val = (amt * ka / V) * dt_pos * np.exp(-k * dt_pos)
    else:
        val = (amt * ka / (V * d)) * (np.exp(-k * dt_pos) - np.exp(-ka * dt_pos))
    out = np.where(active, val, 0.0).sum(axis=0)
    return float(out[0]) if scalar else out


def solve_2cpt_oral_multidose(doses, t_obs, ka, V1, CL, Q, V2):
    """Bộ giải đa liều giải tích chính xác cho 2-ngăn đường uống (Oral 2-cpt) — vector hóa NumPy."""
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    if not doses:
        return 0.0 if scalar else np.zeros(len(t_obs), dtype=float)
    k10 = CL / max(V1, 1e-6)
    k12 = Q / max(V1, 1e-6)
    k21 = Q / max(V2, 1e-6)
    S = k10 + k12 + k21
    P = k10 * k21
    disc = np.sqrt(max(S * S - 4.0 * P, 1e-30))
    al = max((S + disc) / 2.0, 1e-9)
    be = max((S - disc) / 2.0, 1e-9)
    for r in (al, be):
        if abs(ka - r) < 1e-5 * r:
            ka = ka * (1.0 + 1e-4)
    A = (k21 - al) / ((ka - al) * (be - al))
    B = (k21 - be) / ((ka - be) * (al - be))
    Cc = (k21 - ka) / ((al - ka) * (be - ka))

    td = np.array([float(x[0]) for x in doses], dtype=float)[:, None]
    amt = np.array([float(x[1]) for x in doses], dtype=float)[:, None]
    dt = t_obs[None, :] - td
    active = dt >= 0.0
    dt_pos = np.where(active, dt, 0.0)
    val = (amt * ka / V1) * (A * np.exp(-al * dt_pos) + B * np.exp(-be * dt_pos) + Cc * np.exp(-ka * dt_pos))
    out = np.where(active, np.maximum(0.0, val), 0.0).sum(axis=0)
    return float(out[0]) if scalar else out


def solve_3cpt_iv_multidose(doses, default_tinf, t_obs, V1, CL, Q2, V2, Q3, V3):
    """
    Bộ giải đa liều giải tích chính xác cho 3-ngăn IV (Bolus và Infusion).
    Sử dụng phân rã trị riêng (eigen-decomposition) và nguyên lý xếp chồng nồng độ.
    """
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    out = np.zeros(len(t_obs), dtype=float)
    
    k10 = CL / max(V1, 1e-6)
    k12 = Q2 / max(V1, 1e-6)
    k21 = Q2 / max(V2, 1e-6)
    k13 = Q3 / max(V1, 1e-6)
    k31 = Q3 / max(V3, 1e-6)
    
    K = np.array([
        [-(k10 + k12 + k13), k21, k31],
        [k12, -k21, 0.0],
        [k13, 0.0, -k31]
    ])
    try:
        eigvals, eigvecs = np.linalg.eig(-K)
        idx = np.argsort(eigvals)[::-1]
        lam = np.maximum(np.real(eigvals[idx]), 1e-9)
        V_mat = np.real(eigvecs[:, idx])
        inv_V = np.linalg.inv(V_mat)
        c_unit = inv_V @ np.array([1.0, 0.0, 0.0])
        A = (c_unit * V_mat[0, :]) / max(V1, 1e-6)
    except Exception:
        return out
        
    for d in doses:
        td = float(d[0])
        amt = float(d[1])
        ti = float(d[2]) if len(d) > 2 else float(default_tinf)
        if amt <= 0:
            continue
        if ti <= 0.02:
            dt = t_obs - td
            mask = dt >= 0
            if np.any(mask):
                dt_m = dt[mask]
                conc_d = np.zeros(len(dt_m))
                for i in range(3):
                    conc_d += amt * A[i] * np.exp(-lam[i] * dt_m)
                out[mask] += conc_d
        else:
            R = amt / ti
            dt = t_obs - td
            mask_inf = (dt >= 0) & (dt <= ti)
            mask_post = dt > ti
            if np.any(mask_inf):
                dt_i = dt[mask_inf]
                conc_i = np.zeros(len(dt_i))
                for i in range(3):
                    conc_i += (R * A[i] / lam[i]) * (1.0 - np.exp(-lam[i] * dt_i))
                out[mask_inf] += conc_i
            if np.any(mask_post):
                dt_p = dt[mask_post]
                conc_p = np.zeros(len(dt_p))
                for i in range(3):
                    factor = (R * A[i] / lam[i]) * (1.0 - np.exp(-lam[i] * ti))
                    conc_p += factor * np.exp(-lam[i] * (dt_p - ti))
                out[mask_post] += conc_p
    return out[0] if scalar else out


def solve_3cpt_oral_multidose(doses, t_obs, ka, V1, CL, Q2, V2, Q3, V3):
    """Bộ giải đa liều giải tích chính xác cho 3-ngăn đường uống (Oral hấp thu bậc 1)."""
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    out = np.zeros(len(t_obs), dtype=float)
    
    k10 = CL / max(V1, 1e-6)
    k12 = Q2 / max(V1, 1e-6)
    k21 = Q2 / max(V2, 1e-6)
    k13 = Q3 / max(V1, 1e-6)
    k31 = Q3 / max(V3, 1e-6)
    
    K = np.array([
        [-(k10 + k12 + k13), k21, k31],
        [k12, -k21, 0.0],
        [k13, 0.0, -k31]
    ])
    try:
        eigvals, eigvecs = np.linalg.eig(-K)
        idx = np.argsort(eigvals)[::-1]
        lam = np.maximum(np.real(eigvals[idx]), 1e-9)
        V_mat = np.real(eigvecs[:, idx])
        inv_V = np.linalg.inv(V_mat)
        c_unit = inv_V @ np.array([1.0, 0.0, 0.0])
        A = (c_unit * V_mat[0, :]) / max(V1, 1e-6)
    except Exception:
        return out
        
    for d in doses:
        td = float(d[0])
        amt = float(d[1])
        if amt <= 0:
            continue
        dt = t_obs - td
        mask = dt >= 0
        if np.any(mask):
            dt_m = dt[mask]
            conc_d = np.zeros(len(dt_m))
            for i in range(3):
                denom = ka - lam[i]
                if abs(denom) > 1e-6:
                    conc_d += amt * ka * A[i] * (np.exp(-lam[i] * dt_m) - np.exp(-ka * dt_m)) / denom
                else:
                    conc_d += amt * ka * A[i] * dt_m * np.exp(-ka * dt_m)
            out[mask] += conc_d
    return out[0] if scalar else out


def solve_mm_multidose(doses, t_obs, V, Vmax, Km):
    """Bộ giải đa liều phi tuyến bão hòa Michaelis-Menten qua bước nhảy liều và nghiệm Lambert-W."""
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    if len(t_obs) == 0:
        return np.zeros_like(t_obs)
    t_sorted_idx = np.argsort(t_obs)
    t_sorted = t_obs[t_sorted_idx]
    
    events = []
    for d in doses:
        events.append((float(d[0]), 'dose', float(d[1])))
    for i, to in enumerate(t_sorted):
        events.append((to, 'obs', i))
    events.sort(key=lambda x: (x[0], 0 if x[1] == 'dose' else 1))
    
    out_sorted = np.zeros(len(t_obs), dtype=float)
    t_curr = 0.0
    c_curr = 0.0
    
    for te, etype, val in events:
        dt = te - t_curr
        if dt > 1e-9 and c_curr > 1e-9:
            w0 = c_curr / max(Km, 1e-6)
            x = w0 + np.log(max(w0, 1e-300)) - (Vmax / (max(V, 1e-6) * max(Km, 1e-6))) * dt
            u = np.log(max(x, 1e-300)) if x > 1 else x
            for _ in range(25):
                eu = np.exp(np.clip(u, -100, 100))
                u = u - (eu + u - x) / (eu + 1.0)
            c_curr = max(0.0, Km * np.exp(np.clip(u, -100, 50)))
        t_curr = te
        if etype == 'dose':
            c_curr += val / max(V, 1e-6)
        elif etype == 'obs':
            out_sorted[val] = c_curr
            
    out = np.zeros(len(t_obs), dtype=float)
    out[t_sorted_idx] = out_sorted
    return out[0] if scalar else out


def _eval_regressor_at(events, t_val, interp="linear"):
    """Đánh giá giá trị regressor tại thời điểm t_val (linearInterpolation hoặc lastValue chuẩn Monolix)."""
    if not events:
        return np.nan
    if len(events) == 1 or t_val <= events[0][0]:
        return float(events[0][1])
    if t_val >= events[-1][0]:
        return float(events[-1][1])
    # Binary search
    lo, hi = 0, len(events) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if events[mid][0] <= t_val:
            lo = mid
        else:
            hi = mid
    t0, v0 = events[lo]
    t1, v1 = events[hi]
    if interp == "last" or t1 <= t0:
        return float(v0)
    w = (t_val - t0) / (t1 - t0)
    return float(v0 + w * (v1 - v0))


def _exp_conv_I(lam, ka, dt):
    """Exact integral int_0^dt exp(-lam*(dt-u)) * exp(-ka*u) du."""
    d = ka - lam
    if abs(d) < 1e-6:
        return dt * np.exp(-lam * dt)
    return (np.exp(-lam * dt) - np.exp(-ka * dt)) / d


_TV_REG_CACHE = {}


def solve_general_tv_multidose(model_name, doses, default_tinf, t_obs, base_params,
                               sub_cov_events, regressors):
    """
    Bộ giải đa liều tổng quát cho 1-ngăn & 2-ngăn (IV Bolus/Infusion & Oral có/không Tlag)
    hỗ trợ BẤT KỲ Time-Varying Regressor nào (chuẩn Monolix `use=regressor` với `linearInterpolation`
    hoặc `lastValue`) tác động lên bất kỳ tham số PK nào: P_cov(t) = P_base * (Reg(t) / Ref)^beta.
    Tối ưu tốc độ bằng cache lưới regressor + math.exp/sqrt (nhanh hơn ~10x trong vòng lặp SAEM/MCMC).
    """
    t_obs = np.asarray(t_obs, dtype=float)
    scalar = (t_obs.ndim == 0)
    if scalar:
        t_obs = t_obs.reshape(1)
    if not doses or len(t_obs) == 0:
        return 0.0 if scalar else np.zeros(len(t_obs), dtype=float)

    is_oral = ("Oral" in model_name)
    is_2cpt = ("2-Compartment" in model_name)
    tlag = float(base_params.get("Tlag", 0.0)) if "Tlag" in model_name else 0.0
    t_max = float(t_obs.max())
    _exp = math.exp
    _sqrt = math.sqrt

    # Cache resolved & sorted regressor arrays (t_ev, v_ev) per subject
    reg_sig = tuple((rg["param"], rg["col"], float(rg["ref"]), float(rg["beta"]), rg.get("interp", "linear")) for rg in (regressors or []))
    cache_key = (id(sub_cov_events), reg_sig)
    reg_resolved = _TV_REG_CACHE.get(cache_key)
    if reg_resolved is None:
        reg_resolved = []
        for p_nm, col, ref_v, b_val, interp in reg_sig:
            if b_val == 0.0 or ref_v <= 0.0:
                continue
            ev = sub_cov_events.get(col) if isinstance(sub_cov_events, dict) else None
            if not ev and isinstance(sub_cov_events, dict):
                cl = col.lower()
                for k_ev, v_ev in sub_cov_events.items():
                    kl = k_ev.lower()
                    if kl == cl or (cl == "tbil" and "total_bilirubin" in kl) or (cl == "total_bilirubin" and kl == "tbil"):
                        ev = v_ev
                        break
            if ev:
                ev_s = sorted([(float(te), float(ve)) for te, ve in ev if np.isfinite(ve) and ve > 0.0], key=lambda x: x[0])
                if ev_s:
                    t_arr = np.array([x[0] for x in ev_s], dtype=float)
                    m_arr = (np.array([x[1] for x in ev_s], dtype=float) / ref_v) ** b_val
                    reg_resolved.append((p_nm, t_arr, m_arr, interp))
        if len(_TV_REG_CACHE) > 2048:
            _TV_REG_CACHE.clear()
        _TV_REG_CACHE[cache_key] = reg_resolved

    # Build sorted event grid (doses + observations + regressor knots)
    dose_arrivals = {}
    inf_intervals = []
    time_pts = set(float(to) for to in t_obs if to >= 0.0)
    if is_oral:
        for d_item in doses:
            td = float(d_item[0])
            if td > t_max + 1e-9:
                continue
            t_arr = td + tlag
            if t_arr <= t_max + 1e-9:
                dose_arrivals[t_arr] = dose_arrivals.get(t_arr, 0.0) + float(d_item[1])
                time_pts.add(t_arr)
    else:
        is_bolus = ("Bolus" in model_name)
        for d_item in doses:
            td = float(d_item[0])
            if td > t_max + 1e-9:
                continue
            amt = float(d_item[1])
            ti = 0.01 if is_bolus else max(float(d_item[2]) if len(d_item) > 2 else float(default_tinf), 0.001)
            inf_intervals.append((td, td + ti, amt / ti))
            time_pts.add(td)
            if td + ti <= t_max + 1e-9:
                time_pts.add(td + ti)

    for _, t_arr, _, _ in reg_resolved:
        for te in t_arr:
            if 0.0 <= te <= t_max:
                time_pts.add(float(te))

    grid = sorted(time_pts)
    n_g = len(grid)
    if n_g == 0:
        return 0.0 if scalar else np.zeros(len(t_obs), dtype=float)

    # Vectorized evaluation of regressor multipliers at all interval midpoints at once!
    n_step = n_g - 1
    if n_step > 0:
        g_arr = np.array(grid, dtype=float)
        t_mids = 0.5 * (g_arr[:-1] + g_arr[1:])
        dt_arr = g_arr[1:] - g_arr[:-1]
    else:
        t_mids = np.empty(0, dtype=float)
        dt_arr = np.empty(0, dtype=float)

    base_ka = max(float(base_params.get("ka", 1.0)), 1e-9) if is_oral else 0.0
    base_V1 = max(float(base_params.get("V1", base_params.get("V", 1.0))), 1e-6)
    base_CL = max(float(base_params.get("CL", 1.0)), 1e-9)
    base_Q = max(float(base_params.get("Q", 1.0)), 1e-9) if is_2cpt else 0.0
    base_V2 = max(float(base_params.get("V2", 1.0)), 1e-6) if is_2cpt else 1.0

    # Precompute per-step parameter arrays (only where regressors apply)
    cl_mult = np.ones(n_step, dtype=float)
    v1_mult = np.ones(n_step, dtype=float)
    v2_mult = np.ones(n_step, dtype=float)
    q_mult = np.ones(n_step, dtype=float)
    ka_mult = np.ones(n_step, dtype=float)
    v1_node_mult = np.ones(n_g, dtype=float)

    if n_step > 0 and reg_resolved:
        for p_nm, t_arr, m_arr, interp in reg_resolved:
            if interp == "last":
                idx_m = np.clip(np.searchsorted(t_arr, t_mids, side="right") - 1, 0, len(m_arr) - 1)
                mv = m_arr[idx_m]
            else:
                mv = np.interp(t_mids, t_arr, m_arr)
            if p_nm == "CL":
                cl_mult *= mv
            elif p_nm in ("V1", "V"):
                v1_mult *= mv
                if interp == "last":
                    idx_n = np.clip(np.searchsorted(t_arr, g_arr, side="right") - 1, 0, len(m_arr) - 1)
                    v1_node_mult *= m_arr[idx_n]
                else:
                    v1_node_mult *= np.interp(g_arr, t_arr, m_arr)
            elif p_nm == "V2":
                v2_mult *= mv
            elif p_nm == "Q":
                q_mult *= mv
            elif p_nm == "ka":
                ka_mult *= mv

    # Tight scalar loop using math.exp & math.sqrt (zero NumPy scalar overhead!)
    Ad, A1, A2 = 0.0, 0.0, 0.0
    obs_conc = {}
    t0 = grid[0]
    if t0 in dose_arrivals:
        Ad += dose_arrivals[t0]
    obs_conc[t0] = A1 / (base_V1 * v1_node_mult[0])

    cl_l = cl_mult.tolist()
    v1_l = v1_mult.tolist()
    v2_l = v2_mult.tolist()
    q_l = q_mult.tolist()
    ka_l = ka_mult.tolist()
    dt_l = dt_arr.tolist()
    tm_l = t_mids.tolist()
    v1n_l = v1_node_mult.tolist()

    for idx_r in range(n_step):
        dt = dt_l[idx_r]
        tb = grid[idx_r + 1]
        if dt > 1e-12:
            V1 = base_V1 * v1_l[idx_r]
            CL = base_CL * cl_l[idx_r]
            k10 = CL / V1

            R_inf = 0.0
            if inf_intervals:
                tm = tm_l[idx_r]
                for t_st, t_en, r_val in inf_intervals:
                    if t_st <= tm < t_en:
                        R_inf += r_val

            if not is_2cpt:
                e_k = _exp(-k10 * dt)
                A1_new = A1 * e_k
                if is_oral and Ad > 0.0:
                    ka = base_ka * ka_l[idx_r]
                    d_ak = ka - k10
                    I_k = dt * e_k if abs(d_ak) < 1e-6 else (e_k - _exp(-ka * dt)) / d_ak
                    A1_new += ka * Ad * I_k
                    Ad *= _exp(-ka * dt)
                if R_inf > 0.0:
                    A1_new += (R_inf / k10) * (1.0 - e_k)
                A1 = A1_new
            else:
                Q = base_Q * q_l[idx_r]
                V2 = base_V2 * v2_l[idx_r]
                k12 = Q / V1
                k21 = Q / V2
                S = k10 + k12 + k21
                P_k = k10 * k21
                disc_sq = S * S - 4.0 * P_k
                disc = _sqrt(disc_sq if disc_sq > 1e-30 else 1e-30)
                al = 0.5 * (S + disc)
                if al < 1e-9:
                    al = 1e-9
                be = 0.5 * (S - disc)
                if be < 1e-9:
                    be = 1e-9
                diff = be - al
                if abs(diff) < 1e-9:
                    diff = 1e-9
                inv_diff = 1.0 / diff
                e_a = _exp(-al * dt)
                e_b = _exp(-be * dt)

                m11 = ((k21 - al) * e_a - (k21 - be) * e_b) * inv_diff
                m12 = k21 * (e_a - e_b) * inv_diff
                m21 = k12 * (e_a - e_b) * inv_diff
                m22 = ((k10 + k12 - al) * e_a - (k10 + k12 - be) * e_b) * inv_diff

                A1_new = m11 * A1 + m12 * A2
                A2_new = m21 * A1 + m22 * A2

                if is_oral and Ad > 0.0:
                    ka = base_ka * ka_l[idx_r]
                    e_ka = _exp(-ka * dt)
                    da = ka - al
                    db = ka - be
                    Ia = dt * e_a if abs(da) < 1e-6 else (e_a - e_ka) / da
                    Ib = dt * e_b if abs(db) < 1e-6 else (e_b - e_ka) / db
                    ka_ad = ka * Ad * inv_diff
                    A1_new += ka_ad * ((k21 - al) * Ia - (k21 - be) * Ib)
                    A2_new += ka_ad * k12 * (Ia - Ib)
                    Ad *= e_ka
                if R_inf > 0.0:
                    Ja = (1.0 - e_a) / al
                    Jb = (1.0 - e_b) / be
                    r_d = R_inf * inv_diff
                    A1_new += r_d * ((k21 - al) * Ja - (k21 - be) * Jb)
                    A2_new += r_d * k12 * (Ja - Jb)

                A1, A2 = A1_new, A2_new

        if tb in dose_arrivals:
            Ad += dose_arrivals[tb]
        c_b = A1 / (base_V1 * v1n_l[idx_r + 1])
        obs_conc[tb] = c_b if c_b > 0.0 else 0.0

    out = np.array([obs_conc.get(float(to), 0.0) for to in t_obs], dtype=float)
    return float(out[0]) if scalar else out


def parse_mlxtran_model_txt(txt_content):
    """
    Phân tích tệp mô hình cấu trúc Monolix (.txt), ví dụ POD_V2_TBIL_CL.txt:
    - Nhận diện mô hình cấu trúc (1/2 ngăn, IV/Oral, có/không Tlag).
    - Nhận diện khai báo `COL = {use=regressor}`.
    - Nhận diện phương trình dạng power `Pcov = P * ((COL / REF)^COEF)` để tự động
      thiết lập danh sách `regressors` cho SimDx.
    """
    text = str(txt_content)
    # 1. Detect regressor columns
    reg_cols = re.findall(r"(\w+)\s*=\s*\{\s*use\s*=\s*regressor\s*\}", text, flags=re.IGNORECASE)

    # 2. Detect power equations: e.g. V2cov = V2*((POD/14)^x) or Clcov = Cl*((TBIL/25.9)^y)
    eq_pattern = re.compile(
        r"(\w+)\s*=\s*(\w+)\s*\*\s*\(\s*\(\s*(\w+)\s*/\s*([0-9]+(?:\.[0-9]+)?)\s*\)\s*\^\s*(\w+)\s*\)"
    )
    param_norm = {"cl": "CL", "v": "V", "v1": "V1", "v2": "V2", "q": "Q", "ka": "ka", "tlag": "Tlag"}
    regressors = []
    for lhs, base_p, col, ref_s, coef_name in eq_pattern.findall(text):
        p_canon = param_norm.get(base_p.lower(), base_p)
        regressors.append({
            "param": p_canon,
            "col": col,
            "ref": float(ref_s),
            "coef_name": coef_name,
            "beta": 0.0,
            "interp": "linear",
        })

    # 3. Detect structural model from pkmodel(...) or inputs
    has_tlag = bool(re.search(r"\bTlag\b", text, flags=re.IGNORECASE))
    has_ka = bool(re.search(r"\bka\b", text, flags=re.IGNORECASE))
    has_2cpt = bool(re.search(r"\b(V2|Q|k12|k21)\b", text))
    if has_ka:
        if has_2cpt:
            model_name = "2-Compartment (Oral with Tlag)" if has_tlag else "2-Compartment (Oral)"
        else:
            model_name = "1-Compartment (Oral with Tlag)" if has_tlag else "1-Compartment (Oral)"
    else:
        if has_2cpt:
            model_name = "2-Compartment (IV Infusion)"
        else:
            model_name = "1-Compartment IV infusion (multi-dose)"

    return {
        "model_name": model_name,
        "regressor_cols": reg_cols,
        "regressors": regressors,
    }


def solve_1cpt_infusion(doses, tinf, t_obs, cl_events, V, v_events=None):
    """
    Event-driven structural solver for 1-Compartment IV infusion with multi-dose,
    overlapping infusions, and time-varying CL/V (LOCF).
    """
    t_obs = np.asarray(t_obs, dtype=float)
    scalar_input = (t_obs.ndim == 0)
    if scalar_input:
        t_obs = t_obs.reshape(1)

    infusions = []
    for d in doses:
        td = float(d[0])
        amt = float(d[1])
        ti = float(d[2]) if len(d) > 2 else float(tinf)
        if ti <= 0:
            raise ValueError(f"Infusion duration must be > 0, got {ti}")
        infusions.append((td, td + ti, amt / ti))

    if isinstance(cl_events, (int, float, np.floating)):
        cl_sorted = [(0.0, float(cl_events))]
    else:
        cl_sorted = sorted([(float(t), float(v)) for t, v in cl_events], key=lambda x: x[0])
        if not cl_sorted or cl_sorted[0][0] > 0.0:
            first_val = cl_sorted[0][1] if cl_sorted else 1.0
            cl_sorted.insert(0, (0.0, first_val))

    if v_events is None or isinstance(v_events, (int, float, np.floating)):
        base_v = float(V if v_events is None else v_events)
        v_sorted = [(0.0, base_v)]
    else:
        v_sorted = sorted([(float(t), float(v)) for t, v in v_events], key=lambda x: x[0])
        if not v_sorted or v_sorted[0][0] > 0.0:
            first_val = v_sorted[0][1] if v_sorted else float(V)
            v_sorted.insert(0, (0.0, first_val))

    t_set = set([0.0])
    for ts, te, _ in infusions:
        t_set.add(ts)
        t_set.add(te)
    for tc, _ in cl_sorted:
        t_set.add(tc)
    for tv, _ in v_sorted:
        t_set.add(tv)
    for to in t_obs:
        t_set.add(to)

    t_grid = np.array(sorted(t_set))
    cl_t = np.array([c[0] for c in cl_sorted])
    cl_v = np.array([c[1] for c in cl_sorted])
    v_t = np.array([c[0] for c in v_sorted])
    v_v = np.array([c[1] for c in v_sorted])

    A = 0.0
    conc_map = {}

    for i in range(len(t_grid)):
        t_curr = t_grid[i]
        idx_v_curr = np.searchsorted(v_t, t_curr, side='right') - 1
        V_curr = v_v[max(0, idx_v_curr)]
        
        if t_curr in t_obs:
            conc_map[t_curr] = A / V_curr

        if i == len(t_grid) - 1:
            break

        t_next = t_grid[i + 1]
        dt = t_next - t_curr
        if dt <= 0:
            continue

        t_mid = (t_curr + t_next) / 2.0
        R = sum(rate for ts, te, rate in infusions if ts <= t_mid < te)
        idx_cl = np.searchsorted(cl_t, t_mid, side='right') - 1
        CL_active = cl_v[max(0, idx_cl)]
        idx_v = np.searchsorted(v_t, t_mid, side='right') - 1
        V_active = v_v[max(0, idx_v)]
        
        k = CL_active / V_active
        kd = k * dt
        exp_kd = np.exp(-kd)
        if kd < 1e-6:
            phi_val = dt * (1.0 - 0.5 * kd + (kd**2) / 6.0 - (kd**3) / 24.0)
        else:
            phi_val = (1.0 - exp_kd) / k
        A = A * exp_kd + R * phi_val

    res = np.array([conc_map[to] for to in t_obs])
    return res[0] if scalar_input else res


MODELS = {
    "1-Compartment (Oral)": dict(fn=model_1cpt_oral, params=["ka", "V", "CL"],
                                 defaults=[1.2, 20.0, 5.0], units=["1/h", "L", "L/h"],
                                 ranges=[(0.1, 5.0), (5.0, 100.0), (1.0, 30.0)]),
    "1-Compartment (Oral with Tlag)": dict(fn=None, params=["Tlag", "ka", "V", "CL"],
                                           defaults=[0.5, 1.2, 20.0, 5.0], units=["h", "1/h", "L", "L/h"],
                                           ranges=[(0.01, 5.0), (0.1, 5.0), (5.0, 100.0), (1.0, 30.0)]),
    "1-Compartment (IV Bolus)": dict(fn=model_1cpt_iv, params=["V", "CL"],
                                     defaults=[20.0, 5.0], units=["L", "L/h"],
                                     ranges=[(5.0, 100.0), (1.0, 30.0)]),
    "1-Compartment (IV Infusion)": dict(fn=None, params=["V", "CL"],
                                        defaults=[20.0, 5.0], units=["L", "L/h"],
                                        ranges=[(5.0, 100.0), (1.0, 30.0)]),
    "1-Compartment (IV Bolus - Rate k)": dict(fn=None, params=["V", "k"],
                                              defaults=[20.0, 0.25], units=["L", "1/h"],
                                              ranges=[(5.0, 100.0), (0.01, 2.0)]),
    "1-Compartment (IV Infusion - Rate k)": dict(fn=None, params=["V", "k"],
                                                 defaults=[20.0, 0.25], units=["L", "1/h"],
                                                 ranges=[(5.0, 100.0), (0.01, 2.0)]),
    "2-Compartment (Oral)": dict(fn=model_2cpt_oral, params=["ka", "V1", "CL", "Q", "V2"],
                                 defaults=[1.2, 15.0, 4.0, 8.0, 40.0],
                                 units=["1/h", "L", "L/h", "L/h", "L"],
                                 ranges=[(0.1, 5.0), (5.0, 50.0), (1.0, 20.0), (1.0, 30.0), (10.0, 150.0)]),
    "2-Compartment (Oral with Tlag)": dict(fn=None, params=["Tlag", "ka", "V1", "CL", "Q", "V2"],
                                           defaults=[0.5, 1.2, 15.0, 4.0, 8.0, 40.0],
                                           units=["h", "1/h", "L", "L/h", "L/h", "L"],
                                           ranges=[(0.01, 5.0), (0.1, 5.0), (5.0, 50.0), (1.0, 20.0), (1.0, 30.0), (10.0, 150.0)]),
    "2-Compartment (Oral with Tlag — POD/TBIL)": dict(
        fn=None,
        params=["Tlag", "ka", "V1", "CL", "Q", "V2"],
        defaults=[0.85, 1.08, 200.0, 8.2, 86.0, 2880.0],
        units=["h", "1/h", "L", "L/h", "L/h", "L"],
        ranges=[(0.01, 5.0), (0.05, 10.0), (10.0, 1000.0), (0.5, 50.0), (1.0, 300.0), (50.0, 5000.0)],
        default_regressors=[
            {"param": "V2", "col": "POD", "ref": 14.0, "beta": 1.47, "interp": "linear"},
            {"param": "CL", "col": "TOTAL_BILIRUBIN", "ref": 25.9, "beta": -0.40, "interp": "linear"},
        ],
    ),
    "1-Compartment (Oral — Zero-Order Tk0)": dict(
        fn=None,
        params=["Tk0", "V", "CL"],
        defaults=[2.0, 20.0, 5.0],
        units=["h", "L", "L/h"],
        ranges=[(0.1, 12.0), (5.0, 100.0), (0.5, 30.0)],
    ),
    "2-Compartment (Oral — Zero-Order Tk0)": dict(
        fn=None,
        params=["Tk0", "V1", "CL", "Q", "V2"],
        defaults=[2.0, 15.0, 5.0, 8.0, 40.0],
        units=["h", "L", "L/h", "L/h", "L"],
        ranges=[(0.1, 12.0), (5.0, 100.0), (0.5, 30.0), (1.0, 50.0), (10.0, 200.0)],
    ),
    "2-Compartment (IV Infusion)": dict(fn=model_2cpt_iv, params=["V1", "CL", "Q", "V2"],
                                        defaults=[15.0, 5.0, 8.0, 30.0],
                                        units=["L", "L/h", "L/h", "L"],
                                        ranges=[(5.0, 50.0), (0.5, 30.0), (1.0, 30.0), (10.0, 150.0)]),
    "2-Compartment (IV Bolus)": dict(fn=model_2cpt_iv, params=["V1", "CL", "Q", "V2"],
                                     defaults=[15.0, 5.0, 8.0, 30.0],
                                     units=["L", "L/h", "L/h", "L"],
                                     ranges=[(5.0, 50.0), (0.5, 30.0), (1.0, 30.0), (10.0, 150.0)]),
    "2-Compartment (IV Bolus - Rate k)": dict(fn=None, params=["V", "k12", "k21", "k"],
                                              defaults=[15.0, 0.5, 0.2, 0.3], units=["L", "1/h", "1/h", "1/h"],
                                              ranges=[(5.0, 50.0), (0.01, 5.0), (0.01, 5.0), (0.01, 2.0)]),
    "2-Compartment (IV Infusion - Rate k)": dict(fn=None, params=["V", "k12", "k21", "k"],
                                                 defaults=[15.0, 0.5, 0.2, 0.3], units=["L", "1/h", "1/h", "1/h"],
                                                 ranges=[(5.0, 50.0), (0.01, 5.0), (0.01, 5.0), (0.01, 2.0)]),
    "3-Compartment (Oral)": dict(fn=None, params=["ka", "V1", "CL", "Q2", "V2", "Q3", "V3"],
                                 defaults=[1.2, 12.0, 4.0, 6.0, 25.0, 3.0, 60.0],
                                 units=["1/h", "L", "L/h", "L/h", "L", "L/h", "L"],
                                 ranges=[(0.1, 5.0), (3.0, 40.0), (0.5, 20.0), (0.5, 20.0), (5.0, 80.0), (0.5, 20.0), (10.0, 200.0)]),
    "3-Compartment (Oral with Tlag)": dict(
        fn=None,
        params=["Tlag", "ka", "V1", "CL", "Q2", "V2", "Q3", "V3"],
        defaults=[0.5, 1.2, 12.0, 4.0, 6.0, 25.0, 3.0, 60.0],
        units=["h", "1/h", "L", "L/h", "L/h", "L", "L/h", "L"],
        ranges=[(0.01, 5.0), (0.1, 5.0), (3.0, 40.0), (0.5, 20.0), (0.5, 20.0), (5.0, 80.0), (0.5, 20.0), (10.0, 200.0)],
    ),
    "3-Compartment (IV Infusion)": dict(fn=None, params=["V1", "CL", "Q2", "V2", "Q3", "V3"],
                                        defaults=[12.0, 4.0, 6.0, 25.0, 3.0, 60.0],
                                        units=["L", "L/h", "L/h", "L", "L/h", "L"],
                                        ranges=[(3.0, 40.0), (0.5, 20.0), (0.5, 20.0), (5.0, 80.0), (0.5, 20.0), (10.0, 200.0)]),
    "3-Compartment (IV Bolus)": dict(fn=None, params=["V1", "CL", "Q2", "V2", "Q3", "V3"],
                                     defaults=[12.0, 4.0, 6.0, 25.0, 3.0, 60.0],
                                     units=["L", "L/h", "L/h", "L", "L/h", "L"],
                                     ranges=[(3.0, 40.0), (0.5, 20.0), (0.5, 20.0), (5.0, 80.0), (0.5, 20.0), (10.0, 200.0)]),
    "Michaelis-Menten": dict(fn=model_mm, params=["V", "Vmax", "Km"],
                             defaults=[20.0, 10.0, 2.0], units=["L", "mg/h", "mg/L"],
                             ranges=[(5.0, 50.0), (1.0, 50.0), (0.1, 20.0)]),
    "1-Compartment IV infusion (multi-dose)": dict(fn=None, params=["CL", "V"],
                                                   defaults=[5.0, 40.0], units=["L/h", "L"],
                                                   ranges=[(0.5, 30.0), (5.0, 150.0)]),
    "Direct Emax (PD)": dict(fn=None, params=["E0", "Emax", "EC50"],
                             defaults=[0.0, 100.0, 10.0], units=["", "", "mg/L"],
                             ranges=[(0.0, 100.0), (1.0, 500.0), (0.1, 100.0)]),
    "Sigmoidal Emax (PD)": dict(fn=None, params=["E0", "Emax", "EC50", "gamma"],
                                defaults=[0.0, 100.0, 10.0, 1.0], units=["", "", "mg/L", ""],
                                ranges=[(0.0, 100.0), (1.0, 500.0), (0.1, 100.0), (0.1, 5.0)]),
    "Inhibitory Emax (PD)": dict(fn=None, params=["E0", "Imax", "IC50"],
                                 defaults=[100.0, 1.0, 10.0], units=["", "", "mg/L"],
                                 ranges=[(1.0, 500.0), (0.01, 1.0), (0.1, 100.0)]),
    "Turnover Inhibition (PD)": dict(fn=None, params=["Rin", "kout", "Imax", "IC50"],
                                     defaults=[10.0, 0.1, 1.0, 10.0], units=["1/h", "1/h", "", "mg/L"],
                                     ranges=[(0.1, 100.0), (0.001, 5.0), (0.01, 1.0), (0.1, 100.0)]),
    "Turnover Stimulation (PD)": dict(fn=None, params=["Rin", "kout", "Smax", "SC50"],
                                      defaults=[10.0, 0.1, 5.0, 10.0], units=["1/h", "1/h", "", "mg/L"],
                                      ranges=[(0.1, 100.0), (0.001, 5.0), (0.1, 20.0), (0.1, 100.0)]),
    "PKPD Link Direct": dict(fn=None, params=["V", "CL", "E0", "Emax", "EC50"],
                             defaults=[20.0, 5.0, 0.0, 100.0, 10.0], units=["L", "L/h", "", "", "mg/L"],
                             ranges=[(5.0, 100.0), (1.0, 30.0), (0.0, 100.0), (1.0, 500.0), (0.1, 100.0)]),
    "TMDD Quasi-Equilibrium": dict(fn=None, params=["V1", "kel", "kint", "KD", "Rtot"],
                                   defaults=[5.0, 0.1, 0.05, 0.1, 10.0], units=["L", "1/h", "1/h", "nM", "nM"],
                                   ranges=[(1.0, 20.0), (0.01, 2.0), (0.001, 1.0), (0.001, 10.0), (0.1, 100.0)]),
    "TTE Weibull": dict(fn=None, params=["lambda", "beta"],
                        defaults=[0.05, 1.2], units=["1/h", ""],
                        ranges=[(0.001, 2.0), (0.1, 5.0)]),
}


def predict(model_name, t, dose, phi, data=None, sub_doses=None, sub_cov=None,
            beta=None, cov_model=None, cov_mode=None, tinf=1.0, subject_ids=None):
    """phi [M,P] = log tham số cá thể. Trả về [M,T]; giá trị không hữu hạn -> 0 / 1e30."""
    has_sub_doses = (sub_doses is not None) or (data is not None and "sub_doses" in data)
    
    if has_sub_doses or model_name in MODELS:
        M = phi.shape[0]
        T = t.shape[1] if hasattr(t, "shape") and t.ndim > 1 else len(t)
        out = np.zeros((M, T), dtype=float)
        
        ids = data.get("ids", None) if data is not None else None
        N = len(ids) if ids is not None else M
        default_tinf = data.get("tinf", tinf) if data is not None else tinf
        ref_medians = data.get("ref_medians", {}) if data is not None else {}
        active_cov_mode = cov_mode if cov_mode is not None else (data.get("cov_mode", "time-varying") if data else "time-varying")
        
        active_regressors = data.get("regressors", None) if data is not None else None
        if not active_regressors and model_name in MODELS and MODELS[model_name].get("default_regressors"):
            active_regressors = MODELS[model_name]["default_regressors"]
        has_general_reg = bool(active_regressors) and (data is not None and "sub_cov_events" in data)
        has_time_varying = (
            has_general_reg or (
                active_cov_mode == "time-varying" and
                data is not None and
                "sub_cov_events" in data and
                cov_model is not None and
                bool(cov_model.get("CL", []))
            )
        )
        
        if subject_ids is None:
            if M == N:
                subject_ids = ids if ids is not None else np.arange(N)
            elif has_time_varying:
                raise ValueError("subject_ids must be explicitly provided when M != N with time-varying covariates")

        # ── Fast-path vector hóa toàn bộ M mẫu khi cùng 1 bệnh nhân (IS / NPDE: nhanh gấp 50-200x) ──
        if (
            M > 8 and not has_time_varying and subject_ids is not None
            and len(subject_ids) == M and np.all(subject_ids == subject_ids[0])
            and model_name in (
                "1-Compartment (Oral)", "2-Compartment (Oral)",
                "1-Compartment IV infusion (multi-dose)", "1-Compartment (IV Infusion)", "1-Compartment (IV Bolus)",
                "2-Compartment (IV Infusion)", "2-Compartment (IV Bolus)",
            )
        ):
            sid0 = subject_ids[0]
            if sub_doses is not None and len(sub_doses) > 0:
                d0 = sub_doses[0]
            elif data is not None and "sub_doses" in data and sid0 in data["sub_doses"]:
                d0 = data["sub_doses"][sid0]
            else:
                d_val0 = float(dose[0, 0] if hasattr(dose, "shape") and dose.ndim > 1 else (dose[0] if hasattr(dose, "__len__") else dose))
                d0 = [(0.0, d_val0, default_tinf)]
            if "Bolus" in model_name:
                d0 = [(x[0], x[1], 0.01) for x in d0]
            t0 = t[0] if hasattr(t, "shape") and t.ndim > 1 else np.asarray(t, dtype=float)
            if not d0:
                return np.zeros((M, T), dtype=float)
            td = np.array([float(x[0]) for x in d0], dtype=float)[:, None]        # [D, 1]
            amt = np.array([float(x[1]) for x in d0], dtype=float)[:, None]       # [D, 1]
            dt = t0[None, :] - td                                                 # [D, T]
            act = dt >= 0.0
            dt_pos = np.where(act, dt, 0.0)                                       # [D, T]

            if model_name == "1-Compartment (Oral)":
                ka = np.exp(phi[:, 0])[:, None, None]                             # [M, 1, 1]
                V = np.maximum(np.exp(phi[:, 1]), 1e-6)[:, None, None]
                CL = np.exp(phi[:, 2])[:, None, None]
                k = CL / V
                d_ak = ka - k
                small = np.abs(d_ak) < 1e-6
                dt3 = dt_pos[None, :, :]                                          # [1, D, T]
                amt3 = amt[None, :, :]
                c_reg = (amt3 * ka / (V * np.where(small, 1.0, d_ak))) * (np.exp(-k * dt3) - np.exp(-ka * dt3))
                c_sm = (amt3 * ka / V) * dt3 * np.exp(-k * dt3)
                val = np.where(small, c_sm, c_reg)
                out = np.where(act[None, :, :], val, 0.0).sum(axis=1)
                return np.where(np.isfinite(out), out, 1e30)

            elif model_name == "2-Compartment (Oral)":
                ka = np.exp(phi[:, 0])
                V1 = np.maximum(np.exp(phi[:, 1]), 1e-6)
                CL = np.exp(phi[:, 2])
                Q = np.exp(phi[:, 3])
                V2 = np.maximum(np.exp(phi[:, 4]), 1e-6)
                k10, k12, k21 = CL / V1, Q / V1, Q / V2
                S = k10 + k12 + k21
                P_k = k10 * k21
                disc = np.sqrt(np.maximum(S * S - 4.0 * P_k, 1e-30))
                al = np.maximum((S + disc) / 2.0, 1e-9)
                be = np.maximum((S - disc) / 2.0, 1e-9)
                ka = np.where(np.abs(ka - al) < 1e-5 * al, ka * (1.0 + 1e-4), ka)
                ka = np.where(np.abs(ka - be) < 1e-5 * be, ka * (1.0 + 1e-4), ka)
                A = ((k21 - al) / ((ka - al) * (be - al)))[:, None, None]
                B = ((k21 - be) / ((ka - be) * (al - be)))[:, None, None]
                Cc = ((k21 - ka) / ((al - ka) * (be - ka)))[:, None, None]
                dt3 = dt_pos[None, :, :]
                val = (amt[None, :, :] * (ka / V1)[:, None, None]) * (
                    A * np.exp(-al[:, None, None] * dt3)
                    + B * np.exp(-be[:, None, None] * dt3)
                    + Cc * np.exp(-ka[:, None, None] * dt3)
                )
                out = np.where(act[None, :, :], np.maximum(0.0, val), 0.0).sum(axis=1)
                return np.where(np.isfinite(out), out, 1e30)

            elif model_name in ("1-Compartment IV infusion (multi-dose)", "1-Compartment (IV Infusion)", "1-Compartment (IV Bolus)"):
                if model_name == "1-Compartment IV infusion (multi-dose)":
                    CL = np.exp(phi[:, 0])[:, None, None]
                    V = np.maximum(np.exp(phi[:, 1]), 1e-6)[:, None, None]
                else:
                    V = np.maximum(np.exp(phi[:, 0]), 1e-6)[:, None, None]
                    CL = np.exp(phi[:, 1])[:, None, None]
                ti = np.maximum(np.array([float(x[2]) if len(x) > 2 else float(default_tinf) for x in d0], dtype=float), 0.001)[:, None]
                R = amt / ti                                                      # [D, 1]
                in_inf = dt_pos <= ti
                t_dur = np.where(in_inf, dt_pos, ti)[None, :, :]
                t_el = np.where(in_inf, 0.0, dt_pos - ti)[None, :, :]
                k = CL / V
                val = (R[None, :, :] / np.maximum(CL, 1e-9)) * (1.0 - np.exp(-k * t_dur)) * np.exp(-k * t_el)
                out = np.where(act[None, :, :], val, 0.0).sum(axis=1)
                return np.where(np.isfinite(out), out, 1e30)

            elif model_name in ("2-Compartment (IV Infusion)", "2-Compartment (IV Bolus)"):
                V1 = np.maximum(np.exp(phi[:, 0]), 1e-6)
                CL = np.exp(phi[:, 1])
                Q = np.exp(phi[:, 2])
                V2 = np.maximum(np.exp(phi[:, 3]), 1e-6)
                k10, k12, k21 = CL / V1, Q / V1, Q / V2
                S = k10 + k12 + k21
                P_k = k10 * k21
                disc = np.sqrt(np.maximum(S * S - 4.0 * P_k, 1e-30))
                al = np.maximum((S + disc) / 2.0, 1e-9)
                be = np.maximum((S - disc) / 2.0, 1e-9)
                diff = np.where(np.abs(be - al) >= 1e-9, be - al, 1e-9)
                A = ((k21 - al) / diff)[:, None, None]
                B = ((k21 - be) / (-diff))[:, None, None]
                ti = np.maximum(np.array([float(x[2]) if len(x) > 2 else float(default_tinf) for x in d0], dtype=float), 0.001)[:, None]
                R = amt / ti
                in_inf = dt_pos <= ti
                t_dur = np.where(in_inf, dt_pos, ti)[None, :, :]
                t_el = np.where(in_inf, 0.0, dt_pos - ti)[None, :, :]
                al3, be3 = al[:, None, None], be[:, None, None]
                val = (R[None, :, :] / V1[:, None, None]) * (
                    (A / al3) * (1.0 - np.exp(-al3 * t_dur)) * np.exp(-al3 * t_el)
                    + (B / be3) * (1.0 - np.exp(-be3 * t_dur)) * np.exp(-be3 * t_el)
                )
                out = np.where(act[None, :, :], val, 0.0).sum(axis=1)
                return np.where(np.isfinite(out), out, 1e30)

        for m in range(M):
            if subject_ids is not None:
                s_val = subject_ids[m]
                if ids is not None and isinstance(s_val, (int, np.integer)) and s_val not in data.get("sub_doses", {}) and 0 <= s_val < len(ids):
                    sid = ids[s_val]
                else:
                    sid = s_val
            else:
                subj_idx = m % N
                sid = ids[subj_idx] if ids is not None else subj_idx
            
            if sub_doses is not None and m < len(sub_doses):
                d_list = sub_doses[m]
            elif data is not None and "sub_doses" in data and sid in data["sub_doses"]:
                d_list = data["sub_doses"][sid]
            else:
                d_val = float(dose[m, 0] if hasattr(dose, 'shape') and dose.ndim > 1 else (dose[m] if hasattr(dose, '__len__') else dose))
                d_list = [(0.0, d_val, default_tinf)]
            if "Bolus" in model_name:
                d_list = [(d[0], d[1], 0.01) for d in d_list]
                
            t_row = t[m] if hasattr(t, "shape") and t.ndim > 1 else t

            # ── General Time-Varying Regressor Solver (chuẩn Monolix use=regressor: POD, TBIL, CLCr...) ──
            if has_general_reg and model_name in MODELS:
                p_names_m = MODELS[model_name]["params"]
                base_p = {pn: float(np.exp(phi[m, idx_pn])) for idx_pn, pn in enumerate(p_names_m)}
                ev_sub = sub_cov[m] if (sub_cov is not None and m < len(sub_cov)) else data["sub_cov_events"].get(sid, {})
                out[m, :] = solve_general_tv_multidose(
                    model_name, d_list, default_tinf, t_row, base_p, ev_sub, active_regressors
                )
                continue

            if model_name == "1-Compartment IV infusion (multi-dose)":
                phi_cl = phi[m, 0]
                phi_v = phi[m, 1]
                V_val = float(np.exp(phi_v))
                cl_events = float(np.exp(phi_cl))
                
                if active_cov_mode == "time-varying" and data is not None and "sub_cov_events" in data:
                    cl_covs = cov_model.get("CL", []) if cov_model else []
                    beta_cl = None
                    if beta is not None and len(beta) > 0 and len(beta[0]) > 1:
                        beta_cl = beta[0][1:]
                        
                    if "CLCr_CG" in cl_covs:
                        if sid not in data["sub_cov_events"]:
                            raise KeyError(f"Subject {sid} not found in data['sub_cov_events']")
                        if "CLCr_CG" in data["sub_cov_events"][sid]:
                            events = data["sub_cov_events"][sid]["CLCr_CG"]
                            if events:
                                if "CLCr_CG" not in ref_medians:
                                    raise KeyError("Missing reference median for 'CLCr_CG' in data['ref_medians']")
                                ref_val = float(ref_medians["CLCr_CG"])
                                
                                if beta_cl is None:
                                    raise ValueError("Missing beta coefficient for covariate 'CLCr_CG'")
                                cov_idx = cl_covs.index("CLCr_CG")
                                if cov_idx >= len(beta_cl):
                                    raise ValueError(f"Beta coefficient for 'CLCr_CG' at index {cov_idx} missing from beta_cl (length {len(beta_cl)})")
                                b_coef = float(beta_cl[cov_idx])
                                
                                base_val = events[0][1]
                                base_shift = b_coef * np.log(base_val / ref_val)
                                cl_events = []
                                for te, ve in events:
                                    curr_shift = b_coef * np.log(ve / ref_val)
                                    cl_k = float(np.exp(phi_cl + (curr_shift - base_shift)))
                                    cl_events.append((te, cl_k))
                                
                c_pred = solve_1cpt_infusion(d_list, default_tinf, t_row, cl_events, V_val)
                out[m, :] = c_pred

            elif model_name == "1-Compartment (IV Infusion)":
                V_val = float(np.exp(phi[m, 0]))
                CL_val = float(np.exp(phi[m, 1]))
                out[m, :] = solve_1cpt_infusion(d_list, default_tinf, t_row, CL_val, V_val)
            
            elif model_name == "1-Compartment (IV Bolus)":
                V_val = float(np.exp(phi[m, 0]))
                CL_val = float(np.exp(phi[m, 1]))
                out[m, :] = solve_1cpt_infusion(d_list, 0.01, t_row, CL_val, V_val)

            elif model_name == "1-Compartment (IV Bolus - Rate k)":
                V_val = float(np.exp(phi[m, 0]))
                k_val = float(np.exp(phi[m, 1]))
                out[m, :] = solve_1cpt_infusion(d_list, 0.01, t_row, k_val * V_val, V_val)

            elif model_name == "1-Compartment (IV Infusion - Rate k)":
                V_val = float(np.exp(phi[m, 0]))
                k_val = float(np.exp(phi[m, 1]))
                out[m, :] = solve_1cpt_infusion(d_list, default_tinf, t_row, k_val * V_val, V_val)
                
            elif model_name in ["2-Compartment (IV Infusion)", "2-Compartment (IV Bolus)"]:
                V1_val = float(np.exp(phi[m, 0]))
                CL_val = float(np.exp(phi[m, 1]))
                Q_val = float(np.exp(phi[m, 2]))
                V2_val = float(np.exp(phi[m, 3]))
                tinf_use = 0.01 if "Bolus" in model_name else default_tinf
                out[m, :] = solve_2cpt_iv_multidose(d_list, tinf_use, t_row, V1_val, CL_val, Q_val, V2_val)

            elif model_name in ["2-Compartment (IV Bolus - Rate k)", "2-Compartment (IV Infusion - Rate k)"]:
                V_val = float(np.exp(phi[m, 0]))
                k12 = float(np.exp(phi[m, 1]))
                k21 = float(np.exp(phi[m, 2]))
                k_val = float(np.exp(phi[m, 3]))
                CL_val = k_val * V_val
                Q_val = k12 * V_val
                V2_val = V_val * (k12 / max(k21, 1e-6))
                tinf_use = 0.01 if "Bolus" in model_name else default_tinf
                out[m, :] = solve_2cpt_iv_multidose(d_list, tinf_use, t_row, V_val, CL_val, Q_val, V2_val)

            elif model_name in ["3-Compartment (IV Infusion)", "3-Compartment (IV Bolus)"]:
                V1_val = float(np.exp(phi[m, 0]))
                CL_val = float(np.exp(phi[m, 1]))
                Q2_val = float(np.exp(phi[m, 2]))
                V2_val = float(np.exp(phi[m, 3]))
                Q3_val = float(np.exp(phi[m, 4]))
                V3_val = float(np.exp(phi[m, 5]))
                tinf_use = 0.01 if "Bolus" in model_name else default_tinf
                out[m, :] = solve_3cpt_iv_multidose(d_list, tinf_use, t_row, V1_val, CL_val, Q2_val, V2_val, Q3_val, V3_val)
                
            elif model_name == "1-Compartment (Oral)":
                ka_val = float(np.exp(phi[m, 0]))
                V_val = float(np.exp(phi[m, 1]))
                CL_val = float(np.exp(phi[m, 2]))
                out[m, :] = solve_1cpt_oral_multidose(d_list, t_row, ka_val, V_val, CL_val)

            elif model_name == "1-Compartment (Oral with Tlag)":
                tlag_val = float(np.exp(phi[m, 0]))
                ka_val = float(np.exp(phi[m, 1]))
                V_val = float(np.exp(phi[m, 2]))
                CL_val = float(np.exp(phi[m, 3]))
                t_eff = np.maximum(t_row - tlag_val, 0.0)
                conc_eff = solve_1cpt_oral_multidose(d_list, t_eff, ka_val, V_val, CL_val)
                out[m, :] = np.where(t_row >= tlag_val, conc_eff, 0.0)
                
            elif model_name == "2-Compartment (Oral)":
                ka_val = float(np.exp(phi[m, 0]))
                V1_val = float(np.exp(phi[m, 1]))
                CL_val = float(np.exp(phi[m, 2]))
                Q_val = float(np.exp(phi[m, 3]))
                V2_val = float(np.exp(phi[m, 4]))
                out[m, :] = solve_2cpt_oral_multidose(d_list, t_row, ka_val, V1_val, CL_val, Q_val, V2_val)

            elif model_name in ("2-Compartment (Oral with Tlag)", "2-Compartment (Oral with Tlag — POD/TBIL)"):
                tlag_val = float(np.exp(phi[m, 0]))
                ka_val = float(np.exp(phi[m, 1]))
                V1_val = float(np.exp(phi[m, 2]))
                CL_val = float(np.exp(phi[m, 3]))
                Q_val = float(np.exp(phi[m, 4]))
                V2_val = float(np.exp(phi[m, 5]))
                t_eff = np.maximum(t_row - tlag_val, 0.0)
                conc_eff = solve_2cpt_oral_multidose(d_list, t_eff, ka_val, V1_val, CL_val, Q_val, V2_val)
                out[m, :] = np.where(t_row >= tlag_val, conc_eff, 0.0)

            elif model_name == "1-Compartment (Oral — Zero-Order Tk0)":
                tk0_val = max(float(np.exp(phi[m, 0])), 0.01)
                V_val = float(np.exp(phi[m, 1]))
                CL_val = float(np.exp(phi[m, 2]))
                d_tk0 = [(x[0], x[1], tk0_val) for x in d_list]
                out[m, :] = solve_1cpt_infusion(d_tk0, tk0_val, t_row, CL_val, V_val)

            elif model_name == "2-Compartment (Oral — Zero-Order Tk0)":
                tk0_val = max(float(np.exp(phi[m, 0])), 0.01)
                V1_val = float(np.exp(phi[m, 1]))
                CL_val = float(np.exp(phi[m, 2]))
                Q_val = float(np.exp(phi[m, 3]))
                V2_val = float(np.exp(phi[m, 4]))
                d_tk0 = [(x[0], x[1], tk0_val) for x in d_list]
                out[m, :] = solve_2cpt_iv_multidose(d_tk0, tk0_val, t_row, V1_val, CL_val, Q_val, V2_val)

            elif model_name == "3-Compartment (Oral with Tlag)":
                tlag_val = float(np.exp(phi[m, 0]))
                ka_val = float(np.exp(phi[m, 1]))
                V1_val = float(np.exp(phi[m, 2]))
                CL_val = float(np.exp(phi[m, 3]))
                Q2_val = float(np.exp(phi[m, 4]))
                V2_val = float(np.exp(phi[m, 5]))
                Q3_val = float(np.exp(phi[m, 6]))
                V3_val = float(np.exp(phi[m, 7]))
                t_eff = np.maximum(t_row - tlag_val, 0.0)
                conc_eff = solve_3cpt_oral_multidose(d_list, t_eff, ka_val, V1_val, CL_val, Q2_val, V2_val, Q3_val, V3_val)
                out[m, :] = np.where(t_row >= tlag_val, conc_eff, 0.0)

            elif model_name == "3-Compartment (Oral)":
                ka_val = float(np.exp(phi[m, 0]))
                V1_val = float(np.exp(phi[m, 1]))
                CL_val = float(np.exp(phi[m, 2]))
                Q2_val = float(np.exp(phi[m, 3]))
                V2_val = float(np.exp(phi[m, 4]))
                Q3_val = float(np.exp(phi[m, 5]))
                V3_val = float(np.exp(phi[m, 6]))
                out[m, :] = solve_3cpt_oral_multidose(d_list, t_row, ka_val, V1_val, CL_val, Q2_val, V2_val, Q3_val, V3_val)
                
            elif model_name == "Michaelis-Menten":
                V_val = float(np.exp(phi[m, 0]))
                Vmax_val = float(np.exp(phi[m, 1]))
                Km_val = float(np.exp(phi[m, 2]))
                out[m, :] = solve_mm_multidose(d_list, t_row, V_val, Vmax_val, Km_val)

            elif model_name == "Direct Emax (PD)":
                E0 = float(np.exp(phi[m, 0]))
                Emax = float(np.exp(phi[m, 1]))
                EC50 = float(np.exp(phi[m, 2]))
                out[m, :] = E0 + (Emax * t_row) / np.maximum(EC50 + t_row, 1e-6)

            elif model_name == "Sigmoidal Emax (PD)":
                E0 = float(np.exp(phi[m, 0]))
                Emax = float(np.exp(phi[m, 1]))
                EC50 = float(np.exp(phi[m, 2]))
                gam = float(np.exp(phi[m, 3]))
                c_gam = np.power(np.maximum(t_row, 0.0), gam)
                ec_gam = np.power(EC50, gam)
                out[m, :] = E0 + (Emax * c_gam) / np.maximum(ec_gam + c_gam, 1e-6)

            elif model_name == "Inhibitory Emax (PD)":
                E0 = float(np.exp(phi[m, 0]))
                Imax = float(np.exp(phi[m, 1]))
                IC50 = float(np.exp(phi[m, 2]))
                out[m, :] = E0 * (1.0 - (Imax * t_row) / np.maximum(IC50 + t_row, 1e-6))

            elif model_name == "PKPD Link Direct":
                V_val = float(np.exp(phi[m, 0]))
                CL_val = float(np.exp(phi[m, 1]))
                E0 = float(np.exp(phi[m, 2]))
                Emax = float(np.exp(phi[m, 3]))
                EC50 = float(np.exp(phi[m, 4]))
                tinf_use = 0.01 if "Bolus" in model_name else default_tinf
                c_pred = solve_1cpt_infusion(d_list, tinf_use, t_row, CL_val, V_val)
                out[m, :] = E0 + (Emax * c_pred) / np.maximum(EC50 + c_pred, 1e-6)
                
            else:
                m_info = MODELS.get(model_name)
                if m_info and m_info.get("fn"):
                    kw = {p: np.exp(phi[m:m+1, [j]]) for j, p in enumerate(m_info["params"])}
                    d_val = float(d_list[0][1]) if d_list else float(dose[m])
                    out[m, :] = m_info["fn"](t_row[None, :], d_val, **kw)[0]
                    
        return np.nan_to_num(out, nan=0.0, posinf=1e30, neginf=0.0)

    m = MODELS[model_name]
    psi = np.exp(phi)
    kw = {p: psi[:, [j]] for j, p in enumerate(m["params"])}
    with np.errstate(all="ignore"):
        f = m["fn"](t, dose, **kw)
    return np.nan_to_num(f, nan=0.0, posinf=1e30, neginf=0.0)


def resid_sd(f, err, error_model="combined"):
    """
    Sai số dư:
    - constant: g = a
    - proportional: g = b * f
    - combined1: g = a + b * f
    - combined / combined2: g = sqrt(a^2 + b^2 * f^2)
    """
    a = err[0]
    b = err[1]
    if error_model == "constant":
        return np.maximum(a, 1e-8)
    elif error_model == "proportional":
        return np.maximum(b * np.abs(f), 1e-8)
    elif error_model == "combined1":
        return np.maximum(a + b * np.abs(f), 1e-8)
    else:
        return np.maximum(np.sqrt(a ** 2 + (b * f) ** 2), 1e-8)


def loglik_rows(phi, model_name, t, y, mask, dose, err, error_model="combined", const=False,
                data=None, sub_doses=None, sub_cov=None, beta=None, cov_model=None, cov_mode="time-varying", tinf=1.0,
                subject_ids=None):
    """log p(y_i | phi_i) cho từng hàng phi. t,y,mask,dose broadcast với phi."""
    f = predict(model_name, t, dose, phi, data=data, sub_doses=sub_doses, sub_cov=sub_cov,
                beta=beta, cov_model=cov_model, cov_mode=cov_mode, tinf=tinf, subject_ids=subject_ids)
    sd = resid_sd(f, err, error_model=error_model)
    l = -np.log(sd) - 0.5 * ((y - f) / sd) ** 2 - (0.5 * LOG2PI if const else 0.0)
    l = np.where(mask, l, 0.0)
    return np.where(np.isfinite(l), l, -1e30).sum(axis=1)


# ───────────────────────── Dữ liệu ─────────────────────────
def cov_transform(wt, age, sex):
    """Covariate đã căn giữa: log(WT/70), (AGE-45)/10, SEX=1 nếu nữ. Typical value ứng với 70kg/45t/nam."""
    return {"WT": np.log(np.asarray(wt, float) / 70), "AGE": (np.asarray(age, float) - 45) / 10,
            "SEX": (np.asarray(sex) == "F").astype(float)}


def generate_population_data(model_name, theta, omega, sigma_add, sigma_prop, cov_effects,
                             n_subjects, dose, t_grid, n_obs=None, seed=42):
    """Mô phỏng quần thể. cov_effects: {param: beta của log(WT/70)}. Không cắt DV (cắt sẽ làm lệch ước lượng)."""
    rng = np.random.default_rng(seed)
    names = MODELS[model_name]["params"]
    P, N = len(names), n_subjects
    t_grid = np.asarray(t_grid, float)
    n_obs = len(t_grid) if n_obs is None else min(n_obs, len(t_grid))
    wt = np.clip(rng.normal(70, 15, N), 40, 120).round(1)
    age = rng.integers(20, 70, N)
    sex = rng.choice(["M", "F"], N)
    cv = cov_transform(wt, age, sex)
    om = np.array([omega[p] for p in names])
    mu = np.log([theta[p] for p in names])
    bw = np.array([cov_effects.get(p, 0.0) for p in names])
    phi = mu + cv["WT"][:, None] * bw + om * rng.standard_normal((N, P))
    t = np.array([np.sort(rng.choice(t_grid, n_obs, replace=False)) for _ in range(N)])
    f = predict(model_name, t, np.full((N, 1), float(dose)), phi)
    err = np.array([sigma_add, sigma_prop])
    y = f + resid_sd(f, err) * rng.standard_normal(f.shape)
    df = pd.DataFrame({"ID": np.repeat(np.arange(1, N + 1), n_obs), "TIME": t.ravel(), "DV": y.ravel(),
                       "DOSE": float(dose), "WT": np.repeat(wt, n_obs),
                       "AGE": np.repeat(age, n_obs), "SEX": np.repeat(sex, n_obs)})
    return df, phi


def prepare_data(data_source, cov_model=None, cov_mode="time-varying"):
    """DataFrame dài hoặc dict load_dataset -> ma trận đệm [N,T] + mask."""
    if isinstance(data_source, dict) and "sub_doses" in data_source:
        d = dict(data_source)
        ref_medians = {}
        cov_dict = {}
        cat_info = {}
        bdf = d["baseline_cov"]

        cov_types = dict(d.get("cov_types", d.get("detected_covariates", {})))
        if not cov_types:
            # Fallback for legacy dicts
            for c in ["TBW", "Age", "CLCr_CG"]:
                if c in bdf.columns or f"{c}_base" in bdf.columns:
                    cov_types[c] = "continuous"
            for c in ["Sepsis", "Sex"]:
                if c in bdf.columns:
                    cov_types[c] = "categorical"

        for c, ctype in cov_types.items():
            if ctype == "ignore":
                continue
            col_key = c if c in bdf.columns else (f"{c}_base" if f"{c}_base" in bdf.columns else None)
            if col_key is None:
                continue

            if ctype == "continuous":
                vals = pd.to_numeric(bdf[col_key], errors="coerce").values.astype(float)
                custom_refs = d.get("custom_ref_medians", {})
                if c in custom_refs and float(custom_refs[c]) > 0:
                    med = float(custom_refs[c])
                else:
                    med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 1.0
                if not np.isfinite(med) or med <= 0:
                    med = 1.0
                vals = np.where(np.isfinite(vals), vals, med)
                ref_medians[c] = med
                cov_dict[c] = np.log(np.maximum(vals, 1e-4) / med)
            elif ctype == "categorical":
                raw_s = bdf[col_key].fillna("NA").astype(str).str.strip()
                # Normalize '1.0' -> '1', '0.0' -> '0'
                raw_s = raw_s.str.replace(r"\.0$", "", regex=True)
                cats = sorted(raw_s.unique().tolist())
                if set(cats).issubset({"0", "1"}):
                    cov_dict[c] = pd.to_numeric(raw_s, errors="coerce").fillna(0.0).values.astype(float)
                    cat_info[c] = {"ref": "0", "levels": cats, "dummies": []}
                elif len(cats) >= 2:
                    # Most frequent category as reference (tie-break: first sorted)
                    counts = raw_s.value_counts()
                    ref_cat = sorted([k for k, v in counts.items() if v == counts.max()])[0]
                    dummies = []
                    for lvl in cats:
                        if lvl == ref_cat:
                            continue
                        d_name = f"{c}_{lvl}"
                        cov_dict[d_name] = (raw_s == lvl).values.astype(float)
                        dummies.append((d_name, lvl))
                    cat_info[c] = {"ref": ref_cat, "levels": cats, "dummies": dummies}

        d["cov"] = cov_dict
        d["ref_medians"] = ref_medians
        d["cat_info"] = cat_info
        d["cov_types"] = cov_types
        d["cov_mode"] = cov_mode
        d["dose"] = np.zeros((d["N"], 1))
        return d

    df = data_source
    ids = np.sort(df["ID"].unique())
    N = len(ids)
    groups = [df[df["ID"] == i].sort_values("TIME") for i in ids]
    T = max(len(g) for g in groups)
    t, y = np.zeros((N, T)), np.zeros((N, T))
    mask = np.zeros((N, T), bool)
    dose = np.zeros((N, 1))
    for n, g in enumerate(groups):
        k = len(g)
        t[n, :k], y[n, :k], mask[n, :k] = g["TIME"].values, g["DV"].values, True
        t[n, k:] = g["TIME"].values[-1]           # đệm bằng thời điểm hợp lệ
        dose[n, 0] = g["DOSE"].iloc[0]
    first = pd.DataFrame([g.iloc[0] for g in groups])
    return dict(ids=ids, N=N, T=T, t=t, y=y, mask=mask, dose=dose, nobs=int(mask.sum()),
                cov=cov_transform(first["WT"], first["AGE"], first["SEX"]))


def design_matrices(data, names, cov_model):
    """X_p = [1, các covariate của tham số p]. cov_model: {param: ['WT', ...]}."""
    return [np.column_stack([np.ones(data["N"])] + [data["cov"][c] for c in cov_model.get(p, [])])
            for p in names]


def pop_mean_phi(res):
    return np.column_stack([x @ b for x, b in zip(res["X"], res["beta"])])


def err_free(error_model):
    if error_model == "constant":
        return True, False
    elif error_model == "proportional":
        return False, True
    else:  # combined, combined1, combined2
        return True, True


# ───────────────────────── SAEM ─────────────────────────
def update_err(Sr2, Sf2, mask, err, error_model, S_rel2=None):
    """M-step sai số dư từ thống kê SA của (y-f)^2 và f^2 (không phụ thuộc sigma hiện tại)."""
    r2, f2 = Sr2[mask], Sf2[mask]
    if error_model == "constant":
        return np.array([np.sqrt(max(float(r2.mean()), 1e-8)), 0.0])
    if error_model == "proportional":
        rel = S_rel2[mask] if S_rel2 is not None else (r2 / np.maximum(f2, 1e-8))
        return np.array([0.0, np.sqrt(max(float(np.mean(rel)), 1e-8))])
    if error_model == "combined1":
        f_vals = np.sqrt(np.maximum(f2, 0.0))
        def obj1(x):
            g = np.exp(x[0]) + np.exp(x[1]) * f_vals
            return np.sum(np.log(np.maximum(g, 1e-8)) + 0.5 * r2 / np.maximum(g ** 2, 1e-16))
        init_x = np.log(np.maximum(err, 1e-3))
        r = minimize(obj1, init_x, method="L-BFGS-B", bounds=[(-7, 3), (-7, 1)])
        return np.exp(r.x)

    def obj(x):
        v = np.exp(2 * x[0]) + np.exp(2 * x[1]) * f2
        return np.sum(0.5 * np.log(v) + 0.5 * r2 / v)
    r = minimize(obj, np.log(np.maximum(err, 1e-3)), method="L-BFGS-B", bounds=[(-7, 3), (-7, 1)])
    return np.exp(r.x)


def run_saem(data, model_name, init, cov_model, error_model="combined",
             n_iter1=250, n_iter2=150, n_chains=1, seed=1, progress=None):
    """init: {'mu': log-typical [P], 'omega': [P], 'err': [a, b]}.
    Pha 1 (gamma=1, simulated annealing cho phương sai) rồi pha 2 (gamma=1/(k-K1))."""
    rng = np.random.default_rng(seed)
    names = MODELS[model_name]["params"]
    P, N, T, C = len(names), data["N"], data["T"], n_chains
    X = design_matrices(data, names, cov_model)
    XtX = [x.T @ x for x in X]
    idx = np.tile(np.arange(N), C)                # hàng m = chain*N + subject
    M = N * C
    tM, yM, mkM, dM = data["t"][idx], data["y"][idx], data["mask"][idx], data["dose"][idx]
    XM = [x[idx] for x in X]
    mask = data["mask"]

    sub_doses_M = [data["sub_doses"][sid] for sid in data["ids"][idx]] if "sub_doses" in data else None
    sub_cov_M = [data["sub_cov_events"][sid] for sid in data["ids"][idx]] if "sub_cov_events" in data else None
    sub_ids_M = data["ids"][idx] if "ids" in data else idx
    cov_mode = data.get("cov_mode", "time-varying")
    tinf = data.get("tinf", 1.0)

    beta = [np.r_[init["mu"][j], np.zeros(X[j].shape[1] - 1)] for j in range(P)]
    omega = np.array(init["omega"], float)
    err = np.array(init["err"], float)
    fa, fb = err_free(error_model)
    err = err * np.array([fa, fb])
    mean = np.column_stack([XM[j] @ beta[j] for j in range(P)])
    phi = mean + omega * rng.standard_normal((M, P))

    def ll(ph, cur_beta=None):
        b = cur_beta if cur_beta is not None else beta
        return loglik_rows(ph, model_name, tM, yM, mkM, dM, err,
                           error_model=error_model, data=data,
                           sub_doses=sub_doses_M, sub_cov=sub_cov_M,
                           beta=b, cov_model=cov_model, cov_mode=cov_mode, tinf=tinf,
                           subject_ids=sub_ids_M)

    cur = ll(phi)

    def accept(prop, lp, dprior):
        a = np.log(rng.random(M)) < lp - cur + dprior
        return a

    c2, c3 = np.ones(P), 0.5                      # scale RW (nhân với omega), thích nghi ở pha 1
    S_xphi = [np.zeros(x.shape[1]) for x in X]
    S_phi2, Sr2, Sf2, S_rel2 = np.zeros(P), np.zeros((N, T)), np.zeros((N, T)), np.zeros((N, T))
    cm_sum, cm2_sum, n_cm = np.zeros((N, P)), np.zeros((N, P)), 0
    cond_samples_list = []
    sample_stride = max(n_iter2 // 10, 1)
    hist = {"theta": [], "beta": [], "omega": [], "err": []}
    K = n_iter1 + n_iter2

    for k in range(1, K + 1):
        phase1 = k <= n_iter1
        gamma = 1.0 if phase1 else 1.0 / ((k - n_iter1) ** 0.75)

        # ── E-step: kernel 1 (prior) x2 ──
        for _ in range(2):
            prop = mean + omega * rng.standard_normal((M, P))
            lp = ll(prop)
            a = accept(prop, lp, 0.0)
            phi[a], cur[a] = prop[a], lp[a]
        # kernel 2: random-walk từng thành phần x2
        rates = np.zeros(P)
        for _ in range(2):
            for j in range(P):
                prop = phi.copy()
                prop[:, j] += c2[j] * omega[j] * rng.standard_normal(M)
                lp = ll(prop)
                dpr = -0.5 * ((prop[:, j] - mean[:, j]) ** 2 - (phi[:, j] - mean[:, j]) ** 2) / np.maximum(omega[j] ** 2, 1e-12)
                a = accept(prop, lp, dpr)
                phi[a, j], cur[a] = prop[a, j], lp[a]
                rates[j] += a.mean() / 2
        # kernel 3: random-walk toàn phần x2
        r3 = 0.0
        for _ in range(2):
            prop = phi + c3 * omega * rng.standard_normal((M, P))
            lp = ll(prop)
            dpr = -0.5 * (((prop - mean) ** 2 - (phi - mean) ** 2) / np.maximum(omega ** 2, 1e-12)).sum(1)
            a = accept(prop, lp, dpr)
            phi[a], cur[a] = prop[a], lp[a]
            r3 += a.mean() / 2
        if phase1:                                # thích nghi bước về tỷ lệ chấp nhận mục tiêu
            c2 = np.clip(c2 * np.exp(0.3 * (rates - 0.4)), 0.05, 3.0)
            c3 = float(np.clip(c3 * np.exp(0.3 * (r3 - 0.3)), 0.02, 2.0))

        # ── SA: cập nhật thống kê đủ ──
        for j in range(P):
            S_xphi[j] = S_xphi[j] + gamma * (XM[j].T @ phi[:, j] / C - S_xphi[j])
        S_phi2 = S_phi2 + gamma * ((phi ** 2).sum(0) / C - S_phi2)
        f = predict(model_name, tM, dM, phi, data=data, sub_doses=sub_doses_M, sub_cov=sub_cov_M,
                    beta=beta, cov_model=cov_model, cov_mode=cov_mode, tinf=tinf)
        r2 = ((yM - f) ** 2 * mkM).reshape(C, N, T).mean(0)
        f2 = ((f ** 2) * mkM).reshape(C, N, T).mean(0)
        rel2 = (((yM - f) ** 2 / np.maximum(f ** 2, 1e-8)) * mkM).reshape(C, N, T).mean(0)
        Sr2, Sf2, S_rel2 = Sr2 + gamma * (r2 - Sr2), Sf2 + gamma * (f2 - Sf2), S_rel2 + gamma * (rel2 - S_rel2)

        # ── M-step ──
        for j in range(P):
            beta[j] = np.linalg.solve(XtX[j], S_xphi[j])                 # hồi quy bình phương tối thiểu
            w2 = max((S_phi2[j] - beta[j] @ S_xphi[j]) / N, 1e-6)        # phương sai phần dư quanh X*beta
            omega[j] = np.sqrt(max(w2, 0.95 * omega[j] ** 2) if phase1 else w2)
        new_err = update_err(Sr2, Sf2, mask, err, error_model, S_rel2=S_rel2)
        err = np.maximum(new_err, np.sqrt(0.95) * err) if phase1 else new_err
        mean = np.column_stack([XM[j] @ beta[j] for j in range(P)])

        if not phase1:                                # tích luỹ phân phối điều kiện cho EBE/IS
            ph = phi.reshape(C, N, P)
            cm_sum += ph.sum(0)
            cm2_sum += (ph ** 2).sum(0)
            n_cm += C
            if ((k - n_iter1) % sample_stride == 0 or k == K) and len(cond_samples_list) < 10:
                cond_samples_list.append(ph[0].copy())
        hist["theta"].append(np.exp([b[0] for b in beta]))
        hist["beta"].append([b.copy() for b in beta])
        hist["omega"].append(omega.copy())
        hist["err"].append(err.copy())
        if progress is not None:
            progress(k / K)

    cm = cm_sum / n_cm
    csd = np.sqrt(np.maximum(cm2_sum / n_cm - cm ** 2, 1e-6))
    cond_samples = np.stack(cond_samples_list, axis=0) if cond_samples_list else cm[None, :, :]
    return dict(model_name=model_name, names=names, cov_model=cov_model, error_model=error_model,
                data=data, X=X, beta=beta, omega=omega.copy(), err=err.copy(), history=hist,
                cond_mean=cm, cond_sd=csd, cond_samples=cond_samples, n_iter1=n_iter1, n_iter2=n_iter2)


# ───────────────────────── Hậu xử lý ─────────────────────────
def _subj(res, i):
    d = res["data"]
    sid = d["ids"][i] if "ids" in d else i
    sub_d = [d["sub_doses"][sid]] if ("sub_doses" in d and sid in d["sub_doses"]) else None
    sub_c = [d["sub_cov_events"].get(sid, {})] if "sub_cov_events" in d else None
    return d["t"][i:i + 1], d["y"][i:i + 1], d["mask"][i:i + 1], d["dose"][i:i + 1], sub_d, sub_c


def compute_ebe(res):
    """EBE = mode của p(eta | y) với tham số quần thể đã ước lượng."""
    mean, om, err, P = pop_mean_phi(res), res["omega"], res["err"], len(res["names"])
    out = np.zeros_like(mean)
    d = res["data"]
    for i in range(d["N"]):
        sid = d["ids"][i] if "ids" in d else i
        t, y, mk, ds, sub_d, sub_c = _subj(res, i)
        obj = lambda eta: (-loglik_rows((mean[i] + eta)[None], res["model_name"], t, y, mk, ds, err,
                                        error_model=res["error_model"], data=d,
                                        sub_doses=sub_d, sub_cov=sub_c,
                                        beta=res["beta"], cov_model=res["cov_model"],
                                        cov_mode=d.get("cov_mode", "time-varying"),
                                        tinf=d.get("tinf", 1.0), subject_ids=[sid])[0]
                           + 0.5 * np.sum((eta / np.maximum(om, 1e-8)) ** 2))
        fits = [minimize(obj, x0, method="BFGS") for x0 in (res["cond_mean"][i] - mean[i], np.zeros(P))]
        out[i] = mean[i] + min(fits, key=lambda r: r.fun).x
    return out


def loglik_is(res, n_is=1500, seed=7, return_individual=False):
    """log-likelihood biên bằng importance sampling (proposal t5 quanh phân phối điều kiện). Trả (LL, MC-sd -2LL) hoặc kèm per-subject -2LL."""
    rng = np.random.default_rng(seed)
    mean, om, err = pop_mean_phi(res), res["omega"], res["err"]
    P, N = len(res["names"]), res["data"]["N"]
    sd = np.maximum(res["cond_sd"], 0.02)
    li = np.zeros(N)
    var_li = np.zeros(N)
    d = res["data"]
    for i in range(N):
        sid = d["ids"][i] if "ids" in d else i
        sub_ids_nis = np.full(n_is, sid)
        z = student_t.rvs(5, size=(n_is, P), random_state=rng)
        phi = res["cond_mean"][i] + sd[i] * z
        logq = (student_t.logpdf(z, 5) - np.log(sd[i])).sum(1)
        logp = norm.logpdf(phi, mean[i], np.maximum(om, 1e-8)).sum(1)
        t, y, mk, ds, sub_d, sub_c = _subj(res, i)
        sub_d_nis = sub_d * n_is if sub_d is not None else None
        sub_c_nis = sub_c * n_is if sub_c is not None else None
        l = loglik_rows(phi, res["model_name"], np.tile(t, (n_is, 1)), np.tile(y, (n_is, 1)),
                        np.tile(mk, (n_is, 1)), np.tile(ds, (n_is, 1)), err,
                        error_model=res["error_model"], const=True, data=d,
                        sub_doses=sub_d_nis, sub_cov=sub_c_nis,
                        beta=res["beta"], cov_model=res["cov_model"],
                        cov_mode=d.get("cov_mode", "time-varying"),
                        tinf=d.get("tinf", 1.0), subject_ids=sub_ids_nis)
        log_w = l + logp - logq
        max_lw = np.max(log_w)
        w = np.exp(log_w - max_lw)
        mean_w = np.mean(w)
        li[i] = max_lw + np.log(mean_w)
        var_w = np.var(w, ddof=1) if n_is > 1 else 0.0
        var_li[i] = var_w / (n_is * np.maximum(mean_w**2, 1e-30))
    ll_tot = float(li.sum())
    mc_se_m2ll = float(2.0 * np.sqrt(np.sum(var_li)))
    if return_individual:
        return ll_tot, mc_se_m2ll, -2.0 * li, 2.0 * np.sqrt(var_li)
    return ll_tot, mc_se_m2ll


def information_criteria(res, ll, mc_se_m2ll=0.0):
    n_fix = sum(len(b) for b in res["beta"]) + len(res["names"])      # beta + omega (tham số có RE)
    n_err = int(sum(err_free(res["error_model"])))
    N, n = res["data"]["N"], res["data"]["nobs"]
    m2 = -2 * ll
    return dict(m2ll=m2, mc_se=mc_se_m2ll, aic=m2 + 2 * (n_fix + n_err), bic=m2 + (n_fix + n_err) * np.log(N),
                bicc=m2 + n_fix * np.log(N) + n_err * np.log(n))      # BICc theo định nghĩa Monolix


def compute_fim(res, phi_hat):
    """SE bằng FIM tuyến tính hoá (FOCE) quanh EBE. Trả dict nhãn -> (ước lượng, SE). SE=nan nếu Hessian không xác định dương."""
    d, names, P = res["data"], res["names"], len(res["names"])
    N, T, mask, y = d["N"], d["T"], d["mask"], d["y"]
    X, mn = res["X"], res["model_name"]
    sub_ids = d["ids"] if "ids" in d else None
    f0 = predict(mn, d["t"], d["dose"], phi_hat, data=d, beta=res["beta"], cov_model=res["cov_model"], subject_ids=sub_ids)
    J = np.zeros((N, T, P))
    for j in range(P):
        up, dn = phi_hat.copy(), phi_hat.copy()
        up[:, j] += 1e-4
        dn[:, j] -= 1e-4
        f_up = predict(mn, d["t"], d["dose"], up, data=d, beta=res["beta"], cov_model=res["cov_model"], subject_ids=sub_ids)
        f_dn = predict(mn, d["t"], d["dose"], dn, data=d, beta=res["beta"], cov_model=res["cov_model"], subject_ids=sub_ids)
        J[:, :, j] = (f_up - f_dn) / 2e-4
    J *= mask[:, :, None]
    fa, fb = err_free(res["error_model"])
    sizes = [len(b) for b in res["beta"]]
    eye = np.eye(T)[None]

    def unpack(th):
        pos, beta = 0, []
        for s in sizes:
            beta.append(th[pos:pos + s])
            pos += s
        om = th[pos:pos + P]
        pos += P
        a = th[pos] if fa else 0.0
        b = th[pos + int(fa)] if fb else 0.0
        return beta, om, a, b

    def m2ll(th):
        beta, om, a, b = unpack(th)
        mean = np.column_stack([X[j] @ beta[j] for j in range(P)])
        E = f0 + np.einsum("ntp,np->nt", J, mean - phi_hat)
        sd_sq = resid_sd(f0, [a, b], error_model=res["error_model"]) ** 2
        R = np.where(mask, np.maximum(sd_sq, 1e-10), 1.0)
        V = np.einsum("ntp,p,nsp->nts", J, om ** 2, J) + R[:, :, None] * eye
        r = np.where(mask, y - E, 0.0)
        _, logdet = np.linalg.slogdet(V)
        quad = np.einsum("nt,nt->n", r, np.linalg.solve(V, r[..., None])[..., 0])
        return float(np.sum(logdet + quad))

    th0 = np.concatenate([np.concatenate(res["beta"]), res["omega"], res["err"][[fa, fb]]])
    n = len(th0)
    h = 1e-3 * np.maximum(np.abs(th0), 0.1)
    f00, H = m2ll(th0), np.zeros((n, n))
    for i in range(n):
        ei = np.eye(n)[i] * h[i]
        H[i, i] = (m2ll(th0 + ei) - 2 * f00 + m2ll(th0 - ei)) / h[i] ** 2
        for j in range(i):
            ej = np.eye(n)[j] * h[j]
            H[i, j] = H[j, i] = (m2ll(th0 + ei + ej) - m2ll(th0 + ei - ej)
                                 - m2ll(th0 - ei + ej) + m2ll(th0 - ei - ej)) / (4 * h[i] * h[j])
    w, v = np.linalg.eigh(H)
    w_max = float(np.max(np.abs(w))) if len(w) > 0 else 1.0
    w_floor = max(1e-2, 1e-4 * w_max)
    if np.all(w > w_floor):
        cov = 2.0 * np.linalg.inv(H)
    else:
        # Damped spectral regularization (tránh bùng nổ SE hàng chục nghìn % khi Hessian gần suy biến)
        inv_w = np.where(w > w_floor, 1.0 / w, 1.0 / (np.maximum(w, 0.0) + w_floor))
        H_inv = v @ np.diag(inv_w) @ v.T
        cov = 2.0 * H_inv
    diag_c = np.diag(cov)
    se = np.where(diag_c > 0, np.sqrt(np.maximum(diag_c, 0.0)), np.nan)
    labels = [(f"{names[j]}" if k == 0 else f"beta_{names[j]}_{res['cov_model'].get(names[j], [])[k - 1]}")
              for j in range(P) for k in range(sizes[j])]
    labels += [f"omega_{p}" for p in names] + (["a"] if fa else []) + (["b"] if fb else [])
    res["fim_cov"] = cov
    res["fim_labels"] = labels
    return {lab: (th0[i], se[i]) for i, lab in enumerate(labels)}


def compute_diagnostics(res, phi_hat, K=500, seed=11):
    """PRED, IPRED, IWRES, PWRES (điểm), NPDE (có giải tương quan bằng Cholesky) và shrinkage."""
    d, mn, err, om = res["data"], res["model_name"], res["err"], res["omega"]
    mask, N = d["mask"], d["N"]
    mean = pop_mean_phi(res)
    sub_ids = d["ids"] if "ids" in d else None
    cmode = d.get("cov_mode", "time-varying")
    PRED = predict(mn, d["t"], d["dose"], mean, data=d, beta=res["beta"], cov_model=res["cov_model"], cov_mode=cmode, subject_ids=sub_ids)
    IPRED = predict(mn, d["t"], d["dose"], phi_hat, data=d, beta=res["beta"], cov_model=res["cov_model"], cov_mode=cmode, subject_ids=sub_ids)
    IWRES = (d["y"] - IPRED) / resid_sd(IPRED, err, error_model=res["error_model"])
    rng = np.random.default_rng(seed)
    PWRES, NPDE = np.zeros((N, d["T"])), np.zeros((N, d["T"]))
    for i in range(N):
        mk = mask[i]
        sid = d["ids"][i] if "ids" in d else i
        sub_ids_k = np.full(K, sid)
        t, _, _, ds, sub_d, sub_c = _subj(res, i)
        sub_d_k = sub_d * K if sub_d is not None else None
        sub_c_k = sub_c * K if sub_c is not None else None
        phi_sim = mean[i] + om * rng.standard_normal((K, len(om)))
        f = predict(mn, np.tile(t, (K, 1)), np.tile(ds, (K, 1)), phi_sim, data=d,
                    sub_doses=sub_d_k, sub_cov=sub_c_k, beta=res["beta"], cov_model=res["cov_model"],
                    cov_mode=cmode, subject_ids=sub_ids_k)
        ys = (f + resid_sd(f, err, error_model=res["error_model"]) * rng.standard_normal(f.shape))[:, mk]
        yi, mu, n = d["y"][i, mk], ys.mean(0), mk.sum()
        PWRES[i, mk] = (yi - mu) / np.maximum(ys.std(0), 1e-12)
        V = np.cov(ys, rowvar=False).reshape(n, n) + 1e-10 * np.eye(n)
        L = np.linalg.cholesky(V)
        zi, zs = np.linalg.solve(L, yi - mu), np.linalg.solve(L, (ys - mu).T).T
        NPDE[i, mk] = norm.ppf(np.clip((zs < zi).mean(0), 0.5 / K, 1 - 0.5 / K))
    eta = phi_hat - mean
    long = pd.DataFrame({"ID": np.repeat(d["ids"][:, None], d["T"], 1)[mask], "TIME": d["t"][mask],
                         "DV": d["y"][mask], "PRED": PRED[mask], "IPRED": IPRED[mask],
                         "IWRES": IWRES[mask], "PWRES": PWRES[mask], "NPDE": NPDE[mask]})
    return dict(table=long, eta=eta, eta_shrink=1 - eta.std(0) / om, eps_shrink=1 - IWRES[mask].std())


def run_vpc(res, n_rep=200, n_bins=10, pcorr=False, pi=(5, 50, 95), ci=90, seed=5):
    """VPC chuẩn: mô phỏng n_rep bản sao dataset theo đúng thiết kế (thời điểm, liều, covariate),
    CI của từng percentile theo bin; tuỳ chọn prediction-corrected."""
    d, mn, err, om = res["data"], res["model_name"], res["err"], res["omega"]
    N, T, mask = d["N"], d["T"], d["mask"]
    rng = np.random.default_rng(seed)
    mean = pop_mean_phi(res)
    cmode = d.get("cov_mode", "time-varying")
    sub_ids_nrep = np.tile(d["ids"], n_rep) if "ids" in d else None
    phi = np.tile(mean, (n_rep, 1)) + om * rng.standard_normal((n_rep * N, len(om)))
    f = predict(mn, np.tile(d["t"], (n_rep, 1)), np.tile(d["dose"], (n_rep, 1)), phi,
                data=d, beta=res["beta"], cov_model=res["cov_model"], cov_mode=cmode, subject_ids=sub_ids_nrep)
    sim = (f + resid_sd(f, err, error_model=res["error_model"]) * rng.standard_normal(f.shape)).reshape(n_rep, N, T)
    obs = d["y"].copy()
    sub_ids = d["ids"] if "ids" in d else None
    PRED = predict(mn, d["t"], d["dose"], mean, data=d, beta=res["beta"], cov_model=res["cov_model"], cov_mode=cmode, subject_ids=sub_ids)
    tt = d["t"][mask]
    u = np.unique(tt)
    edges = (u[:-1] + u[1:]) / 2 if len(u) <= n_bins else \
        np.unique(np.quantile(tt, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bidx = np.digitize(d["t"], edges)
    if pcorr:
        fac = np.ones_like(PRED)
        for b in np.unique(bidx[mask]):
            s = mask & (bidx == b)
            fac[s] = np.median(PRED[s]) / np.maximum(PRED[s], 1e-12)
        obs, sim = obs * fac, sim * fac[None]
    rows = []
    for b in np.unique(bidx[mask]):
        s = mask & (bidx == b)
        qs = np.percentile(sim[:, s], pi, axis=1)                         # [len(pi), n_rep]
        row = {"TIME": np.median(d["t"][s])}
        for k, q in enumerate(pi):
            row[f"obs{q}"] = np.percentile(obs[s], q)
            row[f"med{q}"] = np.percentile(qs[k], 50)
            row[f"lo{q}"] = np.percentile(qs[k], (100 - ci) / 2)
            row[f"hi{q}"] = np.percentile(qs[k], 100 - (100 - ci) / 2)
        rows.append(row)
    return pd.DataFrame(rows)


def convergence_report(res, tol=0.05):
    """So trung bình nửa đầu và nửa sau của pha 2 cho từng tham số; trôi > tol thì cảnh báo."""
    h, k1 = res["history"], res["n_iter1"]
    names, out = res["names"], []
    traces = {f"θ_{p}": np.array([x[j] for x in h["theta"]]) for j, p in enumerate(names)}
    traces.update({f"ω_{p}": np.array([x[j] for x in h["omega"]]) for j, p in enumerate(names)})
    for i, lab in enumerate(["a", "b"]):
        if err_free(res["error_model"])[i]:
            traces[lab] = np.array([x[i] for x in h["err"]])
    for lab, tr in traces.items():
        p2 = tr[k1:]
        a, b = p2[:len(p2) // 2].mean(), p2[len(p2) // 2:].mean()
        out.append((lab, abs(b - a) / max(abs(a), 1e-9) < tol, abs(b - a) / max(abs(a), 1e-9)))
    return out


def fit_model(df, model_name, init, cov_model, error_model="combined", n_iter1=250, n_iter2=150,
              n_chains=1, seed=1, progress=None, n_is=1500, cov_mode="time-varying"):
    """Chạy toàn bộ: SAEM -> EBE -> -2LL -> SE -> chẩn đoán."""
    data = prepare_data(df, cov_model=cov_model, cov_mode=cov_mode)
    # Expand multi-level categorical covariates into dummy columns if needed
    cat_info = data.get("cat_info", {})
    expanded_cov_model = {}
    for p, covs in (cov_model or {}).items():
        exp_list = []
        for c in covs:
            if c in cat_info and cat_info[c].get("dummies"):
                for d_name, _ in cat_info[c]["dummies"]:
                    exp_list.append(d_name)
            elif c in data["cov"]:
                exp_list.append(c)
        if exp_list:
            expanded_cov_model[p] = exp_list

    res = run_saem(data, model_name, init, expanded_cov_model, error_model, n_iter1, n_iter2, n_chains, seed, progress)
    res["cat_info"] = cat_info
    res["cov_types"] = data.get("cov_types", {})
    res["phi_hat"] = compute_ebe(res)
    res["ll"], res["mc_se"] = loglik_is(res, n_is)
    res["ic"] = information_criteria(res, res["ll"], res["mc_se"])
    res["fim"] = compute_fim(res, res["phi_hat"])
    res["diag"] = compute_diagnostics(res, res["phi_hat"])
    return res


def run_auto_scm(df, model_name, init, error_model="combined", cov_mode="time-varying",
                 p_forward=0.05, p_backward=0.01, seed=42, base_res=None, progress=None):
    """
    Tự động sàng lọc và xây dựng mô hình Covariate tối ưu (Stepwise Covariate Modeling - SCM):
    1. Chạy (hoặc dùng lại) Base Model để lấy -2LL (OFV) và EBE (eta_hat).
    2. Tiền sàng lọc tương quan giữa eta_hat và toàn bộ các biến đồng ảnh hưởng (Continuous + Categorical/GEN).
    3. Forward Inclusion (p < 0.05, dOFV > 3.84 cho 1 df).
    4. Backward Elimination (p < 0.01, dOFV > 6.63 cho 1 df).
    5. Chạy SAEM chuẩn xác cao trên Final Covariate Model.
    """
    def _prog(frac, msg=""):
        if progress is not None:
            try:
                progress(frac, msg)
            except TypeError:
                progress(frac)

    _prog(0.05, "Đang chuẩn bị Base Model & EBE...")
    if base_res is None:
        base_res = fit_model(df, model_name, init, {}, error_model=error_model,
                             n_iter1=120, n_iter2=60, n_chains=1, seed=seed, n_is=800, cov_mode=cov_mode)
    base_ofv = float(base_res["ic"]["m2ll"])
    data = base_res["data"]
    names = MODELS[model_name]["params"]
    cov_types = data.get("cov_types", data.get("detected_covariates", {}))
    cat_info = data.get("cat_info", {})
    bdf = data["baseline_cov"]

    # 1. EBE-Covariate Pre-screening
    _prog(0.15, "Đang sàng lọc tương quan EBE - Covariate...")
    pop_phi = pop_mean_phi(base_res)
    etas = base_res["phi_hat"] - pop_phi

    candidates = []
    for j, p in enumerate(names):
        eta_p = etas[:, j]
        for c, ctype in cov_types.items():
            if ctype == "ignore":
                continue
            col_key = c if c in bdf.columns else (f"{c}_base" if f"{c}_base" in bdf.columns else None)
            if col_key is None:
                continue
            df_c = 1
            pval = 1.0
            if ctype == "continuous":
                xv = pd.to_numeric(bdf[col_key], errors="coerce").values.astype(float)
                valid = np.isfinite(xv) & np.isfinite(eta_p)
                if valid.sum() > 5 and np.std(xv[valid]) > 1e-8:
                    lr = linregress(xv[valid], eta_p[valid])
                    pval = float(lr.pvalue)
            elif ctype == "categorical":
                cats = bdf[col_key].fillna("NA").astype(str).str.replace(r"\.0$", "", regex=True)
                grps = [eta_p[(cats == lvl).values] for lvl in cats.unique() if (cats == lvl).sum() >= 2]
                if len(grps) >= 2:
                    _, pval = f_oneway(*grps)
                    pval = float(pval) if np.isfinite(pval) else 1.0
                    df_c = max(len(cat_info.get(c, {}).get("dummies", [])), 1)
            if pval < 0.25:
                candidates.append((pval, p, c, df_c))

    candidates.sort(key=lambda x: x[0])
    # Balance across parameters: pick up to 3 strongest per parameter (max 5 total)
    balanced = []
    per_param_count = {p: 0 for p in names}
    for cand in candidates:
        _, p_c, _, _ = cand
        if per_param_count[p_c] < 3:
            balanced.append(cand)
            per_param_count[p_c] += 1
        if len(balanced) >= 5:
            break
    candidates = balanced if balanced else candidates[:5]
    # Fallback: if no candidate < 0.25, test top physiological pairs if present
    if not candidates:
        for p, c in [("CL", "CLCr_CG"), ("V", "TBW"), ("CL", "Age"), ("CL", "Sepsis"), ("CL", "GEN")]:
            if p in names and c in cov_types and cov_types[c] != "ignore":
                df_c = max(len(cat_info.get(c, {}).get("dummies", [])), 1)
                candidates.append((0.5, p, c, df_c))
    candidates = candidates[:5]

    # Warm-start from Base Model parameters for fast screening
    warm_init = {
        "mu": [float(base_res["beta"][j][0]) for j in range(len(names))],
        "omega": [float(base_res["omega"][j]) for j in range(len(names))],
        "err": [float(base_res["err"][0]), float(base_res["err"][1])],
    }

    def _fit_fast(cov_m):
        # Expand multi-level categorical covariates into dummy columns
        exp_cov = {}
        for p_k, covs in (cov_m or {}).items():
            exp_list = []
            for c_k in covs:
                if c_k in cat_info and cat_info[c_k].get("dummies"):
                    for d_name, _ in cat_info[c_k]["dummies"]:
                        exp_list.append(d_name)
                elif c_k in data["cov"]:
                    exp_list.append(c_k)
            if exp_list:
                exp_cov[p_k] = exp_list
        # Ultra-fast warm-started screening: SAEM (25+15) + EBE + IS (150)
        r_s = run_saem(data, model_name, warm_init, exp_cov, error_model=error_model,
                       n_iter1=25, n_iter2=15, n_chains=1, seed=seed)
        r_s["phi_hat"] = compute_ebe(r_s)
        ll_val, _ = loglik_is(r_s, n_is=150)
        return float(-2.0 * ll_val)

    def _df_for_pair(c):
        return max(len(cat_info.get(c, {}).get("dummies", [])), 1)

    scm_history = [{
        "Bước": "Base Model",
        "Mô hình": "Không có Covariate",
        "-2LL (OFV)": round(base_ofv, 2),
        "ΔOFV": 0.0,
        "p-value": "—",
        "Quyết định": "Mô hình tham chiếu"
    }]

    # 2. Forward Inclusion (p < p_forward)
    curr_cov = {}
    curr_ofv = base_ofv
    remaining = [(p, c, df_c) for _, p, c, df_c in candidates]
    step_idx = 1

    while remaining:
        best_gain = -1.0
        best_cand = None
        best_ofv = curr_ofv
        best_crit = 3.841

        for c_i, (p, c, df_c) in enumerate(remaining):
            _prog(min(0.20 + 0.12 * (step_idx - 1) + 0.02 * c_i, 0.72),
                  f"Forward vòng {step_idx}: kiểm tra {p}~{c} ({c_i + 1}/{len(remaining)})...")
            test_cov = {k: list(v) for k, v in curr_cov.items()}
            test_cov.setdefault(p, []).append(c)
            try:
                ofv_t = _fit_fast(test_cov)
                gain = curr_ofv - ofv_t
                crit = float(chi2.ppf(1.0 - p_forward, df_c))
                if gain > best_gain:
                    best_gain = gain
                    best_cand = (p, c, df_c)
                    best_ofv = ofv_t
                    best_crit = crit
            except Exception:
                continue

        if best_cand is not None and best_gain > best_crit:
            p, c, df_c = best_cand
            curr_cov.setdefault(p, []).append(c)
            remaining = [x for x in remaining if not (x[0] == p and x[1] == c)]
            pval_step = float(1.0 - chi2.cdf(best_gain, df_c))
            scm_history.append({
                "Bước": f"Forward {step_idx}",
                "Mô hình": f"+ {p}~{c}",
                "-2LL (OFV)": round(best_ofv, 2),
                "ΔOFV": round(-best_gain, 2),
                "p-value": f"{pval_step:.4g}",
                "Quyết định": f"Giữ lại (ΔOFV={best_gain:.2f} > {best_crit:.2f})"
            })
            curr_ofv = best_ofv
            step_idx += 1
        else:
            break

    # 3. Backward Elimination (p < p_backward)
    b_step = 1
    while any(len(v) > 0 for v in curr_cov.values()):
        active_pairs = [(p, c) for p, clist in curr_cov.items() for c in clist]
        if len(active_pairs) == 0:
            break
        worst_loss = np.inf
        worst_pair = None
        worst_ofv = curr_ofv
        worst_crit = 6.635

        for b_i, (p, c) in enumerate(active_pairs):
            _prog(min(0.75 + 0.04 * b_i, 0.88),
                  f"Backward vòng {b_step}: kiểm tra rút {p}~{c} ({b_i + 1}/{len(active_pairs)})...")
            test_cov = {k: [x for x in v if not (k == p and x == c)] for k, v in curr_cov.items()}
            test_cov = {k: v for k, v in test_cov.items() if v}
            try:
                ofv_t = _fit_fast(test_cov)
                loss = ofv_t - curr_ofv
                df_c = _df_for_pair(c)
                crit = float(chi2.ppf(1.0 - p_backward, df_c))
                if loss < worst_loss:
                    worst_loss = loss
                    worst_pair = (p, c, df_c)
                    worst_ofv = ofv_t
                    worst_crit = crit
            except Exception:
                continue

        if worst_pair is not None and worst_loss < worst_crit:
            p, c, df_c = worst_pair
            curr_cov[p] = [x for x in curr_cov[p] if x != c]
            if not curr_cov[p]:
                del curr_cov[p]
            pval_step = float(1.0 - chi2.cdf(max(worst_loss, 0.0), df_c))
            scm_history.append({
                "Bước": f"Backward {b_step}",
                "Mô hình": f"- {p}~{c}",
                "-2LL (OFV)": round(worst_ofv, 2),
                "ΔOFV": round(worst_loss, 2),
                "p-value": f"{pval_step:.4g}",
                "Quyết định": f"Loại bỏ (ΔOFV={worst_loss:.2f} < {worst_crit:.2f})"
            })
            curr_ofv = worst_ofv
            b_step += 1
        else:
            break

    # 4. Final High-Precision SAEM Fit
    _prog(0.90, "Đang chạy SAEM chính xác cao cho Mô hình Cuối cùng...")
    final_res = fit_model(df, model_name, init, curr_cov, error_model=error_model,
                          n_iter1=200, n_iter2=100, n_chains=1, seed=seed, n_is=1500, cov_mode=cov_mode)
    final_res["selected_cov_raw"] = curr_cov
    final_res["scm_history"] = scm_history
    final_res["base_ofv"] = base_ofv
    final_res["delta_ofv_total"] = round(base_ofv - float(final_res["ic"]["m2ll"]), 2)
    _prog(1.0, "Hoàn tất Auto-SCM!")
    return final_res


def compute_fim_correlation(res):
    """
    Tính Ma trận Tương quan của các Ước lượng Tham số (Correlation matrix of estimates)
    và Giá trị riêng (Eigenvalues: MIN, MAX, MAX/MIN) tương đương tab STD.ERRORS của Monolix.
    """
    cov = res.get("fim_cov")
    labels = res.get("fim_labels")
    if cov is None or labels is None or len(labels) == 0:
        return None, np.nan, np.nan, np.nan
    d_sd = np.sqrt(np.maximum(np.diag(cov), 1e-16))
    corr = cov / np.outer(d_sd, d_sd)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    eigs = np.linalg.eigvalsh(corr)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    cond_num = float(max_eig / max(min_eig, 1e-12))

    # Format display labels matching Monolix (V_pop, Cl_pop, ...)
    disp_labels = [f"{l}_pop" if l in res.get("names", []) else l for l in labels]
    corr_df = pd.DataFrame(corr, index=disp_labels, columns=disp_labels)
    return corr_df, min_eig, max_eig, cond_num


def compute_statistical_tests(res):
    """
    Tính bộ kiểm định thống kê chuẩn Monolix (Results > TESTS):
    1. COVARIATES: Pearson correlation test (continuous) & ANOVA F-test (categorical) cho từng eta_P.
    2. RANDOM EFFECTS: Shapiro-Wilk test kiểm tra phân phối chuẩn và Correlation t-test giữa các eta.
    3. RESIDUALS: Shapiro-Wilk test trên IWRES và NPDE.
    """
    data = res["data"]
    names = res["names"]
    pop_phi = pop_mean_phi(res)
    etas = res["phi_hat"] - pop_phi
    cov_types = data.get("cov_types", data.get("detected_covariates", {}))
    bdf = data["baseline_cov"]

    # 1. Covariate tests per parameter
    cov_tests = {}
    for j, p in enumerate(names):
        eta_p = etas[:, j]
        rows = []
        for c, ctype in cov_types.items():
            if ctype == "ignore":
                continue
            col_key = c if c in bdf.columns else (f"{c}_base" if f"{c}_base" in bdf.columns else None)
            if col_key is None:
                continue
            if ctype == "continuous":
                xv = pd.to_numeric(bdf[col_key], errors="coerce").values.astype(float)
                valid = np.isfinite(xv) & np.isfinite(eta_p)
                n_v = int(valid.sum())
                if n_v > 3 and np.std(xv[valid]) > 1e-8:
                    lr = linregress(xv[valid], eta_p[valid])
                    r_val = float(lr.rvalue)
                    t_stat = float(r_val * np.sqrt((n_v - 2) / max(1.0 - r_val**2, 1e-12)))
                    pval = float(lr.pvalue)
                    rows.append({
                        "Covariate": c,
                        "Type": "continuous",
                        "COEFF": round(r_val, 3),
                        "STATISTICS": round(t_stat, 2),
                        "P-VALUE": pval
                    })
            elif ctype == "categorical":
                cats = bdf[col_key].fillna("NA").astype(str).str.replace(r"\.0$", "", regex=True)
                grps = [eta_p[(cats == lvl).values] for lvl in cats.unique() if (cats == lvl).sum() >= 2]
                if len(grps) >= 2:
                    f_stat, pval = f_oneway(*grps)
                    rows.append({
                        "Covariate": c,
                        "Type": "categorical",
                        "COEFF": np.nan,
                        "STATISTICS": round(float(f_stat), 2) if np.isfinite(f_stat) else np.nan,
                        "P-VALUE": float(pval) if np.isfinite(pval) else 1.0
                    })
        df_ct = pd.DataFrame(rows)
        if not df_ct.empty:
            df_ct = df_ct.sort_values("P-VALUE").reset_index(drop=True)
        cov_tests[p] = df_ct

    # 2. Random effects normality (Shapiro-Wilk)
    re_norm_rows = []
    for j, p in enumerate(names):
        eta_p = etas[:, j]
        valid = eta_p[np.isfinite(eta_p)]
        if 3 <= len(valid) <= 5000:
            w_stat, pval = shapiro(valid)
            re_norm_rows.append({
                "Random Effect": f"eta_{p}",
                "STATISTICS (W)": round(float(w_stat), 3),
                "P-VALUE": float(pval)
            })
    re_norm_df = pd.DataFrame(re_norm_rows)

    # 3. Joint distribution of random effects (Correlation t-test)
    re_corr_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            e1, e2 = etas[:, i], etas[:, j]
            valid = np.isfinite(e1) & np.isfinite(e2)
            n_v = int(valid.sum())
            if n_v > 3 and np.std(e1[valid]) > 1e-8 and np.std(e2[valid]) > 1e-8:
                lr = linregress(e1[valid], e2[valid])
                r_val = float(lr.rvalue)
                t_stat = float(r_val * np.sqrt((n_v - 2) / max(1.0 - r_val**2, 1e-12)))
                re_corr_rows.append({
                    "Pair": f"eta_{names[i]} ~ eta_{names[j]}",
                    "COEFF (r)": round(r_val, 3),
                    "STATISTICS (t)": round(t_stat, 2),
                    "P-VALUE": float(lr.pvalue)
                })
    re_corr_df = pd.DataFrame(re_corr_rows)

    # 4. Residuals normality (Shapiro-Wilk on IWRES, NPDE)
    resid_rows = []
    if "diag" in res and "table" in res["diag"]:
        tt = res["diag"]["table"]
        for col in ["IWRES", "NPDE"]:
            if col in tt.columns:
                vals = tt[col].dropna().values
                if 3 <= len(vals) <= 5000:
                    w_stat, pval = shapiro(vals)
                    resid_rows.append({
                        "Residual": col,
                        "STATISTICS (W)": round(float(w_stat), 3),
                        "P-VALUE": float(pval)
                    })
    resid_df = pd.DataFrame(resid_rows)

    return {
        "cov_tests": cov_tests,
        "re_normality": re_norm_df,
        "re_corr": re_corr_df,
        "resid_normality": resid_df,
    }


def generate_model_proposal(res):
    """
    Cơ chế PROPOSAL chuẩn Monolix dựa trên các mẫu từ Phân phối có Điều kiện (Conditional Distribution):
    1. ERROR MODEL: Khớp MLE cả 4 mô hình sai số (constant, proportional, combined1, combined) trên dự đoán
       từ các mẫu conditional distribution và xếp hạng theo BICc thấp nhất.
    2. COVARIATE MODEL: Chạy hồi quy tuyến tính từng bước (Stepwise Linear Regression) tối thiểu hóa BICc
       giữa các mẫu log(psi_i) từ conditional distribution và toàn bộ các hiệp biến, tự động loại đa cộng tuyến.
    3. CORRELATION MODEL: Sau khi loại bỏ ảnh hưởng hiệp biến, tính ma trận tương quan phần dư ngẫu nhiên
       (eta_resid) trên conditional distribution và đánh giá cải thiện BICc.
    """
    data = res["data"]
    names = res["names"]
    N, T = data["N"], data["T"]
    mask = data["mask"]
    y_mat = data["y"]
    cur_err = res.get("error_model", "combined")
    cur_cov = res.get("selected_cov_raw") or res.get("cov_model", {})
    reasons = []

    # Get conditional distribution samples [S, N, P] (fallback to cond_mean + cond_sd or phi_hat)
    if "cond_samples" in res and res["cond_samples"] is not None:
        cond_s = np.asarray(res["cond_samples"], dtype=float)
    elif "cond_mean" in res and "cond_sd" in res:
        rng = np.random.default_rng(123)
        cm, csd = res["cond_mean"], res["cond_sd"]
        cond_s = cm[None, :, :] + csd[None, :, :] * rng.standard_normal((5, N, len(names)))
    else:
        cond_s = res["phi_hat"][None, :, :]
    S = cond_s.shape[0]

    # ── 1. ERROR MODEL PROPOSAL (MLE trên Conditional Distribution, xếp hạng theo BICc) ──
    sub_ids = data["ids"] if "ids" in data else None
    sub_doses = [data["sub_doses"][sid] for sid in data["ids"]] if "sub_doses" in data else None
    sub_cov = [data["sub_cov_events"][sid] for sid in data["ids"]] if "sub_cov_events" in data else None
    tinf = data.get("tinf", 1.0)

    f_list, y_list = [], []
    for s_idx in range(S):
        f_s = predict(res["model_name"], data["t"], data["dose"], cond_s[s_idx],
                      data=data, sub_doses=sub_doses, sub_cov=sub_cov,
                      beta=res["beta"], cov_model=res["cov_model"],
                      cov_mode=res.get("cov_mode", "time-varying"), tinf=tinf, subject_ids=sub_ids)
        f_list.append(f_s[mask])
        y_list.append(y_mat[mask])

    f_all = np.concatenate(f_list)
    y_all = np.concatenate(y_list)
    r2_all = (y_all - f_all) ** 2
    n_obs = int(mask.sum())

    err_candidates = []
    for em in ["proportional", "constant", "combined1", "combined"]:
        if em == "constant":
            a_hat = float(np.sqrt(max(np.mean(r2_all), 1e-8)))
            b_hat = 0.0
            sd = np.maximum(a_hat, 1e-8)
            k_par = 1
        elif em == "proportional":
            a_hat = 0.0
            b_hat = float(np.sqrt(max(np.mean(r2_all / np.maximum(f_all ** 2, 1e-10)), 1e-8)))
            sd = np.maximum(b_hat * np.abs(f_all), 1e-8)
            k_par = 1
        elif em == "combined1":
            def obj_c1(x):
                g = np.maximum(np.exp(x[0]) + np.exp(x[1]) * np.abs(f_all), 1e-8)
                return np.sum(np.log(g) + 0.5 * r2_all / (g ** 2))
            opt = minimize(obj_c1, np.log([0.5, 0.15]), method="L-BFGS-B", bounds=[(-7, 3), (-7, 1)])
            a_hat, b_hat = float(np.exp(opt.x[0])), float(np.exp(opt.x[1]))
            sd = np.maximum(a_hat + b_hat * np.abs(f_all), 1e-8)
            k_par = 2
        else:  # combined / combined2
            def obj_c2(x):
                v = np.maximum(np.exp(2 * x[0]) + np.exp(2 * x[1]) * (f_all ** 2), 1e-10)
                return np.sum(0.5 * np.log(v) + 0.5 * r2_all / v)
            opt = minimize(obj_c2, np.log([0.5, 0.15]), method="L-BFGS-B", bounds=[(-7, 3), (-7, 1)])
            a_hat, b_hat = float(np.exp(opt.x[0])), float(np.exp(opt.x[1]))
            sd = np.maximum(np.sqrt(a_hat ** 2 + (b_hat * f_all) ** 2), 1e-8)
            k_par = 2

        # Average log-likelihood over S draws so effective sample count is n_obs
        m2ll_e = float(np.sum(LOG2PI + 2.0 * np.log(sd) + r2_all / (sd ** 2)) / S)
        bicc_e = float(m2ll_e + k_par * np.log(max(n_obs, 1)))
        err_candidates.append({
            "Error Model": em,
            "-2LL": round(m2ll_e, 2),
            "k": k_par,
            "BICc": round(bicc_e, 2),
            "Parameters": f"b={b_hat:.3f}" if em == "proportional" else (f"a={a_hat:.3f}" if em == "constant" else f"a={a_hat:.3f}, b={b_hat:.3f}")
        })

    err_df = pd.DataFrame(err_candidates).sort_values("BICc").reset_index(drop=True)
    min_err_bicc = float(err_df["BICc"].iloc[0])
    err_df["ΔBICc"] = (err_df["BICc"] - min_err_bicc).round(2)
    prop_err = str(err_df["Error Model"].iloc[0])
    if prop_err != cur_err:
        reasons.append(f"ERROR MODEL: Đề xuất chuyển `{cur_err}` → `{prop_err}` (BICc thấp nhất = {min_err_bicc:.2f}).")

    # ── 2. COVARIATE MODEL PROPOSAL (Stepwise Linear Regression theo BICc trên Conditional Distribution) ──
    cov_types = data.get("cov_types", data.get("detected_covariates", {}))
    cov_dict = data.get("cov", {})
    cat_info = data.get("cat_info", {})

    # Build covariate feature columns (one column per covariate; multi-level categorical uses its dummies)
    active_cov_names = [c for c, ct in cov_types.items() if ct != "ignore"]
    cov_cols_map = {}
    for c in active_cov_names:
        if c in cat_info and cat_info[c].get("dummies"):
            cols_c = [cov_dict[d_name] for d_name, _ in cat_info[c]["dummies"] if d_name in cov_dict]
            if cols_c:
                cov_cols_map[c] = np.column_stack(cols_c)
        elif c in cov_dict:
            cov_cols_map[c] = cov_dict[c][:, None]

    def _reg_bicc(y_stack, X_base_list):
        # X_base_list: list of [N, d_k] arrays
        if X_base_list:
            X_n = np.column_stack([np.ones((N, 1))] + X_base_list)
        else:
            X_n = np.ones((N, 1))
        X_stack = np.tile(X_n, (S, 1))
        # OLS on stacked conditional samples
        beta_hat, _, _, _ = np.linalg.lstsq(X_stack, y_stack, rcond=None)
        resid = y_stack - X_stack @ beta_hat
        rss_eff = max(float(np.sum(resid ** 2)) / S, 1e-10)
        k_eff = X_n.shape[1] + 1  # beta + sigma^2
        m2ll_r = N * (LOG2PI + np.log(rss_eff / N) + 1.0)
        return float(m2ll_r + k_eff * np.log(max(N, 1))), beta_hat

    prop_cov = {}
    cov_steps = []
    resid_etas = np.zeros((N, len(names)))

    for j, p in enumerate(names):
        y_stack = cond_s[:, :, j].reshape(-1)
        selected = []
        cur_bicc, cur_b = _reg_bicc(y_stack, [])
        cov_steps.append({
            "Parameter": p, "Step": "Base", "Covariate": "None",
            "BICc": round(cur_bicc, 2), "ΔBICc": 0.0, "Decision": "Reference"
        })

        # Forward stepwise by BICc
        remaining = list(cov_cols_map.keys())
        step_i = 1
        while remaining:
            best_bicc = cur_bicc
            best_c = None
            for c in remaining:
                cand_list = [cov_cols_map[sc] for sc in selected + [c]]
                b_val, _ = _reg_bicc(y_stack, cand_list)
                # Require meaningful BICc reduction (> 2.5 units, ~ p < 0.01) to avoid spurious proposals
                if b_val < best_bicc - 2.5:
                    best_bicc = b_val
                    best_c = c
            if best_c is not None:
                delta_b = best_bicc - cur_bicc
                selected.append(best_c)
                remaining.remove(best_c)
                cur_bicc = best_bicc
                cov_steps.append({
                    "Parameter": p, "Step": f"Forward {step_i}", "Covariate": f"+ {best_c}",
                    "BICc": round(cur_bicc, 2), "ΔBICc": round(delta_b, 2), "Decision": "Selected (BICc giảm)"
                })
                step_i += 1
            else:
                break

        # Backward check by BICc
        b_i = 1
        while len(selected) > 0:
            best_rem_bicc = cur_bicc
            drop_c = None
            for c in selected:
                cand_list = [cov_cols_map[sc] for sc in selected if sc != c]
                b_val, _ = _reg_bicc(y_stack, cand_list)
                if b_val < best_rem_bicc - 1e-4:
                    best_rem_bicc = b_val
                    drop_c = c
            if drop_c is not None:
                delta_b = best_rem_bicc - cur_bicc
                selected.remove(drop_c)
                cur_bicc = best_rem_bicc
                cov_steps.append({
                    "Parameter": p, "Step": f"Backward {b_i}", "Covariate": f"- {drop_c}",
                    "BICc": round(cur_bicc, 2), "ΔBICc": round(delta_b, 2), "Decision": "Dropped (BICc giảm)"
                })
                b_i += 1
            else:
                break

        if selected:
            prop_cov[p] = selected
            if set(selected) != set(cur_cov.get(p, [])):
                reasons.append(f"COVARIATE MODEL (`{p}`): Đề xuất `{', '.join(selected)}` (tối thiểu hóa BICc = {cur_bicc:.2f} trên Conditional Distribution).")

        # Compute residual eta after removing proposed covariates for Correlation Model check
        X_final = np.column_stack([np.ones((N, 1))] + [cov_cols_map[sc] for sc in selected]) if selected else np.ones((N, 1))
        _, b_fin = _reg_bicc(y_stack, [cov_cols_map[sc] for sc in selected])
        cm_mean = cond_s[:, :, j].mean(axis=0)
        resid_etas[:, j] = cm_mean - (X_final @ b_fin)

    cov_steps_df = pd.DataFrame(cov_steps)

    # ── 3. CORRELATION MODEL PROPOSAL (Random effects residual correlation trên Conditional Distribution) ──
    corr_rows = []
    prop_corrs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            e1, e2 = resid_etas[:, i], resid_etas[:, j]
            if np.std(e1) > 1e-8 and np.std(e2) > 1e-8:
                lr = linregress(e1, e2)
                r_val = float(lr.rvalue)
                pval = float(lr.pvalue)
                # Likelihood improvement of bivariate normal vs diagonal: -N * log(1 - r^2)
                d_m2ll = -N * np.log(max(1.0 - r_val ** 2, 1e-8))
                # BICc improvement: d_m2ll - log(N) (>0 means correlated model has lower BICc)
                d_bicc = float(d_m2ll - np.log(max(N, 1)))
                is_prop = (d_bicc > 0.0 and abs(r_val) >= 0.25)
                if is_prop:
                    prop_corrs.append(f"corr({names[i]}, {names[j]})")
                    reasons.append(f"CORRELATION MODEL: Đề xuất thêm tương quan `({names[i]}, {names[j]})` (r = {r_val:.3f}, cải thiện BICc = {d_bicc:.2f}).")
                corr_rows.append({
                    "Pair": f"eta_{names[i]} ~ eta_{names[j]}",
                    "Correlation (r)": round(r_val, 3),
                    "p-value": f"{pval:.2e}",
                    "ΔBICc (vs Diagonal)": round(-d_bicc, 2),
                    "Proposal": "Add Correlation ✓" if is_prop else "Keep Independent"
                })
    corr_df = pd.DataFrame(corr_rows)

    if not reasons:
        reasons.append("Mô hình hiện tại đã đạt BICc tối ưu trên cả 3 thành phần (Error, Covariate, Correlation).")

    return {
        "current_error_model": cur_err,
        "proposed_error_model": prop_err,
        "current_cov_model": cur_cov,
        "proposed_cov_model": prop_cov,
        "proposed_correlations": prop_corrs,
        "error_table": err_df,
        "cov_steps_table": cov_steps_df,
        "corr_table": corr_df,
        "reasons": reasons,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# THẨM ĐỊNH NGOẠI CHUẨN MONOLIX (EXTERNAL VALIDATION — FIXED PARAMETERS)
# ═══════════════════════════════════════════════════════════════════════════════

def build_fixed_model_spec(res, label=None):
    """
    Đóng gói đặc tả mô hình đã khóa tham số (FIXED) từ kết quả SAEM `res`.
    Bảo toàn tuyệt đối: theta/beta, omega, err, error_model, cov_model,
    ref_medians, cat_info, cov_types, cov_mode để đảm bảo ZERO DATA LEAKAGE
    khi đánh giá trên tập dữ liệu ngoại độc lập.
    """
    d = res.get("data", {})
    names = list(res["names"])
    cov_model = {p: list(res.get("cov_model", {}).get(p, [])) for p in names}
    beta = [np.asarray(b, dtype=float).copy() for b in res["beta"]]
    omega = np.asarray(res["omega"], dtype=float).copy()
    err = np.asarray(res["err"], dtype=float).copy()
    ref_medians = {k: float(v) for k, v in d.get("ref_medians", {}).items()}
    cat_info = {
        k: {
            "ref": v.get("ref"),
            "levels": list(v.get("levels", [])),
            "dummies": [tuple(x) for x in v.get("dummies", [])],
        }
        for k, v in d.get("cat_info", {}).items()
    }
    cov_types = dict(d.get("cov_types", {}))
    cov_mode = d.get("cov_mode", "time-varying")
    tinf = float(d.get("tinf", 1.0))

    train_summary = {
        "N": int(d.get("N", 0)),
        "nobs": int(d.get("nobs", 0)),
        "m2ll_train": float(res["ic"]["m2ll"]) if "ic" in res and "m2ll" in res["ic"] else np.nan,
    }

    return {
        "label": label or f"{res['model_name']} ({res.get('error_model', 'combined')})",
        "model_name": res["model_name"],
        "names": names,
        "beta": beta,
        "omega": omega,
        "err": err,
        "error_model": res.get("error_model", "combined"),
        "cov_model": cov_model,
        "ref_medians": ref_medians,
        "cat_info": cat_info,
        "cov_types": cov_types,
        "cov_mode": cov_mode,
        "regressors": [dict(r) for r in d.get("regressors", [])],
        "tinf": tinf,
        "train_summary": train_summary,
    }


def build_manual_model_spec(model_name, theta, omega, err, error_model="combined",
                            cov_model=None, beta_cov=None, ref_medians=None,
                            cat_info=None, cov_types=None, cov_mode="time-varying",
                            tinf=1.0, label="Manual / Literature Model", regressors=None):
    """
    Tạo đặc tả mô hình cố định (FIXED) từ tham số nhập tay / y văn để thẩm định ngoại
    trực tiếp trên dữ liệu lâm sàng (tương đương chế độ FIXED của Monolix).

    Parameters
    ----------
    theta : dict {param: typical_value (>0)}
    omega : dict {param: sd_eta (>=0)}
    err : tuple/list (a, b)
    cov_model : dict {param: [cov_name, ...]}
    beta_cov : dict {(param, cov_name): float} hoặc {param: [float, ...]}
    ref_medians : dict {cov_name: float (>0)}
    """
    if model_name not in MODELS:
        raise ValueError(f"Unknown model_name '{model_name}'. Available: {list(MODELS.keys())}")
    names = list(MODELS[model_name]["params"])
    cov_model = {p: list((cov_model or {}).get(p, [])) for p in names}
    beta_cov = beta_cov or {}

    beta = []
    for p in names:
        th_val = float(theta[p])
        if th_val <= 0:
            raise ValueError(f"Typical parameter theta[{p}] must be > 0, got {th_val}")
        b_list = [float(np.log(th_val))]
        p_covs = cov_model[p]
        if p in beta_cov and isinstance(beta_cov[p], (list, tuple, np.ndarray)):
            if len(beta_cov[p]) != len(p_covs):
                raise ValueError(f"beta_cov[{p}] length mismatch with cov_model[{p}]")
            b_list.extend(float(v) for v in beta_cov[p])
        else:
            for c in p_covs:
                b_list.append(float(beta_cov.get((p, c), 0.0)))
        beta.append(np.asarray(b_list, dtype=float))

    om_arr = np.asarray([max(float(omega.get(p, 0.3)), 1e-6) for p in names], dtype=float)
    err_arr = np.asarray([float(err[0]), float(err[1])], dtype=float)

    ref_meds = {k: float(v) for k, v in (ref_medians or {}).items()}
    c_types = dict(cov_types or {})
    c_info = dict(cat_info or {})
    dummy_names = {dn for ci in c_info.values() for dn, _ in ci.get("dummies", [])}
    for p, clist in cov_model.items():
        for c in clist:
            if c in dummy_names:
                continue
            if c not in c_types:
                c_types[c] = "continuous" if c in ref_meds else "categorical"
            if c_types[c] == "categorical" and c not in c_info:
                c_info[c] = {"ref": "0", "levels": ["0", "1"], "dummies": []}

    return {
        "label": label,
        "model_name": model_name,
        "names": names,
        "beta": beta,
        "omega": om_arr,
        "err": err_arr,
        "error_model": error_model,
        "cov_model": cov_model,
        "ref_medians": ref_meds,
        "cat_info": c_info,
        "cov_types": c_types,
        "cov_mode": cov_mode,
        "regressors": [dict(r) for r in (regressors or [])],
        "tinf": float(tinf),
        "train_summary": {"N": 0, "nobs": 0, "m2ll_train": np.nan},
    }


def prepare_external_data(ext_source, fixed_spec):
    """
    Chuẩn bị tập dữ liệu ngoại bằng cách áp dụng ĐÚNG ref_medians, cat_info,
    cov_types và cov_mode của mô hình gốc (ZERO DATA LEAKAGE).

    Trả về: (ext_data, ext_X, warnings_list)
    """
    warnings_list = []
    names = fixed_spec["names"]
    cov_model = fixed_spec["cov_model"]
    req_covs = sorted({c for clist in cov_model.values() for c in clist})
    ref_medians = dict(fixed_spec.get("ref_medians", {}))
    cat_info = fixed_spec.get("cat_info", {})
    cov_types = dict(fixed_spec.get("cov_types", {}))
    cov_mode = fixed_spec.get("cov_mode", "time-varying")

    # Case 1: Clinical dataset dict from data_io.load_dataset / subset_dataset_by_ids
    if isinstance(ext_source, dict) and "sub_doses" in ext_source:
        d = dict(ext_source)
        d["ext_cov_types"] = dict(ext_source.get("cov_types", ext_source.get("detected_covariates", {})))
        bdf = d["baseline_cov"]
        cov_dict = {}

        # Build reverse map from dummy name -> (parent_col, level_str)
        dummy_to_parent = {}
        for parent_c, cinfo in cat_info.items():
            for d_name, lvl in cinfo.get("dummies", []):
                dummy_to_parent[d_name] = (parent_c, str(lvl))

        # Populate all covariates known to the training model (and required ones)
        all_cov_keys = list(dict.fromkeys(list(cov_types.keys()) + req_covs))
        for c in all_cov_keys:
            if c in dummy_to_parent:
                parent_c, target_lvl = dummy_to_parent[c]
                col_key = parent_c if parent_c in bdf.columns else (
                    f"{parent_c}_base" if f"{parent_c}_base" in bdf.columns else None
                )
                if col_key is None:
                    if c in req_covs:
                        raise ValueError(
                            f"Tập dữ liệu ngoại thiếu cột covariate bắt buộc '{parent_c}' (cần cho '{c}')."
                        )
                    continue
                raw_s = bdf[col_key].fillna("NA").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
                known_lvls = set(str(x) for x in cat_info.get(parent_c, {}).get("levels", []))
                unseen = sorted(set(raw_s.unique()) - known_lvls)
                if unseen:
                    warnings_list.append(
                        f"Covariate '{parent_c}' có nhãn mới chưa gặp ở tập train: {unseen} (xử lý như nhóm tham chiếu)."
                    )
                cov_dict[c] = (raw_s == target_lvl).values.astype(float)
                continue

            ctype = cov_types.get(c, "continuous" if c in ref_medians else "categorical")
            if ctype == "ignore" and c not in req_covs:
                continue

            col_key = c if c in bdf.columns else (f"{c}_base" if f"{c}_base" in bdf.columns else None)
            if col_key is None:
                if c in req_covs:
                    raise ValueError(
                        f"Tập dữ liệu ngoại thiếu cột covariate bắt buộc '{c}' mà mô hình đang sử dụng."
                    )
                continue

            if ctype == "continuous":
                vals = pd.to_numeric(bdf[col_key], errors="coerce").values.astype(float)
                if c in ref_medians and np.isfinite(ref_medians[c]) and ref_medians[c] > 0:
                    med = float(ref_medians[c])
                else:
                    med = float(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 1.0
                    if not np.isfinite(med) or med <= 0:
                        med = 1.0
                    ref_medians[c] = med
                    if c in req_covs:
                        warnings_list.append(
                            f"Mô hình gốc không có ref_median cho '{c}'; tạm dùng median tập ngoại ({med:.3g})."
                        )
                n_missing = int(np.sum(~np.isfinite(vals)))
                if n_missing > 0:
                    warnings_list.append(
                        f"Covariate '{c}' có {n_missing} bệnh nhân ngoại bị khuyết; đã điền bằng giá trị quy chiếu tập train ({med:.3g})."
                    )
                vals = np.where(np.isfinite(vals), vals, med)
                cov_dict[c] = np.log(np.maximum(vals, 1e-4) / med)
            else:
                raw_s = bdf[col_key].fillna("NA").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
                cinfo = cat_info.get(c, {"ref": "0", "levels": ["0", "1"], "dummies": []})
                if not cinfo.get("dummies"):
                    cov_dict[c] = pd.to_numeric(raw_s, errors="coerce").fillna(0.0).values.astype(float)
                else:
                    for d_name, lvl in cinfo["dummies"]:
                        cov_dict[d_name] = (raw_s == str(lvl)).values.astype(float)

        # Ensure time-varying CLCr_CG events exist for every external subject if needed
        if cov_mode == "time-varying" and "CLCr_CG" in cov_model.get("CL", []):
            sub_cov = {sid: dict(ev) for sid, ev in d.get("sub_cov_events", {}).items()}
            for idx_s, sid in enumerate(d["ids"]):
                if sid not in sub_cov:
                    sub_cov[sid] = {}
                if "CLCr_CG" not in sub_cov[sid] or not sub_cov[sid]["CLCr_CG"]:
                    col_k = "CLCr_CG" if "CLCr_CG" in bdf.columns else (
                        "CLCr_CG_base" if "CLCr_CG_base" in bdf.columns else None
                    )
                    val_b = float(pd.to_numeric(bdf.iloc[idx_s][col_k], errors="coerce")) if col_k else ref_medians.get("CLCr_CG", 80.0)
                    if not np.isfinite(val_b) or val_b <= 0:
                        val_b = float(ref_medians.get("CLCr_CG", 80.0))
                    sub_cov[sid]["CLCr_CG"] = [(0.0, val_b)]
            d["sub_cov_events"] = sub_cov

        d["cov"] = cov_dict
        d["ref_medians"] = ref_medians
        d["cat_info"] = cat_info
        d["cov_types"] = cov_types
        d["cov_mode"] = cov_mode
        if fixed_spec.get("regressors"):
            d["regressors"] = [dict(r) for r in fixed_spec["regressors"]]
        d["dose"] = np.zeros((d["N"], 1))
        if "tinf" not in d:
            d["tinf"] = float(fixed_spec.get("tinf", 1.0))
        ext_X = design_matrices(d, names, cov_model)
        return d, ext_X, warnings_list

    # Case 2: Simple long DataFrame (ID, TIME, DV, DOSE, WT, AGE, SEX)
    d = prepare_data(ext_source, cov_model=cov_model, cov_mode=cov_mode)
    d["ref_medians"] = ref_medians
    d["cat_info"] = cat_info
    d["cov_types"] = cov_types
    d["cov_mode"] = cov_mode
    for c in req_covs:
        if c not in d["cov"]:
            raise ValueError(f"Tập dữ liệu ngoại thiếu cột covariate bắt buộc '{c}'.")
    ext_X = design_matrices(d, names, cov_model)
    return d, ext_X, warnings_list


def _subject_neg_log_posterior(eta, mean_i, om, res, t, y, mk, ds, sub_d, sub_c, sid):
    """Exact negative log-posterior: -log p(y_i | mu_i + eta; theta_fixed) + 0.5 * sum((eta/om)^2)."""
    d = res["data"]
    ll = loglik_rows(
        (mean_i + eta)[None], res["model_name"], t, y, mk, ds, res["err"],
        error_model=res["error_model"], const=False, data=d,
        sub_doses=sub_d, sub_cov=sub_c, beta=res["beta"], cov_model=res["cov_model"],
        cov_mode=d.get("cov_mode", "time-varying"), tinf=d.get("tinf", 1.0),
        subject_ids=[sid],
    )[0]
    prior_pen = 0.5 * float(np.sum((eta / np.maximum(om, 1e-8)) ** 2))
    val = -float(ll) + prior_pen
    return val if np.isfinite(val) else 1e30


def _optimize_subject_map(mean_i, om, res, t, y, mk, ds, sub_d, sub_c, sid, n_starts=3, compute_hessian=True, x0_init=None):
    """
    Tìm nghiệm MAP toàn cục cho 1 cá thể bằng đa điểm khởi tạo (L-BFGS-B + BFGS polish)
    và tính Hessian số học (xấp xỉ Laplace) + chuẩn gradient tại nghiệm.
    """
    P = len(om)
    om_safe = np.maximum(om, 1e-6)
    if not np.any(mk):
        return np.zeros(P), np.diag(om_safe ** 2), 0.0

    def obj(eta):
        return _subject_neg_log_posterior(eta, mean_i, om_safe, res, t, y, mk, ds, sub_d, sub_c, sid)

    bounds = [(-6.0 * om_safe[j], 6.0 * om_safe[j]) for j in range(P)]
    starts = [np.asarray(x0_init, dtype=float)] if x0_init is not None else [np.zeros(P)]
    if n_starts >= 2:
        starts.append(0.5 * om_safe)
    if n_starts >= 3:
        starts.append(-0.5 * om_safe)

    best_x = starts[0].copy()
    best_f = obj(best_x)
    for x0 in starts:
        r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-11, "gtol": 1e-7})
        if np.isfinite(r.fun) and r.fun < best_f:
            best_f = float(r.fun)
            best_x = np.asarray(r.x, dtype=float)

    if not compute_hessian:
        return best_x, np.diag(om_safe ** 2), 0.0

    # Unconstrained BFGS polish for tight gradient accuracy (accept if improved & inside safe envelope)
    r_pol = minimize(obj, best_x, method="BFGS", options={"gtol": 1e-8, "maxiter": 80})
    if np.isfinite(r_pol.fun) and r_pol.fun <= best_f and np.all(np.abs(r_pol.x) <= 8.0 * om_safe):
        best_f = float(r_pol.fun)
        best_x = np.asarray(r_pol.x, dtype=float)

    # Central-difference gradient & Hessian at MAP for convergence check and Laplace covariance
    h = 1e-4 * np.maximum(om_safe, 0.05)
    grad = np.zeros(P)
    H = np.zeros((P, P))
    f0 = obj(best_x)
    for j in range(P):
        ej = np.zeros(P)
        ej[j] = h[j]
        fp = obj(best_x + ej)
        fm = obj(best_x - ej)
        grad[j] = (fp - fm) / (2.0 * h[j])
        H[j, j] = (fp - 2.0 * f0 + fm) / (h[j] ** 2)
        for k in range(j):
            ek = np.zeros(P)
            ek[k] = h[k]
            fpp = obj(best_x + ej + ek)
            fpm = obj(best_x + ej - ek)
            fmp = obj(best_x - ej + ek)
            fmm = obj(best_x - ej - ek)
            H[j, k] = H[k, j] = (fpp - fpm - fmp + fmm) / (4.0 * h[j] * h[k])

    H = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H)
    eigvals_safe = np.maximum(eigvals, 1.0 / np.maximum(om_safe ** 2, 1e-6).max() * 0.1)
    eigvals_safe = np.maximum(eigvals_safe, 1e-4)
    laplace_cov = eigvecs @ np.diag(1.0 / eigvals_safe) @ eigvecs.T
    laplace_cov = 0.5 * (laplace_cov + laplace_cov.T)
    max_grad = float(np.max(np.abs(grad))) if P > 0 else 0.0
    return best_x, laplace_cov, max_grad


def compute_ebe_fixed(ext_res, n_starts=3):
    """
    Tính EBE (Conditional Mode / MAP) cho toàn bộ bệnh nhân ngoại với tham số quần thể cố định.
    Trả về: (phi_hat [N, P], eta_hat [N, P], laplace_cov [N, P, P], max_grad_norm)
    """
    mean = pop_mean_phi(ext_res)
    om = np.asarray(ext_res["omega"], dtype=float)
    d = ext_res["data"]
    N, P = d["N"], len(ext_res["names"])
    eta_hat = np.zeros((N, P))
    laplace_cov = np.zeros((N, P, P))
    max_grad_all = 0.0

    for i in range(N):
        sid = d["ids"][i] if "ids" in d else i
        t, y, mk, ds, sub_d, sub_c = _subj(ext_res, i)
        e_opt, cov_i, g_norm = _optimize_subject_map(
            mean[i], om, ext_res, t, y, mk, ds, sub_d, sub_c, sid, n_starts=n_starts
        )
        eta_hat[i] = e_opt
        laplace_cov[i] = cov_i
        if g_norm > max_grad_all:
            max_grad_all = g_norm

    phi_hat = mean + eta_hat
    return phi_hat, eta_hat, laplace_cov, max_grad_all


def sample_conditional_distribution_fixed(ext_res, phi_hat, laplace_cov,
                                          n_burn=150, n_draws=250, thin=1, seed=42):
    """
    Lấy mẫu Phân phối có Điều kiện p(phi_i | y_i; theta_fixed) bằng Adaptive Random-Walk
    Metropolis-Hastings (chuẩn tác vụ Conditional Distribution trong Monolix).
    Trả về dict: cond_mean [N,P], cond_sd [N,P], cond_samples [n_draws,N,P], accept_rate.
    """
    rng = np.random.default_rng(seed)
    mean = pop_mean_phi(ext_res)
    om = np.maximum(np.asarray(ext_res["omega"], dtype=float), 1e-6)
    d = ext_res["data"]
    N, P = d["N"], len(ext_res["names"])

    samples = np.zeros((n_draws, N, P))
    total_acc = 0
    total_prop = 0

    for i in range(N):
        sid = d["ids"][i] if "ids" in d else i
        t, y, mk, ds, sub_d, sub_c = _subj(ext_res, i)
        if not np.any(mk):
            samples[:, i, :] = mean[i] + om * rng.standard_normal((n_draws, P))
            continue

        # Cholesky factor of Laplace posterior covariance
        cov_i = laplace_cov[i] + 1e-10 * np.eye(P)
        L_prop = np.linalg.cholesky(cov_i)
        scale = 2.38 / np.sqrt(max(P, 1))

        cur_eta = (phi_hat[i] - mean[i]).copy()
        cur_nlp = _subject_neg_log_posterior(cur_eta, mean[i], om, ext_res, t, y, mk, ds, sub_d, sub_c, sid)

        n_total = n_burn + n_draws * thin
        acc_win = 0
        draw_idx = 0
        for step in range(n_total):
            prop_eta = cur_eta + scale * (L_prop @ rng.standard_normal(P))
            prop_nlp = _subject_neg_log_posterior(prop_eta, mean[i], om, ext_res, t, y, mk, ds, sub_d, sub_c, sid)
            log_alpha = cur_nlp - prop_nlp
            if log_alpha >= 0.0 or np.log(rng.random()) < log_alpha:
                cur_eta = prop_eta
                cur_nlp = prop_nlp
                acc_win += 1
                if step >= n_burn:
                    total_acc += 1
            if step >= n_burn:
                total_prop += 1

            # Adapt step scale during burn-in every 25 iterations (target ~30% acceptance)
            if step < n_burn and (step + 1) % 25 == 0:
                rate = acc_win / 25.0
                if rate > 0.42:
                    scale *= 1.25
                elif rate < 0.20:
                    scale *= 0.80
                scale = float(np.clip(scale, 0.15, 5.0))
                acc_win = 0

            if step >= n_burn and (step - n_burn) % thin == 0:
                samples[draw_idx, i, :] = mean[i] + cur_eta
                draw_idx += 1

    cond_mean = samples.mean(axis=0)
    cond_sd = np.maximum(samples.std(axis=0, ddof=1) if n_draws > 1 else np.zeros((N, P)), 1e-4)
    accept_rate = float(total_acc / max(total_prop, 1))
    return {
        "cond_mean": cond_mean,
        "cond_sd": cond_sd,
        "cond_samples": samples,
        "accept_rate": accept_rate,
    }


def compute_sequential_bayesian_forecast(ext_res, mode="sequential"):
    """
    Dự đoán Bayesian Tuần tự thực sự ngoài mẫu (Strictly Causal Out-of-Sample TDM Forecasting):
    - mode='sequential': Với mỗi bệnh nhân có >=2 mẫu (theo thứ tự thời gian), dùng y_1..y_k
      ước lượng MAP eta^(1:k), rồi dự đoán y_{k+1}.
    - mode='first_sample': Dùng duy nhất mẫu đầu tiên y_1 ước lượng eta^(1), rồi dự đoán y_2..y_{n_i}.

    Đảm bảo tuyệt đối KHÔNG rò rỉ thông tin tương lai (y_{k+1} không xuất hiện trong mặt nạ tối ưu).
    """
    mean = pop_mean_phi(ext_res)
    om = np.maximum(np.asarray(ext_res["omega"], dtype=float), 1e-6)
    d = ext_res["data"]
    mn = ext_res["model_name"]
    rows = []

    for i in range(d["N"]):
        sid = d["ids"][i] if "ids" in d else i
        t, y, mk, ds, sub_d, sub_c = _subj(ext_res, i)
        obs_idx = np.where(mk[0])[0]
        if len(obs_idx) < 2:
            continue
        # Ensure strict chronological ordering
        obs_idx = obs_idx[np.argsort(t[0, obs_idx])]

        # Population PRED for comparison on the exact same forecasted points
        pred_row = predict(
            mn, t, ds, mean[i:i + 1], data=d, sub_doses=sub_d, sub_cov=sub_c,
            beta=ext_res["beta"], cov_model=ext_res["cov_model"],
            cov_mode=d.get("cov_mode", "time-varying"), tinf=d.get("tinf", 1.0),
            subject_ids=[sid],
        )[0]

        cached_first_eta = None
        prev_eta = None
        for k in range(1, len(obs_idx)):
            target_j = int(obs_idx[k])
            if mode == "first_sample":
                hist_idx = obs_idx[:1]
                if cached_first_eta is None:
                    mk_hist = np.zeros_like(mk, dtype=bool)
                    mk_hist[0, hist_idx] = True
                    cached_first_eta, _, _ = _optimize_subject_map(
                        mean[i], om, ext_res, t, y, mk_hist, ds, sub_d, sub_c, sid,
                        n_starts=1, compute_hessian=False
                    )
                eta_hist = cached_first_eta
            else:
                hist_idx = obs_idx[:k]
                mk_hist = np.zeros_like(mk, dtype=bool)
                mk_hist[0, hist_idx] = True
                eta_hist, _, _ = _optimize_subject_map(
                    mean[i], om, ext_res, t, y, mk_hist, ds, sub_d, sub_c, sid,
                    n_starts=1, compute_hessian=False, x0_init=prev_eta
                )
                prev_eta = eta_hist

            phi_hist = (mean[i] + eta_hist)[None]
            c_bpred = float(predict(
                mn, t[:, target_j:target_j + 1], ds, phi_hist, data=d,
                sub_doses=sub_d, sub_cov=sub_c, beta=ext_res["beta"],
                cov_model=ext_res["cov_model"], cov_mode=d.get("cov_mode", "time-varying"),
                tinf=d.get("tinf", 1.0), subject_ids=[sid],
            )[0, 0])

            dv_val = float(y[0, target_j])
            pred_val = float(pred_row[target_j])
            rows.append({
                "ID": sid,
                "TIME": float(t[0, target_j]),
                "DV": dv_val,
                "PRED": pred_val,
                "BPRED": c_bpred,
                "n_prior_samples": int(len(hist_idx)),
                "PE_PRED (%)": (pred_val - dv_val) / dv_val * 100.0 if dv_val > 0 else np.nan,
                "PE_BPRED (%)": (c_bpred - dv_val) / dv_val * 100.0 if dv_val > 0 else np.nan,
            })

    return pd.DataFrame(rows)


def compute_prediction_metrics(y_obs, y_pred, n_boot=1000, seed=42):
    """
    Tính bộ chỉ số hiệu năng dự đoán chuẩn Sheiner & Beal (1981) và PopPK lâm sàng:
    MPE (%), MDPE (%) + 95% CI, MDAPE (%) + 95% CI, RMSE, rRMSE (%), MAE, F20 (%), F30 (%).
    """
    obs = np.asarray(y_obs, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(obs) & np.isfinite(pred) & (obs > 0)
    obs, pred = obs[valid], pred[valid]
    n = int(len(obs))
    if n == 0:
        return {
            "n": 0, "mpe": np.nan, "mdpe": np.nan, "mdpe_ci": (np.nan, np.nan),
            "mdape": np.nan, "mdape_ci": (np.nan, np.nan), "mae": np.nan,
            "rmse": np.nan, "rrmse": np.nan, "f20": np.nan, "f30": np.nan,
            "clinical_pass": False, "pe": np.array([]),
        }

    err = pred - obs
    pe = (err / obs) * 100.0
    ape = np.abs(pe)

    mpe = float(np.mean(pe))
    mdpe = float(np.median(pe))
    mdape = float(np.median(ape))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rrmse = float(rmse / np.mean(obs) * 100.0)
    f20 = float(np.mean(ape <= 20.0) * 100.0)
    f30 = float(np.mean(ape <= 30.0) * 100.0)

    # Non-parametric bootstrap 95% CI for MDPE & MDAPE
    if n >= 2 and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        b_mdpe = np.median(pe[idx], axis=1)
        b_mdape = np.median(ape[idx], axis=1)
        mdpe_ci = (float(np.percentile(b_mdpe, 2.5)), float(np.percentile(b_mdpe, 97.5)))
        mdape_ci = (float(np.percentile(b_mdape, 2.5)), float(np.percentile(b_mdape, 97.5)))
    else:
        mdpe_ci = (mdpe, mdpe)
        mdape_ci = (mdape, mdape)

    clinical_pass = (abs(mdpe) <= 20.0) and (mdape <= 30.0) and (f20 >= 35.0) and (f30 >= 50.0)
    return {
        "n": n,
        "mpe": mpe,
        "mdpe": mdpe,
        "mdpe_ci": mdpe_ci,
        "mdape": mdape,
        "mdape_ci": mdape_ci,
        "mae": mae,
        "rmse": rmse,
        "rrmse": rrmse,
        "f20": f20,
        "f30": f30,
        "clinical_pass": bool(clinical_pass),
        "pe": pe,
    }


def compute_npde_tests(npde_values):
    """
    Bộ kiểm định thống kê NPDE chuẩn Comets–Brendel–Mentré (2006/2008) & Monolix:
    1. Mean = 0: Wilcoxon signed-rank test (p_mean)
    2. Variance = 1: Fisher variance test dựa trên phân phối chi^2_{n-1} hai phía (p_var)
    3. Normality: Shapiro-Wilk test (p_dist; fallback KS nếu n > 5000)
    4. Global Bonferroni-adjusted p-value = min(1, 3 * min(p_mean, p_var, p_dist))
    """
    vals = np.asarray(npde_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(len(vals))
    if n < 3:
        return {
            "n": n, "mean": np.nan, "se_mean": np.nan, "sd": np.nan, "variance": np.nan,
            "skewness": np.nan, "kurtosis": np.nan,
            "stat_wilcoxon": np.nan, "p_mean": np.nan,
            "stat_fisher": np.nan, "p_var": np.nan,
            "stat_normality": np.nan, "p_dist": np.nan, "normality_test": "Shapiro-Wilk",
            "p_global": np.nan, "pass_global": False,
        }

    mean_v = float(np.mean(vals))
    var_v = float(np.var(vals, ddof=1))
    sd_v = float(np.sqrt(max(var_v, 0.0)))
    se_mean = float(sd_v / np.sqrt(n))
    skew_v = float(skew(vals, bias=False)) if n >= 3 else np.nan
    kurt_v = float(kurtosis(vals, bias=False)) if n >= 4 else np.nan

    # 1. Wilcoxon signed-rank test (H0: median/mean = 0)
    if np.allclose(vals, 0.0):
        stat_w, p_mean = 0.0, 1.0
    else:
        w_res = wilcoxon(vals, alternative="two-sided")
        stat_w, p_mean = float(w_res.statistic), float(w_res.pvalue)

    # 2. Fisher variance test (H0: sigma^2 = 1) -> (n-1)*s^2 ~ chi2(n-1)
    chi2_stat = float((n - 1) * var_v)
    cdf_val = float(chi2.cdf(chi2_stat, df=n - 1))
    p_var = float(min(1.0, 2.0 * min(cdf_val, 1.0 - cdf_val)))

    # 3. Normality test: Shapiro-Wilk (n <= 5000), else KS
    if n <= 5000:
        sw_stat, p_dist = shapiro(vals)
        norm_name = "Shapiro-Wilk"
    else:
        sw_stat, p_dist = kstest(vals, "norm")
        norm_name = "Kolmogorov-Smirnov"
    stat_norm, p_dist = float(sw_stat), float(p_dist)

    # 4. Global Bonferroni-adjusted p-value
    p_global = float(min(1.0, 3.0 * min(p_mean, p_var, p_dist)))

    return {
        "n": n,
        "mean": mean_v,
        "se_mean": se_mean,
        "sd": sd_v,
        "variance": var_v,
        "skewness": skew_v,
        "kurtosis": kurt_v,
        "stat_wilcoxon": stat_w,
        "p_mean": p_mean,
        "stat_fisher": chi2_stat,
        "p_var": p_var,
        "stat_normality": stat_norm,
        "p_dist": p_dist,
        "normality_test": norm_name,
        "p_global": p_global,
        "pass_global": bool(p_global >= 0.05),
    }


def _compute_vpc_summary(vpc_df, diag_table, pi=(10, 50, 90)):
    """Định lượng mức độ khớp của External VPC: tỷ lệ bin đạt chuẩn & tỷ lệ điểm ngoài PI."""
    if vpc_df is None or len(vpc_df) == 0:
        return {"n_bins": 0, "pct_bins_in_ci": np.nan, "pct_obs_outside_pi": np.nan, "target_outside_pct": 100.0 - (pi[-1] - pi[0])}
    q_lo, q_med, q_hi = pi[0], pi[1], pi[2]
    in_ci_checks = []
    for _, row in vpc_df.iterrows():
        for q in (q_lo, q_med, q_hi):
            in_ci_checks.append(row[f"lo{q}"] <= row[f"obs{q}"] <= row[f"hi{q}"])
    pct_bins_in_ci = float(np.mean(in_ci_checks) * 100.0) if in_ci_checks else np.nan

    # Estimate fraction of external observations falling outside [med_lo, med_hi] interpolated over TIME
    pct_outside = np.nan
    if diag_table is not None and len(diag_table) > 0 and len(vpc_df) >= 1:
        t_obs = diag_table["TIME"].values
        y_obs = diag_table["DV"].values
        t_v = vpc_df["TIME"].values
        lo_band = np.interp(t_obs, t_v, vpc_df[f"med{q_lo}"].values)
        hi_band = np.interp(t_obs, t_v, vpc_df[f"med{q_hi}"].values)
        pct_outside = float(np.mean((y_obs < lo_band) | (y_obs > hi_band)) * 100.0)

    return {
        "n_bins": int(len(vpc_df)),
        "pct_bins_in_ci": pct_bins_in_ci,
        "pct_obs_outside_pi": pct_outside,
        "target_outside_pct": float(100.0 - (q_hi - q_lo)),
    }


def miao_gel_gastwirth_symmetry_test(values):
    """
    Kiểm định đối xứng Miao–Gel–Gastwirth (2006) — đúng thuật toán Monolix `Tests/symmetryResiduals.txt`.
    Trả về: (statistic_Z, p_value).
    """
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 4:
        return np.nan, np.nan
    med = float(np.median(vals))
    mean_v = float(np.mean(vals))
    J = float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(vals - med)))
    if J <= 1e-12:
        return 0.0, 1.0
    T_stat = (mean_v - med) / J
    # Asymptotic variance of sqrt(n) * (mean - median) / J under normality is pi/2 - 1 (~0.5707963)
    z_stat = float(np.sqrt(n) * T_stat / np.sqrt(np.pi / 2.0 - 1.0))
    pval = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
    return z_stat, pval


def compute_external_monolix_tests(ext_res, diag, eta_mode, eta_mean=None, cond_samples=None):
    """
    Trọn bộ kiểm định thống kê `Tests/` chuẩn Monolix 2024R1 trên tập ngoại:
    1. normalityResiduals (Shapiro-Wilk: IWRES, PWRES, NPDE)
    2. symmetryResiduals (Miao-Gel-Gastwirth: IWRES, PWRES, NPDE)
    3. normalityRandomEffects (Shapiro-Wilk: eta_mode & eta_condDist)
    4. correlationRandomEffects (Pearson r, t-stat, p-value giữa các cặp eta)
    5. correlationRandomEffectsCovariates (Pearson / ANOVA giữa eta ngoại và mọi covariate)
    """
    d = ext_res["data"]
    names = ext_res["names"]
    tt = diag["table"]

    # 1 & 2. Residuals Normality & Symmetry
    res_norm_rows, res_sym_rows = [], []
    for col in ["IWRES", "PWRES", "NPDE"]:
        if col not in tt.columns:
            continue
        vals = tt[col].dropna().values
        if 3 <= len(vals) <= 5000:
            w_stat, p_sw = shapiro(vals)
            res_norm_rows.append({
                "Residual": col,
                "Test": "Shapiro-Wilk",
                "Statistic": round(float(w_stat), 4),
                "p-value": float(p_sw),
                "Kết luận (α=0.05)": "Đạt ✓" if p_sw >= 0.05 else "Lệch ✗",
            })
        elif len(vals) > 5000:
            ks_stat, p_ks = kstest(vals, "norm")
            res_norm_rows.append({
                "Residual": col,
                "Test": "Kolmogorov-Smirnov",
                "Statistic": round(float(ks_stat), 4),
                "p-value": float(p_ks),
                "Kết luận (α=0.05)": "Đạt ✓" if p_ks >= 0.05 else "Lệch ✗",
            })
        z_sym, p_sym = miao_gel_gastwirth_symmetry_test(vals)
        if np.isfinite(z_sym):
            res_sym_rows.append({
                "Residual": col,
                "Test": "Symmetry (Miao-Gel-Gastwirth)",
                "Statistic (Z)": round(float(z_sym), 4),
                "p-value": float(p_sym),
                "Kết luận (α=0.05)": "Đối xứng ✓" if p_sym >= 0.05 else "Bất đối xứng ✗",
            })

    # 3. Random Effects Normality (Shapiro-Wilk on mode & conditional mean)
    re_norm_rows = []
    for j, p in enumerate(names):
        e_vec = eta_mode[:, j]
        e_vec = e_vec[np.isfinite(e_vec)]
        if 3 <= len(e_vec) <= 5000 and np.std(e_vec) > 1e-12:
            w_s, p_s = shapiro(e_vec)
            re_norm_rows.append({
                "Random Effect": f"η_{p} (Mode/EBE)",
                "Test": "Shapiro-Wilk",
                "Statistic (W)": round(float(w_s), 4),
                "p-value": float(p_s),
                "Kết luận (α=0.05)": "Chuẩn ✓" if p_s >= 0.05 else "Lệch chuẩn ✗",
            })
        if eta_mean is not None:
            em_vec = eta_mean[:, j]
            em_vec = em_vec[np.isfinite(em_vec)]
            if 3 <= len(em_vec) <= 5000 and np.std(em_vec) > 1e-12:
                w_m, p_m = shapiro(em_vec)
                re_norm_rows.append({
                    "Random Effect": f"η_{p} (Cond. Mean)",
                    "Test": "Shapiro-Wilk",
                    "Statistic (W)": round(float(w_m), 4),
                    "p-value": float(p_m),
                    "Kết luận (α=0.05)": "Chuẩn ✓" if p_m >= 0.05 else "Lệch chuẩn ✗",
                })

    # 4. Random Effects Correlation
    re_corr_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            e1, e2 = eta_mode[:, i], eta_mode[:, j]
            valid = np.isfinite(e1) & np.isfinite(e2)
            nv = int(valid.sum())
            if nv > 3 and np.std(e1[valid]) > 1e-10 and np.std(e2[valid]) > 1e-10:
                lr = linregress(e1[valid], e2[valid])
                r_v = float(lr.rvalue)
                t_v = float(r_v * np.sqrt((nv - 2) / max(1.0 - r_v ** 2, 1e-12)))
                re_corr_rows.append({
                    "Pair": f"η_{names[i]} ~ η_{names[j]}",
                    "Coeff (r)": round(r_v, 4),
                    "Statistic (t)": round(t_v, 3),
                    "p-value": float(lr.pvalue),
                    "Kết luận (α=0.05)": "Độc lập ✓" if lr.pvalue >= 0.05 else "Còn tương quan ✗",
                })

    # 5. Random Effects vs Covariates Correlation (Monolix correlationRandomEffectsCovariates.txt)
    re_cov_rows = []
    bdf = d.get("baseline_cov")
    cov_types = d.get("ext_cov_types") or d.get("cov_types", d.get("detected_covariates", {}))
    if bdf is not None and len(bdf) == d["N"]:
        for cname, ctype in cov_types.items():
            if ctype == "ignore":
                continue
            col_k = cname if cname in bdf.columns else (f"{cname}_base" if f"{cname}_base" in bdf.columns else None)
            if col_k is None:
                continue
            for j, p in enumerate(names):
                ev = eta_mode[:, j]
                if ctype == "continuous":
                    xv = pd.to_numeric(bdf[col_k], errors="coerce").values.astype(float)
                    valid = np.isfinite(xv) & np.isfinite(ev)
                    nv = int(valid.sum())
                    if nv > 3 and np.std(xv[valid]) > 1e-10 and np.std(ev[valid]) > 1e-10:
                        lr = linregress(xv[valid], ev[valid])
                        r_v = float(lr.rvalue)
                        t_v = float(r_v * np.sqrt((nv - 2) / max(1.0 - r_v ** 2, 1e-12)))
                        re_cov_rows.append({
                            "Random Effect": f"η_{p}",
                            "Covariate": cname,
                            "Test": "Pearson",
                            "Coeff / Stat": f"r={r_v:+.3f} (t={t_v:.2f})",
                            "p-value": float(lr.pvalue),
                            "Cảnh báo": "Không lệch ✓" if lr.pvalue >= 0.05 else "Còn tương quan chưa giải thích!",
                        })
                else:
                    cats = bdf[col_k].fillna("NA").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
                    grps = [ev[(cats == u).values & np.isfinite(ev)] for u in sorted(cats.unique())]
                    grps = [g for g in grps if len(g) >= 2]
                    if len(grps) >= 2:
                        f_stat, p_val = f_oneway(*grps)
                        if np.isfinite(f_stat) and np.isfinite(p_val):
                            re_cov_rows.append({
                                "Random Effect": f"η_{p}",
                                "Covariate": cname,
                                "Test": "ANOVA",
                                "Coeff / Stat": f"F={float(f_stat):.2f}",
                                "p-value": float(p_val),
                                "Cảnh báo": "Không lệch ✓" if p_val >= 0.05 else "Còn khác biệt nhóm!",
                            })

    return {
        "residuals_normality": pd.DataFrame(res_norm_rows),
        "residuals_symmetry": pd.DataFrame(res_sym_rows),
        "re_normality": pd.DataFrame(re_norm_rows),
        "re_correlation": pd.DataFrame(re_corr_rows),
        "re_cov_correlation": pd.DataFrame(re_cov_rows),
    }


def generate_monolix_fixed_mlxtran(fixed_spec, ext_csv_filename="external_data.csv",
                                   export_dir="mlx_external_validation"):
    """
    Xuất tệp dự án Monolix 2024R1 (.mlxtran) với toàn bộ tham số quần thể được khóa `method=FIXED`,
    phương trình covariate liên tục `t{Cov} = log(Cov/Ref_train)` và covariate phân loại
    (nhóm tham chiếu đứng đầu, hệ số 0) đúng theo ma trận Parameter~Covariate của dự án.
    """
    mn = fixed_spec["model_name"]
    names = fixed_spec["names"]
    cov_model = fixed_spec["cov_model"]
    ref_meds = fixed_spec.get("ref_medians", {})
    cat_info = fixed_spec.get("cat_info", {})
    err_mode = fixed_spec.get("error_model", "combined")
    mlx_err = {
        "constant": "constant(a)",
        "proportional": "proportional(b)",
        "combined1": "combined1(a, b)",
        "combined": "combined2(a, b)",
    }.get(err_mode, "combined2(a, b)")
    lib_map = {
        "1-Compartment IV infusion (multi-dose)": "lib:infusion_1cpt_VCl.txt",
        "1-Compartment (IV Infusion)": "lib:infusion_1cpt_VCl.txt",
        "1-Compartment (IV Bolus)": "lib:bolus_1cpt_VCl.txt",
        "2-Compartment (IV Infusion)": "lib:infusion_2cpt_V1ClQV2.txt",
        "2-Compartment (IV Bolus)": "lib:bolus_2cpt_V1ClQV2.txt",
        "1-Compartment (Oral)": "lib:oral1_1cpt_kaVCl.txt",
    }
    lib_file = lib_map.get(mn, "lib:infusion_1cpt_VCl.txt")

    dummy_map = {}  # tên dummy -> (biến cha, mức)
    for parent, ci in cat_info.items():
        for dn, lvl in ci.get("dummies", []):
            dummy_map[dn] = (parent, str(lvl))

    # Phân loại covariate dùng trong mô hình: liên tục (cột cùng tên) / phân loại (cột cha)
    cont_used, cat_used = [], []
    for clist in cov_model.values():
        for nm in clist:
            if nm in dummy_map:
                parent = dummy_map[nm][0]
            else:
                parent = nm
            if parent in cat_info:
                if parent not in cat_used:
                    cat_used.append(parent)
            elif nm not in cont_used:
                cont_used.append(nm)

    header_cols = ["ID", "TIME", "AMT", "TINF", "DV", "EVID"] + cont_used + cat_used
    content_lines = [
        "ID = {use=identifier}",
        "TIME = {use=time}",
        "AMT = {use=amount}",
        "TINF = {use=infusiontime}",
        "DV = {use=observation, name=DV, type=continuous}",
        "EVID = {use=eventidentifier}",
    ]
    for c in cont_used:
        content_lines.append(f"{c} = {{use=covariate, type=continuous}}")
    for c in cat_used:
        content_lines.append(f"{c} = {{use=covariate, type=categorical}}")

    cov_block = ""
    if cont_used or cat_used:
        cov_block = "[COVARIATE]\ninput = {" + ", ".join(cont_used + cat_used) + "}\n\n"
        for c in cat_used:
            lv = list(cat_info[c]["levels"])
            ref = str(cat_info[c]["ref"])
            ordered = [ref] + [l for l in lv if l != ref]
            cov_block += f"{c} = {{type=categorical, categories={{{', '.join(ordered)}}}}}\n"
        eq = [f"t{c} = log({c}/{ref_meds[c]:.6f})" for c in cont_used if c in ref_meds]
        if eq:
            cov_block += "\nEQUATION:\n" + "\n".join(eq) + "\n"

    ind_inputs, ind_defs, param_lines = [], [], []
    for j, p in enumerate(names):
        mlx_p = "Cl" if p == "CL" else p
        b_vec = fixed_spec["beta"][j]
        th_val = float(np.exp(b_vec[0]))
        om_val = float(fixed_spec["omega"][j])
        ind_inputs.extend([f"{mlx_p}_pop", f"omega_{mlx_p}"])
        param_lines.append(f"{mlx_p}_pop = {{value={th_val:.6f}, method=FIXED}}")
        param_lines.append(f"omega_{mlx_p} = {{value={om_val:.6f}, method=FIXED}}")

        cov_terms, coef_terms = [], []
        cat_coefs = {}  # parent -> {level: beta_name}
        for k, nm in enumerate(cov_model.get(p, [])):
            bval = float(b_vec[1 + k])
            if nm in dummy_map:
                parent, lvl = dummy_map[nm]
                bn = f"beta_{mlx_p}_{parent}_{lvl}"
                cat_coefs.setdefault(parent, {})[lvl] = bn
            elif nm in cat_info:  # nhị phân 0/1 (không dummy)
                ref = str(cat_info[nm]["ref"])
                other = [l for l in cat_info[nm]["levels"] if l != ref]
                lvl = other[0] if other else "1"
                bn = f"beta_{mlx_p}_{nm}_{lvl}"
                cat_coefs.setdefault(nm, {})[lvl] = bn
            else:
                tc = f"t{nm}" if nm in ref_meds else nm
                bn = f"beta_{mlx_p}_{tc}"
                cov_terms.append(tc)
                coef_terms.append(bn)
                if tc not in ind_inputs:
                    ind_inputs.append(tc)
            ind_inputs.append(bn)
            param_lines.append(f"{bn} = {{value={bval:.6f}, method=FIXED}}")
        for parent, lv_map in cat_coefs.items():
            ref = str(cat_info[parent]["ref"])
            ordered = [ref] + [l for l in cat_info[parent]["levels"] if l != ref]
            coefs = ["0" if l == ref else lv_map.get(l, "0") for l in ordered]  # K hệ số (nhóm tham chiếu = 0) trong ngoặc nhọn trong
            cov_terms.append(parent)
            coef_terms.append("{" + ", ".join(coefs) + "}")
            if parent not in ind_inputs:
                ind_inputs.append(parent)

        if cov_terms:
            c_str = "{" + ", ".join(cov_terms) + "}" if len(cov_terms) > 1 else cov_terms[0]
            b_str = "{" + ", ".join(coef_terms) + "}" if len(coef_terms) > 1 or coef_terms[0].startswith("{") else coef_terms[0]
            ind_defs.append(f"{mlx_p} = {{distribution=logNormal, typical={mlx_p}_pop, covariate={c_str}, coefficient={b_str}, sd=omega_{mlx_p}}}")
        else:
            ind_defs.append(f"{mlx_p} = {{distribution=logNormal, typical={mlx_p}_pop, sd=omega_{mlx_p}}}")

    ind_cat_decl = []
    for c in cat_used:
        ref = str(cat_info[c]["ref"])
        ordered = [ref] + [l for l in cat_info[c]["levels"] if l != ref]
        if c in ind_inputs:
            ind_cat_decl.append(f"{c} = {{type=categorical, categories={{{', '.join(ordered)}}}}}")

    fa, fb = err_free(err_mode)
    err_inputs = []
    if fa:
        err_inputs.append("a")
        param_lines.append(f"a = {{value={float(fixed_spec['err'][0]):.6f}, method=FIXED}}")
    if fb:
        err_inputs.append("b")
        param_lines.append(f"b = {{value={float(fixed_spec['err'][1]):.6f}, method=FIXED}}")

    return f"""<DATAFILE>

[FILEINFO]
file = '{ext_csv_filename}'
delimiter = comma
header = {{{", ".join(header_cols)}}}

[CONTENT]
{chr(10).join(content_lines)}

<MODEL>

{cov_block}
[INDIVIDUAL]
input = {{{", ".join(ind_inputs)}}}
{chr(10).join(ind_cat_decl)}

DEFINITION:
{chr(10).join(ind_defs)}

[LONGITUDINAL]
input = {{{", ".join(err_inputs)}}}

file = '{lib_file}'

DEFINITION:
DV = {{distribution=normal, prediction=Cc, errorModel={mlx_err}}}

<FIT>
data = DV
model = DV

<PARAMETER>
{chr(10).join(param_lines)}

<MONOLIX>

[TASKS]
populationParameters()
individualParameters(method = {{conditionalMean, conditionalMode}})
conditionalDistributionSampling()
logLikelihood(method = ImportanceSampling)
plotResult(method = {{indfits, obspred, vpc, residualsscatter, residualsdistribution, parameterdistribution, predictiondistribution}})

[SETTINGS]
GLOBAL:
exportpath = '{export_dir}'
"""


def run_external_validation(ext_source, fixed_spec, K_npde=1000, n_vpc=500, n_is=1500,
                            run_mcmc=True, run_seq_bayes=True, seq_mode="sequential",
                            vpc_pi=(10, 50, 90), vpc_pcorr=False, seed=42, tasks=None, progress_cb=None):
    """
    Chạy quy trình Thẩm định Ngoại (External Validation) chuẩn 100% Monolix 2024R1
    trên tập dữ liệu độc lập với toàn bộ tham số quần thể (theta, beta, omega, err)
    và ref_medians được KHÓA CỐ ĐỊNH (`method=FIXED`).
    """
    def _prog(pct, msg):
        if progress_cb is not None:
            try:
                progress_cb(pct, msg)
            except Exception:
                pass

    t_cfg = {
        "ebe": True,
        "cond_dist": bool(run_mcmc),
        "ll": True,
        "diagnostics": True,
        "vpc": True,
        "seq_bayes": bool(run_seq_bayes),
    }
    if tasks is not None:
        t_cfg.update(tasks)

    _prog(0.05, "1/6 — Chuẩn bị dữ liệu ngoại (Zero-Leakage Covariate Alignment)...")
    ext_data, ext_X, warnings_list = prepare_external_data(ext_source, fixed_spec)

    ext_res = {
        "model_name": fixed_spec["model_name"],
        "names": list(fixed_spec["names"]),
        "beta": [b.copy() for b in fixed_spec["beta"]],
        "omega": fixed_spec["omega"].copy(),
        "err": fixed_spec["err"].copy(),
        "error_model": fixed_spec["error_model"],
        "cov_model": {p: list(v) for p, v in fixed_spec["cov_model"].items()},
        "data": ext_data,
        "X": ext_X,
    }

    mean_pop = pop_mean_phi(ext_res)
    om = np.maximum(ext_res["omega"], 1e-6)
    N, P = ext_data["N"], len(ext_res["names"])
    cmode = ext_data.get("cov_mode", "time-varying")
    sub_ids = ext_data["ids"] if "ids" in ext_data else None

    # 1. Task: EBEs (Conditional Mode / MAP)
    _prog(0.15, f"2/6 — Đang tính EBEs / MAP cho {N} bệnh nhân ngoại...")
    if t_cfg["ebe"]:
        phi_hat, eta_hat, laplace_cov, max_grad_norm = compute_ebe_fixed(ext_res, n_starts=2)
    else:
        phi_hat = mean_pop.copy()
        eta_hat = np.zeros((N, P))
        laplace_cov = np.tile(np.diag(om ** 2), (N, 1, 1))
        max_grad_norm = 0.0
    ext_res["phi_hat"] = phi_hat

    # 2. Task: Conditional Distribution Sampling (MCMC Metropolis-Hastings)
    _prog(0.32, "3/6 — Đang lấy mẫu Conditional Distribution (MCMC)...")
    if t_cfg["cond_dist"]:
        mcmc_out = sample_conditional_distribution_fixed(
            ext_res, phi_hat, laplace_cov, n_burn=100, n_draws=200, thin=1, seed=seed
        )
        ext_res["cond_mean"] = mcmc_out["cond_mean"]
        ext_res["cond_sd"] = mcmc_out["cond_sd"]
        ext_res["cond_samples"] = mcmc_out["cond_samples"]
        mcmc_accept_rate = mcmc_out["accept_rate"]
    else:
        ext_res["cond_mean"] = phi_hat.copy()
        ext_res["cond_sd"] = np.sqrt(np.maximum(np.diagonal(laplace_cov, axis1=1, axis2=2), 1e-6))
        ext_res["cond_samples"] = None
        mcmc_accept_rate = np.nan

    eta_mean = ext_res["cond_mean"] - mean_pop

    # 3. Task: Log-Likelihood (Importance Sampling — total OFV + per-subject individualLL)
    _prog(0.50, f"4/6 — Đang tính External Log-Likelihood (Importance Sampling, n_is={n_is})...")
    if t_cfg["ll"]:
        ll_ext, mc_se_ext, indiv_m2ll, indiv_mc_se = loglik_is(
            ext_res, n_is=n_is, seed=seed + 2, return_individual=True
        )
        m2ll_tot = float(-2.0 * ll_ext)
        ic_ext = {
            "ll": float(ll_ext),
            "m2ll": m2ll_tot,
            "ofv": m2ll_tot,
            "aic": m2ll_tot,       # 0 estimated parameters (all FIXED) -> Monolix AIC=BIC=BICc=OFV
            "bic": m2ll_tot,
            "bicc": m2ll_tot,
            "mc_se": float(mc_se_ext),
            "m2ll_per_obs": float(m2ll_tot / max(ext_data["nobs"], 1)),
        }
        indiv_ll_df = pd.DataFrame({
            "ID": ext_data["ids"],
            "n_obs": ext_data["mask"].sum(axis=1).astype(int),
            "-2LL_i (IS)": np.round(indiv_m2ll, 4),
            "MC_SE_i": np.round(indiv_mc_se, 4),
            "-2LL / obs": np.round(indiv_m2ll / np.maximum(ext_data["mask"].sum(axis=1), 1), 4),
        })
    else:
        indiv_m2ll = np.full(N, np.nan)
        ic_ext = {"ll": np.nan, "m2ll": np.nan, "ofv": np.nan, "aic": np.nan, "bic": np.nan, "bicc": np.nan, "mc_se": np.nan, "m2ll_per_obs": np.nan}
        indiv_ll_df = pd.DataFrame()

    # 4. Task: Predictions & Diagnostics (PRED, PRED_medianCOV, IPRED mode & mean, IWRES mode & mean, PWRES, NPDE)
    _prog(0.66, f"5/6 — Đang tính GOF, NPDE (K={K_npde}) và bộ kiểm định Monolix Tests/...")
    diag = compute_diagnostics(ext_res, phi_hat, K=K_npde if t_cfg["diagnostics"] else 50, seed=seed + 1)
    tt = diag["table"]

    # Add Monolix-parity columns: popPred_medianCOV, indivPred_mean, indWRes_mean
    mask = ext_data["mask"]
    phi_median_cov = np.tile(np.array([float(b[0]) for b in ext_res["beta"]]), (N, 1))
    pred_med_cov = predict(
        ext_res["model_name"], ext_data["t"], ext_data["dose"], phi_median_cov,
        data=ext_data, beta=ext_res["beta"], cov_model=ext_res["cov_model"],
        cov_mode="baseline", subject_ids=sub_ids,
    )
    ipred_mean = predict(
        ext_res["model_name"], ext_data["t"], ext_data["dose"], ext_res["cond_mean"],
        data=ext_data, beta=ext_res["beta"], cov_model=ext_res["cov_model"],
        cov_mode=cmode, subject_ids=sub_ids,
    )
    iwres_mean = (ext_data["y"] - ipred_mean) / resid_sd(ipred_mean, ext_res["err"], error_model=ext_res["error_model"])
    tt["PRED_medianCOV"] = pred_med_cov[mask]
    tt["IPRED_mean"] = ipred_mean[mask]
    tt["IWRES_mean"] = iwres_mean[mask]

    npde_tests = compute_npde_tests(tt["NPDE"].values)
    monolix_tests = compute_external_monolix_tests(
        ext_res, diag, eta_mode=eta_hat, eta_mean=eta_mean if t_cfg["cond_dist"] else None,
        cond_samples=ext_res.get("cond_samples"),
    )

    # Monolix 3-type SD-based Shrinkage (exact match to IndividualParameters/shrinkage.txt: 1 - SD(eta)/omega)
    shrink_rows = []
    cond_s = ext_res.get("cond_samples")
    for j, p in enumerate(ext_res["names"]):
        om_j = float(om[j])
        sh_mode = float((1.0 - np.std(eta_hat[:, j], ddof=1 if N > 1 else 0) / om_j) * 100.0) if N > 1 else np.nan
        sh_mean = float((1.0 - np.std(eta_mean[:, j], ddof=1 if N > 1 else 0) / om_j) * 100.0) if (t_cfg["cond_dist"] and N > 1) else np.nan
        if cond_s is not None and N > 1:
            eta_draws = cond_s[:, :, j] - mean_pop[None, :, j]
            sd_cd = float(np.mean(np.std(eta_draws, axis=1, ddof=1)))
            sh_cd = float((1.0 - sd_cd / om_j) * 100.0)
        else:
            sh_cd = np.nan
        shrink_rows.append({
            "Parameter": p,
            "Shrinkage Mode (%)": round(sh_mode, 2) if np.isfinite(sh_mode) else np.nan,
            "Shrinkage Mean (%)": round(sh_mean, 2) if np.isfinite(sh_mean) else np.nan,
            "Shrinkage Cond. Dist (%)": round(sh_cd, 2) if np.isfinite(sh_cd) else np.nan,
        })
    shrinkage_table = pd.DataFrame(shrink_rows)

    # 5. Prediction Metrics (Sheiner & Beal 1981): PRED, IPRED (mode), IPRED (mean), BPRED (Sequential TDM)
    metrics_pred = compute_prediction_metrics(tt["DV"].values, tt["PRED"].values, n_boot=1000, seed=seed + 3)
    metrics_ipred = compute_prediction_metrics(tt["DV"].values, tt["IPRED"].values, n_boot=1000, seed=seed + 4)
    metrics_ipred_mean = compute_prediction_metrics(tt["DV"].values, tt["IPRED_mean"].values, n_boot=1000, seed=seed + 8)

    if t_cfg["seq_bayes"]:
        _prog(0.80, "6/6 — Đang chạy Sequential Bayesian TDM Forecasting & External VPC...")
        seq_df = compute_sequential_bayesian_forecast(ext_res, mode=seq_mode)
        metrics_bpred = (
            compute_prediction_metrics(seq_df["DV"].values, seq_df["BPRED"].values, n_boot=1000, seed=seed + 5)
            if len(seq_df) > 0 else compute_prediction_metrics([], [])
        )
        metrics_pred_on_seq = (
            compute_prediction_metrics(seq_df["DV"].values, seq_df["PRED"].values, n_boot=1000, seed=seed + 6)
            if len(seq_df) > 0 else compute_prediction_metrics([], [])
        )
    else:
        seq_df = pd.DataFrame()
        metrics_bpred = compute_prediction_metrics([], [])
        metrics_pred_on_seq = compute_prediction_metrics([], [])

    # 6. Task: External VPC / pcVPC
    if t_cfg["vpc"]:
        vpc_df = run_vpc(ext_res, n_rep=n_vpc, n_bins=min(10, max(3, ext_data["nobs"] // 15)),
                         pcorr=vpc_pcorr, pi=vpc_pi, ci=90, seed=seed + 7)
        vpc_summary = _compute_vpc_summary(vpc_df, tt, pi=vpc_pi)
    else:
        vpc_df = pd.DataFrame()
        vpc_summary = _compute_vpc_summary(None, tt, pi=vpc_pi)

    # 7. Individual Parameters Table (matching Monolix estimatedIndividualParameters.txt)
    ebe_rows = []
    for i, sid in enumerate(ext_data["ids"]):
        row_d = {"ID": sid, "n_obs": int(ext_data["mask"][i].sum())}
        for j, p in enumerate(ext_res["names"]):
            row_d[f"{p}_pop"] = round(float(np.exp(mean_pop[i, j])), 4)
            row_d[f"{p}_ebe"] = round(float(np.exp(phi_hat[i, j])), 4)
            if t_cfg["cond_dist"]:
                # Exact log-normal mean & SD from MCMC draws
                p_draws = np.exp(ext_res["cond_samples"][:, i, j])
                row_d[f"{p}_mean"] = round(float(np.mean(p_draws)), 4)
                row_d[f"{p}_sd"] = round(float(np.std(p_draws, ddof=1)), 4)
            else:
                row_d[f"{p}_mean"] = row_d[f"{p}_ebe"]
                row_d[f"{p}_sd"] = round(float(np.exp(phi_hat[i, j]) * ext_res["cond_sd"][i, j]), 4)
            row_d[f"eta_{p}"] = round(float(eta_hat[i, j]), 4)
            row_d[f"eta_{p}_mean"] = round(float(eta_mean[i, j]), 4)
        if np.isfinite(indiv_m2ll[i]):
            row_d["-2LL_i"] = round(float(indiv_m2ll[i]), 3)
        ebe_rows.append(row_d)
    ebe_table = pd.DataFrame(ebe_rows)

    mlxtran_fixed = generate_monolix_fixed_mlxtran(fixed_spec)
    _prog(1.0, "Hoàn tất kịch bản Thẩm định Ngoại chuẩn Monolix!")

    return {
        "fixed_spec": fixed_spec,
        "ext_res": ext_res,
        "tasks_executed": t_cfg,
        "diag": diag,
        "npde_tests": npde_tests,
        "monolix_tests": monolix_tests,
        "shrinkage_table": shrinkage_table,
        "individual_ll": indiv_ll_df,
        "metrics_pred": metrics_pred,
        "metrics_bpred": metrics_bpred,
        "metrics_pred_on_seq": metrics_pred_on_seq,
        "metrics_ipred": metrics_ipred,
        "metrics_ipred_mean": metrics_ipred_mean,
        "seq_table": seq_df,
        "seq_mode": seq_mode,
        "vpc": vpc_df,
        "vpc_pi": vpc_pi,
        "vpc_pcorr": vpc_pcorr,
        "vpc_summary": vpc_summary,
        "ic_ext": ic_ext,
        "ebe_table": ebe_table,
        "mlxtran_fixed": mlxtran_fixed,
        "max_grad_norm": float(max_grad_norm),
        "mcmc_accept_rate": float(mcmc_accept_rate) if np.isfinite(mcmc_accept_rate) else np.nan,
        "warnings": warnings_list,
    }
