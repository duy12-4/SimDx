"""
ext_project.py - Mô hình "dự án thẩm định ngoại" (giống một project Monolix mới với method=FIXED).

Thuần Python (không phụ thuộc Streamlit) để kiểm thử độc lập. Cấu trúc `proj`:
    data        : dict từ data_io.load_dataset / subset_dataset_by_ids (tập ngoại)
    data_name   : tên hiển thị
    col_roles   : {cột: 'continuous' | 'categorical' | 'ignore'}      (Bước 2)
    model_name  : tên mô hình cấu trúc trong pk.MODELS                  (Bước 3)
    cov_defs    : {cov: {'type':'continuous','ref':float,'ref_train':float|None}
                       | {'type':'categorical','ref_level':str,'levels':[str]}}   (Bước 4)
    cov_mode    : 'baseline' | 'time-varying'                           (Bước 4)
    matrix      : set các chuỗi 'PARAM~COV'                              (Bước 5)
    beta        : {'PARAM~tên_cột_hoặc_dummy': float}                    (Bước 5)
    theta, omega: {param: float}; err: (a, b); error_model; tinf        (Bước 6)
"""
import numpy as np
import pandas as pd

import pk_core as pk

STEP_LABELS = [
    "1. Data",
    "2. Column roles",
    "3. Structural model",
    "4. Covariates",
    "5. Individual model",
    "6. Population (FIXED)",
    "7. Scenario & Run",
]


# ───────────────────────── Tiện ích dữ liệu ─────────────────────────
def cov_column(data, c):
    """Tên cột covariate thực tế trong baseline_cov (c hoặc c_base)."""
    bdf = data["baseline_cov"]
    if c in bdf.columns:
        return c
    if f"{c}_base" in bdf.columns:
        return f"{c}_base"
    return None


def data_cov_types(data):
    return dict(data.get("cov_types", data.get("detected_covariates", {})))


def apply_col_roles(data, roles):
    """Áp vai trò cột do người dùng khai báo lên tập dữ liệu (bản sao nông)."""
    d = dict(data)
    d["cov_types"] = dict(roles)
    d["detected_covariates"] = dict(roles)
    return d


def categorical_levels(data, c):
    col = cov_column(data, c)
    if col is None:
        return []
    s = data["baseline_cov"][col].fillna("NA").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return sorted(s.unique().tolist())


def continuous_median(data, c):
    col = cov_column(data, c)
    if col is None:
        return np.nan
    v = pd.to_numeric(data["baseline_cov"][col], errors="coerce").values.astype(float)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if len(v) else np.nan


def is_binary_levels(levels):
    return set(levels) <= {"0", "1"}


def cov_names_for(proj, c):
    """Danh sách tên biến thiết kế của covariate c (liên tục / nhị phân: [c]; nhiều mức: dummy)."""
    d = proj["cov_defs"][c]
    if d["type"] == "continuous":
        return [c]
    levels = d.get("levels", [])
    if is_binary_levels(levels):
        return [c]
    return [f"{c}_{l}" for l in levels if l != d.get("ref_level")]


# ───────────────────────── Khởi tạo project ─────────────────────────
def default_cov_defs(data, train_refs=None, cat_info=None):
    """Tạo cov_defs mặc định từ tập dữ liệu; ưu tiên Ref / nhóm tham chiếu của tập huấn luyện."""
    train_refs = train_refs or {}
    cat_info = cat_info or {}
    out = {}
    for c, t in data_cov_types(data).items():
        if t == "ignore" or cov_column(data, c) is None:
            continue
        if t == "continuous":
            med = continuous_median(data, c)
            ref_tr = train_refs.get(c)
            out[c] = {
                "type": "continuous",
                "ref": float(ref_tr) if ref_tr else (float(med) if np.isfinite(med) else 1.0),
                "ref_train": float(ref_tr) if ref_tr else None,
            }
        else:
            ci = cat_info.get(c)
            levels = list(ci["levels"]) if ci else categorical_levels(data, c)
            ref_level = str(ci["ref"]) if ci else ("0" if "0" in levels else (levels[0] if levels else "0"))
            out[c] = {"type": "categorical", "levels": levels, "ref_level": ref_level}
    return out


def project_from_fit(res, data=None):
    """Tự điền project từ mô hình đã khớp (có thể sửa ở từng bước)."""
    d = res["data"]
    names = list(res["names"])
    cat_info = d.get("cat_info", {})
    dummy_parent = {dn: pc for pc, ci in cat_info.items() for dn, _ in ci.get("dummies", [])}
    matrix, beta = set(), {}
    for j, p in enumerate(names):
        for k, nm in enumerate(res["cov_model"].get(p, [])):
            parent = dummy_parent.get(nm, nm)
            matrix.add(f"{p}~{parent}")
            beta[f"{p}~{nm}"] = float(res["beta"][j][1 + k])
    refs = {k: float(v) for k, v in d.get("ref_medians", {}).items()}
    proj = {
        "origin": "fitted",
        "origin_label": f"{res['model_name']} ({res.get('error_model', 'combined')})",
        "model_name": res["model_name"],
        "train_model_name": res["model_name"],
        "matrix": matrix,
        "beta": beta,
        "theta": {p: float(np.exp(res["beta"][j][0])) for j, p in enumerate(names)},
        "omega": {p: float(res["omega"][j]) for j, p in enumerate(names)},
        "err": (float(res["err"][0]), float(res["err"][1])),
        "error_model": res.get("error_model", "combined"),
        "cov_mode": d.get("cov_mode", "time-varying"),
        "tinf": float(d.get("tinf", 1.0)),
        "train_refs": refs,
        "train_cat_info": cat_info,
        "train_cov_types": dict(d.get("cov_types", {})),
        "regressors": [dict(r) for r in d.get("regressors", [])],
    }
    if data is not None:
        proj["cov_defs"] = default_cov_defs(data, refs, cat_info)
    proj["orig_matrix"] = set(matrix)
    return proj


def blank_project(model_name):
    pm = pk.MODELS[model_name]
    names = pm["params"]
    defaults = pm.get("defaults", [])
    theta = {p: float(defaults[i]) if i < len(defaults) else 1.0 for i, p in enumerate(names)}
    return {
        "origin": "manual",
        "origin_label": "Manual / Literature",
        "model_name": model_name,
        "train_model_name": None,
        "matrix": set(),
        "beta": {},
        "theta": theta,
        "omega": {p: 0.3 for p in names},
        "err": (0.5, 0.15),
        "error_model": "combined",
        "cov_mode": "baseline",
        "tinf": 1.0,
        "train_refs": {},
        "train_cat_info": {},
        "train_cov_types": {},
        "regressors": [],
    }


def sync_model_params(proj, model_name):
    """Đổi mô hình cấu trúc: giữ tham số cùng tên, tham số mới lấy mặc định thư viện; bỏ ô ma trận không còn hợp lệ."""
    pm = pk.MODELS[model_name]
    names = pm["params"]
    defaults = pm.get("defaults", [])
    proj["model_name"] = model_name
    proj["theta"] = {p: proj["theta"].get(p, float(defaults[i]) if i < len(defaults) else 1.0) for i, p in enumerate(names)}
    proj["omega"] = {p: proj["omega"].get(p, 0.3) for p in names}
    proj["matrix"] = {m for m in proj["matrix"] if m.split("~")[0] in names}
    proj["beta"] = {k: v for k, v in proj["beta"].items() if k.split("~")[0] in names}


# ───────────────────────── Dựng đặc tả mô hình FIXED ─────────────────────────
def build_spec(proj):
    """proj -> fixed_spec (đầu vào của pk.run_external_validation)."""
    names = pk.MODELS[proj["model_name"]]["params"]
    cov_model = {p: [] for p in names}
    beta_cov, ref_meds, cov_types, cat_info = {}, {}, {}, {}
    for key in sorted(proj["matrix"]):
        p, c = key.split("~", 1)
        if p not in names or c not in proj["cov_defs"]:
            continue
        d = proj["cov_defs"][c]
        for nm in cov_names_for(proj, c):
            cov_model[p].append(nm)
            beta_cov[(p, nm)] = float(proj["beta"].get(f"{p}~{nm}", 0.0))
        if d["type"] == "continuous":
            ref_meds[c] = float(d["ref"])
            cov_types[c] = "continuous"
        else:
            cov_types[c] = "categorical"
            lv, rl = d["levels"], d["ref_level"]
            binary = is_binary_levels(lv)
            cat_info[c] = {
                "ref": "0" if binary else rl,
                "levels": list(lv),
                "dummies": [] if binary else [(f"{c}_{l}", l) for l in lv if l != rl],
            }
    spec = pk.build_manual_model_spec(
        model_name=proj["model_name"],
        theta=proj["theta"],
        omega=proj["omega"],
        err=proj["err"],
        error_model=proj["error_model"],
        cov_model=cov_model,
        beta_cov=beta_cov,
        ref_medians=ref_meds,
        cat_info=cat_info,
        cov_types=cov_types,
        cov_mode=proj["cov_mode"],
        tinf=proj["tinf"],
        label=proj.get("origin_label", "External project"),
        regressors=[dict(r) for r in proj.get("regressors", [])],
    )
    return spec


# ───────────────────────── Kiểm tra từng bước (gate) ─────────────────────────
def step_issues(proj, step):
    """Trả (errors, warnings) của một bước. errors rỗng => bước đạt (cho phép sang bước kế)."""
    errs, warns = [], []
    data = proj.get("data")

    if step == 1:
        if data is None:
            errs.append("Chưa có tập dữ liệu ngoại.")
        elif data["nobs"] < 1:
            errs.append("Tập dữ liệu không có quan sát DV nào.")
        elif data["N"] < 2:
            warns.append("Chỉ có 1 bệnh nhân: kiểm định Shrinkage/Tests thống kê sẽ không tính được.")

    elif step == 2:
        if data is None:
            errs.append("Cần hoàn tất Bước 1.")
        else:
            roles = proj.get("col_roles", {})
            for key in proj["matrix"]:
                c = key.split("~", 1)[1]
                if roles.get(c, "ignore") == "ignore":
                    errs.append(f"Covariate '{c}' đang dùng trong ma trận (Bước 5) nhưng bị đặt vai trò 'ignore'.")
                elif cov_column(data, c) is None:
                    errs.append(f"Tập ngoại thiếu cột covariate '{c}' mà mô hình đang dùng.")
            extra = [c for c, t in roles.items() if t != "ignore" and c not in {k.split('~', 1)[1] for k in proj["matrix"]}]
            if extra:
                warns.append("Covariate chỉ dùng để kiểm định η~covariate (không nằm trong mô hình): " + ", ".join(extra))

    elif step == 3:
        if proj.get("model_name") not in pk.MODELS:
            errs.append("Chưa chọn mô hình cấu trúc hợp lệ.")
        elif proj.get("train_model_name") and proj["model_name"] != proj["train_model_name"]:
            warns.append(
                f"Mô hình cấu trúc khác mô hình gốc ({proj['train_model_name']}). "
                "Kết quả không còn là thẩm định ngoại của mô hình gốc mà là mô hình mới với tham số FIXED."
            )

    elif step == 4:
        for c, d in proj.get("cov_defs", {}).items():
            if d["type"] == "continuous":
                if not (d["ref"] > 0):
                    errs.append(f"Ref của '{c}' phải > 0.")
                elif d.get("ref_train") and abs(d["ref"] - d["ref_train"]) > 1e-9:
                    warns.append(f"Ref '{c}' = {d['ref']:.4g} khác Ref tập huấn luyện ({d['ref_train']:.4g}): θ sẽ bị dịch chuyển ngầm.")
                elif not d.get("ref_train") and any(k.endswith(f"~{c}") for k in proj["matrix"]):
                    warns.append(f"Không có Ref tập huấn luyện cho '{c}': hãy nhập đúng Ref của mô hình gốc để tránh sai lệch.")
            else:
                if d["ref_level"] not in d["levels"]:
                    errs.append(f"Nhóm tham chiếu của '{c}' không nằm trong các mức {d['levels']}.")

    elif step == 5:
        if data is not None:
            for key in proj["matrix"]:
                p, c = key.split("~", 1)
                if cov_column(data, c) is None:
                    errs.append(f"Tập ngoại thiếu cột '{c}' cho {key}.")
                elif c not in proj.get("cov_defs", {}):
                    errs.append(f"Covariate '{c}' chưa được định nghĩa ở Bước 4 (có thể đang bị 'ignore').")
        if proj.get("origin") == "fitted" and proj.get("orig_matrix") is not None and proj["orig_matrix"] != proj["matrix"]:
            warns.append("Ma trận parameter~covariate khác mô hình gốc: đây là mô hình mới với tham số FIXED.")

    elif step == 6:
        names = pk.MODELS[proj["model_name"]]["params"]
        for p in names:
            if not proj["theta"].get(p, 0) > 0:
                errs.append(f"θ_{p} phải > 0.")
            if not proj["omega"].get(p, 0) > 0:
                errs.append(f"ω_{p} phải > 0.")
        a, b = proj["err"]
        fa, fb = pk.err_free(proj["error_model"])
        if (fa and a <= 0) or (fb and b <= 0):
            errs.append("Tham số sai số dư dùng bởi mô hình sai số phải > 0.")

    return errs, warns


def reachable_step(proj):
    """Bước lớn nhất được mở = bước đầu tiên chưa đạt (hoặc 7 nếu 1–6 đều đạt)."""
    for s in range(1, 7):
        errs, _ = step_issues(proj, s)
        if errs:
            return s
    return 7


# ───────────────────────── Xuất dữ liệu cho Monolix ─────────────────────────
def export_monolix_csv(data, spec):
    """
    CSV dạng Monolix (ID,TIME,AMT,TINF,DV,EVID + covariate nền theo từng BN) khớp với
    `pk.generate_monolix_fixed_mlxtran(spec)`. Covariate xuất ở dạng baseline (use=covariate).
    """
    cat_info = spec.get("cat_info", {})
    cont_cols, cat_cols = [], []
    for clist in spec["cov_model"].values():
        for nm in clist:
            parent = next((pc for pc, ci in cat_info.items() if any(nm == dn for dn, _ in ci.get("dummies", []))), nm)
            if parent in cat_info:
                if parent not in cat_cols:
                    cat_cols.append(parent)
            elif parent not in cont_cols:
                cont_cols.append(parent)
    cols = cont_cols + cat_cols
    bdf = data["baseline_cov"].set_index("ID")
    tinf_map = {}
    for sid, dl in data["sub_doses"].items():
        for t, amt, ti in dl:
            tinf_map[(int(sid), round(float(t), 4))] = float(ti)
    rows = []
    for _, r in data["clean_df"].iterrows():
        sid = int(r["ID"])
        t = round(float(r["Time"]), 4)
        is_dose = pd.notna(r["Amount"]) and float(r["Amount"]) > 0
        is_obs = pd.notna(r["DV"])
        row = {
            "ID": sid,
            "TIME": t,
            "AMT": round(float(r["Amount"]), 6) if is_dose else ".",
            "TINF": tinf_map.get((sid, t), float(data.get("tinf", 1.0))) if is_dose else ".",
            "DV": round(float(r["DV"]), 6) if is_obs else ".",
            "EVID": 1 if is_dose else 0,
        }
        for c in cols:
            col = cov_column(data, c)
            v = bdf.loc[sid, col] if (col is not None and sid in bdf.index) else np.nan
            if c in cat_info:
                v = str(v).replace(".0", "") if pd.notna(v) else "NA"
            else:
                v = round(float(v), 6) if pd.notna(v) else "."
            row[c] = v
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(by=["ID", "TIME", "EVID"], ascending=[True, True, False])
    return df
