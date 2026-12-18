"""
ext_wizard.py - Giao diện Wizard 7 bước cho Thẩm định Ngoại (External Validation)
theo đúng trình tự tạo dự án trong Monolix 2024R1:
  1. Data -> 2. Column roles -> 3. Structural model -> 4. Covariates
  -> 5. Individual model (Parameter~Covariate matrix + β)
  -> 6. Population parameters (FIXED) + Error model
  -> 7. Scenario & Run -> Results / Tests / Plots / Export (.mlxtran FIXED)
"""
import os
import tempfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

import data_io
import pk_core as pk
import ext_project as ep
from monolix_library import MONOLIX_LIBRARY


def _section_header(text):
    st.markdown(f'<div class="section-header">{text}</div>', unsafe_allow_html=True)


def _ext_pe_boxplot(ev):
    fig = go.Figure()
    series = [("A Priori (popPred)", ev["metrics_pred"]["pe"], "#d84315")]
    if ev["metrics_bpred"]["n"] > 0:
        series.append(("Sequential Bayesian (BPRED)", ev["metrics_bpred"]["pe"], "#1565c0"))
    series.append(("Conditional Mode (IPRED)", ev["metrics_ipred"]["pe"], "#2e7d32"))
    for label, vals, color in series:
        if len(vals) > 0:
            fig.add_trace(go.Box(y=vals, name=label, marker_color=color, boxmean=True, boxpoints="outliers"))
    fig.add_hrect(y0=-20.0, y1=20.0, fillcolor="rgba(46, 125, 50, 0.12)", line_width=0,
                  annotation_text="±20% (F20)", annotation_position="top right")
    fig.add_hrect(y0=-30.0, y1=30.0, fillcolor="rgba(255, 167, 38, 0.08)", line_width=0)
    fig.add_hline(y=0.0, line_dash="dash", line_color="#374151", line_width=1.2)
    fig.update_layout(
        title="Phân bố Sai số Dự đoán Tương đối PE (%) trên Tập Ngoại (Sheiner & Beal)",
        yaxis_title="Prediction Error PE (%)", height=390, template="plotly_white", showlegend=False,
    )
    return fig


def _ext_npde_hist_figure(npde_vals):
    vals = np.asarray(npde_vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    fig = go.Figure()
    if len(vals) > 0:
        fig.add_trace(go.Histogram(
            x=vals, histnorm="probability density", nbinsx=min(25, max(8, len(vals) // 8)),
            name="External NPDE", marker_color="#1565c0", opacity=0.65,
        ))
        x_grid = np.linspace(min(-3.5, float(vals.min()) - 0.5), max(3.5, float(vals.max()) + 0.5), 200)
        fig.add_trace(go.Scatter(
            x=x_grid, y=norm.pdf(x_grid, 0.0, 1.0), mode="lines",
            line=dict(color="#c62828", width=2.5), name="Chuẩn tắc N(0, 1)",
        ))
    fig.update_layout(
        title="Phân phối External NPDE so với Chuẩn tắc N(0, 1)",
        xaxis_title="NPDE", yaxis_title="Mật độ xác suất (Density)",
        height=360, template="plotly_white",
    )
    return fig


def _init_project_state(res, clinical_data):
    """Khởi tạo `ext_project` nếu chưa có trong session_state."""
    if "ext_project" not in st.session_state or st.session_state["ext_project"] is None:
        if res is not None:
            proj = ep.project_from_fit(res)
        else:
            default_m = "1-Compartment IV infusion (multi-dose)" if "1-Compartment IV infusion (multi-dose)" in pk.MODELS else list(pk.MODELS.keys())[0]
            proj = ep.blank_project(default_m)
        proj["data"] = None
        proj["data_name"] = ""
        proj["col_roles"] = {}
        proj.setdefault("cov_defs", {})
        st.session_state["ext_project"] = proj
    if "ext_wizard_step" not in st.session_state:
        st.session_state["ext_wizard_step"] = 1
    return st.session_state["ext_project"]


def _attach_data_to_project(proj, ext_data, data_name):
    """Gắn tập dữ liệu ngoại vào project và đồng bộ col_roles + cov_defs (giữ nguyên Ref tập train)."""
    proj["data"] = ext_data
    proj["data_name"] = data_name
    detected = ep.data_cov_types(ext_data)
    # Ưu tiên kiểu biến đã biết từ tập train nếu cột tồn tại trong tập ngoại
    train_ct = proj.get("train_cov_types", {})
    roles = {}
    for c, ct in detected.items():
        roles[c] = train_ct.get(c, ct)
    proj["col_roles"] = roles
    proj["data"] = ep.apply_col_roles(ext_data, roles)
    proj["cov_defs"] = ep.default_cov_defs(
        proj["data"],
        train_refs=proj.get("train_refs", {}),
        cat_info=proj.get("train_cat_info", {}),
    )
    st.session_state["ext_val_data"] = proj["data"]
    st.session_state["ext_val_data_name"] = data_name


def _render_step_bar(proj, cur_step):
    """Thanh tiến trình 7 bước kiểu Monolix Project Workflow (cho phép bấm nhảy tới bước đã mở)."""
    max_reach = ep.reachable_step(proj)
    cols = st.columns(len(ep.STEP_LABELS))
    for i, lbl in enumerate(ep.STEP_LABELS, start=1):
        errs, warns = ep.step_issues(proj, i)
        if i == cur_step:
            icon = "●"
            btn_type = "primary"
        elif i < cur_step and not errs:
            icon = "✓"
            btn_type = "secondary"
        elif i <= max_reach:
            icon = "⚠" if warns else "○"
            btn_type = "secondary"
        else:
            icon = "🔒"
            btn_type = "secondary"
        if cols[i - 1].button(
            f"{icon} {lbl}",
            key=f"ext_wiz_nav_{i}",
            type=btn_type,
            disabled=(i > max_reach and i != cur_step),
            use_container_width=True,
        ):
            st.session_state["ext_wizard_step"] = i
            st.rerun()


def _render_step_issues(proj, step):
    errs, warns = ep.step_issues(proj, step)
    for e in errs:
        st.error(e)
    for w in warns:
        st.warning(w)
    return errs


# ───────────────────────── BƯỚC 1: DATA ─────────────────────────
def _render_step1_data(proj, res, clinical_data):
    _section_header("Bước 1 / 7 — DATA: Nhập & Kiểm tra Tập Dữ liệu Ngoại (External Cohort)")
    st.caption(
        "Trong Monolix, thẩm định ngoại bắt đầu như một dự án mới: nạp tập dữ liệu độc lập, "
        "kiểm tra tính toàn vẹn (ID, Time, Amount, DV) và khảo sát sơ bộ đường cong nồng độ–thời gian."
    )

    # Tùy chọn nguồn khởi tạo tham số cho dự án thẩm định ngoại
    saved_models = st.session_state.get("saved_models_res", {}) or {}
    c_src1, c_src2 = st.columns([2.2, 1.2])
    preset_opts = ["Giữ cấu hình dự án hiện tại"]
    if res is not None:
        preset_opts.append("Tự điền từ mô hình vừa khớp ở Tab 2 (có thể sửa từng bước)")
    for k_sv in saved_models:
        preset_opts.append(f"Tự điền từ mô hình đã lưu: {k_sv}")
    preset_opts.append("Tạo dự án trắng (Nhập tay mô hình Y văn)")
    sel_preset = c_src1.selectbox("Khởi tạo khung mô hình (Preset cho Bước 3–6):", preset_opts, key="ext_wiz_preset_sel")
    if c_src2.button("Áp dụng Preset", key="btn_ext_apply_preset", use_container_width=True):
        cur_data, cur_name = proj.get("data"), proj.get("data_name", "")
        if sel_preset.startswith("Tự điền từ mô hình vừa khớp") and res is not None:
            new_p = ep.project_from_fit(res)
        elif sel_preset.startswith("Tự điền từ mô hình đã lưu: "):
            k_sv = sel_preset.replace("Tự điền từ mô hình đã lưu: ", "", 1)
            new_p = ep.project_from_fit(saved_models[k_sv])
            new_p["origin_label"] = str(k_sv)
        elif sel_preset.startswith("Tạo dự án trắng"):
            def_m = "1-Compartment IV infusion (multi-dose)" if "1-Compartment IV infusion (multi-dose)" in pk.MODELS else list(pk.MODELS.keys())[0]
            new_p = ep.blank_project(def_m)
        else:
            new_p = proj
        if new_p is not proj:
            new_p["data"] = None
            new_p["data_name"] = ""
            new_p["col_roles"] = {}
            new_p.setdefault("cov_defs", {})
            if cur_data is not None:
                _attach_data_to_project(new_p, cur_data, cur_name)
            st.session_state["ext_project"] = new_p
            st.success(f"Đã nạp khung mô hình: {new_p['origin_label']}")
            st.rerun()

    st.markdown("---")
    data_src_mode = st.radio(
        "Nguồn tập dữ liệu ngoại:",
        [
            "Tải file tập dữ liệu ngoại độc lập (.xlsx / .csv)",
            "Trích tập Hold-out từ dữ liệu đang nạp ở Tab 1 (chia theo ID bệnh nhân)",
        ],
        horizontal=True,
        key="ext_data_src_mode",
    )

    if data_src_mode.startswith("Tải file"):
        c_u1, c_u2 = st.columns([3, 1])
        up_ext = c_u1.file_uploader(
            "Tải lên file dữ liệu ngoại (cột bắt buộc: ID, Time, Amount, DV + các cột Covariates)",
            type=["xlsx", "xls", "csv"],
            key="ext_file_uploader",
        )
        ext_tinf = c_u2.number_input(
            "tinf mặc định (giờ)", min_value=0.01, value=float(proj.get("tinf", 1.0)), step=0.25, key="ext_upload_tinf"
        )
        if up_ext is not None:
            file_sig = f"{up_ext.name}_{len(up_ext.getvalue())}_{ext_tinf}"
            if st.session_state.get("ext_last_upload_sig") != file_sig:
                suffix = os.path.splitext(up_ext.name)[1].lower()
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(up_ext.getvalue())
                        tmp_path = tmp.name
                    loaded = data_io.load_dataset(
                        tmp_path, tinf=float(ext_tinf), enforce_g4=False, flag_default_outliers=False
                    )
                    proj["tinf"] = float(ext_tinf)
                    _attach_data_to_project(proj, loaded, up_ext.name)
                    st.session_state["ext_last_upload_sig"] = file_sig
                    st.success(f"Đã nạp thành công tập ngoại `{up_ext.name}` ({loaded['N']} BN, {loaded['nobs']} mẫu).")
                except Exception as e:
                    st.error(f"Lỗi khi đọc tập dữ liệu ngoại: {e}")
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass
    else:
        if clinical_data is None:
            st.warning("Chưa có dữ liệu lâm sàng nào ở Tab 1. Hãy nạp dữ liệu ở Tab 1 hoặc tải file tập ngoại độc lập ở trên.")
        else:
            st.info(
                "Lưu ý phương pháp luận: Nếu trích từ chính dataset đã khớp ở Tab 2 thì kết quả là kiểm tra nhanh (internal hold-out). "
                "Để thẩm định ngoại khách quan 100%, hãy dùng file độc lập hoặc đánh giá một mô hình y văn."
            )
            c_h1, c_h2, c_h3 = st.columns(3)
            holdout_pct = c_h1.slider("Tỷ lệ bệnh nhân tập ngoại (%)", 10, 50, 25, 5, key="ext_holdout_pct")
            holdout_method = c_h2.selectbox("Cách chọn ID", ["Nhóm ID cuối (Temporal)", "Ngẫu nhiên theo seed"], key="ext_holdout_method")
            holdout_seed = c_h3.number_input("Seed", min_value=1, value=42, step=1, key="ext_holdout_seed")
            if st.button("Tạo tập ngoại Hold-out", key="btn_make_holdout", type="secondary"):
                all_ids = np.asarray(clinical_data["ids"])
                n_ext = max(2, int(round(len(all_ids) * holdout_pct / 100.0)))
                if holdout_method.startswith("Nhóm"):
                    chosen_ids = all_ids[-n_ext:]
                else:
                    chosen_ids = np.sort(np.random.default_rng(int(holdout_seed)).choice(all_ids, size=n_ext, replace=False))
                sub = data_io.subset_dataset_by_ids(clinical_data, chosen_ids)
                _attach_data_to_project(proj, sub, f"Hold-out ({n_ext}/{len(all_ids)} BN)")
                st.success(f"Đã tạo tập ngoại Hold-out: {sub['N']} BN, {sub['nobs']} mẫu.")
                st.rerun()

    # Tóm tắt dữ liệu ngoại + Spaghetti plot
    d_ext = proj.get("data")
    if d_ext is not None:
        n_ge2 = int(np.sum(d_ext["mask"].sum(axis=1) >= 2))
        n_doses = sum(len(v) for v in d_ext.get("sub_doses", {}).values())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tập dữ liệu ngoại", proj.get("data_name", "External"))
        c2.metric("Số bệnh nhân (N)", f"{d_ext['N']}")
        c3.metric("Mẫu nồng độ / Liều dùng", f"{d_ext['nobs']} / {n_doses}")
        c4.metric("Đủ điều kiện Sequential TDM (≥2 mẫu)", f"{n_ge2} / {d_ext['N']}")

        with st.expander("Xem biểu đồ Spaghetti & bảng dữ liệu mẫu của tập ngoại", expanded=False):
            fig_sp = go.Figure()
            for i, sid in enumerate(d_ext["ids"][:40]):
                mk = d_ext["mask"][i]
                if mk.any():
                    fig_sp.add_trace(go.Scatter(
                        x=d_ext["t"][i, mk], y=d_ext["y"][i, mk], mode="lines+markers",
                        name=f"ID {sid}", line=dict(width=1.2), marker=dict(size=5), showlegend=False,
                    ))
            fig_sp.update_layout(
                title="Đường cong nồng độ–thời gian của tập ngoại (Spaghetti Plot)",
                xaxis_title="Thời gian (giờ)", yaxis_title="Nồng độ DV (mg/L)",
                height=320, template="plotly_white",
            )
            st.plotly_chart(fig_sp, width="stretch")
            if "clean_df" in d_ext:
                st.dataframe(d_ext["clean_df"].head(20), hide_index=True, width="stretch")


# ───────────────────────── BƯỚC 2: COLUMN ROLES ─────────────────────────
def _render_step2_column_roles(proj):
    _section_header("Bước 2 / 7 — COLUMN ROLES: Định nghĩa Vai trò Cột Dữ liệu (Chuẩn Monolix)")
    st.caption(
        "Khai báo vai trò từng cột giống màn hình Data của Monolix: `Continuous Covariate`, "
        "`Categorical Covariate`, hoặc `Ignore`. Các biến không đưa vào mô hình vẫn được giữ lại để chạy "
        "kiểm định `η ~ Covariate` trong Monolix Tests/."
    )
    d_ext = proj["data"]
    role_label = {
        "continuous": "Continuous Covariate",
        "categorical": "Categorical Covariate",
        "ignore": "Ignore",
    }
    rev_role = {v: k for k, v in role_label.items()}

    roles = dict(proj.get("col_roles") or ep.data_cov_types(d_ext))
    bdf = d_ext["baseline_cov"]
    rows = []
    for c, ct in roles.items():
        col_k = ep.cov_column(d_ext, c)
        sample_vals = ""
        if col_k is not None:
            uniq = bdf[col_k].dropna().unique()[:4]
            sample_vals = ", ".join(str(x) for x in uniq)
        in_model = any(m.endswith(f"~{c}") for m in proj["matrix"])
        rows.append({
            "Tên cột (Column)": c,
            "Giá trị mẫu": sample_vals,
            "Đang dùng trong Model": "Có" if in_model else "Không (chỉ Tests)",
            "Vai trò (Monolix Role)": role_label.get(ct, "Continuous Covariate"),
        })

    if not rows:
        st.info("Tập dữ liệu ngoại không có cột covariate bổ sung nào (chỉ có ID, Time, Amount, DV).")
        return

    df_map = pd.DataFrame(rows)
    edited = st.data_editor(
        df_map,
        column_config={
            "Tên cột (Column)": st.column_config.TextColumn(disabled=True),
            "Giá trị mẫu": st.column_config.TextColumn(disabled=True),
            "Đang dùng trong Model": st.column_config.TextColumn(disabled=True),
            "Vai trò (Monolix Role)": st.column_config.SelectboxColumn(
                options=list(role_label.values()), required=True
            ),
        },
        hide_index=True,
        use_container_width=True,
        key="ext_wiz_col_roles_editor",
    )
    new_roles = {mr["Tên cột (Column)"]: rev_role[mr["Vai trò (Monolix Role)"]] for _, mr in edited.iterrows()}
    if new_roles != proj.get("col_roles"):
        proj["col_roles"] = new_roles
        proj["data"] = ep.apply_col_roles(d_ext, new_roles)
        # Cập nhật lại cov_defs giữ nguyên Ref người dùng đã nhập nếu cùng kiểu
        old_defs = proj.get("cov_defs", {})
        fresh_defs = ep.default_cov_defs(proj["data"], proj.get("train_refs", {}), proj.get("train_cat_info", {}))
        for c, fd in fresh_defs.items():
            if c in old_defs and old_defs[c]["type"] == fd["type"]:
                fresh_defs[c] = old_defs[c]
        proj["cov_defs"] = fresh_defs


# ───────────────────────── BƯỚC 3: STRUCTURAL MODEL ─────────────────────────
def _render_step3_structural_model(proj):
    _section_header("Bước 3 / 7 — STRUCTURAL MODEL: Lựa chọn Mô hình Cấu trúc PK")
    st.caption(
        "Chọn mô hình cấu trúc (1 ngăn, 2 ngăn, 3 ngăn, IV truyền/bolus, uống, Michaelis-Menten) "
        "tương đương bước Structural Model của Monolix."
    )
    model_names = list(pk.MODELS.keys())
    cur_m = proj["model_name"] if proj["model_name"] in model_names else model_names[0]
    c1, c2 = st.columns([1.6, 1.4])
    with c1:
        chosen = st.selectbox(
            "Mô hình cấu trúc (Structural Model):",
            model_names,
            index=model_names.index(cur_m),
            key="ext_wiz_struct_select",
        )
        if chosen != proj["model_name"]:
            ep.sync_model_params(proj, chosen)
            st.rerun()
        proj["origin_label"] = st.text_input(
            "Tên định danh mô hình (hiển thị trong bảng so sánh):",
            value=proj.get("origin_label", chosen),
            key="ext_wiz_label_input",
        )
        if "Oral" not in proj["model_name"] and "Bolus" not in proj["model_name"]:
            proj["tinf"] = float(st.number_input(
                "Thời gian truyền mặc định tinf (giờ, nếu file không có cột TINF/RATE):",
                min_value=0.01, value=float(proj.get("tinf", 1.0)), step=0.25, key="ext_wiz_tinf_input",
            ))
            if proj.get("data") is not None:
                proj["data"]["tinf"] = proj["tinf"]
        else:
            st.caption("Đường dùng Oral / Bolus: hệ thống không sử dụng thời gian truyền $t_{inf}$.")

        up_mlx_txt = st.file_uploader(
            "Hoặc nạp trực tiếp file mô hình Monolix (.txt — vd: POD_V2_TBIL_CL.txt):",
            type=["txt"],
            key="ext_wiz_mlx_txt_uploader",
        )
        if up_mlx_txt is not None:
            txt_sig = f"{up_mlx_txt.name}_{len(up_mlx_txt.getvalue())}"
            if st.session_state.get("ext_last_mlx_txt_sig") != txt_sig:
                parsed = pk.parse_mlxtran_model_txt(up_mlx_txt.getvalue().decode("utf-8", errors="ignore"))
                if parsed["model_name"] in pk.MODELS:
                    ep.sync_model_params(proj, parsed["model_name"])
                # Map regressor column names to actual columns in external data if possible
                d_cols = list(proj["data"]["sub_cov_events"][proj["data"]["ids"][0]].keys()) if (proj.get("data") and proj["data"].get("sub_cov_events")) else []
                regs_loaded = []
                for rg in parsed["regressors"]:
                    col_use = rg["col"]
                    if col_use not in d_cols:
                        for dc in d_cols:
                            if dc.lower() == col_use.lower() or (col_use.lower() == "tbil" and "total_bilirubin" in dc.lower()):
                                col_use = dc
                                break
                    regs_loaded.append({**rg, "col": col_use})
                proj["regressors"] = regs_loaded
                proj["origin_label"] = os.path.splitext(up_mlx_txt.name)[0]
                st.session_state["ext_last_mlx_txt_sig"] = txt_sig
                st.success(f"Đã nạp mô hình Monolix `{up_mlx_txt.name}` → `{parsed['model_name']}` ({len(regs_loaded)} regressor).")
                st.rerun()

    with c2:
        mi = pk.MODELS[proj["model_name"]]
        st.markdown("#### Thông tin Giải tích Mô hình")
        st.markdown(f"- **Mô hình:** `{proj['model_name']}`")
        st.markdown(f"- **Tham số cấu trúc:** `{', '.join(mi['params'])}`")
        if mi.get("units"):
            st.markdown("- **Đơn vị:** " + ", ".join(f"`{p}` ({u})" for p, u in zip(mi["params"], mi["units"])))
        lib_match = next((m for m in MONOLIX_LIBRARY if m.get("internal_model") == proj["model_name"]), None)
        if lib_match:
            st.caption(lib_match.get("desc", ""))
            with st.expander("Xem mã định nghĩa Monolix (.txt)", expanded=False):
                st.code(f"; {lib_match['id']}\n[LONGITUDINAL]\ninput = {{{', '.join(lib_match['params'])}}}\nPK:\n{lib_match.get('ode', '')}\nOUTPUT:\noutput = {{Cc}}", language="text")


# ───────────────────────── BƯỚC 4: COVARIATES ─────────────────────────
def _render_step4_covariates(proj):
    _section_header("Bước 4 / 7 — COVARIATES: Chuẩn hóa Giá trị Tham chiếu (Ref) & Mã hóa Phân loại")
    st.caption(
        "Giống bước Add/Transform Covariate trong Monolix: khai báo chính xác công thức `t{Cov} = log(Cov / Ref)` "
        "với **Ref của tập huấn luyện** (không dùng median tập ngoại để tránh rò rỉ dữ liệu), "
        "nhóm tham chiếu cho biến phân loại, và chế độ `baseline` (`use=covariate`) hay `time-varying` (`use=regressor`)."
    )
    d_ext = proj["data"]
    cov_defs = proj.get("cov_defs", {})

    proj["cov_mode"] = st.radio(
        "Chế độ xử lý Covariate thay đổi theo thời gian (vd: CLCr_CG):",
        ["baseline", "time-varying"],
        index=0 if proj.get("cov_mode", "baseline") == "baseline" else 1,
        format_func=lambda x: "baseline (Chuẩn Monolix `use=covariate` — khớp 100% với Monolix)" if x == "baseline" else "time-varying (Chuẩn Monolix `use=regressor` — cập nhật CL theo từng thời điểm)",
        horizontal=True,
        key="ext_wiz_cov_mode",
    )

    cont_covs = [c for c, cd in cov_defs.items() if cd["type"] == "continuous"]
    cat_covs = [c for c, cd in cov_defs.items() if cd["type"] == "categorical"]

    if cont_covs:
        st.markdown("#### 1. Covariate Liên tục (`tCov = log(Cov / Ref)`)")
        for c in cont_covs:
            cd = cov_defs[c]
            med_ext = ep.continuous_median(d_ext, c)
            ref_tr = cd.get("ref_train")
            c1, c2, c3, c4 = st.columns([1.3, 1.1, 1.1, 1.5])
            c1.markdown(f"**`{c}`**<br><span style='font-size:12px;color:#64748b;'>Ref train: {f'{ref_tr:.4g}' if ref_tr else 'Chưa có'}</span>", unsafe_allow_html=True)
            c2.metric("Median tập ngoại", f"{med_ext:.3g}" if np.isfinite(med_ext) else "N/A")
            new_ref = c3.number_input(
                f"Ref ({c})", min_value=1e-4, value=float(cd["ref"]), step=1.0, format="%.4f",
                key=f"ext_wiz_ref_{c}",
            )
            cd["ref"] = float(new_ref)
            c4.code(f"t{c} = log({c} / {cd['ref']:.4g})", language="text")

    if cat_covs:
        st.markdown("#### 2. Covariate Phân loại (Reference Category & Dummy Coding)")
        for c in cat_covs:
            cd = cov_defs[c]
            levels = cd.get("levels") or ep.categorical_levels(d_ext, c)
            cd["levels"] = levels
            if not levels:
                continue
            cur_ref = cd["ref_level"] if cd["ref_level"] in levels else levels[0]
            c1, c2, c3 = st.columns([1.3, 1.3, 2.4])
            c1.markdown(f"**`{c}`**<br><span style='font-size:12px;color:#64748b;'>Các mức: {', '.join(levels)}</span>", unsafe_allow_html=True)
            chosen_ref = c2.selectbox(
                f"Nhóm tham chiếu ({c})", levels, index=levels.index(cur_ref), key=f"ext_wiz_catref_{c}"
            )
            cd["ref_level"] = str(chosen_ref)
            dummies = ep.cov_names_for(proj, c)
            c3.caption(f"Nhóm `{chosen_ref}` có hệ số β = 0; biến thiết kế: `{', '.join(dummies)}`")

    if not cont_covs and not cat_covs:
        st.info("Không có covariate nào đang được kích hoạt (tất cả đang là `Ignore` hoặc dữ liệu không có cột covariate). Mô hình sẽ chạy dạng Base Model.")


# ───────────────────────── BƯỚC 5: INDIVIDUAL MODEL ─────────────────────────
def _render_step5_individual_model(proj):
    _section_header("Bước 5 / 7 — INDIVIDUAL MODEL: Ma trận Parameter ~ Covariate & Hệ số β Cố định")
    st.caption(
        "Giống bảng Individual Model của Monolix: tích chọn ô `Parameter ~ Covariate` để gắn hiệp biến vào "
        "từng tham số PK, sau đó nhập chính xác hệ số cố định `β` (`method=FIXED`) cho mỗi mối liên hệ."
    )
    names = pk.MODELS[proj["model_name"]]["params"]
    cov_defs = proj.get("cov_defs", {})
    avail_covs = list(cov_defs.keys())

    if avail_covs:
        priority = ["CLCr_CG", "TBW", "BSA", "Sepsis", "Age", "GEN", "Albumin", "Bilirubin", "Sex"]
        ordered = [c for c in priority if c in avail_covs] + [c for c in avail_covs if c not in priority]
        mat_rows = []
        for p in names:
            row_m = {"Parameter": p}
            for c in ordered:
                row_m[c] = (f"{p}~{c}" in proj["matrix"])
            mat_rows.append(row_m)
        df_mat = pd.DataFrame(mat_rows)
        col_cfg = {"Parameter": st.column_config.TextColumn("PARAMETERS", disabled=True)}
        for c in ordered:
            col_cfg[c] = st.column_config.CheckboxColumn(c, default=False)

        edited = st.data_editor(
            df_mat, column_config=col_cfg, hide_index=True, use_container_width=True,
            key=f"ext_wiz_cov_mat_{proj['model_name']}",
        )
        new_matrix = set()
        for _, mr in edited.iterrows():
            p_r = mr["Parameter"]
            for c in ordered:
                if bool(mr[c]):
                    new_matrix.add(f"{p_r}~{c}")
        proj["matrix"] = new_matrix
    else:
        st.info("Chưa có covariate nào khả dụng (Base Model — không có β).")
        proj["matrix"] = set()

    # Nhập hệ số beta cho từng ô đã tick
    if proj["matrix"]:
        st.markdown("#### Hệ số ảnh hưởng Covariate (`β` — `method=FIXED`)")
        for key in sorted(proj["matrix"]):
            p, c = key.split("~", 1)
            if c not in cov_defs:
                continue
            for nm in ep.cov_names_for(proj, c):
                bk = f"{p}~{nm}"
                cur_b = float(proj["beta"].get(bk, 0.0))
                c_b1, c_b2 = st.columns([1.8, 1.2])
                if cov_defs[c]["type"] == "continuous":
                    c_b1.markdown(f"**`β_{p}_{nm}`** — ảnh hưởng của `log({c} / {cov_defs[c]['ref']:.4g})` lên `log({p})`")
                else:
                    c_b1.markdown(f"**`β_{p}_{nm}`** — độ lệch nhóm `{nm}` so với nhóm tham chiếu `{cov_defs[c]['ref_level']}` lên `log({p})`")
                proj["beta"][bk] = float(c_b2.number_input(
                    f"β ({bk})", value=cur_b, step=0.05, format="%.4f",
                    label_visibility="collapsed", key=f"ext_wiz_beta_{proj['model_name']}_{bk}",
                ))

    # Time-Varying Regressors (chuẩn Monolix use=regressor: POD(t) lên V2, TBIL(t) lên CL...)
    st.markdown("---")
    st.markdown("#### Time-Varying Regressors (`use=regressor` — $P_{\\text{cov}}(t) = P \\cdot (\\text{Reg}(t) / \\text{Ref})^\\beta$)")
    regs = proj.setdefault("regressors", [])
    d_ext = proj.get("data")
    tv_cols = list(d_ext["sub_cov_events"][d_ext["ids"][0]].keys()) if (d_ext and d_ext.get("sub_cov_events") and len(d_ext["ids"]) > 0) else []
    all_num_cols = list(dict.fromkeys(tv_cols + [c for c, cd in cov_defs.items() if cd["type"] == "continuous"]))

    if regs:
        to_remove = []
        for idx_r, rg in enumerate(regs):
            cr1, cr2, cr3, cr4, cr5, cr6 = st.columns([1.0, 1.4, 1.0, 1.0, 1.0, 0.5])
            rg["param"] = cr1.selectbox("Param", names, index=names.index(rg["param"]) if rg["param"] in names else 0, key=f"ext_reg_p_{idx_r}")
            col_opts = all_num_cols if all_num_cols else [rg["col"]]
            if rg["col"] not in col_opts:
                col_opts = [rg["col"]] + col_opts
            rg["col"] = cr2.selectbox("Regressor Col", col_opts, index=col_opts.index(rg["col"]), key=f"ext_reg_c_{idx_r}")
            rg["ref"] = float(cr3.number_input("Ref", min_value=1e-4, value=float(rg.get("ref", 1.0)), step=1.0, format="%.3f", key=f"ext_reg_ref_{idx_r}"))
            rg["beta"] = float(cr4.number_input("β (x/y) [FIXED]", value=float(rg.get("beta", 0.0)), step=0.05, format="%.4f", key=f"ext_reg_b_{idx_r}"))
            rg["interp"] = cr5.selectbox("Nội suy", ["linear", "last"], index=0 if rg.get("interp", "linear") == "linear" else 1, key=f"ext_reg_i_{idx_r}")
            if cr6.button("✕", key=f"ext_reg_del_{idx_r}"):
                to_remove.append(idx_r)
        if to_remove:
            proj["regressors"] = [r for i, r in enumerate(regs) if i not in to_remove]
            st.rerun()

    if all_num_cols:
        if st.button("+ Thêm Time-Varying Regressor (use=regressor)", key="btn_ext_add_reg"):
            regs.append({"param": names[-1], "col": all_num_cols[0], "ref": 10.0, "beta": 0.0, "interp": "linear"})
            st.rerun()

    # Xem trước phương trình tầng cá thể
    st.markdown("#### Xem trước Phương trình Tầng Cá thể (`[INDIVIDUAL]`)")
    eq_lines = []
    for p in names:
        terms = [rf"\ln(\theta_{{{p}}})"]
        for key in sorted(proj["matrix"]):
            kp, kc = key.split("~", 1)
            if kp != p or kc not in cov_defs:
                continue
            for nm in ep.cov_names_for(proj, kc):
                bval = float(proj["beta"].get(f"{p}~{nm}", 0.0))
                sign = "+" if bval >= 0 else "-"
                if cov_defs[kc]["type"] == "continuous":
                    terms.append(rf"{sign} {abs(bval):.3f} \ln\!\left(\frac{{\text{{{kc}}}}}{{{cov_defs[kc]['ref']:.3g}}}\right)")
                else:
                    terms.append(rf"{sign} {abs(bval):.3f} \cdot \mathbf{{1}}_{{\text{{{nm}}}}}")
        terms.append(rf"+ \eta_{{{p}, i}}")
        eq_lines.append(rf"\ln({p}_i) = " + " ".join(terms))
    st.latex(r" \\ ".join(eq_lines))


# ───────────────────────── BƯỚC 6: POPULATION PARAMETERS (FIXED) ─────────────────────────
def _render_step6_population_fixed(proj):
    _section_header("Bước 6 / 7 — POPULATION PARAMETERS (`method = FIXED`) & ERROR MODEL")
    st.caption(
        "Toàn bộ tham số quần thể bên dưới đều ở chế độ **FIXED** (khóa cố định, không chạy lại SAEM), "
        "tương đương màn hình Initial Estimates khi chuyển mọi tham số sang `FIXED` trong Monolix."
    )
    names = pk.MODELS[proj["model_name"]]["params"]
    units = pk.MODELS[proj["model_name"]].get("units", [""] * len(names))

    st.markdown("#### 1. Fixed Effects (`θ` — Typical Values) & Random Effects (`ω` — IIV SD)")
    cols_th = st.columns(len(names))
    cols_om = st.columns(len(names))
    for i, (p, u) in enumerate(zip(names, units)):
        u_txt = f" ({u})" if u else ""
        proj["theta"][p] = float(cols_th[i].number_input(
            f"θ_{p}{u_txt} [FIXED]", min_value=1e-4, value=float(proj["theta"].get(p, 1.0)),
            step=max(float(proj["theta"].get(p, 1.0)) * 0.05, 0.05), format="%.4f",
            key=f"ext_wiz_th_{proj['model_name']}_{p}",
        ))
        proj["omega"][p] = float(cols_om[i].number_input(
            f"ω_{p} (SD η) [FIXED]", min_value=1e-4, max_value=3.0, value=float(proj["omega"].get(p, 0.3)),
            step=0.02, format="%.4f", key=f"ext_wiz_om_{proj['model_name']}_{p}",
        ))

    st.markdown("#### 2. Residual Error Model (`a, b` — `method = FIXED`)")
    err_opts = ["combined", "combined1", "proportional", "constant"]
    cur_err = proj.get("error_model", "combined")
    c_e1, c_e2, c_e3 = st.columns(3)
    proj["error_model"] = c_e1.selectbox(
        "Error Model", err_opts, index=err_opts.index(cur_err) if cur_err in err_opts else 0,
        key="ext_wiz_err_model",
    )
    fa, fb = pk.err_free(proj["error_model"])
    a_val = float(c_e2.number_input(
        "a (additive, mg/L) [FIXED]", min_value=0.0, value=float(proj["err"][0]),
        step=0.1, format="%.4f", disabled=not fa, key="ext_wiz_err_a",
    ))
    b_val = float(c_e3.number_input(
        "b (proportional) [FIXED]", min_value=0.0, value=float(proj["err"][1]),
        step=0.02, format="%.4f", disabled=not fb, key="ext_wiz_err_b",
    ))
    proj["err"] = (a_val if fa else 0.0, b_val if fb else 0.0)

    # Bảng tổng kết toàn bộ tham số FIXED
    spec = ep.build_spec(proj)
    spec_rows = []
    for j, p in enumerate(spec["names"]):
        bv = spec["beta"][j]
        spec_rows.append({"Tham số": f"{p}_pop", "Giá trị": f"{float(np.exp(bv[0])):.4f}", "Method": "FIXED", "Nhóm": "Fixed Effect"})
        for k, nm in enumerate(spec["cov_model"].get(p, [])):
            ref_txt = f" (ref={spec['ref_medians'][nm]:.3g})" if nm in spec["ref_medians"] else ""
            spec_rows.append({"Tham số": f"beta_{p}_{nm}{ref_txt}", "Giá trị": f"{float(bv[1 + k]):.4f}", "Method": "FIXED", "Nhóm": "Covariate Effect"})
        spec_rows.append({"Tham số": f"omega_{p}", "Giá trị": f"{float(spec['omega'][j]):.4f}", "Method": "FIXED", "Nhóm": "Random Effect SD"})
    spec_rows.append({"Tham số": f"Error ({spec['error_model']}): a / b", "Giá trị": f"{spec['err'][0]:.4f} / {spec['err'][1]:.4f}", "Method": "FIXED", "Nhóm": "Residual Error"})
    with st.expander("Bảng tóm tắt toàn bộ tham số đang khóa `method=FIXED`", expanded=True):
        st.dataframe(pd.DataFrame(spec_rows), hide_index=True, width="stretch")


# ───────────────────────── BƯỚC 7: SCENARIO, RUN & RESULTS ─────────────────────────
def _render_step7_scenario_and_results(proj, gof_figure, residuals_qq_figure, vpc_figure):
    _section_header("Bước 7 / 7 — SCENARIO & TASKS: Chạy Thẩm định Ngoại & Xem Kết quả Chuẩn Monolix")
    st.caption(
        "Chọn các tác vụ Monolix cần chạy (Population parameters ở trạng thái FIXED — 0 vòng SAEM), "
        "sau đó nhấn Run Scenario để đánh giá mô hình trên tập dữ liệu ngoại."
    )

    c_t1, c_t2, c_t3 = st.columns(3)
    c_t1.checkbox("1. Population parameters (FIXED — Locked)", value=True, disabled=True, key="ext_task_pop_fixed")
    task_ebe = c_t1.checkbox("2. EBEs (Conditional mode / MAP)", value=True, key="ext_task_ebe")
    task_cond = c_t2.checkbox("3. Conditional distribution (MCMC)", value=True, key="ext_run_mcmc")
    task_ll = c_t2.checkbox("4. Log-likelihood (IS: OFV & individualLL)", value=True, key="ext_task_ll")
    task_vpc = c_t3.checkbox("5. Plots & Tests (GOF, NPDE, VPC, Tests/)", value=True, key="ext_task_vpc")
    task_seq = c_t3.checkbox("6. Sequential Bayesian TDM (Out-of-Sample)", value=True, key="ext_task_seq")

    with st.expander("Cấu hình thuật toán Mô phỏng & Bayesian (Monolix Task Settings)", expanded=False):
        c_o1, c_o2, c_o3, c_o4 = st.columns(4)
        ext_k_npde = c_o1.select_slider("Số mô phỏng NPDE (K)", options=[200, 500, 1000, 2000], value=500, key="ext_k_npde")
        ext_n_vpc = c_o2.select_slider("Số mô phỏng VPC (n_rep)", options=[100, 200, 300, 500, 1000], value=200, key="ext_n_vpc")
        ext_n_is = c_o3.select_slider("Mẫu Importance Sampling (-2LL)", options=[500, 1000, 1500, 3000], value=1000, key="ext_n_is")
        ext_seq_mode = c_o4.selectbox(
            "Chế độ Sequential Bayesian", ["sequential", "first_sample"],
            format_func=lambda x: "Tuần tự (1..k → k+1)" if x == "sequential" else "Mẫu đầu tiên (1 → tương lai)",
            key="ext_seq_mode",
        )
        c_o5, c_o6 = st.columns(2)
        ext_vpc_pi_lbl = c_o5.selectbox("Phân vị VPC", ["10 / 50 / 90% (Chuẩn Monolix)", "5 / 50 / 95%"], key="ext_vpc_pi")
        ext_vpc_pcorr = c_o6.checkbox("Prediction-corrected VPC (pcVPC)", value=False, key="ext_vpc_pcorr")

    ext_vpc_pi = (10, 50, 90) if "10" in ext_vpc_pi_lbl else (5, 50, 95)

    if st.button(
        "Run Scenario — Chạy Thẩm định Ngoại Chuẩn Monolix (FIXED Parameters)",
        type="primary", use_container_width=True, key="btn_run_ext_val",
    ):
        prog_bar = st.progress(0.0, text="Đang khởi tạo kịch bản Thẩm định Ngoại Monolix...")
        try:
            fixed_spec = ep.build_spec(proj)
            ev_out = pk.run_external_validation(
                proj["data"],
                fixed_spec,
                K_npde=int(ext_k_npde),
                n_vpc=int(ext_n_vpc),
                n_is=int(ext_n_is),
                run_mcmc=bool(task_cond),
                run_seq_bayes=bool(task_seq),
                seq_mode=ext_seq_mode,
                vpc_pi=ext_vpc_pi,
                vpc_pcorr=bool(ext_vpc_pcorr),
                seed=42,
                tasks={
                    "ebe": bool(task_ebe),
                    "cond_dist": bool(task_cond),
                    "ll": bool(task_ll),
                    "diagnostics": bool(task_vpc),
                    "vpc": bool(task_vpc),
                    "seq_bayes": bool(task_seq),
                },
                progress_cb=lambda p, m: prog_bar.progress(float(min(max(p, 0.0), 1.0)), text=m),
            )
            prog_bar.empty()
            ev_out["monolix_csv"] = ep.export_monolix_csv(proj["data"], fixed_spec).to_csv(index=False)
            st.session_state["ext_val_res"] = ev_out
            hist = list(st.session_state.get("ext_val_history", []))
            entry = {
                "Mô hình": fixed_spec["label"],
                "Tập ngoại": proj.get("data_name", "External"),
                "N / nobs": f"{proj['data']['N']} / {proj['data']['nobs']}",
                "External -2LL": round(ev_out["ic_ext"]["m2ll"], 2) if np.isfinite(ev_out["ic_ext"]["m2ll"]) else np.nan,
                "MDPE PRED (%)": round(ev_out["metrics_pred"]["mdpe"], 2),
                "MDAPE PRED (%)": round(ev_out["metrics_pred"]["mdape"], 2),
                "F20 PRED (%)": round(ev_out["metrics_pred"]["f20"], 1),
                "F30 PRED (%)": round(ev_out["metrics_pred"]["f30"], 1),
                "MDAPE BPRED (%)": round(ev_out["metrics_bpred"]["mdape"], 2) if ev_out["metrics_bpred"]["n"] > 0 else np.nan,
                "F20 BPRED (%)": round(ev_out["metrics_bpred"]["f20"], 1) if ev_out["metrics_bpred"]["n"] > 0 else np.nan,
                "NPDE p_global": round(ev_out["npde_tests"]["p_global"], 4) if np.isfinite(ev_out["npde_tests"]["p_global"]) else np.nan,
                "VPC Bin Đạt (%)": round(ev_out["vpc_summary"]["pct_bins_in_ci"], 1) if np.isfinite(ev_out["vpc_summary"]["pct_bins_in_ci"]) else np.nan,
            }
            hist = [h for h in hist if not (h["Mô hình"] == entry["Mô hình"] and h["Tập ngoại"] == entry["Tập ngoại"])]
            hist.append(entry)
            st.session_state["ext_val_history"] = hist
            st.success("Hoàn tất kịch bản Thẩm định Ngoại chuẩn Monolix 2024R1!")
        except Exception as e:
            prog_bar.empty()
            st.error(f"Lỗi trong quá trình Thẩm định Ngoại: {e}")

    ev = st.session_state.get("ext_val_res", None)
    if ev is None:
        return

    if ev.get("warnings"):
        for w in ev["warnings"]:
            st.warning(w)

    st.markdown("---")
    c_k1, c_k2, c_k3, c_k4, c_k5 = st.columns(5)
    m2ll_v = ev["ic_ext"]["m2ll"]
    c_k1.metric(
        "External OFV (-2LL)",
        f"{m2ll_v:.2f}" if np.isfinite(m2ll_v) else "—",
        f"± {ev['ic_ext']['mc_se']:.2f} MC SE" if np.isfinite(ev["ic_ext"]["mc_se"]) else "Skipped",
    )
    c_k2.metric("MDPE A Priori", f"{ev['metrics_pred']['mdpe']:+.2f}%", "Đạt (≤±20%)" if abs(ev["metrics_pred"]["mdpe"]) <= 20 else "Vượt ngưỡng")
    c_k3.metric("MDAPE A Priori", f"{ev['metrics_pred']['mdape']:.2f}%", "Đạt (≤30%)" if ev["metrics_pred"]["mdape"] <= 30 else "Vượt ngưỡng")
    c_k4.metric("NPDE Global p", f"{ev['npde_tests']['p_global']:.4f}" if np.isfinite(ev["npde_tests"]["p_global"]) else "N/A",
                "Đạt N(0,1)" if ev["npde_tests"]["pass_global"] else "Lệch N(0,1)")
    c_k5.metric("MAP max |∇L|", f"{ev['max_grad_norm']:.2e}",
                f"MCMC acc: {ev['mcmc_accept_rate']*100:.0f}%" if np.isfinite(ev["mcmc_accept_rate"]) else "Laplace only")

    t_m1, t_m2, t_m3, t_m4, t_m5, t_m6 = st.tabs([
        "1. Results: Predictions (3 Tầng)",
        "2. Results: Log-Likelihood & Shrinkage",
        "3. Results: Monolix Tests/",
        "4. Plots: GOF, Residuals & VPC",
        "5. Plots: Individual Fits & Export",
        "6. Model Comparison",
    ])

    with t_m1:
        st.markdown("#### Bảng Tổng hợp Hiệu năng Dự đoán 3 Tầng (Sheiner & Beal 1981 + Monolix Mode/Mean)")
        def _fmt_row(tier_name, m):
            if m["n"] == 0:
                return {"Tầng Đánh giá": tier_name, "n": 0, "MDPE (95% CI) %": "—", "MDAPE (95% CI) %": "—",
                        "MPE (%)": "—", "RMSE (mg/L)": "—", "rRMSE (%)": "—", "F20 (%)": "—", "F30 (%)": "—", "Ngưỡng Lâm sàng": "—"}
            return {
                "Tầng Đánh giá": tier_name,
                "n": m["n"],
                "MDPE (95% CI) %": f"{m['mdpe']:+.2f} ({m['mdpe_ci'][0]:+.2f}, {m['mdpe_ci'][1]:+.2f})",
                "MDAPE (95% CI) %": f"{m['mdape']:.2f} ({m['mdape_ci'][0]:.2f}, {m['mdape_ci'][1]:.2f})",
                "MPE (%)": f"{m['mpe']:+.2f}",
                "RMSE (mg/L)": f"{m['rmse']:.3f}",
                "rRMSE (%)": f"{m['rrmse']:.1f}",
                "F20 (%)": f"{m['f20']:.1f}",
                "F30 (%)": f"{m['f30']:.1f}",
                "Ngưỡng Lâm sàng": "Đạt ✓" if m["clinical_pass"] else "Chưa đạt",
            }
        tier_rows = [
            _fmt_row("Tầng 1 — A Priori (popPred, η=0)", ev["metrics_pred"]),
            _fmt_row("Tầng 2a — Sequential Bayesian (BPRED, Out-of-Sample)", ev["metrics_bpred"]),
            _fmt_row("Tầng 2b — Conditional Mode / EBE (indivPred_mode)", ev["metrics_ipred"]),
            _fmt_row("Tầng 2c — Conditional Mean / MCMC (indivPred_mean)", ev.get("metrics_ipred_mean", ev["metrics_ipred"])),
        ]
        st.dataframe(pd.DataFrame(tier_rows), hide_index=True, width="stretch")
        st.plotly_chart(_ext_pe_boxplot(ev), width="stretch")

    with t_m2:
        st.markdown("#### External Log-Likelihood (Monolix `LogLikelihood/logLikelihood.txt`)")
        ic_e = ev["ic_ext"]
        if np.isfinite(ic_e["m2ll"]):
            ll_df = pd.DataFrame([
                {"Criteria": "OFV (-2LL)", "Importance Sampling": f"{ic_e['ofv']:.4f}", "Ghi chú": "Hàm mục tiêu ngoài mẫu (nhỏ hơn = khớp tập ngoại tốt hơn)"},
                {"Criteria": "AIC", "Importance Sampling": f"{ic_e['aic']:.4f}", "Ghi chú": "Bằng OFV vì 0 tham số được ước lượng (toàn bộ FIXED)"},
                {"Criteria": "BIC / BICc", "Importance Sampling": f"{ic_e['bic']:.4f}", "Ghi chú": "Bằng OFV (chuẩn Monolix khi method=FIXED)"},
                {"Criteria": "Monte Carlo SE", "Importance Sampling": f"{ic_e['mc_se']:.4f}", "Ghi chú": "Sai số chuẩn Importance Sampling"},
                {"Criteria": "-2LL / observation", "Importance Sampling": f"{ic_e['m2ll_per_obs']:.4f}", "Ghi chú": "Chuẩn hóa theo số điểm quan sát ngoại"},
            ])
            st.dataframe(ll_df, hide_index=True, width="stretch")
            if len(ev.get("individual_ll", [])) > 0:
                st.markdown("#### Đóng góp `-2LL` theo từng Bệnh nhân Ngoại (Monolix `individualLL.txt`)")
                ill_df = ev["individual_ll"].sort_values("-2LL_i (IS)", ascending=False)
                fig_ill = go.Figure(data=[go.Bar(
                    x=ill_df["ID"].astype(str), y=ill_df["-2LL_i (IS)"],
                    marker_color="#1565c0", text=ill_df["-2LL_i (IS)"].round(1), textposition="outside",
                )])
                fig_ill.update_layout(
                    title="Individual Likelihood Contribution (-2LL_i) trên Tập Ngoại (Giảm dần)",
                    xaxis_title="External Subject ID", yaxis_title="-2LL_i (Importance Sampling)",
                    height=340, template="plotly_white",
                )
                st.plotly_chart(fig_ill, width="stretch")
                with st.expander("Xem bảng chi tiết individualLL.txt", expanded=False):
                    st.dataframe(ill_df, hide_index=True, width="stretch")
        else:
            st.info("Tác vụ Log-likelihood đã bị tắt trong Scenario.")

        st.markdown("#### External Shrinkage — 3 Loại Chuẩn Monolix (`IndividualParameters/shrinkage.txt`)")
        if "shrinkage_table" in ev and len(ev["shrinkage_table"]) > 0:
            st.dataframe(ev["shrinkage_table"], hide_index=True, width="stretch")

    with t_m3:
        st.markdown("#### 1. Kiểm định NPDE Chuẩn Comets–Brendel (2006/2008)")
        nt = ev["npde_tests"]
        npde_tbl = pd.DataFrame([
            {"Kiểm định (Test)": "Mean = 0 (Wilcoxon signed-rank)", "Giá trị thống kê": f"W = {nt['stat_wilcoxon']:.2f} (mean = {nt['mean']:+.3f} ± {nt['se_mean']:.3f})", "p-value": f"{nt['p_mean']:.4f}", "Kết luận (α=0.05)": "Đạt ✓" if nt["p_mean"] >= 0.05 else "Bác bỏ ✗"},
            {"Kiểm định (Test)": "Variance = 1 (Fisher χ² test)", "Giá trị thống kê": f"χ² = {nt['stat_fisher']:.2f} (var = {nt['variance']:.3f}, sd = {nt['sd']:.3f})", "p-value": f"{nt['p_var']:.4f}", "Kết luận (α=0.05)": "Đạt ✓" if nt["p_var"] >= 0.05 else "Bác bỏ ✗"},
            {"Kiểm định (Test)": f"Normality ({nt['normality_test']})", "Giá trị thống kê": f"Stat = {nt['stat_normality']:.4f} (skew={nt['skewness']:+.2f}, kurt={nt['kurtosis']:+.2f})", "p-value": f"{nt['p_dist']:.4f}", "Kết luận (α=0.05)": "Đạt ✓" if nt["p_dist"] >= 0.05 else "Bác bỏ ✗"},
            {"Kiểm định (Test)": "Global Adjusted p-value (Bonferroni ×3)", "Giá trị thống kê": f"n = {nt['n']} quan sát ngoại", "p-value": f"{nt['p_global']:.4f}", "Kết luận (α=0.05)": "Đạt N(0,1) ✓" if nt["pass_global"] else "Lệch N(0,1) ✗"},
        ])
        st.dataframe(npde_tbl, hide_index=True, width="stretch")

        mt = ev.get("monolix_tests", {})
        c_mt1, c_mt2 = st.columns(2)
        with c_mt1:
            st.markdown("#### 2. Residuals Normality (`normalityResiduals.txt`)")
            if len(mt.get("residuals_normality", [])) > 0:
                df_rn = mt["residuals_normality"].copy()
                df_rn["p-value"] = df_rn["p-value"].map(lambda x: f"{x:.4g}")
                st.dataframe(df_rn, hide_index=True, width="stretch")
        with c_mt2:
            st.markdown("#### 3. Residuals Symmetry (`symmetryResiduals.txt`)")
            if len(mt.get("residuals_symmetry", [])) > 0:
                df_rs = mt["residuals_symmetry"].copy()
                df_rs["p-value"] = df_rs["p-value"].map(lambda x: f"{x:.4g}")
                st.dataframe(df_rs, hide_index=True, width="stretch")

        c_mt3, c_mt4 = st.columns(2)
        with c_mt3:
            st.markdown("#### 4. Random Effects Normality (`normalityRandomEffects.txt`)")
            if len(mt.get("re_normality", [])) > 0:
                df_ren = mt["re_normality"].copy()
                df_ren["p-value"] = df_ren["p-value"].map(lambda x: f"{x:.4g}")
                st.dataframe(df_ren, hide_index=True, width="stretch")
        with c_mt4:
            st.markdown("#### 5. Random Effects Correlation (`correlationRandomEffects.txt`)")
            if len(mt.get("re_correlation", [])) > 0:
                df_rec = mt["re_correlation"].copy()
                df_rec["p-value"] = df_rec["p-value"].map(lambda x: f"{x:.4g}")
                st.dataframe(df_rec, hide_index=True, width="stretch")

        st.markdown("#### 6. Random Effects vs Covariates (`correlationRandomEffectsCovariates.txt`)")
        if len(mt.get("re_cov_correlation", [])) > 0:
            df_rcv = mt["re_cov_correlation"].sort_values("p-value").copy()
            df_rcv["p-value"] = df_rcv["p-value"].map(lambda x: f"{x:.4g}")
            st.dataframe(df_rcv, hide_index=True, width="stretch")

    with t_m4:
        st.markdown("#### Biểu đồ Goodness-of-Fit (GOF) trên Tập Ngoại")
        gof_mode_choice = st.radio(
            "Chọn kiểu dự đoán cá thể cho biểu đồ GOF:",
            ["Conditional Mode (EBE — indivPred_mode)", "Conditional Mean (MCMC — indivPred_mean)"],
            horizontal=True, key="ext_gof_mode_radio",
        )
        diag_for_plot = ev["diag"]
        if "Mean" in gof_mode_choice and "IPRED_mean" in ev["diag"]["table"].columns:
            tt_m = ev["diag"]["table"].copy()
            tt_m["IPRED"] = tt_m["IPRED_mean"]
            tt_m["IWRES"] = tt_m["IWRES_mean"]
            diag_for_plot = dict(ev["diag"], table=tt_m)
        st.plotly_chart(gof_figure(diag_for_plot), width="stretch")

        c_np1, c_np2 = st.columns([1.1, 1.4])
        with c_np1:
            st.plotly_chart(_ext_npde_hist_figure(ev["diag"]["table"]["NPDE"].values), width="stretch")
        with c_np2:
            st.plotly_chart(residuals_qq_figure(diag_for_plot), width="stretch")

        st.markdown("#### External Visual Predictive Check (VPC / pcVPC)")
        if len(ev["vpc"]) > 0:
            vs = ev["vpc_summary"]
            c_v1, c_v2, c_v3 = st.columns(3)
            c_v1.metric("Số bin thời gian", f"{vs['n_bins']}")
            c_v2.metric("Tỷ lệ phân vị nằm trong CI 90%", f"{vs['pct_bins_in_ci']:.1f}%" if np.isfinite(vs["pct_bins_in_ci"]) else "N/A")
            c_v3.metric(
                "Quan sát ngoài khoảng dự đoán (PI)",
                f"{vs['pct_obs_outside_pi']:.1f}%" if np.isfinite(vs["pct_obs_outside_pi"]) else "N/A",
                f"Lý tưởng ≈ {vs['target_outside_pct']:.0f}%",
            )
            st.plotly_chart(vpc_figure(ev["vpc"], None), width="stretch")
        else:
            st.info("Tác vụ VPC đã bị tắt trong Scenario.")

    with t_m5:
        st.markdown("#### Đường cong Khớp Cá thể Ngoại (External Individual Fits)")
        ext_r = ev["ext_res"]
        d_ext = ext_r["data"]
        sel_ext_id = st.selectbox("Chọn bệnh nhân ngoại (ID)", d_ext["ids"], key="ext_ind_fit_id")
        idx_s = int(np.where(d_ext["ids"] == sel_ext_id)[0][0])
        mk_s = d_ext["mask"][idx_s]
        t_max_s = float(d_ext["t"][idx_s, mk_s].max()) * 1.1 if mk_s.any() else 48.0
        t_fine = np.linspace(0.0, max(t_max_s, 24.0), 250)

        phi_ind = ext_r["phi_hat"][idx_s:idx_s + 1]
        phi_mean = ext_r["cond_mean"][idx_s:idx_s + 1]
        phi_pop = pk.pop_mean_phi(ext_r)[idx_s:idx_s + 1]
        sub_d = [d_ext["sub_doses"][sel_ext_id]] if "sub_doses" in d_ext else None
        sub_c = [d_ext["sub_cov_events"][sel_ext_id]] if "sub_cov_events" in d_ext else None
        cm_ext = d_ext.get("cov_mode", "time-varying")

        c_ind = pk.predict(ext_r["model_name"], t_fine[None, :], d_ext["dose"][idx_s:idx_s + 1],
                           phi_ind, data=d_ext, sub_doses=sub_d, sub_cov=sub_c,
                           beta=ext_r["beta"], cov_model=ext_r["cov_model"], cov_mode=cm_ext, subject_ids=[sel_ext_id])[0]
        c_mean = pk.predict(ext_r["model_name"], t_fine[None, :], d_ext["dose"][idx_s:idx_s + 1],
                            phi_mean, data=d_ext, sub_doses=sub_d, sub_cov=sub_c,
                            beta=ext_r["beta"], cov_model=ext_r["cov_model"], cov_mode=cm_ext, subject_ids=[sel_ext_id])[0]
        c_pop = pk.predict(ext_r["model_name"], t_fine[None, :], d_ext["dose"][idx_s:idx_s + 1],
                           phi_pop, data=d_ext, sub_doses=sub_d, sub_cov=sub_c,
                           beta=ext_r["beta"], cov_model=ext_r["cov_model"], cov_mode=cm_ext, subject_ids=[sel_ext_id])[0]

        fig_ef = go.Figure()
        fig_ef.add_trace(go.Scatter(x=t_fine, y=c_pop, mode="lines", line=dict(color="#d84315", dash="dash", width=1.8), name="popPred (A Priori)"))
        fig_ef.add_trace(go.Scatter(x=t_fine, y=c_ind, mode="lines", line=dict(color="#1565c0", width=2.5), name="indivPred_mode (MAP/EBE)"))
        if ev.get("tasks_executed", {}).get("cond_dist", False):
            fig_ef.add_trace(go.Scatter(x=t_fine, y=c_mean, mode="lines", line=dict(color="#00897b", dash="dot", width=2.0), name="indivPred_mean (MCMC)"))
        fig_ef.add_trace(go.Scatter(x=d_ext["t"][idx_s, mk_s], y=d_ext["y"][idx_s, mk_s], mode="markers",
                                    marker=dict(size=9, color="#2e7d32"), name="DV (Quan sát ngoại)"))
        if len(ev["seq_table"]) > 0:
            sq_sub = ev["seq_table"][ev["seq_table"]["ID"] == sel_ext_id]
            if len(sq_sub) > 0:
                fig_ef.add_trace(go.Scatter(x=sq_sub["TIME"], y=sq_sub["BPRED"], mode="markers",
                                            marker=dict(size=9, color="#7b1fa2", symbol="diamond"), name="BPRED (Sequential Bayesian)"))
        fig_ef.update_layout(
            title=f"External Individual Fit — Bệnh nhân ID {sel_ext_id}",
            xaxis_title="Thời gian (giờ)", yaxis_title="Nồng độ (mg/L)",
            height=420, template="plotly_white",
        )
        st.plotly_chart(fig_ef, width="stretch")

        st.markdown("#### Bảng Thông số Cá thể Ngoại (`estimatedIndividualParameters.txt`) & Xuất File Monolix")
        st.dataframe(ev["ebe_table"], hide_index=True, width="stretch")
        c_dl1, c_dl2, c_dl3, c_dl4 = st.columns(4)
        c_dl1.download_button("Tải predictions.csv", ev["diag"]["table"].to_csv(index=False), "external_predictions.csv", "text/csv", key="dl_ext_diag")
        c_dl2.download_button("Tải estimatedIndividualParameters.csv", ev["ebe_table"].to_csv(index=False), "external_individual_parameters.csv", "text/csv", key="dl_ext_ebe")
        if "monolix_csv" in ev:
            c_dl3.download_button("Tải external_data.csv (Monolix)", ev["monolix_csv"], "external_data.csv", "text/csv", key="dl_ext_mlx_csv")
        if "mlxtran_fixed" in ev:
            c_dl4.download_button("Xuất dự án Monolix (.mlxtran FIXED)", ev["mlxtran_fixed"], "external_validation_fixed.mlxtran", "text/plain", key="dl_ext_mlxtran")

    with t_m6:
        st.markdown("#### So sánh Đối đầu các Mô hình trên Tập Ngoại (External Model Comparison)")
        hist = st.session_state.get("ext_val_history", [])
        if hist:
            df_cmp = pd.DataFrame(hist).sort_values("External -2LL", ascending=True)
            st.dataframe(df_cmp, hide_index=True, width="stretch")
            if st.button("Xóa bảng so sánh lịch sử", key="btn_clear_ext_hist"):
                st.session_state["ext_val_history"] = []
                st.rerun()
        else:
            st.info("Chạy thẩm định ngoại cho nhiều mô hình khác nhau để so sánh trực tiếp tại đây.")


# ───────────────────────── ENTRY POINT TAB 8 ─────────────────────────
def render_external_validation_wizard(res, clinical_data, gof_figure, residuals_qq_figure, vpc_figure):
    """Entry point của Tab 8: Wizard 7 bước y hệt trình tự tạo dự án trong Monolix."""
    proj = _init_project_state(res, clinical_data)
    cur_step = int(st.session_state.get("ext_wizard_step", 1))
    max_reach = ep.reachable_step(proj)
    if cur_step > max_reach:
        cur_step = max_reach
        st.session_state["ext_wizard_step"] = cur_step

    _render_step_bar(proj, cur_step)
    st.markdown("---")

    if cur_step == 1:
        _render_step1_data(proj, res, clinical_data)
    elif cur_step == 2:
        _render_step2_column_roles(proj)
    elif cur_step == 3:
        _render_step3_structural_model(proj)
    elif cur_step == 4:
        _render_step4_covariates(proj)
    elif cur_step == 5:
        _render_step5_individual_model(proj)
    elif cur_step == 6:
        _render_step6_population_fixed(proj)
    else:
        _render_step7_scenario_and_results(proj, gof_figure, residuals_qq_figure, vpc_figure)

    # Hiển thị lỗi / cảnh báo gate của bước hiện tại + nút điều hướng Back / Next
    st.markdown("---")
    errs = _render_step_issues(proj, cur_step)
    c_nav1, c_nav2, c_nav3 = st.columns([1.2, 2.6, 1.2])
    if cur_step > 1:
        if c_nav1.button("← Bước trước", key=f"ext_wiz_prev_{cur_step}", use_container_width=True):
            st.session_state["ext_wizard_step"] = cur_step - 1
            st.rerun()
    c_nav2.markdown(
        f"<div style='text-align:center;color:#64748b;padding-top:6px;font-size:13px;'>"
        f"Bước {cur_step} / 7 — <b>{ep.STEP_LABELS[cur_step - 1]}</b></div>",
        unsafe_allow_html=True,
    )
    if cur_step < 7:
        if c_nav3.button(
            "Bước tiếp theo →",
            key=f"ext_wiz_next_{cur_step}",
            type="primary",
            disabled=bool(errs),
            use_container_width=True,
        ):
            st.session_state["ext_wizard_step"] = cur_step + 1
            st.rerun()
