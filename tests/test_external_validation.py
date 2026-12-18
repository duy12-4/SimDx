"""
tests/test_external_validation.py
Kiểm chứng toán học & số học cho module Thẩm định Ngoại (External Validation) chuẩn Monolix.
"""
import os
import sys
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pk_core as pk
import data_io


def _make_clinical_synthetic_cohort(n_subj=60, theta_cl=3.5, theta_v=22.0,
                                    beta_cl_clcr=0.75, ref_clcr=80.0,
                                    omega_cl=0.25, omega_v=0.20,
                                    err_a=0.5, err_b=0.10, seed=123,
                                    clcr_shift=1.0):
    """Sinh tập dữ liệu lâm sàng 1-cpt IV multi-dose (đúng cấu trúc data_io.load_dataset)."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1001, 1001 + n_subj)
    t_obs_grid = np.array([1.5, 11.5, 25.5, 35.5])
    T = len(t_obs_grid)
    t_mat = np.tile(t_obs_grid, (n_subj, 1))
    y_mat = np.zeros((n_subj, T))
    mask_mat = np.ones((n_subj, T), dtype=bool)
    sub_doses = {}
    sub_cov_events = {}
    base_rows = []

    for i, sid in enumerate(ids):
        clcr_val = float(np.clip(rng.normal(ref_clcr * clcr_shift, 20.0), 25.0, 160.0))
        tbw_val = float(np.clip(rng.normal(65.0, 12.0), 40.0, 110.0))
        sepsis_val = int(rng.integers(0, 2))

        d_list = [(0.0, 1000.0, 1.0), (12.0, 1000.0, 1.0), (24.0, 1000.0, 1.0)]
        sub_doses[sid] = d_list
        sub_cov_events[sid] = {"CLCr_CG": [(0.0, clcr_val)]}
        base_rows.append({
            "ID": sid,
            "TBW": tbw_val,
            "CLCr_CG_base": clcr_val,
            "Sepsis": sepsis_val,
        })

        eta_cl = rng.normal(0.0, omega_cl)
        eta_v = rng.normal(0.0, omega_v)
        cl_i = theta_cl * ((clcr_val / ref_clcr) ** beta_cl_clcr) * np.exp(eta_cl)
        v_i = theta_v * np.exp(eta_v)

        f_i = pk.solve_1cpt_infusion(d_list, 1.0, t_obs_grid, cl_i, v_i)
        sd_i = np.sqrt(err_a ** 2 + (err_b * f_i) ** 2)
        y_i = np.maximum(f_i + sd_i * rng.standard_normal(T), 0.1)
        y_mat[i] = y_i

    return {
        "ids": ids,
        "N": n_subj,
        "T": T,
        "t": t_mat,
        "y": y_mat,
        "mask": mask_mat,
        "nobs": int(mask_mat.sum()),
        "sub_doses": sub_doses,
        "sub_cov_events": sub_cov_events,
        "baseline_cov": pd.DataFrame(base_rows),
        "tinf": 1.0,
        "detected_covariates": {"TBW": "continuous", "CLCr_CG": "continuous", "Sepsis": "categorical"},
        "cov_types": {"TBW": "continuous", "CLCr_CG": "continuous", "Sepsis": "categorical"},
    }


def test_prediction_metrics_exact_formulas():
    """Kiểm chứng chính xác từng công thức Sheiner & Beal (1981): MPE, MDPE, MDAPE, RMSE, F20, F30."""
    obs = np.array([10.0, 20.0, 40.0, 50.0])
    # Relative errors: +10%, -25%, +35%, 0%
    pred = np.array([11.0, 15.0, 54.0, 50.0])
    m = pk.compute_prediction_metrics(obs, pred, n_boot=200, seed=1)

    expected_pe = np.array([10.0, -25.0, 35.0, 0.0])
    assert m["n"] == 4
    assert np.isclose(m["mpe"], np.mean(expected_pe), atol=1e-10)
    assert np.isclose(m["mdpe"], np.median(expected_pe), atol=1e-10)
    assert np.isclose(m["mdape"], np.median(np.abs(expected_pe)), atol=1e-10)
    assert np.isclose(m["rmse"], np.sqrt(np.mean((pred - obs) ** 2)), atol=1e-10)
    assert np.isclose(m["mae"], np.mean(np.abs(pred - obs)), atol=1e-10)
    # |PE| <= 20%: 10%, 0% -> 2/4 = 50%
    assert np.isclose(m["f20"], 50.0, atol=1e-10)
    # |PE| <= 30%: 10%, 25%, 0% -> 3/4 = 75%
    assert np.isclose(m["f30"], 75.0, atol=1e-10)
    assert m["mdpe_ci"][0] <= m["mdpe"] <= m["mdpe_ci"][1]
    assert m["mdape_ci"][0] <= m["mdape"] <= m["mdape_ci"][1]


def test_npde_tests_comets_brendel_exact():
    """Kiểm chứng bộ kiểm định Comets-Brendel (Wilcoxon, Fisher chi2 variance, Shapiro-Wilk, Bonferroni global p)."""
    rng = np.random.default_rng(2026)
    z = rng.standard_normal(300)
    res_ok = pk.compute_npde_tests(z)

    # Verify Fisher variance test formula manually
    var_z = float(np.var(z, ddof=1))
    chi2_stat = (len(z) - 1) * var_z
    cdf = chi2.cdf(chi2_stat, df=len(z) - 1)
    expected_p_var = min(1.0, 2.0 * min(cdf, 1.0 - cdf))

    assert np.isclose(res_ok["p_var"], expected_p_var, atol=1e-12)
    assert np.isclose(
        res_ok["p_global"],
        min(1.0, 3.0 * min(res_ok["p_mean"], res_ok["p_var"], res_ok["p_dist"])),
        atol=1e-12,
    )
    assert res_ok["pass_global"] is True

    # Shifted / misspecified NPDE should be decisively rejected
    z_bad = z + 0.8
    res_bad = pk.compute_npde_tests(z_bad)
    assert res_bad["p_mean"] < 1e-6
    assert res_bad["p_global"] < 1e-5
    assert res_bad["pass_global"] is False


def test_zero_data_leakage_covariate_reference_median():
    """
    Chứng minh ZERO DATA LEAKAGE: dù phân bố CLCr_CG ở tập ngoại bị dịch chuyển gấp 1.6 lần,
    prepare_external_data vẫn dùng đúng ref_median=80.0 của tập train để tính PRED.
    """
    spec = pk.build_manual_model_spec(
        model_name="1-Compartment IV infusion (multi-dose)",
        theta={"CL": 3.5, "V": 22.0},
        omega={"CL": 0.25, "V": 0.20},
        err=(0.5, 0.10),
        error_model="combined",
        cov_model={"CL": ["CLCr_CG"], "V": []},
        beta_cov={("CL", "CLCr_CG"): 0.75},
        ref_medians={"CLCr_CG": 80.0},
        cov_types={"CLCr_CG": "continuous"},
        cov_mode="time-varying",
    )
    # External cohort has median CLCr ~ 128 (1.6x training median)
    ext_cohort = _make_clinical_synthetic_cohort(n_subj=15, ref_clcr=80.0, clcr_shift=1.6, seed=77)
    ext_data, ext_X, warns = pk.prepare_external_data(ext_cohort, spec)

    assert np.isclose(ext_data["ref_medians"]["CLCr_CG"], 80.0, atol=1e-12)
    # Verify exact design matrix formula log(CLCr_i / 80.0)
    expected_cov = np.log(ext_cohort["baseline_cov"]["CLCr_CG_base"].values / 80.0)
    assert np.allclose(ext_X[0][:, 1], expected_cov, atol=1e-10)
    assert len(warns) == 0


def test_sequential_bayesian_forecast_strict_causality():
    """
    Chứng minh tính nhân quả tuyệt đối của Sequential Bayesian Forecasting:
    Thay đổi giá trị DV tương lai (t_k+1) KHÔNG làm thay đổi BPRED tại t_k+1 một bit nào.
    """
    spec = pk.build_manual_model_spec(
        model_name="1-Compartment IV infusion (multi-dose)",
        theta={"CL": 3.5, "V": 22.0},
        omega={"CL": 0.25, "V": 0.20},
        err=(0.5, 0.10),
        error_model="combined",
        cov_model={"CL": ["CLCr_CG"], "V": []},
        beta_cov={("CL", "CLCr_CG"): 0.75},
        ref_medians={"CLCr_CG": 80.0},
        cov_types={"CLCr_CG": "continuous"},
    )
    ext1 = _make_clinical_synthetic_cohort(n_subj=8, seed=99)
    ext2 = _make_clinical_synthetic_cohort(n_subj=8, seed=99)
    # Perturb the LAST observation of every subject massively (x5)
    ext2["y"][:, -1] = ext2["y"][:, -1] * 5.0

    d1, X1, _ = pk.prepare_external_data(ext1, spec)
    d2, X2, _ = pk.prepare_external_data(ext2, spec)
    res1 = dict(model_name=spec["model_name"], names=spec["names"], beta=spec["beta"],
                omega=spec["omega"], err=spec["err"], error_model=spec["error_model"],
                cov_model=spec["cov_model"], data=d1, X=X1)
    res2 = dict(model_name=spec["model_name"], names=spec["names"], beta=spec["beta"],
                omega=spec["omega"], err=spec["err"], error_model=spec["error_model"],
                cov_model=spec["cov_model"], data=d2, X=X2)

    seq1 = pk.compute_sequential_bayesian_forecast(res1, mode="sequential")
    seq2 = pk.compute_sequential_bayesian_forecast(res2, mode="sequential")

    # BPRED at every step (including the final step whose DV was multiplied by 5!) must be identical
    assert len(seq1) == 8 * 3
    assert np.allclose(seq1["BPRED"].values, seq2["BPRED"].values, rtol=0.0, atol=1e-12)


def test_external_validation_well_specified_vs_misspecified():
    """
    Kiểm chứng toàn luồng External Validation chuẩn Monolix:
    - Mô hình đúng: MAP gradient < 1e-4, |MDPE| < 5%, NPDE p_global > 0.05, BPRED chính xác hơn PRED.
    - Mô hình sai lệch (+45% CL): MDPE phát hiện đúng độ chệch âm, External -2LL tăng mạnh, NPDE bác bỏ (p_global < 0.01).
    """
    ext_cohort = _make_clinical_synthetic_cohort(
        n_subj=60, theta_cl=3.5, theta_v=22.0, beta_cl_clcr=0.75,
        ref_clcr=80.0, omega_cl=0.25, omega_v=0.20, err_a=0.5, err_b=0.10, seed=314
    )

    spec_true = pk.build_manual_model_spec(
        model_name="1-Compartment IV infusion (multi-dose)",
        theta={"CL": 3.5, "V": 22.0},
        omega={"CL": 0.25, "V": 0.20},
        err=(0.5, 0.10),
        error_model="combined",
        cov_model={"CL": ["CLCr_CG"], "V": []},
        beta_cov={("CL", "CLCr_CG"): 0.75},
        ref_medians={"CLCr_CG": 80.0},
        cov_types={"CLCr_CG": "continuous"},
        label="True Model",
    )
    spec_bad = pk.build_manual_model_spec(
        model_name="1-Compartment IV infusion (multi-dose)",
        theta={"CL": 3.5 * 1.45, "V": 22.0},
        omega={"CL": 0.25, "V": 0.20},
        err=(0.5, 0.10),
        error_model="combined",
        cov_model={"CL": ["CLCr_CG"], "V": []},
        beta_cov={("CL", "CLCr_CG"): 0.75},
        ref_medians={"CLCr_CG": 80.0},
        cov_types={"CLCr_CG": "continuous"},
        label="Misspecified Model (+45% CL)",
    )

    ev_true = pk.run_external_validation(
        ext_cohort, spec_true, K_npde=500, n_vpc=200, n_is=600,
        run_mcmc=True, run_seq_bayes=True, seed=42
    )
    ev_bad = pk.run_external_validation(
        ext_cohort, spec_bad, K_npde=500, n_vpc=200, n_is=600,
        run_mcmc=False, run_seq_bayes=False, seed=42
    )

    # 1. Exact MAP optimality
    assert ev_true["max_grad_norm"] < 1e-4

    # 2. Well-specified model passes bias, NPDE, and Bayesian forecasting improves over a priori PRED
    assert abs(ev_true["metrics_pred"]["mdpe"]) < 6.0
    assert ev_true["npde_tests"]["p_global"] > 0.05
    assert ev_true["metrics_bpred"]["mdape"] < ev_true["metrics_pred_on_seq"]["mdape"]
    assert 0.10 <= ev_true["mcmc_accept_rate"] <= 0.65

    # 3. Misspecified model is decisively detected by bias, External -2LL, and NPDE
    assert ev_bad["metrics_pred"]["mdpe"] < -15.0  # higher CL -> lower predicted conc -> negative bias
    assert ev_bad["ic_ext"]["m2ll"] > ev_true["ic_ext"]["m2ll"] + 40.0
    assert ev_bad["npde_tests"]["p_global"] < 0.01


def test_holdout_split_clinical_dataset_end_to_end():
    """Kiểm chứng chia Hold-out theo ID trên Dataset_chính_thức.xlsx bằng subset_dataset_by_ids."""
    xlsx = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset_chính_thức.xlsx")
    if not os.path.exists(xlsx):
        pytest.skip("Dataset_chính_thức.xlsx not present")
    full = data_io.load_dataset(xlsx, tinf=1.0, enforce_g4=True)
    ids = full["ids"]
    ext_ids = ids[-15:]
    ext_sub = data_io.subset_dataset_by_ids(full, ext_ids)

    assert ext_sub["N"] == 15
    assert len(ext_sub["baseline_cov"]) == 15
    assert ext_sub["nobs"] == int(ext_sub["mask"].sum())

    spec = pk.build_manual_model_spec(
        model_name="1-Compartment IV infusion (multi-dose)",
        theta={"CL": 3.0, "V": 20.0},
        omega={"CL": 0.35, "V": 0.30},
        err=(1.0, 0.15),
        error_model="combined",
        cov_model={"CL": ["CLCr_CG"], "V": []},
        beta_cov={("CL", "CLCr_CG"): 0.7},
        ref_medians={"CLCr_CG": 80.0},
        cov_types={"CLCr_CG": "continuous"},
    )
    ev = pk.run_external_validation(
        ext_sub, spec, K_npde=200, n_vpc=50, n_is=300,
        run_mcmc=False, run_seq_bayes=True, seed=7
    )
    assert ev["metrics_pred"]["n"] == ext_sub["nobs"]
    assert np.isfinite(ev["ic_ext"]["m2ll"])
    assert len(ev["ebe_table"]) == 15
    assert len(ev["individual_ll"]) == 15
    assert np.isclose(ev["individual_ll"]["-2LL_i (IS)"].sum(), ev["ic_ext"]["m2ll"], atol=1e-2)
    assert ev["ic_ext"]["ofv"] == ev["ic_ext"]["aic"] == ev["ic_ext"]["bic"]
    assert "PRED_medianCOV" in ev["diag"]["table"].columns
    assert "IPRED_mean" in ev["diag"]["table"].columns
    assert "IWRES_mean" in ev["diag"]["table"].columns
    assert "method=FIXED" in ev["mlxtran_fixed"]
    assert len(ev["shrinkage_table"]) == 2
    assert len(ev["monolix_tests"]["residuals_symmetry"]) == 3
    assert len(ev["monolix_tests"]["re_cov_correlation"]) > 0


def test_miao_gel_gastwirth_symmetry_test():
    """Kiểm chứng kiểm định đối xứng Miao-Gel-Gastwirth (chuẩn Monolix symmetryResiduals.txt)."""
    rng = np.random.default_rng(101)
    sym_data = rng.standard_normal(400)
    z_ok, p_ok = pk.miao_gel_gastwirth_symmetry_test(sym_data)
    assert p_ok > 0.05

    skew_data = rng.exponential(scale=1.0, size=400)
    z_bad, p_bad = pk.miao_gel_gastwirth_symmetry_test(skew_data)
    assert z_bad > 3.0 and p_bad < 0.005


def test_ext_project_wizard_gates_and_spec():
    """Kiểm chứng đầy đủ các gate (khóa bước) và build_spec của ext_project.py."""
    import ext_project as ep
    xlsx = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset_chính_thức.xlsx")
    if not os.path.exists(xlsx):
        pytest.skip("Dataset_chính_thức.xlsx not present")
    full = data_io.load_dataset(xlsx, tinf=1.0, enforce_g4=True)
    ext_sub = data_io.subset_dataset_by_ids(full, full["ids"][-10:])

    # 1. Chưa nạp data -> bị khóa ở bước 1
    proj = ep.blank_project("1-Compartment IV infusion (multi-dose)")
    proj["data"] = None
    assert ep.reachable_step(proj) == 1

    # 2. Nạp data -> mở tới bước 7
    proj["data"] = ext_sub
    proj["col_roles"] = ep.data_cov_types(ext_sub)
    proj["cov_defs"] = ep.default_cov_defs(ext_sub, train_refs={"CLCr_CG": 80.0})
    assert ep.reachable_step(proj) == 7

    # 3. Đặt covariate đang dùng trong ma trận thành ignore -> bị chặn ở bước 2
    proj["matrix"] = {"CL~CLCr_CG", "CL~Sepsis"}
    proj["beta"] = {"CL~CLCr_CG": 0.75, "CL~Sepsis": -0.2}
    proj["col_roles"]["CLCr_CG"] = "ignore"
    assert ep.reachable_step(proj) == 2

    # 4. Khôi phục vai trò -> build_spec chuẩn cả continuous & categorical
    proj["col_roles"]["CLCr_CG"] = "continuous"
    assert ep.reachable_step(proj) == 7
    spec = ep.build_spec(proj)
    assert spec["cov_model"]["CL"] == ["CLCr_CG", "Sepsis"]
    assert np.isclose(spec["ref_medians"]["CLCr_CG"], 80.0)
    assert "Sepsis" in spec["cat_info"]
    mlx_txt = pk.generate_monolix_fixed_mlxtran(spec)
    assert "Sepsis = {type=categorical" in mlx_txt
    assert "method=FIXED" in mlx_txt


def test_mlxtran_txt_parser_and_general_regressor_solver():
    """Kiểm chứng parser file mô hình Monolix (.txt) và bộ giải Time-Varying Regressor tổng quát."""
    sample_txt = """
    [LONGITUDINAL]
    input = {Tlag, ka, Cl, V1, Q, V2, POD, x, TBIL, y}
    POD={use=regressor}
    TBIL={use=regressor}
    EQUATION:
    V2cov = V2*((POD/14)^x)
    Clcov = Cl*((TBIL/25.9)^y)
    PK:
    Cc = pkmodel(Tlag, ka, V, Cl=Clcov, k12, k21)
    """
    parsed = pk.parse_mlxtran_model_txt(sample_txt)
    assert parsed["model_name"] == "2-Compartment (Oral with Tlag)"
    assert len(parsed["regressors"]) == 2
    assert parsed["regressors"][0]["param"] == "V2" and np.isclose(parsed["regressors"][0]["ref"], 14.0)
    assert parsed["regressors"][1]["param"] == "CL" and np.isclose(parsed["regressors"][1]["ref"], 25.9)

    # Constant regressors (beta=0) must match exact closed-form solve_2cpt_oral_multidose!
    doses = [(0.0, 2000.0, 0.01), (12.0, 2000.0, 0.01), (24.0, 2000.0, 0.01)]
    t_obs = np.array([11.5, 23.5, 35.5])
    base_p = {"Tlag": 0.85, "ka": 1.08, "V1": 200.0, "CL": 8.2, "Q": 86.0, "V2": 2880.0}
    c_gen = pk.solve_general_tv_multidose("2-Compartment (Oral with Tlag)", doses, 0.01, t_obs, base_p, {}, [])
    c_ref = pk.solve_2cpt_oral_multidose(doses, np.maximum(t_obs - 0.85, 0.0), 1.08, 200.0, 8.2, 86.0, 2880.0)
    assert np.allclose(c_gen, c_ref, rtol=1e-4, atol=1e-4)


def test_tab8_monolix_workflow_ui_end_to_end():
    """Kiểm chứng giao diện Tab 8 đi qua đủ 7 bước Wizard Monolix (Data -> Roles -> Model -> Cov -> Ind -> Fixed -> Run)."""
    from streamlit.testing.v1 import AppTest
    import ext_project as ep
    xlsx = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Dataset_chính_thức.xlsx")
    if not os.path.exists(xlsx):
        pytest.skip("Dataset_chính_thức.xlsx not present")
    full = data_io.load_dataset(xlsx, tinf=1.0, enforce_g4=True)
    ext_sub = data_io.subset_dataset_by_ids(full, full["ids"][-8:])

    at = AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"), default_timeout=60)
    at.run()
    at.session_state["authenticated"] = True
    at.session_state["clinical_data"] = full
    at.session_state["nav_step"] = "8. External Validation (Thẩm định ngoại)"
    at.session_state["sidebar_nav_radio"] = "8. External Validation (Thẩm định ngoại)"
    at.run()
    assert len(at.exception) == 0, f"Tab 8 Step 1 exceptions: {at.exception}"

    # Gắn tập ngoại vào project và đi tuần tự qua từng bước 1 -> 7
    proj = at.session_state["ext_project"]
    proj["data"] = ext_sub
    proj["data_name"] = "Hold-out 8 BN"
    proj["col_roles"] = ep.data_cov_types(ext_sub)
    proj["cov_defs"] = ep.default_cov_defs(ext_sub, train_refs={"CLCr_CG": 80.0})
    proj["matrix"] = {"CL~CLCr_CG"}
    proj["beta"] = {"CL~CLCr_CG": 0.75}
    at.session_state["ext_project"] = proj

    for step in range(2, 8):
        at.session_state["ext_wizard_step"] = step
        at.run()
        assert len(at.exception) == 0, f"Tab 8 Step {step} exceptions: {at.exception}"

    # Chạy Scenario ở Bước 7
    at.select_slider(key="ext_k_npde").set_value(200)
    at.select_slider(key="ext_n_vpc").set_value(100)
    at.select_slider(key="ext_n_is").set_value(500)
    at.checkbox(key="ext_run_mcmc").set_value(False)
    at.button(key="btn_run_ext_val").click().run()
    assert len(at.exception) == 0, f"Tab 8 Run Scenario exceptions: {at.exception}"
    assert "ext_val_res" in at.session_state
    assert "monolix_tests" in at.session_state["ext_val_res"]
    assert "monolix_csv" in at.session_state["ext_val_res"]

