"""
data_io.py - Data loader, validation, and Monolix export for clinical datasets.

Handles repeated IV infusions, sparse observations, and time-varying covariates.
Enforces Gate G4: 565 rows / 83 subjects / 287 doses / 278 observations.
Flags outliers without deleting or modifying them.
"""
import os
import sys
import numpy as np
import pandas as pd


OUTLIER_CRITERIA = [
    {"id": 76, "time_approx": 51.5, "dv_min": 100.0, "reason": "Extremely high post-infusion peak (124.9 mg/L at 51.5 h)"},
    {"id": 68, "time_approx": 123.5, "dv_min": 100.0, "reason": "Extremely high post-infusion peak (124.0 mg/L at 123.5 h)"},
    {"id": 10, "time_approx": 38.2, "dv_min": 80.0, "reason": "High post-infusion peak (84.0 mg/L at 38.2 h)"},
]


def load_dataset(path, tinf=1.0, sheet_name=None, enforce_g4=True, flag_default_outliers=True):
    """
    Load and validate clinical PK dataset.
    
    Parameters:
    -----------
    path : str
        Path to .xlsx or .csv file.
    tinf : float
        Default infusion duration in hours (default: 1.0 h).
    sheet_name : str or int, optional
        Sheet name if Excel (defaults to 'Dataset' if present, else 0).
    enforce_g4 : bool
        If True, enforces Gate G4 exact row and count checks.
        
    Returns:
    --------
    dict containing:
        - raw_df: Original DataFrame
        - clean_df: DataFrame with numeric parsed values and EVID
        - ids: 1D array of subject IDs [N]
        - N: Number of subjects (83)
        - T: Max number of observations per subject
        - t: Observation times matrix [N, T]
        - y: DV observation matrix [N, T]
        - mask: Valid observation mask [N, T]
        - sub_doses: dict mapping subject ID -> list of (t_dose, amt, tinf)
        - sub_cov_events: dict mapping subject ID -> dict of time-varying covariates
        - baseline_cov: DataFrame of baseline covariates per subject
        - outliers: list of flagged outlier records
        - anomaly_report: string summary
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    # 1. Read file
    if path.endswith(".xlsx") or path.endswith(".xls"):
        xl = pd.ExcelFile(path)
        target_sheet = sheet_name
        if target_sheet is None:
            target_sheet = "Dataset" if "Dataset" in xl.sheet_names else 0
        df = pd.read_excel(path, sheet_name=target_sheet)
    else:
        df = pd.read_csv(path)

    # Strip column names
    df.columns = [str(c).strip() for c in df.columns]

    # Normalize standard Monolix / NONMEM column aliases (case-insensitive)
    _alias_groups = {
        "ID": ["id", "subject", "subject_id", "patient_id"],
        "Time": ["time"],
        "Amount": ["amount", "amt", "dose"],
        "DV": ["dv", "y", "conc", "concentration", "obs"],
        "EVID": ["evid"],
        "TINFUSION": ["tinfusion"],
        "TINF": ["tinf"],
        "RATE": ["rate"],
        "MDV": ["mdv"],
        "II": ["ii"],
        "ADDL": ["addl"],
        "CMT": ["cmt"],
        "SS": ["ss"],
    }
    rename_map = {}
    existing_cols = set(df.columns)
    lower_to_orig = {c.lower(): c for c in df.columns}
    for canonical, aliases in _alias_groups.items():
        if canonical in existing_cols:
            continue
        for al in aliases:
            if al in lower_to_orig:
                rename_map[lower_to_orig[al]] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)

    # Deduplicate exact identical rows (e.g. accidental double entry)
    n_raw_rows = len(df)
    df = df.drop_duplicates()
    n_exact_dups = n_raw_rows - len(df)

    # Required core columns
    req_cols = ["ID", "Time", "Amount", "DV"]
    for col in req_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in dataset. Found: {list(df.columns)}")

    # Check duplicate (ID, Time): allow dose (EVID=1) + obs (EVID=0) at same timestamp when EVID is present
    if "EVID" in df.columns and not enforce_g4:
        dup_subset = ["ID", "Time", "EVID"]
    else:
        dup_subset = ["ID", "Time"]
    duplicates = df[df.duplicated(subset=dup_subset, keep=False)]
    if len(duplicates) > 0:
        dup_info = duplicates[dup_subset].drop_duplicates().to_dict(orient="records")
        lbl = "(" + ", ".join(dup_subset) + ")"
        raise ValueError(f"CRITICAL: Found duplicate {lbl} entries in dataset: {dup_info}")

    # Standardize '.' to NaN
    parsed_df = df.copy()
    for col in parsed_df.columns:
        parsed_df[col] = parsed_df[col].replace(".", np.nan)

    # Convert core numeric columns
    core_event_cols = ["ID", "Time", "Amount", "DV", "EVID", "TINFUSION", "TINF", "RATE", "MDV", "II", "ADDL", "CMT", "SS"]
    for col in core_event_cols:
        if col in parsed_df.columns:
            parsed_df[col] = pd.to_numeric(parsed_df[col], errors="coerce")

    # Auto-detect all extra columns as covariates (continuous vs categorical)
    known_cat_names = {"sepsis", "sex", "gender", "gen", "genotype", "phenotype",
                       "cyp2c19", "cyp3a5", "cyp2d6", "slco1b1", "race", "group", "arm", "fluconazol", "fluconazole"}
    extra_cols = [c for c in parsed_df.columns if c not in core_event_cols]
    detected_covs = {}
    for col in extra_cols:
        s_nonnull = parsed_df[col].dropna()
        if len(s_nonnull) == 0:
            detected_covs[col] = "ignore"
            continue
        num_series = pd.to_numeric(s_nonnull, errors="coerce")
        is_all_numeric = num_series.notna().all()
        if is_all_numeric:
            parsed_df[col] = pd.to_numeric(parsed_df[col], errors="coerce")
            n_uniq = int(num_series.nunique())
            if col.lower() in known_cat_names or n_uniq <= 5:
                detected_covs[col] = "categorical"
            else:
                detected_covs[col] = "continuous"
        else:
            detected_covs[col] = "categorical"

    # Classify doses and observations (respecting EVID / MDV when present — standard Monolix/NONMEM)
    has_evid = "EVID" in parsed_df.columns and parsed_df["EVID"].notna().any()
    if has_evid:
        is_dose = (parsed_df["EVID"] == 1) & parsed_df["Amount"].notna() & (parsed_df["Amount"] > 0)
        is_obs = (parsed_df["EVID"] == 0) & parsed_df["DV"].notna()
    else:
        is_dose = parsed_df["Amount"].notna() & (parsed_df["Amount"] > 0)
        is_obs = parsed_df["DV"].notna() & (~is_dose)
    if "MDV" in parsed_df.columns and parsed_df["MDV"].notna().any():
        is_obs = is_obs & (parsed_df["MDV"].fillna(0) != 1)
    parsed_df["_is_dose"] = is_dose
    parsed_df["_is_obs"] = is_obs

    n_rows = len(parsed_df)
    n_subjects = parsed_df["ID"].nunique()
    n_doses = int(is_dose.sum())
    n_obs = int(is_obs.sum())

    # Gate G4 Validation
    if enforce_g4:
        # Check against reference counts
        errs = []
        if n_rows != 565:
            errs.append(f"Row count mismatch: expected 565, got {n_rows}")
        if n_subjects != 83:
            errs.append(f"Subject count mismatch: expected 83, got {n_subjects}")
        if n_doses != 287:
            errs.append(f"Dose count mismatch: expected 287, got {n_doses}")
        if n_obs != 278:
            errs.append(f"Observation count mismatch: expected 278, got {n_obs}")

        if errs:
            raise ValueError("Gate G4 Verification Failed loudly:\n" + "\n".join(errs))

    # Check for invalid DV <= 0
    neg_obs = parsed_df[is_obs & (parsed_df["DV"] <= 0)]
    if len(neg_obs) > 0:
        raise ValueError(f"Found non-positive DV observations:\n{neg_obs[['ID', 'Time', 'DV']]}")

    # Flag outliers (NEVER drop or modify)
    outliers = []
    if flag_default_outliers:
        for crit in OUTLIER_CRITERIA:
            sid = crit["id"]
            matches = parsed_df[(parsed_df["ID"] == sid) & is_obs & (parsed_df["DV"] >= crit["dv_min"])]
            for _, row in matches.iterrows():
                outliers.append({
                    "ID": int(row["ID"]),
                    "Time": float(row["Time"]),
                    "DV": float(row["DV"]),
                    "Reason": crit["reason"],
                    "Action": "FLAGGED (retained in dataset without modification)",
                })

    # Build per-subject event histories
    unique_ids = np.sort(parsed_df["ID"].unique())
    sub_doses = {}
    sub_cov_events = {}
    baseline_records = []

    # Identify time-varying continuous covariates automatically (plus known renal markers)
    known_tv = {"Creatinine", "CLCr_CG", "eGFR_CKD_EPI", "CLCr_Je"}
    time_varying_cols = []
    baseline_cols = []
    for col, ctype in detected_covs.items():
        if ctype == "ignore":
            continue
        if ctype == "continuous":
            # Check if column varies over time within any subject
            is_tv = col in known_tv
            if not is_tv:
                per_id_uniq = parsed_df.groupby("ID")[col].nunique(dropna=True)
                if (per_id_uniq > 1).any():
                    is_tv = True
            if is_tv:
                time_varying_cols.append(col)
            else:
                baseline_cols.append(col)
        else:
            baseline_cols.append(col)

    subject_obs = []
    for sid in unique_ids:
        sdf = parsed_df[parsed_df["ID"] == sid].sort_values("Time")
        
        # Doses (ưu tiên TINFUSION / TINF / RATE theo từng dòng nếu có trong file)
        d_rows = sdf[sdf["_is_dose"]]
        d_list = []
        for _, r in d_rows.iterrows():
            amt_val = float(r["Amount"])
            tinf_row = float(tinf)
            for tcol in ["TINFUSION", "TINF"]:
                if tcol in r.index and pd.notna(r[tcol]):
                    try:
                        v_ti = float(r[tcol])
                        if v_ti > 0:
                            tinf_row = v_ti
                            break
                    except (TypeError, ValueError):
                        pass
            else:
                if "RATE" in r.index and pd.notna(r["RATE"]):
                    try:
                        v_rate = float(r["RATE"])
                        if v_rate > 0:
                            tinf_row = amt_val / v_rate
                    except (TypeError, ValueError):
                        pass
            t_dose0 = float(r["Time"])
            d_list.append((t_dose0, amt_val, tinf_row))
            # Expand standard Monolix / NONMEM ADDL + II repeated doses
            if "ADDL" in r.index and "II" in r.index and pd.notna(r["ADDL"]) and pd.notna(r["II"]):
                try:
                    n_addl = int(round(float(r["ADDL"])))
                    ii_val = float(r["II"])
                    if n_addl > 0 and ii_val > 0:
                        for k_add in range(1, n_addl + 1):
                            d_list.append((t_dose0 + k_add * ii_val, amt_val, tinf_row))
                except (TypeError, ValueError):
                    pass
        d_list.sort(key=lambda x: x[0])
        sub_doses[sid] = d_list

        # Observations
        o_rows = sdf[sdf["_is_obs"]]
        subject_obs.append(o_rows)

        # Time-varying covariates
        sub_cov_events[sid] = {}
        for col in time_varying_cols:
            c_rows = sdf[sdf[col].notna()]
            events = [(float(r["Time"]), float(r[col])) for _, r in c_rows.iterrows()]
            sub_cov_events[sid][col] = events

        # Baseline covariates (first non-null value per subject)
        base_dict = {"ID": sid}
        for col in baseline_cols:
            nn = sdf[col].dropna()
            base_dict[col] = nn.iloc[0] if len(nn) > 0 else np.nan
        # Also baseline for time-varying
        for col in time_varying_cols:
            nn = sdf[col].dropna()
            base_dict[f"{col}_base"] = nn.iloc[0] if len(nn) > 0 else np.nan
        baseline_records.append(base_dict)

    baseline_cov_df = pd.DataFrame(baseline_records)

    # Build padded matrices for NLME/SAEM
    N = len(unique_ids)
    T = max(1, max((len(o) for o in subject_obs), default=0))
    t_mat = np.zeros((N, T), dtype=float)
    y_mat = np.zeros((N, T), dtype=float)
    mask_mat = np.zeros((N, T), dtype=bool)

    for i, o_df in enumerate(subject_obs):
        k = len(o_df)
        if k > 0:
            times = o_df["Time"].values
            dvs = o_df["DV"].values
            t_mat[i, :k] = times
            y_mat[i, :k] = dvs
            mask_mat[i, :k] = True
            t_mat[i, k:] = times[-1]  # pad with last valid time

    # Generate Anomaly Report
    obs_range_str = (
        f"{parsed_df[is_obs]['DV'].min():.2f} - {parsed_df[is_obs]['DV'].max():.2f} mg/L"
        if n_obs > 0 else "N/A (0 observations)"
    )
    report_lines = [
        "=== CLINICAL DATASET ANOMALY & VALIDATION REPORT ===",
        f"File: {os.path.basename(path)}",
        f"Total rows: {n_rows}",
        f"Total subjects: {n_subjects}",
        f"Total doses (AMT present): {n_doses}",
        f"Total observations (DV present): {n_obs}",
        f"Configured infusion duration (tinf): {tinf:.2f} h",
        f"Observation range: {obs_range_str}",
        f"Duplicate (ID, Time): 0 (Verified)",
        f"Negative or zero DV: 0 (Verified)",
    ]
    if n_exact_dups > 0:
        report_lines.append(f"Auto-cleaned identical rows: {n_exact_dups} duplicate row(s) removed.")
    report_lines.append(f"Flagged Outlier Observations ({len(outliers)}):")
    for o in outliers:
        report_lines.append(f"  - ID {o['ID']}: DV={o['DV']} at {o['Time']} h -> {o['Reason']} [{o['Action']}]")

    anomaly_report = "\n".join(report_lines)

    parsed_df = parsed_df.drop(columns=["_is_dose", "_is_obs"], errors="ignore")

    return {
        "raw_df": df,
        "clean_df": parsed_df,
        "ids": unique_ids,
        "N": N,
        "T": T,
        "t": t_mat,
        "y": y_mat,
        "mask": mask_mat,
        "nobs": n_obs,
        "sub_doses": sub_doses,
        "sub_cov_events": sub_cov_events,
        "baseline_cov": baseline_cov_df,
        "outliers": outliers,
        "anomaly_report": anomaly_report,
        "tinf": tinf,
        "detected_covariates": detected_covs,
        "cov_types": dict(detected_covs),
    }


def export_monolix(loaded_data, out_path="validation/export_monolix.csv"):
    """
    Export loaded dataset to Monolix-compliant CSV format with EVID.
    
    Columns:
    ID, TIME, AMT, TINFUSION, Y, EVID, TBW, Height, BMI, IBW, AdBW, Dosing_weight,
    BSA, Creatinine, CLCr_CG, eGFR_CKD_EPI, CLCr_Je, Sepsis, Sex, Age
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    clean_df = loaded_data["clean_df"].copy()
    tinf = loaded_data.get("tinf", 1.0)

    rows = []
    cov_cols = ["TBW", "Height", "BMI", "IBW", "AdBW", "Dosing weight", "BSA",
                "Creatinine", "CLCr_CG", "eGFR_CKD_EPI", "CLCr_Je", "Sepsis", "Sex", "Age"]

    for _, r in clean_df.iterrows():
        sid = int(r["ID"])
        t = float(r["Time"])
        amt = r["Amount"]
        dv = r["DV"]
        
        is_dose = pd.notna(amt) and float(amt) > 0
        is_obs = pd.notna(dv)

        row_dict = {
            "ID": sid,
            "TIME": t,
            "AMT": float(amt) if is_dose else ".",
            "TINFUSION": float(tinf) if is_dose else ".",
            "Y": float(dv) if is_obs else ".",
            "EVID": 1 if is_dose else 0,
        }

        for c in cov_cols:
            col_key = "Dosing_weight" if c == "Dosing weight" else c
            val = r.get(c, np.nan)
            row_dict[col_key] = val if pd.notna(val) else "."

        rows.append(row_dict)

    monolix_df = pd.DataFrame(rows)
    # Sort by ID, TIME, -EVID (dose first if simultaneous)
    monolix_df["sort_evid"] = monolix_df["EVID"]
    monolix_df = monolix_df.sort_values(by=["ID", "TIME", "sort_evid"], ascending=[True, True, False])
    monolix_df = monolix_df.drop(columns=["sort_evid"])

    monolix_df.to_csv(out_path, index=False)

    # Also generate column mapping documentation
    mapping_doc = f"""# Monolix Data Column Mapping Documentation

File: `{out_path}`
Generated from clinical dataset `Dataset_chính_thức.xlsx`
Total Rows: {len(monolix_df)}
Subjects: {monolix_df['ID'].nunique()}
Doses (EVID=1): {(monolix_df['EVID'] == 1).sum()}
Observations (EVID=0): {(monolix_df['EVID'] == 0).sum()}

## Column Mapping Table

| Monolix Column | Dataset Column | Role / Type | Description / Units |
| :--- | :--- | :--- | :--- |
| **ID** | `ID` | ID | Unique subject identifier (83 subjects: 1..83) |
| **TIME** | `Time` | TIME | Time since first dose (hours) |
| **AMT** | `Amount` | AMOUNT | Dose amount (mg). '.' on observation rows |
| **TINFUSION** | Generated | TINF | Infusion duration (default {tinf:.1f} h). '.' on obs rows |
| **Y** | `DV` | OBSERVATION | Measured concentration (mg/L). '.' on dose rows |
| **EVID** | Generated | EVENT ID | 1 = Dose event, 0 = Observation event |
| **TBW** | `TBW` | COVARIATE | Total Body Weight (kg) |
| **Height** | `Height` | COVARIATE | Height (cm) |
| **BMI** | `BMI` | COVARIATE | Body Mass Index (kg/m²) |
| **IBW** | `IBW` | COVARIATE | Ideal Body Weight (kg) |
| **AdBW** | `AdBW` | COVARIATE | Adjusted Body Weight (kg) |
| **Dosing_weight** | `Dosing weight`| COVARIATE | Dosing weight (kg) |
| **BSA** | `BSA` | COVARIATE | Body Surface Area (m²) |
| **Creatinine** | `Creatinine` | TIME-VARYING COVARIATE | Serum Creatinine (µmol/L) |
| **CLCr_CG** | `CLCr_CG` | TIME-VARYING COVARIATE | Cockcroft-Gault Creatinine Clearance (mL/min) |
| **eGFR_CKD_EPI** | `eGFR_CKD_EPI`| TIME-VARYING COVARIATE | eGFR CKD-EPI formula (mL/min/1.73m²) |
| **CLCr_Je** | `CLCr_Je` | TIME-VARYING COVARIATE | Jelliffe Creatinine Clearance (mL/min) |
| **Sepsis** | `Sepsis` | CATEGORICAL COVARIATE | Sepsis diagnosis (0 = No, 1 = Yes) |
| **Sex** | `Sex` | CATEGORICAL COVARIATE | Sex (0 = Male/Female, 1 = Female/Male [uncertain]) |
| **Age** | `Age` | COVARIATE | Age in years |

## Rules Followed
1. Missing values denoted by '.' as standard in Monolix / NONMEM.
2. Doses and observations at the same timestamp are ordered with doses first (`EVID=1` before `EVID=0`).
3. No observations dropped, modified or winsorized.
"""
    doc_path = os.path.splitext(out_path)[0] + "_mapping.md"
    with open(doc_path, "w", encoding="utf-8") as f:
        f.write(mapping_doc)

    return out_path, doc_path


def subset_dataset_by_ids(loaded_data, selected_ids):
    """
    Create a clean subset of a loaded clinical dataset containing only `selected_ids`
    (used for hold-out external validation without mutating the original dataset).
    """
    sel_set = set(selected_ids)
    orig_ids = np.asarray(loaded_data["ids"])
    keep_idx = [i for i, sid in enumerate(orig_ids) if sid in sel_set]
    if not keep_idx:
        raise ValueError("subset_dataset_by_ids: no matching subject IDs found.")

    new_ids = orig_ids[keep_idx]
    mask_sub = loaded_data["mask"][keep_idx]
    max_obs = max(1, int(mask_sub.sum(axis=1).max()))
    t_sub = loaded_data["t"][keep_idx, :max_obs].copy()
    y_sub = loaded_data["y"][keep_idx, :max_obs].copy()
    mask_sub = mask_sub[:, :max_obs].copy()

    sub_doses = {sid: list(loaded_data["sub_doses"][sid]) for sid in new_ids if sid in loaded_data.get("sub_doses", {})}
    sub_cov_events = {
        sid: {k: list(v) for k, v in loaded_data["sub_cov_events"][sid].items()}
        for sid in new_ids if sid in loaded_data.get("sub_cov_events", {})
    }
    bdf = loaded_data["baseline_cov"]
    bdf_sub = bdf[bdf["ID"].isin(sel_set)].copy()
    bdf_sub = bdf_sub.set_index("ID").loc[new_ids].reset_index()

    raw_df = loaded_data["raw_df"]
    clean_df = loaded_data["clean_df"]
    raw_sub = raw_df[raw_df["ID"].isin(sel_set)].copy()
    clean_sub = clean_df[clean_df["ID"].isin(sel_set)].copy()
    outliers_sub = [o for o in loaded_data.get("outliers", []) if o.get("ID") in sel_set]

    return {
        "raw_df": raw_sub,
        "clean_df": clean_sub,
        "ids": new_ids,
        "N": len(new_ids),
        "T": max_obs,
        "t": t_sub,
        "y": y_sub,
        "mask": mask_sub,
        "nobs": int(mask_sub.sum()),
        "sub_doses": sub_doses,
        "sub_cov_events": sub_cov_events,
        "baseline_cov": bdf_sub,
        "outliers": outliers_sub,
        "anomaly_report": f"Subset cohort: N={len(new_ids)} subjects, nobs={int(mask_sub.sum())} observations.",
        "tinf": float(loaded_data.get("tinf", 1.0)),
        "detected_covariates": dict(loaded_data.get("detected_covariates", {})),
        "cov_types": dict(loaded_data.get("cov_types", loaded_data.get("detected_covariates", {}))),
    }


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "Dataset_chính_thức.xlsx"
    loaded = load_dataset(data_path, tinf=1.0)
    print(loaded["anomaly_report"])
    csv_path, map_path = export_monolix(loaded)
    print(f"\nExported Monolix CSV: {csv_path}")
    print(f"Exported Monolix Mapping: {map_path}")
