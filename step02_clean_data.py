"""Phase 3, step 02: reproduce data audit and loan candidate construction.

Run: python step02_clean_data.py
The raw archive remains unchanged. Outputs are sorted and contain no wall-clock times.
"""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIMARY_KEYS = {
    "applications": "application_id", "loans": "loan_id",
    "credit_risk_history": "risk_assessment_id", "customers": "customer_id",
    "acquisition": "acquisition_id", "collections": "collection_id",
    "repayments": "repayment_id", "monthly_business_kpis": "month",
}
DATE_COLUMNS = {
    "applications": ["application_date"],
    "loans": ["disbursement_date", "maturity_date"],
    "credit_risk_history": ["assessment_date"],
    "customers": ["registration_date"],
    "acquisition": ["acquisition_date", "first_application_date"],
    "collections": ["collection_date"],
    "repayments": ["due_date", "payment_date"],
    "monthly_business_kpis": ["month"],
}


def read_tables(archive):
    tables = {}
    with zipfile.ZipFile(archive) as z:
        for name in sorted(PRIMARY_KEYS):
            paths = [p for p in z.namelist() if Path(p).name == name + ".csv"]
            if len(paths) != 1:
                raise ValueError(f"Expected exactly one {name}.csv; found {paths}")
            tables[name] = pd.read_csv(z.open(paths[0]))
    return tables


def write_csv(frame, target):
    frame.to_csv(target, index=False, encoding="utf-8-sig", lineterminator="\n",
                 float_format="%.12g")


def audit_raw(tables):
    table_rows, columns, key_rows, relation_rows = [], [], [], []
    for name, df in tables.items():
        table_rows.append({
            "table": name, "rows": len(df), "columns": len(df.columns),
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "missing_cells": int(df.isna().sum().sum()),
            "rows_with_missing_cells": int(df.isna().any(axis=1).sum()),
        })
        for col in df.columns:
            x = df[col]
            numeric = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
            date_col = col in DATE_COLUMNS[name]
            parsed = pd.to_datetime(x, format="%Y-%m" if col == "month" else "%Y-%m-%d",
                                    errors="coerce") if date_col else None
            columns.append({
                "table": name, "column": col, "dtype": str(x.dtype),
                "missing": int(x.isna().sum()), "unique_nonmissing": int(x.nunique()),
                "negative": int(x.lt(0).sum()) if numeric else None,
                "zero": int(x.eq(0).sum()) if numeric else None,
                "infinite": int(np.isinf(x).sum()) if numeric else None,
                "min": x.min() if numeric else
                       (x.dropna().min() if date_col and x.notna().any() else None),
                "max": x.max() if numeric else
                       (x.dropna().max() if date_col and x.notna().any() else None),
                "invalid_date": int((x.notna() & parsed.isna()).sum()) if date_col else None,
            })
        for key in [PRIMARY_KEYS[name]] + {
            "loans": ["application_id"], "credit_risk_history": ["loan_id"],
            "acquisition": ["customer_id"],
        }.get(name, []):
            key_rows.append({"table": name, "key": key,
                             "missing_key": int(df[key].isna().sum()),
                             "duplicate_key_after_first": int(df[key].duplicated().sum())})
    relations = [
        ("applications", "customer_id", "customers", "customer_id"),
        ("loans", "application_id", "applications", "application_id"),
        ("loans", "customer_id", "customers", "customer_id"),
        ("credit_risk_history", "loan_id", "loans", "loan_id"),
        ("credit_risk_history", "customer_id", "customers", "customer_id"),
        ("loans", "loan_id", "credit_risk_history", "loan_id"),
        ("acquisition", "customer_id", "customers", "customer_id"),
        ("customers", "customer_id", "acquisition", "customer_id"),
        ("collections", "loan_id", "loans", "loan_id"),
        ("collections", "customer_id", "customers", "customer_id"),
        ("repayments", "loan_id", "loans", "loan_id"),
        ("repayments", "customer_id", "customers", "customer_id"),
    ]
    for left, lk, right, rk in relations:
        unmatched = ~tables[left][lk].isin(tables[right][rk]) | tables[left][lk].isna()
        relation_rows.append({"left_table": left, "left_key": lk,
                              "right_table": right, "right_key": rk,
                              "unmatched_rows": int(unmatched.sum())})
    # For child event tables, also verify the loan/customer pair.
    loan_customer = tables["loans"].set_index("loan_id")["customer_id"]
    for name in ["credit_risk_history", "collections", "repayments"]:
        df = tables[name]
        unmatched = df["customer_id"].ne(df["loan_id"].map(loan_customer))
        relation_rows.append({"left_table": name, "left_key": "loan_id + customer_id",
                              "right_table": "loans", "right_key": "loan_id + customer_id",
                              "unmatched_rows": int(unmatched.sum())})
    return tuple(map(pd.DataFrame, (table_rows, columns, key_rows, relation_rows)))


def finite_range(series, lower=None, upper=None, positive=False):
    x = pd.to_numeric(series, errors="coerce")
    valid = x.notna() & np.isfinite(x)
    if lower is not None:
        valid &= x.ge(lower)
    if upper is not None:
        valid &= x.le(upper)
    if positive:
        valid &= x.gt(0)
    return valid


def build_candidates(tables, strict_requested_cap=False):
    a = tables["applications"].rename(columns={
        "dti": "application_dti", "risk_band": "application_risk_band",
        "acquisition_channel": "application_acquisition_channel",
        "underwriting_policy_version": "application_policy_version",
    })
    l = tables["loans"].rename(columns={"customer_id": "loan_customer_id"})
    r = tables["credit_risk_history"].rename(columns={
        "customer_id": "risk_customer_id", "risk_band": "assessment_risk_band",
        "dti": "assessment_dti",
    })
    q = tables["acquisition"].rename(columns={"acquisition_cost": "customer_acquisition_cost"})
    # Make the original application population traceable, including exclusions.
    j = a[["application_id", "customer_id", "application_date", "application_status",
           "requested_amount", "requested_term_months", "application_dti",
           "application_risk_band", "application_policy_version"]].merge(
        l[["application_id", "loan_id", "loan_customer_id", "approved_amount",
           "loan_term_months", "annual_rate", "disbursement_date", "maturity_date",
           "risk_band", "underwriting_policy_version"]],
        on="application_id", how="left", validate="one_to_one", indicator="loan_match"
    ).merge(
        r[["loan_id", "risk_assessment_id", "risk_customer_id", "assessment_date",
           "probability_of_default", "assessment_dti", "assessment_risk_band"]],
        on="loan_id", how="left", validate="many_to_one", indicator="risk_match"
    ).merge(
        q[["customer_id", "acquisition_date", "customer_acquisition_cost"]],
        on="customer_id", how="left", validate="many_to_one", indicator="acquisition_match"
    )
    if len(j) != len(a) or not j["application_id"].is_unique:
        raise ValueError("Join changed the number of unique applications")
    for col in ["application_date", "disbursement_date", "maturity_date",
                "assessment_date", "acquisition_date"]:
        j[col] = pd.to_datetime(j[col], format="%Y-%m-%d", errors="coerce")

    j["exclusion_reason"] = ""
    flow = [{"stage": "all_applications", "removed": 0, "remaining": len(j)}]

    def exclude(stage, bad):
        eligible = j["exclusion_reason"].eq("")
        to_remove = eligible & bad.fillna(True)
        j.loc[to_remove, "exclusion_reason"] = stage
        flow.append({"stage": stage, "removed": int(to_remove.sum()),
                     "remaining": int(j["exclusion_reason"].eq("").sum())})

    exclude("not_approved", j["application_status"].ne("Approved"))
    exclude("invalid_requested_amount", ~finite_range(j["requested_amount"], positive=True))
    exclude("missing_loan", j["loan_match"].ne("both"))
    exclude("missing_risk", j["risk_match"].ne("both"))
    exclude("customer_id_mismatch", j["customer_id"].ne(j["loan_customer_id"]) |
            j["customer_id"].ne(j["risk_customer_id"]))
    valid_term = finite_range(j["loan_term_months"], positive=True) & (
        j["loan_term_months"].mod(1).eq(0))
    exclude("invalid_model_inputs", ~(finite_range(j["approved_amount"], positive=True) &
            valid_term & finite_range(j["annual_rate"], lower=0, upper=1) &
            finite_range(j["probability_of_default"], lower=0, upper=1)))
    exclude("invalid_loan_or_risk_dates",
            j[["application_date", "disbursement_date", "maturity_date",
               "assessment_date"]].isna().any(axis=1) |
            j["disbursement_date"].lt(j["application_date"]) |
            j["maturity_date"].lt(j["disbursement_date"]) |
            j["assessment_date"].gt(j["disbursement_date"]))
    # Approved principal can differ from requested principal. The phase-2 model
    # uses approved amount, so the default policy flags, rather than removes,
    # these otherwise internally valid synthetic loans.
    j["flag_approved_gt_requested"] = j["approved_amount"].gt(j["requested_amount"])
    if strict_requested_cap:
        exclude("approved_gt_requested_strict", j["flag_approved_gt_requested"])

    c = j.loc[j["exclusion_reason"].eq("")].copy()
    c["flag_application_dti_missing"] = c["application_dti"].isna()
    c["flag_assessment_dti_missing"] = c["assessment_dti"].isna()
    c["flag_pd_before_application"] = c["assessment_date"].lt(c["application_date"])
    c["flag_pd_same_day_as_disbursement"] = c["assessment_date"].eq(c["disbursement_date"])
    c["flag_term_mismatch"] = c["requested_term_months"].ne(c["loan_term_months"])
    c["flag_risk_band_mismatch"] = (c["risk_band"].ne(c["assessment_risk_band"]) |
                                    c["risk_band"].ne(c["application_risk_band"]))
    c["flag_policy_mismatch"] = c["application_policy_version"].ne(c["underwriting_policy_version"])
    c["flag_acquisition_after_application"] = c["acquisition_date"].gt(c["application_date"])
    c["flag_acquisition_cost_missing_or_invalid"] = ~finite_range(
        c["customer_acquisition_cost"], lower=0)
    c["candidate_loans_per_customer"] = c.groupby("customer_id")["loan_id"].transform("size")
    cols = ["application_id", "loan_id", "customer_id", "risk_assessment_id",
            "application_status", "application_date", "requested_amount",
            "requested_term_months", "approved_amount", "loan_term_months", "annual_rate",
            "disbursement_date", "maturity_date", "assessment_date",
            "probability_of_default", "risk_band", "underwriting_policy_version",
            "application_dti", "assessment_dti", "acquisition_date",
            "customer_acquisition_cost", "candidate_loans_per_customer"]
    flags = [x for x in c.columns if x.startswith("flag_")]
    c = c[cols + flags].sort_values("application_id").reset_index(drop=True)
    exclusions = j.loc[j["exclusion_reason"].ne(""), [
        "application_id", "customer_id", "application_status", "loan_id",
        "requested_amount", "approved_amount", "exclusion_reason"
    ]].sort_values("application_id").reset_index(drop=True)
    assert c["application_id"].is_unique and c["loan_id"].is_unique
    assert len(c) + len(exclusions) == len(a)
    assert len(c) == flow[-1]["remaining"]
    assert c["application_status"].eq("Approved").all()
    assert c[["approved_amount", "annual_rate", "loan_term_months",
              "probability_of_default"]].notna().all().all()
    assert not c["assessment_date"].gt(c["disbursement_date"]).any()
    assert c["requested_amount"].gt(0).all() and c["approved_amount"].gt(0).all()
    assert c["probability_of_default"].between(0, 1).all()
    flags_summary = pd.DataFrame([{
        "flag": col, "flagged_candidates": int(c[col].sum()),
        "candidate_count": len(c)} for col in flags])
    return c, exclusions, pd.DataFrame(flow), flags_summary


def run(archive, output, strict_requested_cap=False):
    output.mkdir(parents=True, exist_ok=True)
    d = read_tables(archive)
    table_audit, column_audit, key_audit, relation_audit = audit_raw(d)
    for name, frame in [("table_audit", table_audit), ("column_audit", column_audit),
                        ("key_audit", key_audit), ("relationship_audit", relation_audit)]:
        write_csv(frame, output / f"{name}.csv")
    # Ambiguous identifiers must not be silently deduplicated.
    if key_audit[["missing_key", "duplicate_key_after_first"]].to_numpy().any():
        raise ValueError("Missing or duplicate primary/join key; see key_audit.csv")
    if table_audit["exact_duplicate_rows"].any():
        raise ValueError("Exact duplicate rows require a documented resolution")
    c, e, f, flags = build_candidates(d, strict_requested_cap)
    for name, frame in [("candidate_pool", c), ("excluded_applications", e),
                        ("candidate_flow", f), ("candidate_flags", flags)]:
        write_csv(frame, output / f"{name}.csv")
    a = d["applications"]
    status_counts = a["application_status"].value_counts().sort_index()
    neg = a.loc[a["requested_amount"].lt(0), "application_status"].value_counts().sort_index()
    summary = {
        "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "strict_requested_cap": strict_requested_cap,
        "raw_tables": len(d),
        "raw_records": sum(map(len, d.values())),
        "application_status_counts": {k: int(v) for k, v in status_counts.items()},
        "negative_requests_by_status": {k: int(v) for k, v in neg.items()},
        "candidate_count": len(c),
        "excluded_applications": len(e),
        "unique_candidate_customers": int(c["customer_id"].nunique()),
        "candidate_customers_with_multiple_loans": int(c.loc[
            c["candidate_loans_per_customer"].gt(1), "customer_id"].nunique()),
        "total_approved_amount": float(c["approved_amount"].sum()),
        "mean_pd": float(c["probability_of_default"].mean()),
        "min_pd": float(c["probability_of_default"].min()),
        "max_pd": float(c["probability_of_default"].max()),
        "min_annual_rate": float(c["annual_rate"].min()),
        "max_annual_rate": float(c["annual_rate"].max()),
        "min_term_months": int(c["loan_term_months"].min()),
        "max_term_months": int(c["loan_term_months"].max()),
        "candidate_flags": {row.flag: int(row.flagged_candidates)
                            for row in flags.itertuples(index=False)},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    print(f"Candidates: {len(c):,}; excluded: {len(e):,}")
    print(f"Approved principal: {summary['total_approved_amount']:,.2f}")
    print(f"Outputs: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/data.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--strict-requested-cap", action="store_true",
                        help="Alternative: exclude approved amount > requested amount.")
    args = parser.parse_args()
    run(args.data, args.output, args.strict_requested_cap)


if __name__ == "__main__":
    main()
