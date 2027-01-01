"""Phase 3: estimate loan-level MILP coefficients from the exact phase-2 formulas."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from step02_clean_data import run as clean, read_tables

ROOT = Path(__file__).resolve().parent
DEFAULT_STATUSES = ("Defaulted", "Written Off")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig",
                 lineterminator="\n", float_format="%.15g")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def calibration(tables, candidate_ids):
    loans, collections = tables["loans"], tables["collections"]
    kpi, acquisition = tables["monthly_business_kpis"], tables["acquisition"]
    # Aggregate collection events before joining, never multiply loan exposure
    # by the number of collection events.
    require(loans.loan_id.is_unique, "Loan ID must be unique")
    require(collections.loan_id.isin(loans.loan_id).all(), "Orphan collection record")
    amount = collections.amount_recovered
    require((np.isfinite(amount) & amount.ge(0)).all(), "Invalid recovery amount")
    ev = collections.groupby("loan_id", sort=True, as_index=False).agg(
        observed_recovered=("amount_recovered", "sum"),
        collection_events=("collection_id", "size"))
    hist = loans.loc[loans.loan_status.isin(DEFAULT_STATUSES),
                     ["loan_id", "loan_status", "approved_amount"]].copy()
    require(len(hist) > 0, "Empty historical default sample")
    require((np.isfinite(hist.approved_amount) & hist.approved_amount.gt(0)).all(),
            "Invalid historical default exposure")
    hist = hist.merge(ev, on="loan_id", how="left", validate="one_to_one")
    hist["has_collection_record"] = hist.collection_events.notna()
    hist["collection_events"] = hist.collection_events.fillna(0).astype(int)
    hist["observed_recovered"] = hist.observed_recovered.fillna(0)
    hist["in_candidate_pool"] = hist.loan_id.isin(candidate_ids)
    hist["recovery_rate"] = hist.observed_recovered / hist.approved_amount
    require(hist.recovery_rate.between(0, 1).all(), "Recovery exceeds original principal")
    hist = hist.sort_values("loan_id").reset_index(drop=True)
    total_ead = float(hist.approved_amount.sum())
    total_rec = float(hist.observed_recovered.sum())
    rr = total_rec / total_ead
    lgd = 1 - rr
    for col in ["total_disbursed", "funding_cost", "operating_cost"]:
        require((np.isfinite(kpi[col]) & kpi[col].ge(0)).all(), f"Invalid KPI {col}")
    total_disbursed = float(kpi.total_disbursed.sum())
    funding = float(kpi.funding_cost.sum())
    operating = float(kpi.operating_cost.sum())
    require(total_disbursed > 0, "Nonpositive aggregate disbursement")
    f, o = funding / total_disbursed, operating / total_disbursed
    cost = acquisition.acquisition_cost
    valid = np.isfinite(cost) & cost.ge(0)
    require(valid.any(), "No valid acquisition costs for mean imputation")
    vals = {
        "recovery_rate": rr, "lgd": lgd,
        "funding_cost_ratio": f, "operating_cost_ratio": o,
        "historical_default_loans": len(hist),
        "defaulted_loans": int(hist.loan_status.eq("Defaulted").sum()),
        "written_off_loans": int(hist.loan_status.eq("Written Off").sum()),
        "default_loans_without_collection_record": int((~hist.has_collection_record).sum()),
        "historical_default_loans_outside_candidate_pool": int((~hist.in_candidate_pool).sum()),
        "default_exposure_sum": total_ead,
        "observed_recovery_sum": total_rec,
        "kpi_months": len(kpi),
        "total_disbursed_kpis": total_disbursed,
        "total_funding_cost_kpis": funding,
        "total_operating_cost_kpis": operating,
        "mean_valid_customer_acquisition_cost": float(cost[valid].mean()),
    }
    by_status = hist.groupby("loan_status", sort=True, as_index=False).agg(
        loans=("loan_id", "size"),
        exposure=("approved_amount", "sum"),
        observed_recovered=("observed_recovered", "sum"),
        loans_with_collection=("has_collection_record", "sum"))
    by_status["loans_without_collection"] = by_status.loans - by_status.loans_with_collection
    by_status["recovery_rate"] = by_status.observed_recovered / by_status.exposure
    by_status["lgd"] = 1 - by_status.recovery_rate
    return vals, hist, by_status


def calculate(c, v, policy="per_loan", lgd_override=None):
    require(c.application_id.is_unique and c.loan_id.is_unique, "Duplicate candidate IDs")
    require(len(c) > 0, "No candidates")
    require(c.approved_amount.gt(0).all(), "Nonpositive amount")
    require(c.probability_of_default.between(0, 1).all(), "Invalid PD")
    require(c.annual_rate.between(0, 1).all(), "Invalid annual rate")
    require(c.loan_term_months.gt(0).all(), "Invalid loan term")
    lgd = v["lgd"] if lgd_override is None else float(lgd_override)
    require(np.isfinite(lgd) and 0 <= lgd <= 1, "LGD must lie in [0,1]")
    p = c[["application_id", "loan_id", "customer_id", "risk_band", "annual_rate",
           "loan_term_months", "customer_acquisition_cost",
           "candidate_loans_per_customer", "flag_approved_gt_requested"]].copy()
    p["A_i"] = c.approved_amount
    p["PD_i"] = c.probability_of_default
    p["LGD_i"] = lgd
    p["EAD_i"] = p.A_i
    p["EL_i"] = p.PD_i * p.LGD_i * p.EAD_i
    p["Revenue_i"] = p.A_i * p.annual_rate * p.loan_term_months / 12
    p["FC_i"] = p.A_i * v["funding_cost_ratio"]
    p["OC_i"] = p.A_i * v["operating_cost_ratio"]
    raw = p.customer_acquisition_cost
    valid = np.isfinite(raw) & raw.ge(0)
    p["acquisition_cost_imputed"] = ~valid
    # Primary policy is exactly the technical phase-2 formula:
    # full customer acquisition cost per candidate loan.
    # Alternative shares the cost across all candidate loans of the customer.
    imputed = raw.where(valid, v["mean_valid_customer_acquisition_cost"])
    if policy == "per_loan":
        p["AC_i"] = imputed
    elif policy == "split_customer":
        require(p.candidate_loans_per_customer.gt(0).all(), "Invalid customer loan count")
        p["AC_i"] = imputed / p.candidate_loans_per_customer
    else:
        raise ValueError("Unknown acquisition cost policy")
    p["P_i"] = p.Revenue_i - p.FC_i - p.OC_i - p.AC_i - p.EL_i
    p["score_i"] = p.P_i / p.A_i
    p["profit_sign"] = np.select([p.P_i.gt(0), p.P_i.lt(0)],
                                 ["positive", "negative"], default="zero")
    require(np.isfinite(p[["A_i", "PD_i", "LGD_i", "EAD_i", "EL_i",
                           "Revenue_i", "FC_i", "OC_i", "AC_i", "P_i", "score_i"]]).all().all(),
            "Nonfinite model coefficient")
    require(p.EL_i.between(0, p.EAD_i).all(), "ECL exceeds exposure")
    return p.sort_values("application_id").reset_index(drop=True)


def totals(p):
    result = {
        "candidate_count": len(p),
        "unique_customers": int(p.customer_id.nunique()),
        "positive_profit_loans": int(p.P_i.gt(0).sum()),
        "negative_profit_loans": int(p.P_i.lt(0).sum()),
        "zero_profit_loans": int(p.P_i.eq(0).sum()),
        "mean_pd": float(p.PD_i.mean()),
        "principal_weighted_pd": float((p.PD_i * p.A_i).sum() / p.A_i.sum()),
        "total_approved_amount": float(p.A_i.sum()),
        "total_ecl": float(p.EL_i.sum()),
        "total_interest_revenue": float(p.Revenue_i.sum()),
        "total_funding_cost": float(p.FC_i.sum()),
        "total_operating_cost": float(p.OC_i.sum()),
        "total_acquisition_cost": float(p.AC_i.sum()),
        "total_expected_net_profit": float(p.P_i.sum()),
        "acquisition_cost_imputed_loans": int(p.acquisition_cost_imputed.sum()),
    }
    positive = p.loc[p.P_i.gt(0)]
    result.update({
        "positive_profit_total_principal": float(positive.A_i.sum()),
        "positive_profit_total_ecl": float(positive.EL_i.sum()),
        "positive_profit_total_profit": float(positive.P_i.sum()),
        "minimum_profit": float(p.P_i.min()), "maximum_profit": float(p.P_i.max()),
    })
    return result


def estimate(archive, candidate_csv, output, policy="per_loan", lgd_override=None):
    output.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(candidate_csv)
    tables = read_tables(archive)
    v, hist, by_status = calibration(tables, set(c.loan_id))
    p = calculate(c, v, policy, lgd_override)
    total = totals(p)
    alt = pd.DataFrame([dict(policy=mode, **totals(calculate(c, v, mode, lgd_override)))
                        for mode in ["per_loan", "split_customer"]])
    by_band = p.groupby("risk_band", sort=True, as_index=False).agg(
        loans=("loan_id", "size"), principal=("A_i", "sum"), mean_pd=("PD_i", "mean"),
        total_ecl=("EL_i", "sum"), total_profit=("P_i", "sum"))
    by_sign = p.groupby("profit_sign", sort=True, as_index=False).agg(
        loans=("loan_id", "size"), principal=("A_i", "sum"),
        total_ecl=("EL_i", "sum"), total_profit=("P_i", "sum"))
    write_csv(p, output / "loan_parameters.csv")
    write_csv(hist, output / "default_recovery_by_loan.csv")
    write_csv(by_status, output / "recovery_by_status.csv")
    write_csv(pd.DataFrame([v]), output / "calibration_summary.csv")
    write_csv(pd.DataFrame([total]), output / "parameter_summary.csv")
    write_csv(alt, output / "acquisition_policy_comparison.csv")
    write_csv(by_band, output / "parameters_by_risk_band.csv")
    write_csv(by_sign, output / "parameters_by_profit_sign.csv")
    write_csv(p.head(1), output / "example_loan.csv")
    summary = {
        "source_sha256": sha(archive), "candidate_sha256": sha(candidate_csv),
        "acquisition_policy": policy,
        "default_statuses": list(DEFAULT_STATUSES),
        "lgd_used": float(p.LGD_i.iloc[0]),
        "lgd_override": lgd_override,
        "calibration": v, "totals": total,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    print(f"Candidates : {len(p):,}")
    print(f"LGD        : {summary['lgd_used']:.6%}")
    print(f"Total ECL  : {total['total_ecl']:,.2f}")
    print(f"Total profit proxy (all candidates): {total['total_expected_net_profit']:,.2f}")
    print(f"Positive / negative profit loans: {total['positive_profit_loans']:,} / "
          f"{total['negative_profit_loans']:,}")
    print(f"Outputs    : {output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/data.zip")
    parser.add_argument("--clean-output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs_step03")
    parser.add_argument("--acquisition-policy", choices=["per_loan", "split_customer"],
                        default="per_loan")
    parser.add_argument("--lgd", type=float, default=None, help="Optional sensitivity override, 0 to 1.")
    args = parser.parse_args()
    # Rebuild stage 2 from raw input every time, using its default policy.
    clean(args.data, args.clean_output)
    estimate(args.data, args.clean_output / "candidate_pool.csv", args.output,
             args.acquisition_policy, args.lgd)


if __name__ == "__main__":
    main()
