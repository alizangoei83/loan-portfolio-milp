"""Reproducible binary loan portfolio MILP (steps 02--04)."""
from pathlib import Path
import argparse
import hashlib
import json
import math

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate

ROOT = Path(__file__).resolve().parent
GAP = 1e-6  # relative; equals 0.0001 percent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig",
              lineterminator="\n", float_format="%.15g")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_limits(p, budget_fraction=.5, risk_fraction=.3):
    require(0 <= budget_fraction <= 1 and 0 <= risk_fraction <= 1,
            "Budget and risk fractions must lie in [0,1]")
    A, E = p.A_i.to_numpy(float), p.EL_i.to_numpy(float)
    # Round caps DOWN to currency cents; do not round individual coefficients.
    B = math.floor(float(A.sum()) * budget_fraction * 100) / 100
    L = math.floor(float(E.sum()) * risk_fraction * 100) / 100
    return B, L


def coefficients(p):
    require(p.loan_id.is_unique and p.application_id.is_unique, "Duplicate IDs")
    a, e, v = (p[k].to_numpy(float) for k in ["A_i", "EL_i", "P_i"])
    require(len(a) > 0 and np.isfinite(np.stack([a, e, v])).all(), "Invalid coefficients")
    require((a > 0).all() and (e >= 0).all(), "Invalid amount or ECL")
    return a, e, v


def validate_solution(a, e, v, x, B, L):
    require(x is not None and len(x) == len(a) and np.isfinite(x).all(),
            "No finite incumbent returned")
    require(np.max(np.abs(x - np.rint(x))) <= 1e-5, "Nonbinary solution")
    selected = np.rint(x).astype(bool)
    require(a[selected].sum() <= B + 1e-6 and e[selected].sum() <= L + 1e-6,
            "Returned portfolio violates an original unscaled constraint")
    require(not (selected & (v <= 0)).any(), "Nonpositive-profit loan selected")
    return selected


def lp_upper_bound(a, e, v, B, L):
    """Independent valid upper bound by nonnegative LP dual multipliers."""
    r = linprog(-v, A_ub=np.stack([a, e]), b_ub=[B, L],
                bounds=(0, 1), method="highs")
    require(r.success, "LP relaxation failed")
    y = np.maximum(0, -r.ineqlin.marginals)
    bound = y[0]*B + y[1]*L + np.maximum(v - y[0]*a - y[1]*e, 0).sum()
    return float(bound), [float(t) for t in y]


def solve_portfolio(p, B, L, solver="highs", gap=GAP, time_limit=120, verbose=False):
    """Solve the same two-constraint BILP. Return feasible mask and certificate."""
    a, e, v = coefficients(p)
    require(np.isfinite([B, L]).all() and B >= 0 and L >= 0, "Invalid caps")
    require(0 <= gap < 1 and time_limit > 0, "Invalid solver parameters")
    # Fix nonpositive-profit variables to zero: all resource coefficients are
    # nonnegative and both constraints are upper bounds. An optimum exists
    # without such variables. No candidate is removed from the exported data.
    if solver == "highs":
        r = milp(-v, integrality=np.ones(len(a), dtype=np.uint8),
                 bounds=Bounds(np.zeros(len(a)), (v > 0).astype(float)),
                 constraints=LinearConstraint(csc_matrix(np.stack([a, e])),
                                              [-np.inf, -np.inf], [B, L]),
                 options={"time_limit": time_limit, "mip_rel_gap": gap,
                          "disp": verbose})
        x = validate_solution(a, e, v, r.x, B, L)
        require(r.status in (0,1), f"Unexpected HiGHS status {r.status}: {r.message}")
        upper = -float(r.mip_dual_bound)
        nodes = int(r.mip_node_count)
        status = "optimal_within_solver_tolerance" if r.status == 0 else "limit_reached"
        version = f"SciPy {scipy.__version__} / HiGHS"
        raw_status = int(r.status)
        raw_message = str(r.message)
    elif solver == "pulp":
        # Optional phase-2 toolkit. Requires separate requirements_pulp.txt.
        # CBC status alone is not used as a proof of exact optimality.
        try:
            import pulp
        except ImportError as exc:
            raise RuntimeError("Install requirements_pulp.txt for the optional CBC backend") from exc
        prob = pulp.LpProblem("loan_portfolio", pulp.LpMaximize)
        ix = np.flatnonzero(v > 0)
        variables = {int(i): pulp.LpVariable(f"x_{i}", cat=pulp.LpBinary) for i in ix}
        prob += pulp.lpSum(float(v[i])*variables[int(i)] for i in ix)
        prob += pulp.lpSum(float(a[i])*variables[int(i)] for i in ix) <= B, "Budget"
        prob += pulp.lpSum(float(e[i])*variables[int(i)] for i in ix) <= L, "Risk"
        raw_status = int(prob.solve(pulp.PULP_CBC_CMD(msg=verbose, threads=1,
                                                     gapRel=gap, timeLimit=time_limit)))
        raw_message = str(pulp.LpStatus[raw_status])
        guess = np.zeros(len(a))
        for i in ix:
            value = variables[int(i)].value()
            require(value is not None, "CBC returned no incumbent")
            guess[i] = value
        x = validate_solution(a, e, v, guess, B, L)
        # CBC's portable PuLP interface does not expose a dual MIP bound.
        # A separately calculated LP-relaxation bound is safe but may be looser.
        upper, _ = lp_upper_bound(a, e, v, B, L)
        nodes = None
        status = "cbc_feasible_lp_bound"
        version = f"PuLP {pulp.__version__} / CBC"
    else:
        raise ValueError(f"Unknown solver: {solver}")
    profit = float(v[x].sum())
    require(np.isfinite(upper) and upper >= profit - 1e-4, "Invalid objective upper bound")
    upper = max(upper, profit)
    abs_gap = upper - profit
    rel_gap = abs_gap / max(abs(profit), 1e-12) if abs_gap else 0.0
    return x, {
        "solver": solver, "solver_version": version, "solver_status": status,
        "raw_status": raw_status, "raw_message": raw_message,
        "requested_relative_gap": gap, "time_limit_seconds": time_limit,
        "objective_upper_bound": upper, "absolute_optimality_gap_bound": abs_gap,
        "relative_optimality_gap_bound": rel_gap,
        "relative_optimality_gap_percent": 100*rel_gap,
        "meets_requested_gap": bool(rel_gap <= gap + 1e-12),
        "branch_and_bound_nodes": nodes,
    }


def metrics(p, x, B, L):
    z = p.loc[x]
    amount, ecl, profit = (float(z[k].sum()) for k in ["A_i", "EL_i", "P_i"])
    return {
        "candidate_count": len(p), "selected_loans": len(z),
        "unselected_loans": len(p)-len(z),
        "selected_customers": int(z.customer_id.nunique()),
        "selected_share_percent": 100*len(z)/len(p),
        "budget_cap": B, "risk_cap": L,
        "total_allocated_amount": amount, "total_ecl": ecl,
        "total_expected_net_profit": profit,
        "total_interest_revenue": float(z.Revenue_i.sum()),
        "total_funding_cost": float(z.FC_i.sum()),
        "total_operating_cost": float(z.OC_i.sum()),
        "total_acquisition_cost": float(z.AC_i.sum()),
        "budget_slack": B-amount, "risk_slack": L-ecl,
        "budget_utilization_percent": 100*amount/B if B else 0.0,
        "risk_utilization_percent": 100*ecl/L if L else 0.0,
        "principal_weighted_pd": float((z.PD_i*z.A_i).sum()/amount) if amount else 0.0,
        "mean_pd": float(z.PD_i.mean()) if len(z) else 0.0,
        "profit_per_allocated_amount": profit/amount if amount else 0.0,
    }


def optimize(parameter_file, output, budget_fraction=.5, risk_fraction=.3,
             solver="highs", gap=GAP, time_limit=120, verbose=False):
    output.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    B,L = make_limits(p,budget_fraction,risk_fraction)
    x, quality = solve_portfolio(p,B,L,solver,gap,time_limit,verbose)
    m = metrics(p,x,B,L)
    # Export all variables, including nonpositive-profit candidates fixed to 0.
    decisions = p[["application_id","loan_id","customer_id","risk_band","A_i",
                   "PD_i","EL_i","P_i"]].copy()
    decisions["x_i"] = x.astype(int)
    write_csv(decisions,output/"loan_decisions.csv")
    write_csv(p.loc[x],output/"selected_portfolio.csv")
    write_csv(pd.DataFrame([m]),output/"portfolio_summary.csv")
    write_csv(pd.DataFrame([{"constraint":"budget","cap":B,"used":m["total_allocated_amount"],
                            "slack":m["budget_slack"],"utilization_percent":m["budget_utilization_percent"]},
                           {"constraint":"ecl","cap":L,"used":m["total_ecl"],
                            "slack":m["risk_slack"],"utilization_percent":m["risk_utilization_percent"]}]),
              output/"constraint_check.csv")
    q = p.assign(x_i=x.astype(int),selected_amount=p.A_i*x,selected_ecl=p.EL_i*x,
                 selected_profit=p.P_i*x)
    bands = q.groupby("risk_band",sort=True,as_index=False).agg(
        candidates=("loan_id","size"),selected=("x_i","sum"),
        allocated_amount=("selected_amount","sum"),total_ecl=("selected_ecl","sum"),
        total_profit=("selected_profit","sum"))
    write_csv(bands,output/"portfolio_by_risk_band.csv")
    write_csv(pd.DataFrame([quality]),output/"solver_quality.csv")
    config={"budget_fraction":budget_fraction,"risk_fraction":risk_fraction,
            "budget_cap":B,"risk_cap":L,"candidate_principal":float(p.A_i.sum()),
            "candidate_ecl":float(p.EL_i.sum()),"parameter_sha256":sha(parameter_file),
            "solver":solver,"requested_gap":gap,"time_limit_seconds":time_limit}
    summary={"configuration":config,"portfolio":m,"quality":quality}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",
                                       encoding="utf-8")
    print(f"Budget     : {B:,.2f}; risk cap: {L:,.2f}")
    print(f"Selected   : {m['selected_loans']:,}")
    print(f"Profit     : {m['total_expected_net_profit']:,.2f}")
    print(f"Used amount: {m['total_allocated_amount']:,.2f}; ECL: {m['total_ecl']:,.2f}")
    print(f"Bound      : {quality['objective_upper_bound']:,.2f}; gap <= "
          f"{quality['relative_optimality_gap_percent']:.8f}%")
    print(f"Status     : {quality['solver_status']}; requested gap met: {quality['meets_requested_gap']}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/data.zip")
    parser.add_argument("--clean-output",type=Path,default=ROOT/"outputs")
    parser.add_argument("--parameter-output",type=Path,default=ROOT/"outputs_step03")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs_step04")
    parser.add_argument("--budget-fraction",type=float,default=.5)
    parser.add_argument("--risk-fraction",type=float,default=.3)
    parser.add_argument("--solver",choices=["highs","pulp"],default="highs")
    parser.add_argument("--gap",type=float,default=GAP)
    parser.add_argument("--time-limit",type=float,default=120)
    parser.add_argument("--skip-rebuild",action="store_true",help="Use existing step03 coefficients")
    parser.add_argument("--verbose",action="store_true")
    args=parser.parse_args()
    if not args.skip_rebuild:
        clean(args.data,args.clean_output)
        estimate(args.data,args.clean_output/"candidate_pool.csv",args.parameter_output)
    optimize(args.parameter_output/"loan_parameters.csv",args.output,
             args.budget_fraction,args.risk_fraction,args.solver,args.gap,
             args.time_limit,args.verbose)


if __name__=="__main__":
    main()
