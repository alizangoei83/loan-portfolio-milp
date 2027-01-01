"""Rebuild all stages and validate the saved reference MILP result."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math

import numpy as np
import pandas as pd

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate
from step04_optimize import optimize, solve_portfolio, coefficients, validate_solution, metrics
from verify_step03 import compare_directory, sha

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data/data.zip"

def check_solution(parameter_file, decision_file, summary):
    p=pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    d=pd.read_csv(decision_file)
    assert d.application_id.tolist()==p.application_id.tolist()
    assert d.loan_id.tolist()==p.loan_id.tolist()
    a,e,v=coefficients(p)
    B,L=summary["portfolio"]["budget_cap"],summary["portfolio"]["risk_cap"]
    x=validate_solution(a,e,v,d.x_i.to_numpy(float),B,L)
    mm=metrics(p,x,B,L)
    for k,value in mm.items():
        assert math.isclose(value,summary["portfolio"][k],rel_tol=1e-10,abs_tol=1e-6),(k,value)
    q=summary["quality"]
    assert q["objective_upper_bound"] >= mm["total_expected_net_profit"]-1e-6
    assert q["meets_requested_gap"]
    assert q["relative_optimality_gap_bound"] <= 1e-6+1e-12
    return p,x,mm

def main():
    assert sha(DATA)=="6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936"
    saved=json.loads((ROOT/"outputs_step04/summary.json").read_text(encoding="utf-8"))
    parameter_file=ROOT/"outputs_step03/loan_parameters.csv"
    p,x,old=check_solution(parameter_file,ROOT/"outputs_step04/loan_decisions.csv",saved)
    assert len(p)==77017 and old["budget_cap"]==434129500 and old["risk_cap"]==14131485.80
    with TemporaryDirectory(dir=ROOT) as td:
        tmp=Path(td)
        clean(DATA,tmp/"step02")
        estimate(DATA,tmp/"step02/candidate_pool.csv",tmp/"step03")
        fresh=optimize(tmp/"step03/loan_parameters.csv",tmp/"step04")
        a,n=compare_directory(ROOT/"outputs",tmp/"step02")
        b,m=compare_directory(ROOT/"outputs_step03",tmp/"step03")
        print(f"Step 02: {a}/{n} files byte-identical")
        print(f"Step 03: {b}/{m} files byte-identical")
        _,y,new=check_solution(tmp/"step03/loan_parameters.csv",tmp/"step04/loan_decisions.csv",fresh)
        files=sorted(z.name for z in (ROOT/"outputs_step04").iterdir() if z.is_file())
        assert files==sorted(z.name for z in (tmp/"step04").iterdir() if z.is_file())
        identical=sum(sha(ROOT/"outputs_step04"/name)==sha(tmp/"step04"/name) for name in files)
        # Different solver/platform builds can find different portfolios within
        # the same certified tolerance. Verify both independently. On the tested
        # configuration, also report exact selection/file identity.
        assert new["total_expected_net_profit"] <= saved["quality"]["objective_upper_bound"]+1e-4
        assert old["total_expected_net_profit"] <= fresh["quality"]["objective_upper_bound"]+1e-4
        allowed=max(saved["quality"]["absolute_optimality_gap_bound"],
                    fresh["quality"]["absolute_optimality_gap_bound"])+1e-4
        assert abs(new["total_expected_net_profit"]-old["total_expected_net_profit"]) <= allowed
        print(f"Step 04: {identical}/{len(files)} files byte-identical")
        print(f"Same selected loan IDs: {np.array_equal(x,y)}")
        print(f"Objective difference: {new['total_expected_net_profit']-old['total_expected_net_profit']:.8f}")
    # Exhaustive tiny instance to verify the MILP implementation independently.
    tiny=pd.DataFrame({"application_id":["a","b","c","d"],"loan_id":["l1","l2","l3","l4"],
                       "A_i":[2.,3.,4.,1.],"EL_i":[2.,1.,3.,0.],"P_i":[3.,4.,6.,-1.]})
    xx,qq=solve_portfolio(tiny,5.,3.,gap=0,time_limit=15)
    assert np.array_equal(xx,[True,True,False,False])
    assert abs(float(tiny.loc[xx,"P_i"].sum())-7)<1e-9
    print("PASS: original constraints, binary decisions, reproducibility, certified gap, and tiny exact test.")

if __name__=="__main__":
    main()
