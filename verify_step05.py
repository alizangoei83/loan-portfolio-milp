"""Rebuild steps 02--05; verify decisions, metrics, and chart reproducibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math

import numpy as np
import pandas as pd

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate
from step04_optimize import optimize, coefficients, validate_solution, metrics
from step05_compare_baselines import run, greedy_select, METHODS
from verify_step03 import compare_directory
from verify_step04 import check_solution

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data/data.zip"
COLS={"MILP":"x_milp","Greedy Ratio":"x_greedy_ratio",
      "Profit First":"x_profit_first","Risk First":"x_risk_first"}
EXPECTED={"Greedy Ratio":(31452,46644410.722348556),
          "Profit First":(22210,42817427.29220095),
          "Risk First":(46237,39849654.65478013)}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate(parameter_file,milp_output,comparison_output):
    p=pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    s=json.loads((milp_output/"summary.json").read_text(encoding="utf-8"))
    _,ref,_=check_solution(parameter_file,milp_output/"loan_decisions.csv",s)
    table=pd.read_csv(comparison_output/"method_comparison.csv")
    d=pd.read_csv(comparison_output/"all_method_decisions.csv")
    assert table.method.tolist()==list(METHODS)
    assert d.application_id.tolist()==p.application_id.tolist()
    assert d.loan_id.tolist()==p.loan_id.tolist()
    B,L=s["configuration"]["budget_cap"],s["configuration"]["risk_cap"]
    a,e,v=coefficients(p)
    ref_profit=float(v[ref].sum())
    masks={}
    for name in METHODS:
        x=validate_solution(a,e,v,d[COLS[name]].to_numpy(float),B,L)
        masks[name]=x
        if name=="MILP":
            assert np.array_equal(x,ref)
        else:
            assert np.array_equal(x,greedy_select(p,B,L,name))
            n,expected=EXPECTED[name]
            assert x.sum()==n and math.isclose(float(v[x].sum()),expected,rel_tol=1e-10)
        values=metrics(p,x,B,L)
        row=table.loc[table.method.eq(name)].iloc[0]
        for k,value in values.items():
            assert math.isclose(float(row[k]),value,rel_tol=1e-10,abs_tol=1e-6),(name,k)
        gain=ref_profit-values["total_expected_net_profit"]
        assert math.isclose(float(row.milp_profit_improvement),gain,rel_tol=1e-10,abs_tol=1e-6)
        assert math.isclose(float(row.milp_profit_improvement_percent),
                            100*gain/values["total_expected_net_profit"],rel_tol=1e-10,abs_tol=1e-9)
        assert row.feasible
        assert values["total_expected_net_profit"]<=s["quality"]["objective_upper_bound"]+1e-4
    return table,masks,s

def main():
    assert sha(DATA)=="6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936"
    old,old_masks,old_s=validate(ROOT/"outputs_step03/loan_parameters.csv",
                                ROOT/"outputs_step04",ROOT/"outputs_step05")
    # Independent end-to-end rerun from raw dataset
    with TemporaryDirectory(dir=ROOT) as td:
        tmp=Path(td)
        clean(DATA,tmp/"step02")
        estimate(DATA,tmp/"step02/candidate_pool.csv",tmp/"step03")
        optimize(tmp/"step03/loan_parameters.csv",tmp/"step04")
        run(tmp/"step03/loan_parameters.csv",tmp/"step04",tmp/"step05")
        new,new_masks,new_s=validate(tmp/"step03/loan_parameters.csv",tmp/"step04",tmp/"step05")
        for stage,actual in [("outputs","step02"),("outputs_step03","step03")]:
            a,n=compare_directory(ROOT/stage,tmp/actual)
            print(f"{stage}: {a}/{n} files byte-identical")
        # A different valid near-optimal MILP may have a different selection on
        # another solver build. Baseline decisions are independently deterministic.
        for name in METHODS[1:]:
            assert np.array_equal(old_masks[name],new_masks[name])
        previous=old.iloc[0].total_expected_net_profit
        current=new.iloc[0].total_expected_net_profit
        assert abs(previous-current)<=max(old_s["quality"]["absolute_optimality_gap_bound"],
                                          new_s["quality"]["absolute_optimality_gap_bound"])+1e-4
        for saved_stage,fresh_stage in [("outputs_step04","step04"),("outputs_step05","step05")]:
            reference=ROOT/saved_stage;fresh=tmp/fresh_stage
            names=sorted(z.relative_to(reference) for z in reference.rglob("*") if z.is_file())
            assert names==sorted(z.relative_to(fresh) for z in fresh.rglob("*") if z.is_file())
            identical=sum(sha(reference/name)==sha(fresh/name) for name in names)
            print(f"{saved_stage}: {identical}/{len(names)} files byte-identical")
        print("Same MILP loan IDs:",np.array_equal(old_masks["MILP"],new_masks["MILP"]))
        print("All baseline loan IDs identical: True")
    # Greedy edge cases: skip infeasible high-ranked loans, keep scanning, and
    # never accept negative profit even if it is riskless.
    tiny=pd.DataFrame({"application_id":["a","b","c","d"],"loan_id":["l1","l2","l3","l4"],
                       "A_i":[6.,3.,2.,1.],"EL_i":[1.,4.,1.,0.],"P_i":[100.,30.,10.,-1.]})
    for name in METHODS[1:]:
        assert np.array_equal(greedy_select(tiny,5.,2.,name),[False,False,True,False])
    tie=pd.DataFrame({"application_id":["z","a"],"loan_id":["l1","l2"],
                      "A_i":[2.,2.],"EL_i":[1.,1.],"P_i":[2.,2.]})
    for name in METHODS[1:]:
        assert np.array_equal(greedy_select(tie,2.,1.,name),[False,True])
    print("PASS: baseline reproducibility, same constraints, candidate validity, tie breaking, and metrics.")

if __name__=="__main__":
    main()
