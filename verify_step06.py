"""Rebuild steps 02--06, test every scenario, and compare saved outputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math
import argparse

import numpy as np
import pandas as pd

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate
from step04_optimize import optimize, coefficients, validate_solution, metrics, GAP
from step05_compare_baselines import run as compare_main, greedy_select, METHODS
from step06_sensitivity import run, scenario_parameters, scenario_definitions, COLS
from verify_step03 import compare_directory

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data/data.zip"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def validate(parameter_file,milp_output,comparison_output,sensitivity_output):
    base=pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    ref=json.loads((milp_output/"summary.json").read_text(encoding="utf-8"))
    B0,L0=ref["configuration"]["budget_cap"],ref["configuration"]["risk_cap"]
    specs=scenario_definitions(B0,L0,float(base.LGD_i.iloc[0]))
    result=pd.read_csv(sensitivity_output/"scenario_results.csv")
    quality=pd.read_csv(sensitivity_output/"solver_quality.csv")
    dec=pd.read_csv(sensitivity_output/"scenario_decisions.csv")
    assert len(specs)==16 and len(result)==64 and len(quality)==16
    assert len(dec)==77017 and dec.application_id.tolist()==base.application_id.tolist()
    assert dec.loan_id.tolist()==base.loan_id.tolist()
    assert result.feasible.all() and quality.meets_requested_gap.all()
    assert (quality.relative_optimality_gap_bound<=GAP+1e-12).all()
    assert quality.scenario_id.tolist()==[s["scenario_id"] for s in specs]
    for sc in specs:
        sid=sc["scenario_id"]; B=sc["budget_cap"];L=sc["risk_cap"]
        p=scenario_parameters(base,sc["lgd"])
        a,e,v=coefficients(p)
        row=result.loc[result.scenario_id.eq(sid)]
        assert row.method.tolist()==list(METHODS)
        q=quality.loc[quality.scenario_id.eq(sid)].iloc[0]
        if sc["analysis"]=="lgd":
            assert B==B0 and L==L0
            np.testing.assert_allclose(e,p.PD_i*p.EAD_i*sc["lgd"])
            np.testing.assert_allclose(v,p.Revenue_i-p.FC_i-p.OC_i-p.AC_i-p.EL_i,
                                       rtol=1e-9,atol=1e-8)
        objective={}
        for method in METHODS:
            z=dec[f"{sid}__{COLS[method]}"].to_numpy()
            assert np.isin(z,[0,1]).all()
            x=validate_solution(a,e,v,z.astype(float),B,L)
            if method!="MILP":
                assert np.array_equal(x,greedy_select(p,B,L,method))
            elif sc["is_reference"]:
                d=pd.read_csv(milp_output/"loan_decisions.csv")
                assert np.array_equal(x,d.x_i.to_numpy(bool))
            actual=metrics(p,x,B,L)
            reported=row.loc[row.method.eq(method)].iloc[0]
            assert reported.lgd==sc["lgd"] or math.isclose(reported.lgd,sc["lgd"],rel_tol=1e-12)
            for k,value in actual.items():
                assert math.isclose(float(reported[k]),value,rel_tol=1e-10,abs_tol=1e-6),(sid,method,k)
            objective[method]=actual["total_expected_net_profit"]
            assert objective[method]<=q.objective_upper_bound+1e-4
        gap=q.objective_upper_bound-objective["MILP"]
        assert gap>=-1e-5
        assert math.isclose(gap,q.absolute_optimality_gap_bound,rel_tol=1e-7,abs_tol=1e-5)
        for method in METHODS:
            reported=row.loc[row.method.eq(method)].iloc[0]
            gain=objective["MILP"]-objective[method]
            assert math.isclose(reported.milp_profit_improvement,gain,abs_tol=1e-5,rel_tol=1e-9)
            assert math.isclose(reported.milp_profit_improvement_percent,100*gain/objective[method],
                                abs_tol=1e-8,rel_tol=1e-9)
    # Reference results must agree with stage 05 for all four methods.
    old=pd.read_csv(comparison_output/"method_comparison.csv")
    r=result.loc[result.is_reference].reset_index(drop=True)
    for k in ["total_expected_net_profit","selected_loans","total_ecl","total_allocated_amount"]:
        np.testing.assert_allclose(r[k],old[k],rtol=1e-12,atol=1e-6)
    # Objective cannot decrease as a resource cap grows (within certified gap).
    m=result.loc[result.method.eq("MILP")].merge(
        quality[["scenario_id","objective_upper_bound"]],on="scenario_id")
    grid=m.loc[m.analysis.eq("budget_risk")]
    for col,other in [("budget_multiplier","risk_multiplier"),("risk_multiplier","budget_multiplier")]:
        for _,group in grid.groupby(other):
            t=group.sort_values(col)
            for i in range(len(t)-1):
                assert t.iloc[i].total_expected_net_profit<=t.iloc[i+1].objective_upper_bound+1e-4
    lgd=m.loc[m.analysis.eq("lgd")|m.is_reference].sort_values("lgd")
    for i in range(len(lgd)-1):
        assert lgd.iloc[i+1].total_expected_net_profit<=lgd.iloc[i].objective_upper_bound+1e-4
    return result,quality,dec

def compare_outputs(reference,fresh):
    names=sorted(z.relative_to(reference) for z in reference.rglob("*") if z.is_file())
    assert names==sorted(z.relative_to(fresh) for z in fresh.rglob("*") if z.is_file())
    identical=sum(sha(reference/name)==sha(fresh/name) for name in names)
    print(f"{reference.name}: {identical}/{len(names)} files byte-identical",flush=True)
    return identical,len(names)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--skip-upstream",action="store_true",help="Re-solve all scenarios from saved verified reference")
    args=parser.parse_args()
    assert sha(DATA)=="6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936"
    old,oq,od=validate(ROOT/"outputs_step03/loan_parameters.csv",ROOT/"outputs_step04",
                       ROOT/"outputs_step05",ROOT/"outputs_step06")
    with TemporaryDirectory(dir=ROOT) as td:
        tmp=Path(td)
        if args.skip_upstream:
            parameter=ROOT/"outputs_step03/loan_parameters.csv";milp=ROOT/"outputs_step04";comparison=ROOT/"outputs_step05"
        else:
            clean(DATA,tmp/"step02")
            estimate(DATA,tmp/"step02/candidate_pool.csv",tmp/"step03")
            parameter=tmp/"step03/loan_parameters.csv"
            milp=tmp/"step04";comparison=tmp/"step05"
            optimize(parameter,milp)
            compare_main(parameter,milp,comparison)
            for name,actual in [("outputs","step02"),("outputs_step03","step03")]:
                a,n=compare_directory(ROOT/name,tmp/actual)
                print(f"{name}: {a}/{n} files byte-identical",flush=True)
            compare_outputs(ROOT/"outputs_step04",milp)
            compare_outputs(ROOT/"outputs_step05",comparison)
        run(parameter,milp,tmp/"step06",args.workers)
        new,nq,nd=validate(parameter,milp,comparison,tmp/"step06")
        # Baselines are deterministic; a different platform may yield an alternate
        # MILP incumbent within the same global gap. Verify all numeric bounds.
        for sc in oq.scenario_id:
            for method in METHODS[1:]:
                col=f"{sc}__{COLS[method]}"
                assert np.array_equal(od[col],nd[col])
            oo=old.loc[old.scenario_id.eq(sc)&old.method.eq("MILP")].iloc[0]
            nn=new.loc[new.scenario_id.eq(sc)&new.method.eq("MILP")].iloc[0]
            a=oq.loc[oq.scenario_id.eq(sc)].iloc[0];b=nq.loc[nq.scenario_id.eq(sc)].iloc[0]
            allowed=max(a.absolute_optimality_gap_bound,b.absolute_optimality_gap_bound)+1e-4
            assert abs(oo.total_expected_net_profit-nn.total_expected_net_profit)<=allowed
        a,n=compare_outputs(ROOT/"outputs_step06",tmp/"step06")
        print("All baseline decisions identical: True",flush=True)
        print("All MILP decisions identical:",all(np.array_equal(od[c],nd[c])
              for c in od.columns if c.endswith("__milp")),flush=True)
    print("PASS: 64 feasible portfolios, all global gap targets, reference consistency, and sensitivity behavior.",flush=True)

if __name__=="__main__":
    main()
