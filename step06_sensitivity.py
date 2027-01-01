"""Sensitivity analysis: phase-2 budget/risk grid and fixed-cap LGD stress test."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import multiprocessing as mp
import json
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate
from step04_optimize import optimize, coefficients, validate_solution, solve_portfolio, GAP
from step05_compare_baselines import run as compare_main, compare, load_reference, METHODS, COLORS

ROOT=Path(__file__).resolve().parent
BUDGET_LEVELS=(.60,.75,.90,1.00)
RISK_LEVELS=(.50,.75,1.00)
LGD_LEVELS=(.60,.70,.90,1.00)
COLS={"MILP":"milp","Greedy Ratio":"greedy_ratio","Profit First":"profit_first","Risk First":"risk_first"}


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(df,path):
    df.to_csv(path,index=False,encoding="utf-8-sig",lineterminator="\n",float_format="%.15g")


def round_down(value):
    # Factors and reference caps are decimal currency quantities. Avoid binary
    # floating point turning an exact cent into one cent less.
    from decimal import Decimal, ROUND_FLOOR
    return float(Decimal(str(value)).quantize(Decimal("0.01"),rounding=ROUND_FLOOR))


def cap(base,ratio):
    from decimal import Decimal, ROUND_FLOOR
    return float((Decimal(str(base))*Decimal(str(ratio))).quantize(Decimal("0.01"),rounding=ROUND_FLOOR))


def scenario_definitions(B0,L0,lgd0):
    out=[]
    for b in BUDGET_LEVELS:
        for l in RISK_LEVELS:
            out.append({"scenario_id":f"B{int(b*100):03d}_L{int(l*100):03d}",
                        "analysis":"budget_risk","budget_multiplier":b,"risk_multiplier":l,
                        "budget_cap":cap(B0,b),"risk_cap":cap(L0,l),"lgd":lgd0,
                        "is_reference":b==1 and l==1})
    for lgd in LGD_LEVELS:
        out.append({"scenario_id":f"LGD{round(lgd*100):03d}",
                    "analysis":"lgd","budget_multiplier":1.0,"risk_multiplier":1.0,
                    "budget_cap":B0,"risk_cap":L0,"lgd":lgd,"is_reference":False})
    return out


def scenario_parameters(base,lgd):
    if lgd==float(base.LGD_i.iloc[0]):
        return base.copy()
    p=base.copy()
    p["LGD_i"]=lgd
    p["EL_i"]=p.PD_i*p.EAD_i*lgd
    p["P_i"]=p.Revenue_i-p.FC_i-p.OC_i-p.AC_i-p.EL_i
    p["score_i"]=p.P_i/p.A_i
    p["profit_sign"]=np.select([p.P_i.gt(0),p.P_i.lt(0)],
                                ["positive","negative"],default="zero")
    return p


def certify(a,e,v,x,B,L):
    return validate_solution(a,e,v,x.astype(float),B,L)


def fast_certified_milp(p,B,L,gap=GAP):
    """Solve same BILP using LP-guided binary neighborhoods and a GLOBAL upper bound.

    Fixed variables outside each neighborhood are temporary, NOT assumed optimal.
    For any nonnegative dual y and ANY feasible binary x, P*x is at most
      y1*B + y2*L + sum(max(0,P_i-y1*A_i-y2*EL_i)).
    Return only with a globally certified target gap, or fall back to full MILP.
    """
    a,e,v=coefficients(p)
    r=linprog(-v,A_ub=np.stack([a,e]),b_ub=[B,L],bounds=(0,1),method="highs-ipm")
    require(r.success,"LP relaxation failed")
    y=np.maximum(0,-r.ineqlin.marginals)
    reduced=v-y[0]*a-y[1]*e
    ub=float(y[0]*B+y[1]*L+np.maximum(reduced,0).sum())+1e-6
    # Round down the fractional LP point; positive profits only.
    incumbent=(r.x>=1-1e-9)&(v>0)
    if a[incumbent].sum()>B+1e-7 or e[incumbent].sum()>L+1e-7:
        for i in np.flatnonzero(incumbent)[np.argsort(v[incumbent],kind="stable")]:
            incumbent[i]=False
            if a[incumbent].sum()<=B and e[incumbent].sum()<=L:
                break
    incumbent=certify(a,e,v,incumbent,B,L)
    best=float(v[incumbent].sum())
    # Rank by the LP reduced-cost magnitude, with fixed deterministic ID order.
    ranks=np.lexsort((np.arange(len(v)),np.abs(reduced)))
    ranks=ranks[v[ranks]>0]
    fractional=np.flatnonzero((r.x>1e-9)&(r.x<1-1e-9)&(v>0))
    base=incumbent.copy()
    last_status=None;used_k=0
    for k in (64,128,256,512,1024,2048):
        ix=np.union1d(ranks[:k],fractional)
        if not len(ix):
            break
        fixed=base.copy();fixed[ix]=False
        b=B-float(a[fixed].sum());l=L-float(e[fixed].sum())
        if b<0 or l<0:
            continue
        fixed_profit=float(v[fixed].sum())
        local_gap=max(1e-9,min(.01,.35*gap*max(best,1)/max(ub-fixed_profit,1)))
        s=milp(-v[ix],integrality=np.ones(len(ix),np.uint8),bounds=Bounds(0,1),
               constraints=LinearConstraint(csc_matrix(np.stack([a[ix],e[ix]])),
                                            [-np.inf,-np.inf],[b,l]),
               options={"time_limit":8.0,"mip_rel_gap":local_gap})
        used_k=len(ix);last_status=int(s.status)
        if s.x is not None and np.isfinite(s.x).all() and np.max(np.abs(s.x-np.rint(s.x)))<=1e-5:
            x=fixed.copy(); x[ix]=np.rint(s.x).astype(bool)
            if a[x].sum()<=B+1e-6 and e[x].sum()<=L+1e-6:
                z=float(v[x].sum())
                if z>best:
                    incumbent=x;best=z
        rel=max(0,ub-best)/max(abs(best),1e-12)
        if rel<=gap:
            incumbent=certify(a,e,v,incumbent,B,L)
            return incumbent,{"solver":"highs_lp_guided_milp","solver_status":"globally_certified_within_tolerance",
                  "requested_relative_gap":gap,"objective_upper_bound":max(ub,best),
                  "absolute_optimality_gap_bound":max(0,ub-best),
                  "relative_optimality_gap_bound":rel,"relative_optimality_gap_percent":100*rel,
                  "meets_requested_gap":True,"neighborhood_size":used_k,"last_local_status":last_status}
    # Full exact-model call if the accelerated solve has not certified the target.
    x,q=solve_portfolio(p,B,L,"highs",gap,120)
    z=float(v[x].sum())
    if best>z:
        x=incumbent;z=best
    bound=max(z,min(ub,float(q["objective_upper_bound"])))
    rel=(bound-z)/max(abs(z),1e-12)
    return certify(a,e,v,x,B,L),{"solver":"highs_full_milp_fallback",
                "solver_status":"globally_certified_within_tolerance" if rel<=gap else "gap_target_not_met",
                "requested_relative_gap":gap,"objective_upper_bound":bound,
                "absolute_optimality_gap_bound":bound-z,"relative_optimality_gap_bound":rel,
                "relative_optimality_gap_percent":100*rel,"meets_requested_gap":bool(rel<=gap),
                "neighborhood_size":used_k,"last_local_status":last_status}


def process_one(parameter_file,milp_output,scenario):
    base=pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    p=scenario_parameters(base,scenario["lgd"])
    B,L=scenario["budget_cap"],scenario["risk_cap"]
    if scenario["is_reference"]:
        x,b,l,s=load_reference(base,parameter_file,milp_output)
        require(B==b and L==l,"Reference cap mismatch")
        quality={k:s["quality"][k] for k in ["solver","solver_status","requested_relative_gap",
                    "objective_upper_bound","absolute_optimality_gap_bound",
                    "relative_optimality_gap_bound","relative_optimality_gap_percent","meets_requested_gap"]}
        quality.update({"neighborhood_size":None,"last_local_status":None})
    else:
        x,quality=fast_certified_milp(p,B,L)
    table,masks=compare(p,B,L,x,quality)
    # Both methods use exactly the same scenario parameters.
    return scenario,table,masks,quality


def figures(results,output):
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold","figure.dpi":120})
    meta={"Software":"Phase3 Step06 reproducible sensitivity"}
    grid=results.loc[results.analysis.eq("budget_risk")]
    ref=results.loc[results.is_reference]
    lgd=pd.concat([results.loc[results.analysis.eq("lgd")],ref]).sort_values(["method","lgd"])
    def lines(table,xcol,xlabel,title,name):
        fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
        for method,color in zip(METHODS,COLORS):
            t=table.loc[table.method.eq(method)].sort_values(xcol)
            ax.plot(t[xcol]*100,t.total_expected_net_profit/1e6,"o-",label=method,color=color,lw=2)
        ax.set_title(title,pad=12);ax.set_xlabel(xlabel);ax.set_ylabel("Expected profit (million units)")
        ax.grid(alpha=.22);ax.legend(loc="best",frameon=False)
        fig.savefig(output/name,dpi=240,metadata=meta);plt.close(fig)
    lines(grid.loc[grid.risk_multiplier.eq(1)],"budget_multiplier","Budget (% of reference)",
          "Budget sensitivity at reference risk cap","01_budget_sensitivity.png")
    lines(grid.loc[grid.budget_multiplier.eq(1)],"risk_multiplier","Risk cap (% of reference)",
          "Risk sensitivity at reference budget","02_risk_sensitivity.png")
    lines(lgd,"lgd","LGD (%)","LGD sensitivity at fixed budget and risk cap","03_lgd_sensitivity.png")
    opt=grid.loc[grid.method.eq("MILP")]
    def heatmap(pivot,title,fmt,name,label,cmap):
        fig,ax=plt.subplots(figsize=(7.4,5.5),layout="constrained")
        a=pivot.to_numpy(float)
        im=ax.imshow(a,cmap=cmap,aspect="auto")
        ax.set_xticks(np.arange(len(pivot.columns)),[f"{100*j:.0f}%" for j in pivot.columns])
        ax.set_yticks(np.arange(len(pivot.index)),[f"{100*j:.0f}%" for j in pivot.index])
        ax.set_xlabel("Risk cap (% of reference)");ax.set_ylabel("Budget (% of reference)")
        ax.set_title(title,pad=14)
        threshold=(np.nanmax(a)+np.nanmin(a))/2
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j,i,fmt.format(a[i,j]),ha="center",va="center",
                        color="white" if a[i,j] < threshold else "#17212b",fontweight="bold")
        fig.colorbar(im,ax=ax,label=label,shrink=.82)
        fig.savefig(output/name,dpi=240,metadata=meta);plt.close(fig)
    pivot=opt.pivot(index="budget_multiplier",columns="risk_multiplier",values="total_expected_net_profit")/1e6
    heatmap(pivot,"MILP expected profit across scenarios","{:.2f}","04_profit_heatmap.png",
            "Million currency units","viridis")
    greedy=grid.loc[grid.method.eq("Greedy Ratio")]
    pivot=greedy.pivot(index="budget_multiplier",columns="risk_multiplier",values="milp_profit_improvement_percent")
    heatmap(pivot,"MILP gain over Greedy Ratio","{:.2f}%","05_greedy_gain_heatmap.png",
            "Profit improvement (%)","viridis")
    fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
    for color,risk in zip(("#7396b7","#b0783a","#146c72"),RISK_LEVELS):
        t=opt.loc[opt.risk_multiplier.eq(risk)].sort_values("budget_multiplier")
        ax.plot(t.budget_multiplier*100,t.selected_loans,"o-",lw=2,color=color,label=f"Risk cap {risk:.0%}")
    ax.set_xlabel("Budget (% of reference)");ax.set_ylabel("Selected loans")
    ax.set_title("MILP portfolio size across resource scenarios",pad=12);ax.grid(alpha=.22)
    ax.legend(frameon=False)
    fig.savefig(output/"06_selected_loans_sensitivity.png",dpi=240,metadata=meta);plt.close(fig)


def run(parameter_file,milp_output,output,workers=4):
    parameter_file=Path(parameter_file).resolve();milp_output=Path(milp_output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    base=pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    _,B0,L0,s=load_reference(base,parameter_file,milp_output)
    lgd0=float(base.LGD_i.iloc[0])
    specs=scenario_definitions(B0,L0,lgd0)
    found={}
    if workers==1:
        for spec in specs:
            result=process_one(parameter_file,milp_output,spec)
            found[spec["scenario_id"]]=result
            print_result(result,len(found),len(specs))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            jobs={pool.submit(process_one,parameter_file,milp_output,sc):sc for sc in specs}
            for job in as_completed(jobs):
                result=job.result()
                found[result[0]["scenario_id"]]=result
                print_result(result,len(found),len(specs))
    all_rows=[];quality_rows=[]
    decisions=base[["application_id","loan_id","customer_id"]].copy()
    new_cols={}
    for spec in specs:
        _,table,masks,q=found[spec["scenario_id"]]
        table=table.copy()
        for key in reversed(list(spec.keys())):
            # metrics already contains caps; verify and don't duplicate.
            if key in table:
                require(np.allclose(table[key],spec[key]),"Scenario cap mismatch")
            else:
                table.insert(0,key,spec[key])
        table["milp_certified_gap_percent"]=q["relative_optimality_gap_percent"]
        table["milp_gap_target_met"]=q["meets_requested_gap"]
        all_rows.append(table)
        quality_rows.append({**spec,**q})
        for method in METHODS:
            new_cols[f"{spec['scenario_id']}__{COLS[method]}"]=masks[method].astype(np.uint8)
    decisions=pd.concat([decisions,pd.DataFrame(new_cols)],axis=1)
    results=pd.concat(all_rows,ignore_index=True)
    qualities=pd.DataFrame(quality_rows)
    write_csv(pd.DataFrame(specs),output/"scenario_definitions.csv")
    write_csv(results,output/"scenario_results.csv")
    write_csv(qualities,output/"solver_quality.csv")
    write_csv(decisions,output/"scenario_decisions.csv")
    grid=results.loc[results.analysis.eq("budget_risk")]
    ref=results.loc[results.is_reference]
    write_csv(grid.loc[grid.risk_multiplier.eq(1)],output/"budget_sensitivity.csv")
    write_csv(grid.loc[grid.budget_multiplier.eq(1)],output/"risk_sensitivity.csv")
    write_csv(pd.concat([results.loc[results.analysis.eq("lgd")],ref]).sort_values(["lgd","method"]),
              output/"lgd_sensitivity.csv")
    opt=grid.loc[grid.method.eq("MILP")]
    write_csv(opt.pivot(index="budget_multiplier",columns="risk_multiplier",values="total_expected_net_profit")
              .reset_index(),output/"profit_heatmap.csv")
    greed=grid.loc[grid.method.eq("Greedy Ratio")]
    write_csv(greed.pivot(index="budget_multiplier",columns="risk_multiplier",values="milp_profit_improvement_percent")
              .reset_index(),output/"greedy_gain_heatmap.csv")
    summary={"configuration":{"parameter_sha256":sha(parameter_file),
                             "reference_milp_summary_sha256":sha(milp_output/"summary.json"),
                             "reference_budget":B0,"reference_risk":L0,"reference_lgd":lgd0,
                             "budget_multipliers":list(BUDGET_LEVELS),"risk_multipliers":list(RISK_LEVELS),
                             "lgd_stress_levels":list(LGD_LEVELS),"methods":list(METHODS),
                             "distinct_scenarios":len(specs),"method_scenario_results":len(results),
                             "lgd_sensitivity_fixed_absolute_caps":True,
                             "requested_relative_gap":GAP},
             "quality":{"all_feasible":bool(results.feasible.all()),
                        "all_gap_targets_met":bool(qualities.meets_requested_gap.all()),
                        "max_certified_gap_percent":float(qualities.relative_optimality_gap_percent.max()),
                        "milp_beats_all_baselines_in_every_scenario":bool(
                           results.loc[results.method.ne("MILP"),"milp_profit_improvement"].ge(-1e-6).all())},
             "grid_greedy_improvement_min_percent":float(greed.milp_profit_improvement_percent.min()),
             "grid_greedy_improvement_max_percent":float(greed.milp_profit_improvement_percent.max())}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    figures(results,output/"figures")
    print("All scenarios feasible:",summary["quality"]["all_feasible"],"; gap targets:",summary["quality"]["all_gap_targets_met"],flush=True)
    return results,qualities


def print_result(result,n,total):
    sc,table,_,q=result
    m=table.iloc[0]
    print(f"[{n:02d}/{total}] {sc['scenario_id']:12s} MILP profit {m.total_expected_net_profit:,.2f} "
          f"gap {q['relative_optimality_gap_percent']:.8f}% ({q['solver']})",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/data.zip")
    parser.add_argument("--clean-output",type=Path,default=ROOT/"outputs")
    parser.add_argument("--parameter-output",type=Path,default=ROOT/"outputs_step03")
    parser.add_argument("--milp-output",type=Path,default=ROOT/"outputs_step04")
    parser.add_argument("--baseline-output",type=Path,default=ROOT/"outputs_step05")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs_step06")
    parser.add_argument("--workers",type=int,default=4,help="Use 1 worker for sequential processing")
    parser.add_argument("--skip-rebuild",action="store_true",help="Use verified reference steps 03 and 04")
    args=parser.parse_args()
    require(args.workers>=1,"workers must be positive")
    if not args.skip_rebuild:
        clean(args.data,args.clean_output)
        estimate(args.data,args.clean_output/"candidate_pool.csv",args.parameter_output)
        optimize(args.parameter_output/"loan_parameters.csv",args.milp_output)
        compare_main(args.parameter_output/"loan_parameters.csv",args.milp_output,args.baseline_output)
    run(args.parameter_output/"loan_parameters.csv",args.milp_output,args.output,args.workers)


if __name__=="__main__":
    main()
