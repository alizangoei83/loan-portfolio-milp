"""Fair comparison of reference MILP with three deterministic greedy baselines."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate
from step04_optimize import optimize, coefficients, validate_solution, metrics

ROOT = Path(__file__).resolve().parent
METHODS = ("MILP", "Greedy Ratio", "Profit First", "Risk First")
BASELINES = METHODS[1:]
COLORS = ("#146c72", "#7396b7", "#ae8465", "#8d94a2")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig",
              lineterminator="\n", float_format="%.15g")


def greedy_select(p, B, L, method):
    """Sort every candidate once; skip a loan if infeasible, and keep scanning.

    Exact score ties use ascending application_id. The method is deliberately
    simple: no post-selection swaps or MILP information enter a baseline.
    """
    a, e, v = coefficients(p)
    require(np.isfinite([B, L]).all() and B >= 0 and L >= 0, "Invalid caps")
    ids = p.application_id.astype(str).to_numpy()
    keys = {"Greedy Ratio": -v/a, "Profit First": -v, "Risk First": e}
    require(method in keys, f"Unknown baseline: {method}")
    order = np.lexsort((ids, keys[method]))
    x = np.zeros(len(p), dtype=bool)
    used_a = used_e = 0.0
    for i in order:
        if v[i] <= 0:
            continue
        if used_a + a[i] <= B and used_e + e[i] <= L:
            x[i] = True
            used_a += a[i]
            used_e += e[i]
    return validate_solution(a, e, v, x.astype(float), B, L)


def load_reference(p, parameter_file, milp_output):
    s = json.loads((milp_output/"summary.json").read_text(encoding="utf-8"))
    require(s["configuration"]["parameter_sha256"] == sha(parameter_file),
            "MILP result was built from different coefficients; rebuild step 04")
    d = pd.read_csv(milp_output/"loan_decisions.csv")
    require(d.application_id.tolist() == p.application_id.tolist() and
            d.loan_id.tolist() == p.loan_id.tolist(), "Reference IDs differ")
    for col in ["A_i", "EL_i", "P_i"]:
        require(np.allclose(d[col], p[col], rtol=1e-12, atol=1e-8),
                f"Reference {col} coefficients differ")
    B, L = s["configuration"]["budget_cap"], s["configuration"]["risk_cap"]
    a,e,v=coefficients(p)
    x=validate_solution(a,e,v,d.x_i.to_numpy(float),B,L)
    reference=metrics(p,x,B,L)
    require(np.isclose(reference["total_expected_net_profit"],s["portfolio"]["total_expected_net_profit"],
                       rtol=1e-12,atol=1e-6), "Reference profit does not match decisions")
    if s["quality"]["meets_requested_gap"] is not True:
        print("WARNING: reference MILP did not meet its requested optimality gap")
    return x,B,L,s


def compare(p, B, L, milp_mask, milp_quality):
    """Reusable in sensitivity stage: keep all algorithms on identical caps."""
    a,e,v=coefficients(p)
    x=validate_solution(a,e,v,milp_mask.astype(float),B,L)
    masks={"MILP":x}
    masks.update({name:greedy_select(p,B,L,name) for name in BASELINES})
    ref=float(v[x].sum())
    bound=float(milp_quality["objective_upper_bound"])
    records=[]
    for name in METHODS:
        m=metrics(p,masks[name],B,L)
        profit=m["total_expected_net_profit"]
        require(profit <= bound+1e-4, f"{name} exceeds MILP upper bound")
        # A time-limited incumbent may lose to a heuristic. Report it honestly.
        gain=ref-profit
        records.append({"method":name,**m,"milp_profit_improvement":gain,
                        "milp_profit_improvement_percent":100*gain/profit if profit>0 else None,
                        "fraction_of_milp_profit_percent":100*profit/ref if ref else None,
                        "feasible":True})
    return pd.DataFrame(records),masks


def figures(table, output):
    """Charts for the phase-4 article, generated only from computed metrics."""
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold","axes.grid":False,
                         "figure.dpi":120})
    output.mkdir(parents=True,exist_ok=True)
    metadata={"Software":"Phase3 Step05 reproducible comparison"}

    def single(col,title,ylabel,name,scale=1,fmt="{:.2f}"):
        fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
        values=table[col].to_numpy(float)/scale
        bars=ax.bar(table.method,values,color=COLORS,width=.65)
        ax.bar_label(bars,labels=[fmt.format(x) for x in values],padding=4,fontsize=10)
        ax.set_ylim(0,max(values)*1.17 if max(values)>0 else 1)
        ax.set_title(title,pad=14)
        ax.set_ylabel(ylabel);ax.yaxis.grid(True,alpha=.22);ax.set_axisbelow(True)
        fig.savefig(output/name,dpi=240,metadata=metadata)
        plt.close(fig)
    single("total_expected_net_profit","Expected net profit by selection method",
           "Expected profit (million dataset currency units)","01_profit_comparison.png",
           1e6)
    single("selected_loans","Number of selected loans","Loans","02_selected_loans.png",1,"{:,.0f}")
    single("total_ecl","Expected credit loss of selected portfolios",
           "ECL (million dataset currency units)","03_ecl_comparison.png",1e6)
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    idx=np.arange(len(table))
    for k,color,shift,label in [("budget_utilization_percent","#146c72",-.18,"Budget"),
                               ("risk_utilization_percent","#b0783a",.18,"Risk cap")]:
        values=table[k].to_numpy(float)
        bars=ax.bar(idx+shift,values,width=.33,label=label,color=color)
        ax.bar_label(bars,labels=[f"{v:.2f}%" for v in values],padding=3,fontsize=9)
    ax.axhline(100,color="#555555",linestyle="--",linewidth=1,label="Resource limit")
    ax.set_xticks(idx,table.method);ax.set_ylim(0,115);ax.set_ylabel("Utilization (%)")
    ax.set_title("Budget and risk utilization",pad=12);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,frameon=False)
    ax.yaxis.grid(True,alpha=.22);ax.set_axisbelow(True)
    fig.savefig(output/"04_resource_utilization.png",dpi=240,metadata=metadata);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    t=table.loc[table.method.ne("MILP")]
    v=t.milp_profit_improvement_percent.to_numpy(float)
    bars=ax.bar(t.method,v,color=COLORS[1:],width=.6)
    ax.bar_label(bars,labels=[f"{z:.2f}%" for z in v],padding=4,fontsize=10)
    if np.isfinite(v).all() and min(v)>=0:
        ax.set_ylim(0,max(v)*1.2 if max(v)>0 else 1)
    ax.axhline(0,color="#555555",linewidth=.9)
    ax.set_title("MILP profit improvement over each baseline",pad=12)
    ax.set_ylabel("Improvement relative to baseline profit (%)")
    ax.yaxis.grid(True,alpha=.22);ax.set_axisbelow(True)
    fig.savefig(output/"05_profit_improvement.png",dpi=240,metadata=metadata);plt.close(fig)


def run(parameter_file, milp_output, output):
    output.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(parameter_file).sort_values("application_id").reset_index(drop=True)
    x,B,L,s=load_reference(p,parameter_file,milp_output)
    table,masks=compare(p,B,L,x,s["quality"])
    write_csv(table,output/"method_comparison.csv")
    improvement=table[["method","total_expected_net_profit","milp_profit_improvement",
                       "milp_profit_improvement_percent","fraction_of_milp_profit_percent"]]
    write_csv(improvement,output/"profit_improvement.csv")
    columns={"MILP":"x_milp","Greedy Ratio":"x_greedy_ratio",
             "Profit First":"x_profit_first","Risk First":"x_risk_first"}
    decisions=p[["application_id","loan_id","customer_id","risk_band","A_i",
                 "PD_i","EL_i","P_i"]].copy()
    for name in METHODS:
        decisions[columns[name]]=masks[name].astype(int)
    write_csv(decisions,output/"all_method_decisions.csv")
    resource=[];bands=[];overlap=[]
    for name in METHODS:
        row=table.loc[table.method.eq(name)].iloc[0]
        for cap,amount,slack,util,label in [
            ("budget_cap","total_allocated_amount","budget_slack","budget_utilization_percent","budget"),
            ("risk_cap","total_ecl","risk_slack","risk_utilization_percent","ecl")]:
            resource.append({"method":name,"constraint":label,"cap":row[cap],
                             "used":row[amount],"slack":row[slack],"utilization_percent":row[util]})
        selected=p.loc[masks[name]]
        by=selected.groupby("risk_band",sort=True,as_index=False).agg(
            selected_loans=("loan_id","size"),allocated_amount=("A_i","sum"),
            total_ecl=("EL_i","sum"),total_profit=("P_i","sum"))
        by.insert(0,"method",name);bands.append(by)
        # Compare selected set with the reference, not the order of selection.
        both=int((masks[name]&x).sum());union=int((masks[name]|x).sum())
        overlap.append({"method":name,"shared_with_milp":both,"union_with_milp":union,
                        "jaccard_similarity_percent":100*both/union if union else None})
    write_csv(pd.DataFrame(resource),output/"constraint_comparison.csv")
    write_csv(pd.concat(bands,ignore_index=True),output/"composition_by_risk_band.csv")
    write_csv(pd.DataFrame(overlap),output/"selection_overlap.csv")
    # Keep JSON standard-compliant even if a future scenario has zero reference profit.
    rows=json.loads(table.to_json(orient="records",double_precision=15))
    summary={"configuration":{"parameter_sha256":sha(parameter_file),
                              "milp_summary_sha256":sha(milp_output/"summary.json"),
                              "budget_cap":B,"risk_cap":L,
                              "methods":list(METHODS),
                              "tie_breaker":"ascending application_id",
                              "nonpositive_profits":"not selected; scan all remaining candidates",
                              "candidate_count":len(p)},
             "milp_quality":s["quality"],"methods":rows}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True,
                                                   allow_nan=False)+"\n",encoding="utf-8")
    figures(table,output/"figures")
    print(table[["method","selected_loans","total_expected_net_profit","total_allocated_amount",
                 "total_ecl","milp_profit_improvement_percent"]].to_string(index=False))
    print("Outputs:",output)
    return table,masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/data.zip")
    parser.add_argument("--clean-output",type=Path,default=ROOT/"outputs")
    parser.add_argument("--parameter-output",type=Path,default=ROOT/"outputs_step03")
    parser.add_argument("--milp-output",type=Path,default=ROOT/"outputs_step04")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs_step05")
    parser.add_argument("--skip-rebuild",action="store_true",help="Use verified step 03 and step 04 outputs")
    args=parser.parse_args()
    if not args.skip_rebuild:
        clean(args.data,args.clean_output)
        estimate(args.data,args.clean_output/"candidate_pool.csv",args.parameter_output)
        optimize(args.parameter_output/"loan_parameters.csv",args.milp_output)
    run(args.parameter_output/"loan_parameters.csv",args.milp_output,args.output)

if __name__=="__main__":
    main()
