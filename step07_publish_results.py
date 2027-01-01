"""Publish tables and article figures from verified stages 02–06 (no re-optimization).
Python regenerates data cells of the artifact-tool-authored XLSX layout using OOXML.
Run from any working directory: python step07_publish_results.py
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent
METHODS = ["MILP", "Greedy Ratio", "Profit First", "Risk First"]
MONEY = '#,##0.00;[Red](#,##0.00);–'
INT = '#,##0'
PCT = '0.00%'
TINY = '0.00000000%'
DEC = '0.0000'
MILLION = '#,##0.00'
COLORS = ['#22577A', '#D18D2A', '#438477', '#8265A5']
FIGURES = [
    ('01_profit_comparison', 'Expected net profit by method', 'outputs_step05/method_comparison.csv'),
    ('02_selected_loans', 'Selected loans by method', 'outputs_step05/method_comparison.csv'),
    ('03_ecl_comparison', 'Expected credit loss and common risk limit', 'outputs_step05/method_comparison.csv'),
    ('04_resource_utilization', 'Budget and ECL limit utilization', 'outputs_step05/method_comparison.csv'),
    ('05_profit_improvement', 'MILP relative gain over each baseline', 'outputs_step05/profit_improvement.csv'),
    ('06_budget_sensitivity', 'Profit by budget (ECL cap fixed)', 'outputs_step06/budget_sensitivity.csv'),
    ('07_risk_sensitivity', 'Profit by ECL limit (budget fixed)', 'outputs_step06/risk_sensitivity.csv'),
    ('08_lgd_sensitivity', 'Profit by LGD (both caps fixed)', 'outputs_step06/lgd_sensitivity.csv'),
    ('09_profit_heatmap', 'MILP profit by budget and ECL limits', 'outputs_step06/profit_heatmap.csv'),
    ('10_greedy_gain_heatmap', 'MILP gain over Greedy Ratio', 'outputs_step06/greedy_gain_heatmap.csv'),
    ('11_selected_loans_sensitivity', 'Selected loans by budget and ECL limit', 'outputs_step06/budget_sensitivity.csv; outputs_step06/risk_sensitivity.csv'),
    ('12_risk_band_composition', 'Selected principal by credit risk band', 'outputs_step05/composition_by_risk_band.csv'),
    ('13_risk_return', 'Expected net profit versus ECL', 'outputs_step05/method_comparison.csv'),
    ('14_candidate_flow', 'Application filtering and candidate pool', 'outputs/candidate_flow.csv'),
]

def scalar(value):
    if value == '':
        return None
    if value in ('True', 'False'):
        return value == 'True'
    try:
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f'Non-finite data: {value}')
        return int(x) if x.is_integer() else x
    except ValueError:
        return value

def read(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return [{k:scalar(v) for k,v in row.items()} for row in csv.DictReader(f)]

def fmt(key):
    if key in {'relative_optimality_gap_bound','requested_relative_gap'}:
        return TINY
    if key in {'budget_multiplier','risk_multiplier','lgd','recovery_rate','mean_pd','principal_weighted_pd','funding_cost_ratio','operating_cost_ratio','profit_per_allocated_amount'} or key.endswith('_percent'):
        return PCT
    if key in {'method','scenario_id','analysis','risk_band','loan_status','policy','solver','solver_status','stage','table','constraint','last_local_status','feasible','is_reference','meets_requested_gap','milp_gap_target_met'}:
        return None
    if any(s in key for s in ('amount','principal','profit','cost','slack','ecl','exposure','recovered','recovery_sum','disbursed','revenue','cap','upper_bound','absolute_optimality_gap')):
        if any(s in key for s in ('loans','customers','count')):
            return INT
        return MONEY
    return INT

def val(row,key):
    v=row[key]
    if isinstance(v,(int,float)) and not isinstance(v,bool) and key.endswith('_percent'):
        return v/100
    return v

def prettify(key):
    return key.replace('_',' ').replace('percent','(%)').replace('ecl','ECL').replace('lgd','LGD').replace('pd','PD').replace('milp','MILP').capitalize().replace('Ecl','ECL').replace('Lgd','LGD').replace('Milp','MILP').replace('Pd','PD')

def formula(f,value):
    return {'formula':f,'value':value}

def col(i):
    s=''
    while i:
        i,r=divmod(i-1,26); s=chr(65+r)+s
    return s

def sheet(name,title,headers,rows,formats,widths,source,notes=None):
    assert len(headers)==len(formats)==len(widths)
    assert all(len(row)==len(headers) for row in rows), name
    return {'name':name,'title':title,'headers':headers,'rows':rows,'formats':formats,'widths':widths,'source':source,'notes':notes or []}

def grid(name,title,path,keys=None,head=None,widths=None,notes=None, data=None):
    rows = read(path) if data is None else data
    keys = list(rows[0]) if keys is None else keys
    return sheet(name,title,head or [prettify(k) for k in keys],
                 [[val(row,k) for k in keys] for row in rows],
                 [fmt(k) for k in keys],widths or [max(15,min(32,len(prettify(k))+3)) for k in keys],path,notes)

def make_spec():
    cmp=read('outputs_step05/method_comparison.csv')
    cmp=[next(row for row in cmp if row['method']==m) for m in METHODS]
    ref=cmp[0]
    scen=read('outputs_step06/scenario_results.csv')
    defs=read('outputs_step06/scenario_definitions.csv')
    quality=read('outputs_step06/solver_quality.csv')
    audit=read('outputs/candidate_flow.csv')
    cal=read('outputs_step03/calibration_summary.csv')[0]
    par=read('outputs_step03/parameter_summary.csv')[0]
    assert len(defs)==16 and len(scen)==64 and len(quality)==16 and all(r['feasible'] for r in scen)
    assert set((r['scenario_id'],r['method']) for r in scen)==set((d['scenario_id'],m) for d in defs for m in METHODS)
    assert all(r['meets_requested_gap'] for r in quality)
    assert all(r['total_allocated_amount']<=r['budget_cap']+1e-5 and r['total_ecl']<=r['risk_cap']+1e-5 for r in scen)
    assert all(abs(r['total_expected_net_profit']-(r['total_interest_revenue']-r['total_ecl']-r['total_funding_cost']-r['total_operating_cost']-r['total_acquisition_cost']))<1e-4 for r in scen)
    assert ref['candidate_count']==audit[-1]['remaining']==par['candidate_count']
    lookup={(r['scenario_id'],r['method']):r for r in scen}
    scen=[lookup[(d['scenario_id'],m)] for d in defs for m in METHODS]
    srow={(r['scenario_id'],r['method']):i+6 for i,r in enumerate(scen)}
    for m in cmp:
        r=lookup[('B100_L100',m['method'])]
        for k in ('selected_loans','total_allocated_amount','total_ecl','total_expected_net_profit'):
            assert math.isclose(r[k],m[k],rel_tol=1e-10,abs_tol=1e-7), (m['method'],k)
    comparison_keys = ['total_expected_net_profit','selected_loans','selected_customers','selected_share_percent','total_allocated_amount','total_ecl','budget_cap','risk_cap','budget_slack','risk_slack','budget_utilization_percent','risk_utilization_percent','principal_weighted_pd','mean_pd','profit_per_allocated_amount','total_interest_revenue','total_funding_cost','total_operating_cost','total_acquisition_cost','milp_profit_improvement','milp_profit_improvement_percent','fraction_of_milp_profit_percent','feasible']
    cmp_row={k:6+i for i,k in enumerate(comparison_keys)}
    rows=[]
    for k in comparison_keys:
        row=[prettify(k)]
        for i,r in enumerate(cmp):
            c=col(i+3)
            if k=='milp_profit_improvement':
                row.append(formula(f'=$C$6-{c}6',ref['total_expected_net_profit']-r['total_expected_net_profit']))
            elif k=='milp_profit_improvement_percent':
                row.append(formula(f'=IFERROR(($C$6-{c}6)/{c}6,"n.a.")',(ref['total_expected_net_profit']/r['total_expected_net_profit']-1)))
            elif k=='fraction_of_milp_profit_percent':
                row.append(formula(f'=IFERROR({c}6/$C$6,"n.a.")',r['total_expected_net_profit']/ref['total_expected_net_profit']))
            else: row.append(val(r,k))
        rows.append(row)
    comp=sheet('Comparison','Reference portfolio | four methods',['Metric']+METHODS,rows,[None]*5,[37,20,20,20,20],'outputs_step05/method_comparison.csv', ['Same candidate pool, budget cap, risk cap and LGD for all methods. Monetary values are in dataset units.', 'Gain = (MILP profit − baseline profit) / baseline profit. Positive gain favors MILP.'])
    comp['row_formats']={str(cmp_row[k]):[None]+[fmt(k)]*4 for k in comparison_keys}
    profiles=[
       ('Candidate loans','Data Audit','D13',par['candidate_count'],INT),
       ('Expected net profit | MILP','Comparison','C6',ref['total_expected_net_profit'],MONEY),
       ('Reference selected loans','Comparison','C7',ref['selected_loans'],INT),
       ('Reference principal','Comparison','C10',ref['total_allocated_amount'],MONEY),
       ('Reference ECL','Comparison','C11',ref['total_ecl'],MONEY),
       ('Gain versus Greedy Ratio','Comparison',f'D{cmp_row["milp_profit_improvement_percent"]}',ref['total_expected_net_profit']/cmp[1]['total_expected_net_profit']-1,PCT),
       ('Gain versus Profit First','Comparison',f'E{cmp_row["milp_profit_improvement_percent"]}',ref['total_expected_net_profit']/cmp[2]['total_expected_net_profit']-1,PCT),
       ('Gain versus Risk First','Comparison',f'F{cmp_row["milp_profit_improvement_percent"]}',ref['total_expected_net_profit']/cmp[3]['total_expected_net_profit']-1,PCT)]
    ov_rows=[[name,formula(f"='{tab}'!{cell}",value),tab] for name,tab,cell,value,_ in profiles]
    ov_rows += [['Distinct scenarios',len(defs),'Scenario Design'],['Method × scenario portfolios',len(scen),'Scenarios'],['Feasible portfolios',sum(r['feasible'] for r in scen),'Scenarios'],['Maximum certified gap',max(r['relative_optimality_gap_bound'] for r in quality),'Solver Quality'],['Requested relative gap',quality[0]['requested_relative_gap'],'Solver Quality'],['Estimated LGD',cal['lgd'],'Calibration']]
    overview=sheet('Overview','Loan selection | publication results',['Indicator','Result','Detail sheet'],ov_rows,[None,INT,None],[39,24,24],'Stages 02–06; see source rows on each sheet.',[
       'All results are estimated on synthetic historical data; monetary values use the dataset units (no asserted currency).',
       'Fixed experimental results from externally solved portfolios. Excel does not solve the MILP.',
       'Every portfolio is feasible; the MILP solutions are globally certified within a nonzero gap tolerance.',
       'Run step07_publish_results.py to refresh this workbook and produce all article figures.'])
    overview['row_formats']={str(i+6):[None,p[4],None] for i,p in enumerate(profiles)}
    overview['row_formats'].update({str(i+6):[None,form,None] for i,form in [(11,TINY),(12,TINY),(13,PCT)]})
    audit_sheet=grid('Data Audit','Candidate filtering', 'outputs/candidate_flow.csv',head=['Filtering stage','Removed','Remaining'], widths=[41,17,19],notes=['Stages are sequential; the last remaining count is the optimization candidate pool.'])
    def vertical(name,title,path,record,notes):
        keys=list(record)
        sh=sheet(name,title,['Metric','Value'],[[prettify(k),val(record,k)] for k in keys],[None,None],[58,26],path,notes)
        sh['row_formats']={str(i+6):[None,fmt(k)] for i,k in enumerate(keys)}
        return sh
    calibration=vertical('Calibration','Estimated loss and cost parameters','outputs_step03/calibration_summary.csv',cal,['Historical Defaulted and Written Off loan records; absent collection records treated as zero recovery.', 'Funding and operating cost ratios calibrated from KPI totals.'])
    candidate=vertical('Candidate Parameters','Candidate-level aggregate estimates','outputs_step03/parameter_summary.csv',par,['Default acquisition-cost policy is per loan; repeated borrowers may duplicate acquisition costs.'])
    scen_keys=['scenario_id','method','total_expected_net_profit','selected_loans','total_allocated_amount','total_ecl','budget_cap','risk_cap','budget_utilization_percent','risk_utilization_percent','milp_profit_improvement_percent','feasible']
    scenario=grid('Scenarios','All method–scenario results','outputs_step06/scenario_results.csv',scen_keys,
      ['Scenario','Method','Net profit','Loans','Principal','ECL','Budget cap','ECL cap','Budget used','ECL cap used','MILP gain','Feasible'],
      [16,18,21,12,21,20,21,20,15,15,15,12],['Full precision and all 34 original fields: source CSV. Each scenario contains four methods.'],scen)
    econ=grid('Scenario Economics','Profit decomposition and portfolio quality','outputs_step06/scenario_results.csv',
      ['scenario_id','method','selected_customers','selected_share_percent','total_interest_revenue','total_funding_cost','total_operating_cost','total_acquisition_cost','total_ecl','principal_weighted_pd','mean_pd','profit_per_allocated_amount'],
      ['Scenario','Method','Customers','Share chosen','Interest revenue','Funding cost','Operating cost','Acquisition cost','ECL','Weighted PD','Mean PD','Profit / principal'],
      [16,18,15,16,21,20,20,20,20,16,14,18],data=scen)
    design=grid('Scenario Design','Experimental settings','outputs_step06/scenario_definitions.csv',head=['Scenario','Experiment','Budget / B0','Risk / L0','Budget cap','ECL cap','LGD','Reference'],widths=[16,19,17,17,22,22,16,14],notes=['LGD scenarios hold both absolute caps fixed. Reference is B100_L100.'])
    q=grid('Solver Quality','Global MILP optimality-gap certificates','outputs_step06/solver_quality.csv',
      ['scenario_id','solver','solver_status','objective_upper_bound','absolute_optimality_gap_bound','relative_optimality_gap_bound','requested_relative_gap','meets_requested_gap','neighborhood_size'],
      ['Scenario','Solver','Status','Profit upper bound','Abs. gap bound','Relative gap bound','Gap target','Target met','Neighborhood size'],
      [16,29,44,23,20,21,18,14,20],['Certificates bound the whole problem, not only the reduced subproblem. Nonzero gaps are reported, not exact optimality.'])
    sensitivity_rows=[]
    for b in [.6,.75,.9,1]:
        rs=[lookup[(f'B{int(b*100):03d}_L{int(l*100):03d}','MILP')] for l in [.5,.75,1]]
        cells=[b]+[formula(f"='Scenarios'!D{srow[(r['scenario_id'],'MILP')]}",r['total_expected_net_profit']) for r in rs]
        for r in rs:
            g=lookup[(r['scenario_id'],'Greedy Ratio')]
            cells.append(formula(f'=IFERROR((\'Scenarios\'!D{srow[(r["scenario_id"],"MILP")]}-\'Scenarios\'!D{srow[(r["scenario_id"],"Greedy Ratio")]})/\'Scenarios\'!D{srow[(r["scenario_id"],"Greedy Ratio")]},"n.a.")',r['total_expected_net_profit']/g['total_expected_net_profit']-1))
        sensitivity_rows.append(cells)
    sensitivity=sheet('Sensitivity','Budget × ECL cap | profit and incremental gain',['Budget / B0','Profit L=50%','Profit L=75%','Profit L=100%','Gain L=50%','Gain L=75%','Gain L=100%'],sensitivity_rows,[PCT,MONEY,MONEY,MONEY,PCT,PCT,PCT],[18,23,23,23,18,18,18],'outputs_step06/scenario_results.csv; profit_heatmap.csv; greedy_gain_heatmap.csv',['Profit columns show absolute expected net profit. Gain columns show relative MILP gain versus Greedy Ratio.', 'L is proportion of reference ECL cap; B0 is reference budget.'])
    lgd_rows=[]
    for s in ['LGD060','LGD070','B100_L100','LGD090','LGD100']:
        rs=[lookup[(s,m)] for m in METHODS]
        lgd_rows.append([rs[0]['lgd']]+[formula(f"='Scenarios'!D{srow[(s,m)]}",r['total_expected_net_profit']) for m,r in zip(METHODS,rs)])
    lgd=sheet('LGD','LGD sensitivity | fixed absolute caps',['LGD']+METHODS,lgd_rows,[PCT]+[MONEY]*4,[15]+[22]*4,'outputs_step06/lgd_sensitivity.csv',['Both caps are fixed while each candidate expected loss and profit are recomputed.'])
    bands=grid('Risk Composition','Selected loan risk-band composition','outputs_step05/composition_by_risk_band.csv',
      head=['Method','Risk band','Selected loans','Principal','ECL','Net profit'],widths=[18,18,18,22,22,22])
    recover=grid('Recovery','Historical recovery by status','outputs_step03/recovery_by_status.csv',
       head=['Status','Loans','Exposure','Recovered','With collection','Without collection','Recovery rate','LGD'],widths=[21,13,22,22,19,22,18,14])
    overlap=grid('Selection Overlap','Baseline selections versus MILP','outputs_step05/selection_overlap.csv',
        head=['Method','Shared loans','Union of loans','Jaccard similarity'],widths=[21,20,20,23])
    figures=sheet('Figure Index','Reproducible article figures',['File stem','Description','Source CSV (relative to project root)'],[list(f) for f in FIGURES],[None,None,None],[37,53,92],'Generated by step07_publish_results.py.',['All figure files are saved in outputs_step07/figures as PNG (300 dpi) and vector PDF.'])
    return [overview,comp,sensitivity,lgd,scenario,econ,design,q,audit_sheet,calibration,candidate,recover,bands,overlap,figures]

def publish_figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import StrMethodFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233B50','text.color':'#233B50','xtick.color':'#233B50','ytick.color':'#233B50','axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white','axes.axisbelow':True,'pdf.fonttype':42})
    folder=out/'figures'; folder.mkdir(parents=True,exist_ok=True)
    cmp={r['method']:r for r in read('outputs_step05/method_comparison.csv')}
    def save(fig,i):
        stem=FIGURES[i-1][0]
        fig.savefig(folder/(stem+'.png'),dpi=300,bbox_inches='tight',pad_inches=.15)
        fig.savefig(folder/(stem+'.pdf'),bbox_inches='tight',pad_inches=.15,metadata={'CreationDate':None,'ModDate':None,'Creator':'Phase3 step07'})
        plt.close(fig)
    def bar(i,key,ylabel,div=1,cap=None):
        fig,ax=plt.subplots(figsize=(7.1,4.0),layout='constrained')
        y=[cmp[m][key]/div for m in METHODS]
        bars=ax.bar(METHODS,y,color=COLORS,width=.65)
        ax.bar_label(bars,labels=[f'{v:,.0f}' if div==1 else f'{v:.2f}' for v in y],padding=4,fontsize=9)
        top=max(y+[cap or 0]); ax.set_ylim(0,top*1.16)
        if cap: ax.axhline(cap,color='#A34E43',linestyle='--',linewidth=1.3,label=f'Common ECL cap: {cap:.2f}'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False)
        ax.set_ylabel(ylabel); ax.set_title(FIGURES[i-1][1]); ax.yaxis.grid(alpha=.22); save(fig,i)
    bar(1,'total_expected_net_profit','Expected profit (million dataset units)',1e6)
    bar(2,'selected_loans','Selected loans')
    bar(3,'total_ecl','ECL (million dataset units)',1e6,cmp['MILP']['risk_cap']/1e6)
    fig,ax=plt.subplots(figsize=(7.4,4),layout='constrained')
    x=np.arange(len(METHODS)); w=.34
    ax.bar(x-w/2,[cmp[m]['budget_utilization_percent'] for m in METHODS],w,label='Budget',color='#22577A')
    ax.bar(x+w/2,[cmp[m]['risk_utilization_percent'] for m in METHODS],w,label='ECL cap',color='#D18D2A')
    ax.axhline(100,linestyle='--',color='#A34E43',linewidth=1); ax.set_xticks(x,METHODS); ax.set_ylim(0,113); ax.set_ylabel('Utilization (%)'); ax.set_title(FIGURES[3][1]); ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2); ax.yaxis.grid(alpha=.2); save(fig,4)
    fig,ax=plt.subplots(figsize=(7.1,3.8),layout='constrained')
    gains=[cmp[m]['milp_profit_improvement_percent'] for m in METHODS[1:]]
    bars=ax.barh(METHODS[1:],gains,color=COLORS[1:]); ax.bar_label(bars,labels=[f'{v:.2f}%' for v in gains],padding=4); ax.set_xlim(0,max(gains)*1.24); ax.invert_yaxis(); ax.set_xlabel('MILP gain relative to each baseline (%)'); ax.set_title(FIGURES[4][1]); ax.xaxis.grid(alpha=.2); save(fig,5)
    def line(ax,path,field,yfield,div,ylabel):
        rows=read(path)
        for m,c,marker in zip(METHODS,COLORS,['o','s','^','D']):
            r=sorted([v for v in rows if v['method']==m],key=lambda v:v[field]); ax.plot([v[field]*100 for v in r],[v[yfield]/div for v in r],label=m,color=c,marker=marker,lw=2,ms=5)
        ticks=sorted({v[field]*100 for v in rows}); ax.set_xticks(ticks,[f'{t:.1f}'.rstrip('0').rstrip('.')+'%' for t in ticks]); ax.set_ylabel(ylabel); ax.grid(alpha=.2); ax.legend(frameon=False,fontsize=8,ncol=2)
    for i,stem,field,xlabel in [(6,'budget_sensitivity','budget_multiplier','Budget relative to reference'),(7,'risk_sensitivity','risk_multiplier','ECL cap relative to reference'),(8,'lgd_sensitivity','lgd','Loss given default')]:
        fig,ax=plt.subplots(figsize=(7.1,4.3),layout='constrained'); line(ax,f'outputs_step06/{stem}.csv',field,'total_expected_net_profit',1e6,'Expected profit (million dataset units)'); ax.set_xlabel(xlabel); ax.set_title(FIGURES[i-1][1]); save(fig,i)
    for i,stem,div,unit,cmap in [(9,'profit_heatmap',1e6,'Profit (million dataset units)','Blues'),(10,'greedy_gain_heatmap',1,'Gain (%)','YlGnBu')]:
        rows=read(f'outputs_step06/{stem}.csv'); cols=[k for k in rows[0] if k!='budget_multiplier']; a=np.array([[r[k]/div for k in cols] for r in rows]); fig,ax=plt.subplots(figsize=(6.2,4.5),layout='constrained'); im=ax.imshow(a,cmap=cmap,aspect='auto',vmin=0 if i==10 else a.min()*.9)
        for iy in range(a.shape[0]):
            for ix in range(a.shape[1]):
                value=a[iy,ix]; label=('<0.01%' if 0<value<.005 else f'{value:.2f}%') if i==10 else f'{value:.2f}'; ax.text(ix,iy,label,ha='center',va='center',fontweight='bold',color='white' if im.norm(value)>.58 else '#233B50')
        ax.set_xticks(range(len(cols)),[f'{float(c)*100:.0f}%' for c in cols]); ax.set_yticks(range(len(rows)),[f'{r["budget_multiplier"]*100:.0f}%' for r in rows]); ax.set_xlabel('ECL cap relative to reference'); ax.set_ylabel('Budget relative to reference'); ax.set_title(FIGURES[i-1][1]); fig.colorbar(im,ax=ax,label=unit); save(fig,i)
    fig,axs=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    for ax,stem,field,label in zip(axs,['budget_sensitivity','risk_sensitivity'],['budget_multiplier','risk_multiplier'],['Budget relative to reference','ECL cap relative to reference']):
        line(ax,f'outputs_step06/{stem}.csv',field,'selected_loans',1,'Selected loans'); ax.set_xlabel(label); ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    fig.suptitle(FIGURES[10][1],fontweight='bold'); save(fig,11)
    rows=read('outputs_step05/composition_by_risk_band.csv'); fig,ax=plt.subplots(figsize=(7.4,4.1),layout='constrained'); bottom=np.zeros(4)
    for band,c in zip(['Low','Medium','High','Very High'],['#4B897D','#8AB2CF','#D3A54E','#A4524A']):
        y=np.array([sum(r['allocated_amount'] for r in rows if r['method']==m and r['risk_band']==band)/1e6 for m in METHODS]); ax.bar(METHODS,y,bottom=bottom,label=band,color=c,width=.65); bottom+=y
    ax.set_ylabel('Principal (million dataset units)'); ax.set_title(FIGURES[11][1]); ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.10),frameon=False); ax.yaxis.grid(alpha=.2); save(fig,12)
    fig,ax=plt.subplots(figsize=(7.1,4.3),layout='constrained')
    for m,c,marker in zip(METHODS,COLORS,['o','s','^','D']):
        r=cmp[m]; x=r['total_ecl']/1e6; y=r['total_expected_net_profit']/1e6; ax.scatter(x,y,c=c,marker=marker,s=85,label=m,edgecolor='white',linewidth=.75,zorder=3)
    ax.axvline(cmp['MILP']['risk_cap']/1e6,color='#A34E43',ls='--',lw=1,label='ECL cap'); ax.set_xlabel('ECL (million dataset units)'); ax.set_ylabel('Expected profit (million dataset units)'); ax.set_title(FIGURES[12][1]); ax.legend(frameon=False,loc='upper left',fontsize=8); ax.grid(alpha=.2); save(fig,13)
    audit=read('outputs/candidate_flow.csv'); selected=[audit[0]]+[r for r in audit[1:] if r['removed']]; fig,ax=plt.subplots(figsize=(7.4,3.6),layout='constrained')
    labels=['All applications','Approved','Valid requested amount','Loan matched']; assert len(selected)==len(labels)
    bars=ax.barh(labels,[r['remaining'] for r in selected],color=['#96ADB8','#668FA6','#45758F','#22577A']); ax.bar_label(bars,labels=[f'{r["remaining"]:,}' for r in selected],padding=4); ax.set_xlim(0,selected[0]['remaining']*1.18); ax.invert_yaxis(); ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}')); ax.set_xlabel('Applications remaining'); ax.set_title(FIGURES[13][1]); ax.xaxis.grid(alpha=.18); save(fig,14)
    with (out/'figure_index.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['file_stem','description','source_csv']); w.writerows(FIGURES)

def refresh_workbook(template, output, sheets):
    """Refresh value cells in pre-authored layout; preserve styles and formulas.
    Source shape/header and every formula must match layout; fail rather than distort.
    Formula caches computed from the same original values as Excel expressions.
    """
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    tag=ns['s']
    # Artifact-tool writes standard OOXML sheet parts; enforce the sheet order.
    with zipfile.ZipFile(template) as src:
        book=ET.fromstring(src.read('xl/workbook.xml'))
        names=[e.attrib['name'] for e in book.findall('s:sheets/s:sheet',ns)]
        if names != [s['name'] for s in sheets]: raise ValueError('Template sheet list mismatch')
        replacements={}
        for i,sh in enumerate(sheets,1):
            part=f'xl/worksheets/sheet{i}.xml'
            xml=src.read(part).decode('utf-8')
            parsed=ET.fromstring(xml)
            existing={c.attrib['r']:c for c in parsed.findall('.//s:sheetData/s:row/s:c',ns)}
            updates={}
            for r,row in enumerate(sh['rows'],6):
                for j,v in enumerate(row,2):
                    address=f'{col(j)}{r}'
                    if address not in existing:
                        if v is None: continue
                        raise ValueError(f'Missing layout cell {sh["name"]}!{address}')
                    old=existing[address]; f=old.find('s:f',ns)
                    if isinstance(v,dict):
                        wanted=v['formula'].lstrip('=')
                        if f is None or f.text!=wanted: raise ValueError(f'Formula mismatch {sh["name"]}!{address}: {None if f is None else f.text} != {wanted}')
                    elif f is not None: raise ValueError(f'Unexpected formula at {address}')
                    updates[address]=v
            hit=set()
            # Preserve cell attributes (especially style indices) and all non-data XML.
            pattern=re.compile(r'<x:c\b(?P<attrs>[^>]*\br="(?P<addr>[A-Z]+[0-9]+)"[^>]*?)(?:\s*/>|>(?P<body>.*?)</x:c>)',re.S)
            def substitute(m):
                a=m['addr']
                if a not in updates: return m.group(0)
                hit.add(a); v=updates[a]; attrs=re.sub(r'\s+t="[^"]*"','',m['attrs']).rstrip()
                if isinstance(v,dict):
                    body='<x:f>'+escape(v['formula'].lstrip('='))+'</x:f><x:v>'+repr(v['value'])+'</x:v>'
                elif isinstance(v,bool):
                    attrs+=' t="b"'; body='<x:v>'+str(int(v))+'</x:v>'
                elif isinstance(v,(int,float)):
                    body='<x:v>'+repr(v)+'</x:v>'
                elif v is None:
                    body=''
                else:
                    attrs+=' t="inlineStr"'; body='<x:is><x:t xml:space="preserve">'+escape(str(v))+'</x:t></x:is>'
                return '<x:c'+attrs+'>'+body+'</x:c>'
            new=pattern.sub(substitute,xml)
            if hit!=set(updates): raise ValueError(f'Missing XML data cells: {sh["name"]} {set(updates)-hit}')
            ET.fromstring(new) # well-formed before publication
            replacements[part]=new.encode('utf-8')
        with zipfile.ZipFile(output,'w') as dst:
            for info in src.infolist():
                dst.writestr(info,replacements.get(info.filename,src.read(info.filename)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs_step07')
    parser.add_argument('--prepare-only',action='store_true',help='Produce workbook specification for layout authoring only.')
    args=parser.parse_args(); out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    spec=make_spec()
    (out/'workbook_spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    if args.prepare_only: return
    publish_figures(out)
    refresh_workbook(ROOT/'templates/Phase3_Results_template.xlsx',out/'Phase3_Results.xlsx',spec)
    summary={'worksheets':len(spec),'scenarios':16,'method_scenario_results':64,'figures':len(FIGURES),
             'files':{str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and p.name!='summary.json'}}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f'Published {len(spec)} worksheets and {len(FIGURES)} figures (PNG + PDF) to {out}')

if __name__=='__main__': main()
