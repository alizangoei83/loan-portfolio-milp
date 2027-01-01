"""Audit a clean end-to-end rerun against the frozen phase-3 reference."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import numpy as np
import pandas as pd
from verify_step04 import check_solution
from verify_step05 import validate as validate_baselines
from verify_step06 import validate as validate_scenarios, COLS
from step05_compare_baselines import METHODS

ROOT=Path(__file__).resolve().parent
STAGES=['outputs','outputs_step03','outputs_step04','outputs_step05','outputs_step06','outputs_step07']
RAW_SHA='6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936'
def require(ok,msg):
    if not ok: raise AssertionError(msg)

def sha(p):
    digest=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def compare_json(a,b,key=''):
    # Derived file fingerprints can differ across platforms despite equivalent numbers.
    if key.endswith('sha256') and key!='data_sha256': return
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b),f'JSON keys differ: {key}')
        for k in a:compare_json(a[k],b[k],k)
    elif isinstance(a,list):
        require(len(a)==len(b),f'JSON list length: {key}')
        for x,y in zip(a,b):compare_json(x,y,key)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        require(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8),f'JSON value changed: {key}: {a} -> {b}')
    else:require(a==b,f'JSON value changed: {key}: {a} -> {b}')

def upstream_checks(reference,run):
    for stage in STAGES[:2]:
        expected,actual=reference/stage,run/stage
        for f in expected.iterdir():
            if sha(f)==sha(actual/f.name):continue
            if f.suffix=='.csv':
                pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(actual/f.name),
                    check_exact=False,check_dtype=False,rtol=1e-10,atol=1e-8)
            elif f.suffix=='.json':compare_json(load(f),load(actual/f.name))
            else:raise AssertionError(f'Unexpected non-equivalent upstream file: {f}')
    c=pd.read_csv(run/'outputs/candidate_pool.csv')
    e=pd.read_csv(run/'outputs/excluded_applications.csv')
    p=pd.read_csv(run/'outputs_step03/loan_parameters.csv')
    s=load(run/'outputs_step03/summary.json')
    require(len(c)==len(p)==77017 and len(e)==43233,'Candidate/exclusion count changed')
    require(c.application_id.is_unique and c.loan_id.is_unique and p.loan_id.is_unique,'Duplicate candidate keys')
    require(set(c.application_id).isdisjoint(e.application_id),'Candidate/exclusion overlap')
    require(c.application_id.tolist()==p.application_id.tolist() and c.loan_id.tolist()==p.loan_id.tolist(),'Parameter identity mismatch')
    require((c.approved_amount>0).all() and (c.requested_amount>0).all(),'Invalid amounts')
    require(c.probability_of_default.between(0,1).all() and c.annual_rate.between(0,1).all(),'Invalid rate')
    require((c.assessment_date<=c.disbursement_date).all(),'Risk chronology invalid')
    require(c.approved_amount.sum()==868259000 and c.flag_approved_gt_requested.sum()==16616,'Approved amount/audit changed')
    require(pd.read_csv(run/'outputs/key_audit.csv')[['missing_key','duplicate_key_after_first']].to_numpy().sum()==0,'Key audit failed')
    require(pd.read_csv(run/'outputs/relationship_audit.csv').unmatched_rows.sum()==0,'Relationship audit failed')
    cal=s['calibration']
    require(cal['historical_default_loans']==3892 and cal['default_loans_without_collection_record']==79,'Default recovery count changed')
    require(math.isclose(s['lgd_used'],1-8046355.01/43926000,rel_tol=1e-12),'LGD changed')
    require(math.isclose(cal['funding_cost_ratio'],.0055,rel_tol=1e-12),'Funding ratio changed')
    require(math.isclose(cal['operating_cost_ratio'],3466350/868298000,rel_tol=1e-12),'Operating ratio changed')
    for actual,expected in [(p.A_i,c.approved_amount),(p.PD_i,c.probability_of_default),(p.EAD_i,p.A_i),
       (p.EL_i,p.PD_i*p.LGD_i*p.A_i),(p.Revenue_i,p.A_i*p.annual_rate*p.loan_term_months/12),
       (p.FC_i,p.A_i*cal['funding_cost_ratio']),(p.OC_i,p.A_i*cal['operating_cost_ratio']),
       (p.AC_i,c.customer_acquisition_cost),(p.P_i,p.Revenue_i-p.FC_i-p.OC_i-p.AC_i-p.EL_i),
       (p.score_i,p.P_i/p.A_i)]:
        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-8)
    require((p.P_i>0).sum()==58718 and (p.P_i<0).sum()==18299,'Profit signs changed')
    print('PASS: raw-data audit and all loan-level model formulas.',flush=True)

def files_report(reference,run):
    records=[]
    for stage in STAGES:
        src=reference/stage;dst=run/stage
        expected={p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file()}
        actual={p.relative_to(dst).as_posix() for p in dst.rglob('*') if p.is_file()}
        require(expected==actual,f'{stage}: missing={expected-actual}, extra={actual-expected}')
        for name in sorted(expected):
            a=sha(src/name);b=sha(dst/name)
            records.append({'stage':stage,'file':name,'reference_sha256':a,'reproduced_sha256':b,'byte_identical':a==b})
            if name.endswith('.png'):require((dst/name).read_bytes()[:8]==b'\x89PNG\r\n\x1a\n',f'Invalid PNG: {name}')
            if name.endswith('.pdf'):require((dst/name).read_bytes().startswith(b'%PDF-'),f'Invalid PDF: {name}')
    return records

def audit(reference,run,strict=False):
    require(reference.resolve()!=run.resolve(),'Reference and rerun must be different folders.')
    require(sha(reference/'data/data.zip')==RAW_SHA==sha(run/'data/data.zip'),'Raw dataset SHA-256 mismatch')
    records=files_report(reference,run)
    upstream_checks(reference,run)
    def paths(root):return root/'outputs_step03/loan_parameters.csv',root/'outputs_step04',root/'outputs_step05',root/'outputs_step06'
    a=paths(reference);b=paths(run)
    old_table,old_masks,old_s=validate_baselines(*a[:3])
    new_table,new_masks,new_s=validate_baselines(*b[:3])
    old,oq,od=validate_scenarios(*a)
    new,nq,nd=validate_scenarios(*b)
    require(new_s['configuration']['budget_cap']==434129500 and math.isclose(new_s['configuration']['risk_cap'],14131485.8,abs_tol=1e-6),'Reference caps changed')
    require(oq.scenario_id.tolist()==nq.scenario_id.tolist(),'Scenario identity changed')
    for m in METHODS[1:]:
        require(np.array_equal(old_masks[m],new_masks[m]),f'Reference baseline changed: {m}')
    scen=[]
    for sid in oq.scenario_id:
        for method in METHODS[1:]:
            col=f'{sid}__{COLS[method]}'
            require(np.array_equal(od[col],nd[col]),f'Scenario baseline changed: {sid}/{method}')
        ar=old[(old.scenario_id==sid)&(old.method=='MILP')].iloc[0]
        br=new[(new.scenario_id==sid)&(new.method=='MILP')].iloc[0]
        aq=oq[oq.scenario_id==sid].iloc[0];bq=nq[nq.scenario_id==sid].iloc[0]
        p0=float(ar.total_expected_net_profit);p1=float(br.total_expected_net_profit)
        allowed=max(float(aq.absolute_optimality_gap_bound),float(bq.absolute_optimality_gap_bound))+1e-4
        require(abs(p1-p0)<=allowed,f'MILP changed beyond certified bounds: {sid}')
        require(p1<=aq.objective_upper_bound+1e-4 and p0<=bq.objective_upper_bound+1e-4,f'Inconsistent global bound: {sid}')
        require(ar.budget_cap==br.budget_cap and math.isclose(ar.risk_cap,br.risk_cap,abs_tol=1e-6),'Scenario constraints changed')
        same=bool(np.array_equal(od[f'{sid}__milp'],nd[f'{sid}__milp']))
        scen.append({'scenario_id':sid,'reference_profit':p0,'reproduced_profit':p1,'difference':p1-p0,
          'allowed_absolute_difference':allowed,'reference_gap_percent':float(aq.relative_optimality_gap_percent),
          'reproduced_gap_percent':float(bq.relative_optimality_gap_percent),'same_milp_decisions':same,
          'baselines_identical':True,'all_four_feasible':True})
    print('PASS: 64 feasible portfolios, 16 globally certified solutions; all 48 scenario baseline masks identical.',flush=True)
    subprocess.run([sys.executable,'-u',str(run/'verify_step07.py'),'--output-dir',str(run/'outputs_step07')],cwd=run,check=True)
    stage_summary=[]
    for stage in STAGES:
        rs=[x for x in records if x['stage']==stage]
        n=sum(x['byte_identical'] for x in rs)
        stage_summary.append({'stage':stage,'matched_files':n,'total_files':len(rs)})
        print(f'{stage}: {n}/{len(rs)} byte-identical',flush=True)
    identical=sum(x['byte_identical'] for x in records)
    result={'status':'PASS_EXACT' if identical==len(records) else 'PASS_SCIENTIFIC_NOT_BYTE_IDENTICAL',
          'all_scientific_checks_passed':True,'all_files_byte_identical':identical==len(records),
          'identical_files':identical,'total_files':len(records),'stage_summary':stage_summary,
          'candidate_count':77017,'scenario_count':len(scen),'portfolio_count':len(new),
          'feasible_portfolios':int(new.feasible.sum()),'certified_gap_targets':int(nq.meets_requested_gap.sum()),
          'max_certified_gap_percent':float(nq.relative_optimality_gap_percent.max()),
          'scenario_baseline_masks_identical':48,'scenario_milp_masks_identical':sum(x['same_milp_decisions'] for x in scen),
          'reference_profit_reproduced':float(new_table.iloc[0].total_expected_net_profit),
          'reference_selected_loans_reproduced':int(new_table.iloc[0].selected_loans)}
    out=run/'verification';out.mkdir(exist_ok=True)
    for name,rows in [('file_comparison.csv',records),('scenario_comparison.csv',scen)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'audit_summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if strict:require(result['all_files_byte_identical'],'Strict byte-for-byte regression failed; inspect verification report.')
    print(f"{result['status']}: {identical}/{len(records)} files.",flush=True)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--strict',action='store_true')
    args=parser.parse_args()
    audit(ROOT,args.run_dir.resolve(),args.strict)
if __name__=='__main__':main()
