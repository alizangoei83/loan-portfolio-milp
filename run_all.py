"""Full phase-3 pipeline: isolate sources, run raw-to-figures, audit results."""
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parent
STAGES=['outputs','outputs_step03','outputs_step04','outputs_step05','outputs_step06','outputs_step07']
SCRIPTS=['step02_clean_data.py','step03_estimate_parameters.py','step04_optimize.py',
         'step05_compare_baselines.py','step06_sensitivity.py','step07_publish_results.py']
SOURCE_FILES=SCRIPTS+['verify_step07.py','requirements.txt','data/data.zip','templates/Phase3_Results_template.xlsx']
RAW_SHA='6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,help='New (nonexistent) output directory. Default: reproduced_runs/run_<timestamp>_<id>.')
    parser.add_argument('--workers',type=int,default=4,help='Scenario workers; use 1 on constrained computers.')
    parser.add_argument('--strict',action='store_true',help='Require all output file bytes to match, as well as numerical checks.')
    args=parser.parse_args()
    require(args.workers>=1,'workers must be at least 1')
    require(sys.flags.optimize==0,'Do not run with python -O: scientific validators use assertions.')
    deps={}
    for line in (ROOT/'requirements.txt').read_text(encoding='utf-8').splitlines():
        if line.strip():
            name,expected=line.strip().split('==')
            actual=version(name)
            deps[name]={'required':expected,'installed':actual}
            require(actual==expected,f'{name}=={expected} required, found {actual}. Run python -m pip install -r requirements.txt')
    require(sha(ROOT/'data/data.zip')==RAW_SHA,'Raw dataset has changed')
    # Frozen reference outputs, executable sources and layout are hashed before rerun.
    manifest=json.loads((ROOT/'reference_manifest.json').read_text(encoding='utf-8'))
    for relative,digest in manifest['sha256'].items():require(sha(ROOT/relative)==digest,f'Reference integrity failed: {relative}')
    run=(args.run_dir or ROOT/'reproduced_runs'/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])).resolve()
    require(not run.exists(),f'Run directory must not already exist: {run}')
    run.mkdir(parents=True)
    print(f'Fresh run: {run}',flush=True)
    source_hashes={}
    for name in SOURCE_FILES:
        dest=run/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest);source_hashes[name]=sha(dest)
        require(source_hashes[name]==manifest['sha256'][name],f'Source copy mismatch {name}')
    require(all(not (run/name).exists() for name in STAGES),'Unexpected pre-generated outputs')
    report={'started_utc':utc(),'status':'RUNNING','python':platform.python_version(),'platform':platform.platform(),
            'dependency_versions':deps,'workers':args.workers,'strict_requested':args.strict,
            'raw_dataset_sha256':RAW_SHA,'copied_inputs':source_hashes,'output_dirs_initially_absent':True,'stages':[]}
    report_file=run/'run_report.json';dump(report_file,report)
    logs=run/'logs';logs.mkdir();start=time.perf_counter()
    env=os.environ.copy();env['PYTHONUNBUFFERED']='1';env['PYTHONUTF8']='1';env['MPLBACKEND']='Agg'
    # Do not let imports find modules from other project folders.
    env.pop('PYTHONPATH',None)
    plans=[[],[],['--skip-rebuild'],['--skip-rebuild'],['--skip-rebuild','--workers',str(args.workers)],[]]
    def invoke(label,script,extra,cwd):
        t=time.perf_counter()
        command=[sys.executable,'-u',str(script),*extra]
        print(f'\n=== {label} ===',flush=True)
        with (logs/f'{label}.log').open('w',encoding='utf-8') as log:
            with subprocess.Popen(command,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
                for line in proc.stdout:
                    print(line,end='',flush=True);log.write(line);log.flush()
                rc=proc.wait()
        entry={'stage':label,'script':script.name,'arguments':extra,'exit_code':rc,
               'elapsed_seconds':round(time.perf_counter()-t,3)}
        report['stages'].append(entry);dump(report_file,report)
        require(rc==0,f'{label} failed; see {logs/f"{label}.log"}')
    try:
        for i,(script,extra,output) in enumerate(zip(SCRIPTS,plans,STAGES),2):
            require(not (run/output).exists(),f'Output already present before step {i}')
            invoke(f'step{i:02d}',run/script,extra,run)
            require((run/output).is_dir() and any((run/output).iterdir()),f'No outputs for step {i}')
        # Auditor reads the original reference only after all fresh stages finish.
        invoke('step08_audit',ROOT/'verify_step08.py',[str(run)]+(['--strict'] if args.strict else []),ROOT)
        result=json.loads((run/'verification/audit_summary.json').read_text(encoding='utf-8'))
        # Confirm original code and delivered reference files were not mutated.
        for relative,digest in manifest['sha256'].items():require(sha(ROOT/relative)==digest,f'Reference modified: {relative}')
        report.update(status=result['status'],audit=result,reference_unchanged=True)
    except BaseException as exc:
        report.update(status='FAIL',error=str(exc));raise
    finally:
        report.update(finished_utc=utc(),elapsed_seconds=round(time.perf_counter()-start,3))
        dump(report_file,report)
    print(f"\n{report['status']}: outputs and verification remain in {run}",flush=True)

if __name__=='__main__':main()
