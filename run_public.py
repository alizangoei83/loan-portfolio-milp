"""Public-release launcher; original Phase 3 calculation scripts are unchanged."""
from pathlib import Path
from importlib.metadata import version
from datetime import datetime
import argparse, hashlib, json, math, os, shutil, subprocess, sys, zipfile

ROOT = Path(__file__).resolve().parent
STAGES = ['step02_clean_data.py', 'step03_estimate_parameters.py', 'step04_optimize.py',
          'step05_compare_baselines.py', 'step06_sensitivity.py', 'step07_publish_results.py']
FOLDERS = ['outputs', 'outputs_step03', 'outputs_step04', 'outputs_step05', 'outputs_step06', 'outputs_step07']
def require(ok, message):
    if not ok: raise RuntimeError(message)
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''): h.update(chunk)
    return h.hexdigest()
def read_json(path): return json.loads(path.read_text(encoding='utf-8'))

def install_data(source, target):
    """Validate all eight exact CSV bytes; never download or redistribute third-party data."""
    info = read_json(ROOT/'data/input_manifest.json')
    expected = info['csv_files']
    if source.is_file():
        require(zipfile.is_zipfile(source), 'Input must be the original ZIP or a directory of eight CSVs.')
        with zipfile.ZipFile(source) as z:
            for name, meta in expected.items():
                entries = [i for i in z.namelist() if Path(i).name == name]
                require(len(entries)==1, f'Expected one {name}')
                data = z.read(entries[0])
                require(len(data)==meta['size_bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256'], f'Input differs: {name}')
        shutil.copyfile(source,target)
    elif source.is_dir():
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name, meta in sorted(expected.items()):
                items = list(source.rglob(name))
                require(len(items)==1, f'Expected one {name} in {source}')
                path=items[0]
                require(path.stat().st_size==meta['size_bytes'] and digest(path)==meta['sha256'], f'Input differs: {name}')
                z.write(path,'data/'+name)
    else:
        raise FileNotFoundError(f'Input not found: {source}. See data/README.md.')
    return digest(target)==info['original_archive_sha256']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/data.zip',help='Original ZIP or local folder with exact source CSVs')
    parser.add_argument('--workers',type=int,default=1,help='Use 1 on ordinary computers to limit memory.')
    parser.add_argument('--run-dir',type=Path,help='Fresh (nonexistent) run directory')
    parser.add_argument('--strict',action='store_true',help='Require 86/86 output file hashes; use original archive for strict reproduction.')
    args=parser.parse_args()
    require(not sys.flags.optimize,'Do not use python -O.')
    require(args.workers>=1,'workers must be >= 1')
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        dep,pin=line.split('==')
        require(version(dep)==pin,f'{dep}=={pin} required')
    manifest=read_json(ROOT/'reference_manifest.json')['sha256']
    source_files=[f for f in manifest if not f.startswith('outputs') and f!='data/data.zip']
    for name, expected in manifest.items():
        path=ROOT/name
        if path.is_file() and name!='data/data.zip':
            require(digest(path)==expected,f'Published reference/source changed: {name}')
        elif name in source_files:
            raise FileNotFoundError(name)
    run=(args.run_dir or ROOT/'reproduced_runs'/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    require(not run.exists(),f'Run directory must not already exist: {run}')
    run.mkdir(parents=True)
    (run/'data').mkdir()
    raw_exact=install_data(args.data.resolve(),run/'data/data.zip')
    if args.strict: require(raw_exact,'Strict mode requires the original archive bytes, not a re-zipped copy.')
    for name in source_files:
        target=run/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    (run/'logs').mkdir()
    env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONUTF8='1',MPLBACKEND='Agg')
    env.pop('PYTHONPATH',None)
    plan=[[],[],['--skip-rebuild'],['--skip-rebuild'],['--skip-rebuild','--workers',str(args.workers)],[]]
    print(f'Fresh run: {run}\nExact CSV checks: PASS; original archive bytes: {raw_exact}',flush=True)
    def invoke(script, extra):
        print(f'\n=== {script} ===',flush=True)
        with (run/'logs'/f'{Path(script).stem}.log').open('w',encoding='utf-8') as log:
            with subprocess.Popen([sys.executable,'-u',str(run/script),*extra],cwd=run,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace') as p:
                for line in p.stdout: print(line,end='',flush=True);log.write(line)
                require(p.wait()==0,f'{script} failed; see {log.name}')
    for script, extra, folder in zip(STAGES,plan,FOLDERS):
        require(not (run/folder).exists(),f'Unexpected existing stage: {folder}')
        invoke(script,extra)
        require((run/folder).is_dir(),f'No output: {folder}')
    invoke('verify_step07.py',[])
    # Reuse the original validation functions. Public reference excludes row-level data.
    import numpy as np
    import pandas as pd
    from verify_step08 import upstream_checks
    from verify_step05 import validate as validate_baselines
    from verify_step06 import validate as validate_scenarios
    upstream_checks(ROOT,run)
    params=run/'outputs_step03/loan_parameters.csv'
    comp, masks, summary=validate_baselines(params,run/'outputs_step04',run/'outputs_step05')
    scen, quality, dec=validate_scenarios(params,run/'outputs_step04',run/'outputs_step05',run/'outputs_step06')
    expected=pd.read_csv(ROOT/'outputs_step06/scenario_results.csv')
    require(scen[['scenario_id','method']].equals(expected[['scenario_id','method']]),'Scenario identities differ')
    # Exact reported article values (within small numeric tolerance). If a platform
    # finds a different near-optimal solution, report a mismatch, not a false exact reproduction.
    for col in ['total_expected_net_profit','selected_loans','total_allocated_amount','total_ecl','budget_cap','risk_cap']:
        np.testing.assert_allclose(scen[col],expected[col],rtol=1e-10,atol=1e-5,err_msg=col)
    expected_outputs={f:h for f,h in manifest.items() if f.startswith('outputs')}
    actual_outputs={p.relative_to(run).as_posix() for folder in FOLDERS for p in (run/folder).rglob('*') if p.is_file()}
    require(actual_outputs==set(expected_outputs),'Output set differs')
    comparison={f:digest(run/f)==h for f,h in expected_outputs.items()}
    match=sum(comparison.values())
    report={'status':'PASS_EXACT' if match==len(comparison) else 'PASS_NUMERICAL_REFERENCE',
            'original_archive_bytes':raw_exact,'all_eight_csv_hashes_match':True,
            'identical_files':match,'total_files':len(comparison),
            'feasible_portfolios':int(scen.feasible.sum()),'certified_gap_targets':int(quality.meets_requested_gap.sum()),
            'file_hash_matches':comparison}
    (run/'public_run_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    if args.strict:require(match==len(comparison),'Strict output regression failed; see public_run_report.json')
    print(f"\n{report['status']}: {match}/{len(comparison)} byte-identical files. Results: {run}",flush=True)

if __name__=='__main__': main()
