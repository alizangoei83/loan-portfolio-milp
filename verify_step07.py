"""Verify stage 07 without additional libraries. --reproduce reruns stage 07."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import step07_publish_results as pub

NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def check(directory):
    p=Path(directory)
    source=pub.make_spec()
    actual=json.loads((p/'workbook_spec.json').read_text(encoding='utf-8'))
    assert source==actual, 'Workbook specification differs from current source CSVs.'
    count=0; formula_count=0
    with zipfile.ZipFile(p/'Phase3_Results.xlsx') as z:
        assert z.testzip() is None
        wb=ET.fromstring(z.read('xl/workbook.xml'))
        assert [x.get('name') for x in wb.findall('s:sheets/s:sheet',NS)]==[x['name'] for x in source]
        for i,spec in enumerate(source,1):
            sh=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            cells={e.get('r'):e for e in sh.findall('.//s:sheetData/s:row/s:c',NS)}
            for r,row in enumerate(spec['rows'],6):
                for c,expected in enumerate(row,2):
                    a=pub.col(c)+str(r)
                    if a not in cells:
                        assert expected is None, (spec['name'],a)
                        continue
                    e=cells[a]; f=e.find('s:f',NS); v=e.find('s:v',NS)
                    assert e.get('t')!='e', (spec['name'],a)
                    if isinstance(expected,dict):
                        assert f is not None and f.text==expected['formula'].lstrip('='), (spec['name'],a)
                        expected=expected['value']; formula_count+=1
                    else: assert f is None
                    if isinstance(expected,bool):
                        assert e.get('t')=='b' and v.text==str(int(expected))
                    elif isinstance(expected,(int,float)):
                        assert v is not None and math.isclose(float(v.text),expected,rel_tol=1e-12,abs_tol=1e-12), (spec['name'],a,expected)
                    elif isinstance(expected,str):
                        content=''.join(x.text or '' for x in e.findall('.//s:is/s:t',NS)) if e.get('t')=='inlineStr' else (v.text if v is not None else '')
                        assert content==expected,(spec['name'],a,content,expected)
                    else: assert expected is None and v is None
                    count+=1
    summary=json.loads((p/'summary.json').read_text(encoding='utf-8'))
    assert summary['worksheets']==len(source) and summary['figures']==len(pub.FIGURES)
    for name,digest in summary['files'].items():
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest, name
    for stem,_,_ in pub.FIGURES:
        png=(p/'figures'/f'{stem}.png').read_bytes()
        pdf=(p/'figures'/f'{stem}.pdf').read_bytes()
        assert png[:8]==b'\x89PNG\r\n\x1a\n' and len(png)>10000
        assert pdf.startswith(b'%PDF-') and len(pdf)>5000
    print(f'PASS: {len(source)} sheets, {count} data cells ({formula_count} formula caches), {len(pub.FIGURES)} PNG/PDF pairs, hashes verified.')
    return summary['files']

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=pub.ROOT/'outputs_step07')
    parser.add_argument('--reproduce',action='store_true',help='Run publication again in a temporary directory and compare all files.')
    args=parser.parse_args()
    expected=check(args.output_dir)
    if args.reproduce:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,str(pub.ROOT/'step07_publish_results.py'),'--output-dir',tmp],check=True)
            actual=check(tmp)
            different=sorted(k for k in expected if expected[k]!=actual.get(k))
            if different:
                raise AssertionError(f'Files differ byte-for-byte in this environment: {different}')
            print(f'PASS: {len(expected)} output files independently reproduced byte-for-byte.')

if __name__=='__main__': main()
