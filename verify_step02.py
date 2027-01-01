"""Regression and reproducibility test for this exact supplied dataset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import pandas as pd
from step02_clean_data import run

ROOT = Path(__file__).resolve().parent
archive = ROOT / "data/data.zip"
expected = ROOT / "outputs"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert sha(archive) == "6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936"
with TemporaryDirectory(dir=ROOT) as temp:
    output = Path(temp)
    run(archive, output)
    file_names = sorted(p.name for p in expected.iterdir() if p.is_file())
    assert len(file_names) == 9
    assert sorted(p.name for p in output.iterdir() if p.is_file()) == file_names
    for name in file_names:
        assert sha(expected / name) == sha(output / name), f"Output changed: {name}"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["candidate_count"] == 77017
    assert summary["excluded_applications"] == 43233
    assert summary["total_approved_amount"] == 868259000
    c = pd.read_csv(output / "candidate_pool.csv")
    e = pd.read_csv(output / "excluded_applications.csv")
    assert set(c.application_id).isdisjoint(e.application_id)
    assert c.application_id.is_unique and c.loan_id.is_unique
    assert (c.approved_amount > 0).all() and (c.requested_amount > 0).all()
    assert c.probability_of_default.between(0, 1).all()
    assert c.annual_rate.between(0, 1).all()
    assert (c.assessment_date <= c.disbursement_date).all()
    assert pd.read_csv(output / "key_audit.csv")[
        ["missing_key", "duplicate_key_after_first"]].to_numpy().sum() == 0
    assert pd.read_csv(output / "relationship_audit.csv")["unmatched_rows"].sum() == 0
    assert c.flag_approved_gt_requested.sum() == 16616
print("PASS: all nine output files are byte-for-byte identical; regression checks passed.")
