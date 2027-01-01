"""Rebuild steps 02 and 03, verify saved results and regression invariants."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math

import numpy as np
import pandas as pd

from step02_clean_data import run as clean
from step03_estimate_parameters import estimate, calculate, calibration
from step02_clean_data import read_tables

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/data.zip"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def compare_json(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            if k != "candidate_sha256":  # candidate CSV content is compared independently
                compare_json(a[k], b[k])
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)
    else:
        assert a == b, (a, b)

def compare_directory(expected, actual):
    names = sorted(p.name for p in expected.iterdir() if p.is_file())
    assert names == sorted(p.name for p in actual.iterdir() if p.is_file())
    identical = 0
    for name in names:
        a, b = expected/name, actual/name
        if sha(a) == sha(b):
            identical += 1
        elif a.suffix == ".csv":
            pd.testing.assert_frame_equal(pd.read_csv(a), pd.read_csv(b),
                                          check_exact=False, check_dtype=False,
                                          rtol=1e-10, atol=1e-8)
        elif a.suffix == ".json":
            compare_json(json.loads(a.read_text(encoding="utf-8")),
                         json.loads(b.read_text(encoding="utf-8")))
        else:
            raise AssertionError(f"Different output: {name}")
    return identical, len(names)

def main():
    assert sha(DATA) == "6516d09747e7628c71ee8fdd04df9fff295e982bd9f70cab844db7c0f572c936"
    with TemporaryDirectory(dir=ROOT) as td:
        tmp = Path(td)
        clean(DATA, tmp/"step02")
        s = estimate(DATA, tmp/"step02/candidate_pool.csv", tmp/"step03")
        a, n = compare_directory(ROOT/"outputs", tmp/"step02")
        b, m = compare_directory(ROOT/"outputs_step03", tmp/"step03")
        print(f"Step 02: {a}/{n} files byte-identical (all numerically equivalent)")
        print(f"Step 03: {b}/{m} files byte-identical (all numerically equivalent)")
        c = pd.read_csv(tmp/"step02/candidate_pool.csv")
        p = pd.read_csv(tmp/"step03/loan_parameters.csv")
        assert len(p) == 77017 == len(c)
        assert p.loan_id.is_unique and p.application_id.is_unique
        assert p.loan_id.tolist() == c.loan_id.tolist()
        assert s["calibration"]["historical_default_loans"] == 3892
        assert s["calibration"]["default_loans_without_collection_record"] == 79
        assert math.isclose(s["lgd_used"], 1 - 8046355.01 / 43926000, rel_tol=1e-12)
        assert math.isclose(s["calibration"]["funding_cost_ratio"], .0055, rel_tol=1e-12)
        assert math.isclose(s["calibration"]["operating_cost_ratio"],
                            3466350 / 868298000, rel_tol=1e-12)
        np.testing.assert_allclose(p.A_i, c.approved_amount)
        np.testing.assert_allclose(p.PD_i, c.probability_of_default)
        np.testing.assert_allclose(p.EAD_i, p.A_i)
        np.testing.assert_allclose(p.EL_i, p.PD_i*p.LGD_i*p.A_i, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(p.Revenue_i, p.A_i*p.annual_rate*p.loan_term_months/12)
        np.testing.assert_allclose(p.FC_i, p.A_i*s["calibration"]["funding_cost_ratio"])
        np.testing.assert_allclose(p.OC_i, p.A_i*s["calibration"]["operating_cost_ratio"])
        np.testing.assert_allclose(p.AC_i, c.customer_acquisition_cost)
        np.testing.assert_allclose(p.P_i, p.Revenue_i-p.FC_i-p.OC_i-p.AC_i-p.EL_i,
                                   rtol=1e-9, atol=1e-8)
        np.testing.assert_allclose(p.score_i, p.P_i/p.A_i, rtol=1e-9, atol=1e-9)
        assert (p.P_i > 0).sum() == 58718 and (p.P_i < 0).sum() == 18299
        assert math.isclose(p.EL_i.sum(), 47104952.673771724, rel_tol=1e-10)
        assert math.isclose(p.P_i.sum(), 50889930.213916734, rel_tol=1e-10)
        # Test alternative allocation and LGD overrides on the actual candidate set.
        v = s["calibration"]
        alt = calculate(c, v, "split_customer")
        np.testing.assert_allclose(alt.AC_i, c.customer_acquisition_cost/c.candidate_loans_per_customer)
        np.testing.assert_allclose(alt.groupby("customer_id").AC_i.sum().sort_index(),
                                   c.groupby("customer_id").customer_acquisition_cost.first().sort_index())
        z = calculate(c, v, lgd_override=0)
        assert z.EL_i.eq(0).all()
        test = calculate(c, v, lgd_override=.6)
        np.testing.assert_allclose(test.EL_i, c.approved_amount*c.probability_of_default*.6)
    print("PASS: reproducibility, all model formulas, cost allocation and LGD sensitivity tests.")

if __name__ == "__main__":
    main()
