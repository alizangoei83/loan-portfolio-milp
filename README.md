# Loan Portfolio Optimization under Budget and Expected Credit Loss Constraints

A reproducible Operations Research study using mixed-integer linear programming (MILP) to select a portfolio of bank loans subject to a funding budget and an expected credit loss (ECL) cap.

## Results

The study compares a SciPy/HiGHS binary MILP with three greedy baselines on 77,017 eligible loans from a synthetic lending dataset.

| Method | Selected loans | Estimated net profit (million dataset units) |
| --- | ---: | ---: |
| MILP | 38,775 | 50.27 |
| Greedy Ratio | 31,452 | 46.64 |
| Profit First | 22,210 | 42.82 |
| Risk First | 46,237 | 39.85 |

The reference caps are 434,129,500 monetary units for principal and 14,131,485.80 units for ECL. The model achieved 7.78% more estimated profit than the strongest baseline (Greedy Ratio). Across 16 scenarios, all 64 portfolios were feasible; all 16 MILP solutions met the prescribed relative optimality-gap tolerance of 1e-6. These are estimated profits on synthetic, retrospective data, not realized banking outcomes.

![Estimated profit by method](outputs_step07/figures/01_profit_comparison.png)

![Profit by budget and ECL limits](outputs_step07/figures/09_profit_heatmap.png)

![Profit by loss given default](outputs_step07/figures/08_lgd_sensitivity.png)

## Reproduce the study

The calculation stages and Excel publication template are unchanged from the tested Phase 3 package. Use Python 3.12 (tested version: 3.12.16) and pinned dependencies. From the extracted repository directory:

```powershell
python -m pip install -r requirements.txt
python run_public.py --data data/data.zip --workers 1
```

Input data is obtained separately from the original repository (see [data instructions](data/README.md)). Alternatively, use `--data PATH_TO_CSV_FOLDER`. The launcher verifies the eight exact original CSV hashes, creates a fresh run directory, executes steps 02–07 consecutively, and validates the new outputs, including the Excel workbook and every scenario.

- `PASS_EXACT`: all 86 output hashes match the original reference.
- `PASS_NUMERICAL_REFERENCE`: feasibility, published numerical comparisons and verification pass, but bytes differ. Review the detailed run report before claiming identical plots or files.
- A failure must be investigated; do not change the original reference hashes to hide a mismatch.

The original Phase 3 full-package scripts `run_all.py` and `verify_step08.py` are preserved for traceability. They require the complete private reference bundle and original ZIP; use `run_public.py` with this public release instead. The archived historical audit summaries record two successful independent full-package runs (86/86 matching files) on Linux/Python 3.12.16. The public-release launcher was also executed from the original ZIP on Python 3.12.16 and reproduced 86/86 files exactly, with 64/64 feasible portfolios and 16/16 certified MILP solutions; see `verification_reference/public_run_report.json`. A successful run on other platforms is not guaranteed. The repository uses .gitattributes to preserve the original file bytes across platforms.

## Repository contents

| Path | Purpose |
| --- | --- |
| `step02_clean_data.py` – `step07_publish_results.py` | Data preparation, estimated parameters, MILP, baselines, sensitivity, and publication |
| `run_public.py` | Public-release reproducibility launcher |
| `data/` | Original data-source link and exact CSV hashes |
| `outputs/`, `outputs_step03/` – `outputs_step07/` | Frozen aggregate reference results |
| `outputs_step07/Phase3_Results.xlsx` | 15-sheet results workbook |
| `outputs_step07/figures/` | 14 figures, each PNG and PDF |
| `reference_manifest.json`, `verification_reference/` | Original hashes and prior verification summaries |
| `documentation/` | Data and results methodology notes |

For redistribution and privacy, the public release excludes raw third-party data, row-level derived records, coursework documents and student identifiers. The scripts reproduce row-level outputs locally on the authorized input.

## Limitations

The data are synthetic and retrospective. Only recorded approved loans with complete information are included. PD is supplied; EAD is approximated by principal; LGD is pooled; net profit is a simplified proxy. This is not an approval classifier, regulatory ECL model, or prospective validation. Scenario results are conditional on the specified assumptions.

## Data and code availability

Source data: [Namaa Finance Synthetic FinTech Lending Dataset](https://github.com/Mohamedsul/namaa-finance-synthetic-dataset). The DOI for this research software and its aggregate reference results will be added after the release is archived. No DOI is assigned yet.

## Rights

The third-party data are not included, and their rights are not transferred. The research code and results are supplied for review; the author will select any public reuse license before publication.
The original Python source code is licensed under the MIT License.

Original research figures, aggregate tables, and results are
licensed under CC BY 4.0, to the extent that the author holds
the relevant rights.

https://creativecommons.org/licenses/by/4.0/

The original Python source code is licensed under the MIT License.

Original research figures, aggregate tables, and results are
licensed under CC BY 4.0, to the extent that the author holds
the relevant rights.

https://creativecommons.org/licenses/by/4.0/

Third-party datasets remain subject to their respective terms
and conditions.