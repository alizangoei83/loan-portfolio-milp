# Input dataset (third-party)

**Namaa Finance — Synthetic FinTech Lending Dataset**  
Source: [Mohamedsul/namaa-finance-synthetic-dataset](https://github.com/Mohamedsul/namaa-finance-synthetic-dataset).

The upstream author describes the data as synthetic. No explicit redistribution license was identified in the source repository. Therefore the original archive and individual records are not included in this public package. Obtain the eight CSV files from the linked source, subject to the author's terms, or use the exact original ZIP if you already have it.

Place the original archive at `data/data.zip`, or pass a local folder with the eight CSVs: `python run_public.py --data PATH_TO_CSV_FOLDER --workers 1`.

The launcher verifies SHA-256 and byte size for each CSV against `input_manifest.json`. If upstream files have changed, obtain the original snapshot before claiming reproduction. A re-packed ZIP may have a different archive hash even if all CSV bytes match; strict byte-for-byte verification requires the original archive. No third-party data is relicensed by this repository.
