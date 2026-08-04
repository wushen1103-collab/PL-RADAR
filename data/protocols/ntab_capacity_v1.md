# H49 NTAB label-free capacity audit v1

Frozen on 2026-07-18 before reading any NTAB pChEMBL value or baseline prediction.

Use the official 2026-06-29 NTAB v1 files from Zenodo record `19665374`, requiring MD5 `da3a765460346d002a85bf127cc8cad6` for `activities.parquet` and `f33b4ec85b98743d02d52b38b8280c47` for `targets.parquet`. Read only identifiers, split, endpoint, publication year, novelty score, and canonical SMILES from activities, plus target identifiers, sequences, and public classifications. `pchembl_value_filled`, every other outcome, and all released baseline-prediction files are forbidden.

Capacity passes if the official `test_*` rows contain at least 1,000 measurements, 30 assays, 20 targets, 500 unique ligands, all three Ki/Kd/IC50 endpoints, and at least 200 rows/10 assays/10 targets in the hardest `test_sim_0.00_0.35` tier. Every test row must have a nonempty canonical SMILES and a uniquely mapped nonempty target sequence. Report train/validation/test counts and tier breadth without plots. A pass authorizes a separate frozen prediction protocol; it does not authorize reading test outcomes.
