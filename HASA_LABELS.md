# HASQI / HASPI labels for training

Your `train_list.csv` and `val_list.csv` need **real** `HASQI` and `HASPI` values (not all `0.0`), or validation Pearson will be `undef` and the model will not learn meaningful scores.

## 1. Install

```bash
cd "/path/to/Hasa-project"
python3 -m pip install -r requirements.txt
```

## 2. Dry run (3 samples)

```bash
python3 tools/fill_hasqi_haspi_labels.py --csv val_list.csv --dry-run
```

## 3. Fill columns (slow: ~seconds per clip)

Keep a backup first, or use `--output`:

```bash
cp val_list.csv val_list.backup.csv
python3 tools/fill_hasqi_haspi_labels.py --csv val_list.csv --workers 4

cp train_list.csv train_list.backup.csv
python3 tools/fill_hasqi_haspi_labels.py --csv train_list.csv --workers 4
```

Partial runs: `--start`, `--end`, `--max-rows`. Failures are logged to `*.errors.log` next to the output CSV.

## 4. Retrain HASA-Net

Then run training as usual. Pearson on validation should become numeric when both targets and predictions vary.

**Note:** This uses **pyclarity** implementations of `hasqi_v2` / `haspi_v2`. They are intrusive metrics (need `ref` + `data` + `HL`); they are **not** guaranteed bit-identical to MATLAB reference code, but give sensible spread for supervision.
