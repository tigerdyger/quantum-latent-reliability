# Reproducing the SC4001 project

Run commands from the code directory. The verified platform is Apple Silicon macOS, Python 3.12.13, with CPU training. The lock file fixes all 12 packages, including NumPy 2.5.2, PyTorch 2.13.0 and SciPy 1.18.0. Other operating systems require a separately validated environment.

Generated data and model weights are recreated by the commands below. Saved summaries document the original experiment; their paths and hashes are historical provenance. Use a new output directory for every reproduction attempt.

## 1. Environment and tests

Install `uv`, then create a new environment:

```sh
uv venv --python 3.12.13 .venv
uv pip sync --python .venv/bin/python requirements-macos.lock --require-hashes
uv pip check --python .venv/bin/python
.venv/bin/python tools/check_delivery_environment.py --output work/reproduction/pretest
```

The checker runs the current test suite and five historical pilot regressions. It records both exit codes, logs and source hashes in `pretest.json`, and marks success only when both suites pass and the sources remain unchanged. This receipt can be supplied to the final-evaluation freeze below.

## 2. Data and short execution check

```sh
.venv/bin/python tools/build_stage4_data.py \
  --protocol work/stage5-validation-20261031/development-generation-protocol.json \
  --output data/reproduction-dev
.venv/bin/python tools/check_stage4c.py \
  --protocol configs/stage4-draft.json --data data/reproduction-dev \
  --output work/reproduction/smoke --epochs 1
```

Data generation solves the 49 registered physical points and creates separate 256-shot training and readout banks, with a 35/7/7 split by parameter point. The short check runs six configurations across four model families for one epoch each. It checks the training and evaluation pipeline; the report uses the full budgets below.

## 3. Full development experiments

The frozen v1.0 protocol and E01 correction define the same 30 core runs, five training seeds, and 200/400-epoch checkpoints as the report.

```sh
.venv/bin/python tools/run_stage5.py \
  --freeze work/stage4-frozen-v1.0 \
  --erratum work/stage4d-audit-20261031/stop-rule-erratum.json \
  --data data/reproduction-dev --output work/reproduction/core
.venv/bin/python tools/summarize_stage5.py \
  --input work/reproduction/core --output work/reproduction/core-summary
.venv/bin/python tools/verify_stage5.py \
  --input work/reproduction/core --summary work/reproduction/core-summary \
  --output work/reproduction/core-verification.json
.venv/bin/python tools/run_stage6.py \
  --freeze work/stage4-frozen-v1.0 \
  --erratum work/stage4d-audit-20261031/stop-rule-erratum.json \
  --data data/reproduction-dev --core work/reproduction/core \
  --output work/reproduction/warmup
.venv/bin/python tools/summarize_stage6.py \
  --input work/reproduction/warmup --core work/reproduction/core \
  --output work/reproduction/warmup-summary
.venv/bin/python tools/verify_stage6.py \
  --input work/reproduction/warmup --core work/reproduction/core \
  --summary work/reproduction/warmup-summary \
  --output work/reproduction/warmup-verification.json
```

The nine warmup runs use three paired seeds and remain development diagnostics. The core models proceed to final evaluation under the registered selection rule.

## 4. Final evaluation in the new location

Use the fresh test receipt from step 1. If any source has changed since testing, rerun the checker into a new directory and supply that receipt. Keep the new source tree and artifact locations fixed after sealing.

```sh
.venv/bin/python tools/run_stage7.py freeze \
  --freeze work/stage4-frozen-v1.0 \
  --erratum work/stage4d-audit-20261031/stop-rule-erratum.json \
  --development data/reproduction-dev --core work/reproduction/core \
  --pretest work/reproduction/pretest/pretest.json \
  --output work/reproduction/final-seal
.venv/bin/python tools/run_stage7.py evaluate \
  --seal work/reproduction/final-seal/seal.json \
  --data data/reproduction-final --output work/reproduction/final
.venv/bin/python tools/summarize_stage7.py \
  --input work/reproduction/final --output work/reproduction/final-summary
.venv/bin/python tools/verify_stage7.py \
  --input work/reproduction/final --summary work/reproduction/final-summary \
  --output work/reproduction/final-verification.json
```

The evaluator generates the registered 36-point final bank after sealing. This is a reproduction of the existing protocol and seeds. Historical `seal.json` and `pretest-accepted.json` refer to the original paths and source revision; preserve them as records. The historical `--revision` option applies to verification of the original artifacts, and is omitted for this fresh run.

## 5. Rebuild figures and tables from saved results

Use a separate plotting environment; install Arial on the host. The optional external alignment auditor is not required.

```sh
uv venv --python 3.12.13 .plot-venv
uv pip sync --python .plot-venv/bin/python work/stage5-validation-20261031/plot-requirements.txt
.plot-venv/bin/python tools/plot_report_figure1.py --output work/reproduction/figure1
.plot-venv/bin/python tools/plot_report_figure2.py --output work/reproduction/figure2
.plot-venv/bin/python tools/plot_report_figure3.py --output work/reproduction/figure3
.venv/bin/python tools/build_report_table1.py --output work/reproduction/table1
.venv/bin/python tools/build_report_table2.py --output work/reproduction/table2
```

These defaults read the packaged original summaries. For newly reproduced results, supply `--final-summary` and `--core-summary` to Figure 2, `--summary` to Figure 3, and `--summary` plus `--metrics` to Table 2. Figure 1 reads the original seal's design fields only. The saved summaries are sufficient for these plots and tables; training and model verification require the generated artifacts from steps 2–4.

The PDF is the report deliverable. The optional standalone `report-source` directory sits beside the code directory and contains `main.tex`, `references.bib` and the three figure PDFs. From the code directory, compile with `latexmk -xelatex -cd ../report-source/main.tex` in an environment with XeLaTeX, Biber, latexmk and Arial.

## Verification scope

The local delivery check rebuilt the locked environment, ran 306 current tests and five pilot regressions from a relocated code copy, regenerated the three development-data files byte-for-byte, and completed the six-configuration short check. Full 30-run training, nine warmup runs and final evaluation were completed in the original experiment; they were not repeated during the delivery check.
