# Contributing

## Workflow
1. `main` is always runnable. Never push directly; open a pull request.
2. Branch names: `wp1/pan-tompkins-tuning`, `wp2/grid-removal`, `wp3/quantization`, `wp4/dashboard-upload`.
3. At least one teammate reviews each PR. CI (`pytest`) must pass.
4. Small, frequent PRs (daily) beat one big merge at the end of the week.

## Interface contract (do not break)
Every signal-producing function returns a **1-D `numpy.ndarray`, sampled at 250 Hz (`config.FS_TARGET`), in mV (electrode level)**.
Peaks are **sample indices** into such an array.

## Code style
- Python 3.10+, type hints where useful, docstrings on public functions.
- Keep notebooks for exploration; move reusable logic into `src/cardionode/`.
- Clear notebook outputs before committing large plots; save final figures to `reports/figures/`.
- Never commit datasets or large models (see `.gitignore`).

## Evaluation rules
- Split train/test **by patient**, never by random beats/windows.
- Report per-class precision/recall/F1 and the confusion matrix, not just accuracy.
- Log every experiment (date, data, params, metrics) in `reports/experiments.md`.
