# X-MECH — reproducibility companion

Franka Anyama Undie, Victor Agorye Undie, Akomaye Jeremiah Ikwen, Michelle Uke Eraye.
Companion to the scientifically audited J-BHI manuscript, *X-MECH: Compact Multimodal Wearable Representations for Participant-Independent Activity Recognition and Explainability Assessment*.

## Scope
Retrospective PAMAP2 feature-table experiments: 9,658 windows, 9 participants; primary analysis 9,627 windows from participants 1–8, 12 activities, 26 features. Participant 9 is excluded. The input uses activity-label-informed segmentation and noncausal interpolation. This is not a raw-data or live-streaming reproduction. The recovered R excerpt is incomplete and is provided as historical provenance, not runnable preprocessing. The alternative feature table of uncertain provenance is deliberately excluded.

## Setup
Use Python 3.13.5 (the package verification environment; original training environment not independently documented). From this directory:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py audit
python run.py coverage
```

The audit uses archived results only. The coverage and training commands require the exact input CSV in `data/` (see data/README.md). The exact derived feature CSV is included in this repository. See data/LICENSE.md for attribution and licensing. Reviewer access must be arranged before submission.

## Independent training
```sh
python run.py train --models svm
python run.py train --models ablation --jobs 4
python run.py explain
```
Omit `--subject` to train all eight folds; use `--subject 1` for a single fold. `--models rf` trains only the full 26-feature RF. Each invocation retrains selected folds even when archived results exist. Outputs and predictions go to `work/`, never to `reference_results/`. Run sequentially, not concurrent invocations in the same directory. Each completed fit prints the maximum absolute difference from the archived accuracy, present-class macro-F1 and balanced accuracy. Exact agreement can depend on library versions. Explanation scripts regenerate RF200 feature and grouped permutation results; compare their CSVs in `work/` with corresponding archived files. The additional scripts for experiments 5 and 6 are retained for provenance; use run.py as the primary entry point.

## Mapping to manuscript
- Table I: experiment 06 RF500 and experiment 05 harmonized SVM fold CSVs; `work/classifier_summary.csv` from audit.
- Tables II–III and Fig. 1: experiment 12 verified ablation fold CSV; `work/ablation_summary.csv` from audit. Accuracy is an unweighted mean across held-out participants.
- Explanation results: experiment 02 individual feature permutations, correlations and rank stability; experiment 03 grouped permutations (five repeats per group/fold). RF200 diagnostics are separate from RF500 comparisons.
- Historical R temperature ablation: Reviewer3 CSVs; not a harmonized Python comparison. Historical metric policy may differ.
- Dataset coverage: experiment 04 outputs.

## Verification status
Archived audit and coverage executed successfully. One independent SVM fold and one independent RF500 full-feature fold (subject 1) were retrained and matched the archived three primary metrics exactly. See audit_log.txt and smoke_test.txt. All remaining fits and the raw preprocessing have not been independently rerun during packaging. The raw recordings are not included. No clinical, latency, power or network measurements are claimed.

## Data source and rights
A. Reiss, PAMAP2 Physical Activity Monitoring, UCI Machine Learning Repository, 2012. https://doi.org/10.24432/C5NW2H . The included derived feature dataset is designated CC BY 4.0; see data/LICENSE.md for attribution and modifications. Original X-MECH software is designated MIT (see LICENSE), subject to the rights of its copyright holders. Third-party materials retain their respective licenses. Obtain all necessary approvals before public release. Do not upload the private archive itself.

Run `python plot_ablation.py` to regenerate a participant-level ablation figure from archived fold results. This is a reproducible companion plot, not a guarantee of pixel-identical manuscript artwork.
