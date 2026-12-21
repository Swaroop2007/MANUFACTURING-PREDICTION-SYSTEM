# Manufacturing Quality Prediction System

**Team:** THE DEBUGGERS  
**Project type:** Bottle image defect-screening prototype

## Problem and scope

This prototype screens a bottle image as **good** or **defective** using the MVTec Anomaly Detection (MVTec AD) Bottle category. It trains only on normal training images, compares two one-class anomaly models, and provides a local demo.

The project measures image-level defect detection. It does not identify the exact defect type or provide production-grade inspection. The separate `data/ai4i2020.csv` dataset is outside this image-project scope unless the mentor asks the team to change scope.

## Dataset

The licensed MVTec AD Bottle images and masks are included in `data/bottle/`:

```text
data/bottle/
├── train/good/
├── test/
│   ├── good/
│   ├── broken_large/
│   ├── broken_small/
│   └── contamination/
└── ground_truth/
```

The dataset is shared under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0); retain these notices and do not use it commercially without permission from MVTec Software GmbH. Cite Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, “A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR 2019. The supplied notices are `data/bottle/readme.txt` and `data/bottle/license.txt`. The unrelated `data/ai4i2020.csv` file is not part of this project and is excluded from Git.

The image-count check found:

- Train: 209 good images
- Test: 20 good and 63 defective images across three defect categories
- Ground truth: 63 defect masks

## Provisional KPI

Primary metric: **macro F1** for the good/defective decision, so both classes affect the score. Report defect precision and recall, specificity, balanced accuracy, ROC AUC, and the confusion matrix as supporting metrics. Do not use accuracy alone.

Provisional target for mentor sign-off: macro F1 of at least 0.70 on the holdout subset and improvement over the naive always-defective baseline. These are targets, not achieved results. Confirm the KPI and target with the mentor before presenting them as agreed.

## Validation design

The 209 normal training images are used to fit the models. The labeled images in the supplied test folders are split once, with a fixed seed, into a validation subset and a holdout subset. Validation labels are used only to choose each model's decision threshold. Final metrics are calculated on the holdout subset. Do not tune the model or threshold against holdout results.

Because the dataset has a small test set, include split sizes and limitations when presenting results. Do not claim performance on real production-line images.

## Code map

- `src/features.py` turns an image into a fixed-length feature vector. Small helpers handle resizing and histograms.
- `src/train.py` loads folders, makes the validation/holdout split, scales features, compares models, and saves results.
- `src/eda.py` checks image files and writes the data-quality reports.
- `app.py` keeps the same Streamlit screen and calls small helpers for scoring and the reference-image comparison.
- `check_dataset.py` prints image counts by split and category.

## Setup (Windows PowerShell)

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m src.train
streamlit run app.py
```

The first training run creates `artifacts/metrics.json` and `artifacts/best_model.joblib`. The model file is local and is not committed. Run training before launching the demo. The full installed environment is pinned in `requirements.txt`; top-level project metadata and direct dependencies are also listed in `pyproject.toml`.

## Models and baseline

- Naive baseline: label every image defective.
- Isolation Forest trained on good images only.
- One-Class SVM trained on good images only.

Both models use the same image features, validation split, threshold-selection rule, and holdout set. The selected model is chosen using validation macro F1. The threshold is never chosen from holdout labels.

## Results

Training run completed with seed 42: 209 normal images for training, 24 labeled images for threshold selection, and 59 holdout images. The threshold was selected on validation macro F1, then applied unchanged to holdout data. Results below are from this run; rerun and replace them if the pipeline or split changes.

| Method | Macro F1 | Defect precision | Defect recall | Specificity | Balanced accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Always defective baseline | 0.433 | 0.763 | 1.000 | 0.000 | 0.500 | N/A |
| Isolation Forest | 0.518 | 0.774 | 0.911 | 0.143 | 0.527 | 0.757 |
| One-Class SVM (selected) | 0.895 | 1.000 | 0.889 | 1.000 | 0.944 | 0.951 |

The selected One-Class SVM exceeded the provisional macro-F1 target of 0.70 on this holdout split. This is a small benchmark result and should not be treated as an estimate of production performance. Its holdout confusion matrix, selected threshold, and validation metrics are recorded in `artifacts/metrics.json`.

## Business impact estimate

On this 59-image holdout, the always-defective baseline produced 14 false alarms and 0 missed defects. The selected One-Class SVM produced 0 false alarms and 5 missed defects. This is a trade-off against a deliberately simple baseline, not a comparison with a measured factory process. The observed test-set defect prevalence is unusually high and must not be projected to production.

Use stakeholder-approved cost assumptions before estimating money saved:


`estimated net value per comparable batch = (14 × cost per unnecessary review) − (5 × cost per missed defect) + measured inspection labor saved`

The cost inputs and production prevalence still need mentor/client confirmation. Do not present an actual monetary benefit until those assumptions are supplied and labeled.

## Team work plan

- **Team lead:** scope and mentor sign-off, integration, README, and final demo.
- **Model owner:** feature pipeline, baseline/model training, and evaluation results.
- **Demo and research owner:** local app, dataset source/license summary, model card, and presentation.

All members should make and explain their own contributions. Use the shared task board and commit work from each member.

## AI assistance and attribution

Some project code and documentation were prepared with AI assistance. Each team member should review and understand the work they present, and disclose AI assistance according to the capstone programme's rules. Keep individual contributions visible in the team Git history.

## Limitations and responsible use

This is a small public benchmark, not a representative production sample. Defect prevalence in the test folders may differ from production. A false negative can allow a defective bottle through; a false positive can trigger unnecessary manual inspection. Agree acceptable costs and operating thresholds with the mentor. Human review is required; do not use this prototype as an autonomous quality-control decision.

The demo shows the uploaded image, anomaly score, threshold, closest normal training example, and broad feature-deviation cues. The evaluation report also summarizes feature deviations for good versus defective holdout images. These cues help inspect a result but are not causal explanations. Lighting, camera position, and background changes may affect predictions.

## Data quality report

Run `python -m src.eda` to regenerate `reports/eda_report.md` and `reports/eda_summary.json`. The latest scan checked 355 images: all opened successfully, found zero exact duplicate groups, and found all images at 900x900. The 1.5xIQR check flagged 3 test-image and 1 ground-truth-mask file sizes for manual review; no files were removed.

## Pitch deck

The editable six-slide pitch deck is in `presentation/THE_DEBUGGERS_Bottle_Defect_Pitch.pptx`. Rehearse the five-minute story and live upload demo before presenting.

## Deliverables checklist

- [ ] Mentor-approved user, KPI, target, and scope
- [x] Data source, license, data-quality notes, and EDA
- [x] Baseline and two models compared on the same split
- [x] Holdout metrics and confusion matrix recorded
- [x] Local demo implemented and started from the saved model; rehearse before submission
- [x] Model card and limitations documented
- [ ] Five-minute pitch and live demo rehearsed
- [ ] Dataset and trained binary model kept out of Git

