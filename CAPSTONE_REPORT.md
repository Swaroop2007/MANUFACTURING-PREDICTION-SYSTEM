# Manufacturing Quality Prediction System

**Team:** THE DEBUGGERS  
**Dataset:** MVTec AD Bottle  
**Report status:** Results generated locally; mentor KPI and business cost assumptions still need confirmation.

## 1. Business problem and decision

Bottle quality inspectors need to identify bottles that may have visual defects. The prototype scores an image and flags it for human review. It does not make an autonomous reject decision.

**Intended user:** manufacturing quality inspector (confirm with mentor).  
**Decision:** whether to send a bottle image for manual review.  
**Primary KPI:** macro F1 for good versus defective images.  
**Provisional target:** macro F1 >= 0.70 on the holdout subset, subject to mentor sign-off.

## 2. Data source and quality

The local dataset is MVTec AD Bottle. Its supplied notice cites Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, “A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR 2019. The bundled license is CC BY-NC-SA 4.0; commercial use requires permission from MVTec Software GmbH. The source notices remain in `data/bottle/readme.txt` and `data/bottle/license.txt`.

The recorded counts are 209 good training images, 83 test images (20 good and 63 defective), and 63 ground-truth masks. EDA checked all 355 images: 0 corrupt/unreadable, 0 exact duplicate groups, all 900x900. The 1.5xIQR file-size review flagged 3 test images and 1 mask; those are review prompts, not confirmed data errors. Details are in `reports/eda_report.md` and `reports/eda_summary.json`.

## 3. Feature engineering and pipeline

Images are resized to fixed dimensions and represented with grayscale and RGB appearance values, intensity/color histograms, channel statistics, and simple edge/texture statistics. `StandardScaler` is fit on normal training images only. The same extracted features and data split are used for both models.

## 4. Validation and models

The supplied training split contains only good images, so this is treated as one-class anomaly detection. A fixed-seed split of labeled images from the supplied test folders creates a 24-image validation subset and 59-image holdout subset. Validation labels select the anomaly threshold by macro F1; the holdout subset is used only for final measurement.

Compared methods: an always-defective naive baseline, Isolation Forest, and One-Class SVM. The One-Class SVM was selected using validation macro F1.

## 5. Holdout results

| Method | Macro F1 | Defect precision | Defect recall | Specificity | Balanced accuracy | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Always defective baseline | 0.433 | 0.763 | 1.000 | 0.000 | 0.500 | N/A |
| Isolation Forest | 0.518 | 0.774 | 0.911 | 0.143 | 0.527 | 0.757 |
| One-Class SVM | 0.895 | 1.000 | 0.889 | 1.000 | 0.944 | 0.951 |

Selected-model confusion matrix (true rows normal/defect; predicted columns normal/defect): `[[14, 0], [5, 40]]`. In this holdout sample, the model flagged no normal bottles and missed five defective bottles. The baseline flagged all 14 normal bottles and missed no defective bottles.

## 6. Business impact and error costs

The observed trade-off is 14 fewer false alarms and 5 additional missed defects relative to the always-defective baseline for this 59-image holdout. This baseline is not a measured factory process. The dataset's 76.3% defect share in this holdout is not representative evidence of factory prevalence.

Use mentor/client approved assumptions to calculate:

`net value per comparable batch = (14 × cost per unnecessary review) − (5 × cost per missed defect) + measured inspection labor saved`

Cost per missed defect, cost per unnecessary review, production prevalence, and inspection time saved remain to be supplied. Until then, no monetary savings claim is supported.

## 7. MVP and explainability

The Streamlit app loads the saved model, accepts a bottle image, displays the good/defective screening decision, anomaly score and threshold, closest normal training example, and a simple pixel-difference view. Feature-deviation bars summarize broad departures from training-good feature ranges. These are inspection aids, not causal explanations.

Across the holdout, mean absolute scaled deviations for good versus defective images were: grayscale appearance 0.704 versus 1.518; RGB appearance 0.722 versus 1.611; color/intensity statistics 1.026 versus 1.290; edge/texture statistics 0.751 versus 2.322. This descriptive comparison suggests the defects in this sample differ most in edge/texture and pixel appearance. It is not causal feature importance and should be checked on more representative images.

## 8. Limitations and responsible use

The benchmark is small and controlled. It does not cover factory cameras, changing illumination, production prevalence, or line speed. Threshold selection uses labeled validation images drawn from the supplied test folders; the 59-image holdout subset remains separate. Human review is required. A false negative can pass a defect; a false positive can add inspection work. The prototype is not validated for commercial or production use.

## 9. Reproducibility

Follow the setup and run commands in `README.md`. The pinned environment is described in `pyproject.toml`. Training writes `artifacts/metrics.json` and `artifacts/best_model.joblib`; the dataset and binary model are excluded from Git. All team members should commit and explain their own contribution.

## 10. Before submission

- [ ] Confirm user, decision, KPI target, and operating error costs with mentor.
- [ ] Run EDA and review any corrupt, duplicate, or file-size flagged images.
- [ ] Include actual environment and training run evidence.
- [ ] Run the app from the README instructions and rehearse the demo.
- [ ] Confirm every team member can explain their contribution and code.
