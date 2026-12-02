# Model Card: Bottle Defect Screening Prototype

## Intended use

Educational capstone prototype for screening MVTec AD Bottle images as good or defective. It is not validated for production quality control.

## Data and training

- Source: local MVTec AD Bottle dataset; retain its source and license information with the local dataset.
- Attribution: Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, “A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR 2019. The included license is CC BY-NC-SA 4.0; commercial reuse requires permission from MVTec Software GmbH.
- Training: normal images in `data/bottle/train/good` only.
- Validation: labeled validation subset drawn from the supplied test folders; used to select the anomaly threshold.
- Holdout: separate fixed-seed subset used for final reporting only.

## Models

Isolation Forest and One-Class SVM are compared. The selected model is the one with the highest validation macro F1. The always-defective naive baseline is reported for context.

## Evaluation

With seed 42, One-Class SVM was selected on validation macro F1 (0.899). On the 59-image holdout it achieved macro F1 0.895, defect precision 1.000, defect recall 0.889, specificity 1.000, balanced accuracy 0.944, and ROC AUC 0.951. Confusion matrix (true rows normal/defect, predicted columns normal/defect): `[[14, 0], [5, 40]]`. Always-defective baseline macro F1 was 0.433. Full metrics, feature-deviation summaries, and split sizes are in `artifacts/metrics.json`.

The test set is small and has a high defect prevalence; these scores are benchmark results, not production estimates. Threshold selection uses a 24-image validation subset drawn from the supplied test folders. The remaining 59 images are held out from threshold selection.

## Risks and limitations

Small benchmark; limited variation in camera, lighting, and manufacturing conditions; image-level decision only; five defective holdout images were missed in this run; no demonstrated monetary benefit; feature-deviation cues are descriptive and not causal. Human review is required. Dataset license is CC BY-NC-SA 4.0; commercial reuse requires permission from MVTec Software GmbH.

## Fairness and privacy

The benchmark has no demographic or operator-group labels, so subgroup fairness cannot be measured. The demo is intended to run locally; treat uploaded production images as confidential and keep them in approved storage. Camera, lighting, and line variation still need evaluation.

## Human oversight

Treat each prediction as a screening aid. A person must review the image before any quality decision.

