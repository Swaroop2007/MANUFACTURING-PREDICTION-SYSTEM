# Bottle Dataset: Data Quality and EDA

## Source and license

MVTec AD Bottle category. The supplied dataset notice cites Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, 
"A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," CVPR 2019. The bundled license is CC BY-NC-SA 4.0; commercial use requires permission from MVTec Software GmbH. See `data/bottle/readme.txt` and `data/bottle/license.txt`.

## Category counts

| Split | Category | Images |
|---|---|---:|
| train | good | 209 |
| test | broken_large | 20 |
| test | broken_small | 22 |
| test | contamination | 21 |
| test | good | 20 |
| ground_truth | broken_large | 20 |
| ground_truth | broken_small | 22 |
| ground_truth | contamination | 21 |

## Quality checks

- Images inspected: 355
- Images that opened and passed Pillow verification: 355
- Corrupt/unreadable images: 0
- Exact duplicate groups: 0 (extra duplicate files: 0)
- Image dimensions found: 900x900 (355)
- File-size outliers use the 1.5×IQR rule within each split. They are flagged for review, not removed automatically.
- train file-size outliers: 0
- test file-size outliers: 3
- ground_truth file-size outliers: 1

## Findings and gaps

- Training data contains good bottles only, matching one-class anomaly detection.
- Labeled defective examples and masks are supplied in the test folders; this benchmark does not provide a separate labeled validation folder.
- This project creates a deterministic validation/holdout split from the supplied test folders. The holdout subset remains unused for threshold selection.
- The dataset is a small, controlled benchmark. Camera, lighting, line speed, and real factory prevalence are not represented well enough to claim production performance.
- No image records are removed by this script. Investigate any corrupt image or flagged file-size outlier before changing the data.

Full machine-readable counts and file-level flags are in `reports/eda_summary.json`.
