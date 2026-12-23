# Five-Minute Capstone Pitch and Demo

## 0:00-0:40 - Problem and decision

“Quality inspectors need to screen bottle images for visible defects. Our prototype flags a bottle image for human review. We use MVTec AD Bottle and do not make automatic rejection decisions.”

## 0:40-1:20 - Data and quality

Show the data split and category counts: 209 good training images, 20 good and 63 defective test images, and 63 defect masks. State the dataset citation and CC BY-NC-SA 4.0 license. Mention the small benchmark and that the held-out defect prevalence does not represent a factory.

## 1:20-2:20 - Method

Explain the image features in plain language, then describe that Isolation Forest and One-Class SVM learn what normal training bottles look like. Compare both against the always-defective baseline. Explain that the threshold is selected on validation data and the holdout is only used for final metrics.

## 2:20-3:10 - Evidence

Show the holdout comparison: baseline macro F1 0.433, Isolation Forest 0.518, One-Class SVM 0.895. For the selected model, show precision 1.000, recall 0.889, specificity 1.000, balanced accuracy 0.944, and ROC AUC 0.951. Show confusion matrix `[[14, 0], [5, 40]]` and explain five defects were missed in this 59-image sample.

## 3:10-4:10 - Live demo

1. Start the desktop checker with `python predict_image.py`.
2. Choose one known good bottle image in the file picker and explain its prediction, score, and threshold.
3. Run the checker again with one known defective image and compare the result.
4. Explain that this is a screening aid and a person must review each result.

## 4:10-5:00 - Impact, limitations, next step

The model reduced false alarms from 14 to 0 relative to the naive baseline but missed 5 defects that the baseline flags. Do not call this a real-world improvement: the current comparison is against a naive model, not a measured factory process. Give a money estimate only after the mentor supplies missed-defect costs, false-alarm costs, production prevalence, and inspection time saved. Recommend a controlled pilot with human review and representative factory images.

## Questions every team member should be ready to answer

- What part of the code did you write and how does it work?
- Why is this one-class anomaly detection task?
- How did you choose the threshold without tuning on holdout labels?
- What does the confusion matrix say about missed defects and false alarms?
- What data would be needed before using this on a factory line?
