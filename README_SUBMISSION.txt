EBM 501 WEEK 8 - Pan_Tompkins ECG QRS Detection

Overview
This project implements the Pan–Tompkins algorithm for detecting QRS complexes and R-peaks in electrocardiogram (ECG) signals.

The implementation explores ECG signal preprocessing, feature extraction, adaptive thresholding and performance evaluation against reference heartbeat annotations.

The project was developed as part of a biomedical engineering bioinstrumentation assignment
Signal Processing Pipeline

Band-pass filtering (5–15 Hz).

Signal differentiation.

Squaring.

Moving-window integration.

Adaptive thresholding.

Refractory-period blanking (200 ms).

R-peak localisation.

Files:
- pan_tompkins_groupC.py: completed baseline detector (threshold fraction 0.25).
- pan_tompkins_modified.py: modified detector (threshold fraction 0.60).
- activity_A_annotated_false_detection.png: annotated in-class activity false-detection plot.
- B_FP1_mains.png, B_FP2_Twave.png, B_FP3_duplicate.png, B_FN_amplitude.png: Assignment 8 failure examples; embedded in the report.
- record_A_heart_rate.png, record_B_heart_rate.png: heart-rate time series; embedded in the report.
- record_A.csv, annotations_A.csv, record_B.csv, annotations_B.csv: supplied Group C data.

Requirements: Python 3, numpy, scipy, matplotlib.
Install dependencies:
  pip install numpy scipy matplotlib

Run baseline detector:
  python pan_tompkins_groupC.py record_A.csv annotations_A.csv
  python pan_tompkins_groupC.py record_B.csv annotations_B.csv

Run modified detector:
  python pan_tompkins_modified.py record_A.csv annotations_A.csv
  python pan_tompkins_modified.py record_B.csv annotations_B.csv

The scripts print TP, FP, FN, sensitivity, PPV, false alarms/hour, and both reconciliation checks. Add --plot filename.png to save the first false-detection plot.

