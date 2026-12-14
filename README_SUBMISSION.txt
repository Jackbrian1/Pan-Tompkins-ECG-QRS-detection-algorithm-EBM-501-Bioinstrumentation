EBM 501 WEEK 8 — GROUP C SUBMISSION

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
