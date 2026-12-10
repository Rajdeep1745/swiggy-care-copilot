"""Serving policy configuration; reusable prediction interfaces follow in B9.

B6 compared the CV-selected XGBoost champion at 0.2, 0.3, 0.4 and 0.5.
Threshold 0.2 minimized the prescribed test cost (INR 6,465), with no tie.
This test-set choice is required by the brief and may be optimistic.
Importing this module performs no fitting, scoring, loading or file writes.
"""

RISK_THRESHOLD = 0.2
