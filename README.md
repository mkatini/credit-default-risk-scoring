# Credit Default Risk Scoring: Probability Calibration & Cost-Sensitive Thresholding

![Credit EDA Drivers](images/credit_eda_drivers.png)

## 1. Executive Summary
A FinTech credit risk modeling pipeline analyzing **30,000 credit card client records** (`22.1%` baseline default rate) to predict next-month payment default, calibrate true default probabilities, and optimize lending approval thresholds under asymmetric financial loss.

### Key Findings & Business Recommendations
* **Delinquency Cliff (`PAY_1`):** Clients current on payments (`PAY_1 <= 0`) default at **12.8%–16.8%**, whereas falling **2–3 months behind** spikes default rates to **69.1%–75.8%**. Early SMS/automated restructuring alerts at 1 month overdue (`33.9%` risk) offer the highest-leverage intervention window.
* **Cumulative Utilization & Payment Stress:** Engineered financial ratios reveal that borrowers delayed across all 6 billing cycles default at **70.3%** (vs. **11.7%** for zero delays), while defaulters carry nearly double the median credit utilization (~46% vs. ~24%).
* **26.3% Portfolio Loss Reduction via Cost-Sensitive Thresholding:** Benchmarking Logistic Regression, Random Forest, and XGBoost yielded a **Calibrated XGBoost** classifier (`Test ROC-AUC: 0.7826 | Test PR-AUC: 0.5619`). Shifting the decision cutoff from the standard **0.50** (`4,459` loss units) to an optimal **0.15** cutoff (`3,288` loss units) reduces expected portfolio loss by **26.3%** under a 5:1 default-principal-to-interest loss ratio.

![Calibration and Cost Threshold](images/credit_calibration_and_cost_threshold.png)

---

## 2. Project Architecture
* `notebooks/01_credit_eda_and_feature_engineering.ipynb`: Consolidates undocumented demographic codes (`EDUCATION`, `MARRIAGE`), engineers utilization ratios, utilization trends, payment-to-bill coverage, and delinquency streak features, and visualizes core risk drivers.
* `notebooks/02_risk_modeling_calibration_and_cost_threshold.ipynb`: Stratified 5-Fold CV benchmarking on ROC-AUC and PR-AUC, Isotonic probability calibration (`CalibratedClassifierCV`), reliability curve diagnostics, and minimum-loss threshold optimization.
* `images/`: High-resolution charts for exploratory risk analysis and threshold optimization.

---

## 3. How to Reproduce
1. Clone this repository and install dependencies:
   ```bash
   pip install -r requirements.txt