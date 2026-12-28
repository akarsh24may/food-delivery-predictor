# Delivery Time and Late-Order Predictor for a Food-Delivery App

A beginner-friendly end-to-end machine learning project that explores, cleans, and models food-delivery orders to:
1. **Estimate delivery time (ETA)** with a typical error range.
2. **Predict late orders** with an early-warning classifier.

## Project Structure

```text
food-delivery-predictor/
├── delivery_predictor_project_beginner_colab.ipynb
├── README.md
└── data/
    └── food_orders_project.csv   # Add your dataset here (not committed if simulated/private)
```

## Quick Start (Google Colab)

1. Open [Google Colab](https://colab.research.google.com/) and go to **File → Upload notebook**.
2. Upload `delivery_predictor_project_beginner_colab.ipynb`.
3. In Colab's left **Files** sidebar, upload `food_orders_project.csv` (or mount Google Drive).
4. If you place the file inside `data/`, update `DATA_PATH` in the setup cell:
   ```python
   DATA_PATH = "data/food_orders_project.csv"
   ```
5. Click **Runtime → Run all**.

## What the Notebook Covers

- **Task 1 · Explore & Clean:** Removes exact duplicates, standardizes `weather` and `traffic` labels, drops impossible delivery times (`<= 0` or `> 180` min), and fills missing ratings/active-order counts with the median.
- **Task 2 · Delivery Time Prediction (Regression):** Compares a training-mean baseline against **Linear Regression** and **Decision Tree Regressor** (`max_depth` checked for overfitting).
- **Task 3 · Late-Order Prediction (Classification):** Compares **Logistic Regression** (with `StandardScaler`) and **Decision Tree Classifier** against an always-on-time baseline, reports the confusion matrix, and demonstrates **data leakage** using `delivery_time_min`.
- **Task 4 · Estimator & Insights:** Computes typical miss bands by ETA bucket (`under 30`, `30 to 50`, `50 and over`), provides `estimate_delivery()`, tests sample orders (A, B, C), and inspects top feature importances.

## Key Takeaways & Limitations

- Congestion (`traffic_score`), trip length (`distance_km`), and `promised_time_min` drive most of the tree's splits.
- **Recall** matters closely for dispatch triage so truly late orders are caught early.
- **Limitation:** Because the dataset is simulated and static at order placement, re-validate on live operational data before any real-world rollout.
