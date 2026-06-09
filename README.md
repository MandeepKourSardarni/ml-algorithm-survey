# Machine Learning Breadth — Algorithm Survey & Model Comparison

One coherent project that applies and **compares the core families of ML algorithms** on a single dataset, then reports **which model wins each task and why**. Built to demonstrate working fluency across applied ML techniques.

## What's covered

| Task | Family | Algorithms compared | Winner |
|------|--------|---------------------|--------|
| Predict wine quality score | **Regression** | Linear, Ridge, Random Forest, Gradient Boosting | Random Forest (RMSE 0.56, R² 0.50) |
| Predict "high quality" wine | **Classification** | Logistic Regression, KNN, SVM, Random Forest, Gradient Boosting | Random Forest (ROC-AUC 0.95) |
| Visualise structure | **Dimensionality reduction** | PCA (2 components ≈ 46% variance) | — |
| Find natural groupings | **Clustering** | KMeans (k chosen by silhouette → k=2) | — |
| Flag unusual wines | **Anomaly detection** | Isolation Forest (48 outliers flagged) | — |
| Classify text sentiment | **NLP** | TF-IDF + Logistic Regression | — |

**Dataset:** UCI Red Wine Quality — 1,599 wines, 11 physicochemical features, quality 3–8. High-quality (≥7) is ~14% of samples, so classification is imbalanced and is judged on **F1 / ROC-AUC**, not accuracy alone.

## Key takeaways

- **Tree ensembles win** both supervised tasks: wine quality depends on non-linear feature interactions that linear models underfit.
- The cost of that accuracy is **lower interpretability** — which is exactly why explainability tools (e.g. SHAP) matter when such models go to production.
- **Unsupervised structure ≠ the label:** PCA shows heavy class overlap and KMeans groupings don't map onto quality — a useful reminder that clusters aren't classes.
- **Risk lens:** the "best" model by one metric isn't automatically the right one — interpretability, robustness, calibration, and fairness all matter in a regulated setting.

> Scope note: computer vision, reinforcement learning, recommendation systems, and large/agentic LLMs are out of scope for a single tabular dataset and are intentionally excluded rather than faked.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook ml_algorithm_survey.ipynb
```

The dataset (`winequality-red.csv`) is included. Built with Python, scikit-learn, pandas, matplotlib.
