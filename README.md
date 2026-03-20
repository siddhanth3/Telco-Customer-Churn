# 🔮 Telco Customer Churn AI

An advanced customer churn prediction and analysis project for a telecom company. Uses **Random Forest** classification with **SHAP explainability** to predict whether a customer is likely to churn, and provides actionable insights via an interactive **Streamlit** dashboard.

## Features

- **Churn Prediction** — Predict churn risk for individual customer profiles using a trained Random Forest model.
- **SHAP Explainability** — Understand *why* the model made its prediction with feature-level SHAP analysis.
- **Interactive Dashboard** — Streamlit-based UI with gauge charts, SHAP bar plots, churn distribution, and global feature importance.
- **SQL Analysis** — MySQL queries for deeper data exploration.

## Tech Stack

| Layer | Tools |
|-------|-------|
| ML Model | Scikit-learn (Random Forest), CatBoost |
| Explainability | SHAP |
| Visualization | Plotly, Seaborn, Matplotlib |
| Dashboard | Streamlit |
| Data Analysis | Pandas, NumPy, MySQL |

## Project Structure

```
├── churn_app.py                              # Streamlit dashboard app
├── Customer_Churn_Analysis_and_Modeling.ipynb # Jupyter notebook with EDA & modeling
├── churn_clean.csv                           # Cleaned dataset
├── churn_data.csv                            # Raw dataset
├── Data Analysis MySQL/
│   └── churn_analysis.sql                    # SQL queries for analysis
└── README.md
```

## Getting Started

### Prerequisites

```bash
pip install streamlit pandas numpy scikit-learn shap matplotlib seaborn plotly
```

### Run the Dashboard

```bash
streamlit run churn_app.py
```

## Dataset

The dataset contains customer demographics, account information, and service usage details for a telecom company. The target variable is **Churn** (Yes/No).

## License

This project is for educational and analytical purposes.
