# FinGuard AI

AI-Powered Credit Card Fraud Detection System

## Overview

FinGuard AI is a machine learning application designed to identify potentially fraudulent credit card transactions. It uses supervised binary classification and a Random Forest classifier to analyze transaction information and generate fraud risk scores.

## Features

- Interactive dashboard
- Manual transaction analysis
- Fraud risk scoring
- Legitimate and suspicious transaction classification
- Data visualization
- Machine learning model evaluation
- Threshold optimization

## Technologies

- Python
- Scikit-learn
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

## Dataset

The final model uses a simulated credit card transaction dataset containing 1,852,394 transactions, including 9,651 fraudulent transactions.

## Input Features

- Transaction amount
- Merchant category
- Transaction hour
- Day of the week
- Month
- City population
- Distance between customer and merchant

## Final Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 99.79% |
| Precision | 78.13% |
| Recall | 64.62% |
| F1-score | 70.73% |
| Classification threshold | 0.90 |

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/FinGuard-AI.git
cd FinGuard-AI
pip install -r requirements.txt
```

Obtain the original dataset and execute the training notebook to generate the model file before starting the application.

```bash
python -m streamlit run app_v2.py
```

## Limitations

This project is an educational prototype trained on historical simulated data. Predictions are not proof of fraud, and the model can produce false positives and false negatives. It is not connected to a live banking system.

## Future Improvements

- Model explainability
- Real-time transaction monitoring
- Independent validation
- Improved fraud recall
- Secure banking system integration

## Authors

- Mohamed Abdullahi Hassan
- Mohamud Ahmed Mohamed
- Mohamed Aboubakar Hassan

Developed as part of an Artificial Intelligence course project.
