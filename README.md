# 🏠 Property Price Predictor
link = https://property-price-predictorgitabhi.streamlit.app/ 

A Machine Learning project that predicts residential house sale prices using property characteristics from the Ames Housing dataset.

## Project Overview

This project explores regression algorithms to estimate house prices based on features such as living area, overall quality, garage capacity, bathrooms, and year built.

## Machine Learning Models

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Random Forest with Hyperparameter Tuning

## Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | $18,288 | $29,474 | 0.8867 |
| Decision Tree | $26,477 | $41,195 | 0.7788 |
| Random Forest | $17,413 | $28,513 | 0.8940 |
| Tuned Random Forest | $17,007 | $28,885 | 0.8912 |

The baseline Random Forest achieved the best RMSE and R² on the held-out test set. The tuned model achieved a slightly lower MAE.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Project Structure

```text
property-price-predictor/
├── data/
├── notebooks/
├── models/
├── reports/
├── src/
│   └── app.py
├── requirements.txt
└── README.md
```

## Run Locally

1. Clone this repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the Ames Housing dataset from Kaggle and place `train.csv` inside the `data/` folder.

4. Launch the application:

```bash
python -m streamlit run src/app.py
```

## Dataset

Kaggle: House Prices - Advanced Regression Techniques.

The dataset contains historical residential property sales from Ames, Iowa, USA.

## Limitations

- Predictions are based on historical Ames housing data.
- Results should not be interpreted as current market valuations.
- The application uses a limited set of user inputs and imputes the remaining features, which can reduce prediction reliability.

## Author

Machine Learning Portfolio Project