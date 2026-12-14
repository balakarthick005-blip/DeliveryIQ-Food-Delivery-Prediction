## Live Application

[Launch DeliveryIQ](https://deliveryiq-food-prediction.streamlit.app)

## Project Highlights

- Validation MAE: 3.09 minutes
- Error reduction: 59.51%
- Best model: Tuned CatBoost Regressor
- Deployment: Streamlit Community Cloud

# DeliveryIQ — Food Delivery Time Prediction

An end-to-end machine learning project that estimates food delivery times from order, restaurant, courier, location and weather information. The application uses a tuned CatBoost regressor and a Streamlit dashboard.

## Business objective

Reduce mean absolute error (MAE) by at least 30% compared with a constant mean delivery-time baseline.

## Dataset

[DataCareerSchool Delivery Time Prediction](https://www.datacareerschool.com/datalabs/delivery-time-prediction)

- 8,000 labelled training records and 2,000 unlabelled test records.
- Target: `delivery_minutes`.
- Inputs include restaurant ID, cuisine, preparation time, city zone, distance, item count, subtotal, courier vehicle, experience, weather and order timestamp.

## Methodology

1. Data quality checks, exploratory analysis, skewness and outlier investigation.
2. Feature engineering: order hour, weekday, weekend and peak-hour indicators, log courier experience and price per item.
3. 80:20 random training-validation split.
4. Mean baseline, Random Forest, XGBoost and CatBoost regression.
5. GridSearchCV hyperparameter tuning and weighted ensemble experiment.
6. Model selection using validation MAE, full-data refit and test predictions.
7. Streamlit application with single-order prediction, CSV batch prediction, model analytics and feature importance.

## Model performance

| Model | Validation MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
| Tuned CatBoost | 3.0899 | 6.6142 | 0.6110 |
| CatBoost | 3.0965 | 6.6213 | 0.6101 |
| Weighted ensemble | 3.1141 | 6.6311 | 0.6090 |
| Tuned XGBoost | 3.3667 | 6.7909 | 0.5899 |
| XGBoost | 3.4284 | 6.9162 | 0.5746 |
| Tuned Random Forest | 3.5942 | 6.9918 | 0.5653 |
| Random Forest | 3.7403 | 7.1157 | 0.5497 |
| Mean baseline | 7.6308 | 10.6122 | -0.0015 |

Tuned CatBoost achieved a **59.51% reduction in validation MAE**, exceeding the 30% project target. Its best cross-validation MAE was approximately 3.2837 minutes.

### Selected model

CatBoost with MAE loss, 800 iterations, depth 4, learning rate 0.05 and L2 leaf regularization 3. The selected configuration was refitted on all 8,000 labelled records and used to predict 2,000 test orders.

## Run locally

From the project directory, with Python 3.11 (the version used for local deployment):

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501. Keep `delivery_time_catboost.cbm` and `feature_engineering.py` beside `app.py`.

## Main files

- `app.py`: Streamlit dashboard
- `feature_engineering.py`: inference-time transformations
- `delivery_time_catboost.cbm`: trained CatBoost model
- `requirements.txt`: application dependencies
- `.streamlit/config.toml`: dashboard theme
- `model_comparison.csv`: evaluation results (if included)
- `predictions.csv`: final test predictions (if included)

## Limitations

Scores are from a random validation split, repeatedly used for model comparison, rather than independent test evaluation. Test labels are unavailable. Chronological validation has not yet been verified. Exceptional delays are difficult to predict, and real-world deployment would require monitoring and fresh data. The application has been launched locally; a public deployment link has not yet been established.

## Technologies

Python, Pandas, NumPy, scikit-learn, XGBoost, CatBoost, Matplotlib, Seaborn, Plotly and Streamlit.
