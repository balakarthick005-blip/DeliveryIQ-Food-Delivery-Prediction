from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from catboost import CatBoostRegressor
from feature_engineering import prepare_features

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='DeliveryIQ', page_icon='🛵', layout='wide')

@st.cache_resource
def load_model():
    model = CatBoostRegressor()
    model.load_model(str(ROOT / 'delivery_time_catboost.cbm'))
    return model

try:
    model = load_model()
except Exception as exc:
    st.error(f'Unable to load the trained model: {exc}')
    st.stop()

RAW = ['restaurant_id','cuisine','restaurant_avg_prep_minutes','city_zone','distance_km','items_count','order_subtotal','courier_vehicle','courier_trips_completed','weather','order_placed_at']
CAT = ['restaurant_id','cuisine','city_zone','courier_vehicle','weather']
NUM = ['restaurant_avg_prep_minutes','distance_km','items_count','order_subtotal','courier_trips_completed']

def predict(raw):
    missing = sorted(set(RAW) - set(raw.columns))
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(missing))
    if raw.empty:
        raise ValueError('No orders found.')
    data = raw.copy()
    for col in NUM:
        data[col] = pd.to_numeric(data[col], errors='raise')
        if np.isinf(data[col]).any():
            raise ValueError(f'{col} contains infinite values.')
        if col != 'courier_trips_completed' and data[col].isna().any():
            raise ValueError(f'{col} contains missing values.')
        if (data[col] < 0).any():
            raise ValueError(f'{col} must be nonnegative.')
    if (data['items_count'] < 1).any() or (data['items_count'] % 1 != 0).any():
        raise ValueError('items_count must be a positive integer.')
    data['order_placed_at'] = pd.to_datetime(data['order_placed_at'], errors='raise')
    if data['order_placed_at'].isna().any():
        raise ValueError('Order timestamps cannot be missing.')
    # CSVs with missing IDs may infer floats; restore integer category labels.
    def normalize_id(v):
        if pd.isna(v):
            return 'unknown'
        try:
            n = float(v)
            return str(int(n)) if np.isfinite(n) and n.is_integer() else str(v)
        except (ValueError, TypeError, OverflowError):
            return str(v)
    data['restaurant_id'] = data['restaurant_id'].map(normalize_id)
    prepared = prepare_features(data)
    expected = list(model.feature_names_)
    if set(expected) != set(prepared.columns):
        raise ValueError('Engineered features do not match the saved model.')
    predictions = np.asarray(model.predict(prepared[expected]))
    if not np.isfinite(predictions).all():
        raise ValueError('Model produced non-finite predictions.')
    return predictions

st.sidebar.title('🛵 DeliveryIQ')
page = st.sidebar.radio('Navigation', ['Delivery Predictor','Bulk Prediction','Model Analytics','Feature Importance','About Project'])
st.sidebar.divider()
st.sidebar.caption('Tuned CatBoost · Local inference')
st.title('DeliveryIQ')
st.caption('Intelligent food delivery prediction and analytics')
a,b,c = st.columns(3)
a.metric('Validation MAE','3.09 min')
b.metric('Error reduction','59.51%')
c.metric('Validation R²','0.6110')
st.divider()

if page == 'Delivery Predictor':
    st.header('Estimate delivery time')
    with st.form('order'):
        a,b,c = st.columns(3)
        with a:
            rid = st.number_input('Restaurant ID',1,160,1)
            cuisine = st.selectbox('Cuisine',['indian','thai','pizza','mexican','salads','chinese','sushi','burgers'])
            zone = st.selectbox('City zone',['downtown','midtown','uptown','suburbs_north','suburbs_south'])
            prep = st.slider('Preparation time (min)',5.0,22.3,13.4,0.1)
        with b:
            distance = st.slider('Distance (km)',0.6,13.3,3.0,0.1)
            items = st.number_input('Number of items',1,8,2)
            subtotal = st.number_input('Order subtotal',min_value=8.0,max_value=127.64,value=30.0)
            vehicle = st.selectbox('Vehicle',['bike','scooter','car'])
        with c:
            weather = st.selectbox('Weather',['clear','cloudy','rain','heavy_rain','unknown'])
            trips = st.number_input('Courier trips completed',min_value=0,value=150)
            date = st.date_input('Order date')
            time = st.time_input('Order time')
        submitted = st.form_submit_button('Predict delivery time',type='primary',use_container_width=True)
    if submitted:
        raw = pd.DataFrame([dict(zip(RAW,[rid,cuisine,prep,zone,distance,items,subtotal,vehicle,trips,weather,datetime.combine(date,time)]))])
        try:
            eta = float(predict(raw)[0])
            st.success('Prediction successful')
            st.metric('Estimated delivery time',f'{eta:.2f} minutes')
            if eta < 0:
                st.warning('The model produced an invalid negative estimate.')
            if not 10 <= time.hour <= 23:
                st.warning('This order hour is outside the hours observed in training EDA.')
            st.caption('Point estimate only; exceptional delays may be underpredicted.')
        except Exception as exc:
            st.error(str(exc))

elif page == 'Bulk Prediction':
    st.header('Predict multiple orders')
    st.write('Upload a CSV containing the original order features. The order_id column is optional.')
    sample = pd.DataFrame([dict(zip(RAW,[1,'indian',13.4,'downtown',3.0,2,30.0,'bike',150,'clear','2025-03-01 12:00:00']))])
    st.download_button('Download example CSV',sample.to_csv(index=False),'example_orders.csv','text/csv')
    uploaded = st.file_uploader('Upload orders CSV',type=['csv'])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            st.dataframe(raw.head(10),use_container_width=True)
            st.caption(f'{len(raw):,} orders uploaded')
            if st.button('Generate predictions',type='primary'):
                with st.spinner('Predicting delivery times...'):
                    predictions = predict(raw)
                output = pd.DataFrame({'order_id':raw['order_id'] if 'order_id' in raw else np.arange(1,len(raw)+1),'delivery_minutes':predictions})
                st.session_state['bulk_result'] = output
                st.session_state['bulk_source'] = uploaded.getvalue()
            if st.session_state.get('bulk_source') == uploaded.getvalue():
                output = st.session_state['bulk_result']
                st.success(f'{len(output):,} predictions generated')
                a,b,c = st.columns(3)
                a.metric('Average',f"{output.delivery_minutes.mean():.2f} min")
                b.metric('Minimum',f"{output.delivery_minutes.min():.2f} min")
                c.metric('Maximum',f"{output.delivery_minutes.max():.2f} min")
                if (output.delivery_minutes < 0).any():
                    st.warning('Some estimates are negative; review these before use.')
                st.plotly_chart(px.histogram(output,x='delivery_minutes',nbins=30,title='Predicted delivery times'),use_container_width=True)
                st.dataframe(output,use_container_width=True)
                st.download_button('Download predictions',output.to_csv(index=False),'predictions.csv','text/csv')
        except Exception as exc:
            st.error(f'Unable to process CSV: {exc}')

elif page == 'Model Analytics':
    st.header('Model performance comparison')
    # Values reported in the project notebook, rounded for presentation.
    results = pd.DataFrame([
        ['Tuned CatBoost',3.0899,43.7471,6.6142,0.6110,59.5069],
        ['CatBoost',3.0965,43.8422,6.6213,0.6101,59.4204],
        ['Weighted Ensemble',3.1141,43.9713,6.6311,0.6090,59.19],
        ['Tuned XGBoost',3.3667,46.1159,6.7909,0.5899,55.8807],
        ['XGBoost',3.4284,47.8332,6.9162,0.5746,55.0712],
        ['Tuned Random Forest',3.5942,48.8850,6.9918,0.5653,52.8989],
        ['Random Forest',3.7403,50.6335,7.1157,0.5497,50.9837],
        ['Baseline',7.6308,112.6181,10.6122,-0.0015,0.0]],columns=['Model','MAE','MSE','RMSE','R2','Improvement (%)'])
    metric = st.selectbox('Evaluation metric',['MAE','RMSE','MSE','R2','Improvement (%)'])
    ascending = metric in ['MAE','RMSE','MSE']
    ranked = results.sort_values(metric,ascending=ascending)
    fig = px.bar(ranked,x=metric,y='Model',orientation='h',color='Model',text_auto='.3f')
    fig.update_layout(showlegend=False,yaxis={'autorange':'reversed'})
    if metric == 'MAE':
        fig.add_vline(x=7.6308*0.7,line_dash='dash',annotation_text='30% reduction target')
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(results,use_container_width=True,hide_index=True)
    st.download_button('Download comparison',results.to_csv(index=False),'model_comparison.csv','text/csv')
    st.caption('Historical random-validation results from the notebook; not independent test metrics.')

elif page == 'Feature Importance':
    st.header('What influences predictions?')
    importance = pd.DataFrame({'Feature':model.feature_names_,'Importance':model.get_feature_importance()}).sort_values('Importance',ascending=False)
    fig = px.bar(importance,x='Importance',y='Feature',orientation='h',title='CatBoost feature importance')
    fig.update_layout(yaxis={'autorange':'reversed'})
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(importance,hide_index=True,use_container_width=True)
    st.caption('Model-derived importance is not a causal effect or an explanation of one individual prediction.')

else:
    st.header('About this project')
    st.markdown('''**Objective:** Reduce mean absolute delivery-time prediction error by at least 30% compared with the mean baseline.

**Dataset:** 8,000 labelled orders and 2,000 unlabelled test orders.

**Methodology:** EDA, time-based feature engineering, courier experience log transformation, categorical handling, regression models, GridSearchCV and weighted ensemble comparison.

**Selected model:** CatBoost with 800 iterations, depth 4, learning rate 0.05, L2 leaf regularization 3 and MAE loss.

**Limitations:** The reported metrics come from a repeatedly used random validation split. Chronological and independent validation remain unverified. The model may underestimate unusually long delays. Predictions are estimates, not guaranteed arrival times.''')
