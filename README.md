# Food Delivery Time Estimation

## Setup
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python train.py                # trains, compares, saves the model
    streamlit run app.py
    pytest -q

## Deploy (Streamlit Community Cloud)
Push this folder to GitHub, sign in at share.streamlit.io, create an app from the repository and set the main file to app.py.

## Data dictionary (data/06_food_delivery_time.csv, 5,000 synthetic rows)
| Column | Type / unit | Observed values | Used |
|---|---|---|---|
| order_id | integer ID | 1-5000 | No (identifier) |
| preparation_time_min | float, minutes | 5-91.5 | Yes, assumed estimated at order time |
| distance_km | float, km | 0.5-20 | Yes |
| traffic | category | low, medium, high | Yes |
| weather | category | clear, rain, windy | Yes |
| active_orders_nearby | integer, orders | 1-11 | Yes |
| order_hour | integer, hour | 8-23 | Yes |
| delivery_time_min | float, minutes | 8.3-133.1 | Target |
