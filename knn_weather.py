
import joblib
import pandas as pd

def load_model(path="weather_future.pkl"):
    return joblib.load(path)

def predict_weather(data, bundle):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data = data[bundle["features"]]

    predictions = bundle["model"].predict(data)

    return predictions
