import joblib, pandas as pd

def load_model(path='models/solar_rf_model.pkl'):
    return joblib.load(path)

def predict_power(model, sample_dict):
    df = pd.DataFrame([sample_dict])
    return model.predict(df)[0]
