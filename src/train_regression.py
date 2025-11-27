from .data_loader import load_solar_data
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib, os

def train():
    df = load_solar_data()
    X = df[['timestamp_hour','tilt_angle_deg','azimuth_deg','irradiance_wm2']]
    y = df['dc_power_w']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    print('MAE:', mean_absolute_error(yte, pred))
    print('R2:', r2_score(yte, pred))
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/solar_rf_model.pkl')
    print('Model saved to models/solar_rf_model.pkl')

if __name__ == '__main__':
    train()
