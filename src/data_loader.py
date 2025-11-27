import pandas as pd
from pathlib import Path
DATA = Path(__file__).resolve().parents[1] / 'data'
def load_solar_data(name='solar_tracker_sample_data.csv'):
    return pd.read_csv(DATA / name)
