from typing import Tuple
import pandas as pd
import numpy as np

def load_csv(file_path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(file_path_or_buffer)
    possible_ts = [c for c in df.columns if 'time' in c.lower() or 'date' in c.lower()]
    possible_val = [c for c in df.columns if 'usage' in c.lower() or 'kwh' in c.lower() or 'energy' in c.lower()]
    if not possible_ts:
        raise ValueError("No timestamp column found. Column name should include 'time' or 'date'.")
    if not possible_val:
        raise ValueError("No energy consumption column found. Column name should include 'usage', 'kwh' or 'energy'.")
    ts_col = possible_ts[0]
    val_col = possible_val[0]
    df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce')
    df = df.dropna(subset=[ts_col])
    df = df.sort_values(ts_col).reset_index(drop=True)
    df = df[[ts_col, val_col]].rename(columns={ts_col: 'timestamp', val_col: 'value'})
    mean_diff = df['timestamp'].diff().dropna().dt.total_seconds().mean()
    if mean_diff is not None and mean_diff <= 3600:
        df = df.set_index('timestamp').resample('H').mean().interpolate().rename_axis('timestamp').reset_index()
    else:
        df = df.set_index('timestamp').resample('D').mean().interpolate().rename_axis('timestamp').reset_index()
    return df

def create_sequences(values: np.ndarray, seq_len: int):
    X, y = [], []
    for i in range(len(values) - seq_len):
        X.append(values[i:i+seq_len])
        y.append(values[i+seq_len])
    return np.array(X), np.array(y)
