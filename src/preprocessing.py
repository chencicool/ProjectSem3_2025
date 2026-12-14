"""Prepare causal features and chronological forecast windows."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES = [ROOT / name for name in ('data','figures','results')]
for directory in (DATA, FIG, RES):
    directory.mkdir(exist_ok=True)
N, A, B, HISTORY, H = 672, 470, 571, 48, 24
COLS = ['temperature_c', 'soil_moisture']


def prepare():
    df = pd.read_csv(DATA/'simulated_data.csv', parse_dates=['timestamp'])
    assert len(df) == N and df.timestamp.notna().all()
    assert df.timestamp.diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all()
    assert np.isfinite(df[COLS].values).all() and df.soil_moisture.between(0,100).all()
    smooth = df[COLS].rolling(3, min_periods=1).mean()
    df[['temp_ma','soil_ma']] = smooth
    # Known index bounds prevent the dry test tail collapsing to zero.
    scaler = MinMaxScaler(clip=True).fit(smooth.iloc[:A,[0]])
    df["temp_01"] = scaler.transform(smooth.iloc[:,[0]]).ravel()
    df["soil_01"] = smooth.soil_moisture / 100
    df['split'] = np.repeat(['train','validation','test'],[A,B-A,N-B])
    df.to_csv(DATA/'processed_data.csv',index=False,float_format='%.8f')
    return df


def windows(df):
    # Relative moisture preserves changes outside the training range.
    # Features: scaled temperature and moisture deviation in a fixed 0-1 encoding.
    groups = []
    temp, soil = df.temp_01.to_numpy(), df.soil_ma.to_numpy()
    raw = df.soil_moisture.to_numpy()
    for start, end in [(HISTORY,A),(A,B),(B,N)]:
        origins = np.arange(start,end-H+1)
        hist = origins[:,None]+np.arange(-HISTORY,0)
        future = origins[:,None]+np.arange(H)
        base = soil[origins-1,None]
        X = np.stack([temp[hist],0.5+(soil[hist]-base)/200],axis=2)
        y = raw[future]-base
        assert X.min() >= 0 and X.max() <= 1 and future.max()<end
        groups.append((X,y,base,origins))
    return groups


if __name__ == '__main__':
    print('Windows:',[len(g[0]) for g in windows(prepare())])
