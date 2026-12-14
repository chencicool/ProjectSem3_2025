"""Run after main.py to check the pipeline and LSTM derivatives."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from preprocessing import *
from lstm_model import initialize,gradients,predict

df = pd.read_csv(DATA/'processed_data.csv',parse_dates=['timestamp'])
assert len(df)==672 and not df.isna().any().any()
assert np.allclose(df.soil_ma,df.soil_moisture.rolling(3,min_periods=1).mean())
parts = windows(df)
for group,(lo,hi) in zip(parts,[(48,470),(470,571),(571,672)]):
    assert group[3][0]==lo and group[3][-1]+24==hi
pred = pd.read_csv(RES/'predictions.csv',parse_dates=['target_time','origin'])
assert (pred.target_time-pred.origin==pd.to_timedelta(pred.hours_ahead,unit='h')).all()
assert np.allclose(pred.reference,df.set_index('timestamp').soil_moisture.loc[pred.target_time])
assert len(pred)==1872 and pred.target_time.min()==df.timestamp.iloc[B]
rng = np.random.default_rng(8)
X,y = rng.random((3,5,2)),rng.normal(size=(3,24))
p = initialize(m=3)
for a,g in zip(p,gradients(p,X,y)):
    for k in np.ndindex(a.shape):
        old = a[k]
        a[k] = old+1e-5
        plus = np.mean((predict(p,X)-y)**2)
        a[k] = old-1e-5
        minus = np.mean((predict(p,X)-y)**2)
        a[k] = old
        assert np.isclose(g[k],(plus-minus)/2e-5,atol=1e-7)
print('PASS: rolling mean, splits, timestamps, test targets and LSTM gradient check')
