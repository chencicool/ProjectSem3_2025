"""Run from PyCharm or with python main.py."""
import os
import sys
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from generate_data import main as generate
from preprocessing import prepare, windows, RES
from analysis import describe
from linear_regression import forecast
from lstm_model import train, predict
from evaluation import evaluate
import numpy as np


if __name__ == '__main__':
    generate()
    df = prepare()
    describe(df)
    (X,y,_,_), (xv,yv,_,_), (xt,yt,base,origins) = windows(df)
    print('Train, validation and test windows:',len(X),len(xv),len(xt))
    lr = forecast(X,y,xt)
    params,history,best = train(X,y,xv,yv)
    print('Selected epoch:',best)
    np.savez(RES/'lstm_weights.npz',*params)
    evaluate(df,origins,yt+base,{'Linear regression':base+lr,'LSTM':base+predict(params,xt),
                                 'Persistence':np.broadcast_to(base,yt.shape)},history,best)
