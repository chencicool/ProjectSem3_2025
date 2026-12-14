import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from preprocessing import RES,H
from analysis import plt,save


def evaluate(df,origins,actual,models,history,best):
    loss = pd.DataFrame(history,columns=['epoch','train_mse','validation_mse'])
    loss.to_csv(RES/'loss.csv',index=False)
    fig,ax = plt.subplots(figsize=(9,4))
    ax.plot(loss.epoch,loss.train_mse,label='Training')
    ax.plot(loss.epoch,loss.validation_mse,label='Validation')
    ax.axvline(best,ls='--',color='#c45429',label=f'Selected epoch {best}')
    ax.set(title='LSTM training on simulated data',xlabel='Epoch',ylabel='Mean squared error')
    ax.legend()
    save(fig,'04_training')
    rows = []
    t = np.arange(1,H+1)/2
    output = dict(origin=np.repeat(df.timestamp.values[origins-1],H),hours_ahead=np.tile(t,len(origins)),
                  target_time=df.timestamp.values[(origins[:,None]+np.arange(H)).ravel()],reference=actual.ravel())
    fig,ax = plt.subplots(figsize=(9,4.5))
    ax.plot(t,actual[0],'.-',label='Simulated reference')
    for name,pred in models.items():
        output[name] = pred.ravel()
        for group,sl in [('all',slice(None)),('12h',slice(-1,None))]:
            a,r = actual[:,sl].ravel(),pred[:,sl].ravel()
            rows.append([name,group,len(a),np.abs(a-r).mean(),np.sqrt(np.mean((a-r)**2)),r2_score(a,r)])
        ax.plot(t,pred[0],label=name,ls='--' if name=='Persistence' else '-')
    ax.set(title='First test forecast  /  simulated data',xlabel='Hours ahead',ylabel='Soil moisture index')
    ax.legend(ncol=2)
    save(fig,'05_forecast')
    pd.DataFrame(output).to_csv(RES/'predictions.csv',index=False)
    metrics = pd.DataFrame(rows,columns=['model','horizon','count','MAE','RMSE','R2'])
    metrics.to_csv(RES/'metrics.csv',index=False)
    print(metrics.round(4).to_string(index=False))
    fig,ax = plt.subplots(figsize=(8,4))
    metrics.query("horizon == 'all'").set_index('model')[['MAE','RMSE']].plot.bar(ax=ax,rot=0)
    ax.set(title='Error across all test horizons',ylabel='Index points',xlabel='')
    save(fig,'06_errors')
