import os
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="4")
from pathlib import Path
import baseline as b
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

root=Path(__file__).resolve().parent
data=Path(os.environ.get("BIKES",(root/"data" if (root/"data").exists() else root.parent/"data")))
train,test,sample=[pd.read_csv(data/f"{file}.csv") for file in ("train","test","sample_submission")]
x,target,xt=b.make_features(train,test)
weather=pd.concat([x,xt]).sort_index()
y=pd.Series(target,index=x.index).reindex(weather.index).to_numpy()
day,hour=[weather.index.get_level_values(i).to_numpy() for i in [0,1]]
opened=weather.open.to_numpy()
known=np.isfinite(y)
days=np.unique(day[known])

def folds(seed=927):
    for i,(tr,va) in enumerate(KFold(n_splits=6,shuffle=True,random_state=seed).split(days)):
        yield i, np.isin(day,days[tr]), np.isin(day,days[va])
    yield 6,known,~known

def save(name,pred):
    pred=np.where(opened,np.maximum(0,pred),0)
    if not np.isfinite(pred).all(): raise ValueError(name)
    np.save(root/(name+'.npy'),pred)
    print(name, np.round(np.abs(pred[known]-y[known]).mean(),4),flush=True)

def submit(name,pred):
    q=sample.copy()
    v=pd.Series(pred,index=weather.index).loc[xt.index]
    q[b.TARGET]=q.id.map(pd.Series(v.to_numpy(),index=test.id))
    assert len(q)==len(test) and q.id.is_unique and np.isfinite(q[b.TARGET]).all() and (q[b.TARGET]>=0).all()
    q.to_csv(root/(name+'.csv'),index=False)
    return q

if __name__=="__main__":
    preds=np.zeros((2,len(day)))
    for i,tr,va in folds():
        res=b.forecast_models(weather.loc[tr],y[tr],weather.loc[va],names=['cat_deep','cat_weather'])
        preds[:,va]=list(res.values())
        print(i, np.abs(preds.mean(0)[va]-y[va]).mean(),flush=True)
    for k,a in zip(res,preds):save(k,a)
    save("baseline",preds.mean(0))
    old=pd.read_csv(data.parent/"leaderboard"/"submission_weather_ensemble.csv")
    copy=submit('baseline',preds.mean(0))
    print('max difference',np.abs(old.set_index('id')-copy.set_index('id')).max())
