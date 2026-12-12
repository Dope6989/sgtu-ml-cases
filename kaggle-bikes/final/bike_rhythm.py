from bike_special import *

def rhythm_inputs():
    dow=w.dow.to_numpy()
    holiday=w.holiday.to_numpy()
    start=(h>=4)
    trip_day=day-(~start)
    trip_off=np.where(start,off,prev)
    evening= (h>=17)|(h<4)
    weather_window=pd.Series(t).rolling(10,min_periods=1).mean().to_numpy()
    wind=w.wind.to_numpy()
    mismatch=np.maximum(0,(t-weather_window))/8
    delayed_humidity=pd.Series(hum).rolling(7,min_periods=1).mean().to_numpy()
    dewpoint=w.dew.to_numpy()
    temp_feel=.65*t+.35*dewpoint
    after=(r>0)|(lag(r,1)>0)|(lag(r,-1)>0)
    temp_day=vec((t-weather_window)/11,
             (delayed_humidity-hum)/38,np.maximum(0,temp_feel-23)/9,
             (t-lag(t,48))/16,(hum-lag(hum,24))/62,
             (w.temp_day_mean.to_numpy()-lag(w.temp_day_mean.to_numpy(),120))/17,
             (wind-lag(wind,1))*after/4, (lag(wind,-1)-wind)*after/4,
             np.sqrt(np.clip(1.-w.visibility.to_numpy()/6000,0,1))*after,
             np.maximum(0,hum-88)*after/14,
             (lag(hum,-1)-lag(hum,1))*after/34)
    return vec(special_inputs(0),temp_day*.72,hot(h+24*off)*.52,
               hot(dow)*.30, trip_off*.65, (trip_off & evening)*.6,
               ((post & (h>=18))|(off & (h<4)))*.78,
               (holiday & (prev|post))*.52,((dow==5)&(h>=5)&(h<=9))*.63,
               ((dow==4)&(h>=15))*.48,rbf(trip_day,np.arange(1,370,19),16)*.5)

def fit_rhythm(tr,seed):
    offset=11
    base=refprofile(tr,offset)
    inputs=rhythm_inputs()
    target=np.log(y+offset)-base
    weights=(np.clip(y,50,2200)/600)**.2
    normal=tr&opened&(r==0)&(w.rain_previous_4.to_numpy()==0)&(w.rain_next_2.to_numpy()==0)
    morning=normal&(~off)&(h>=7)&(h<=8)
    anomalies=(y<.56*np.exp(base))&morning&(t>=11)
    unusual=np.bincount(day,weights=anomalies,minlength=366)>=2
    weights[unusual[day]]*=.06
    params=net(inputs,target,tr&opened,weights,seed,steps=68,delta=.083,hidden=(80,36))
    return dict(params=params,base=base,offset=offset)

def predict_rhythm(bundle):
    p=forward(bundle['params'],rhythm_inputs())[0][:,0]
    return np.where(opened,np.maximum(0,np.exp(p+bundle['base'])-bundle['offset']),0)

def run_rhythm():
    start=time.time()
    models=[]
    preds=np.zeros((8,len(day)))
    for i,tr,va in folds():
        for j in range(len(preds)):
            model=fit_rhythm(tr,1033+j*153)
            preds[j,va]=predict_rhythm(model)[va]
            if i==6:models.append(model)
        print(i,round(time.time()-start,1),np.abs(preds.mean(0)[va]-y[va]).mean(),flush=True)
    save('rhythm',preds.mean(0))
    joblib.dump(models,root/'rhythm.joblib',compress=3)

if __name__=='__main__':
    with threadpool_limits(1):run_rhythm()
