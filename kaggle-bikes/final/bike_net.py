from calendar_data import *
from scipy.special import expit
from threadpoolctl import threadpool_limits
import joblib,sys,time

w=weather
h=hour
off=w.off.to_numpy()
prev=np.roll(off,24)
post=np.roll(off,-24)
r=w.rain.to_numpy()
t=w.temp.to_numpy()
sun=w.solar.to_numpy()
hum=w.humidity.to_numpy()
def lag(v,k):
    return v[np.clip(np.arange(len(v))-k,0,len(v)-1)]

def build(mode=0):
    a=h/24*2*np.pi
    phase=day/365*2*np.pi
    daylight=np.maximum(0,np.cos((h-12.8)*np.pi/12)-.26*np.cos(phase-.4))
    data=[np.sin(a),np.cos(a),np.sin(a*2)*.5,np.cos(a*2)*.5,(h-12)/15,
        np.sin(phase),np.cos(phase),(day-180)/110,
        off*1.35, (w.dow==5)*.8, (w.dow==6)*.8,
        (prev & (h<=7))*.95, (post & (h>=16))*.95, (w.dow==4)*.5, w.holiday*.45,
        (w.holiday & prev & post)*.7,(w.holiday & (prev|post))*.55,
        w.morning_commute*1.2,w.evening_commute,(~off&(h==8))*.6,(~off&(h==18))*.6,
        (t-13)/14,np.maximum(t-25,0)/7,np.maximum(5-t,0)/12,
        (w.temp_day_mean-13)/17,(w.temp_day_max-18)/20,
        (hum-60)/31,(w.visibility-12000)/14000,
        (w.wind-1.6)/3.7,(w.wind.rolling(4,center=True,min_periods=1).mean()-1.6)/3.5,
        (w.humidity_day_mean-60)/32,sun/2,daylight,(sun-3.1*daylight)/2.0,
        w.solar_day_mean-.55, w.snow**.5*.85, (w.snow>0)*.55,
        np.log1p(5*r)*.75,(r>0)*1.6,(lag(r,1)>0)*1.25, np.log1p(lag(r,1)*5)*.58,
        (lag(r,-1)>0)*1.2,np.log1p(lag(r,-1)*5)*.54,
        (lag(r,2)>0)*.85,(lag(r,-2)>0)*.65,
        np.log1p(w.rain_previous_4)*.36,np.log1p(w.rain_next_4)*.35,
        np.log1p(w.rain_previous_8)*.21,np.log1p(w.rain_next_8)*.23]
    if mode!=1:
        data.extend([(hum-lag(hum,2))/28,(lag(hum,-2)-hum)/28,
                     (t-lag(t,2))/6, (lag(t,-2)-t)/6,
                     (lag(sun,1)+lag(sun,-1))/5, (lag(w.visibility.to_numpy(),1)-12000)/17000,
                     (t-lag(t,24))/10,(t-lag(t,72))/13, (w.solar_day_max-1.5)/2,
                     (hum-lag(hum,24))/48,(w.humidity_day_max-80)/32,
                     np.log1p(w.rain_morning)*.4,np.log1p(w.rain_evening)*.4,
                     (w.solar_morning-.55)*.5,(w.solar_evening-.55)*.5])
    data.extend((np.eye(24)[h]*.62).T)
    centers=np.arange(1,370,15)
    data.extend((np.exp(-.5*((day[:,None]-centers)/12)**2)*.76).T)
    return np.column_stack(data).astype('float32')

def refprofile(tr,offset):
    group=w.work_hour.to_numpy()
    mask=tr&opened&(r==0)&(w.rain_previous_4.to_numpy()==0)&(w.rain_next_2.to_numpy()==0)
    curve=np.array([np.median(y[mask&(group==i)]) for i in range(48)])
    return np.log(curve[group]+offset)

def forward(params,x):
    w1,b1,w2,b2,w3,b3=params
    z1=x@w1+b1
    s1=expit(z1)
    h1=z1*s1
    z2=h1@w2+b2
    s2=expit(z2)
    h2=z2*s2
    pred=h2@w3+b3
    return pred,h1,s1,h2,s2

def net(x,target,mask,weights,seed,steps=80,batch=192,delta=.14,hidden=(64,32)):
    rng=np.random.default_rng(seed)
    sizes=(x.shape[1],*hidden,1)
    params=[]
    for ni,no in zip(sizes,sizes[1:]):
        params.extend([(rng.normal(size=(ni,no))*(1.55/np.sqrt(ni))).astype('float32'),np.zeros((1,no),'float32')])
    m=[np.zeros_like(p) for p in params]
    v=[np.zeros_like(p) for p in params]
    count=0
    xx=x[mask]
    yy=target[mask,None].astype('float32')
    ww=weights[mask,None].astype('float32')
    for epoch in range(steps):
        order=rng.permutation(len(xx))
        lr=.004*(.06+.94*(1+np.cos(np.pi*epoch/steps))/2)
        for start in range(0,len(order),batch):
            ii=order[start:start+batch]
            z=xx[ii]
            p,h1,s1,h2,s2=forward(params,z)
            e=p-yy[ii]
            d3=e/np.sqrt(1+(e/delta)**2)*ww[ii]/batch
            d2=(d3@params[4].T)*(s2+h2*(1-s2))
            d1=(d2@params[2].T)*(s1+h1*(1-s1))
            grads=(z.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@d3,d3.sum(0))
            count+=1
            rate=lr*np.sqrt(1-.99**count)/(1-.9**count)
            for param,j,k,g in zip(params,m,v,grads):
                j*=.9
                j+=.1*g
                k*=.99
                k+=.01*g*g
                param*=1-lr*.015
                param-=rate*j/(np.sqrt(k)+1e-8)
    return params

def fit_net(tr,mode,seed):
    offset=[15,10,35,20][mode]
    base=refprofile(tr,offset)
    inputs=build(mode)
    target=np.log(y+offset)-base
    weights=(np.clip(y,50,2200)/600)**[.32,.15,.55,.3][mode]
    params=net(inputs,target,tr&opened,weights,seed,steps=[65,90,90,125][mode],delta=[.12,.09,.18,.07][mode])
    return dict(params=params,base=base,mode=mode,offset=offset)

def predict_net(bundle):
    p=forward(bundle['params'],build(bundle['mode']))[0][:,0]
    return np.where(opened,np.maximum(0,np.exp(p+bundle['base'])-bundle['offset']),0)

def experiment(mode,n):
    preds=np.zeros((n,len(day)))
    start=time.time()
    models=[]
    for i,tr,va in folds():
        for j in range(n):
            model=fit_net(tr,mode,139+mode*400+j*47)
            preds[j,va]=predict_net(model)[va]
            if i==6:models.append(model)
        print(i,round(time.time()-start,1),np.abs(preds.mean(0)[va]-y[va]).mean(),flush=True)
    save('nn'+str(mode),preds.mean(0))
    joblib.dump(models,root/f'nn{mode}.joblib',compress=3)

if __name__=='__main__':
    with threadpool_limits(1):
        for mode in sys.argv[1]:experiment(int(mode),int(sys.argv[2]))
