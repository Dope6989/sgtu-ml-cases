from bike_gam import *
from bike_trees import predict_tree,fit_trees
from bike_special import predict_special,fit_special
from bike_dynamic import dynamic_design,df_fit,neighbors
from bike_rhythm import predict_rhythm,fit_rhythm

mix=dict(cat_deep=.06,cat_weather=.12,gam2=.15,gam3=.26,nn0=.08,nn1=.20,nn3=.13)
work=dict(cat_deep=.10,cat_weather=.11,gam2=.16,gam3=.14,nn0=.14,nn1=.30,nn3=.05)
rest=dict(cat_deep=.01,cat_weather=.06,gam2=.04,gam3=.49,nn0=.02,nn1=.04,nn3=.34)
options={'bike_mix':mix,'bike_week':mix}
options['bike_context']=dict(cat_deep=.07,cat_weather=.10,gam2=.21,gam3=.12,nn0=.04,nn1=.09,nn3=.035,spec0=.335,dynamic0=0.)
options['bike_dual']=dict(cat_deep=.05,cat_weather=.10,gam2=.20,gam3=.09,spec0=.29,spec2=.27,dynamic2=0.)
options['bike_rhythm']=dict(cat_deep=.045,cat_weather=.065,gam2=.185,gam3=.135,nn0=.0,nn1=.03,spec0=.225,spec2=.15,rhythm=.165,dynamic2=0.)
rain_weights=dict(cat_deep=.05,cat_weather=.17,gam2=.19,gam3=.02,nn0=.08,nn1=.0,spec0=.09,spec2=.08,rhythm=.32,dynamic2=0.)

def combine(name,values,weights):
    p=sum(values[k]*b for k,b in weights.items())
    if name=='bike_week':
        business=sum(values[k]*b for k,b in work.items())
        leisure=sum(values[k]*b for k,b in rest.items())
        wet=(w.rain_day_max.to_numpy()>0)
        p=.2*p+.8*np.where(off,leisure,business)
        p*=np.where(wet,1.012,1.004)
    if name=='bike_context':
        p*=values['dynamic0']**np.where(off,.5,1.05)
    if name=='bike_dual':
        p*=values['dynamic2']**np.where(off,.45,1.1)
    if name=='bike_rhythm':
        assert abs(sum(rain_weights.values())-1)<1e-8
        rainy=sum(values[k]*b for k,b in rain_weights.items())
        p=np.where(w.rain_day_max.to_numpy()>0,rainy,p)
        p*=1.003*values['dynamic2']**np.where(off,.45,1.1)
    return np.where(opened,np.maximum(0,p),0.)

def estimate(name,model):
    if name=='rhythm':return np.mean([predict_rhythm(m) for m in model],axis=0)[~known]
    if name.startswith('cat'):return predict_tree(name,model)
    if name.startswith('gam'):return predict_gam(model)[~known]
    if name.startswith('nn'):return np.mean([predict_net(m) for m in model],axis=0)[~known]
    if name.startswith('spec'):return np.mean([predict_special(m) for m in model],axis=0)[~known]
    if name.startswith('dynamic'):
        full=predict_gam(model,dynamic_design(int(name[-1])))
        return neighbors(full,known)[~known]
    raise KeyError(name)

def fit_member(name):
    if name=='rhythm':return [fit_rhythm(known,1033+j*153) for j in range(8)]
    mode=int(name[-1])
    if name.startswith('nn'):return [fit_net(known,mode,139+mode*400+j*47) for j in range(5)]
    if name.startswith('spec'):return [fit_special(known,mode,87+mode*400+j*73) for j in range(6)]
    with threadpool_limits(2):
        if name.startswith('dynamic'):return df_fit(dynamic_design(mode),known,mode)
        if name.startswith('gam'):return robust(design(mode),known,mode)
    raise KeyError(name)

def export(name,refit=False,cache=None):
    weights=options[name]
    assert abs(sum(weights.values())-1)<1e-8
    if cache is None:cache={}
    if refit and any(k.startswith('cat') and k not in cache for k in weights):
        cache.update(fit_trees())
    fitted={k:cache[k] for k in weights if k in cache}
    for k in weights:
        if k not in fitted:
            fitted[k]=fit_member(k) if refit else joblib.load(root/(k+'.joblib'))
    cache.update(fitted)
    joblib.dump({'models':fitted,'weights':weights},root/(name+'.joblib'),compress=3)
    bundle=joblib.load(root/(name+'.joblib'))
    values={}
    for k,beta in bundle['weights'].items():
        v=estimate(k,bundle['models'][k])
        values[k]=np.zeros(len(y))
        if (root/(k+'.npy')).is_file():
            earlier=np.load(root/(k+'.npy'))
            if k.startswith('dynamic'):
                earlier=np.divide(np.load(root/('adj'+k[-1]+'.npy')),earlier,out=np.ones_like(y),where=earlier>0)
                earlier[~opened]=1.
                v[~opened[~known]]=1.
            np.testing.assert_allclose(v,earlier[~known],atol=.001)
            values[k][known]=earlier[known]
        values[k][~known]=v
    q=combine(name,values,weights)
    assert (q[~opened]==0).all()
    if not refit:
        print(name,'OOF',np.mean(abs(q[known]-y[known])),'test',np.mean(q[~known]))
        save(name,q)
    return submit(name,q)

if __name__=='__main__':
    with threadpool_limits(1):
        for name in sys.argv[1:]:export(name)
