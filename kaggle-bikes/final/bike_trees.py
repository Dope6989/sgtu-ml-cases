from calendar_data import *
import joblib
from threadpoolctl import threadpool_limits

def fit_trees():
    models={}
    res=b.forecast_models(weather.loc[known],y[known],weather.loc[~known],names=['cat_deep','cat_weather'],fitted_models=models)
    for k,value in res.items():
        file=root/(k+'.npy')
        if file.is_file():
            print(k,np.max(abs(np.load(file)[~known]-value)))
    return models

def predict_tree(name,model):
    a=weather.loc[known]
    query=weather.loc[~known]
    all_x=query.join(b.analog_features(a,y[known],query)).reset_index()
    pred=model.predict(all_x[model.feature_names_],thread_count=1)
    if name=='cat_weather':pred=(np.exp(pred)-1)*b.OFFSET
    return np.where(opened[~known],np.maximum(0,pred),0.)

if __name__=='__main__':
    with threadpool_limits(1):
        for key,model in fit_trees().items():
            joblib.dump(model,root/(key+'.joblib'),compress=3)
