from students import *

def blend(*pairs):
    a={}
    for weight,name in pairs:
        for key,val in ({name:1} if isinstance(name,str) else name).items():
            a[key]=a.get(key,0.)+weight*val
    assert abs(sum(a.values())-1)<1e-8
    return a

slim=blend((.55,'log_brier'),(.30,'log_logit'),(.15,'prior_brier'))
committee={f'mlp{i}':.2 for i in [42,137,263,309,672]}
options={
    'submission_mlp':({'mlp42':1.},.425),
    'student_focus':(blend((.45,'mlp42'),(.55,slim)),.44),
    'student_brier':({'log_brier':1.},.44),
    'student_fusion':(blend((.5,slim),(.5,'mlp42')),.44),
    'student_recall':(blend((.62,'mlp42'),(.23,committee),(.15,'full')),.40),
    'student_committee':(blend((.40,committee),(.30,'full'),(.30,slim)),.46),
    'student_tanh':({'mlp42':1.},.46),
    'student_balanced':(blend((.3,'mlp42'),(.7,slim)),.425),
    'student_blend':(blend((.50,'mlp42'),(.50,slim)),.425),
}

def infer(bundle,x):
    prob=sum(weight*predict(model,x) for weight,model in bundle['members'])
    return prob,(prob>=bundle['threshold']).astype(int)

def write(name,refit=False):
    weights,t=options[name]
    fitted=[(weight,fit_one(key,X,y) if refit else joblib.load(root/(key+'.joblib'))) for key,weight in weights.items()]
    model={'members':fitted,'threshold':t,'features':list(X),'weights':weights}
    joblib.dump(model,root/(name+'.joblib'),compress=3)
    prob,preds=infer(joblib.load(root/(name+'.joblib')),T)
    q=sample.copy()
    q['dropout']=q.id.map(pd.Series(preds,index=test.id))
    assert q.id.is_unique and q.dropout.isin([0,1]).all() and len(q)==len(T)
    q.to_csv(root/(name+'.csv'),index=False)
    return q

if __name__=='__main__':
    A=pd.read_csv(root/'student_oof.csv')
    B=pd.read_csv(root/'student_pred.csv')
    Q={}
    for name,(weights,t) in options.items():
        q=write(name)
        p=sum(weight*A[key] for key,weight in weights.items())
        phat=sum(weight*B[key] for key,weight in weights.items())
        assert np.array_equal(q.set_index('id').loc[test.id].dropout.values,(phat>=t).astype(int))
        Q[name]=q.dropout
        print(name,t,metrics(p,t),int(q.dropout.sum()))
    print(pd.DataFrame({key:[int((v!=w).sum()) for w in Q.values()] for key,v in Q.items()},index=Q.keys()).to_string())
