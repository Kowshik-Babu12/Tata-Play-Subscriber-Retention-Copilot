import pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
ROOT=Path(__file__).resolve().parents[1]
def run():
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv')
    r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce')
    agg=r.assign(success=(r.status=='success').astype(int),failed=(r.status=='failed').astype(int)).groupby('subscriber_id').agg(successful_recharges=('success','sum'),failed_recharges=('failed','sum'),last_recharge=('recharge_date','max')).reset_index()
    df=s.merge(agg,on='subscriber_id',how='left'); df[['successful_recharges','failed_recharges']]=df[['successful_recharges','failed_recharges']].fillna(0); df['recency_days']=(pd.Timestamp('2026-03-31')-df.last_recharge).dt.days.fillna(999)
    df['churned']=df.churned.astype(int); features=['city','plan_id','tenure_months','age','payment_mode','auto_renew','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','closure_request_logged','successful_recharges','failed_recharges','recency_days']
    X=df[features]; y=df.churned; cat=X.select_dtypes(include='object').columns.tolist(); num=[c for c in X.columns if c not in cat]
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={'majority':DummyClassifier(strategy='most_frequent'),'logistic':LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42),'decision_tree':DecisionTreeClassifier(max_depth=6,min_samples_leaf=10,class_weight='balanced',random_state=42),'random_forest':RandomForestClassifier(n_estimators=120,min_samples_leaf=4,class_weight='balanced',random_state=42,n_jobs=1)}
    rows=[]; fitted={}
    for name,model in models.items():
        pipe=Pipeline([('prep',prep),('model',model)]); pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); fitted[name]=pipe
        rows.append({'model':name,'accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0)})
    # Small, reproducible grid search on training data only.
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    grid=GridSearchCV(Pipeline([('prep',prep),('model',RandomForestClassifier(class_weight='balanced',random_state=42,n_jobs=-1))]),{'model__n_estimators':[80,120],'model__max_depth':[5,8],'model__min_samples_leaf':[3,5]},scoring='f1',cv=cv,n_jobs=1)
    grid.fit(Xtr,ytr); best=grid.best_estimator_; pred=best.predict(Xte)
    rows.append({'model':'tuned_random_forest','accuracy':accuracy_score(yte,pred),'precision':precision_score(yte,pred,zero_division=0),'recall':recall_score(yte,pred,zero_division=0),'f1':f1_score(yte,pred,zero_division=0)})
    out=ROOT/'outputs'; out.mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(out/'model_scores.csv',index=False)
    joblib.dump(best,out/'churn_model.joblib')
    prob=best.predict_proba(Xte)[:,1]; scores=pd.DataFrame({'subscriber_id':df.loc[Xte.index,'subscriber_id'].values,'churn_probability':prob,'churned':yte.values}); scores.to_csv(out/'test_scores.csv',index=False)
    print('Part B complete. Best CV params:',grid.best_params_)
if __name__=='__main__': run()
