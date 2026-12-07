import pandas as pd, numpy as np, joblib
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parents[1]
def run():
 s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); scores=pd.read_csv(ROOT/'outputs/test_scores.csv')
 cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; X=s[cols].fillna(s[cols].median()); z=StandardScaler().fit_transform(X)
 inertia=[]
 for k in range(2,9):
  km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(z); inertia.append({'k':k,'inertia':km.inertia_,'silhouette':np.nan})
 pd.DataFrame(inertia).to_csv(ROOT/'outputs/cluster_diagnostics.csv',index=False)
 # K=4 is the brief's recommended interpretable segmentation.
 km=KMeans(n_clusters=4,random_state=42,n_init=20).fit(z); s['segment_id']=km.labels_
 profile=s.groupby('segment_id').agg(subscribers=('subscriber_id','count'),tenure_months=('tenure_months','mean'),hours_watched_per_week=('hours_watched_per_week','mean'),monthly_recharge_inr=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
 names={int(x.segment_id):('At-Risk' if x.churn_rate==profile.churn_rate.max() else 'Premium' if x.monthly_recharge_inr==profile.monthly_recharge_inr.max() else 'Engaged' if x.hours_watched_per_week==profile.hours_watched_per_week.max() else 'New/Value') for _,x in profile.iterrows()}
 s['segment_name']=s.segment_id.map(names); s.to_csv(ROOT/'outputs/segments.csv',index=False); profile['segment_name']=profile.segment_id.map(names); profile.to_csv(ROOT/'outputs/segment_profile.csv',index=False)
 # Revenue-at-risk list: model score multiplied by next cycle revenue estimate.
 rrrisk=pd.read_csv(ROOT/'data/clean/recharges.csv'); rrrisk['failed']=(rrrisk.status=='failed').astype(int); rrrisk['success']=(rrrisk.status=='success').astype(int); riskagg=rrrisk.groupby('subscriber_id').agg(successful_recharges=('success','sum'),failed_recharges=('failed','sum')).reset_index(); merged=s.merge(riskagg,on='subscriber_id',how='left').merge(scores[['subscriber_id','churn_probability']],on='subscriber_id',how='left'); merged['failed_recharges']=merged['failed_recharges'].fillna(0); merged['successful_recharges']=merged['successful_recharges'].fillna(0); merged['churn_probability']=merged.churn_probability.fillna(merged.churned.astype(float)); merged['predicted_next_recharge_inr']=pd.to_numeric(merged.next_cycle_recharge_inr,errors='coerce').fillna(merged.monthly_recharge_inr); merged['revenue_at_risk_inr']=merged.churn_probability*merged.predicted_next_recharge_inr
 priority=merged.sort_values('revenue_at_risk_inr',ascending=False).head(480).copy(); priority['risk_band']=np.where(priority.churn_probability>=.65,'High',np.where(priority.churn_probability>=.35,'Medium','Low')); priority.to_csv(ROOT/'outputs/retention_priority.csv',index=False)
 # Regularised spend model: use features available at scoring time.
 feats=['tenure_months','hours_watched_per_week','age','support_calls_90d','successful_recharges','failed_recharges']; rr=pd.read_csv(ROOT/'data/clean/recharges.csv'); rr['success']=(rr.status=='success').astype(int); rr['failed']=(rr.status=='failed').astype(int); ag=rr.groupby('subscriber_id').agg(successful_recharges=('success','sum'),failed_recharges=('failed','sum')).reset_index(); s2=s.merge(ag,on='subscriber_id',how='left'); XX=s2[feats].fillna(s2[feats].median()); yy=pd.to_numeric(s2.monthly_recharge_inr,errors='coerce').fillna(s2.monthly_recharge_inr.median()); a,b,c,d=train_test_split(XX,yy,test_size=.2,random_state=42)
 results=[]
 for name,model in [('linear',LinearRegression()),('ridge',Ridge(alpha=1.0)),('lasso',Lasso(alpha=.1))]:
  pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),model); pipe.fit(a,c); pr=pipe.predict(b); results.append({'model':name,'mae':mean_absolute_error(d,pr),'rmse':mean_squared_error(d,pr)**.5,'r2':r2_score(d,pr)})
 pd.DataFrame(results).to_csv(ROOT/'outputs/spend_model_scores.csv',index=False)
 print('Part C complete. Segments:',profile[['segment_name','subscribers']].to_dict('records'))
if __name__=='__main__': run()
