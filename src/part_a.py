import os, sqlite3, pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run():
    raw=ROOT/'data/raw'; clean=ROOT/'data/clean'; clean.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(raw/'subscribers.csv',dtype={'subscriber_id':str}); r=pd.read_csv(raw/'recharges.csv',dtype={'subscriber_id':str}); p=pd.read_csv(raw/'plans.csv')
    audit=[]
    for name,df in [('subscribers',s),('recharges',r)]:
        for c in df.columns:
            audit.append({'file':name,'column':c,'dtype':str(df[c].dtype),'missing_pct':round(df[c].isna().mean()*100,3),'distinct':df[c].nunique(dropna=True)})
    pd.DataFrame(audit).to_csv(ROOT/'outputs/data_audit.csv',index=False)
    s=s.drop_duplicates('subscriber_id',keep='first').copy()
    s['city']=s.city.replace({'Bengaluru':'Bengaluru','Bangalore':'Bengaluru','Bombay':'Mumbai','Madras':'Chennai','Hyd':'Hyderabad','New Delhi':'Delhi'})
    s['age']=pd.to_numeric(s.age,errors='coerce').clip(18,100)
    s['tenure_months']=pd.to_numeric(s.tenure_months,errors='coerce').clip(lower=0)
    s['monthly_recharge_inr']=pd.to_numeric(s.monthly_recharge_inr,errors='coerce')
    # Keep missingness visible; do not fabricate customer facts.
    r=r.drop_duplicates('recharge_id',keep='first').copy(); r['status']=r.status.astype(str).str.strip().str.lower()
    r=r[r.subscriber_id.isin(set(s.subscriber_id))].copy()
    r['amount_inr']=pd.to_numeric(r.amount_inr.astype(str).str.replace(r'[^0-9.]','',regex=True),errors='coerce')
    s.to_csv(clean/'subscribers.csv',index=False); r.to_csv(clean/'recharges.csv',index=False); p.to_csv(clean/'plans.csv',index=False)
    db=ROOT/'data/tataplay.db'
    if db.exists(): db.unlink()
    with sqlite3.connect(db) as con:
        s.to_sql('subscribers',con,index=False); r.to_sql('recharges',con,index=False); p.to_sql('plans',con,index=False)
    print('Part A complete:',len(s),'subscribers,',len(r),'recharges')
if __name__=='__main__': run()
