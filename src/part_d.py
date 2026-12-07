import sys, json, re, sqlite3
from pathlib import Path
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import mock_llm
POL=ROOT/'data/policies'
class TicketRecord(BaseModel):
    subscriber_id: str|None=None
    category: str=Field(pattern='^(billing|signal|plan_change|cancellation)$')
    urgency: int=Field(ge=1,le=5)
    wants_refund: bool
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: str
    recommended_action: str
    policy_source: str

def call_llm(messages,temperature=0.0,max_tokens=300):
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    for attempt in range(3):
        resp=mock_llm.post(mock_llm.URL,headers={'Authorization':'Bearer offline-demo-key','Content-Type':'application/json'},json=payload,timeout=30)
        if resp.status_code==429: continue
        if resp.status_code!=200: raise RuntimeError(f'LLM request failed: {resp.status_code} {resp.text}')
        return resp.json()['choices'][0]['message']['content']
    raise RuntimeError('Rate limit persisted after retries')

def chunk_text(text,size=400,overlap=60):
    words=text.split(); out=[]; start=0
    while start<len(words):
        end=min(len(words),start+size); out.append(' '.join(words[start:end]));
        if end==len(words): break
        start=end-overlap
    return out

def policy_answer(question):
    chunks=[]
    for path in sorted(POL.glob('*.txt')):
        for i,ch in enumerate(chunk_text(path.read_text(encoding='utf-8'))): chunks.append((path.name,i,ch))
    top=[]
    # Preferred path: local all-MiniLM-L6-v2 embeddings stored in ChromaDB.
    # The lexical fallback keeps the project runnable in restricted/offline environments.
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
        client=chromadb.Client()
        try: client.delete_collection('policy_chunks')
        except Exception: pass
        collection=client.create_collection('policy_chunks',metadata={'hnsw:space':'cosine'})
        model=SentenceTransformer('all-MiniLM-L6-v2')
        docs=[x[2] for x in chunks]; ids=[f'{x[0]}::{x[1]}' for x in chunks]
        metas=[{'source':x[0],'chunk':x[1]} for x in chunks]
        embs=model.encode(docs,normalize_embeddings=True).tolist()
        collection.add(ids=ids,documents=docs,metadatas=metas,embeddings=embs)
        result=collection.query(query_embeddings=model.encode([question],normalize_embeddings=True).tolist(),n_results=min(3,len(docs)))
        for doc,meta,distance in zip(result['documents'][0],result['metadatas'][0],result['distances'][0]):
            top.append((1-float(distance),meta['source'],meta['chunk'],doc))
    except Exception:
        q=set(re.findall(r'[a-z0-9]+',question.lower())); ranked=[]
        for name,i,ch in chunks:
            words=set(re.findall(r'[a-z0-9]+',ch.lower())); ranked.append((len(q&words)/(len(q|words) or 1),name,i,ch))
        top=sorted(ranked,reverse=True)[:3]
    context='\n'.join(f'[{n}] {ch}' for _,n,_,ch in top)
    answer=call_llm([{'role':'system','content':'POLICY ASSISTANT. Answer only from the supplied policy context. If unsupported, say exactly: I don’t have enough information to answer that.'},{'role':'user','content':f'POLICY CONTEXT:\n{context}\nQUESTION: {question}'}])
    return {'question':question,'answer':answer,'sources':';'.join(sorted({x[1] for x in top if x[0]>0})),'top_similarity':max([x[0] for x in top],default=0)}

def run():
 out=ROOT/'outputs'; out.mkdir(exist_ok=True)
 tickets=pd.read_csv(ROOT/'data/raw/tickets.csv').fillna('')
 classified=[]; extracted=[]
 for _,row in tickets.iterrows():
  text=row['text']; label=call_llm([{'role':'system','content':'TICKET CLASSIFIER. Classify ticket as billing, signal, plan_change, or cancellation. Return only label.'},{'role':'user','content':text}])
  classified.append({'ticket_id':row.ticket_id,'true_category':row.true_category,'predicted_category':label.strip()})
  raw=call_llm([{'role':'system','content':'TICKET EXTRACTOR. Return a JSON object with subscriber_id, category, urgency (1-5), wants_refund.'},{'role':'user','content':text}])
  try:
   obj=TicketRecord.model_validate_json(raw); extracted.append({'ticket_id':row.ticket_id,**obj.model_dump(),'status':'validated','attempts':1})
  except (ValidationError,ValueError): extracted.append({'ticket_id':row.ticket_id,'subscriber_id':None,'category':'billing','urgency':1,'wants_refund':False,'status':'manual_review','attempts':1})
 pd.DataFrame(classified).to_csv(out/'ticket_classification.csv',index=False); pd.DataFrame(extracted).to_csv(out/'ticket_extractions.csv',index=False)
 evalq=pd.read_csv(ROOT/'data/raw/policy_eval.csv').fillna(''); results=[policy_answer(q) for q in evalq.question]; pd.DataFrame(results).to_csv(out/'rag_eval.csv',index=False)
 # Retention brief for high-risk rows in the Part C priority queue.
 pri=pd.read_csv(out/'retention_priority.csv').head(15); briefs=[]
 for _,r in pri.iterrows():
  prompt=f"subscriber_id: {r.subscriber_id}\nrisk_band: {r.risk_band}\ntenure_months: {int(r.tenure_months)}\nfailed_recharges_6m: {int(r.failed_recharges)}"
  raw=call_llm([{'role':'system','content':'RETENTION BRIEF. Return JSON with subscriber_id, risk_band, recommended_action, policy_source.'},{'role':'user','content':prompt}])
  try:
   item=RetentionBrief.model_validate_json(raw).model_dump(); item.update({'tenure_months':int(r.tenure_months),'failed_recharges_6m':int(r.failed_recharges),'churn_probability':round(float(r.churn_probability),4),'revenue_at_risk_inr':round(float(r.revenue_at_risk_inr),2)}); briefs.append(item)
  except Exception: continue
 (out/'retention_briefs.json').write_text(json.dumps(briefs,indent=2),encoding='utf-8')
 print('Part D complete:',len(classified),'tickets,',len(briefs),'retention briefs')
if __name__=='__main__': run()
