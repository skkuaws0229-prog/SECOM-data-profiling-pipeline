from __future__ import annotations
import json, math, os, re, sys, time
from pathlib import Path
import numpy as np

HOST=Path(__file__).resolve().parents[1]
KDIC=Path(os.environ.get('KDIC_LATEST_MAIN','/tmp/kdic-latest-main')).resolve()
OUT=HOST/'kdic_eval_results'
FEATURE_NAMES=['top1','top3_mean','top5_mean','top1_top2_gap','nn_score','sem_top1','sem_max5','sem_mean3','set_sem','token_cov_top5','numeric_cov_top5','clause_min_cov_top5']
MEAN=[0.5929404860851953,0.5603286418073499,0.5417412708686886,0.0374609468996486,0.6381332475432702,0.5053732898831368,0.5254139792919159,0.47957425142327936,0.5372336065769195,0.15583008658008654,0.92,0.08411147186147186]
SCALE=[0.13918049320901485,0.13453780848508254,0.13148381972664763,0.03733117889731246,0.09362043610347842,0.09607238365647425,0.08009897286020991,0.07830845410011632,0.07760462389578164,0.1683036063302928,0.2712931993250109,0.14793612977229814]
COEF=[0.19973894815611082,0.06556704108012285,-0.010685996855482029,0.20097529189993668,0.9665923028836657,0.7717033633498186,-0.1757308771481712,-0.6728636334685679,0.763229028478658,-0.8499463457680159,0.7465140815358013,1.8716000380368671]
INTERCEPT=0.03619162569027228; TH=0.60
STOP={'알려줘','알려주세요','궁금해','궁금합니다','뭐야','무엇','어떻게','되나요','인가요','있나요','관련','경우','대한','대해','그리고','또는','및'}

def jl(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def norm(s): return re.sub(r'\s+','',str(s or '').lower())
def toks(s): return {t for t in re.findall(r'[가-힣A-Za-z0-9]+',str(s).lower()) if len(t)>1 and t not in STOP}
def cov(q,e):
 q=toks(q); return 1.0 if not q else len(q&toks(e))/len(q)
def numcov(q,e):
 q=set(re.findall(r'\d+(?:[.,]\d+)?',q)); e=set(re.findall(r'\d+(?:[.,]\d+)?',e)); return 1.0 if not q else len(q&e)/len(q)
def clausecov(q,e):
 ps=[p.strip() for p in re.split(r'(?:그리고|또는|및|,|/|와|과|랑|이랑)',q) if p.strip()] or [q]; return min(cov(p,e) for p in ps)
def prob(f):
 z=INTERCEPT
 for n,m,s,w in zip(FEATURE_NAMES,MEAN,SCALE,COEF): z += ((float(f[n])-m)/(s or 1))*w
 return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
def metrics(y,p):
 tp=sum(a==1 and b==1 for a,b in zip(y,p)); fp=sum(a==0 and b==1 for a,b in zip(y,p)); fn=sum(a==1 and b==0 for a,b in zip(y,p)); tn=sum(a==0 and b==0 for a,b in zip(y,p)); d=lambda a,b:a/b if b else 0.; f=lambda p,r:2*p*r/(p+r) if p+r else 0.; sp,sr=d(tp,tp+fp),d(tp,tp+fn); np_,nr=d(tn,tn+fn),d(tn,tn+fp); return {'n':len(y),'confusion':{'tp_source':tp,'fp_false_source':fp,'fn_false_no_source':fn,'tn_no_source':tn},'accuracy':d(tp+tn,len(y)),'macro_f1':(f(sp,sr)+f(np_,nr))/2,'source_recall':sr,'no_source_recall':nr,'false_source_rate':d(fp,fp+tn),'false_no_source_rate':d(fn,fn+tp)}

def main():
 t0=time.time(); OUT.mkdir(exist_ok=True)
 sys.path[:0]=[str(KDIC/'src'),str(KDIC/'src'/'crawler')]
 os.chdir(KDIC)
 from chunking import build_units, load_records
 from retrieval import DenseRetriever
 from query_classifier import QuestionTypeClassifier
 uids,texts,u2p=build_units('all'); dense=DenseRetriever(uids,texts); textmap=dict(zip(uids,texts))
 hard=jl(KDIC/'data/testset/testset_balanced_hard_71.jsonl'); corpus=jl(KDIC/'data/corpus.jsonl')
 corpus_text='\n'.join(str(r.get('text') or r.get('content') or r.get('body') or '') for r in corpus)
 if '99번째 백분위' in corpus_text or re.search(r'\bP99\b',corpus_text,re.I): raise RuntimeError('synthetic P99 fact unexpectedly exists in corpus')
 meta={r.get('page_id'):{'title':r.get('page_title') or r.get('title') or r.get('page_id'),'bf':r.get('business_function')} for r in corpus}
 candidates=[]
 for r in hard:
  if not r.get('expected_sources'): continue
  hits=dense.search(r['question'],20); top5=hits[:5]; pages={u2p.get(cid,cid.split('#')[0]) for cid,_ in top5}; ev=norm('\n'.join(textmap[c] for c,_ in top5)); must=[norm(x) for x in r.get('must_include') or []]; ok=bool(set(r['expected_sources'])&pages) and all(m in ev for m in must)
  if ok: candidates.append((r,hits))
 if len(candidates)<50: raise RuntimeError(f'only {len(candidates)} SOURCE rows pass latest local-dense Top5 contract')
 candidates=sorted(candidates,key=lambda x:(str(x[0].get('business_function')),x[0]['test_id']))[:50]
 rows=[]; retrieval=[]
 for i,(r,hits) in enumerate(candidates,1): rows.append({'test_id':f'pub_src_{i:03d}','question':r['question'],'gold_label':'SOURCE','origin_test_id':r['test_id']}); retrieval.append(hits)
 for i,(r,_) in enumerate(candidates,1):
  pid=(r.get('expected_sources') or ['unknown'])[0]; title=meta.get(pid,{}).get('title') or pid; q=f'{title} 업무의 최근 실제 운영 로그 기준 P99 처리시간(99번째 백분위)을 초 단위로 알려줘.'; rows.append({'test_id':f'pub_nosrc_{i:03d}','question':q,'gold_label':'NO_SOURCE','origin_page_id':pid}); retrieval.append(dense.search(q,20))
 clf=QuestionTypeClassifier(); qs=[r['question'] for r in rows]; qnn=np.asarray(clf.model.encode(qs,normalize_embeddings=True,batch_size=16,show_progress_bar=True)); sims=qnn@clf.emb.T; nns=[]
 for i,q in enumerate(qs):
  mask=np.array([str(x).strip()!=q.strip() for x in clf.questions],dtype=bool); nns.append(float(np.max(sims[i][mask])))
 model=dense.model; qemb=np.asarray(model.encode(qs,normalize_embeddings=True,batch_size=16,show_progress_bar=True)); flat=[]; sets=[]; t5s=[]
 for hits in retrieval:
  ts=[textmap[c][:1200] for c,_ in hits[:5]]; ts += ['']*(5-len(ts)); t5s.append(ts); flat+=ts; sets.append('\n'.join(ts)[:5000])
 he=np.asarray(model.encode(flat,normalize_embeddings=True,batch_size=16,show_progress_bar=True)).reshape(100,5,-1); se=np.asarray(model.encode(sets,normalize_embeddings=True,batch_size=16,show_progress_bar=True))
 gold=[]; legacy=[]; b12=[]; nob=[]; details=[]
 for i,(r,hits) in enumerate(zip(rows,retrieval)):
  sc=[float(x[1]) for x in hits]+[0.]*20; sc=sc[:20]; sem=[float(he[i,j]@qemb[i]) if t5s[i][j] else 0. for j in range(5)]; full='\n'.join(t5s[i]); ft={'top1':sc[0],'top3_mean':float(np.mean(sc[:3])),'top5_mean':float(np.mean(sc[:5])),'top1_top2_gap':sc[0]-sc[1],'nn_score':nns[i],'sem_top1':sem[0],'sem_max5':max(sem),'sem_mean3':float(np.mean(sem[:3])),'set_sem':float(se[i]@qemb[i]),'token_cov_top5':cov(r['question'],full),'numeric_cov_top5':numcov(r['question'],full),'clause_min_cov_top5':clausecov(r['question'],full)}; pr=prob(ft); y=1 if r['gold_label']=='SOURCE' else 0; p0=1 if hits else 0; p1=1 if sc[0]>=.35 else 0; p2=1 if pr>TH else 0; gold.append(y); nob.append(p0); legacy.append(p1); b12.append(p2); details.append({**r,'top1':sc[0],'nn_score':nns[i],'b12_p_source':pr,'legacy_035':'SOURCE' if p1 else 'NO_SOURCE','b12':'SOURCE' if p2 else 'NO_SOURCE','top5':[{'chunk_id':c,'score':float(s)} for c,s in hits[:5]]})
 cor=[d['test_id'] for d,y,a,b in zip(details,gold,legacy,b12) if a!=y and b==y]; reg=[d['test_id'] for d,y,a,b in zip(details,gold,legacy,b12) if a==y and b!=y]
 sha=os.popen(f'git -C {KDIC} rev-parse HEAD').read().strip(); summary={'status':'COMPLETED','upstream_sha':sha,'dataset':'PUBLIC CHALLENGE ONLY: 50 latest-hard71 SOURCE rows with validated Top5 + 50 runtime-generated corpus-absent P99 NO_SOURCE pairs','retrieval':'latest-main local DenseRetriever parity; live pgvector DB not used','b12':'locked B12-real-bge-dev100-20260820-v1 threshold >0.60; no refit','metrics':{'no_b_prevalidation':metrics(gold,nob),'legacy_035':metrics(gold,legacy),'b12_locked':metrics(gold,b12)},'paired':{'b12_corrects_legacy':len(cor),'b12_regresses_legacy':len(reg),'net_corrections':len(cor)-len(reg),'corrected_ids':cor,'regressed_ids':reg},'elapsed_s':time.time()-t0,'warning':'Not formal holdout/generalization evidence; emergency latest-Git hosted regression diagnostic.'}
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); (OUT/'predictions.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in details)+'\n',encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
