from time import perf_counter
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,accuracy_score
from route import Router,decide,LABELS

def measure(fn,texts):
    fn(texts.iloc[0])
    probs,times=[],[]
    for text in texts:
        start=perf_counter()
        probs.append(fn(text))
        times.append(1000*(perf_counter()-start))
    return np.array(probs),np.array(times)

def tune(a,b,y):
    # Prefer greater local coverage, then fewer encoder calls at equal coverage.
    best=(-1,-1)
    limits=(1.01,1.01)
    for x in np.arange(50,101)/100:
        i=a.max(1)>=x
        if i.sum()<20 or (a.argmax(1)[i]==y[i]).mean()<.90:
            continue
        for s in np.arange(50,101)/100:
            j=(~i)&(b.max(1)>=s)
            if j.sum()<20 or (b.argmax(1)[j]==y[j]).mean()<.75:
                continue
            ok=((a.argmax(1)==y)&i)|((b.argmax(1)==y)&j)
            if ok.sum()/(i|j).sum()<.85:
                continue
            key=(int((i|j).sum()),int(i.sum()))
            if key>best:
                best=key
                limits=(float(x),float(s))
    return limits

def local():
    model=Router()
    val=pd.read_csv('private/val.csv')
    a,_=measure(model.classic,val.text)
    b,_=measure(model.small,val.text)
    x,s=tune(a,b,val.y.values)
    print('Thresholds',x,s)
    Path('models/thresholds.json').write_text(json.dumps([x,s]))
    test=pd.read_csv('private/test.csv')
    a,ta=measure(model.classic,test.text)
    b,tb=measure(model.small,test.text)
    np.savez('private/local.npz',a=a,b=b,ta=ta,tb=tb,ids=test.id.values)
    print('Escalated',sum((a.max(1)<x)&(b.max(1)<s)))

def report():
    test=pd.read_csv('private/test.csv')
    cached=np.load('private/local.npz')
    assert np.array_equal(test.id,cached['ids'])
    a,b,ta,tb=[cached[k] for k in ('a','b','ta','tb')]
    limits=json.loads(Path('models/thresholds.json').read_text())
    x,s=limits
    llm=pd.read_csv('private/prompt.csv').set_index('id').loc[test.id]
    assert len(llm)==len(test) and not llm.isna().any().any()
    use_b=a.max(1)<x
    use_c=use_b & (b.max(1)<s)
    hybrid,stage=zip(*(decide(i,j,k,limits) for i,j,k in zip(a,b,llm.p)))
    audit=test[['id','y']].copy()
    audit['stage']=stage
    rows=[]
    detail=pd.DataFrame({'department':LABELS,'support':np.bincount(test.y)})
    for name,p,ms in [('XGBoost',a.argmax(1),ta),('BERT',b.argmax(1),tb),
                      ('Qwen',llm.p.values,llm.ms.values),
                      ('Hybrid',np.array(hybrid),ta+use_b*tb+use_c*llm.ms.values)]:
        audit[name]=p
        audit[name+'_ms']=ms
        routed=p>=0
        f=f1_score(test.y,p,labels=range(8),average=None,zero_division=0)
        detail[name]=f
        rows.append(dict(model=name,accuracy=accuracy_score(test.y,p),macro_f1=f.mean(),
                         routed_accuracy=accuracy_score(test.y[routed],p[routed]) if routed.any() else None,
                         reviews=int(sum(~routed)),mean_ms=ms.mean(),p95_ms=np.percentile(ms,95),
                         estimated_usd_each=ms.mean()*float(os.getenv('USD_HOUR','1'))/3600000))
    print(pd.Series(stage).value_counts(), 'LLM calls',sum(use_c))
    summary=pd.DataFrame(rows)
    print(summary.to_string(index=False))
    print(detail.to_string(index=False))
    summary.to_csv('metrics.csv',index=False)
    detail.to_csv('department_f1.csv',index=False)
    audit.to_csv('predictions.csv',index=False)

if __name__=='__main__':
    import sys
    if '--report' in sys.argv:
        report()
    else:
        local()
