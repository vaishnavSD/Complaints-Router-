import json
from checkpoint import restore_encoder
import sys
import joblib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from xgboost import XGBClassifier
from prompt import LABELS,Prompt

def decide(a,b,c,thresholds):
    x,s=thresholds
    if max(a)>=x:
        return int(np.argmax(a)),'XGBoost'
    if max(b)>=s:
        return int(np.argmax(b)),'BERT'
    if c in range(8) and c in (np.argmax(a),np.argmax(b)):
        return int(c),'LLM agreement'
    return -1,'Review'

class Router:
    def __init__(self):
        torch.set_num_threads(2)
        restore_encoder()
        self.vec=joblib.load('models/vectorizer.joblib')
        self.tree=XGBClassifier(n_jobs=1)
        self.tree.load_model('models/tree.ubj')
        self.tree.set_params(n_jobs=1)
        self.tok=AutoTokenizer.from_pretrained('models/encoder')
        self.net=AutoModelForSequenceClassification.from_pretrained('models/encoder').eval()
        self.llm=None

    def classic(self,text):
        return self.tree.predict_proba(self.vec.transform([text]))[0]

    @torch.inference_mode()
    def small(self,text):
        inputs=self.tok(text,max_length=128,truncation=True,return_tensors='pt')
        return self.net(**inputs).logits.softmax(1)[0].numpy()

    def ensure_prompt(self):
        if self.llm is None:
            self.llm=Prompt()
        return self.llm

    def route(self,text,limits):
        if not text.strip():
            return {'department':None,'stage':'Review','reason':'Empty input'}
        a=self.classic(text)
        b=c=None
        reason=None
        if max(a)<limits[0]:
            b=self.small(text)
            if max(b)<limits[1]:
                try:
                    c=self.ensure_prompt().predict(text)
                except (ImportError,RuntimeError,OSError,ValueError) as exc:
                    reason='LLM unavailable: '+type(exc).__name__
        y,stage=decide(a,b,c,limits)
        return {'department':LABELS[y] if y>=0 else None,'stage':stage,
                'reason':reason or ('No agreement or unclear' if y<0 else None)}

if __name__=='__main__':
    limits=json.load(open('models/thresholds.json'))
    router=Router()
    for line in sys.stdin:
        print(json.dumps(router.route(line,limits)),flush=True)
