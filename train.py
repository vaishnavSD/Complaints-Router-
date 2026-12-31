"""Train both local classifiers and preserve an audit trail of the split."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from xgboost import XGBClassifier

SOURCE = 'https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints/resolve/main/data/complaints-00000.parquet'
PRODUCTS = ['Checking or savings account','Credit card',
            'Credit reporting or other personal consumer reports','Debt collection',
            'Money transfer, virtual currency, or money service','Mortgage',
            'Student loan','Vehicle loan or lease']
SEED = 42

def prepare():
    df = pd.read_parquet(os.getenv('DATA','private/source.parquet'),columns=['complaint_id','product','consumer_complaint_narrative'])
    df.columns=['id','product','text']
    df=df.dropna().loc[lambda x:x['product'].isin(PRODUCTS)].copy()
    df['text']=df.text.str.replace(r'\s+',' ',regex=True).str.strip()
    df['key']=df.text.str.lower().str.replace(r'[^a-z]+',' ',regex=True).str.strip()
    df=df[df.key.str.len()>=40].drop_duplicates('id').drop_duplicates('key')
    df['y']=df['product'].map(PRODUCTS.index)
    df=df.sort_values('id').sample(3000,random_state=SEED)
    train,rest=train_test_split(df,test_size=900,stratify=df.y,random_state=SEED)
    val,test=train_test_split(rest,test_size=450,stratify=rest.y,random_state=SEED)
    for name,part in [('train',train),('val',val),('test',test)]:
        part[['id','text','y']].to_csv(f'private/{name}.csv',index=False)
    pd.concat([part[['id','y']].assign(split=name) for name,part in
               [('train',train),('val',val),('test',test)]]).to_csv('split.csv',index=False)
    return train,val

def train_models():
    for folder in ['private','models']:
        Path(folder).mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    tr,va=prepare()
    print(tr.y.value_counts())
    vec=TfidfVectorizer(sublinear_tf=True,ngram_range=(1,2),min_df=3,max_features=10000)
    X=vec.fit_transform(tr.text)
    tree=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.18,n_jobs=4,
                       tree_method='hist',random_state=SEED,colsample_bytree=.65)
    tree.fit(X,tr.y)
    tree.save_model('models/tree.ubj')
    joblib.dump(vec,'models/vectorizer.joblib')
    print('Tree ready')
    name=os.getenv('ENCODER','private/base')
    tok=AutoTokenizer.from_pretrained(name)
    net=AutoModelForSequenceClassification.from_pretrained(name,num_labels=len(PRODUCTS))
    tok.save_pretrained('models/encoder')
    def encode(part):
        return tok(part.text.tolist(),padding='max_length',max_length=128,truncation=True,return_tensors='pt')
    a,b=encode(tr),encode(va)
    y=torch.tensor(tr.y.values)
    weights=(len(y)/torch.bincount(y)).sqrt()
    optimizer=torch.optim.AdamW(net.parameters(),lr=0.00025)
    best=-1
    for epoch in range(7):
        net.train()
        for ix in torch.randperm(len(y)).split(32):
            optimizer.zero_grad()
            logits=net(**{k:v[ix] for k,v in a.items()}).logits
            loss=torch.nn.functional.cross_entropy(logits,y[ix],weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            pred=torch.cat([net(**{k:v[i:i+32] for k,v in b.items()}).logits.argmax(1)
                            for i in range(0,len(va),32)])
        score=f1_score(va.y,pred.numpy(),average='macro')
        print(epoch+1,score)
        if score>best:
            net.save_pretrained('models/encoder')
            best=score

if __name__=='__main__':
    train_models()
