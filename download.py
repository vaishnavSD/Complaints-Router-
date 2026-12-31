from pathlib import Path
from urllib.request import urlretrieve
from train import SOURCE

def fetch(url,path):
    dest=Path(path)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        print('Downloading',path)
        tmp=dest.with_suffix('.part')
        urlretrieve(url,tmp)
        tmp.replace(dest)

if __name__=='__main__':
    import sys
    fetch('https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf','models/qwen.gguf')
    if '--train' in sys.argv:
        fetch(SOURCE,'private/source.parquet')
        for file in ('vocab.txt','config.json','model.safetensors'):
            fetch('https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/main/'+file,'private/base/'+file)
