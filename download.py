from pathlib import Path
from urllib.request import urlretrieve

def fetch(url,path):
    dest=Path(path)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if not dest.exists():
        print('Downloading',path)
        tmp=dest.with_suffix('.part')
        urlretrieve(url,tmp)
        tmp.replace(dest)

if __name__=='__main__':
    fetch('https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf','models/qwen.gguf')
