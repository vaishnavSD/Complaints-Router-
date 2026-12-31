"""Restore the bundled fine-tuned checkpoint on the first run."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

EXPECTED = '6de77baef05729a7218a69b6a94f05b2cd10126b12badb606eb618cce5b6100d'

def restore_encoder():
    target = Path('models/encoder/model.safetensors')
    if target.exists():
        return  # Preserve a local training run.
    digest = sha256()
    with NamedTemporaryFile(dir=target.parent, suffix='.part', delete=False) as f:
        temp = Path(f.name)
        for i in range(8):
            chunk = Path(f'weights/bert.{i:02d}').read_bytes()
            f.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != EXPECTED:
        temp.unlink()
        raise ValueError('Checkpoint verification failed. Restore weights from Git.')
    temp.replace(target)
