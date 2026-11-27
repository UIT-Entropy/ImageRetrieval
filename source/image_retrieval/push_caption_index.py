"""Push the Castle5000 text embedding job to a private Kaggle notebook."""
import base64
import gzip
import json
from pathlib import Path

from manage import WORK, authenticate
from model_registry import CAPTION_4B, MODELS, fingerprint


def main():
    api, owner = authenticate()
    source = Path(__file__).resolve().parent / 'output' / 'captions_castle5000.json'
    rows = json.loads(source.read_text(encoding='utf-8-sig'))
    if len(rows) != 5000 or len({row['imageID'] for row in rows}) != 5000:
        raise ValueError('Expected 5000 unique captions')
    encoded = base64.b64encode(gzip.compress(source.read_bytes())).decode('ascii')
    directory = WORK / 'caption_embedding_notebook'
    directory.mkdir(parents=True, exist_ok=True)
    slug = 'castle5000-caption-qwen4b'
    script = """import base64, gzip, json
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

assert torch.cuda.is_available(), 'Enable a Kaggle GPU'
rows = json.loads(gzip.decompress(base64.b64decode(CAPTIONS)).decode('utf-8-sig'))
model = SentenceTransformer(SPEC['model_id'], revision=SPEC['revision'], device='cuda',
                            model_kwargs={'torch_dtype': torch.float16},
                            tokenizer_kwargs={'padding_side': 'left'})
model.max_seq_length = SPEC['max_length']
vectors = model.encode([row['caption'] for row in rows],
                       batch_size=8, normalize_embeddings=True, show_progress_bar=True)
assert vectors.shape == (5000, SPEC['dimension']) and np.isfinite(vectors).all()
out = Path('/kaggle/working')
np.save(out / 'caption_embeddings.npy', vectors)
(out / 'caption_ids.json').write_text(json.dumps([row['imageID'] for row in rows]))
(out / 'caption_model.json').write_text(json.dumps({'fingerprint': FINGERPRINT}))
"""
    cells = [
        '%pip install -q sentence-transformers==5.2.0',
        f'CAPTIONS = {encoded!r}\nSPEC = {MODELS[CAPTION_4B]!r}\nFINGERPRINT = {fingerprint(CAPTION_4B)!r}',
        script,
    ]
    notebook = {'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
                'cells': [{'id': f'caption-{i}', 'cell_type': 'code', 'metadata': {},
                           'source': cell, 'outputs': [], 'execution_count': None}
                          for i, cell in enumerate(cells)]}
    (directory / 'caption.ipynb').write_text(json.dumps(notebook), encoding='utf-8')
    metadata = {'id': f'{owner}/{slug}', 'title': slug, 'code_file': 'caption.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                'enable_gpu': True, 'enable_internet': True, 'machine_shape': 'NvidiaTeslaT4',
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    (directory / 'kernel-metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    response = api.kernels_push(str(directory), timeout='10800', acc='NvidiaTeslaT4')
    if response.error:
        raise RuntimeError(response.error)
    print(f'https://www.kaggle.com/code/{owner}/{slug}', flush=True)


if __name__ == '__main__':
    main()
