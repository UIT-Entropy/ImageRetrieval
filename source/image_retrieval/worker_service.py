"""Ephemeral authenticated Qwen query encoder for a private Kaggle notebook."""
import argparse
import asyncio
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps
import requests
import torch
import numpy as np
import uvicorn

from common import validate_vectors
from model_registry import CAPTION_4B, MODELS, WORKERS, fingerprint, load_model

CAPTION_INSTRUCTION = 'Instruct: Retrieve the exact image whose caption matches the people, actions, objects, and locations described.\nQuery: '


def encode_captions(model, texts):
    vectors = np.asarray(model.encode([CAPTION_INSTRUCTION + text for text in texts]), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    validate_vectors(vectors, len(texts), MODELS[CAPTION_4B]['dimension'])
    return vectors


def timed(spent, call, *args):
    """Run a model call and record its GPU wall time, excluding network and queueing."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = call(*args)
    torch.cuda.synchronize()
    spent.append(time.perf_counter() - started)
    return result


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=WORKERS, required=True)
    group = parser.parse_args().group
    if torch.cuda.device_count() != 2 or any('T4' not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError('Query encoder requires exactly 2 T4 GPUs')
    started = time.monotonic()
    devices = WORKERS[group]
    locks = {gpu: threading.Lock() for gpu in set(devices.values())}
    models = {}
    for name, gpu in devices.items():
        print(f'Loading {name} on GPU {gpu}', flush=True)
        with Image.new('RGB', (224, 224), '#808080') as sample:
            try:
                model = load_model(name, gpu)
                if MODELS[name]['kind'] == 'reranker':
                    model.score('A kitchen.', None, [sample])
                elif name == CAPTION_4B:
                    encode_captions(model, ['A kitchen.'])
                else:
                    validate_vectors(model.encode([{'text': 'A kitchen.', 'image': sample}]),
                                     1, MODELS[name]['dimension'])
            except Exception as exc:
                raise RuntimeError(f'Warm-up failed for {name} on GPU {gpu}') from exc
        models[name] = model
    for gpu in locks:
        torch.cuda.synchronize(gpu)
    print(json.dumps({'startup_seconds': round(time.monotonic() - started, 2),
                      'peak_vram_gib': {gpu: round(torch.cuda.max_memory_reserved(gpu)/2**30, 2)
                                        for gpu in locks}}), flush=True)
    key = secrets.token_urlsafe(32)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    caches = {name: OrderedDict() for name in models}

    def get_model(name, rerank=False):
        if name not in models or (MODELS[name]['kind'] == 'reranker') != rerank:
            raise HTTPException(404, 'Model unavailable on this worker')
        return models[name], locks[devices[name]]

    @app.middleware('http')
    async def authenticate(request: Request, call_next):
        if not secrets.compare_digest(request.headers.get('Authorization', ''), 'Bearer ' + key):
            return Response('Unauthorized', status_code=401)
        return await call_next(request)

    @app.get('/health')
    def health():
        return {'ready': True, 'group': group,
                'models': {name: fingerprint(name) for name in models}}

    @app.post('/api/images/rerank')
    async def rerank(model: str = Form(...), text: str = Form(''), images: list[UploadFile] = File(...), query_image: UploadFile | None = File(None)):
        scorer, lock = get_model(model, rerank=True)
        if len(text)>2000 or not 1<=len(images)<=50:
            raise HTTPException(422,'Rerank accepts up to 50 images and 2000 text characters')
        total=0
        async def read_image(upload):
            nonlocal total
            content=await upload.read(4*1024*1024+1)
            total+=len(content)
            if len(content)>4*1024*1024 or total>64*1024*1024: raise HTTPException(413,'Rerank upload too large')
            try:
                with Image.open(io.BytesIO(content)) as opened:
                    if opened.width*opened.height>40_000_000: raise ValueError('Image too large')
                    opened.load()
                    return ImageOps.exif_transpose(opened).convert('RGB')
            except Exception: raise HTTPException(400,'Invalid image')
        rgb=await read_image(query_image) if query_image else None
        documents=[await read_image(upload) for upload in images]
        if not text.strip() and rgb is None: raise HTTPException(422,'Provide query text or image')
        spent = []
        def calculate():
            with lock:
                return timed(spent, scorer.score, text.strip(), rgb, documents)

        scores = await asyncio.to_thread(calculate)
        return {'model': model, 'fingerprint': fingerprint(model), 'scores': scores, 'seconds': spent[0]}

    @app.post('/api/images/caption-encode')
    async def caption_encode(texts: list[str]):
        encoder, lock = get_model(CAPTION_4B)
        if not 1 <= len(texts) <= 10 or any(not t.strip() or len(t) > 2000 for t in texts):
            raise HTTPException(422, 'Expected 1–10 nonempty texts of at most 2000 characters')

        spent = []
        def calculate():
            with lock:
                return timed(spent, encode_captions, encoder, texts).tolist()

        return {'fingerprint': fingerprint(CAPTION_4B), 'vectors': await asyncio.to_thread(calculate), 'seconds': spent[0]}

    @app.post('/api/images/encode')
    async def encode(model: str = Form(...), text: str = Form(''), image: UploadFile | None = File(None)):
        encoder, lock = get_model(model)
        cache = caches[model]
        if len(text) > 2000:
            raise HTTPException(400, 'Query text is too long')
        content = None
        rgb = None
        if image:
            content = await image.read(12 * 1024 * 1024 + 1)
            if len(content) > 12 * 1024 * 1024:
                raise HTTPException(413, 'Query image exceeds 12 MB')
            try:
                with Image.open(io.BytesIO(content)) as opened:
                    if opened.width * opened.height > 40_000_000:
                        raise ValueError('Image too large')
                    opened.load()
                    rgb = ImageOps.exif_transpose(opened).convert('RGB')
            except Exception:
                raise HTTPException(400, 'Invalid image')
        if not text.strip() and rgb is None:
            raise HTTPException(400, 'Provide text or an image')
        spent = []
        cache_key = hashlib.sha256(text.encode() + b'\0' + (content or b'')).hexdigest()
        def calculate():
            with lock:
                if cache_key in cache:
                    cache.move_to_end(cache_key)
                    return cache[cache_key]
                item = {}
                if text.strip(): item['text'] = text.strip()
                if rgb is not None: item['image'] = rgb
                vector = timed(spent, encoder.encode, [item])[0].tolist()
                cache[cache_key] = vector
                if len(cache) > 128: cache.popitem(last=False)
                return vector
        vector = await asyncio.to_thread(calculate)
        return {'vector': vector, 'model': model, 'fingerprint': fingerprint(model),
                'seconds': spent[0] if spent else None}

    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=8111, log_level='warning'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(60):
        if server.started: break
        time.sleep(1)
    else: raise RuntimeError('Query API failed to start')

    release = json.loads((directory / 'cloudflared_release.json').read_text())
    binary = Path('/tmp/cloudflared-image-encoder')
    response = requests.get(release['url'], timeout=(15,120))
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != release['sha256']:
        raise RuntimeError('cloudflared checksum mismatch')
    binary.write_bytes(response.content)
    binary.chmod(0o700)
    tunnel = None
    try:
        for attempt in range(5):
            tunnel = subprocess.Popen([str(binary), 'tunnel', '--url', 'http://127.0.0.1:8111', '--no-autoupdate'],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            url = None
            for line in tunnel.stdout:
                match = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', line)
                if match:
                    url = match.group(0)
                    break
            if url:
                break
            tunnel.wait()
            if attempt < 4:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError('Quick Tunnel did not return a URL after five attempts')
        connection = {'url': url, 'key': key}
        Path('/kaggle/working/encoder_connection.json').write_text(json.dumps(connection))
        # This marker is only in the private notebook log. The local connector
        # stores its key in the ignored worker descriptor.
        print('IMAGE_ENCODER_CONNECTION:' + json.dumps(connection), flush=True)
        while tunnel.poll() is None and thread.is_alive():
            time.sleep(10)
    finally:
        if tunnel is not None:
            tunnel.terminate()
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == '__main__': main()
