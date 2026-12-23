"""Thời gian từng model (bảng tốc độ trong báo cáo). Đo lại cần hai worker Kaggle đã connect.

python evaluation/model_time.py          in bảng từ kết quả đã lưu
python evaluation/model_time.py --run    đo lại trên worker
"""
import argparse
import io
import json
import random
import statistics
import time
from pathlib import Path

import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENCODERS = ['siglip2', 'qwen2b', 'eva', 'dfn', 'caption4b']
REPS = 40


def small_jpeg(path):
    # thu nhỏ trước khi gửi qua đường hầm; reranker tự thu ảnh xuống nhỏ hơn mức này
    image = Image.open(path).convert('RGB')
    image.thumbnail((640, 640))
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=90)
    return buffer.getvalue()


def measure():
    work = ROOT / 'source' / 'image_retrieval' / '.work'
    workers = {slot: json.loads((work / f'worker_{slot}_{group}.json').read_text(encoding='utf-8'))
               for slot, group in ((1, 'caption4b'), (2, 'combined'))}
    session = requests.Session()
    session.trust_env = False
    queries = json.loads((HERE / 'queries.json').read_text(encoding='utf-8'))
    texts = [hint for query in queries.values() for hint in query['hints']]
    images = sorted((ROOT / 'data').rglob('*.jpg'))[1000:1020]

    def call(slot, path, **kwargs):
        worker = workers[slot]
        started = time.perf_counter()
        response = session.post(worker['url'] + path, headers={'Authorization': 'Bearer ' + worker['key']},
                                timeout=(90, 180), **kwargs)
        response.raise_for_status()
        return response.json()['seconds'], time.perf_counter() - started

    def encode(model, text):
        if model == 'caption4b':
            return call(1, '/api/images/caption-encode', json=[text])
        return call(2, '/api/images/encode', data={'model': model, 'text': text})

    rows = {model: [] for model in ENCODERS + ['rerank2b']}
    random.seed(0)
    for model in ENCODERS:
        encode(model, 'warm up ' + model)
    for i in range(REPS):
        order = random.sample(ENCODERS, len(ENCODERS))
        text = f'{random.choice(texts)} #{i} {time.time():.0f}'
        for model in order:
            rows[model].append(encode(model, text))
    for i in range(11):
        files = [('images', (p.name, small_jpeg(p), 'image/jpeg')) for p in images]
        result = call(2, '/api/images/rerank', data={'model': 'rerank2b', 'text': f'{texts[i * 6]} #{i}'},
                      files=files)
        if i:  # bỏ lượt khởi động
            rows['rerank2b'].append(result)

    summary = {}
    for model, values in rows.items():
        summary[model] = {'n': len(values)}
        for column, key in enumerate(('model_ms', 'roundtrip_ms')):
            ordered = sorted(value[column] * 1000 for value in values)
            summary[model][key] = {'median': round(statistics.median(ordered), 1)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    saved = HERE / 'results' / 'model_time.json'
    if args.run:
        summary = measure()
        saved = HERE / 'results' / 'model_time_new.json'
        saved.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    else:
        summary = json.loads(saved.read_text(encoding='utf-8'))
    print('model       số lượt   trên GPU (ms)   cả lượt (ms)')
    for model, row in summary.items():
        print(f"{model:10} {row['n']:8} {row['model_ms']['median']:14} {row['roundtrip_ms']['median']:14}")


if __name__ == '__main__':
    main()
