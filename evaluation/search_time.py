"""Thời gian từ lúc gửi truy vấn đến khi nhận đủ ảnh của trang kết quả (20 thumbnail).

Đo lại cần API ở cổng 8100 và hai worker Kaggle. Thumbnail được tải 6 luồng như trình duyệt
rồi giải mã; thời gian dựng giao diện của React không nằm trong số đo.

python evaluation/search_time.py          in bảng từ kết quả đã lưu
python evaluation/search_time.py --run    đo lại
"""
import argparse
import io
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = 'http://127.0.0.1:8100'
TOP = 20
MODES = {
    'fast': ('Nhanh (SigLIP 2)', {'search_mode': 'fast'}),
    '2b': ('Qwen 2B', {'search_mode': '2b'}),
    'ensemble': ('Ensemble', {'search_mode': 'ensemble'}),
    'caption': ('Caption', {'search_mode': 'caption'}),
    'hybrid': ('Hybrid', {'search_mode': 'hybrid'}),
    'rerank': ('Hybrid + re-ranking', {'search_mode': 'hybrid', 'rerank': True, 'rerank_model': '2b',
                                       'rerank_k': 20}),
}


def measure():
    import requests
    from PIL import Image

    session = requests.Session()
    session.trust_env = False
    queries = json.loads((HERE / 'queries.json').read_text(encoding='utf-8'))
    texts = [query['hints'][-1] for query in queries.values()]
    run_id = int(time.time())

    def thumbnail(url):
        response = session.get(BASE + url, timeout=120)
        response.raise_for_status()
        Image.open(io.BytesIO(response.content)).load()

    def search(options, text):
        for attempt in range(4):
            started = time.perf_counter()
            response = session.post(BASE + '/api/images/search',
                                    json={**options, 'text': text, 'limit': TOP}, timeout=300)
            if response.status_code != 503 or attempt == 3:
                break
            time.sleep(10)  # đường hầm thỉnh thoảng gián đoạn
        response.raise_for_status()
        ranked = time.perf_counter()
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(thumbnail, [item['thumbnailUrl'] for item in response.json()['items']]))
        return {'rank_ms': (ranked - started) * 1000, 'shown_ms': (time.perf_counter() - started) * 1000}

    for _, options in MODES.values():
        search(options, 'khởi động')
    rows = {mode: [] for mode in MODES}
    for i, text in enumerate(texts):
        for mode, (_, options) in MODES.items():
            # nhãn riêng để API không trả vector đã lưu từ lượt trước
            rows[mode].append(search(options, f'{text} #{run_id}-{mode}-{i}'))
        print(f'{i + 1}/{len(texts)}', flush=True)
    return {mode: {'n': len(values),
                   **{key: round(statistics.median(v[key] for v in values)) for key in ('rank_ms', 'shown_ms')},
                   'shown_mean_ms': round(statistics.mean(v['shown_ms'] for v in values)),
                   'shown_max_ms': round(max(v['shown_ms'] for v in values)),
                   'shown_samples_ms': [round(v['shown_ms']) for v in values]}
            for mode, values in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    saved = HERE / 'results' / 'search_time.json'
    if args.run:
        summary = measure()
        if saved.exists():
            saved = saved.with_name('search_time_new.json')
        saved.write_text(json.dumps(summary, indent=1), encoding='utf-8')
    else:
        summary = json.loads(saved.read_text(encoding='utf-8'))
    print('Trung vị (ms)        số lượt   có bảng hạng   đủ ảnh (trung vị)   đủ ảnh (trung bình)   chậm nhất')
    for mode, row in summary.items():
        print(f"{MODES[mode][0]:20} {row['n']:7} {row['rank_ms']:14} {row['shown_ms']:19} {row['shown_mean_ms']:21} {row['shown_max_ms']:11}")


if __name__ == '__main__':
    main()
