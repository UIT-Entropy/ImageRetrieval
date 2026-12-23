"""R@K, P@K, MRR, MAP, nDCG của các chế độ tìm kiếm trên 16 đề KIS (hai bảng đánh giá chế độ trong báo cáo).

python evaluation/retrieval.py          in bảng từ kết quả đã lưu (không cần server)
python evaluation/retrieval.py --run    gọi lại API ở http://127.0.0.1:8100 rồi in bảng
"""
import argparse
import json
import math
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
API = 'http://127.0.0.1:8100/api/images/search'
MODES = {
    'fast': ('Nhanh (SigLIP 2)', {'search_mode': 'fast'}),
    '2b': ('Qwen 2B', {'search_mode': '2b'}),
    'ensemble': ('Ensemble', {'search_mode': 'ensemble'}),
    'caption': ('Caption', {'search_mode': 'caption'}),
    'hybrid': ('Hybrid', {'search_mode': 'hybrid'}),
    'rerank': ('Hybrid + rerank', {'search_mode': 'hybrid', 'rerank': True, 'rerank_model': '2b', 'rerank_k': 20}),
}


def run(queries, out):
    session = requests.Session()
    session.trust_env = False
    # chạy tiếp nếu lần trước bị ngắt
    records = json.loads(out.read_text(encoding='utf-8')) if out.exists() else {}
    for name, query in queries.items():
        relevant = set(query['relevant'])
        for level, text in enumerate(query['hints'], 1):
            for mode, (_, options) in MODES.items():
                if mode == 'rerank' and level != len(query['hints']):
                    continue
                if f'{name}|{level}|{mode}' in records:
                    continue
                started = time.perf_counter()
                for attempt in range(4):
                    response = session.post(API, json={**options, 'text': text, 'limit': 120}, timeout=300)
                    if response.status_code != 503 or attempt == 3:
                        break
                    time.sleep(10)  # worker qua đường hầm thỉnh thoảng gián đoạn
                response.raise_for_status()
                ids = [item['imageID'] for item in response.json()['items']]
                rank = next((i for i, image in enumerate(ids, 1) if image in relevant), None)
                records[f'{name}|{level}|{mode}'] = {
                    'rank': rank, 'sec': round(time.perf_counter() - started, 2), 'top5': ids[:5],
                    'hits': [i for i, image in enumerate(ids, 1) if image in relevant]}
        print(name, 'xong', flush=True)
        out.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    return records


def precision(hits, k):
    return sum(rank <= k for rank in hits) / k


def average_precision(hits, relevant):
    return sum(i / rank for i, rank in enumerate(hits, 1)) / relevant


def ndcg(hits, relevant, k):
    gain = sum(1 / math.log2(rank + 1) for rank in hits if rank <= k)
    return gain / sum(1 / math.log2(rank + 1) for rank in range(1, min(relevant, k) + 1))


def report(queries, records):
    total = len(queries)
    last = {name: len(query['hints']) for name, query in queries.items()}

    def ranks(mode, level=None):
        return [records[f'{name}|{level or last[name]}|{mode}']['rank'] for name in queries]

    def hits(values, k):
        return sum(1 for rank in values if rank and rank <= k)

    print('Hint cuối:  chế độ | R@1 | R@5 | R@20 | R@120 | MRR')
    for mode, (label, _) in MODES.items():
        values = ranks(mode)
        mrr = sum(1 / rank for rank in values if rank) / total
        print(f'{label:18}', ' '.join(f'{hits(values, k):>2}/{total}' for k in (1, 5, 20, 120)), f'{mrr:.3f}')
    if all('hits' in record for record in records.values()):
        # độ đo cần hạng của mọi đáp án, chỉ có ở kết quả đo từ bản script này
        print('\nHint cuối:  chế độ | P@5 | P@20 | MAP@120 | nDCG@20')
        for mode, (label, _) in MODES.items():
            rows = [(records[f'{name}|{last[name]}|{mode}']['hits'], len(set(queries[name]['relevant'])))
                    for name in queries]
            print(f'{label:18}', ' '.join(f'{value:.3f}' for value in (
                sum(precision(h, 5) for h, _ in rows) / total,
                sum(precision(h, 20) for h, _ in rows) / total,
                sum(average_precision(h, n) for h, n in rows) / total,
                sum(ndcg(h, n, 20) for h, n in rows) / total)))
    modes = [m for m in MODES if m != 'rerank']
    print('\nSố câu có đáp án trong top 20 theo mức hint:', ', '.join(MODES[m][0] for m in modes))
    for level in range(1, max(last.values()) + 1):
        print('Hint', level, [hits(ranks(m, level), 20) for m in modes])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--results', type=Path, default=HERE / 'results' / 'retrieval.json')
    args = parser.parse_args()
    queries = json.loads((HERE / 'queries.json').read_text(encoding='utf-8'))
    if args.run:
        if args.results == HERE / 'results' / 'retrieval.json':
            args.results = HERE / 'results' / 'retrieval_new.json'
        records = run(queries, args.results)
    else:
        records = json.loads(args.results.read_text(encoding='utf-8'))
    report(queries, records)


if __name__ == '__main__':
    main()
