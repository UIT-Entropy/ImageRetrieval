"""Thống kê dữ liệu trong báo cáo: cần index, caption và vector SigLIP 2 đã tải theo README.

python evaluation/dataset_stats.py
"""
import collections
import json
import sqlite3
import statistics
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / 'source' / 'image_retrieval' / 'output'


def main():
    index = OUTPUT / 'multi-index'
    active = next(p.parent for p in index.glob('*/catalog.sqlite3'))
    db = sqlite3.connect(active / 'catalog.sqlite3')
    images = db.execute('select image_id, hour, frame from images').fetchall()
    persons = collections.Counter()
    per_image = collections.Counter()
    labels = collections.Counter()
    small = total = 0
    for image_id, raw in db.execute('select image_id, metadata from objects'):
        item = json.loads(raw)
        total += 1
        per_image[image_id] += 1
        labels[item['label']] += 1
        if item['label'] == 'person':
            persons[image_id] += 1
        x1, y1, x2, y2 = item['bbox_xyxy']
        small += (x2 - x1) * (y2 - y1) < 0.01 * 1280 * 720
    n = len(images)
    counts = [persons[image_id] for image_id, _, _ in images]
    share = lambda test: f'{100 * sum(map(test, counts)) / n:.1f}%'
    print('Số ảnh', n, '| đối tượng', total, '| nhãn xuất hiện', len(labels))
    print('Người/frame: 0', share(lambda c: c == 0), '| 1', share(lambda c: c == 1),
          '| 2-3', share(lambda c: 2 <= c <= 3), '| >=4', share(lambda c: c >= 4), '| nhiều nhất', max(counts))
    print('Đối tượng/frame (trung vị)', statistics.median(per_image[i] for i, _, _ in images),
          f'| hộp < 1% diện tích {100 * small / total:.0f}%', '| nhãn nhiều nhất', labels.most_common(4))
    hours = collections.defaultdict(list)
    for image_id, hour, frame in images:
        hours[hour].append((frame, image_id))
    sizes = [len(v) for v in hours.values()]
    gaps = [b[0] - a[0] for v in hours.values() for a, b in zip(sorted(v), sorted(v)[1:])]
    print('Frame/giờ', min(sizes), '-', max(sizes), '| khoảng cách trung vị', statistics.median(gaps))

    directory = OUTPUT / 'multi-embeddings' / 'embeddings' / 'siglip2'
    vectors = np.load(directory / 'vectors.npy').astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    row = {image_id: i for i, image_id in enumerate(json.loads((directory / 'ids.json').read_text()))}
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(vectors), (2, 200000))
    print(f'Cosine SigLIP 2: ngẫu nhiên {np.median((vectors[a] * vectors[b]).sum(1)[a != b]):.2f}', end=' ')
    pairs = [(row[x[1]], row[y[1]]) for v in hours.values() for x, y in zip(sorted(v), sorted(v)[1:])]
    left, right = map(list, zip(*pairs))
    print(f'| liên tiếp {np.median((vectors[left] * vectors[right]).sum(1)):.2f}')

    captions = [c['caption'] for c in json.loads((OUTPUT / 'captions_castle5000.json').read_text(encoding='utf-8'))]
    words = [len(c.split()) for c in captions]
    print('Caption', len(captions), '| âm tiết TB', round(statistics.mean(words)), 'min', min(words), 'max', max(words),
          '| "Không thấy người trong ảnh"', sum(c.startswith('Không thấy người trong ảnh') for c in captions))


if __name__ == '__main__':
    main()
