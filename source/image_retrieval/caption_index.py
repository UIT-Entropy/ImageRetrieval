"""Build and search the local Castle5000 caption collection."""
import json
from collections import Counter, OrderedDict
import math
from pathlib import Path
import re
import sys
import threading

import numpy as np
import requests
from qdrant_client import QdrantClient, models

from model_registry import CAPTION_4B, MODELS, fingerprint

DIMENSION = MODELS[CAPTION_4B]['dimension']
COLLECTION = 'captions_qwen4b'
HERE = Path(__file__).resolve().parent
INDEX = HERE / 'output' / 'caption-qdrant-qwen4b'


def phrases(text):
    text = re.sub(r'camera (?:gắn |đeo |ở |trên |trước )+(?:trán|đầu)', 'camera gắn trán', text.casefold())
    text = re.sub(r'\b(?:một chiếc|màu)\b', ' ', text)
    text = ' '.join(text.split())
    text = re.sub(r'\bthớt (?:đỏ cam|đỏ|cam)\b', 'thớt đỏ cam', text)
    result = set()
    for sentence in re.split(r'[.!?;\n]+', text):
        colors = r'xanh|xám|đen|trắng|đỏ|cam|vàng|nâu|kem|hồng|tím'
        striped = re.search(rf'\báo (len|thun|sơ mi)\b.{{0,80}}?\bsọc(?: ngang)? ({colors}) (?:và )?({colors})\b', sentence)
        if striped:
            result.add('sọc áo ' + striped[1] + ' ' + ' '.join(sorted(striped.group(2, 3))))
        for shirt in re.finditer(r'\b(?:áo|sơ mi)\s+(?:(?:sơ mi|thể thao|thun|len|khoác)\s+)?'
                                 r'(xanh(?: dương| lá)?|xám|đen|trắng|đỏ|cam|vàng|nâu)\b', sentence):
            result.add('áo ' + shirt[1].split()[0])
        for match in re.finditer(
            r'\b(?:cầm|giữ|nắm|nhấc)\s+(?:(?:cái|chiếc|tay cầm)\s+)?'
            r'(thớt|dao|điện thoại|chảo|nồi|khăn|cốc|ly|đĩa|bát)\b', sentence
        ):
            result.add('cầm ' + match[1])
        words = re.findall(r'\w+', sentence)
        result.update(' '.join(words[i:i+n]) for n in (2, 3) for i in range(len(words)-n+1))
    return result


class CaptionEvidence:
    def __init__(self, rows):
        self.documents = {}
        frequency = Counter()
        for row in rows:
            blocks = []
            for sentence in re.split(r'(?<=[.!?;])\s+|\n+', row['caption']):
                # Keep follow-up sentences ("Người này ...") with their subject.
                if not blocks or re.search(r'\bngười\s+(?:mặc|đàn|phụ nữ|khác|thứ|đội|đeo)\b', sentence, re.I):
                    blocks.append(set())
                blocks[-1].update(phrases(sentence))
            self.documents[row['imageID']] = blocks
            frequency.update(set().union(*blocks))
        self.weights = {p: math.log1p(len(self.documents) / count) for p, count in frequency.items()}

    def coverage(self, parts, image_ids):
        signatures = []
        for part in parts:
            weights = {p: self.weights[p] * (3 if p.startswith('cầm ') or p.startswith('sọc áo ') else 1)
                       for p in phrases(part) if p in self.weights}
            if weights:
                signatures.append((weights, sum(weights.values())))
        if not signatures:
            return {}
        clothing = [{p for p in weights if re.fullmatch(r'áo (?:xanh|xám|đen|trắng|đỏ|cam|vàng|nâu)', p)}
                    for weights, _ in signatures]
        separate = (len(clothing) == 2 and all(clothing) and clothing[0].isdisjoint(clothing[1]))
        coverage = {}
        for image_id in image_ids:
            blocks = self.documents.get(image_id, [])
            scores = [[sum(weights[p] for p in weights.keys() & block) / total for block in blocks]
                      for weights, total in signatures]
            if separate:
                # Either hint may go unmatched when the caption only describes one person.
                first, second = (row + [0.0] for row in scores)
                coverage[image_id] = max((0.5 * min(x, y) + 0.25 * (x + y)
                                          for i, x in enumerate(first) for j, y in enumerate(second)
                                          if i != j), default=0.0)
            else:
                matched = [max(row, default=0.0) for row in scores]
                coverage[image_id] = 0.5 * min(matched) + 0.5 * sum(matched) / len(matched)
        return coverage


class CaptionSearch:
    def __init__(self, path):
        self.client = QdrantClient(path=str(path))
        self.lock = threading.Lock()
        self.session = requests.Session()
        self.session.trust_env = False
        self.cache = OrderedDict()
        rows = json.loads((HERE / 'output' / 'captions_castle5000.json').read_text(encoding='utf-8-sig'))
        self.evidence = CaptionEvidence(rows)

    def close(self):
        self.session.close()
        self.client.close()

    def encode_queries(self, texts):
        missing = [text for text in texts if text not in self.cache]
        if missing:
            descriptor = HERE / '.work' / 'worker_1_caption4b.json'
            connection = json.loads(descriptor.read_text(encoding='utf-8'))
            response = self.session.post(connection['url'] + '/api/images/caption-encode',
                json=missing, headers={'Authorization': 'Bearer ' + connection['key']},
                timeout=(8, 30), allow_redirects=False)
            response.raise_for_status()
            result = response.json()
            vectors = np.asarray(result['vectors'], dtype=np.float32)
            if (result.get('fingerprint') != fingerprint(CAPTION_4B)
                    or vectors.shape != (len(missing), DIMENSION)
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)):
                raise ValueError('Caption worker embeddings do not match the index')
            self.cache.update(zip(missing, vectors.tolist()))
        output = [self.cache[text] for text in texts]
        for text in texts:
            self.cache.move_to_end(text)
        while len(self.cache) > 256:
            self.cache.popitem(last=False)
        return output

    def rank(self, combined, parts, image_ids, *, coverage=None):
        allowed = set(image_ids)
        with self.lock:
            scores = []
            for vector in self.encode_queries(list(dict.fromkeys([combined, *parts]))):
                points = self.client.query_points(
                    COLLECTION, query=vector,
                    limit=5000, with_payload=['imageID'],
                ).points
                scores.append({p.payload['imageID']: p.score for p in points
                               if p.payload['imageID'] in allowed})
        if coverage is None:
            coverage = self.evidence.coverage(parts or [combined], allowed)
        if len(scores) == 1:
            return {image_id: score + 0.10 * coverage.get(image_id, 0)
                    for image_id, score in scores[0].items()}
        fused = {}
        for image_id, joint in scores[0].items():
            matches = [scoreset.get(image_id, joint) for scoreset in scores[1:]]
            fused[image_id] = (0.55 * joint + 0.15 * sum(matches) / len(matches)
                               + 0.30 * min(matches) + 0.10 * coverage.get(image_id, 0))
        return fused


def build(captions_file, index_path, kaggle_output):
    rows = json.loads(captions_file.read_text(encoding='utf-8-sig'))
    if len(rows) != 5000 or len({r['imageID'] for r in rows}) != 5000:
        raise ValueError('Expected 5000 unique captions')
    if index_path.exists():
        raise FileExistsError(index_path)
    ids = json.loads((kaggle_output / 'caption_ids.json').read_text(encoding='utf-8'))
    if ids != [row['imageID'] for row in rows]:
        raise ValueError('Kaggle embedding IDs differ from caption order')
    vectors = np.load(kaggle_output / 'caption_embeddings.npy', allow_pickle=False)
    metadata = json.loads((kaggle_output / 'caption_model.json').read_text(encoding='utf-8'))
    if metadata.get('fingerprint') != fingerprint(CAPTION_4B):
        raise ValueError('Kaggle output model does not match Qwen 4B')
    if (vectors.shape != (5000, DIMENSION) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)):
        raise ValueError('Invalid embedding matrix')
    client = QdrantClient(path=str(index_path))
    try:
        client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=DIMENSION, distance=models.Distance.COSINE))
        for start in range(0, len(rows), 128):
            client.upsert(COLLECTION, [
                models.PointStruct(id=i, vector=vectors[i].tolist(), payload=rows[i])
                for i in range(start, min(start + 128, len(rows)))
            ])
        if client.count(COLLECTION, exact=True).count != len(rows):
            raise ValueError('Caption index count mismatch')
    finally:
        client.close()
    (index_path / 'ready').touch()


if __name__ == '__main__':
    build(Path(sys.argv[1]), INDEX, Path(sys.argv[2]))
