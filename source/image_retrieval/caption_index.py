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
from scene_query import CAPTION_SUBJECT, SCENE

DIMENSION = MODELS[CAPTION_4B]['dimension']
COLLECTION = 'captions_qwen4b'
HERE = Path(__file__).resolve().parent
INDEX = HERE / 'output' / 'caption-qdrant-qwen4b'


POSITION_CUES = {
    'bếp nấu': r'\b(?:trước|cạnh|sát|gần) (?:nửa (?:trái|phải) (?:của )?|phần giữa (?:của )?|mặt )?bếp nấu\b',
    'bồn rửa': r'\b(?:ở|tại|trước|cạnh|sát|gần|ngay|mép|góc) (?:mép |cạnh |góc )?bồn rửa\b',
    'đầu đảo': r'\b(?:ở|tại|trước|cạnh|sát|gần|ngay) (?:phía )?đầu(?: gần| xa| trái| phải)?(?: của)? đảo\b',
    'mép đảo': r'\b(?:ở|tại|cạnh|sát|gần|ngay|dọc) (?:mép|cạnh) (?:trái |phải )?(?:của )?đảo\b',
    'lối đảo tủ lạnh': r'\b(?:lối|đường đi) giữa (?=[^,.!?;]{0,60}\bđảo\b)(?=[^,.!?;]{0,60}\btủ lạnh\b)',
    'tủ lạnh': r'\b(?:ở khu|trước|cạnh|sát|gần) (?:cửa |cánh cửa )?tủ lạnh\b',
    'cạnh sofa': r'\b(?:cạnh|sát|gần|bên) (?:đầu |lưng )?sofa\b',
    'sau sofa': r'\b(?:phía )?sau (?:lưng |đầu (?:trái |phải )?)?sofa\b',
    'trên sofa': r'\b(?:ngồi|nằm) (?:thấp )?(?:trên|ở) (?:ghế )?sofa\b',
    'thùng rác': r'\b(?:cạnh|sát|gần|bên trái|bên phải) (?:(?:hai|dãy) )?thùng rác\b',
    'góc dưới trái': r'\b(?:ở|tại|sát|ngay) (?:góc dưới bên trái|góc trái tiền cảnh)\b',
}
POSITION_CUES = {name: re.compile(pattern) for name, pattern in POSITION_CUES.items()}
ACTION = re.compile(r'^(?:cầm |xem điện thoại\b|rửa tay\b|quay lưng\b|ngồi trên\b|bước )')


def person_match(weights, total, block, locations, apparel, actions):
    matching = weights.keys() & block
    score = sum(weights[phrase] for phrase in matching) / total
    if locations and apparel and actions:
        if locations & matching and apparel & matching and actions & matching:
            return 0.82 * score + 0.18
        if not locations & matching and any(tag.startswith('vị trí:') for tag in block):
            return 0.8 * score
    return score


def phrases(text):
    text = re.sub(r'camera (?:gắn |đeo |ở |trên |trước )+(?:trán|đầu)', 'camera gắn trán', text.casefold())
    text = re.sub(r'\b(?:một chiếc|màu)\b', ' ', text)
    text = ' '.join(text.split())
    text = re.sub(r'\b(?:máy quay|camera) (?:nhỏ )?(?:gắn )?(?:ở |trên |trước )?(?:trán|đầu)\b', 'camera gắn trán', text)
    text = re.sub(r'\b(?:xem|nhìn (?:xuống |vào )?|bấm|dùng|sử dụng)\s+(?:chiếc )?điện thoại\b', 'xem điện thoại', text)
    text = re.sub(r'\b(?:ca[ -]?rô|caro)\b', 'ca rô', text)
    text = re.sub(r'\bthớt (?:đỏ cam|đỏ|cam)\b', 'thớt đỏ cam', text)
    result = {'vị trí:' + name for name, pattern in POSITION_CUES.items() if pattern.search(text)}
    for sentence in re.split(r'[.!?;\n]+', text):
        colors = r'xanh|xám|đen|trắng|đỏ|cam|vàng|nâu|kem|hồng|tím'
        striped = re.search(
            rf'\báo (len|thun|sơ mi)\b.{{0,80}}?\bsọc\b(?: ngang)?(?: ({colors}) (?:và )?({colors})\b)?',
            sentence,
        )
        if striped:
            pattern = 'sọc áo ' + striped[1]
            result.add(pattern)
            if striped[2]:
                result.add(pattern + ' ' + ' '.join(sorted(striped.group(2, 3))))
        for shirt in re.finditer(r'\b(?:áo|sơ mi)\s+(?:(?:sơ mi|thể thao|thun|len|khoác)\s+)?'
                                 r'(xanh(?: dương| lá)?|xám|đen|trắng|đỏ|cam|vàng|nâu|kem)\b', sentence):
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
        self.kitchen_people = {}
        self.frame_phrases = {}
        frequency = Counter()
        for row in rows:
            blocks = []
            kitchen_people = 0
            for sentence in re.split(r'(?<=[.!?;])\s+|\n+', row['caption']):
                # A location and a new person start a new block. Pronouns stay with their person.
                subject = CAPTION_SUBJECT.match(sentence.strip())
                if not blocks or subject:
                    blocks.append(set())
                    if subject and re.search(r'\b(?:bếp|bồn rửa|đảo|tủ lạnh|thùng rác)\b',
                                             subject.string[:subject.start(1)], re.I):
                        kitchen_people += 1
                blocks[-1].update(phrases(sentence))
            image_id = row['imageID']
            self.documents[image_id] = blocks
            self.kitchen_people[image_id] = kitchen_people
            self.frame_phrases[image_id] = set().union(*blocks)
            frequency.update(self.frame_phrases[image_id])
        self.weights = {p: math.log1p(len(self.documents) / count) for p, count in frequency.items()}

    def coverage(self, parts, image_ids, *, single_kitchen=False):
        signatures = []
        scene_signatures = []
        explicit_people = 0
        for part in parts:
            weights = {p: self.weights[p] * (3 if p.startswith(('cầm ', 'sọc áo ', 'vị trí:')) else 1)
                       for p in phrases(part) if p in self.weights}
            if weights:
                if SCENE.match(part):
                    scene_signatures.append((weights, sum(weights.values())))
                else:
                    signatures.append((weights, sum(weights.values())))
                    explicit_people += bool(re.match(r'một\s+người\b', part, re.I))
        if not signatures and not scene_signatures:
            return {}
        clothing = [{p for p in weights if re.fullmatch(r'áo (?:xanh|xám|đen|trắng|đỏ|cam|vàng|nâu)', p)}
                    for weights, _ in signatures]
        separate = len(signatures) == 2 and (
            explicit_people == 2 or (all(clothing) and clothing[0].isdisjoint(clothing[1]))
        )
        person_features = [
            (weights, total, {p for p in weights if p.startswith('vị trí:')},
             {p for p in weights if re.fullmatch(r'áo (?:xanh|xám|đen|trắng|đỏ|cam|vàng|nâu|kem)', p)}
             or {p for p in weights if p.startswith(('áo ', 'sơ mi ', 'sọc áo '))},
             {p for p in weights if ACTION.match(p)})
            for weights, total in signatures
        ]
        coverage = {}
        for image_id in image_ids:
            blocks = self.documents.get(image_id, [])
            scores = [[person_match(weights, total, block, locations, apparel, actions) for block in blocks]
                      for weights, total, locations, apparel, actions in person_features]
            if separate:
                # Either hint may go unmatched when the caption only describes one person.
                first, second = (row + [0.0] for row in scores)
                coverage[image_id] = max((0.5 * min(x, y) + 0.25 * (x + y)
                                          for i, x in enumerate(first) for j, y in enumerate(second)
                                          if i != j), default=0.0)
            elif scores:
                matched = [max(row, default=0.0) for row in scores]
                coverage[image_id] = 0.5 * min(matched) + 0.5 * sum(matched) / len(matched)
            score = coverage.get(image_id, 0.0)
            if scene_signatures:
                frame = self.frame_phrases.get(image_id, set())
                scene = sum(sum(weights[p] for p in weights.keys() & frame) / total
                            for weights, total in scene_signatures) / len(scene_signatures)
                score = 0.8 * score + 0.2 * scene if signatures else scene
            if single_kitchen and self.kitchen_people.get(image_id, 0) > 1:
                score *= 0.85
            coverage[image_id] = score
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

    def rank_events(self, events, image_ids):
        unique = list(dict.fromkeys(events))
        allowed = set(image_ids)
        rankings = {}
        with self.lock:
            for text, vector in zip(unique, self.encode_queries(unique)):
                points = self.client.query_points(
                    COLLECTION, query=vector, limit=5000, with_payload=['imageID'],
                ).points
                coverage = self.evidence.coverage([text], image_ids)
                rankings[text] = {p.payload['imageID']: p.score + 0.10 * coverage.get(p.payload['imageID'], 0)
                                  for p in points if p.payload['imageID'] in allowed}
        return [rankings[text] for text in events]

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
