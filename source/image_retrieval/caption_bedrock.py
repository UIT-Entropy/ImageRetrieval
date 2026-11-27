"""Generate ten Castle5000 captions with Bedrock Qwen or Gemini Flash."""
import argparse
import base64
import os
from pathlib import Path
import time

from dotenv import load_dotenv
import pyarrow.parquet as pq
import requests

from common import atomic_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'qwen.qwen3-vl-235b-a22b'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=('bedrock', 'gemini'), default='bedrock')
    parser.add_argument('--reference', type=Path, help='JPEG showing the four standing zones')
    parser.add_argument('--ids', nargs='+', help='Specific image IDs to caption')
    args = parser.parse_args()
    load_dotenv(ROOT / '.env')
    gemini = args.provider == 'gemini'
    key_name = 'GEMINI_API_KEY' if gemini else 'AWS_BEARER_TOKEN_BEDROCK'
    key = os.environ.get(key_name)
    if not key:
        raise SystemExit(f'Set {key_name} in the environment or .env')
    data = Path(os.environ.get('IMAGE_DATA_DIR') or ROOT / 'data').resolve()
    artifacts = Path(os.environ.get('IMAGE_ARTIFACT_DIR') or HERE / 'output/image_retrieval_output')
    region = 'ap-southeast-2'
    url = f'https://bedrock-runtime.{region}.amazonaws.com/model/{MODEL}/converse'
    if gemini:
        model = os.getenv('GEMINI_CAPTION_MODEL', 'gemini-2.5-flash')
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
    prompt = (HERE / 'caption_prompt.txt').read_text(encoding='utf-8')
    rows = pq.read_table(artifacts / 'images.parquet',
                         columns=['imageID', 'day', 'hour', 'frame', 'original_path', 'path']).to_pylist()
    if len(rows) < 10:
        raise SystemExit('At least ten images are required')
    rows.sort(key=lambda row: (row['day'], row['hour'], row['frame']))
    if args.ids:
        by_id = {row['imageID']: row for row in rows}
        sample = [by_id[image_id] for image_id in args.ids]
    else:
        sample = [rows[i * (len(rows) - 1) // 9] for i in range(10)]
    output = HERE / ('output/caption_sample_gemini.json' if gemini else 'output/caption_sample.json')
    reference = None
    if args.reference:
        reference = base64.b64encode(args.reference.read_bytes()).decode('ascii')
        output = output.with_stem(output.stem + '_zones')
        prompt = (
            'Ảnh đính kèm thứ nhất là bản đồ tham chiếu của cùng góc camera. '
            'Ảnh thứ hai mới là frame cần caption. Bốn nhãn trên bản đồ là '
            '1 = phòng khách, 2 = khu bếp, 3 = đảo bếp/bồn rửa, 4 = tủ lạnh. '
            'Vùng màu là mốc gần đúng trên sàn. Đối chiếu điểm đặt chân hoặc vị trí '
            'ước lượng dưới thân từng người với mốc gần nhất. Nếu ở ranh giới, '
            'nêu hai mốc thực tế. Không tả ảnh bản đồ hay màu đánh dấu. '
            'Đếm từng người một lần, rồi rà xem mỗi người có một mốc vị trí cụ thể.\n\n'
            + prompt
        )
    captions = []
    next_request = 0
    with requests.Session() as session:
        if gemini:
            session.headers['x-goog-api-key'] = key
        else:
            session.headers['Authorization'] = f'Bearer {key}'
        for row in sample:
            paths = [(data / row[field]).resolve() for field in ('original_path', 'path')]
            path = next(p for p in paths if p.is_relative_to(data) and p.is_file())
            content = base64.b64encode(path.read_bytes()).decode('ascii')
            payload = {
                'messages': [{'role': 'user', 'content': [
                    {'image': {'format': 'jpeg', 'source': {'bytes': content}}},
                    {'text': prompt},
                ]}],
                'inferenceConfig': {'maxTokens': 4096, 'temperature': 0.1},
            }
            if gemini:
                payload = {
                    'contents': [{'parts': [
                        {'inline_data': {'mime_type': 'image/jpeg', 'data': content}},
                        {'text': prompt},
                    ]}],
                    'generationConfig': {'maxOutputTokens': 4096, 'temperature': 0.1},
                }
            if reference:
                if gemini:
                    payload['contents'][0]['parts'].insert(0, {
                        'inline_data': {'mime_type': 'image/jpeg', 'data': reference},
                    })
                else:
                    payload['messages'][0]['content'].insert(0, {
                        'image': {'format': 'jpeg', 'source': {'bytes': reference}},
                    })
            for attempt in range(3):
                time.sleep(max(0, next_request - time.monotonic()))
                next_request = time.monotonic() + (12.1 if gemini else 0.61)
                response = session.post(url, timeout=(15, 180), allow_redirects=False, json=payload)
                if response.status_code != 503 or attempt == 2:
                    break
                print(f'{args.provider} busy, retrying {row["imageID"]}', flush=True)
                next_request = max(next_request, time.monotonic() + 5 * (attempt + 1))
            if response.status_code != 200:
                raise SystemExit(f'{args.provider} HTTP {response.status_code} for {row["imageID"]}')
            result = response.json()
            if gemini:
                candidate = next(iter(result.get('candidates', [])), {})
                blocks = candidate.get('content', {}).get('parts', [])
                complete = candidate.get('finishReason') == 'STOP'
                usage = result.get('usageMetadata', {})
            else:
                blocks = result['output']['message']['content']
                complete = result.get('stopReason') == 'end_turn'
                usage = result.get('usage', {})
            caption = '\n'.join(block['text'] for block in blocks
                                if 'text' in block and not block.get('thought')).strip()
            if not caption or not complete:
                raise SystemExit(f'Empty or incomplete caption for {row["imageID"]}')
            captions.append({'imageID': row['imageID'], 'caption': caption})
            atomic_json(output, captions)
            print(f'{len(captions)}/{len(sample)} {row["imageID"]} {usage}', flush=True)


if __name__ == '__main__':
    main()
