"""Caption Batch2 and Batch3 through the signed-in Codex CLI."""
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image

from common import atomic_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'output'


def main():
    prompt = (HERE / 'caption_prompt.txt').read_text(encoding='utf-8')
    child_env = {key: value for key, value in os.environ.items()
                 if key != 'CODEX_THREAD_ID'}
    with tempfile.TemporaryDirectory() as tmp:
        reply = Path(tmp) / 'reply.json'
        schema = Path(tmp) / 'schema.json'
        schema.write_text(json.dumps({
            'type': 'object', 'additionalProperties': False, 'required': ['captions'],
            'properties': {'captions': {'type': 'array', 'items': {
                'type': 'object', 'required': ['imageID', 'caption'], 'additionalProperties': False,
                'properties': {'imageID': {'type': 'string'}, 'caption': {'type': 'string'}},
            }}},
        }), encoding='utf-8')
        for batch in (2, 3):
            with (OUT / f'caption_batch{batch}_manifest.csv').open(encoding='utf-8-sig', newline='') as file:
                rows = list(csv.DictReader(file))
            output = OUT / f'caption_batch{batch}_sol.json'
            saved = json.loads(output.read_text(encoding='utf-8-sig')) if output.exists() else []
            captions = {row['imageID']: row for row in saved}
            pending = [row for row in rows if row['imageID'] not in captions]
            for start in range(0, len(pending), 4):
                group = pending[start:start + 4]
                command = ['codex', 'exec', '--ephemeral', '--ignore-user-config',
                           '--sandbox', 'read-only', '--skip-git-repo-check',
                           '-m', 'gpt-6.2-sol', '-c', 'model_reasoning_effort="low"',
                           '--output-schema', str(schema), '-o', str(reply)]
                for row in group:
                    command.extend(['-i', str(ROOT / row['path'])])
                ids = [row['imageID'] for row in group]
                instruction = prompt + '\n\nMỗi ảnh đính kèm ứng với một ID, theo đúng thứ tự: ' + ', '.join(ids)
                instruction += '\nChỉ đọc ảnh đã đính kèm và trả JSON theo schema. Không gọi công cụ.'
                completed = subprocess.run(command + ['-'], input=instruction,
                                           encoding='utf-8', capture_output=True,
                                           env=child_env, cwd=tmp, timeout=300)
                if completed.returncode:
                    raise SystemExit(completed.stderr[-2000:])
                result = json.loads(reply.read_text(encoding='utf-8'))['captions']
                if len(result) != len(ids) or {r['imageID'] for r in result} != set(ids) or any(
                    not isinstance(r['caption'], str) or not r['caption'].strip() for r in result
                ):
                    raise SystemExit(f'Invalid caption response for {ids}')
                captions.update((row['imageID'], row) for row in result)
                atomic_json(output, [captions[row['imageID']] for row in rows if row['imageID'] in captions])
                print(f'Batch{batch}: {len(captions)}/{len(rows)}', flush=True)


if __name__ == '__main__':
    main()
