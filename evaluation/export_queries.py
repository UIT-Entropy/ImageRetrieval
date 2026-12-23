"""Trích 16 đề KIS và nhãn liên quan (qrels) từ log DRES ra queries.json.

Log DRES chứa tài khoản của các đội khác nên không đưa vào repo; chỉ lưu phần đề và đáp án.
Chạy: python evaluation/export_queries.py "log cuoc thi/Thi Chinh Thuc.json"
"""
import json
import sys
from pathlib import Path


def main(log_path):
    log = json.loads(Path(log_path).read_text(encoding='utf-8-sig'))
    names = {task['id']: task['name'] for task in log['template']['tasks']}
    truth = {name: set() for name in names.values()}

    def collect(node, bag):
        if isinstance(node, dict):
            value = node.get('name') or node.get('mediaItemName')
            if isinstance(value, str) and value.startswith('day1_Kitchen_'):
                bag.add(value)
            for child in node.values():
                collect(child, bag)
        elif isinstance(node, list):
            for child in node:
                collect(child, bag)

    for task in log['template']['tasks']:
        collect(task.get('targets', []), truth[task['name']])
    for task in log['tasks']:
        for submission in task['submissions']:
            for answer in submission.get('answers', []):
                if (answer.get('status') or submission.get('status')) == 'CORRECT':
                    collect(answer, truth[names[task['templateId']]])
    queries = {task['name']: {'hints': [h['description'] for h in task['hints']],
                              'relevant': sorted(truth[task['name']])}
               for task in log['template']['tasks'] if task['name'].startswith('KIS')}
    out = Path(__file__).with_name('queries.json')
    out.write_text(json.dumps(queries, ensure_ascii=False, indent=1), encoding='utf-8')
    print(len(queries), 'truy vấn ->', out)


if __name__ == '__main__':
    main(sys.argv[1])
