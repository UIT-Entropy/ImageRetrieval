"""Độ trễ phản hồi của tác tử trong lúc thi (bảng độ trễ trong báo cáo).

results/agent_turns.json chỉ chứa thời lượng và số lời gọi công cụ của từng lượt, trích từ
nhật ký phiên Claude Code. Nhật ký gốc là hội thoại riêng tư nên không nằm trong repo.

python evaluation/agent_latency.py
"""
import json
import statistics
from pathlib import Path


def main():
    turns = json.loads((Path(__file__).with_name('results') / 'agent_turns.json').read_text(encoding='utf-8'))
    groups = [('Trả lời ngay, không dùng công cụ', lambda t: not t['tool_calls']),
              ('Có tìm kiếm và xem ảnh', lambda t: t['image_reads']),
              ('Tất cả', lambda t: True)]
    print('Loại lượt | số lượt | trung vị | trung bình | P90 | lớn nhất (giây)')
    for label, keep in groups:
        d = sorted(t['seconds'] for t in turns if keep(t))
        print(label, len(d), f'{statistics.median(d):.1f}', f'{statistics.mean(d):.1f}',
              f'{d[int(0.9 * (len(d) - 1))]:.1f}', f'{d[-1]:.1f}')


if __name__ == '__main__':
    main()
