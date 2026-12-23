"""Bảng kết quả thi đấu, từ log DRES và bảng điểm (hai tệp này không nằm trong repo).

python evaluation/contest.py "log cuoc thi/Thi Chinh Thuc.json" "log cuoc thi/scores-Thi Chinh Thuc (1).csv"
"""
import collections
import csv
import json
import sys
from pathlib import Path

TEAM = 'ChickenGuy'


def main(log_path, score_path):
    log = json.loads(Path(log_path).read_text(encoding='utf-8-sig'))
    names = {task['id']: task['name'] for task in log['template']['tasks']}
    scores = collections.defaultdict(dict)
    with open(score_path, encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            scores[row['task']][row['team']] = float(row['score'])
    teams = {team for by_team in scores.values() for team in by_team}
    average = {team: sum(s.get(team, 0) for s in scores.values()) / len(scores) for team in teams}
    ranking = sorted(average, key=average.get, reverse=True)
    print(f'{len(scores)} câu, {len(teams)} đội')
    for place, team in enumerate(ranking[:5], 1):
        print(place, team, f'{average[team]:.2f}')

    print('\nCâu | đội giải được | thời gian nộp đúng (s) | sai | điểm | hạng câu')
    solved = wrong_total = 0
    for task in log['tasks']:
        name = names[task['templateId']]
        mine = [s for s in task['submissions'] if s['teamName'] == TEAM]
        status = lambda s: s['answers'][0].get('status') or s.get('status')
        right = [s for s in mine if status(s) == 'CORRECT']
        wrong = sum(status(s) == 'WRONG' for s in mine)
        seconds = f"{(int(right[0]['timestamp']) - int(task['started'])) / 1000:.1f}" if right else '--'
        points = scores[name].get(TEAM, 0)
        place = 1 + sum(other > points for other in scores[name].values()) if points else '--'
        solved += bool(right)
        wrong_total += wrong
        correct = {s['teamName'] for s in task['submissions'] if status(s) == 'CORRECT'}
        print(name, f'{len(correct)}/{len(teams)}', seconds, wrong, f'{points:.1f}', place)
    print(f'\n{TEAM}: giải được {solved}/{len(scores)}, {wrong_total} lượt sai, hạng {ranking.index(TEAM) + 1}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
