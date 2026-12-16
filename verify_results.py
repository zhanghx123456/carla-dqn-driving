"""Check the recorded episodes and splits without CARLA, PyTorch or network access."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent / 'project' / 'results'

def rows(version, name):
    path = base / version / (name + '.jsonl')
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]

for version, n, scores in [('speed_v1',100,96), ('speed_v2',500,493)]:
    episodes = rows(version,'train')
    assert [r['episode'] for r in episodes] == list(range(1,n+1))
    assert sum(r['success'] for r in episodes) == scores
    print(version, scores, '/', n, 'updates', episodes[-1]['total_updates'])

val = rows('speed_v2','validation')
assert [e for e,_,_ in val] == list(range(25,501,25))
cases = [r for _,_,group in val for r in group]
assert len(cases)==300 and sum(r['success'] for r in cases)==293
step,stats,test = rows('speed_v2','test')[-1]
assert episodes[374]['total_updates']==step==28015
assert len(test)==15 and all(r['success'] and not r['collision'] for r in test)
groups = [{r['spawn'] for r in data} for data in (episodes,cases,test)]
assert list(map(len,groups)) == [24,5,5] and len(set.union(*groups))==34
assert len(rows('speed_v2','decisions'))==815
print('V2 test 15/15, mean intervention',format(stats['intervention'],'.2%'))

import hashlib
trial = Path(__file__).resolve().parent / 'trial' / 'models'
parts = sorted(trial.glob('dqn_best.pth.part??'))
assert len(parts)==7
assert hashlib.sha256(b''.join(p.read_bytes() for p in parts)).hexdigest() == '7ca3bbe8ee4c762ec6234eb5173a08158e9e8d7d5fc1e4d2cfdc9f52bbc312d9'
print('Trial inference checkpoint verified')
