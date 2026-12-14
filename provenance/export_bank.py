"""Export just the two analysis splits from the September ICLR ledger, read-only."""
import argparse
import hashlib
import sqlite3
import json
import gzip
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    base = args.study
    def read(name):
        return json.loads((base / (name+'.json')).read_text())

    tasks, roster = read('tasks'), read('roster')
    rev = read('freeze_manifest')['dataset_revision']
    assert rev == 'b189ec765aa7ed75c8acfea42df31fdae71f97be'
    split = {s: [t for t in tasks if t['split'] == s][:n]
             for s, n in [('calibration', 252), ('confirmation', 182)]}
    model_id = {m['name']: i for i, m in enumerate(roster)}
    task_id = {t['hash']:i for entries in split.values() for i,t in enumerate(entries)}
    assert len(task_id) == 434
    data = dict(revision=rev, seed=42, models=list(model_id),
                settings=[[a['name'] for a in m['actions']] for m in roster])
    uri = (base/'spend.sqlite3').resolve().as_uri()+'?mode=ro&immutable=1'
    with sqlite3.connect(uri, uri=True) as db:
        for s, entries in split.items():
            raw = db.execute('select record from calls where stage = ? order by id', (s,))
            keys = {t['hash'] for t in entries}
            records = []
            for (record,) in raw:
                row = json.loads(record)
                assert row['task_hash'] in keys
                lower, upper = row['cost_lower_ktok'], row['cost_upper_ktok']
                if row['input_tokens'] is not None and row['output_tokens'] is not None:
                    upper = lower = (row['input_tokens'] + row['output_tokens'])/1000
                records.append([model_id[row['model']], row['action_index'], row['generation'],
                                task_id[row['task_hash']], row['answer'], upper, lower])
            assert len(records) == len(entries)*40
            data[s] = dict(subject=[t['category'] for t in entries], calls=sorted(records))
    args.out.mkdir(exist_ok=True, parents=True)
    labels = read('evaluation_labels')
    y = [labels[t['hash']] for t in split['confirmation']]
    for name,obj in [('bank',data),('evaluation',y)]:
        payload = json.dumps(obj,sort_keys=True,separators=(',',':')).encode()
        with (args.out/(name+'.json.gz')).open('wb') as f:
            with gzip.GzipFile(fileobj=f, mode='wb',mtime=0,filename='') as stream:
                stream.write(payload)
        print(name, hashlib.sha256(payload).hexdigest())


if __name__ == '__main__':
    main()
