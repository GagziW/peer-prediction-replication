"""Execute the offline supplement from an extracted, checksummed archive."""
from pathlib import Path
import hashlib
import sys
import csv
import subprocess
import math
import json

root = Path(__file__).resolve().parent
out = Path(sys.argv[1] if len(sys.argv)>1 else 'replay-output').resolve()
if sys.version_info[:2] != (3, 11) or not __debug__:
    raise RuntimeError('Use Python 3.11 with assertions enabled')
for line in (root/'SHA256SUMS').read_text().splitlines():
    digest, filename = line.split('  ',1)
    if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=digest:
        raise ValueError(f'Checksum failed: {filename}')
out.mkdir(parents=True,exist_ok=False)
def run(*args):
    subprocess.run([sys.executable,*args], cwd=root,check=True)
run('-m','joint.verify_live','live')
run('-m','joint.run','--data','data','--out',str(out),'--seed','42')
run('-m','joint.stream','--live','live','--out',str(out),'--seed','42')
for name in ['sparse','reference']:
    run('-m','joint.'+name,'--data','data','--out',str(out),'--seed','42')
for name in ['audit_live','analysis','live_breakdown']:
    run('-m','joint.'+name,'--data','prospective','--out',str(out),'--seed','42')
for module,folder in [('cap_audit','cap'),('identity_audit','identity')]:
    run('-m','joint.'+module,'--data',folder,'--out',str(out),'--seed','42')
run('-m','joint.service_diagnostic','--cap','cap','--live','identity','--out',str(out),'--seed','42')
run('-m','joint.sensitivity','--data','cap','--out',str(out),'--seed','42')
def load(name):
    return json.loads((root/name).read_text())
panel = load('cap/panel_lock.json')
controls = load('identity/control_lock.json')
assert panel['available_units']==controls['available_units']
assert panel['booked_units']+controls['total_booked_units']+controls['unallocated_units']==1778374901
import gzip
cap_items = json.loads(gzip.decompress((root/'cap/panel.json.gz').read_bytes()))['tasks']
live_items = load('identity/assignments.json')
earlier = load('prospective/assignments.json')
for k in ('hash','id'):
    ids = {x[k] for x in cap_items}
    ids2 = {x[k] for x in live_items}
    assert ids.isdisjoint(ids2)
    assert (ids|ids2).isdisjoint(x[k if k=='hash' else 'item_id'] for x in earlier)
def eq(x,y):
    if x==y:
        return True
    try:
        return math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=1e-9)
    except (ValueError,TypeError):
        return False

def verify_csv(name):
    with (root/'expected'/name).open() as f, (out/name).open() as g:
        ref,got=list(csv.reader(f)),list(csv.reader(g))
        assert len(ref)==len(got),name
        for line,(u,v) in enumerate(zip(ref,got),1):
            assert len(u)==len(v) and all(eq(x,y) for x,y in zip(u,v)), (name,line,u,v)
tables = ['selected.csv','learning_summary.csv','coded_summary.csv','anchor_summary.csv',
             'anchor_by_model.csv','anchor_margins.csv','weighted_summary.csv','weight_quality.csv','weight_thresholds.csv',
             'stream_summary.csv','stream_contrasts.csv','stream_baseline.csv','stream_endpoints.csv',
             'sparse_summary.csv','sparse_minimum.csv','sparse_paired.csv','sparse_endpoints.csv',
             'reference_thresholds.csv','live_summary.csv','live_deltas.csv','live_workloads.csv','live_meter.csv',
             'cap_fallback.csv','identity_reservations.csv','cap_meter.csv','cap_policies.csv','cap_effects.csv','cap_game.csv','identity_controls.csv',
             'identity_summary.csv','identity_workloads.csv','sensitivity.csv']
for name in tables:
    verify_csv(name)

def verify_sensitivity():
    from joint.sensitivity import ALLOWANCE
    assert ALLOWANCE == load('identity/protocol.json')['units']
    with (out/'cap_policies.csv').open() as f:
        baseline = {(x['cap'], x['start'], x['arm']): x for x in csv.DictReader(f)
                    if x['panel']=='core' and x['start'] in ('identity','near_pairs')}
    with (out/'cap_fallback.csv').open() as f:
        stopped = {(x['arm'], int(x['workload'])): x for x in csv.DictReader(f)
                   if x['mode'] in ('stop','direct')}
    with (out/'sensitivity.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==88 and len(baseline)==16 and len(stopped)==36
    for row in rows:
        credit = [float(row[f'credit_{w}']) for w in range(12)]
        assert eq(sum(credit)/576, row['accuracy'])
        assert sum(credit) <= int(row['served']) <= 576
        if (row['menu'], row['reward'], row['all_checked']) != ('unrestricted','32','False'):
            continue
        key = row['cap'], row['start'], row['arm']
        if row['budgeted']=='False':
            # Compare the original full paths to the independent panel summary.
            ref = baseline.pop(key)
            for col, field in [('accuracy','accuracy'),('replay_usd','usd'),
                               ('high_count','high'),('served','questions')]:
                assert eq(row[col],ref[field]), (key,col)
            assert eq(float(row['ktok_per_assignment'])*576,ref['ktok']), key
        elif key[:2]==('long','identity') and key[2] in ('private','ordinary','minimum'):
            # The service diagnostic simulates stopping directly, one batch at a time.
            runs = [stopped.pop((key[2],w)) for w in range(12)]
            assert all(2*c == int(x['half_points']) for c,x in zip(credit,runs)), key
            assert sum(int(x['served']) for x in runs)==int(row['served']), key
            assert eq(math.fsum(float(x['usd']) for x in runs),row['replay_usd']), key
    assert not baseline and not stopped
verify_sensitivity()
assert json.loads((out/'checks.json').read_text())['status']=='passed'
assert (out/'intervention_table.tex').read_bytes()==(root/'expected/intervention_table.tex').read_bytes()
ref = json.loads((root/'expected/reference_audit.json').read_text())
got = json.loads((out/'reference_audit.json').read_text())
for key in ('valid','attempts','metered','input_sha256','input_tokens','output_tokens','sum_usd'):
    assert eq(ref[key],got[key]),key
for block in ('private_band','post_hoc_completion'):
    for key,v in ref[block].items():
        assert eq(v,got[block][key]),key
assert json.loads((out/'live_breakdown.json').read_text())==json.loads((root/'expected/live_breakdown.json').read_text())
stats = json.loads((out/'live_stats.json').read_text())
assert stats==json.loads((root/'expected/live_stats.json').read_text())
for f in ('cap_test.json','identity_stats.json'):
    assert load('expected/'+f)==json.loads((out/f).read_text()),f
print(f'Verified {len(tables)} CSV tables, numerical analyses, two live trials and matched cap experiment.')
print('GPQA uses separate restricted input. See README.md.')
