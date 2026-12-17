"""Check archive and print selection and energy outcomes separately."""
import json,sys,zipfile,hashlib
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('stage2c_full.zip'))
def get(name):return json.loads(z.read(name+'.json'))
def check(x):
    if not x:raise RuntimeError('Incomplete or inconsistent results')
check(z.testzip() is None)
lock=get('freeze')
stats=get('stats')
check(stats['freeze']==hashlib.sha256(z.read('freeze.json')).hexdigest())
full=get('environment')['mode']=='full'
seen=set()
def verify(r):
    check(len(r['rows'])==(6 if r['label'].startswith('new_') else 16 if full else 1))
    for x in r['rows']:
        code=x['matrix_and_ids']
        f=get('fit_'+code)
        seen.add(code)
        check(f['ids']==r['ids'] and f['R']==x['R'] and len(f['runs'])==3)
        best=min(f['runs'],key=lambda y:y['energy_total_ha'])
        check(abs(best['energy_total_ha']-f['exact'])==x['error'] and best['gradient_infinity_norm']==x['gradient'])
    check(r['worst_Ha']==max(x['error'] for x in r['rows']))
    check(r['max_gradient']==max(x['gradient'] for x in r['rows']))
    check(r['passed']==(r['worst_Ha']<=.0016 and r['max_gradient']<=1e-7))
print('Detected:',lock['primary']['groups'],'Selected:',lock['chosen'])
s=get('sweep')
check(next(x['ids'] for x in s if x['passed'])==lock['chosen'])
for row in s+get('test')+get('sensitivity'):
    verify(row)
    print(row['label'],row['n'],'worst mHa',round(row['worst_Ha']*1000,7),'joint pass',row['passed'])
rows=get('rotations')
check(len(rows)==len(lock['transforms'])==(108 if full else 4))
print('Identical sets:',sum(r['ids']==lock['chosen'] for r in rows),'of',len(rows))
print('Identical paths:',sum(r['same_path'] for r in rows))
print('Changed block families:',sum(r['score_delta'] is None for r in rows))
print('Max comparable score drift:',max((r['score_delta'] for r in rows if r['score_delta'] is not None),default=None))
print('Baseline identical:',sum(r['control']==lock['control'] for r in rows))
for key in ['energy','baseline']:
    fits=[r[key] for r in rows if key in r]
    check(len(fits)==(12 if full else 3))
    for r in fits:verify(r)
    print(key,len(fits),'energy passes',sum(r['worst_Ha']<=.0016 for r in fits),'joint passes',sum(r['passed'] for r in fits),'worst mHa',1000*max(r['worst_Ha'] for r in fits))
check(len(seen)==stats['fits'])
print('Verified',stats)
