"""Verify fit records and summarize all rankings without using optimizer success as a gate."""
import hashlib,json,sys,zipfile,statistics
from pathlib import Path
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('stage2d1_full.zip'))
def check(ok):
    if not ok:raise ValueError('Archive check failed')
def get(n):return json.loads(z.read(n+'.json'))
check(z.testzip() is None)
p=get('freeze')
s=get('stats')
check(s['freeze']==hashlib.sha256(z.read('freeze.json')).hexdigest())
full=get('environment')['mode']=='full'
check(len(p['fresh'])==(8 if full else 1) and len(p['known'])==(16 if full else 1))
res={}
fits={}
for i,pair in enumerate(get('results')):
    ids=tuple(pair['known']['ids'])
    check(ids not in res)
    res[ids]=(i,pair)
    for group in ('known','fresh'):
        item=pair[group]
        check(tuple(item['ids'])==ids and [x['R'] for x in item['rows']]==p[group])
        for x in item['rows']:
            key=x['matrix_and_ids']
            f=get('fit_'+key)
            check(key not in fits and tuple(f['ids'])==ids and f['R']==x['R'] and len(f['runs'])==3)
            fits[key]=f
            best=min(f['runs'],key=lambda y:y['energy_total_ha'])
            check(abs(best['energy_total_ha']-f['exact'])==x['error'] and
                  best['gradient_infinity_norm']==x['gradient'] and best['optimizer_success']==x['success'])
        check(item['worst_Ha']==max(x['error'] for x in item['rows']))
        check(item['max_gradient']==max(x['gradient'] for x in item['rows']))
        check(item['passed']==(item['worst_Ha']<=.0016 and item['max_gradient']<=1e-7))
check(len(fits)==s['fits'] and len(fits)*3==s['starts'] and sum(not x['success'] for x in fits.values())==s['warnings'])
check(set(res)=={tuple(x['ids']) for x in p['plans']} and len(p['plans'])==38)
print('FULL' if full else 'SMOKE ONLY',s)
print('method anchors | set,size | known,new worst mHa | joint pass')
groups={}
for x in p['plans']:
    ids=p['rankings'][0]['path'][0].copy()
    for score,block in x['order']:
        if len(ids)+len(block)>40:break
        ids=sorted(ids+block)
    check(ids==x['ids'])
    i,pair=res[tuple(ids)]
    a,b=pair['known'],pair['fresh']
    ok=a['passed'] and b['passed']
    print(x['method'],x['anchors'],i,len(ids),round(a['worst_Ha']*1000,7),round(b['worst_Ha']*1000,7),ok)
    groups.setdefault((len(x['anchors']),x['method']),[]).append((i,ok,b['worst_Ha']*1000))
for k,v in groups.items():
    print(k,'unique',len(set(i for i,_,_ in v)),'passes',sum(t for _,t,_ in v),'/',len(v),
          'median and worst new mHa',statistics.median(e for _,_,e in v),max(e for _,_,e in v))
print('Gradient violations',sum(x['gradient']>1e-7 for x in fits.values()))
