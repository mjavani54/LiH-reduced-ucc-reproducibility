"""Offline checks of supplied records, not a new electronic-structure run."""
from pathlib import Path
import hashlib,json,zipfile,io,csv,statistics
P=Path(__file__).resolve().parent
def check(ok,why):
    if not ok: raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def rec(t,k):
    with zipfile.ZipFile(P/'upload'/(t+'_full.zip')) as f:return json.loads(f.read(k+'.json'))
def rows(t):
    with (P/'Stage5C_figures'/(t+'.csv')).open() as f:return list(csv.DictReader(f))
if __name__=='__main__':
    if (P/'SHA256SUMS').exists():
        for line in (P/'SHA256SUMS').read_text().splitlines():
            code,name=line.split('  ',1)
            check(sha((P/name).read_bytes())==code,name)
    a=rec('results','summary')
    check(len(set(a['0']['ids'])&set(a['2']['ids']))==41,'direct')
    for j,k in [('0','raw'),('2','zero')]:
        for x,y in zip(a[j]['by_bond'],rows('direct'),strict=True):
            check(x['bond']==float(y['R']) and abs(x['error_Ha']*1000-float(y[k]))<1e-12,k)
    b=rec('stage2d2','results')
    for k in ('A38','B40'):
        for x,y in zip(b[k]['rows'],rows('validation'),strict=True):
            check(x['R']==float(y['R']) and abs(1000*x['error']-float(y[k]))<1e-12,k)
    for k,n in [('A38',8),('B40',2)]:
        check(sum(float(r[k])<=.05 for r in rows('validation'))==n,k)
    for r in rows('interaction'):
        v=[next(x['error']*1000 for x in b['mechanism']['mix_'+str(int(r['mask'])+i)]['rows'] if x['R']==float(r['R'])) for i in range(4)]
        t=v[3]-v[2]-v[1]+v[0]
        check(t<0 and abs(t-float(r['contrast']))<1e-12,'contrast')
    for s,n in [('H4',10),('BeH2',12)]:
        p=rec('stage2d4','protocol')['plans'][s]
        v=[rec('stage2d4',s+'_'+str(i)) for i in p['plans']['RMS']]
        w=next(x for x in v if len(x[0]['ids'])==n)
        for i,r in enumerate(p['tests']):
            y=next(x for x in rows('controls') if x['system']==s and float(x['R'])==r)
            f=rec('stage2d3',s+'_'+str(r))
            for label,val in [('full',f['fixed']['full']['E']),('ranked',w[i]['E']),('symmetry',v[-1][i]['E'])]:
                check(abs(1000*(val-f['exact'])-float(y[label]))<1e-9,label)
    orders=rec('stage3a','protocol')['plans']
    check(sum(len(p['orders']) for p in orders.values())==77,'orders')
    for k,p in orders.items():
        ee=[min(y['E'] for y in rec('stage3a',k+'_'+x)) for x in p['orders']]
        print(k,'order range, mHa',1000*(max(ee)-min(ee)))
    for tol in [1.6,.05]:
        times=[]
        for i in range(3):
            z=rec('stage3b','LiH_'+str(i)); a=[next(q for q in r['data']['adapt']['path'] if abs(q['E']-r['exact'])*1000<=tol) for r in z['rows']]
            times.append([sum(x['elapsed'] for x in a)]+[z['cost']['anchor']['total']+z['cost']['score']+sum(r['data']['rank']['runs'][j]['elapsed'] for r in z['rows']) for j in (0,2)])
            if tol==1.6:check(sum(q['pool'] for q in a)==9071 and sum(q['total_calls'] for q in a)==3464,'work')
        print(tol,'median seconds ADAPT, one start, three starts',list(map(statistics.median,zip(*times))))
    with zipfile.ZipFile(P/'upload/Stage3C_WSL_results.zip') as f:
        for v in ['2.5.2','2.6.3']:
            data=list(csv.DictReader(io.StringIO(f.read(v+'/full_'+v+'_paired.csv').decode())))
            vals={(r['name'],r['top'],r['seed']):(r['rank_cx'],r['adapt_cx']) for r in data if r['system']=='LiH' and r['level']=='3'}
            check(len(vals)==144,'compiler records')
            for r in rows('cx'):
                if r['version']==v:check(vals[r['case'],r['topology'],r['seed']]==(r['fixed'],r['adapt']),'CX')
    chem=[r for r in rows('cx') if r['threshold']=='chem']
    check(len(chem)==144 and all(int(r['fixed'])>int(r['adapt']) for r in chem),'CX count')
    print('Record checks passed.')
