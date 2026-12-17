"""Replay energies, summarize costs and run a separate post hoc BeH2 control."""
from stage2d3 import *
import io
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root/'stage2d3_full.zip')
def get(n):return json.loads(z.read(n+'.json'))
check(z.testzip() is None,'CRC')
p=get('protocol')
check(p['code']==sha(root/'stage2d3.py') and p['engine']==sha(root/'fermion.py'),'code mismatch')
print(p['mode'])
post={}
for name,n in [('H4',4),('BeH2',6)]:
    d=get(name)
    pool,G,blocks,targets=pool_for(n,d['labels'])
    plans=d['plans']
    scores0=np.array(d['scores'])
    rms=np.sqrt(np.mean(scores0**2,axis=0))
    check(prefix(rms,blocks,d['cap'])==plans['RMS'] and prefix(scores0[0],blocks,d['cap'])==plans['single'],'selection')
    keep=sorted(i for s,b in zip(rms,blocks) if round(s,12)>0 for i in b if i in plans['RMS'])
    print(name,'strict eligible',d['strict_eligible'],'same plans',plans['RMS']==plans['single'],'nonzero subset',len(keep))
    print('anchor seconds',get(name+'_cost'))
    for r in d['tests']:
        key=f'{name}_{r}'
        x=get(key)
        h=np.load(io.BytesIO(z.read(key+'.npy')))
        exact=np.linalg.eigvalsh(h)[0]
        check(abs(exact-x['exact'])<1e-10,'exact')
        ad=x['adapt']
        cases=x['fixed']
        for label,a in cases.items():check(a['ids']==plans[label],'membership')
        for a in list(cases.values())+ad['path']:
            for y in a['runs']:
                e,g,_=state_and_gradient(y['theta'],h,[G[i] for i in a['ids']],0)
                check(abs(e-y['E'])<1e-9 and abs(max(abs(g))-y['grad'])<1e-8,'fit replay')
            check(a['E']==min(y['E'] for y in a['runs']) and abs(a['err']-1000*(a['E']-exact))<1e-7,'best')
        first=next((len(y['ids']) for y in ad['path'] if y['err']<=1.6),None)
        print(name,r,'mHa RMS/single/full/ADAPT',*[round(y['err'],7) for y in [*cases.values(),ad['path'][-1]]],
              'ADAPT first <=1.6',first,'pool evals',ad['pool_evals'],'objective calls RMS/full/ADAPT',
              cases['RMS']['evals'],cases['full']['evals'],ad['evals'])
        if name=='BeH2':
            v=np.random.default_rng(20261215).normal(0,.04,len(G))[keep]
            a=fit(h,G,keep,[0*v,v,-v])
            a['error_mHa']=1000*(a['E']-exact)
            a['difference_from_full_Ha']=a['E']-cases['full']['E']
            post[key]=a
            print('Exploratory nonzero',len(keep),a['error_mHa'],a['difference_from_full_Ha'],a['grad'])
write(root/('exploratory_'+p['mode']+'.json'),post)
print('Replay complete')
