import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,io,zipfile,json,hashlib,platform,operator,functools,itertools,time
from pathlib import Path
import numpy as np,scipy
from scipy.optimize import minimize
from fermion import make_generator,state_and_gradient
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
def check(x,msg):
    if not x:raise ValueError(msg)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,d):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,default=lambda x:x.tolist()))
    tmp.replace(f)
def read(f):return json.loads(f.read_text())
def fit(h,G,ids,starts):
    gens=[G[i] for i in ids]
    def obj(x):return state_and_gradient(x,h,gens,0)[:2]
    runs=[]
    for x in starts:
        z=minimize(obj,x,jac=True,method='BFGS',options=dict(gtol=1e-9,maxiter=600))
        runs.append(dict(E=z.fun,theta=z.x,grad=max(abs(z.jac)),message=str(z.message),success=bool(z.success),evals=z.nfev))
    q=min(runs,key=lambda x:x['E'])
    return dict(ids=ids,runs=runs,E=q['E'],grad=q['grad'],theta=q['theta'],evals=sum(x['evals'] for x in runs))

def prepare(name):
    with zipfile.ZipFile(root/'stage2d3_full.zip') as z:
        d=json.loads(z.read(name+'.json'))
        mats=[np.load(io.BytesIO(z.read(f'{name}_{r}.npy'))) for r in d['tests']]
        refs=[json.loads(z.read(f'{name}_{r}.json')) for r in d['tests']]
    n=len(d['labels'])
    strings=sorted((1<<i)+(1<<j) for i,j in itertools.combinations(range(n),2))
    bits=[i|(j<<n) for i in strings for j in strings]
    G=[make_generator(e,bits) for e in d['pool']]
    labels=d['audits'][0]['labels'][-n:]
    check(all(x in [0,5,6,7] for x in labels),'unrecognized irreps')
    sym=[functools.reduce(operator.xor,[labels[i] for i in range(n) for j in [i,i+n] if b>>j&1],0) for b in bits]
    allowed=[]
    for i,g in enumerate(G):
        sector={sym[a]^sym[b] for a,b in zip(g.source,g.target)}
        check(len(sector)==1,'generator irrep')
        if sector=={0}:allowed.append(i)
    for h,x in zip(mats,refs):
        check(np.max(abs(h[np.not_equal.outer(sym,sym)]))<1e-9,'sector mixing')
        check(abs(np.linalg.eigvalsh(h)[0]-x['exact'])<1e-10,'FCI')
    blocks=[];scores=[]
    for j,b in enumerate(d['blocks']):
        t=sorted(set(b)&set(allowed))
        if t:
            blocks.append(t)
            scores.append([v[j] for v in d['scores']])
    check(len(allowed)==(14 if n==4 else 18),'allowed')
    scores=np.array(scores)
    plans={}
    for key,s in [('RMS',np.sqrt((scores**2).mean(axis=1))),('single',scores[:,0])]:
        mask=0;plans[key]=[]
        for i in sorted(range(len(s)),key=lambda i:(-round(s[i],12),blocks[i])):
            mask|=1<<i
            plans[key].append(mask)
    return dict(name=name,blocks=blocks,scores=scores.tolist(),plans=plans,tests=d['tests'],
                allowed=allowed,strict=d['strict_eligible']),G,mats,refs
def ids(p,mask):
    return sorted(i for j,b in enumerate(p['blocks']) if mask>>j&1 for i in b)
def masks(p,full):
    return list(range(1,2**len(p['blocks']))) if full else sorted(set([1]+p['plans']['RMS']))
def init():
    global data
    data={n:prepare(n) for n in ('H4','BeH2')}
def work(task):
    name,mask,full,f=task
    p,G,mats,refs=data[name]
    subset=ids(p,mask)
    x=np.random.default_rng(20261215).normal(0,.04,len(G))[subset]
    rows=[]
    for h,ref in zip(mats if full else mats[:1],refs):
        t=time.perf_counter()
        a=fit(h,G,subset,[0*x,x,-x])
        a.update(seconds=time.perf_counter()-t,err=1000*(a['E']-ref['exact']))
        check(a['err']>=-1e-6,'variational')
        rows.append(a)
    save(f,rows)
    return mask

def main(mode,jobs):
    check(mode in ['full','smoke'],'mode')
    full=mode=='full'
    out=root/('stage2d4_'+mode)
    out.mkdir(exist_ok=True)
    hashes={k:sha(root/k) for k in ('stage2d4.py','fermion.py','stage2d3_full.zip','exploratory_full.json')}
    check(hashes['stage2d3_full.zip']=='4aaddfd683cf2b03a7b9c7e18711f3939775180a5d0654cb7fd2304c5fc266a9' and hashes['exploratory_full.json']=='da624d10d4ff849b040cf95e10cd4686d489a26c5f7fee40d7983df91d8efeed','inputs changed')
    init()
    proto=dict(mode=mode,hashes=hashes,env=[sys.version,platform.platform(),np.__version__,scipy.__version__],
               plans={k:v[0] for k,v in data.items()},primary='max error mHa across five points; tie 1e-6 mHa')
    lock=out/'protocol.json'
    if lock.exists():check(read(lock)==proto,'protocol changed; use clean extraction')
    else:
        check(not list(out.iterdir()),'unlocked directory')
        save(lock,proto)
    tasks=[(name,m,full,out/f'{name}_{m}.json') for name,p in proto['plans'].items() for m in masks(p,full)]
    todo=[t for t in tasks if not t[-1].exists()]
    print('Locked',sha(lock),'remaining',len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=init) as pool:
        for j,_ in enumerate(pool.map(work,todo),1):
            if j%25==0:print(j,'of',len(todo),flush=True)
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in [lock]+[t[-1] for t in tasks]:z.write(f,f.name)
    print('Complete',out.with_suffix('.zip'))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 4)

