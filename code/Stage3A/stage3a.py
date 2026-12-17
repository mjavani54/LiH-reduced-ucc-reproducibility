import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np, scipy, json, zipfile, hashlib, io, itertools, sys, platform
from pathlib import Path
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from fermion import make_generator,state_and_gradient
root=Path(__file__).resolve().parent
def check(x,msg):
    if not x:raise ValueError(msg)
def read(f):return json.loads((root/f).read_text())
def sha(f):return hashlib.sha256((root/f).read_bytes()).hexdigest()
def save(f,x):
    t=f.with_suffix('.tmp')
    t.write_text(json.dumps(x,allow_nan=False,default=lambda a:a.tolist()))
    t.replace(f)
def pool(n,e):
    occ=[s*n+i for s in (0,1) for i in range(e)]
    virt=sorted(set(range(n*2))-set(occ))
    return [(a,b) for k in [1,2] for a in itertools.combinations(occ,k)
            for b in itertools.combinations(virt,k) if sum(i>=n for i in a)==sum(i>=n for i in b)]
def engine(n,e):
    x=sorted(sum(1<<i for i in a) for a in itertools.combinations(range(n),e))
    bits=[i|(j<<n) for i in x for j in x]
    return [make_generator(q,bits) for q in pool(n,e)]
def build(full):
    global systems
    systems={}
    plans={}
    def add(name,r,h,G,ids,archives):
        key=f'{name}_{r}'
        systems[key]=(h,G)
        base=sorted(ids)
        check(len(set(ids))==len(ids),'duplicate')
        orders=dict(ascending=base)
        if 'adapt' in archives:orders['adapt']=ids
        if full:
            orders['reverse']=base[::-1]
            for i in range(2):orders['random'+str(i)]=np.random.default_rng(31000+i).permutation(base).tolist()
        seed=20261012+round(1000*r)+len(ids)
        rng=np.random.default_rng(seed)
        starts=[np.zeros(len(ids))]+[rng.normal(0,s,len(ids)) for s in [.1,.1,.35,.35]]
        w,v=np.linalg.eigh(h)
        saved={}
        for label,(theta,energy) in archives.items():
            e,g,y=state_and_gradient(theta,h,[G[i] for i in orders[label]],0)
            check(abs(e-energy)<1e-9,'archived energy '+key)
            saved[label]=dict(E=e,infidelity=max(0.,1-(y@v[:,0])**2),grad=max(abs(g)))
        plans[key]=dict(orders=orders,starts=[x.tolist() for x in starts[:5 if full else 1]],
                        exact=float(w[0]),gap=float(w[1]-w[0]),saved=saved)
    G=engine(10,1)
    partner=read('phase7d_frozen_confirmation_support.json')['variants'][2]['selected_global_uccsd_indices']
    main=read('main_and_holdout_support_results.json')
    with np.load(root/'benchmark_hamiltonians.npz') as mat:
        for a in read('adapt_vqe_final_supports.json'):
            r=a['bond_length_angstrom']
            if not full and r!=1.595:continue
            h=mat['h_'+format(r,'.6f').replace('.','_')]
            check(sorted(a['selected_ids'])==partner and len(partner)==47,'Partner mismatch')
            b=next(x for x in main if x['bond_length_angstrom']==r and x['operator_count']==47)
            add('LiH47',r,h,G,a['selected_ids'],dict(ascending=(json.loads(b['parameters_json']),b['energy_total_ha']),
                adapt=(a['parameters'],b['exact_total_energy_ha']+a['final_absolute_error_ha'])))
            add('LiH38',r,h,G,read('freeze.json')['plans']['A38'],{})
    with zipfile.ZipFile(root/'stage2d3_full.zip') as z:
        for name,n in [('H4',4),('BeH2',6)]:
            d=json.loads(z.read(name+'.json'))
            G=engine(n,2)
            check(json.loads(json.dumps(pool(n,2)))==d['pool'],'pool')
            for r in d['tests'] if full else d['tests'][-1:]:
                k=f'{name}_{r}'
                h=np.load(io.BytesIO(z.read(k+'.npy')))
                a=json.loads(z.read(k+'.json'))['adapt']['path'][-1]
                add(name,r,h,G,a['ids'],dict(adapt=(a['theta'],a['E'])))
    return plans

def fit(t):
    key,label,p,f=t
    h,G=systems[key]
    ids=p['orders'][label]
    gs=[G[i] for i in ids]
    def obj(x):return state_and_gradient(x,h,gs,0)[:2]
    runs=[]
    for init in p['starts']:
        x=np.array(init)[[sorted(ids).index(i) for i in ids]]
        a=minimize(obj,x,jac=True,method='L-BFGS-B',options=dict(ftol=1e-15,gtol=1e-10,maxiter=4000,maxls=100,maxcor=30))
        b=minimize(obj,a.x,jac=True,method='BFGS',options=dict(gtol=1e-10,maxiter=4000))
        best=min((a,b),key=lambda y:y.fun)
        e,g,v=state_and_gradient(best.x,h,gs,0)
        check(e>=p['exact']-1e-9,'variational')
        runs.append(dict(E=e,grad=max(abs(g)),theta=best.x,status=str(best.message),success=bool(best.success),
                         calls=a.nfev+b.nfev))
    save(f,runs)
def main(mode,jobs):
    check(mode in ('smoke','full'),'mode')
    out=root/('stage3a_'+mode)
    out.mkdir(exist_ok=True)
    plans=build(mode=='full')
    lock=dict(mode=mode,plans=plans,env=[sys.version,platform.platform(),np.__version__,scipy.__version__],
              hashes={f.name:sha(f) for f in root.iterdir() if f.suffix in ('.py','.json','.npz') or f.name=='stage2d3_full.zip'})
    file=out/'protocol.json'
    if file.exists():check(read(file)==lock,'changed environment or input')
    else:
        check(not list(out.iterdir()),'need empty folder')
        save(file,lock)
    tasks=[(k,l,p,out/(k+'_'+l+'.json')) for k,p in plans.items() for l in p['orders']]
    print(len(tasks),'cases',sha(file),flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=build,initargs=(mode=='full',)) as workers:
        for i,_ in enumerate(workers.map(fit,[t for t in tasks if not t[-1].exists()]),1):
            if i%5==0:print('completed',i,flush=True)
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in [file]+[t[-1] for t in tasks]:z.write(f,f.name)
    print('Complete',out.with_suffix('.zip'))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 3)

