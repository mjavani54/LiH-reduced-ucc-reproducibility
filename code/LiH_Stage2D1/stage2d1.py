import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import json,sys,platform,hashlib,zipfile,time,argparse
from pathlib import Path
import numpy as np, scipy,pandas,pyscf
from subspace import ranking
from itertools import combinations
root=Path(__file__).resolve().parent
ext=root/'post_review_extension'
sys.path.insert(0,str(ext))
import lih_benchmark_extension as b

def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f): return json.loads(f.read_text())
def save(f,o):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(b.json_ready(o),indent=1,allow_nan=False))
    tmp.replace(f)
def check(x,msg):
    if not x: raise RuntimeError(msg)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['smoke','full'])
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    full=args.mode=='full'
    out=args.output or root/('stage2d1_'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    for name,h in read(root/'inputs.json').items():
        check(sha(root/name)==h,'Input changed: '+name)
    env=dict(mode=args.mode,system=platform.platform(),python=sys.version,
             versions={x.__name__:x.__version__ for x in (np,scipy,pandas,pyscf)},
             hashes={i:sha(root/i) for i in ('stage2d1.py','select_lih.py','subspace.py','inputs.json')})
    env['wsl']={f.name:sha(f) for f in (root/'wsl').iterdir() if f.suffix in ('.json','.npz')}
    ef=out/'environment.json'
    if ef.exists(): check(env==read(ef),'Environment changed; use a fresh --output')
    else:
        check(not list(out.iterdir()),'Use an empty output directory')
        save(ef,env)
    m=b.import_modules(root)
    pool=m.p7c.expanded_pool()
    base={0,3,9,12,18,21,28,38,45,48}
    H,meta=b.load_systems(ext/'results')

    with np.load(root/'wsl/additional.npz') as ar: H.update(dict(ar))
    with np.load(root/"wsl/new.npz") as ar: H.update(dict(ar))
    grid=sorted(map(float,H))
    check(len(grid)==16,'grid')
    if not full: grid=[1.595]
    fresh=[1.43,1.56,1.68,1.83,2.04,2.41,2.72,2.99] if full else [2.04]
    spectra={}
    def validate():
        for k,h in H.items():
            h.flags.writeable=False
            check(h.shape==(100,100) and np.max(abs(h-h.T))<1e-10,'matrix')
            spectra[k]=float(np.linalg.eigvalsh(h)[0])
    validate()
    used=set()
    def fit(ids,R):
        k=b.geometry_key(R)
        h=H[k]
        code=hashlib.sha256(h.tobytes()+bytes(ids)).hexdigest()
        f=out/('fit_'+code+'.json')
        used.add(f) 
        if f.exists():
            record=read(f)
            check(record['ids']==ids and record['R']==R,'Wrong checkpoint')
            return record
        seed=b.BASE_SEED+round(1000*R)+len(ids)
        runs=[]
        for i,x in enumerate(b.deterministic_starts(len(ids),seed,3)):
            t=time.perf_counter()
            a=b.optimize_support(m,h,pool,ids,[x])
            a.update(start_id=i,seconds=time.perf_counter()-t)
            runs.append(a)
        best=min(runs,key=lambda a:a['energy_total_ha'])
        diff=best['energy_total_ha']-spectra[k]
        check(diff>=-1e-9,'Variational violation')
        row=dict(ids=ids,R=R,seed=seed,runs=runs,best=best['start_id'],exact=spectra[k],
                 error=abs(diff),gradient=best['gradient_infinity_norm'],s2=best['s2'],
                 success=best['optimizer_success'],matrix_and_ids=code)
        save(f,row)
        return row

    def evaluate(ids,bonds,label):
        rows=[fit(ids,R) for R in bonds]
        worst=max(x['error'] for x in rows)
        g=max(x['gradient'] for x in rows)
        print(label,len(ids),f'{worst*1000:.7f} mHa',flush=True)
        return dict(label=label,n=len(ids),ids=ids,worst_Ha=worst,max_gradient=g,
                    passed=worst<=0.0016 and g<=1e-7,
                    rows=[{k:v for k,v in x.items() if k not in ('ids','runs')} for x in rows])

    anchors=[1.4,1.595,2.1,2.5,3.0]
    raw=[ranking(H[b.geometry_key(r)],base) for r in anchors]
    initial=raw[0]['path'][0]
    scores=[{tuple(ids):s for s,ids in d['blocks']} for d in raw]
    for d,s in zip(raw,scores):
        check(d['groups']==raw[0]['groups'] and d['path'][0]==initial and
              s.keys()==scores[0].keys(),'Incompatible block partition')
    plans=[]
    for size in (1,3,5):
        for subset in combinations(range(5),size):
            for method in (['single'] if size==1 else ['mean','rms','max']):
                def aggregate(ids):
                    v=np.array([scores[i][ids] for i in subset])
                    if method=='max':return float(v.max())
                    if method=='rms':return float(np.sqrt(np.mean(v*v)))
                    return float(v.mean())
                order=sorted([(aggregate(ids),list(ids)) for ids in scores[0]],
                             key=lambda x:(-round(x[0],12),x[1]))
                ids=initial.copy()
                for _,block in order:
                    if len(ids)+len(block)>40:break
                    ids=sorted(ids+block)
                check(len(set(ids))==len(ids),'Block overlap')
                if size==1:
                    check(ids==max((x for x in raw[subset[0]]['path'] if len(x)<=40),key=len),'Single mismatch')
                plans.append(dict(method=method,anchors=[anchors[i] for i in subset],
                                  order=order,ids=ids))
    protocol=dict(cap=40,anchors=anchors,rankings=raw,plans=plans,known=grid,
                  fresh=fresh,environment=sha(ef),energy_tol_Ha=.0016,grad_tol=1e-7)
    fp=out/'freeze.json'
    if fp.exists():check(read(fp)==b.json_ready(protocol),'Protocol changed')
    else:save(fp,protocol)
    sets=sorted(set(tuple(p['ids']) for p in plans))
    print('Frozen',sha(fp),len(plans),'plans',len(sets),'unique supports',flush=True)
    new,audit=b.build_systems(m,fresh,1e-10)
    check(not set(new)&set(H) and not set(fresh)&{1.44,1.66,1.88,2.32,2.57,2.84},'Overlap')
    H.update(new)
    validate()
    np.savez_compressed(out/'new.npz',**new)
    save(out/'audit.json',audit)
    results=[]
    for j,ids in enumerate(sets):
        results.append({label:evaluate(list(ids),bonds,label+'_'+str(j))
                        for label,bonds in [('known',grid),('fresh',fresh)]})
    save(out/'results.json',results)
    selected=[read(f) for f in used]
    stats=dict(freeze=sha(fp),fits=len(used),starts=3*len(used),
               warnings=sum(not x['success'] for x in selected),
               max_gradient=max(x['gradient'] for x in selected),
               max_restart_spread=max(np.ptp([a['energy_total_ha'] for a in x['runs']]) for x in selected))
    save(out/'stats.json',stats)
    dest=Path(str(out)+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(used|{x for x in out.iterdir() if not x.name.startswith('fit_') and x.suffix in ('.json','.npz')}):
            z.write(f,f.name)
    print('Complete',dest,stats)
if __name__=='__main__':main()


