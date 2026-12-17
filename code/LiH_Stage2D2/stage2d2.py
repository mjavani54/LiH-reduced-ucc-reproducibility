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
    out=args.output or root/('stage2d2_'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    for name,h in read(root/'inputs.json').items():
        check(sha(root/name)==h,'Input changed: '+name)
    env=dict(mode=args.mode,system=platform.platform(),python=sys.version,
             versions={x.__name__:x.__version__ for x in (np,scipy,pandas,pyscf)},
             hashes={i:sha(root/i) for i in ('stage2d2.py','select_lih.py','subspace.py','inputs.json')})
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
    grid=[1.4,1.595,2.1,2.5,3.0] if full else [1.595]
    fresh=[1.415,1.535,1.755,1.915,2.175,2.465,2.815,2.985] if full else [2.1]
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


    source=root/'freeze.json'
    check(sha(source)=='eab8f9d6559fa2fa0b916db4405b38ca9dd1e08d7aa9f8208257b97bcd962672','D1 input')
    old=read(source)
    def prior(method,anchors):
        return set(next(x['ids'] for x in old['plans'] if x['anchors']==anchors and x['method']==method))
    A=prior('rms',[2.1,2.5,3.0])
    B=prior('single',[1.595])
    check(A==prior('max',[2.1,2.5,3.0]) and (len(A),len(B))==(38,40),'supports')
    groups=old['rankings'][0]['groups']
    def label(i):
        virtual=pool[i][1]
        return tuple(sorted(next(j for j,g in enumerate(groups) if v%10 in g) for v in virtual))
    blocks={}
    for i in sorted(A|B):
        blocks.setdefault(label(i),[]).append(i)
    parts=list(blocks.values())
    for block in parts:
        check(block==[i for i in range(99) if label(i)==label(block[0])],'incomplete block')
        for ids in [A,B]:check(not ids.intersection(block) or set(block)<=ids,'partial')
    extra=[g for g in parts if set(g)<=A^B]
    check(len(extra)==4,'factorial')
    plans={'A38':sorted(A),'B40':sorted(B)}
    for i,g in enumerate(parts):
        if set(g)<=A: plans['drop_'+str(i)]=sorted(A.difference(g))
    for mask in range(16):
        plans['mix_'+str(mask)]=sorted((A&B).union(*(g for i,g in enumerate(extra) if mask & (1<<i))))
    if full:check(not set(fresh)&(set(old['known']+old['fresh'])|{1.44,1.66,1.88,2.32,2.57,2.84}),'grid overlap')
    protocol=dict(source=sha(source),environment=sha(ef),blocks=parts,extra=extra,plans=plans,
                  mechanism=grid,validation=fresh,energy_tol=.0016,gradient_tol=1e-7)
    fp=out/'freeze.json'
    if fp.exists():check(read(fp)==b.json_ready(protocol),'Protocol changed')
    else:save(fp,protocol)
    print('Frozen',sha(fp),extra,flush=True)

    if full:
        new,audit=b.build_systems(m,fresh,1e-10)
        H.update(new)
        validate()
        save(out/'audit.json',audit)
    np.savez_compressed(out/'matrices.npz',**{b.geometry_key(r):H[b.geometry_key(r)] for r in grid+fresh})
    exact=[]
    for r in grid+fresh:
        h=H[b.geometry_key(r)]
        w,v=np.linalg.eigh(h)
        psi=v[:,0]
        check(np.linalg.norm(h@psi-w[0]*psi)<1e-10,'eigenvector')
        def det(i):
            t=pool[i][1]
            return 10*next((v for v in t if v<10),0)+next((v-10 for v in t if v>=10),0)
        check(sorted(map(det,range(99)))==list(range(1,100)),'determinants')
        exact.append(dict(R=r,energy=w[0],gap=w[1]-w[0],state=psi,
                   weights=[sum(psi[det(i)]**2 for i in g) for g in parts]))
    save(out/'exact.json',exact)
    results={name:evaluate(plans[name],fresh,name+'_validation') for name in ('A38','B40')}
    results['mechanism']={name:evaluate(ids,grid,name) for name,ids in plans.items()}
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



