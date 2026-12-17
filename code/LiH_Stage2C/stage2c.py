import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
import json,sys,platform,hashlib,zipfile,time,argparse
from pathlib import Path
import numpy as np, scipy,pandas,pyscf
from subspace import ranking
from select_lih import select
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
    out=args.output or root/('stage2c_'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    for name,h in read(root/'inputs.json').items():
        check(sha(root/name)==h,'Input changed: '+name)
    env=dict(mode=args.mode,system=platform.platform(),python=sys.version,
             versions={x.__name__:x.__version__ for x in (np,scipy,pandas,pyscf)},
             hashes={i:sha(root/i) for i in ('stage2c.py','select_lih.py','subspace.py','inputs.json')})
    env['wsl']={f.name:sha(f) for f in (root/'wsl').iterdir() if f.suffix in ('.json','.npz')}
    ef=out/'environment.json'
    if ef.exists(): check(env==read(ef),'Environment changed; use a fresh --output')
    else:
        check(not list(out.iterdir()),'Use an empty output directory')
        save(ef,env)
    m=b.import_modules(root)
    pool=m.p7c.expanded_pool()
    internal=set(range(4))|set(range(9,13))|{18+9*i+j for i in range(4) for j in range(4)}
    blocks=b.partner_blocks(m,pool,set(range(99))-internal)
    base={0,3,9,12,18,21,28,38,45,48}
    H,meta=b.load_systems(ext/'results')
    key=b.geometry_key(1.595)
    def rank(h): return select(h,m.p7c,pool,blocks,base)

    with np.load(root/'wsl/additional.npz') as ar: H.update(dict(ar))
    with np.load(root/"wsl/new.npz") as ar: H.update(dict(ar))
    grid=sorted(map(float,H))
    check(len(grid)==16,'grid')
    if not full: grid=[1.595]
    fresh=[1.44,1.66,1.88,2.32,2.57,2.84]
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

    primary=ranking(H[key],base)
    def legacy(h,cap):
        ids=sorted(base)
        for block in rank(h)['methods']['mediated']['order']:
            if len(ids)+len(block)>cap:break
            ids=sorted(ids+list(block))
        return ids
    # Benchmark all complete prefixes through the first one at or above 47.
    sweep=[]
    for ids in primary['path']:
        if full or ids==primary['path'][0] or len(ids)>=47:
            sweep.append(evaluate(ids,grid,'prefix'))
        if len(ids)>=47:break
    save(out/'sweep.json',sweep)
    chosen=next((r['ids'] for r in sweep if r['passed']),None)
    if not chosen:raise RuntimeError('No passing prefix within protocol. See sweep.json')
    cap=len(chosen)
    rng=np.random.default_rng(20261215)
    multi=[g for g in primary['groups'] if len(g)>1]
    check(multi and all(len(g)==2 for g in multi),'Expected paired virtual groups')
    transforms=[]
    for g in multi:
        for deg in ([15,30,45,90] if full else [45]):
            u=np.eye(10)
            c,s=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
            u[np.ix_(g,g)]=[[c,-s],[s,c]]
            transforms.append((str(g)+'_'+str(deg),u))
    for i in range(100 if full else 2):
        u=np.eye(10)
        for g in multi:
            q,r=np.linalg.qr(rng.normal(size=(len(g),len(g))))
            u[np.ix_(g,g)]=q@np.diag(np.sign(np.diag(r)))
        transforms.append(('random_'+str(i),u))
    lock=dict(primary=primary,chosen=chosen,control=legacy(H[key],cap),legacy30=legacy(H[key],30),
              new_R=fresh,environment=sha(ef),transforms=transforms)
    fp=out/'freeze.json'
    if fp.exists():check(read(fp)==b.json_ready(lock),'freeze changed')
    else:save(fp,lock)
    print('Frozen',sha(fp),cap,flush=True)
    def compare(d):
        return max([s for s in d['path'] if len(s)<=cap],key=len)
    test=[]
    for tag,ids in [('primary',chosen),('legacy_cap',lock['control']),('legacy30',lock['legacy30'])]:
        test.append(evaluate(ids,grid,'dev_'+tag))
    if full:
        new,aud=b.build_systems(m,fresh,1e-10)
        check(not set(new)&set(H),'grid overlap')
        H.update(new)
        validate()
        save(out/'audit.json',aud)
        np.savez_compressed(out/'new.npz',**new)
        for tag,ids in [('primary',chosen),('legacy_cap',lock['control']),('legacy30',lock['legacy30'])]:
            test.append(evaluate(ids,fresh,'new_'+tag))
    save(out/'test.json',test)
    sensitivity=[]
    for tol in ([1e-10,1e-12,1e-14] if full else [1e-10]):
        rebuilt,_=b.build_systems(m,[1.595],tol)
        d=ranking(rebuilt[key],base)
        sensitivity.append(dict(groups=d['groups'],**evaluate(compare(d),grid,'scf_'+str(tol))))
    for R in ([1.4,1.595,2.1,2.5,3.] if full else [1.595]):
        d=ranking(H[b.geometry_key(R)],base)
        sensitivity.append(dict(groups=d['groups'],**evaluate(compare(d),grid,'anchor_'+str(R))))
    save(out/'sensitivity.json',sensitivity)

    original=H.copy()
    rotation=[]
    for name,u in transforms:
        q=np.kron(u,u)
        check(np.max(abs(q.T@q-np.eye(100)))<1e-12,'orthogonality')
        h=q.T@original[key]@q
        d=ranking(h,base)
        ids=compare(d)
        control=legacy(h,cap)
        vals=lambda a:{tuple(i):x for x,i in a['blocks']}
        v,w=vals(primary),vals(d)
        delta=max(abs(v[i]-w[i]) for i in v) if v.keys()==w.keys() else None
        row=dict(name=name,score_delta=delta,ids=ids,control=control,legacy30=legacy(h,30),
                 same_path=d['path']==primary['path'],same=ids==chosen)
        if not name.startswith('random') or int(name[7:])< (4 if full else 1):
            for R in grid:
                k=b.geometry_key(R)
                H[k]=q.T@original[k]@q
                check(abs(np.linalg.eigvalsh(H[k])[0]-spectra[k])<1e-10,'spectrum')
            row['energy']=evaluate(ids,grid,name)
            row['baseline']=evaluate(control,grid,'control_'+name)
        rotation.append(row)
        save(out/'rotations.json',rotation)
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

