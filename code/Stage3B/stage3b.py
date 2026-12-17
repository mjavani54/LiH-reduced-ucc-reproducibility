from stage2d3 import *
import lih_benchmark_extension as lih
from subspace import ranking
from functools import reduce
from operator import xor
from fermion import rotate
design={'LiH':([2.1,2.5,3.0],[1.415,1.535,1.755,1.915,2.175,2.465,2.815,2.985]),**design}
def lithium(rs):
    t=clock()
    bonds=sorted(set(rs+[1.595]))
    src={lih.geometry_key(r):lih.custom_source_snapshot(M,r,'sto-3g',5,1e-10) for r in bonds}
    q=clock()
    groups,_,audit=M.p3.track_orbitals(src,bonds,.75,1e-6)
    check(audit['tracking_reliable'].all(),'tracking')
    mapping=clock()-q
    out=[]
    for r in rs:
        target=lih.custom_target_rhf(M,r,'6-31g',1e-10)
        q=clock()
        cross=M.p7a1.cross_overlap_matrix(src[lih.geometry_key(r)],target)
        rot=M.p7a1.build_rotated_embedding(r,cross,target,groups,.75)
        U,_,_=M.p7a2.complete_full_rotation(rot.weights_in_full_target_mos,target,1e-8)
        mapping+=clock()-q
        cas=mcscf.CASCI(target.mean_field,10,(1,1))
        cas.mo_coeff=target.mean_field.mo_coeff@U
        h1,e=cas.get_h1eff()
        idx,h=fci.direct_spin1.pspace(h1,cas.get_h2eff(),10,(1,1),np=100)
        check(np.array_equal(idx,np.arange(100)),'order')
        out.append(h+np.eye(100)*e)
    return out,dict(total=clock()-t,map=mapping)
def prepare(name,anchors,tests):
    extra=0.
    if name=='LiH':
        H,setup=lithium(anchors)
        G=[make_generator(e,[(1<<i)|(1<<(10+j)) for i in range(10) for j in range(10)]) for e in M.p7c.expanded_pool()]
        t=clock()
        raw=[ranking(h,{0,3,9,12,18,21,28,38,45,48}) for h in H]
        a=[{tuple(b):s for s,b in x['blocks']} for x in raw]
        check(all(x.keys()==a[0].keys() for x in a),'blocks')
        ids=raw[0]['path'][0].copy()
        for b in sorted(a[0],key=lambda b:(-round(float(np.sqrt(np.mean([x[b]**2 for x in a]))),12),b)):
            if len(ids)+len(b)>40:break
            ids=sorted(ids+list(b))
        score=clock()-t
        check(ids==json.loads((root/'freeze.json').read_text())['plans']['A38'],'LiH selection drift')
        fixed={'rank':ids,'partner':json.loads((root/'phase7d_frozen_confirmation_support.json').read_text())['variants'][2]['selected_global_uccsd_indices']}
        mats,build=lithium(tests)
        gaps=[]
    else:
        n=4 if name=='H4' else 6
        t=clock()
        h,ref,a=system(name,anchors[0])
        refcost=clock()-t
        t=clock()
        others=[system(name,r,ref) for r in anchors[1:]]
        setup=dict(total=clock()-t,map=sum(x[2]['mapping'] for x in others))
        labels=ref[2][-n:]
        tags=[('pi' if k in (6,7) else str(i)) for i,k in enumerate(labels)]
        pool,G,blocks,targets=pool_for(n,tags)
        t=clock()
        sym=[j for j,(o,v) in enumerate(pool) if reduce(xor,[int(labels[i%n]) for i in o+v])==0]
        extra=clock()-t
        t=clock()
        raw=[scores(x,blocks,targets,pool) for x in [h]+[y[0] for y in others]]
        gaps=[x[1] for x in raw]
        rms=np.sqrt(np.mean([x[0]**2 for x in raw],axis=0))
        ids=prefix(rms,[sorted(set(b)&set(sym)) for b in blocks],10 if n==4 else 12)
        score=clock()-t
        check(len(ids)==(10 if n==4 else 12),'budget')
        fixed={'rank':ids,'sym':sym}
        t=clock()
        rows=[system(name,r,ref) for r in tests]
        build=dict(total=clock()-t+refcost,map=sum(x[2]['mapping'] for x in rows),reference=refcost)
        mats=[x[0] for x in rows]
    return G,fixed,mats,dict(anchor=setup,build=build,score=score,screen=extra,gaps=gaps)

def optimize(h,G,ids,x):
    gens=[G[i] for i in ids]
    last={}
    def obj(y):
        e,g,v=state_and_gradient(y,h,gens,0)
        last.update(x=y.copy(),v=v)
        return e,g
    z=minimize(obj,x,jac=True,method='BFGS',options=dict(gtol=1e-9,maxiter=600))
    calls=z.nfev
    if not np.array_equal(last['x'],z.x):
        obj(z.x);calls+=1
    return dict(E=z.fun,theta=z.x,grad=max(abs(z.jac)),calls=calls,success=bool(z.success),status=str(z.message)),last['v']
def adaptive(h,G,allowed):
    t=clock()
    ids=[];path=[];x=np.zeros(0);v=np.zeros(len(h));v[0]=1
    scans=calls=0;search=fit_time=0.
    while len(ids)<len(allowed):
        q=clock()
        hv=h@v
        g={j:2*hv@generator_action(v,G[j]) for j in allowed if j not in ids}
        j=max(g,key=lambda i:(round(abs(g[i]),12),-i))
        scans+=len(g)
        search+=clock()-q
        if abs(g[j])<1e-6:break
        q=clock()
        ids=ids+[j]
        a,v=optimize(h,G,ids,np.r_[x,0.])
        x=a['theta'];calls+=a['calls']
        fit_time+=clock()-q
        path.append(dict(**a,ids=ids,pool=scans,search=search,fit=fit_time,elapsed=clock()-t,total_calls=calls))
    check(path,'empty ADAPT')
    return dict(path=path,pool=scans,search=search,fit=fit_time,elapsed=clock()-t,total_calls=calls)
def frozen(h,G,ids):
    t=clock()
    rng=np.random.default_rng(20261012)
    runs=[]
    for j in range(3):
        x=np.zeros(len(ids)) if j==0 else rng.normal(0,.1,len(ids))
        a,_=optimize(h,G,ids,x)
        runs.append(dict(**a,elapsed=clock()-t))
    return dict(ids=ids,runs=runs)
def main(mode):
    global M
    check(mode in ('smoke','full'),'mode')
    M=lih.import_modules(root)
    full=mode=='full'
    out=root/('stage3b_'+mode)
    out.mkdir(exist_ok=True)
    files=list(root.glob('*.py'))+list((root/'src').glob('*.py'))+list(root.glob('*.json'))
    plan=dict(mode=mode,design=design,env=[platform.platform(),sys.version,np.__version__,scipy.__version__,pyscf.__version__],
              hashes={str(f.relative_to(root)):sha(f) for f in files},reps=3 if full else 1)
    lock=out/'protocol.json'
    if lock.exists():check(json.loads(lock.read_text())==json.loads(dump(plan)),'changed inputs')
    else:write(lock,plan)
    # Warm up chemistry and both solvers outside timing.
    g,fx,hs,_=prepare('H4',*design['H4'])
    frozen(hs[0],g,fx['rank']);adaptive(hs[0],g,fx['sym'])
    for it in range(plan['reps']):
        for name,(anchors,grid) in design.items():
            f=out/f'{name}_{it}.json'
            if f.exists():continue
            rs=grid if full else grid[:1]
            G,fixed,mats,cost=prepare(name,anchors,rs)
            np.savez_compressed(out/f'{name}_{it}.npz',*mats)
            rows=[]
            for j,(r,h) in enumerate(zip(rs,mats)):
                exact=np.linalg.eigvalsh(h)[0]
                methods=list(fixed)+['adapt']+(['screened'] if 'sym' in fixed else [])
                np.random.default_rng(3100+100*it+j).shuffle(methods)
                data={}
                for k in methods:
                    if k in fixed:data[k]=frozen(h,G,fixed[k])
                    else:data[k]=adaptive(h,G,fixed['sym'] if k=='screened' else range(len(G)))
                rows.append(dict(R=r,exact=exact,data=data))
                print(it,name,r,'ADAPT length',len(data['adapt']['path']),flush=True)
            write(f,dict(cost=cost,rows=rows,fixed=fixed))
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.npz'):z.write(f,f.name)
    print('Complete',out.with_suffix('.zip'))
if __name__=='__main__':main(sys.argv[1])

