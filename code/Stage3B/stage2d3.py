import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import json,hashlib,time,sys,platform,zipfile,math
from pathlib import Path
from itertools import combinations
import numpy as np, scipy,pyscf
from scipy.optimize import minimize,linear_sum_assignment
from pyscf import gto,scf,mcscf,ao2mo,fci
from fermion import make_generator,state_and_gradient,generator_action
root=Path(__file__).resolve().parent
clock=time.perf_counter
design={'H4':([1.2,1.5,1.9],[.8,1.,1.4,1.6,2.]),'BeH2':([1.35,1.7,2.1],[1.1,1.45,1.6,1.9,2.3])}
def check(q,msg):
    if not q:raise ValueError(msg)
def dump(x):
    return json.dumps(x,indent=1,allow_nan=False,default=lambda v:v.tolist())
def write(f,x):
    t=f.with_suffix('.tmp')
    t.write_text(dump(x))
    t.replace(f)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def system(name,r,ref=None):
    core=int(name=='BeH2')
    n=4+2*core
    atoms=[('H',(0,0,r*z)) for z in ([-1,1] if core else [-1.5,-.5,.5,1.5])]
    if core:atoms.insert(0,('Be',(0,0,0)))
    mol=gto.M(atom=atoms,basis='sto-3g',unit='Angstrom',symmetry='Dooh',verbose=0)
    mf=scf.RHF(mol)
    mf.conv_tol=1e-12
    mf.max_cycle=300
    mf.kernel()
    check(mf.converged,'RHF failed')
    c=np.array(mf.mo_coeff)
    labels=list(mf.get_orbsym())
    overlaps=np.ones(n+core)
    start_map=clock()
    if ref is not None:
        m0,c0,l0=ref
        ov=c0.T@gto.intor_cross('int1e_ovlp',m0,mol)@c
        sector=lambda i:0 if i<core else 1 if i<core+2 else 2
        ok=np.array([[sector(i)==sector(j) and l==k for j,k in enumerate(labels)] for i,l in enumerate(l0)])
        ix,jx=linear_sum_assignment(np.where(ok,-abs(ov),100))
        check(ok[ix,jx].all(),'orbital symmetry or occupation crossing')
        overlaps=abs(ov[ix,jx])
        c=c[:,jx]*np.where(ov[ix,jx]<0,-1,1)
        labels=list(l0)
    mapping=clock()-start_map
    cas=mcscf.CASCI(mf,n,4)
    h1,e0=cas.get_h1eff(c)
    h2=ao2mo.restore(1,ao2mo.kernel(mol,c[:,core:]),n)
    dim=math.comb(n,2)**2
    idx,h=fci.direct_spin1.pspace(h1,h2,n,(2,2),np=dim)
    check(np.array_equal(idx,np.arange(dim)),'ordering')
    h=h+e0*np.eye(dim)
    check(abs(h[0,0]-mf.e_tot)<1e-8 and np.max(abs(h-h.T))<1e-10,'Hamiltonian')
    return h,(mol,c,labels),dict(R=r,rhf=mf.e_tot,overlap=overlaps,labels=labels,coeff=c,mapping=mapping)
def pool_for(n,labels):
    strings=fci.cistring.addrs2str(n,2,np.arange(math.comb(n,2)))
    bits=[int(i)|(int(j)<<n) for i in strings for j in strings]
    occ=[0,1,n,n+1]
    virt=sorted(set(range(2*n))-set(occ))
    pool=[]; blocks={}; gens=[]; targets=[]
    for k in (1,2):
        for a in combinations(occ,k):
            for v in combinations(virt,k):
                if sum(i>=n for i in a)!=sum(i>=n for i in v):continue
                key=tuple(tuple(sorted(labels[i%n] for i in t)) for t in (a,v))
                blocks.setdefault(key,[]).append(len(pool))
                pool.append((a,v))
                g=make_generator((a,v),bits)
                gens.append(g)
                targets.append(int(g.target[g.source==0].item()))
    check(len(set(targets))==len(pool),'reference targets')
    return pool,gens,list(blocks.values()),np.array(targets)

def scores(h,blocks,targets,pool):
    u=np.zeros(len(h))
    ans=np.zeros(len(blocks))
    gaps=[]
    for rank in [2,1]:
        rhs=h[:,0] if rank==2 else h@u
        for j,b in enumerate(blocks):
            if len(pool[b[0]][0])!=rank:continue
            t=targets[b]
            mat=h[np.ix_(t,t)]-h[0,0]*np.eye(len(t))
            gaps.append(np.linalg.eigvalsh(mat)[0])
            check(min(abs(np.linalg.eigvalsh(mat)))>1e-8,'singular block gap')
            u[t]=np.linalg.solve(mat,-rhs[t])
            ans[j]=np.linalg.norm(u[t])
    return ans,min(gaps)
def prefix(s,blocks,cap):
    ids=[]
    for i in sorted(range(len(s)),key=lambda j:(-round(s[j],12),blocks[j])):
        if len(ids)+len(blocks[i])>cap:break
        ids+=blocks[i]
    return sorted(ids)
def fit(h,G,ids,starts):
    gens=[G[i] for i in ids]
    def obj(x):return state_and_gradient(x,h,gens,0)[:2]
    runs=[]
    for x in starts:
        z=minimize(obj,x,jac=True,method='BFGS',options=dict(gtol=1e-9,maxiter=600))
        runs.append(dict(E=z.fun,theta=z.x,grad=max(abs(z.jac)),message=str(z.message),success=bool(z.success),evals=z.nfev))
    q=min(runs,key=lambda x:x['E'])
    return dict(ids=ids,runs=runs,E=q['E'],grad=q['grad'],theta=q['theta'],evals=sum(x['evals'] for x in runs))
def adapt(h,G):
    t=clock()
    path=[];ids=[];v=np.eye(len(h))[0];x=np.zeros(0)
    while len(ids)<len(G):
        hv=h@v
        grads={i:2*hv@generator_action(v,g) for i,g in enumerate(G) if i not in ids}
        j=max(grads,key=lambda i:(round(abs(grads[i]),12),-i))
        if abs(grads[j])<1e-6:break
        ids=ids+[j]
        a=fit(h,G,ids,[np.r_[x,0.]])
        x=a['theta']
        v=state_and_gradient(x,h,[G[i] for i in ids],0)[2]
        a.update(selected_gradient=grads[j],seconds=clock()-t)
        path.append(a)
    return dict(path=path,seconds=clock()-t,scans=len(path)+int(len(ids)<len(G)),
                pool_evals=sum(range(len(G)-len(path),len(G)+1)) if len(ids)<len(G) else len(G)*(len(G)+1)//2,
                evals=sum(a['evals'] for a in path))
def test(h,G,plans,n):
    rng=np.random.default_rng(20261215)
    x=rng.normal(0,.04,len(G))
    def value(t):return state_and_gradient(t,h,G,0)
    d=rng.normal(size=len(G));d/=np.linalg.norm(d)
    fd=abs((value(x+1e-5*d)[0]-value(x-1e-5*d)[0])/2e-5-value(x)[1]@d)
    check(fd<1e-7,'gradient check')
    exact=np.linalg.eigvalsh(h)[0]
    fixed={}
    for key,ids in plans.items():
        t=clock()
        a=fit(h,G,ids,[np.zeros(len(ids)),x[ids],-x[ids]])
        a['seconds']=clock()-t
        fixed[key]=a
    ad=adapt(h,G)
    for a in list(fixed.values())+ad['path']:
        a['err']=1000*(a['E']-exact)
        check(a['err']>=-1e-6,'variational')
        v=state_and_gradient(a['theta'],h,[G[i] for i in a['ids']],0)[2]
        a['s2']=fci.spin_op.spin_square0(v.reshape((math.comb(n,2),)*2),n,(2,2))[0]
    return dict(exact=exact,gradient_check=fd,fixed=fixed,adapt=ad)

def main(mode):
    check(mode in ('smoke','full'),'use smoke or full')
    out=root/('stage2d3_'+mode)
    out.mkdir(exist_ok=True)
    def lock(name,data):
        f=out/(name+'.json')
        if f.exists():check(json.loads(f.read_text())==json.loads(dump(data)),'changed '+name)
        else:write(f,data)
    lock('protocol',dict(mode=mode,design=design,code=sha(Path(__file__)),engine=sha(root/'fermion.py'),
         python=sys.version,system=platform.platform(),versions=[np.__version__,scipy.__version__,pyscf.__version__]))
    for name,(anchors,tests) in design.items():
        t=clock()
        h,ref,a=system(name,anchors[0])
        n=4 if name=='H4' else 6
        labels=[]
        for i,k in enumerate(ref[2][-n:]):
            ir=pyscf.symm.irrep_id2name('Dooh',int(k))
            labels.append(ir[:-1] if ir.endswith(('x','y')) else str(i))
        pool,G,blocks,targets=pool_for(n,labels)
        cap=len(G)*2//5
        audits=[a];scores_list=[];gaps=[]
        build=clock()-t
        scoring=0.
        for i,r in enumerate(anchors):
            if i:
                t=clock()
                h,_,audit=system(name,r,ref)
                audits.append(audit)
                build+=clock()-t
            t=clock()
            s,gap=scores(h,blocks,targets,pool)
            scores_list.append(s);gaps.append(gap)
            scoring+=clock()-t
        rms=np.sqrt(np.mean(np.square(scores_list),axis=0))
        plans=dict(RMS=prefix(rms,blocks,cap),single=prefix(scores_list[0],blocks,cap),full=list(range(len(G))))
        print('Minimum block gaps',gaps,'strict eligible',min(gaps)>1e-8,flush=True)
        lock(name,dict(strict_eligible=min(gaps)>1e-8,anchors=anchors,tests=tests if mode=='full' else tests[:1],pool=pool,labels=labels,blocks=blocks,
             scores=scores_list,gaps=gaps,plans=plans,cap=cap,audits=audits))
        if not (out/(name+'_cost.json')).exists():write(out/(name+'_cost.json'),dict(build=build,scoring=scoring))
        print(name,'locked',cap,labels,[len(s) for s in plans.values()],flush=True)
        for r in (tests if mode=='full' else tests[:1]):
            f=out/f'{name}_{r}.json'
            if f.exists():continue
            h,_,audit=system(name,r,ref)
            np.save(out/f'{name}_{r}.npy',h)
            result=test(h,G,plans,n)
            result['audit']=audit
            write(f,result)
            print(name,r,[round(v['err'],5) for v in result['fixed'].values()],len(result['adapt']['path']),flush=True)
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in ('.json','.npy'):z.write(f,f.name)
if __name__=='__main__':main(sys.argv[1])

