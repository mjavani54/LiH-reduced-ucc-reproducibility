"""LiH only. Real rotations within detected coordinate groups."""
import numpy as np
from itertools import combinations_with_replacement

def ranking(h,base,tol=1e-7):
    # Detect scalar diagonal subblocks of the single-excitation sector.
    a=h[1:10,1:10]
    groups=[]
    for i in range(1,10):
        for g in groups:
            if (i<=4)==(g[0]<=4) and all(abs(a[i-1,i-1]-a[j-1,j-1])<=tol
                    and abs(a[i-1,j-1])<=tol for j in g):
                g.append(i)
                break
        else: groups.append([i])
    def double(i,j):return 18+9*(i-1)+j-1
    def resolve(idx,rhs):
        mat=h[np.ix_(idx,idx)]-np.eye(len(idx))*h[0,0]
        if np.linalg.eigvalsh(mat)[0]<1e-8:raise ValueError('small block gap')
        return np.linalg.solve(mat,-rhs)
    u=np.zeros(100)
    scores=[]
    seed=set()
    def record(ids,x,idx_orbs):
        if set(ids)&base:seed.update(ids)
        elif any(i>=5 for i in (idx_orbs)):
            scores.append((float(np.linalg.norm(x)),sorted(ids)))
    for g,f in combinations_with_replacement(groups,2):
        pairs=sorted({(i,j) for i in g for j in f}|{(j,i) for i in g for j in f})
        idx=[10*i+j for i,j in pairs]
        u[idx]=resolve(idx,h[idx,0])
        idx_orbs=g+f
        record([double(i,j) for i,j in pairs],u[idx],idx_orbs)
    for g in groups:
        idx=g+[10*i for i in g]
        idx_orbs=g
        record([i-1 for i in g]+[i+8 for i in g],resolve(idx,h[idx,:]@u),idx_orbs)
    scores.sort(key=lambda x:(-round(x[0],12),x[1]))
    if not base<=seed:raise ValueError('seed lost')
    path=[sorted(seed)]
    for score,ids in scores:path.append(sorted(path[-1]+ids))
    if len(set(path[-1]))!=len(seed)+75:raise ValueError('pool mismatch')
    return dict(groups=groups,blocks=scores,path=path)

