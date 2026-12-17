"""Pure selection; takes one matrix, no energy benchmarks or target support."""
import numpy as np

def select(h,p,pool,blocks,base):
    hf=p.determinant_index(0,0)
    gs=[p.generator_for_excitation(i,x) for i,x in enumerate(pool)]
    targets=np.array([next(t for s,t in g.pairs if s==hf) for g in gs])
    single=np.array([len(x[0])==1 for x in pool])
    assert len(set(targets))==99 and hf not in targets
    gap=h[targets,targets]-h[hf,hf]
    if min(gap)<=1e-8: raise ValueError('nonpositive or near-zero excitation gap')
    raw=np.abs(h[targets,hf])/gap
    zero=raw.copy()
    zero[single]=0
    # Remove all direct singles only from the ranking matrix.
    a=h.copy()
    st=targets[single]
    a[st,hf]=a[hf,st]=0
    psi=np.zeros(len(h))
    psi[hf]=1
    psi[targets[~single]]=-a[targets[~single],hf]/gap[~single]
    mediated=zero.copy()
    mediated[single]=abs((a@psi)[st])/gap[single]
    psi/=np.linalg.norm(psi)
    grad=zero.copy()
    residual=a@psi
    discrepancies=[]
    for i in np.flatnonzero(single):
        g=gs[i]
        val=2*float(p.apply_generator_derivative(psi,g,0.)@residual)
        def e(theta):
            u=p.apply_generator_rotation(psi,g,theta)
            return float(u@a@u)
        step=1e-4
        discrepancies.append(abs(val-(e(step)-e(-step))/(2*step)))
        grad[i]=abs(val)/(2*gap[i])
    if max(discrepancies)>1e-7: raise ValueError('generator derivative failed')
    methods={}
    for tag,s in [('raw',raw),('zero',zero),('mediated',mediated),('gradient',grad)]:
        order=sorted(blocks,key=lambda t:(-max(s[list(t)]),t))
        chosen=set(base)
        prefix={}
        for t in order:
            chosen.update(t)
            prefix[len(chosen)]=sorted(chosen)
        methods[tag]=dict(scores=s.tolist(),order=order,
            supports={str(n):prefix[max(i for i in prefix if i<=n)] for n in (31,39,43,45,47)})
    return dict(methods=methods,fd_error=max(discrepancies),min_gap=float(min(gap)))

