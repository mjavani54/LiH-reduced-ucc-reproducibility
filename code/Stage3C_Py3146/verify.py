"""Verify JW generators in every determinant sector; replay compiled H4 states."""
from stage3c import *
from fermion import make_generator,state_and_gradient
from qiskit.quantum_info import Statevector
def audit():
    results={}
    for s,(n,e) in dims.items():
        exc=pool(n,e)
        strings=sorted(sum(1<<j for j in t) for t in itertools.combinations(range(n),e))
        bits=np.array([a|(b<<n) for a in strings for b in strings])
        gs=[make_generator(t,bits.tolist()) for t in exc]
        q=make(s,tuple(range(len(exc))))
        # UCC convention exp(-i theta H); compare signed action on every basis vector.
        signs=[];err=0.
        for op,g,t in zip(q.operators,gs,exc,strict=True):
            check(len(op)==(2 if len(t[0])==1 else 8),'Pauli count')
            check(len(op.paulis.group_commuting())==1,'noncommuting strings')
            expected={};actual={}
            for a,b,v in zip(g.source,g.target,g.sign):
                expected[int(a),int(bits[b])]=v
                expected[int(b),int(bits[a])]=-v
            for label,c in op.to_list():
                x=sum(1<<i for i,k in enumerate(label[::-1]) if k in 'XY')
                z=sum(1<<i for i,k in enumerate(label[::-1]) if k in 'ZY')
                for j,b in enumerate(bits.tolist()):
                    key=(j,b^x)
                    actual[key]=actual.get(key,0)-1j*c*1j**label.count('Y')*(-1)**((b&z).bit_count())
            sign=round((actual[next(iter(expected))]/expected[next(iter(expected))]).real)
            signs.append(sign)
            err=max(err,max(abs(actual.get(k,0)-sign*expected.get(k,0)) for k in actual.keys()|expected.keys()))
        check(err<1e-11 and all(abs(i)==1 for i in signs),'JW sign')
        results[s]=dict(signs_by_rank=[sorted(set(i for i,t in zip(signs,exc) if len(t[0])==r)) for r in [1,2]],error=err,generators=len(exc),dimension=len(bits))
        print(s,results[s],flush=True)
        if s=='H4':
            theta=np.random.default_rng(317).normal(0,.12,len(gs))
            v=state_and_gradient(theta,np.eye(len(bits)),gs,0)[2]
            for top in ['all','line','heavy']:
                qc=transpile(q,basis_gates=['u','cx'],optimization_level=3,seed_transpiler=20261012,coupling_map=graph(8)[top])
                perm=qc.layout.final_index_layout() if qc.layout else list(range(8))
                dest=[sum(((int(b)>>i)&1)<<perm[i] for i in range(8)) for b in bits]
                w=Statevector.from_instruction(qc.assign_parameters(theta*signs)).data
                fid=float(abs(v@w[dest])**2)
                check(abs(fid-1)<1e-9,'routed state')
                results[s][top]=fid
                print(top,'fidelity',fid)
    print('Verified',qiskit.__version__)
if __name__=='__main__':audit()
