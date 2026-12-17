"""Separate, explicit Pauli parity ladder synthesis for the three LiH controls."""
from stage3c import *
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
def ladder(s,ids):
    q=make(s,tuple(ids))
    n,e=dims[s]
    qc=QuantumCircuit(2*n)
    for j in range(e):
        qc.x(j);qc.x(j+n)
    angles=ParameterVector('t',len(ids))
    for op,t in zip(q.operators,angles):
        for label,c in op.to_list():
            bits=[(i,p) for i,p in enumerate(label[::-1]) if p!='I']
            for i,p in bits:
                if p=='X':qc.h(i)
                if p=='Y':qc.sx(i)
            pairs=list(zip(bits,bits[1:]))
            for (i,_),(j,_) in pairs:qc.cx(i,j)
            qc.rz(2*float(c.real)*t,bits[-1][0])
            for (i,_),(j,_) in reversed(pairs):qc.cx(i,j)
            for i,p in bits:
                if p=='X':qc.h(i)
                if p=='Y':qc.sxdg(i)
    return qc
def main():
    from qiskit.quantum_info import Statevector
    ids=list(range(26))
    x=np.random.default_rng(55).normal(0,.12,26)
    a=Statevector.from_instruction(ladder('H4',ids).assign_parameters(x))
    b=Statevector.from_instruction(transpile(make('H4',tuple(ids)),basis_gates=['u','cx'],optimization_level=0).assign_parameters(x))
    check(abs(abs(a.inner(b))**2-1)<1e-9,'explicit H4 test')
    rows=[]
    for key in ('partner47','full99','LiH_rank'):
        s,ids=circuits()[key]
        q=ladder(s,ids)
        for top in ['all','line','heavy']:
            for seed in [20261012,17,73]:
                t=transpile(q,basis_gates=['u','cx'],coupling_map=graph(20)[top],optimization_level=3,seed_transpiler=seed)
                rows.append(dict(version=qiskit.__version__,name=key,top=top,seed=seed,raw_cx=q.count_ops()['cx'],
                    cx=t.count_ops()['cx'],u=t.count_ops()['u'],depth=t.depth(),
                    cx_depth=t.depth(filter_function=lambda x:x.operation.name=='cx')))
            print(key,top,[r['cx'] for r in rows[-3:]],flush=True)
    with (root/('ladder_'+qiskit.__version__+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
