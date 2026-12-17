import os
for k in ['RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
os.environ['QISKIT_PARALLEL']='FALSE'
import json,sys,csv,zipfile,platform,hashlib,itertools,io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from functools import lru_cache
import numpy as np,qiskit,qiskit_nature,rustworkx,scipy
from qiskit import transpile
from qiskit.transpiler import CouplingMap
from qiskit_nature.second_q.circuit.library import HartreeFock,UCC
from qiskit_nature.second_q.mappers import JordanWignerMapper
root=Path(__file__).resolve().parent
def check(x,msg):
    if not x:raise ValueError(msg)
def load(f):return json.loads((root/f).read_text())
def save(f,x):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,indent=1))
    tmp.replace(f)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def pool(n,e):
    occ=[s*n+i for s in [0,1] for i in range(e)]
    virt=sorted(set(range(2*n))-set(occ))
    return [(a,b) for k in [1,2] for a in itertools.combinations(occ,k)
        for b in itertools.combinations(virt,k) if sum(i>=n for i in a)==sum(i>=n for i in b)]
dims={'LiH':(10,1),'H4':(4,2),'BeH2':(6,2)}
def circuits():
    c={}
    def put(name,system,ids):
        c[name]=[system,ids]
    for x in load('phase7d_frozen_confirmation_support.json')['variants'][1:]:
        ids=x['selected_global_uccsd_indices']
        put({46:'boundary46',47:'partner47',99:'full99'}[len(ids)],'LiH',ids)
    for x in load('adapt_vqe_final_supports.json'):
        put('adapt_R_%.3f'%x['bond_length_angstrom'],'LiH',x['selected_ids'])
    for s,d in load('stage3b_supports.json')['systems'].items():
        put(s+'_rank',s,d['fixed']['rank'])
        if s!='LiH':
            put(s+'_sym',s,d['fixed']['sym'])
            put(s+'_full',s,list(range(len(pool(*dims[s])))))
        for row in d['rows']:
            for k,t in [('chem',1.6),('tight',.05)]:
                if k in row and row['errors']['rank']<=t:
                    put(f"{s}_{k}_{row['R']}",s,row[k]['ids'])
    check(c['LiH_rank'][1]==load('freeze.json')['plans']['A38'],'38 mismatch')
    return c
def graph(n):
    # Connected breadth-first patch, sorted neighbors starting at central node.
    cm=CouplingMap.from_heavy_hex(3 if n<=19 else 5,bidirectional=True)
    center=min(range(cm.size()),key=lambda i:(max(cm.distance(i,j) for j in range(cm.size())),i))
    nodes=[center]
    for u in nodes:
        for v in sorted(cm.neighbors(u)):
            if int(v) not in nodes:nodes.append(int(v))
        if len(nodes)>=n:break
    nodes=nodes[:n]
    edges=sorted([[nodes.index(i),nodes.index(j)] for i,j in cm.get_edges() if i in nodes and j in nodes])
    check(CouplingMap(edges).is_connected(),'connectivity')
    return dict(nodes=nodes,heavy=edges,line=sorted([[i,j] for i in range(n) for j in range(n) if abs(i-j)==1]),all=None)
@lru_cache(maxsize=4)
def make(s,ids):
    n,e=dims[s]
    P=pool(n,e);exc=[P[i] for i in ids]
    def gen(num_spatial_orbitals,num_particles):return exc.copy()
    mapper=JordanWignerMapper()
    hf=HartreeFock(n,(e,e),mapper)
    qc=UCC(num_spatial_orbitals=n,num_particles=(e,e),excitations=gen,qubit_mapper=mapper,preserve_spin=True,reps=1,initial_state=hf)
    check(qc.num_parameters==len(ids) and qc.excitation_list==exc,'excitation list')
    return qc
def run(task):
    name,s,ids,top,level,seed,edges,f=task
    qc=make(s,tuple(ids))
    compiled=transpile(qc,basis_gates=['u','cx'],optimization_level=level,seed_transpiler=seed,coupling_map=edges)
    ops=compiled.count_ops()
    check(set(ops)<=set(['u','cx']) and compiled.num_parameters==len(ids),'basis')
    if edges:
        allowed=set(map(tuple,edges))
        for op in compiled.data:
            if op.operation.name=='cx':
                check(tuple(compiled.find_bit(q).index for q in op.qubits) in allowed,'route')
    save(f,dict(name=name,system=s,N=len(ids),top=top,level=level,seed=seed,width=compiled.num_qubits,
        cx=ops.get('cx',0),u=ops.get('u',0),depth=compiled.depth(),
        cx_depth=compiled.depth(filter_function=lambda x:x.operation.name=='cx')))

def main(mode,jobs):
    check(mode in ['smoke','full'],'mode')
    out=root/('stage3c_'+mode)
    out.mkdir(exist_ok=True)
    full=mode=='full'
    c=circuits()
    if not full:c={k:c[k] for k in ['partner47','H4_rank','BeH2_rank']}
    graphs={s:graph(2*n) for s,(n,e) in dims.items()}
    levels=[0,1,3] if full else [3]
    seeds=[20261012,17,73] if full else [20261012]
    lock=dict(mode=mode,versions=[qiskit.__version__,qiskit_nature.__version__,np.__version__,rustworkx.__version__,scipy.__version__],
        env=[sys.version,platform.platform()],graphs=graphs,circuits=c,levels=levels,seeds=seeds,
        hashes={f.name:sha(f) for f in root.iterdir() if f.suffix=='.json' or f.name in ['stage3c.py','matched_circuit_resources.csv']})
    fp=out/'protocol.json'
    if fp.exists():check(load(fp)==lock,'changed protocol; extract a fresh folder')
    else:save(fp,lock)
    tasks=[(name,s,ids,t,l,r,graphs[s][t],out/f'{name}_{t}_{l}_{r}.json')
        for name,(s,ids) in c.items() for t in ['all','line','heavy'] for l in levels for r in seeds]
    todo=[x for x in tasks if not x[-1].exists()]
    print('Circuits',len(c),'compilations',len(tasks),'remaining',len(todo),flush=True)
    with ProcessPoolExecutor(max_workers=jobs,mp_context=get_context("spawn")) as ex:
        for j,_ in enumerate(ex.map(run,todo),1):
            if j%25==0:print(j,'of',len(todo),flush=True)
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in [fp]+[x[-1] for x in tasks]:z.write(f,f.name)
    print('Complete',out.with_suffix('.zip'))
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 2)

