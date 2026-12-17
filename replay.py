"""Reconstruct energies from the extracted supplementary records using NumPy."""
import zipfile,io,json,math,itertools,os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
root=Path(__file__).resolve().parent
def z(name):return zipfile.ZipFile(root/"upload"/(name+"_full.zip"))
def read(f,n):return json.loads(f.read(n+".json"))
def require(ok):
 if not ok:raise ValueError("Replay discrepancy")
def ops(n,k,pool):
 bits=[i for i in range(1<<n) if i.bit_count()==k]
 basis=[i+(j<<n) for i in bits for j in bits]
 out=[]
 for occ,virt in pool:
  v=[]
  for i,b in enumerate(basis):
   if not (all(b>>j&1 for j in occ) and all(not (b>>j&1) for j in virt)):continue
   parity=0
   for j in list(occ)+list(reversed(virt)):
    parity+=(b%(1<<j)).bit_count()
    b^=1<<j
   v.append((i,basis.index(b),(-1)**parity))
  out.append(np.array(v).T)
 return out
def energy(h,g,ids,angles):
 x=np.zeros(len(h));x[0]=1
 for j,a in zip(ids,angles,strict=True):
  i,k,s=g[j];u,v=math.cos(a),math.sin(a)*s
  x[i],x[k]=x[i]*u-x[k]*v,x[k]*u+x[i]*v
 require(abs(x@x-1)<1e-11)
 return x@h@x
expected={"direct":42,"frozen and factorial":543,"H4 subsets and full":640,"BeH2 subsets and full":2560,"orders":385}
checks={}
def test(name,err):
 require(len(err)==expected[name] and np.isfinite(err).all())
 checks[name]=max(err)
 print(name,len(err),"energies; maximum absolute discrepancy (Ha)",max(err))
 require(max(err)<1e-10)
pool=[([q],[q+i]) for q in [0,10] for i in range(1,10)]+[([0,10],[i,10+j]) for i,j in itertools.product(range(1,10),repeat=2)]
G=ops(10,1,pool)
a=z("results");b=z("stage2d2")
h0=np.load(io.BytesIO((root/"code/LiH_Stage2D2/post_review_extension/results/benchmark_hamiltonians.npz").read_bytes()))
H={float(i[2:].replace("_",".")):h0[i] for i in h0.files}
extra=np.load(io.BytesIO(b.read('matrices.npz')))
for key in extra.files:
 if float(key) in H:require(np.allclose(H[float(key)],extra[key],rtol=0,atol=1e-12))
 H[float(key)]=extra[key]
ref={r:np.linalg.eigvalsh(h)[0] for r,h in H.items()}
for f,key,starts,label in [(a,'bond','starts','direct'),(b,'R','runs','frozen and factorial')]:
 err=[]
 for file in f.namelist():
  if not file.startswith('fit_'):continue
  x=json.loads(f.read(file));r=x[key]
  if f==a and x['ids'] not in [read(a,'summary')[j]['ids'] for j in ('0','2')]:continue
  es=[energy(H[r],G,x['ids'],v['parameters']) for v in x[starts]]
  err.extend(abs(e-v['energy_total_ha']) for e,v in zip(es,x[starts]))
  require(abs(min(es)-ref[r]-x.get('error',x.get('error_Ha')))<1e-10)
 require(len(err)==(42 if f==a else 543))
 test(label,err)
c=z("stage2d3");d=z("stage2d4");o=z("stage3a")
systems={'LiH38':(G,H),'LiH47':(G,H)}
for s,n,N in [('H4',4,127),('BeH2',6,511)]:
 p=read(c,s);g=ops(n,2,p['pool']);mats={r:np.load(io.BytesIO(c.read(f'{s}_{r}.npy'))) for r in p['tests']}
 systems[s]=g,mats
 er=[];ranks=[]
 for r,h in mats.items():
  x=read(c,f'{s}_{r}');v=x['fixed']['full']
  require(abs(x['exact']-np.linalg.eigvalsh(h)[0])<1e-10)
  er.append(abs(energy(h,g,v['ids'],v['theta'])-v['E']))
 for j in range(1,N+1):
  fits=read(d,f'{s}_{j}')
  ranks.append((len(fits[0]['ids']),max(v['err'] for v in fits),j))
  for h,v in zip(mats.values(),fits,strict=True):
   er.append(abs(energy(h,g,v['ids'],v['theta'])-v['E']))
   require(abs(min(t['E'] for t in v['runs'])-v['E'])<1e-10)
 test(s+' subsets and full',er)
 for n,e,j in ranks:
  if j in read(d,'protocol')['plans'][s]['plans']['RMS'] and n in (10,12):
   rr=[q for k,q,_ in ranks if k==n];print(s,n,e,1+sum(q<e-1e-6 for q in rr),len(rr),min(rr))
err=[]
for k,p in read(o,'protocol')['plans'].items():
 s,r=k.split('_');g,hs=systems[s]
 for order,ids in p['orders'].items():
  for x in read(o,k+'_'+order):err.append(abs(energy(hs[float(r)],g,ids,x['theta'])-x['E']))
test('orders',err)
require(checks.keys()==expected.keys())
print("PASS:",sum(expected.values()),"energies; overall maximum absolute discrepancy (Ha)",max(checks.values()))
