"""Replay best-fit state energies and exact weights from the recorded archive."""
from stage2d2 import root,b,np,hashlib,sys,zipfile,json,check
import io
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root/'stage2d2_full.zip')
def get(n):return json.loads(z.read(n+'.json'))
check(z.testzip() is None,'zip')
s=get('stats')
p=get('freeze')
check(s['freeze']==hashlib.sha256(z.read('freeze.json')).hexdigest(),'freeze')
full=get('environment')['mode']=='full'
print('FULL' if full else 'SMOKE only',s)
m=b.import_modules(root)
pool=m.p7c.expanded_pool()
h=np.load(io.BytesIO(z.read('matrices.npz')))
exact={x['R']:x for x in get('exact')}
for r,x in exact.items():
    mat=h[b.geometry_key(r)]
    y=np.array(x['state'])
    check(abs(y@y-1)<1e-10 and abs(np.linalg.eigvalsh(mat)[0]-x['energy'])<1e-10 and
          np.linalg.norm(mat@y-x['energy']*y)<1e-10,'exact')
    def index(i):
        if i<9:return (i+1)*10
        if i<18:return i-8
        a,c=divmod(i-18,9)
        return 10*(a+1)+c+1
    check(np.allclose([sum(y[index(i)]**2 for i in g) for g in p['blocks']],x['weights'],atol=1e-13,rtol=0),'weights')
res=get('results')
seen={}
def verify(name,item,grid):
    check(item['ids']==p['plans'][name] and [x['R'] for x in item['rows']]==grid,'plan')
    for x in item['rows']:
        r=x['R']
        mat=h[b.geometry_key(r)]
        k=hashlib.sha256(mat.tobytes()+bytes(item['ids'])).hexdigest()
        check(x['matrix_and_ids']==k,'hash')
        f=get('fit_'+k)
        check(f['R']==r and f['ids']==item['ids'] and len(f['runs'])==3,'fit')
        best=min(f['runs'],key=lambda a:a['energy_total_ha'])
        state=b.support_state(m,best['parameters'],f['ids'],pool)
        e=state@mat@state
        check(abs(e-best['energy_total_ha'])<1e-10 and abs(e-exact[r]['energy']-x['error'])<1e-10
              and best['gradient_infinity_norm']==x['gradient'] and best['optimizer_success']==x['success'],'energy')
        seen[k]=x
    w=max(x['error'] for x in item['rows'])
    g=max(x['gradient'] for x in item['rows'])
    check(item['worst_Ha']==w and item['max_gradient']==g and item['passed']==(w<=.0016 and g<=1e-7),'pass')
    print(name,len(item['ids']),round(w*1000,7),'mHa',item['passed'])
check(len(p['validation'])==(8 if full else 1) and len(p['mechanism'])==(5 if full else 1),'grid')
for name in ['A38','B40']:verify(name,res[name],p['validation'])
check(set(res['mechanism'])==set(p['plans']),'missing')
for name,x in res['mechanism'].items():verify(name,x,p['mechanism'])
check(len(seen)==s['fits'] and len(seen)*3==s['starts'] and sum(not x['success'] for x in seen.values())==s['warnings'],'stats')
print('Verified',len(seen),'fits. Gradient violations:',sum(x['gradient']>1e-7 for x in seen.values()))
print('Blocks:',list(enumerate(p['blocks'])))
print('Factorial mask bits low to high:',p['extra'])
