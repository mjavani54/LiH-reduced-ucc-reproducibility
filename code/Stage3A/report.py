import stage3a as s
from stage3a import root,sha,check,json,zipfile,sys,np
import csv
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root/'stage3a_full.zip')
check(z.testzip() is None,'zip')
get=lambda k:json.loads(z.read(k+'.json'))
lock=get('protocol')
for k,v in lock['hashes'].items():check(sha(k)==v,k)
plans=s.build(lock['mode']=='full')
rows=[];summary=[]
def distance(a,b):return max(0.,1-float(a@b)**2)
for k,p in plans.items():
    old=lock['plans'][k]
    check(p['orders']==old['orders'] and np.allclose(p['starts'],old['starts']) and abs(p['exact']-old['exact'])<1e-9,'plan')
    h,G=s.systems[k]
    w,v=np.linalg.eigh(h)
    states={};energies={};initial={}
    for label,ids in p['orders'].items():
        g=[G[i] for i in ids]
        runs=get(k+'_'+label)
        check(len(runs)==len(p['starts']),'count')
        best=min(runs,key=lambda a:a['E'])
        for a in runs:
            e,grad,y=s.state_and_gradient(a['theta'],h,g,0)
            check(abs(e-a['E'])<1e-10 and abs(max(abs(grad))-a['grad'])<1e-8,'replay')
            if a is best:states[label]=y
        energies[label]=best['E']
        # Identical nonzero amplitudes by generator, before reoptimization.
        x=np.random.default_rng(719).normal(0,.1,len(ids))
        initial[label]=s.state_and_gradient(x[[sorted(ids).index(i) for i in ids]],h,g,0)[2]
        rows.append(dict(case=k,order=label,N=len(ids),E_Ha=best['E'],error_mHa=1000*abs(best['E']-w[0]),
                     infidelity_vs_FCI=distance(states[label],v[:,0]),infidelity_vs_ascending=distance(states[label],states['ascending']),
                     gradient=best['grad'],success=best['success'],spread_Ha=max(a['E'] for a in runs)-best['E'],
                     improvement_extra_Ha=min(a['E'] for a in runs[:3])-best['E'],
                     archived_E=p['saved'].get(label,{}).get('E'),calls=sum(a['calls'] for a in runs)))
    ad='adapt' in states
    result=dict(case=k,N=len(ids),range_mHa=1000*(max(energies.values())-min(energies.values())),
        adapt_minus_ascending_Ha=energies['adapt']-energies['ascending'] if ad else None,
        optimized_infidelity=distance(states['adapt'],states['ascending']) if ad else None,
        probe_infidelity=distance(initial['adapt'],initial['ascending']) if ad else None,
        worst_optimized_infidelity_vs_ascending=max(distance(y,states['ascending']) for y in states.values()))
    summary.append(result)
    print(k,*(f'{x:.6g}' if x!=None else '-' for x in list(result.values())[2:]))
for tag,a in [('orders',rows),('summary',summary)]:
    with (root/(lock['mode']+'_'+tag+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=a[0].keys());writer.writeheader();writer.writerows(a)
print('Verified',len(rows),'orders. Best-fit warnings',sum(not x['success'] for x in rows),
      'gradient >1e-7',sum(x['gradient']>1e-7 for x in rows),'max improvement extra Ha',max(x['improvement_extra_Ha'] for x in rows))

