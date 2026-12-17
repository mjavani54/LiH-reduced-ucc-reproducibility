"""Reconstruct best fits and compute exact finite-family ranks."""
from stage2d4 import *
import csv,statistics
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root/'stage2d4_full.zip')
check(z.testzip() is None,'CRC')
proto=json.loads(z.read('protocol.json'))
for f,h in proto['hashes'].items():check(sha(root/f)==h,'input mismatch')
full=proto['mode']=='full'
print(proto['mode'])
table=[];summary=[];controls=[]
for name,p in proto['plans'].items():
    plan,G,mats,refs=prepare(name)
    check(p==plan,'selection')
    scores={}
    stats=[]
    for mask in masks(p,full):
        rows=json.loads(z.read(f'{name}_{mask}.json'))
        check(len(rows)==(5 if full else 1),'row count')
        subset=ids(p,mask)
        errors=[]
        for a,h,r,ref in zip(rows,mats,p['tests'],refs):
            check(a['ids']==subset and len(a['runs'])==3,'membership')
            best=min(a['runs'],key=lambda x:x['E'])
            e,g,v=state_and_gradient(best['theta'],h,[G[i] for i in subset],0)
            check(abs(e-best['E'])<1e-10 and best['E']==a['E'] and abs(max(abs(g))-a['grad'])<1e-9,'fit replay')
            err=1000*(e-ref['exact'])
            check(abs(err-a['err'])<1e-7 and err>=-1e-6,'error')
            errors.append(err)
            stats.append((not best['success'],a['grad']))
            table.append(dict(molecule=name,mask=mask,count=len(subset),R=r,error_mHa=err,
                excess_full_mHa=err-ref['fixed']['full']['err'],max_gradient=a['grad'],success=best['success'],
                evaluations=a['evals'],seconds=a['seconds'],ids=' '.join(map(str,subset))))
        scores[mask]=errors
    print(name,'fits',len(stats),'status warnings',sum(a for a,b in stats),
          'gradient >1e-7',sum(b>1e-7 for a,b in stats),'max',max(b for a,b in stats))
    allmask=2**len(p['blocks'])-1
    for r,ref,e in zip(p['tests'],refs,scores[allmask]):
        path=ref['adapt']['path']
        item=dict(molecule=name,R=r,symmetry_mHa=e,full_mHa=ref['fixed']['full']['err'],
             original_RMS_mHa=ref['fixed']['RMS']['err'],adapt_mHa=path[-1]['err'],
             adapt_N=len(path),first_adapt_N=next((len(a['ids']) for a in path if a['err']<=1.6),None),
             adapt_pool_calls=ref['adapt']['pool_evals'],adapt_fit_calls=ref['adapt']['evals'],
             exploratory22_mHa=read(root/'exploratory_full.json')[f'{name}_{r}']['error_mHa'] if name=='BeH2' else None)
        controls.append(item)
        print(r,'sym vs full mHa',round(e,8),round(item['full_mHa'],8))
    if not full:continue
    for rule,path in p['plans'].items():
        for m in path:
            k=len(ids(p,m))
            candidates=[j for j in scores if len(ids(p,j))==k]
            w=max(scores[m])
            vals=[max(scores[j]) for j in candidates]
            better=sum(v<w-1e-6 for v in vals)
            tied=sum(abs(v-w)<=1e-6 for v in vals)
            observed=[max(x-r['fixed']['full']['err'] for x,r in zip(scores[j],refs)) for j in candidates]
            item=dict(molecule=name,rule=rule,mask=m,count=k,rank=1+better,ties=tied,N=len(vals),
                 worst_mHa=w,median_mHa=statistics.median(vals),best_mHa=min(vals),
                 worst_excess_mHa=observed[candidates.index(m)],rank_excess=1+sum(v<observed[candidates.index(m)]-1e-6 for v in observed),
                 chemical_points=sum(x<=1.6 for x in scores[m]),max_grad=max(x['max_gradient'] for x in table if x['molecule']==name and x['mask']==m))
            summary.append(item)
            matched=[next((a['err'] for a in ref['adapt']['path'] if len(a['ids'])==k),None) for ref in refs]
            item['adapt_same_count_worst_mHa']=max(matched) if None not in matched else None
            item['wins_vs_adapt_points']=sum(x<y-1e-6 for x,y in zip(scores[m],matched)) if None not in matched else None
            item['best_masks']=' '.join(str(j) for j,v in zip(candidates,vals) if abs(v-min(vals))<=1e-6)
            item['mean_random_mHa']=statistics.mean(vals)
            item['median_chemical_points']=statistics.median(sum(x<=1.6 for x in scores[j]) for j in candidates)
            print(rule,k,'rank',1+better,'of',len(vals),'ties',tied,'worst/median/best',
                  *(round(x,5) for x in (w,item['median_mHa'],min(vals))),'passes',item['chemical_points'])
for tag,rows in [('fits',table),('ranking',summary),('controls',controls)]:
    if rows:
        with (root/(proto['mode']+'_'+tag+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
print('Replayed',len(table),'best fits')

