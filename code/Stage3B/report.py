import stage3b as s
from stage3b import *
import statistics,csv,io
med=statistics.median
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root/'stage3b_full.zip')
def get(k):return json.loads(z.read(k+'.json'))
p=get('protocol')
check(z.testzip() is None,'CRC')
for k,v in p['hashes'].items():check(sha(root/k)==v,k)
mode=p['mode']
s.M=lih.import_modules(root)
records=[];costs=[];pairs=[];replays=0
for name,(anc,grid) in design.items():
    rs=grid if mode=='full' else grid[:1]
    G,plans,_,_=prepare(name,anc,rs)
    for rep in range(p['reps']):
        key=f'{name}_{rep}'
        d=get(key)
        check(d['fixed']==plans and [x['R'] for x in d['rows']]==rs,'plan mismatch')
        hs=np.load(io.BytesIO(z.read(key+'.npz')))
        c=d['cost']
        costs.append(dict(system=name,rep=rep,common_s=c['build']['total'],common_map_s=c['build']['map'],
            anchors_s=c['anchor']['total'],anchor_map_s=c['anchor']['map'],score_s=c['score'],screen_s=c['screen']))
        local={}
        for j,row in enumerate(d['rows']):
            h=hs[f'arr_{j}']
            exact=np.linalg.eigvalsh(h)[0]
            check(abs(exact-row['exact'])<1e-9,'exact')
            for k,a in row['data'].items():
                adaptive_case='path' in a
                steps=a['path'] if adaptive_case else a['runs']
                allowed=plans['sym'] if k=='screened' else list(range(len(G)))
                for m,b in enumerate(steps):
                    ids=b['ids'] if adaptive_case else a['ids']
                    if adaptive_case:
                        check(len(set(ids))==m+1 and set(ids)<=set(allowed) and ids[:-1]==(steps[m-1]['ids'] if m else []),'path')
                        check(b['pool']==sum(len(allowed)-i for i in range(m+1)),'pool')
                    else:check(ids==plans[k] and len(steps)==3,'fixed')
                    e,g,_=state_and_gradient(b['theta'],h,[G[i] for i in ids],0)
                    check(abs(b['E']-e)<1e-9 and abs(b['grad']-max(abs(g)))<1e-8 and e>=exact-1e-9,'fit')
                    replays+=1
                def emit(label,b,t,ncalls,nscan,selection,solver):
                    r=dict(system=name,rep=rep,R=row['R'],method=label,N=len(b['ids'] if adaptive_case else a['ids']),
                        err_mHa=1000*abs(b['E']-exact),grad=b['grad'],success=b['success'],
                        seconds=t,fit_s=solver,search_s=selection,joint_calls=ncalls,pool_derivatives=nscan)
                    records.append(r)
                    local.setdefault(label,{})[row['R']]=r
                if adaptive_case:
                    emit(k,steps[-1],a['elapsed'],a['total_calls'],a['pool'],a['search'],a['fit'])
                    for tol,suffix in [(1.6,'chem'),(.05,'tight')]:
                        hit=next((b for b in steps if abs(b['E']-exact)*1000<=tol),None)
                        if hit:emit(k+'_'+suffix,hit,hit['elapsed'],hit['total_calls'],hit['pool'],hit['search'],hit['fit'])
                else:
                    for n in (1,3):
                        b=min(steps[:n],key=lambda x:x['E'])
                        t=steps[n-1]['elapsed']
                        emit(k+str(n),b,t,sum(x['calls'] for x in steps[:n]),0,0,t)

        for fixed in plans:
            for n in (1,3):
                x=fixed+str(n)
                for ad in (['adapt','screened'] if 'sym' in plans else ['adapt']):
                    for tol,suffix in [(1.6,'chem'),(.05,'tight')]:
                        for y in [ad,ad+'_'+suffix]:
                            use=[r for r in rs if r in local.get(y,{}) and max(local[x][r]['err_mHa'],local[y][r]['err_mHa'])<=tol]
                            if not use:continue
                            setup={'rank':c['anchor']['total']+c['score']+c['screen'],'sym':c['screen'],'partner':0}[fixed]
                            baseline=c['screen'] if ad=='screened' else 0
                            xf=sum(local[x][r]['seconds'] for r in use)
                            yf=sum(local[y][r]['seconds'] for r in use)
                            saving=(yf-xf)/len(use)
                            cross=max(1,math.floor((setup-baseline)/saving)+1) if saving>0 else None
                            pairs.append(dict(system=name,rep=rep,fixed=x,adaptive=y,tolerance_mHa=tol,matched=len(use),
                                grid_N=len(rs),bonds=' '.join(map(str,use)),fixed_setup_s=setup,adapt_setup_s=baseline,
                                fixed_total_s=setup+xf,adaptive_total_s=baseline+yf,model_cross=cross,
                                grad_flags=sum(max(local[x][r]['grad'],local[y][r]['grad'])>1e-7 for r in use)))
for tag,rows in [('timings',records),('setup',costs),('paired',pairs)]:
    with (root/(mode+'_'+tag+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('Replayed',replays,'fits. Seconds exclude shared preparation. Crossings are modeled.')
for name in design:
    for x in ('rank1','rank3','sym1','partner1'):
        for ad in ('adapt','adapt_chem','screened_chem','adapt_tight'):
            v=[a for a in pairs if a['system']==name and a['fixed']==x and a['adaptive']==ad and a['tolerance_mHa']==(.05 if ad=='adapt_tight' else 1.6)]
            if v:print(name,x,ad,'matched',v[0]['matched'],'median totals',*(round(med(a[k] for a in v),4) for k in ('fixed_total_s','adaptive_total_s')),'cross', [a['model_cross'] for a in v])

