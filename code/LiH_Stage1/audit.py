"""EST-100913: controlled replay of submitted LiH ranking and selection."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
import sys, json, hashlib, argparse, random, platform, time, itertools, zipfile
from pathlib import Path
import numpy as np
import pandas, scipy, pyscf
root=Path(__file__).resolve().parent
ext=root/'post_review_extension'
data=ext/'results'
sys.path.insert(0,str(ext))
import lih_benchmark_extension as b
m=b.import_modules(root)
p=m.p7c
pool=p.expanded_pool()
v,_=b.load_frozen_supports(root)
base=set(v['compact10'])
ref=set(v['spin_complete_candidate47'])
internal=set(range(4))|set(range(9,13))|{18+9*i+j for i in range(4) for j in range(4)}
external=set(range(99))-internal
blocks=b.partner_blocks(m,pool,external)
H,meta=b.load_systems(data)
key=b.geometry_key(1.595)
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(b.json_ready(obj),allow_nan=False,indent=1))
    tmp.replace(path)
def read(path):
    return json.loads(path.read_text())
def gap(a,c,variant):
    if variant=='gap': return abs(a-c)
    if variant=='absdiff': return abs(abs(a)-abs(c))
    return abs(a)-abs(c)
def prefix(order):
    s=base.copy()
    for block in order:
        s.update(block)
        if len(s)>=47: return s
    raise RuntimeError('short ranking')
def describe(s):
    return dict(ids=sorted(s),n=len(s),both_8_17={8,17}<=s,missing=sorted(ref-s),
                extra=sorted(s-ref),jaccard=len(ref&s)/len(ref|s))
def rank(h,source):
    system=p.ExpandedSystem(key,1.595,h,0.,float(np.linalg.eigvalsh(h)[0]),0.,
                            float(abs(h-h.T).max()),True)
    rows=p.rank_external_operators(system,pool,internal,base,1e-8)
    original=list(p.external_ranking(rows))
    check(set(original)==external and len(original)==75,'unexpected pool')
    hf=p.determinant_index(0,0)
    raw={}
    for i,r in enumerate(rows):
        j=r['directly_excited_determinant_index']
        check((i<18)==(len(pool[i][0])==1),'unexpected singles indices')
        raw[i]=(float(h[j,hf]),float(h[j,j]),float(h[hf,hf]))
    rec=dict(raw_coupling_target_reference_Ha=raw,
             max_abs_single_Ha=max(abs(raw[i][0]) for i in range(18)),conditions={})
    for variant,floor,zero in itertools.product(('gap','absdiff','signed_absdiff'),(1e-8,1e-18),(False,True)):
        scores={}
        hits=[]
        for i,(x,a,c) in raw.items():
            d=gap(a,c,variant)
            if d<floor and i in external: hits.append(i)
            scores[i]=(0. if zero and i<18 else abs(x))/max(d,floor)
        ids=sorted(external,key=lambda i:(-scores[i],i))
        order=sorted(blocks,key=lambda t:(-max(scores[i] for i in t),t))
        if variant=='gap' and floor==1e-8 and not zero:
            check(ids==original and all(scores[i]==r['en_amplitude_score'] for i,r in enumerate(rows)),
                  'score mismatch with submitted implementation')
            if source=='archive':
                arch=read(data/'spin_partner_block_ranking.json')
                check([list(t) for t in order]==[a['global_ids'] for a in arch] and prefix(order)==ref,
                      'archived block path mismatch')
                check(set(ids[:36])|base==set(v['chemical_boundary46']),'46 mismatch')
                check(set(ids[:37])|base==ref,'47 mismatch')
        tag=f"{variant}_{floor:.0e}_"+('zero' if zero else 'raw')
        rec['conditions'][tag]=dict(scores=scores,floored_external=hits,individual_order=ids,
            individual=describe(base|set(ids[:37])),block_order=order,
            pair_rank=order.index((8,17))+1,block=describe(prefix(order)))
    return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['smoke','rank','full'])
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    out=(args.output or root/('results_'+args.mode)).resolve()
    out.mkdir(exist_ok=True,parents=True)
    for name,sha in read(root/'inputs.json').items():
        check(digest(root/name)==sha,'Changed input: '+name)
    env=dict(mode=args.mode,commit='044a7ea69fb648b500348b2328859611edde4a13',
             python=sys.version,system=platform.platform(),script=digest(Path(__file__)),
             inputs=digest(root/'inputs.json'),versions={x.__name__:x.__version__ for x in (pyscf,np,pandas,scipy)})
    if (out/'environment.json').exists():
        check(read(out/'environment.json')==env,'Choose a fresh --output directory for this environment')
    else:
        check(not list(out.iterdir()),'Use an empty output directory')
        save(out/'environment.json',env)
    exact={}
    for k,h in H.items():
        h.flags.writeable=False
        exact[k]=float(np.linalg.eigvalsh(h)[0])
        check(h.shape==(100,100) and abs(h-h.T).max()<1e-10 and
              abs(exact[k]-meta[k]['exact_2e10o_total_energy_ha'])<1e-9,'matrix audit failed '+k)
    check(len(H)==7 and gap(-3,2,'gap')==5 and gap(-3,2,'absdiff')==1,'input check')
    ranks={'archive':rank(H[key],'archive')}
    if args.mode!='smoke':
        for tol in (1e-10,1e-12,1e-14):
            systems,info=b.build_systems(m,[1.595],tol)
            tag=f'scf_{tol:.0e}'
            ranks[tag]=rank(systems[key],tag)
            ranks[tag]['scf_audit']=info
            old=read(data/'ranking_sensitivity_rankings.json')[tag+'_floor_1e-08']
            ranks[tag]['historical_top37_match']=set(old[:37])==set(ranks[tag]['conditions']['gap_1e-08_raw']['individual_order'][:37])
    save(out/'rankings.json',ranks)
    tasks={}
    def register(s,label):
        tasks.setdefault(tuple(sorted(s)),[]).append(label)
    register(ref,'reference')
    register(set(v['chemical_boundary46']),'boundary')
    for src,rec in ranks.items():
        for tag,cond in rec['conditions'].items():
            for mode in ('individual','block'):
                register(cond[mode]['ids'],src+'_'+tag+'_'+mode)
    archive=ranks['archive']['conditions']
    for mode in ('raw','zero'):
        c=archive['gap_1e-08_'+mode]
        print(mode,'pair rank',c['pair_rank'],'block prefix',c['block'],flush=True)
    zero=archive['gap_1e-08_zero']
    ties=[]
    for cutoff in (0.,1e-14):
        def block_score(t):
            value=max(zero['scores'][i] for i in t)
            return value if value>cutoff else 0.
        for seed in range(-1,101):
            candidates=blocks.copy()
            label='ascending' if seed==-1 else 'reverse' if seed==0 else str(b.BASE_SEED+seed)
            if seed==0: candidates.reverse()
            if seed>0: random.Random(b.BASE_SEED+seed).shuffle(candidates)
            candidates.sort(key=lambda t:-block_score(t))
            s=prefix(candidates)
            ties.append(dict(cutoff=cutoff,rule=label,pair_rank=candidates.index((8,17))+1,**describe(s)))
            register(s,f'zero_{cutoff}_{label}')
    save(out/'ties.json',ties)
    # Secondary matched-composition control, independent of unthresholded ranking.
    fixed={i for i in ref if i>=18}|base
    singles=[t for t in blocks if max(t)<18]
    check(len(singles)==5 and len(fixed)==41,'unexpected matched control')
    for combo in itertools.combinations(singles,3):
        register(fixed.union(*combo),'matched_'+str(combo))
    save(out/'supports.json',[dict(**describe(set(s)),labels=labels) for s,labels in tasks.items()])
    print(len(tasks),'distinct supports',flush=True)
    summary={}
    if args.mode!='rank':
        run_energies(out,tasks,summary,args.mode,exact,archive)
    save(out/'summary.json',summary)
    dest=out.with_suffix('.zip') if not out.suffix else Path(str(out)+'.zip')
    check(not dest.exists() or zipfile.is_zipfile(dest),'unexpected destination')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob('*.json')): z.write(f,f.name)
    print('Finished:',dest)
 
def run_energies(out,tasks,summary,mode,exact,archive):
    def solve(ids,bond):
        k=b.geometry_key(bond)
        ids=sorted(ids)
        name=hashlib.sha256(str(ids).encode()).hexdigest()[:20]+'_'+k
        file=out/('fit_'+name+'.json')
        if file.exists():
            cached=read(file)
            check(cached['ids']==ids and cached['bond']==bond,'cache mismatch')
            return cached
        seed=b.BASE_SEED+int(round(1000*bond))+len(ids)
        runs=[]
        for i,x in enumerate(b.deterministic_starts(len(ids),seed,3)):
            start=time.perf_counter()
            r=b.optimize_support(m,H[k],pool,ids,[x])
            r.update(start_id=i,seconds=time.perf_counter()-start)
            runs.append(r)
        best=min(runs,key=lambda r:r['energy_total_ha'])
        delta=best['energy_total_ha']-exact[k]
        check(delta>=-1e-9,'variational violation')
        item=dict(ids=ids,bond=bond,seed=seed,starts=runs,exact_Ha=exact[k],
                  error_Ha=abs(delta),signed_error_Ha=delta,best_start=best['start_id'],
                  s2=best['s2'],gradient_inf=best['gradient_infinity_norm'],
                  stationary=best['gradient_infinity_norm']<=b.GRADIENT_TARGET,
                  spread_Ha=max(r['energy_total_ha'] for r in runs)-best['energy_total_ha'])
        save(file,item)
        return item
    for n,(s,labels) in enumerate(tasks.items()):
        if mode=='smoke' and not ('reference' in labels or 'archive_gap_1e-08_zero_block' in labels): continue
        rows=[solve(s,x) for x in ([1.595] if mode=='smoke' else b.ALL_BONDS)]
        worst=max(x['error_Ha'] for x in rows)
        summary[str(n)]=dict(labels=labels,**describe(set(s)),worst_Ha=worst,
            stationary=all(x['stationary'] for x in rows),chemical=worst<=b.CHEMICAL_HA,
            strict_1uHa=worst<=b.STRICT_HA,target_1e_minus_8_Ha=worst<=b.ENERGY_TARGET_HA,
            by_bond=[{k:v for k,v in x.items() if k not in ('starts','ids')} for x in rows])
        print(n,labels[0],'worst error',worst,flush=True)
    if mode=='full':
        paths={}
        for tag in ('gap_1e-08_raw','gap_1e-08_zero'):
            selected=base.copy()
            paths[tag]=[]
            for block in archive[tag]['block_order']:
                selected.update(block)
                rows=[solve(selected,x) for x in b.ORIGINAL_BONDS]
                worst=max(x['error_Ha'] for x in rows)
                hit=worst<=b.ENERGY_TARGET_HA
                paths[tag].append(dict(**describe(selected),added=block,worst_selection_Ha=worst,
                                       stationary=all(x['stationary'] for x in rows),hit=hit))
                save(out/'paths.json',paths)
                print(tag,len(selected),worst,flush=True)
                if hit:
                    paths[tag][-1]['holdout_errors_Ha']={str(x):solve(selected,x)['error_Ha'] for x in b.HOLDOUT_BONDS}
                    break
            save(out/'paths.json',paths)

if __name__=='__main__':
    main()

