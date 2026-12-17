"""Validate the grid and summarize paired costs."""
from stage3c import *
from statistics import median
def report(path):
    z=zipfile.ZipFile(path)
    check(z.testzip() is None,'CRC')
    p=json.loads(z.read('protocol.json'))
    for f,h in p['hashes'].items():check(sha(root/f)==h,f)
    rows={}
    for name,(s,ids) in p['circuits'].items():
        check(circuits()[name]==[s,ids],'membership')
        for top,l,r in itertools.product(['all','line','heavy'],p['levels'],p['seeds']):
            x=json.loads(z.read(f'{name}_{top}_{l}_{r}.json'))
            check([name,top,l,r,len(ids),dims[s][0]*2]==[x[k] for k in ['name','top','level','seed','N','width']],'grid')
            check(0<x['cx_depth']<=x['cx'] and x['cx_depth']<=x['depth']<=x['cx']+x['u'],'counts')
            rows[name,top,l,r]=x
    tag=p['mode']+'_'+p['versions'][0]
    print(tag,len(rows),'records')
    def emit(k,items):
        with (root/(tag+'_'+k+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
    emit('raw',list(rows.values()))
    if p['mode']=='smoke':return
    with (root/'matched_circuit_resources.csv').open() as f:
        for a in csv.DictReader(f):
            x=rows[a['support'],'all',3,20261012]
            match=all(x[k]==int(a['compiled_'+k]) for k in ('cx','u','depth'))
            print('archive',x['name'],x['cx'],match)
            if p['versions'][0]=='2.5.2':check(match,'archive mismatch')
    summary=[];paired=[]
    for (name,top,l) in sorted(set(k[:3] for k in rows)):
        v=[rows[name,top,l,r] for r in p['seeds']]
        s=v[0]['system'];base='full99' if s=='LiH' else s+'_full'
        b=[rows[base,top,l,r] for r in p['seeds']]
        x=dict(name=name,top=top,level=l,N=v[0]['N'])
        for k in ('cx','cx_depth','depth','u'):
            a=[i[k] for i in v];x[k]=median(a);x[k+'_min']=min(a);x[k+'_max']=max(a)
            x[k+'_saving_pct']=median(100*(1-i[k]/j[k]) for i,j in zip(v,b))
        summary.append(x)
        if l==3 and name in ('LiH_rank','partner47','full99','H4_rank','BeH2_rank'):
            print(name,top,x['cx'],x['depth'],round(x['cx_saving_pct'],2))
        if '_chem_' in name or '_tight_' in name:
            for i in v:
                f=rows[s+'_rank',top,l,i['seed']]
                paired.append(dict(system=s,name=name,threshold=name.split('_')[1],top=top,level=l,seed=i['seed'],
                    rank_cx=f['cx'],adapt_cx=i['cx'],rank_depth=f['depth'],adapt_depth=i['depth'],ratio=f['cx']/i['cx']))
    emit('summary',summary);emit('paired',paired)
    for s,k in [('LiH','chem'),('LiH','tight'),('H4','chem'),('BeH2','chem')]:
        for top in ['all','line','heavy']:
            a=[x['ratio'] for x in paired if x['system']==s and x['threshold']==k and x['level']==3 and x['top']==top]
            print(s,k,top,'median rank/ADAPT CX',round(median(a),3),'rank lower',sum(v<1 for v in a),'of',len(a))
if __name__=='__main__':report(sys.argv[1] if len(sys.argv)>1 else root/'stage3c_full.zip')
