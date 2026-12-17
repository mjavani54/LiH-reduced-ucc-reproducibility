import json,zipfile
def get(t,k):return json.loads(zipfile.ZipFile("upload/"+t+"_full.zip").read(k+".json"))
from pathlib import Path
import csv,io,statistics as st,hashlib
d=Path("Stage5C_figures")
d.mkdir(exist_ok=True)
def emit(n,keys,rows):
 with (d/(n+".csv")).open("w",newline="") as f:
  w=csv.writer(f);w.writerow(keys.split());w.writerows(rows)
a=get("results","summary")
emit("direct","R raw zero",[(x["bond"],1000*x["error_Ha"],1000*y["error_Ha"]) for x,y in zip(a["0"]["by_bond"],a["2"]["by_bond"])])
b=get("stage2d2","results")
emit("validation","R A38 B40",[(x["R"],1000*x["error"],1000*y["error"]) for x,y in zip(b["A38"]["rows"],b["B40"]["rows"])])
m=b["mechanism"]
rows=[]
for j in [0,4,8,12]:
 for rr in zip(*[m["mix_"+str(i)]["rows"] for i in range(j,j+4)]):
  x,y,z,w=[1000*r["error"] for r in rr]
  assert w-y-z+x<0
  rows.append([rr[0]["R"],j,x,y,z,w,w-y-z+x])
emit("interaction","R mask neither S D both contrast",rows)
rows=[]
for s,k in [("H4",10),("BeH2",12)]:
 p=get("stage2d4","protocol")["plans"][s]
 a=[get("stage2d4",s+"_"+str(i)) for i in p["plans"]["RMS"]]
 u=next(x for x in a if len(x[0]["ids"])==k)
 for r,x,y in zip(p["tests"],u,a[-1]):
  f=get("stage2d3",s+"_"+str(r))["fixed"]["full"]["err"]
  rows.append([s,r,x["err"],y["err"],f,x["err"]-f])
emit("controls","system R ranked symmetry full excess",rows)
rows=[]
for rep in range(3):
 a=get("stage3b","LiH_"+str(rep))
 setup=a["cost"]["anchor"]["total"]+a["cost"]["score"]
 for r in a["rows"]:
  v=r["data"]["rank"]["runs"]
  for tol in [1.6,.05]:
   q=next(x for x in r["data"]["adapt"]["path"] if abs(x["E"]-r["exact"])*1000<=tol)
   assert abs(v[0]["E"]-r["exact"])*1000<=tol
   rows.append([rep,r["R"],tol,len(q["ids"]),q["pool"],q["total_calls"],q["elapsed"],setup,v[0]["calls"],v[0]["elapsed"],v[2]["elapsed"]])
emit("timing","rep R tol N pool calls adapt_s setup_once_s fixed_calls fixed1_s fixed3_s",rows)
for tol in [1.6,.05]:
 for i in [4,5,6,8,9,10]:
  print(tol,i,st.median(sum(x[i] for x in rows if x[0]==r and x[2]==tol)+(next(x[7] for x in rows if x[0]==r) if i in [9,10] else 0) for r in range(3)))
z=zipfile.ZipFile("upload/Stage3C_WSL_results.zip")
rows=[]
for v in ["2.5.2","2.6.3"]:
 def read(n):return list(csv.DictReader(io.StringIO(z.read(v+"/"+n+".csv").decode())))
 for r in read("full_"+v+"_paired"):
  if r["system"]=="LiH" and r["level"]=="3":
   rows.append([v,r["top"],r["threshold"],r["name"],r["seed"],r["rank_cx"],r["adapt_cx"],float(r["ratio"])])
 for top in ["all","line","heavy"]:
  for t in ["chem","tight"]:
   x=[r[-1] for r in rows if r[:3]==[v,top,t]]
   assert len(x)==24
   print(v,top,t,st.median(x),sum(i<1 for i in x))
emit("cx","version topology threshold case seed fixed adapt ratio",rows)
emit("sources","archive sha256",[(f.name,hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(Path("upload").glob("*.zip")) if f.stem.split("_")[0] in ["results","stage2c","stage2d2","stage2d3","stage2d4","stage3a","stage3b","Stage3C"]])
