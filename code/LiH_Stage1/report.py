"""Read the result zip without extracting it."""
import sys,json,zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name("results_full.zip")) as z:
    def read(name): return json.loads(z.read(name+'.json'))
    s=read("summary")
    for tag in ["reference","archive_gap_1e-08_zero_block"]:
        r=next(x for x in s.values() if tag in x["labels"])
        print(tag,"N =",r["n"],"missing",r["missing"],"added",r["extra"])
        print(" R (A)      abs error (Ha)      S^2         gradient inf")
        for t in r["by_bond"]:
            print("%6.3f       %12.5e    %12.5e    %12.5e"%(t["bond"],t["error_Ha"],t["s2"],t["gradient_inf"]))
    for name,rows in read("paths").items():
        last=rows[-1]
        print(name,"last size",last["n"],"selection target met",last["hit"],"worst Ha",last["worst_selection_Ha"])
    print("Supports with a best gradient above 1e-7:",[i for i,x in s.items() if not x["stationary"]])
    print("Nonstationary prefix indices (1-based):",[(tag,i) for tag,rows in read("paths").items() for i,x in enumerate(rows,1) if not x["stationary"]])

