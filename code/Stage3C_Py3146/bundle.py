from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
files=[]
for v in ('2.5.2','2.6.3'):
    d=root/'runs'/v
    files.append(d/'packages.txt')
    for f in ['stage3c.log','stage3c_full.zip',f'ladder_{v}.csv']+[f'full_{v}_{s}.csv' for s in ('summary','paired','raw')]:
        if not (d/f).is_file():raise FileNotFoundError(d/f)
        files.append(d/f)
dest=root/'Stage3C_WSL_results.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f,f.relative_to(root/'runs'))
print('Upload:',dest)
