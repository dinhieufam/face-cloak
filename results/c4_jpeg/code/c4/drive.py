import json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
REPO=Path("/content/face-cloak"); DEADLINE=float(open("/content/deadline").read()); left=lambda:(DEADLINE-time.time())/60
IB=["A person walking in the street","A person getting on a bus"]; KEYS=("C4 ","ε=","Error","to generate","generations.csv","results.csv","clean ","cloak ","random ","done,","found no face")
def sh(root,*a):
    p=subprocess.Popen(list(map(str,a)),cwd=REPO,env=dict(os.environ,FACECLOAK_OUTPUT_ROOT=str(REPO/root),PYTHONPATH=str(REPO/"src")),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace"); tail=[]
    for l in p.stdout:
        tail=(tail+[l])[-25:]
        if any(k in l for k in KEYS) and "%|" not in l and "memory alloc" not in l: print(l.rstrip()[:220],flush=True)
    if p.wait(): print("".join(tail)); raise SystemExit("FAILED")
def cloak(root,ids): sh(root,"python","-u","/content/c4.py",REPO/root,"C4_jpeg","C2_face_only",",".join(ids))
def attack(root,src,q,*extra,rand=False):
    e=f"{src}__q{q or 0}"; (REPO/root/e/"cloak_out").mkdir(parents=True,exist_ok=True); (REPO/root/e/"cloak_out/manifest.csv").write_text((REPO/root/src/"cloak_out/manifest.csv").read_text())
    print(f"-- attack {root} {e} | {left():.0f} min left",flush=True)
    sh(root,"python","-u","scripts/run_inpaint_eval.py","--config","configs/base.yaml",f"exp_name={e}",f"inpaint.jpeg_quality={q or 'null'}",f"inpaint.include_random={str(rand).lower()}",*extra)
def sim(root,e): d=pd.read_csv(REPO/root/e/"inpaint_out/results.csv"); d=d[(d.branch=="cloak")&~d.nsfw.astype(bool)]; return d.set_index(["img_id","prompt_id","seed"]).sim
man=lambda root:list(pd.read_csv(REPO/root/"C2_face_only/cloak_out/manifest.csv").img_id)
# A. dev set
dev=man("runs"); print("=== A dev",len(dev),flush=True); cloak("runs",dev[:1]); cloak("runs",dev)
for q in (75,None,50):
    for s in ("C2_face_only","C4_jpeg"): attack("runs",s,q)
d={q:(sim("runs",f"C2_face_only__q{q}")-sim("runs",f"C4_jpeg__q{q}")).dropna() for q in (0,75,50)}
for q,v in d.items(): print(f"GATE q{q}: C2f - C4 = {v.mean():+.3f} (n={len(v)}, better {(v>0).mean():.0%})",flush=True)
if d[75].mean()<.03: print("GATE_FAILED: no useful JPEG gain on dev, benchmark not run"); sys.exit(0)
# B. benchmark, attacker mask 1, cloak never saw it
X=("mask.dilate_px=1000","inpaint.prompts="+json.dumps(IB),"inpaint.prompt_ids=[0,1]","inpaint.seeds=[0]")
ids=man("runs_ib"); print("=== B benchmark",len(ids),flush=True)
for s,r in (("E0_baseline",True),("C2_face_only",False)): attack("runs_ib",s,75,*X,rand=r)
n=0
while n<len(ids) and left()>3*2.8+8:
    cloak("runs_ib",ids[n:n+3]); n+=3; print(f"CLOAKED {min(n,len(ids))}/{len(ids)} | {left():.0f} min left",flush=True)
for q in (75,None): attack("runs_ib","C4_jpeg",q,*X)
print("ALL_DONE",flush=True)
