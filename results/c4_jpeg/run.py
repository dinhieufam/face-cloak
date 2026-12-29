"""Continue the C4 experiments from the saved cloaks. Needs a CUDA GPU (a free Colab T4 is enough). Every step resumes.

  python results/c4_jpeg/run.py eval  --method C4_jpeg --jpeg 75 --limit 1     # smoke test: must reproduce the saved scores
  python results/c4_jpeg/run.py eval  --method C4_jpeg --jpeg 50               # a new condition
  python results/c4_jpeg/run.py cloak --name C5_mine                           # make cloaks with code/c4/c4.py (edit it first)
  python results/c4_jpeg/run.py eval  --method C5_mine --jpeg 75

--data bench (InpaintGuardBench, 26 people) or ffhq (10 dev images). Output: runs/c4/<data>/.
"""
import argparse, json, os, subprocess, sys, tarfile
from pathlib import Path
import pandas as pd
H=Path(__file__).resolve().parent; REPO=H.parents[1]
PROMPTS=["A person walking in the street","A person getting on a bus"]   # two neutral prompts of the benchmark
SAVED={"E0_baseline":"E0","C2_face_only":"C2","C4_jpeg":"C4"}

def root_of(data):
    base=REPO/"runs/c4"
    if not (base/data/"_shared").exists():
        base.mkdir(parents=True,exist_ok=True)
        with tarfile.open(H/f"data/{data}.tar") as t: t.extractall(base,filter="data")
    return base/data
def sh(root,*a): subprocess.run([sys.executable,"-u",*map(str,a)],cwd=REPO,check=True,env=dict(os.environ,FACECLOAK_OUTPUT_ROOT=str(root),PYTHONPATH=str(REPO/"src")))

def check(root,exp,name):
    """Compare with the scores in csv/ when this condition was already run."""
    f=H/f"csv/{name}.csv"
    if not f.exists(): return
    K=["img_id","prompt_id","seed","branch"]; m=pd.read_csv(root/exp/"inpaint_out/results.csv")[K+["sim"]].merge(pd.read_csv(f)[K+["sim"]],on=K,suffixes=("","_saved")).dropna()
    d=(m.sim-m.sim_saved).abs(); print(f"\nCHECK against csv/{f.name}: {len(m)} scores, mean |difference| {d.mean():.4f}, max {d.max():.4f}")

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); s=p.add_subparsers(dest="cmd",required=True)
    e=s.add_parser("eval"); e.add_argument("--method",required=True); e.add_argument("--jpeg",type=int,default=0,help="0 = no compression")
    e.add_argument("--mask",type=int,choices=(0,3),default=0,help="which benchmark mask the attacker uses"); e.add_argument("--random",action="store_true",help="also score random noise (E0_baseline only)")
    c=s.add_parser("cloak"); c.add_argument("--name",required=True)
    for q in (e,c): q.add_argument("--data",choices=("bench","ffhq"),default="bench"); q.add_argument("--limit",type=int,help="first N people only")
    a=p.parse_args(); root=root_of(a.data)
    if a.cmd=="cloak":
        if a.name in SAVED: p.error(f"{a.name} is a saved cloak set, choose another name")
        ids=list(pd.read_csv(root/"C2_face_only/cloak_out/manifest.csv").img_id)[:a.limit]
        return sh(root,H/"code/c4/c4.py",root,a.name,"C2_face_only",",".join(ids))
    if a.random and a.method!="E0_baseline": p.error("--random needs --method E0_baseline")
    man=pd.read_csv(root/a.method/"cloak_out/manifest.csv")[:a.limit]
    exp=f"{a.method}__q{a.jpeg}"+("_m3" if a.mask==3 else "")+(f"_first{a.limit}" if a.limit else "")
    (root/exp/"cloak_out").mkdir(parents=True,exist_ok=True); man.to_csv(root/exp/"cloak_out/manifest.csv",index=False)
    x=[f"mask.dilate_px={1000+a.mask}","inpaint.prompts="+json.dumps(PROMPTS),"inpaint.prompt_ids=[0,1]","inpaint.seeds=[0]"] if a.data=="bench" else []
    sh(root,REPO/"scripts/run_inpaint_eval.py","--config",REPO/"configs/base.yaml",f"exp_name={exp}",f"inpaint.jpeg_quality={a.jpeg or 'null'}",f"inpaint.include_random={str(a.random).lower()}",*x)
    if a.mask==0 and a.method in SAVED: check(root,exp,f"{a.data}_q{a.jpeg}_{SAVED[a.method]}")
if __name__=="__main__": main()
