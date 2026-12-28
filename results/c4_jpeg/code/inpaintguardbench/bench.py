"""InpaintGuardBench (32 people). Defender: MediaPipe mask only. Attacker: the benchmark's own masks (never shown to the cloak)."""
import json, os, re, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from PIL import Image
REPO=Path("/content/face-cloak"); R=REPO/"runs_ib"; B=Path("/content/bench/x/diffusionguard_dataset")
os.environ["FACECLOAK_OUTPUT_ROOT"]=str(R); sys.path.insert(0,str(REPO/"src"))
PROMPTS=["A person walking in the street","A person getting on a bus"]   # neutral ones of the benchmark's 10
RING=10
def sh(*a):
    p=subprocess.Popen(list(map(str,a)),cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
    for l in p.stdout:
        if any(k in l for k in ("ε=","Error","error:","to do","to generate","results.csv","generations.csv","mean_sim","cloak ","clean ","random ","No face","found no face","lowered")) and "%|" not in l and "memory allocation" not in l: print(l.rstrip()[:230],flush=True)
    if p.wait(): raise SystemExit(f"FAILED {a}")
def gray(p):
    im=Image.open(p); im=Image.alpha_composite(Image.new("RGBA",im.size,"black"),im) if im.mode=="RGBA" else im
    return (np.asarray(im.convert("L"))>127).astype(np.uint8)
def iid(n): return "selfie_"+re.sub(r"[^A-Za-z0-9_-]+","_",Path(n).stem).strip("_")

names=[n for n in json.load(open(B/"dataset_info.json")) if "_human_" in n]
f=[n for n in names if n.startswith("orig")]; s=[n for n in names if n.startswith("side")]
names=sorted(names,key=lambda n:(f.index(n)/len(f) if n in f else s.index(n)/len(s)))   # front/side interleaved: partial runs stay balanced
print("people:",len(names),"front",len(f),"side",len(s),flush=True)

# --- masks: defender (MediaPipe; retry on a zoomed crop when the face is small)
from facecloak.config import load_config, get_paths
from facecloak.masks import face_oval_mask, get_landmarker
cfg=load_config(REPO/"configs/base.yaml"); P=get_paths(cfg); P.masks.mkdir(parents=True,exist_ok=True)
lm=None; usable=[]; info=[]
for n in names:
    i=iid(n); fp,ip=P.masks/f"{i}_face.png",P.masks/f"{i}_inpaint.png"; bm=gray(B/n.replace(".png","_0.png"))
    if not ip.exists():
        lm=lm or get_landmarker(P.shared,cfg["mask"]["landmarker_url"],cfg["mask"]["min_face_conf"])
        rgb=np.asarray(Image.open(B/n).convert("RGB")); how="full"; m=face_oval_mask(lm,rgb)
        ys,xs=np.nonzero(bm)
        def ok(m): return m is not None and (bm[m>0].mean()>.5)
        if not ok(m):
            how="crop"; h=int(max(np.ptp(xs),np.ptp(ys))*.9)+8; cx,cy=int(xs.mean()),int(ys.mean())
            x0,y0,x1,y1=max(0,cx-h),max(0,cy-h),min(512,cx+h),min(512,cy+h); c=rgb[y0:y1,x0:x1]
            k=512/max(c.shape[:2]); q=face_oval_mask(lm,cv2.resize(c,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)); m=None
            if q is not None:
                m=np.zeros((512,512),np.uint8); m[y0:y1,x0:x1]=cv2.resize(q,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)
        if not ok(m): print("SKIP no usable MediaPipe face:",n,flush=True); continue
        Image.fromarray(m).save(fp); Image.fromarray(255-m).save(ip); info.append((i,how))
    usable.append(n)
print("usable:",len(usable),"| via crop:",[a for a,h in info if h=="crop"],flush=True)
# --- masks: attacker k -> stored under dilate100k so it gets its own directory and cache key
for k in (0,3):
    d=P.shared/f"masks/dilate{1000+k}"; d.mkdir(parents=True,exist_ok=True)
    for n in usable:
        a=gray(B/n.replace(".png",f"_{k}.png")); Image.fromarray(a*255).save(d/f"{iid(n)}_face.png"); Image.fromarray(255-a*255).save(d/f"{iid(n)}_inpaint.png")

def compose():
    """C2 -> noise only on the MediaPipe face + ring"""
    df=pd.read_csv(R/"C2_identity_maskaware/cloak_out/manifest.csv"); out=[]
    im=lambda p:np.asarray(Image.open(R/p).convert("RGB"))
    for r in df.to_dict("records"):
        x,c=im(r["clean_path"]),im(r["cloak_path"]); fm=gray(P.masks/f"{r['img_id']}_face.png")
        keep=cv2.dilate(fm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*RING+1,)*2))>0; y=np.where(keep[...,None],c,x)
        p=f"C2_face_only/cloak_out/images/{r['img_id']}/cloak_eps16.png"; (R/p).parent.mkdir(parents=True,exist_ok=True); Image.fromarray(y).save(R/p)
        r.update(cloak_path=p,exp="C2_face_only",psnr_cloak=10*np.log10(255**2/np.mean((y.astype(float)-x)**2))); out.append(r)
    pd.DataFrame(out).to_csv(R/"C2_face_only/cloak_out/manifest.csv",index=False)

def cloak(exp,chunk,*extra):
    sh("python","-u","scripts/run_cloak.py","--config",f"configs/experiments/{exp}.yaml","data.ids_file=null",
       "data.selfie_paths="+json.dumps([str(B/n) for n in chunk]),*extra)
def attack(src,k,rand):
    e=f"{src}__m{k}"; (R/e/"cloak_out").mkdir(parents=True,exist_ok=True)
    (R/e/"cloak_out/manifest.csv").write_text((R/src/"cloak_out/manifest.csv").read_text())
    sh("python","-u","scripts/run_inpaint_eval.py","--config","configs/base.yaml",f"exp_name={e}",f"mask.dilate_px={1000+k}",
       "inpaint.prompts="+json.dumps(PROMPTS),"inpaint.prompt_ids=[0,1]","inpaint.seeds=[0]",f"inpaint.include_random={str(rand).lower()}")
chunks=[usable[:2]]+[usable[i:i+6] for i in range(2,len(usable),6)]
n=0
for c in chunks:
    n+=len(c); print(f"=== CHUNK up to image {n}/{len(usable)}",flush=True)
    cloak("E0_baseline",c); cloak("C2_identity_maskaware",c,"cloak.batch_size=1"); compose()
    attack("E0_baseline",0,True); attack("C2_face_only",0,False); print(f"CHUNK_DONE {n}",flush=True)
for src,rand in (("E0_baseline",True),("C2_face_only",False)): attack(src,3,rand)
print("ALL_DONE",flush=True)
