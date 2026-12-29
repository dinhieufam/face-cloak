"""C4 = C2 (identity loss, attacker's view, mask jitter), noise only on face + 10 px, with a random differentiable JPEG
of the *upload* at every PGD step. Returns the final iterate (the per-step loss is stochastic, so 'best' would pick lucky steps).
usage: c4.py ROOT EXP SRC_EXP id1,id2,...    (paths/masks come from SRC_EXP's manifest and ROOT/_shared/masks/dilate0)"""
import io, math, random, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
YT=torch.tensor([[16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],[14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],[18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],[49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]]).float()
CT=torch.full((8,8),99.); CT[:4,:4]=torch.tensor([[17,18,24,47],[18,21,26,66],[24,26,56,99],[47,66,99,99]]).float()
A=torch.tensor([[(math.sqrt(1/8) if u==0 else .5)*math.cos((2*x+1)*u*math.pi/16) for x in range(8)] for u in range(8)])
rnd=lambda t:t+(t.round()-t).detach()
def _plane(p,T,q):
    s=5000/q if q<50 else 200-2*q; T=((T.to(p)*s+50)/100).floor().clamp(1,255); a=A.to(p); B,_,H,W=p.shape
    b=p.reshape(B,H//8,8,W//8,8).permute(0,1,3,2,4)-128
    b=a.T@(rnd(a@b@a.T/T)*T)@a+128
    return b.permute(0,1,3,2,4).reshape(B,1,H,W)
def djpeg(x,q):
    """(B,3,H,W) in [0,1] -> same after JPEG quality q, 4:2:0 (PIL's default); straight-through rounding."""
    r,g,b=(rnd(x.clamp(0,1)*255)).split(1,1)
    y=.299*r+.587*g+.114*b; cb=128-.168736*r-.331264*g+.5*b; cr=128+.5*r-.418688*g-.081312*b
    up=lambda t:F.interpolate(t,scale_factor=2,mode="bilinear",align_corners=False)
    y=_plane(y,YT,q); cb=up(_plane(F.avg_pool2d(cb,2),CT,q))-128; cr=up(_plane(F.avg_pool2d(cr,2),CT,q))-128
    return (torch.cat([y+1.402*cr,y-.344136*cb-.714136*cr,y+1.772*cb],1)/255).clamp(0,1)

def main(root,exp,src,ids):
    import cv2, facecloak, numpy as np, pandas as pd
    from PIL import Image
    from facecloak.attacks import load_vae, make_encoder
    from facecloak.config import load_config
    from facecloak.data import load_batch, quantize, seeded_uniform, to_pil, psnr
    from facecloak.identity import face_boxes, load_recognizer, make_decoder, make_identity_objective
    from facecloak.masks import attacker_view, jitter_mask, load_face_masks
    R=Path(root); dev="cuda"; man=pd.read_csv(R/src/"cloak_out/manifest.csv").set_index("img_id"); out=R/exp/"cloak_out"; out.mkdir(parents=True,exist_ok=True)
    mf=out/"manifest.csv"; rows=pd.read_csv(mf).to_dict("records") if mf.exists() else []; have={r["img_id"] for r in rows if (R/r["cloak_path"]).exists()}
    todo=[i for i in ids if i not in have]; print(f"{len(have)} done, {len(todo)} to do",flush=True)
    if not todo: return
    c=load_config(Path(facecloak.__file__).parents[2]/"configs/base.yaml"); vae=load_vae(c["model"]["id"],dev); enc=make_encoder(vae,dev,True); dec=make_decoder(vae,dev,True); rec,size=load_recognizer("facenet_vggface2",dev)
    eps,N=16/255,200
    for i in todo:
        t0=time.time(); rng=random.Random(i); r=man.loc[i].to_dict(); x=load_batch([R/r["clean_path"]],dev); mp=R/f"_shared/masks/dilate0/{i}_face.png"; m=load_face_masks([mp],dev)
        ring=torch.from_numpy(cv2.dilate((m[0,0].cpu().numpy()>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))).float().to(dev)[None,None]
        obj=make_identity_objective(enc,dec,rec,size,x,face_boxes(m),dev,True)
        d=seeded_uniform(i,16,"init",x.shape[1:],0)[None].to(dev)*eps*ring; d=(x+d).clamp(0,1)-x
        for it in range(N):
            d.requires_grad_(True); u=x+d
            if rng.random()<.75: u=djpeg(u,rng.uniform(50,95))
            loss=obj(attacker_view(u,jitter_mask(m,10,rng))).sum()
            if torch.isnan(loss): raise RuntimeError("NaN loss")
            g,=torch.autograd.grad(loss,d); a=.125*eps*(.5 if it>=N//2 else 1)*(.5 if it>=3*N//4 else 1)
            with torch.no_grad(): d=((d-a*g.sign()).clamp(-eps,eps)*ring); d=(x+d).clamp(0,1)-x
        with torch.no_grad():
            y=quantize(x+d); cos={k:obj(attacker_view(v,m)).item() for k,v in (("none",y),("q75",djpeg(y,75)),("q50",djpeg(y,50)))}
        p=f"{exp}/cloak_out/images/{i}/cloak_eps16.png"; (R/p).parent.mkdir(parents=True,exist_ok=True); to_pil(y[0]).save(R/p)
        r.update(img_id=i,exp=exp,cloak_path=p,psnr_cloak=psnr(y,x).item(),id_cos_cloak=cos["none"],id_cos_q75=cos["q75"],id_cos_q50=cos["q50"],latent_dist_cloak=float("nan"),seconds_per_image=time.time()-t0)
        rows.append(r); pd.DataFrame(rows).to_csv(mf,index=False); print(f"C4 {i} {time.time()-t0:.0f}s psnr {r['psnr_cloak']:.1f} cos "+" ".join(f"{k}={v:.3f}" for k,v in cos.items()),flush=True)
if __name__=="__main__": main(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4].split(","))
