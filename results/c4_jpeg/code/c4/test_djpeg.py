import io,glob,sys; sys.path.insert(0,sys.argv[1]); import numpy as np,torch; from PIL import Image; from c4 import djpeg
P=lambda a,b:10*np.log10(1/np.mean((a-b)**2))
for f in sorted(glob.glob(sys.argv[2]+"/ffhq_*/cloak_eps16.png"))[:3]:
    im=Image.open(f).convert("RGB"); x=np.asarray(im,np.float32)/255; t=torch.from_numpy(x).permute(2,0,1)[None]
    for q in (50,75,90):
        b=io.BytesIO(); im.save(b,"JPEG",quality=q); r=np.asarray(Image.open(b).convert("RGB"),np.float32)/255; d=djpeg(t,q)[0].permute(1,2,0).numpy()
        print(q,f"real-vs-input {P(r,x):.1f} dB | ours-vs-real {P(d,r):.1f} dB"); assert P(d,r)>P(r,x)+4
t=t.clone().requires_grad_(True); djpeg(t,75).sum().backward(); print("grad finite",t.grad.isfinite().all().item(),"nonzero",(t.grad!=0).float().mean().item())
