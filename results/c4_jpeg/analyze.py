"""Paired comparison from the per-edit scores in csv/. Run: python results/c4_jpeg/analyze.py"""
import csv, random
from pathlib import Path
from statistics import mean
C=Path(__file__).parent/"csv"; TAU=.1493
def load(n,b): return {(r["img_id"],r["prompt_id"],r["seed"]):r for r in csv.DictReader(open(C/f"{n}.csv")) if r["branch"]==b}
ok=lambda r:r["nsfw"]=="False" and r["sim"]!=""
def show(title,B,view=""):
    K=sorted(k for k in B["C4"] if view in k[0] and all(k in b and ok(b[k]) for b in B.values())); S=lambda m,k:float(B[m][k]["sim"])
    print(f"\n{title} {view or 'all'}: {len(K)} edits, {len({k[0] for k in K})} people")
    for m in B: print(f"  {m:7} mean sim {mean(S(m,k) for k in K):.3f}  below tau {mean(S(m,k)<TAU for k in K):.0%}")
    for m in B:
        if m=="C4": continue
        d={}
        for k in K: d.setdefault(k[0],[]).append(S(m,k)-S("C4",k))
        f=lambda ids:mean(x for i in ids for x in d[i]); ids=list(d); rnd=random.Random(0); bs=sorted(f(rnd.choices(ids,k=len(ids))) for _ in range(4000))
        print(f"  {m} - C4: {f(ids):+.3f} [{bs[100]:+.3f}, {bs[3899]:+.3f}], C4 better for {sum(mean(x)>0 for x in d.values())}/{len(d)} people")
for q in (0,75):
    p=f"bench_q{q}_"; B={"clean":load(p+"C4","clean"),"random":load(p+"E0","random"),"E0":load(p+"E0","cloak"),"C2":load(p+"C2","cloak"),"C4":load(p+"C4","cloak")}
    for v in ("","orig","side"): show(f"InpaintGuardBench JPEG {q or 'none'}",B,v)
for q in (0,75,50):
    p=f"ffhq_q{q}_"; show(f"FFHQ JPEG {q or 'none'}",{"clean":load(p+"C2","clean"),"C2":load(p+"C2","cloak"),"C4":load(p+"C4","cloak")})
