"""Paired comparison from the per-edit scores in csv/. Run: python results/c4_jpeg/analyze.py"""
import csv, random
from pathlib import Path
from statistics import mean
C=Path(__file__).parent/"csv"; TAU=.1493
def load(n,b): return {(r["img_id"],r["prompt_id"],r["seed"]):r for r in csv.DictReader(open(C/f"{n}.csv")) if r["branch"]==b}
ok=lambda r:r["nsfw"]=="False" and r["sim"]!=""

def show(title,B,view="",new="C4"):
    K=sorted(k for k in B[new] if view in k[0] and all(k in b and ok(b[k]) for b in B.values())); S=lambda m,k:float(B[m][k]["sim"])
    if not K: return
    print(f"\n{title} {view or 'all'}: {len(K)} edits, {len({k[0] for k in K})} people")
    for m in B: print(f"  {m:7} mean sim {mean(S(m,k) for k in K):.3f}  below tau {mean(S(m,k)<TAU for k in K):.0%}")
    for m in B:
        if m==new: continue
        d={}
        for k in K: d.setdefault(k[0],[]).append(S(m,k)-S(new,k))
        f=lambda ids:mean(x for i in ids for x in d[i]); ids=list(d); rnd=random.Random(0); bs=sorted(f(rnd.choices(ids,k=len(ids))) for _ in range(4000))
        print(f"  {m} - {new}: {f(ids):+.3f} [{bs[100]:+.3f}, {bs[3899]:+.3f}], {new} better for {sum(mean(x)>0 for x in d.values())}/{len(d)} people")

    for q in (0,75):
        p=f"bench_q{q}_"
        if (C/f"{p}C5.csv").exists():
            B={"clean":load(p+"C4","clean"),"E0":load(p+"E0","cloak"),"C4":load(p+"C4","cloak"),"C5":load(p+"C5","cloak")}
            for v in ("","orig","side"): show(f"C5 vs C4, InpaintGuardBench JPEG {q or 'none'}",B,v,"C5")