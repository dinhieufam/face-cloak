# C4: a JPEG-robust face cloak

C4 is the C2 cloak with noise kept only on the face (plus a 10 px ring) and a random differentiable JPEG step
(quality 50-95, 75% of the steps) inside the optimisation. Same budget as C2: eps 16/255, 200 steps.

Mean ArcFace similarity to the original photo, lower is better. InpaintGuardBench, the benchmark's own masks (not seen by the cloak),
2 prompts, seed 0. Only edits that every method could be scored on; outputs blocked by the safety checker are excluded.

| | No compression (25 people, 45 edits) | JPEG 75 (24 people, 44 edits) |
|---|---|---|
| No cloak | 0.756 | 0.768 |
| Random noise | 0.679 | 0.680 |
| E0 (PhotoGuard) | 0.455 | 0.590 |
| C2, face only | **0.251** | 0.474 |
| C4 | 0.292 | **0.342** |

- After JPEG 75, C4 is 0.132 lower than C2 (95% CI 0.099 to 0.163), better for 22 of 24 people.
- Without compression, C4 is 0.041 worse than C2 (95% CI 0.023 to 0.058).
- 10 FFHQ photos show the same gain at JPEG 75 and 50.

**Limits:** no clear gain over E0 on side views (7 people); only 7% of C4 edits fall below the 0.1493 threshold after JPEG 75;
one diffusion model (SD 1.5); JPEG 75 lies inside the training range; no direct comparison with FaceLock or DCT-Shield.

## Continue from here

On Colab (Runtime > Change runtime type > T4 GPU), in one cell. On your own GPU, follow [docs/setup.md](../../docs/setup.md) and start at the last line.

```bash
%%bash
cd /content && git clone https://github.com/dinhieufam/face-cloak.git && cd face-cloak
pip uninstall -y -q onnxruntime; pip install -q -e '.[eval,dev]' && pip install -q --no-deps facenet-pytorch
python results/c4_jpeg/run.py eval --method C4_jpeg --jpeg 75 --limit 1
```

The last line is a smoke test: it re-runs one person and prints the difference from the saved scores.
`run.py` unpacks the saved cloaks into `runs/c4/`, so nothing has to be cloaked again.

```bash
python results/c4_jpeg/run.py eval  --method C4_jpeg --jpeg 50      # a new compression level
python results/c4_jpeg/run.py eval  --method C4_jpeg --mask 3       # a different attacker mask
python results/c4_jpeg/run.py cloak --name C5_mine                  # new cloaks, after editing code/c4/c4.py
python results/c4_jpeg/run.py eval  --method C5_mine --jpeg 75
```

On a T4, a new cloak takes about 2.75 min per person (26 people: about 70 min) and an edit about 5.5 s.
Every step resumes from what is on disk, but Colab deletes its disk when the session ends: copy `runs/c4/` to Drive.

Open questions, most useful first:
1. Compare directly with FaceLock at the same noise budget (not implemented here).
2. Side views, where C4 has no clear gain over E0.
3. JPEG 50, resizing and other codecs on the benchmark. JPEG 50 works now with `--jpeg 50`; resizing and other codecs need a change in `src/facecloak/inpaint.py`.
4. A diffusion model other than SD 1.5.

## Files
- `run.py`: the entry point above.
- `data/bench.tar`, `data/ffhq.tar`: original photos, masks and cloaks (E0, C2 face only, C4; the FFHQ pack has C2 and C4). The deepfakes are not included, `run.py eval` makes them again.
- `csv/`: score of every edit. `python results/c4_jpeg/analyze.py` recomputes the numbers above.
- `code/c4/c4.py`: the C4 method. The other files in `code/` are the original Colab job scripts, kept as a record; use `run.py` instead.
- `slides/`: `index.html` (download and open it; the demo slide is interactive), `index.pdf`, and `slides.md` (same text, with Vietnamese speaker notes).

## Image sources
The benchmark photos and masks come from InpaintGuardBench, released with [DiffusionGuard](https://github.com/choi403/DiffusionGuard), which states no
licence. They show real public figures. The edited pictures here are synthetic, made only to test the protection. The other photos are from FFHQ (see the main README).
Research use only.
