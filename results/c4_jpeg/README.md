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

## Files
- `csv/`: score of every edit. `python results/c4_jpeg/analyze.py` recomputes the numbers above.
- `code/`: the scripts as run on a Colab T4. They expect the repository at `/content/face-cloak` and are kept as a record, not as a polished tool.
- `slides_draft.md`: slide text.

Images are left out because they show edited photos of real people.
