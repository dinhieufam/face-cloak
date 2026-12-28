# Slide draft (text only)

The version with images and the demo is not in this repository, because it shows edited photos of real people.

## 1. Face cloaks that survive JPEG

Protecting a photo before someone turns it into an inpainting deepfake

*[Images: Photo you post; Deepfake without a cloak; Deepfake with our C4 cloak, after JPEG 75]*

---

## 2. One photo is enough to put someone in a fake scene

*[Images: 1. Posted photo; 2. Deepfake: same face, new scene (sim 0.79)]*

- The attacker keeps the face and lets Stable Diffusion 1.5 repaint everything else.
- Identity is measured with ArcFace similarity between the deepfake and the original.
- Above 0.15, ArcFace treats them as the same person (1% false-match rate).
- **Our goal: push similarity down.**

---

## 3. PhotoGuard degrades the picture, but the identity stays

*[Images: Photo with PhotoGuard; Deepfake made from it (sim 0.58)]*

- The baseline (E0) pushes the photo toward flat gray inside the diffusion model.
- The deepfake turns dull and noisy, yet the face is still recognisable.
- Average similarity: 0.76 → 0.45, still far above 0.15.

---

## 4. C2 attacks identity directly

1. **Identity loss:** optimise the noise so that a face recogniser no longer matches the face after the diffusion model's encoder.
2. **Attacker's view:** optimise on what the attacker feeds the model: the face kept, the rest masked out.
3. **Mask jitter:** shift the mask edge by up to 10 px at every step, because we never know the attacker's mask.

Same noise budget as the baseline: at most 16/255 per pixel, 200 steps. We optimise against FaceNet and test on ArcFace, a different recogniser.

---

## 5. Noise is only needed on the face

*[Images: C2, whole image; Its noise, x10; C2, face only; Its noise, x10]*

- Similarity unchanged: 0.32 = 0.32
- Image quality (PSNR) improves: 28.5 → 32.8 dB
- 10 FFHQ photos. The attacker repaints the background, so noise there is thrown away.

---

## 6. C2 beats the baseline on people and masks it never saw

| Mean similarity (lower is better) | No compression |
|---|---|
| No cloak | 0.76 |
| Random noise | 0.68 |
| PhotoGuard (E0) | 0.45 |
| C2 | 0.25 |

- InpaintGuardBench: 25 people, 2 prompts, the benchmark's own masks.
- C2 is lower than PhotoGuard for 22 of 25 people.
- Random noise of the same size barely helps, so the gain comes from the optimisation.

---

## 7. But JPEG compression breaks C2

| Mean similarity (lower is better) | No compression | JPEG 75 |
|---|---|---|
| PhotoGuard (E0) | 0.45 | 0.59 |
| C2 | 0.25 | 0.47 |

*[Images: C2, no compression (sim 0.12); C2, after JPEG 75 (sim 0.46)]*

- **The problem:** sharing apps usually recompress photos. JPEG 75 almost doubles C2's similarity: 0.25 → 0.47.
- **Our fix, C4:** put a random JPEG step (quality 50–95) inside the optimisation, so the noise learns to survive it.

---

## 8. C4 keeps its protection after JPEG

| Mean similarity (lower is better) | No compression | JPEG 75 |
|---|---|---|
| No cloak | 0.76 | 0.77 |
| Random noise | 0.68 | 0.68 |
| PhotoGuard (E0) | 0.45 | 0.59 |
| C2 | 0.25 | 0.47 |
| C4 | 0.29 | 0.34 |

- After JPEG 75, C4 beats C2 for **22 of 24 people**, by 0.13 on average (95% CI 0.10 to 0.16).
- The cost: 0.04 worse than C2 when there is no compression.

---

## 9. Demo: pick a person, a cloak and a compression level

Interactive demo built from precomputed outputs (not a live model). Example scores:

**Frontal 1, JPEG 75**

*[Images: Original; No cloak (sim 0.77); PhotoGuard (E0) (sim 0.59); C2 (sim 0.46); C4 (sim 0.19)]*

**Frontal 3, JPEG 75**

*[Images: Original; No cloak (sim 0.93); PhotoGuard (E0) (sim 0.75); C2 (sim 0.61); C4 (sim 0.36)]*

**Side view (fails), JPEG 75**

*[Images: Original; No cloak (sim 0.86); C2 (sim 0.75); C4 (sim 0.72)]*

---

## 10. What does not work yet

*[Images: Side-view photo; Deepfake with C4, JPEG 75 (sim 0.72)]*

- **Side views.** C4 averages 0.40 on side views, against 0.32 on frontal faces. PhotoGuard gets 0.45, so the gain is not clear.
- **Not full anonymity.** After JPEG 75, only 7% of C4 edits fall below the 0.15 threshold.
- **Visible noise** on close-up faces.
- **Narrow test.** One diffusion model, and a JPEG level inside C4's training range.

---

## 11. Takeaways

1. **Target identity.** Degrading the picture is not enough. Attacking identity cuts similarity much further.
2. **Only the face matters.** Face-only noise protects just as well and keeps the photo cleaner.
3. **Train for compression.** C4 gives up a little without compression and holds up far better with it.

**Builds on:** PhotoGuard, FaceLock (identity loss), DCT-Shield (JPEG robustness), DiffusionGuard (unseen masks). Our contribution is combining these ideas for deepfakes that keep the face.

**Next:** compare directly with FaceLock, handle side views, test resizing and other diffusion models.
