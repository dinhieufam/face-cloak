<!-- Report template. Rendered by `python scripts/make_report.py` into docs/REPORT.md and <output_root>/report/report.md.
     Placeholders: {{table:main|robustness}}, {{fig:<name>}}, {{value:<key>}} (keys in <output_root>/report/values.json).
     Never type a result into this file: every number comes from runs/ (or results/baseline_pgd_gray/) through the script.
     Lines starting with "> **Reviewer note**" are meant for the people reviewing this draft; drop them for the final version. -->

# Face cloaks against inpainting deepfakes: progress report

*CRP II, draft generated from `runs/`. Covers the earlier Colab work (shared-folder snapshot) and the runs on VISHC Server 2.*

> **Reviewer note.** If you only have five minutes, read section 1 (setup) and section 4 (summary table). Section 3
> goes through the experiments one by one. Every number in this file is filled in by `scripts/make_report.py`, so
> if something looks off, the place to check is the run under `runs/`, not this text.

## 1. Setup

The threat model is simple. Someone takes a public photo, keeps the face, and asks **Stable Diffusion 1.5
inpainting** to paint a new scene around it (a park, a police station, a nightclub). We want to add a small
perturbation δ to the photo *before* it is posted, with no pixel changed by more than ε = 16/255, so that the face
in the resulting deepfake no longer matches the original person. We call δ a cloak.

```
photo ─► cloak (PGD on the SD VAE encoder) ─► posted photo ─► attacker: SD 1.5 inpainting
         keeps the face (MediaPipe face oval), new background ─► deepfake ─► ArcFace: same person?
```

How we score it:

- `sim` is the ArcFace cosine similarity between the face in the deepfake and the face in the clean photo. Lower
  means the cloak did more damage to the identity.
- A deepfake is counted as *protected* when no face is detected or `sim < τ`.
- Every cloak is compared with two controls on the same image, prompt and seed: the deepfake made from the clean
  photo, and the deepfake made from a photo with random ±ε noise. The paired Δ is the drop in `sim` against one of
  those controls.

> **Reviewer note.** The comparison that matters is **Δ vs random**, not Δ vs clean. Any perturbation of size ε
> lowers `sim` a bit, so a cloak is only worth something if it beats random noise of the same size.

One detail of the pipeline is what makes this attack possible at all (see `docs/pipeline.md`). The attacker's VAE
sees only the face, pasted on a mid-gray background, and the face in the output is decoded by the VAE instead of
being copied back from the input. So if we disturb what the VAE encodes, the attacker gets a different face back.

## 2. Where we started (Colab, team shared folder)

The earlier work is archived in `results/baseline_pgd_gray/`, with the notebooks in `notebooks/legacy/` and notes
in `docs/baseline_results.md`.

The goal there was to reproduce PhotoGuard's encoder attack (Salman et al., 2023) on an inpainting deepfake and see
whether it protects identity, not just image quality. The cloak was PGD that pulls the photo's VAE latent toward
the latent of a flat gray image, with the loss on the whole image. The attack used SD 1.5 inpainting with the
MediaPipe face oval kept, and UniFace RetinaFace + ArcFace for scoring. In total
{{value:legacy_n_images}} images × {{value:legacy_n_prompts}} prompts × {{value:legacy_n_seeds}} seeds
= {{value:legacy_n_outputs}} edits, run on a Colab T4.

| branch | mean sim | paired Δ vs clean |
|---|---|---|
| clean | {{value:legacy_clean_sim}} | — |
| random ±16/255 | {{value:legacy_random_sim}} | {{value:legacy_dr_rand_clean}} |
| cloak | {{value:legacy_cloak_sim}} | {{value:legacy_dc}} |

The cloak did lower similarity, but it beat random noise by only {{value:legacy_dr}}. I did not use these numbers
as a reference, for four reasons:

- the ε = 16 cloaks ran only {{value:legacy_iters}} PGD iterations (it was a quick test);
- only {{value:legacy_n_images}} images were evaluated;
- τ came from a single impostor pair ({{value:legacy_tau}}), which says nothing;
- {{value:legacy_n_nsfw}} of the {{value:legacy_n_outputs}} outputs were blacked out by the safety checker, most of
  them cloaks.

By then the notebooks had already been turned into the `facecloak` package (configs, scripts, tests), but nothing
had been run with it yet.

## 3. Work on VISHC Server 2

### 3.1 Infrastructure and a fixed protocol

Before running anything new I wanted numbers that are reproducible, comparable with the Colab runs of the rest of
the team, and judged against a threshold that means something.

- **Environment.** A conda env on `/mnt` with the model caches moved off `/home`. The Slurm scripts in `slurm/` use
  one GPU per run, and sweeps run as job arrays capped at 2 GPUs at a time.
- **Protocol.** {{value:n_images}} FFHQ dev images, prompt 0 ("park"), seeds {0, 1}, so {{value:n_outputs}} edits
  per branch. Each experiment changes exactly one setting relative to the baseline.
- **Threshold.** τ is calibrated once on {{value:tau_n_faces}} held-out FFHQ faces ({{value:tau_n_pairs}} impostor
  pairs) at a false-accept rate of {{value:tau_far}}, and stored in `configs/base.yaml` so every clone uses the same
  value.
- **Outputs.** No more shared Drive: results go to `runs/` on whatever machine runs them, and teammates clone the
  repo on Colab.
- **Downloads.** Kaggle downloads sometimes hung forever. They now time out and retry.

This gives τ = **{{value:tau}}**. A cloak takes about {{value:spi:E0_baseline}} s per image with a latent loss and
about {{value:spi:E5_identity}} s per image with the identity loss.

> **Reviewer note.** τ = {{value:tau}} looks low next to the 0.3–0.4 usually quoted for ArcFace. Those values are
> for a much lower false-accept rate; at FAR 1% a value around 0.15 is normal. It is worth agreeing as a team on
> which FAR we report (see section 6).

### 3.2 E0: the baseline, re-run properly

E0 is the reference every other method is compared with. It is PhotoGuard as before (gray target, loss on the
whole image), but with 200 PGD iterations, a random start, and the step size halved twice.

Mean sim is **{{value:sim:E0_baseline}}**, against {{value:clean_sim}} for clean and {{value:random_sim}} for
random noise. Δ vs random is {{value:dr:E0_baseline}}, so the cloak is only a little better than noise, and
protection is {{value:prot:E0_baseline}}. The safety checker flags {{value:nsfw:E0_baseline}} of the cloak outputs;
the washed-out gray faces are often taken for NSFW content.

The attack itself works as designed: the VAE reconstruction of a cloaked photo collapses to a gray blur. The
problem is that the identity survives anyway, because the diffusion model fills the blur back in with a plausible
face of the same person.

### 3.3 E1 / E1b: a different target image

If a gray target only blurs the face, a target with structure might actually break it. E1 pulls the latent toward
a dense colour pattern instead of gray; E1b uses a plain 8-px checkerboard as an ablation.

E1 reaches **{{value:sim:E1_pattern_target}}** (Δ vs random {{value:dr:E1_pattern_target}}), the best of the
latent targets. E1b gets {{value:sim:E1b_checker_target}}. Visually, the colour pattern leaves textured artefacts
across the face rather than a blur.

### 3.4 E2: optimise what the attacker actually sees

The attacker's VAE never sees the background, so a cloak optimised on the full photo spends part of its budget on
pixels that do not matter. E2 computes the loss on `face·m + 0.5·(1−m)`, which is the attacker's view of the photo,
and grows or shrinks the mask randomly by up to 10 px at each step so the cloak does not overfit one exact mask.

Mean sim is {{value:sim:E2_mask_aware}}, only slightly better than E0, since the objective is still the weak gray
target. The latent distance drops ({{value:ld:E2_mask_aware}} vs {{value:ld:E0_baseline}}) simply because only the
face region is being optimised.

### 3.5 E3: momentum PGD

This checks whether the optimiser is the bottleneck rather than the objective. E3 uses MI-FGSM (Dong et al., 2018)
with momentum 0.9. Mean sim is {{value:sim:E3_momentum}}, a modest gain. In the figure below, momentum starts more
slowly but ends at a lower latent loss.

{{fig:convergence}}

### 3.6 E4: untargeted

Instead of picking a target, E4 pushes the latent as far as possible from the photo's own latent, maximising
‖E(x+δ) − E(x)‖². It gets by far the largest latent distance ({{value:ld:E4_untargeted}}, against
{{value:ld:E0_baseline}} for E0) but mean sim is still {{value:sim:E4_untargeted}}. Moving far in latent space does
not mean moving far in identity.

### 3.7 E5: optimise identity directly

E1 to E4 all optimise some property of the latent and hope identity follows. E5 attacks identity directly: it
minimises the cosine similarity between the clean face and the face after a VAE round trip, crop(D(E(x+δ))). To
avoid optimising against the evaluator, the loss uses **FaceNet** (VGGFace2), a different recognizer from the
ArcFace model we score with, so a good ArcFace result here means the attack transfers. The code is in
`src/facecloak/identity.py`.

Mean sim is **{{value:sim:E5_identity}}**, half of E0, with Δ vs random {{value:dr:E5_identity}}. On FaceNet itself
the cosine goes from {{value:idcos_clean:E5_identity}} to {{value:idcos:E5_identity}}, so the surrogate is fooled
completely; a large part of that carries over to ArcFace, but not all of it. The price is speed: about 3–4× slower
than the latent attacks, because the gradient has to go through the VAE decoder.

### 3.8 Combining the best changes

Next I checked whether the best single changes add up:

- C1 = E5 + momentum
- C2 = E5 + attacker's view with mask jitter
- C3 = E1 pattern + momentum

**C2 is the best configuration so far, at {{value:sim:C2_identity_maskaware}}** (Δ vs random
{{value:dr:C2_identity_maskaware}}). It is also the only method with non-zero protection at the strict τ
({{value:prot:C2_identity_maskaware}}). Momentum does not help on top of either E5 (C1, {{value:sim:C1_identity_momentum}})
or E1 (C3, {{value:sim:C3_pattern_momentum}}).

Example edits (clean, cloaked and random inputs after the attack):

{{fig:grid:C2_identity_maskaware}} · {{fig:grid:E0_baseline}}

> **Reviewer note.** These grids show FFHQ faces (CC BY-NC-SA), so they are not committed. Run
> `python scripts/make_report.py` on a machine with `runs/` to see them.

### 3.9 Robustness of E0, E5 and C2

A gain is only interesting if it does not depend on one prompt, seed, mask or budget, and if it survives a
realistic upload, since most platforms recompress images as JPEG. For these runs the cloak stays fixed and I change
one thing on the attacker's side at a time:

- prompts 1–2 (police station, nightclub)
- seeds 0–3
- a mask dilated by 10 px
- ε = 8/255 (this one needs new cloaks)
- JPEG quality 75 before the attack

What came out:

- **Prompts and seeds.** The ranking does not change. On prompts 1–2, C2 gets {{value:sim:R_C2_prompts12@16}}, E5
  {{value:sim:R_E5_prompts12@16}} and E0 {{value:sim:R_E0_prompts12@16}}.
- **Mask dilation.** The advantage stays the same.
- **Half the budget (ε = 8).** C2 still reaches {{value:sim:R_C2_eps8@8}} at a PSNR of {{value:psnr:R_C2_eps8@8}} dB,
  far better than E0 at the full budget.
- **JPEG 75.** This is the weak point. E0's advantage over random almost disappears ({{value:dr:R_E0_jpeg75@16}}).
  C2 rises to {{value:sim:R_C2_jpeg75@16}} and E5 to {{value:sim:R_E5_jpeg75@16}}, which is still well below
  random noise.
- **Run-to-run noise.** One E0 re-run gave {{value:sim:R_E0_eps8@16}} instead of {{value:sim:E0_baseline}}, so
  differences of about 0.02 should be read as noise.

> **Reviewer note.** How to read the table: each row is one robustness run, compared with its *own* clean and
> random branches (so the clean and random columns change between rows). The `R_*_eps8` runs contain both ε = 8
> and ε = 16 cloaks, which is why they appear twice. n varies because outputs flagged by the safety checker or with
> no detected face are dropped.

{{table:robustness}}

## 4. Summary

> **Reviewer note.** One row per method, all at ε = 16 on the fixed protocol. "latent dist" is a diagnostic for the
> latent attacks only; "FaceNet cos" applies only to methods that use the FaceNet loss.

{{table:main}}

{{fig:mean_sim}}

- **Every cloak beats random noise**, but the PhotoGuard baseline only just does ({{value:dr:E0_baseline}}). Its
  gray target blurs the face, and the attacker's diffusion model puts the identity back.
- **What we optimise matters far more than how.** A structured latent target beats gray
  ({{value:sim:E1_pattern_target}} vs {{value:sim:E0_baseline}}), and optimising identity through the VAE with a
  separate recognizer is better again ({{value:sim:E5_identity}}). Changing the optimiser (momentum,
  {{value:sim:E3_momentum}}) or going untargeted ({{value:sim:E4_untargeted}}) makes little difference.
- **The best setting is C2, identity loss on the attacker's view.** Mean sim goes down to
  {{value:sim:C2_identity_maskaware}}, from {{value:clean_sim}} without a cloak and {{value:sim:E0_baseline}} with
  the baseline. Protection at the strict τ is {{value:prot:C2_identity_maskaware}}.
- These gains hold across prompts, seeds, mask size and half the budget. **JPEG recompression is the main
  weakness.**

## 5. Limitations

- **Small evaluation.** {{value:n_images}} images and one main prompt. The confidence intervals are wide, and
  differences of about 0.02 are within run-to-run noise.
- **One attacker and one evaluator.** Only SD 1.5 inpainting and UniFace ArcFace R50. Other editors (SDXL,
  InstantID) and other recognizers have not been tried.
- **White-box assumptions.** The defender knows the attacker's VAE and that a face-oval mask is kept. Only the mask
  is randomised.
- **No adaptive attacker.** Denoising, upscaling and diffusion purification are not tested, and JPEG alone already
  weakens every cloak.
- **Strict τ.** At FAR 1% almost no deepfake counts as protected, so the report leans on similarity rather than a
  yes/no outcome.
- **NSFW exclusions.** Up to a quarter of cloak outputs are blacked out by the safety checker and left out, so n
  differs between methods.
- **Cost.** The identity loss takes about {{value:spi:E5_identity}} s per image on an A5000, roughly 3.5× the
  latent attacks.

## 6. Next steps

1. **JPEG-robust cloaks.** Put a differentiable JPEG into the C2 loss (expectation over transformations, EOT) and
   re-test at quality 75 and 90.
2. **Close the transfer gap.** Optimise against an ensemble of recognizers (FaceNet plus an IResNet/AdaFace model)
   and evaluate with one that is not in the ensemble.
3. **Combine identity and texture.** Try `λ·latent(pattern target) + identity`, and more PGD iterations for C2.
4. **Larger evaluation.** More images (50–100), all three prompts, and a second attacker (SDXL inpainting).
5. **Adaptive attacks.** JPEG at other qualities, resizing, denoising and diffusion purification of the uploaded
   photo.
6. **Reporting.** Turn this into slides, and decide with the team whether to also report protection at a less
   strict τ.

## References

- Salman et al., *Raising the Cost of Malicious AI-Powered Image Editing* (PhotoGuard), ICML 2023.
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks* (PGD), ICLR 2018.
- Dong et al., *Boosting Adversarial Attacks with Momentum* (MI-FGSM), CVPR 2018.
- Deng et al., *ArcFace*, CVPR 2019; Deng et al., *RetinaFace*, CVPR 2020; UniFace (yakhyo/uniface).
- Schroff et al., *FaceNet*, CVPR 2015; Cao et al., *VGGFace2*, FG 2018.
- Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022 (SD inpainting).
- Karras et al., *A Style-Based Generator Architecture for GANs* (FFHQ, CC BY-NC-SA 4.0); MediaPipe Face Landmarker.
