# Slide draft

## 1. Face cloaks that survive JPEG

Protecting a photo before someone turns it into an inpainting deepfake

| Photo you post | Deepfake without a cloak | Deepfake with our C4 cloak, after JPEG 75 |
|---|---|---|
| <img src="img/orig_keanu_clean_photo.jpg" width="260"> | <img src="img/orig_keanu_clean_q75.jpg" width="260"> | <img src="img/orig_keanu_C4_q75.jpg" width="260"> |

> **Ghi chú nói:** Mở đầu bằng ba ảnh. Cloak là lớp nhiễu nhỏ thêm vào ảnh trước khi đăng. Nói luôn mục tiêu: kẻ tấn công vẫn tạo được ảnh, nhưng khuôn mặt trong ảnh không còn giống người thật với máy nhận diện.

---

## 2. One photo is enough to put someone in a fake scene

| 1. Posted photo | 2. Deepfake: same face, new scene (sim 0.79) |
|---|---|
| <img src="img/orig_li_clean_photo.jpg" width="260"> | <img src="img/orig_li_clean_q0.jpg" width="260"> |

- The attacker keeps the face and lets Stable Diffusion 1.5 repaint everything else.
- Identity is measured with ArcFace similarity between the deepfake and the original.
- Above 0.15, ArcFace treats them as the same person (1% false-match rate).
- **Our goal: push similarity down.**

> **Ghi chú nói:** Giải thích sim một lần thật kỹ ở đây, vì mọi slide sau đều dùng. Sim càng thấp càng tốt cho người được bảo vệ. Ngưỡng 0.15 là 0.1493, chọn ở mức nhận nhầm 1%.

---

## 3. PhotoGuard degrades the picture, but the identity stays

| Photo with PhotoGuard | Deepfake made from it (sim 0.58) |
|---|---|
| <img src="img/orig_keanu_E0_photo.jpg" width="260"> | <img src="img/orig_keanu_E0_q0.jpg" width="260"> |

- The baseline (E0) pushes the photo toward flat gray inside the diffusion model.
- The deepfake turns dull and noisy, yet the face is still recognisable.
- Average similarity: 0.76 → 0.45, still far above 0.15.

> **Ghi chú nói:** Đây là động lực của cả project: làm hỏng ảnh không giống với làm mất danh tính. E0 là bản PhotoGuard do nhóm chạy lại, không phải số trong paper gốc.

---

## 4. C2 attacks identity directly

1. **Identity loss:** optimise the noise so that a face recogniser no longer matches the face after the diffusion model's encoder.
2. **Attacker's view:** optimise on what the attacker feeds the model: the face kept, the rest masked out.
3. **Mask jitter:** shift the mask edge by up to 10 px at every step, because we never know the attacker's mask.

Same noise budget as the baseline: at most 16/255 per pixel, 200 steps. We optimise against FaceNet and test on ArcFace, a different recogniser.

> **Ghi chú nói:** Nhấn mạnh: tối ưu bằng FaceNet nhưng chấm bằng ArcFace, nên không phải học tủ. Phải nói rõ identity loss không phải ý tưởng mới, FaceLock (CVPR 2025) đã làm.

---

## 5. Noise is only needed on the face

| C2, whole image | Its noise, x10 | C2, face only | Its noise, x10 |
|---|---|---|---|
| <img src="img/bg_full.jpg" width="260"> | <img src="img/bg_full_diff.jpg" width="260"> | <img src="img/bg_face.jpg" width="260"> | <img src="img/bg_face_diff.jpg" width="260"> |

- Similarity unchanged: 0.32 = 0.32
- Image quality (PSNR) improves: 28.5 → 32.8 dB
- 10 FFHQ photos. The attacker repaints the background, so noise there is thrown away.

> **Ghi chú nói:** Đây là góp ý của nhóm và kết quả xác nhận đúng: điểm sim giống hệt nhau ở cả 16 cặp chấm được. Từ đây về sau, C2 nghĩa là bản chỉ có nhiễu ở mặt và viền 10 px.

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

> **Ghi chú nói:** Chênh lệch E0 trừ C2 là 0.204 [0.148, 0.259]. Bộ gốc 32 người, 26 người dùng được (5 ảnh nghiêng hẳn không dò được mặt, 1 mask bỏ mất mặt); số trên slide tính trên các ảnh mà mọi phương pháp đều chấm được. Đừng so với 0.491 của Anti-Inpainting: cách đo khác nhau.

---

## 7. But JPEG compression breaks C2

| Mean similarity (lower is better) | No compression | JPEG 75 |
|---|---|---|
| PhotoGuard (E0) | 0.45 | 0.59 |
| C2 | 0.25 | 0.47 |

| C2, no compression (sim 0.12) | C2, after JPEG 75 (sim 0.46) |
|---|---|
| <img src="img/orig_anne_C2_q0.jpg" width="260"> | <img src="img/orig_anne_C2_q75.jpg" width="260"> |

- **The problem:** sharing apps usually recompress photos. JPEG 75 almost doubles C2's similarity: 0.25 → 0.47.
- **Our fix, C4:** put a random JPEG step (quality 50–95) inside the optimisation, so the noise learns to survive it.

> **Ghi chú nói:** Chuyển ý: phương pháp tốt trong phòng thí nghiệm chưa chắc dùng được ngoài đời. C4 dùng JPEG khả vi, đã kiểm tra khớp với JPEG thật (44-46 dB). 75% số bước có nén.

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

> **Ghi chú nói:** Slide quan trọng nhất. Nói cả hai mặt: có nén thì C4 thắng rõ, không nén thì C4 kém C2 một chút. C2 và C4 cùng ngân sách nhiễu và cùng 200 bước. FFHQ cho kết quả tương tự ở JPEG 75 và 50.

---

## 9. Demo: pick a person, a cloak and a compression level

Open `index.html` and go to this slide: it is interactive. Static version:

**Frontal 1, JPEG 75**

| Original | No cloak (sim 0.77) | PhotoGuard (E0) (sim 0.59) | C2 (sim 0.46) | C4 (sim 0.19) |
|---|---|---|---|---|
| <img src="img/orig_anne_clean_photo.jpg" width="260"> | <img src="img/orig_anne_clean_q75.jpg" width="260"> | <img src="img/orig_anne_E0_q75.jpg" width="260"> | <img src="img/orig_anne_C2_q75.jpg" width="260"> | <img src="img/orig_anne_C4_q75.jpg" width="260"> |

**Frontal 3, JPEG 75**

| Original | No cloak (sim 0.93) | PhotoGuard (E0) (sim 0.75) | C2 (sim 0.61) | C4 (sim 0.36) |
|---|---|---|---|---|
| <img src="img/orig_keanu_clean_photo.jpg" width="260"> | <img src="img/orig_keanu_clean_q75.jpg" width="260"> | <img src="img/orig_keanu_E0_q75.jpg" width="260"> | <img src="img/orig_keanu_C2_q75.jpg" width="260"> | <img src="img/orig_keanu_C4_q75.jpg" width="260"> |

**Side view (fails), JPEG 75**

| Original | No cloak (sim 0.86) | C2 (sim 0.75) | C4 (sim 0.72) |
|---|---|---|---|
| <img src="img/side_mark2_clean_photo.jpg" width="260"> | <img src="img/side_mark2_clean_q75.jpg" width="260"> | <img src="img/side_mark2_C2_q75.jpg" width="260"> | <img src="img/side_mark2_C4_q75.jpg" width="260"> |

> **Ghi chú nói:** Kịch bản: (1) Frontal 1, No cloak: sim cao. (2) Chọn C2, không nén: sim tụt. (3) Bật JPEG 75: C2 tăng trở lại. (4) Chuyển sang C4: sim lại thấp. (5) Kết bằng Side view để cho thấy ca thất bại. Đây là ảnh đã tạo sẵn, không chạy model trực tiếp. Sáu người này do mình chọn tay để minh hoạ, số trung bình ở slide trước mới là kết quả.

---

## 10. What does not work yet

| Side-view photo | Deepfake with C4, JPEG 75 (sim 0.72) |
|---|---|
| <img src="img/side_mark2_clean_photo.jpg" width="260"> | <img src="img/side_mark2_C4_q75.jpg" width="260"> |

- **Side views.** C4 averages 0.40 on side views, against 0.32 on frontal faces. PhotoGuard gets 0.45, so the gain is not clear.
- **Not full anonymity.** After JPEG 75, only 7% of C4 edits fall below the 0.15 threshold.
- **Visible noise** on close-up faces.
- **Narrow test.** One diffusion model, and a JPEG level inside C4's training range.

> **Ghi chú nói:** Nói thẳng phần này, người nghe sẽ tin các số còn lại hơn. Dùng câu "giảm độ giống", đừng nói "không nhận ra được". Chỉ có 7 người ở nhóm ảnh nghiêng.

---

## 11. Takeaways

1. **Target identity.** Degrading the picture is not enough. Attacking identity cuts similarity much further.
2. **Only the face matters.** Face-only noise protects just as well and keeps the photo cleaner.
3. **Train for compression.** C4 gives up a little without compression and holds up far better with it.

**Builds on:** PhotoGuard, FaceLock (identity loss), DCT-Shield (JPEG robustness), DiffusionGuard (unseen masks). Our contribution is combining these ideas for deepfakes that keep the face.

**Next:** compare directly with FaceLock, handle side views, test resizing and other diffusion models.

> **Ghi chú nói:** Khả năng cao sẽ bị hỏi khác gì FaceLock. Trả lời: FaceLock cũng dùng identity loss; nhóm thêm góc nhìn của kẻ tấn công, nhiễu chỉ ở mặt và chống JPEG, nhưng chưa so trực tiếp. Nhóm nên đọc kỹ FaceLock và DCT-Shield trước buổi trình bày.
