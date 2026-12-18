# 1.18 — 2-minute video script (English narration; ~300 words; target 2:05–2:25)

**Screen:** 6–7 slides or the walkthrough notebook; speak over figures from `submission_outputs/figures/`.

| Time | Visual | Narration |
|---|---|---|
| 0:00–0:15 | Title slide: "Can we trust the atoms?" An enhanced STEM image with detected columns. | "A cleaner-looking atomic-resolution image can still give a wrong measurement. Enhancement can add, remove or shift apparent atomic columns. When can we trust the measurements?" |
| 0:15–0:35 | Data slide: 500 scenes × 12 noise variants; 96 validation scenes vs 404 test scenes; 10 experimental images; 2-pixel tolerance. | "We use the public ParticleLocSeg data: five hundred synthetic scenes with twelve noise variants each, kept scene-grouped across splits — 1152 validation and 4848 test images — plus ten experimental images with approximate references. Matching tolerance is two pixels; an image succeeds at F1 above 0.8." |
| 0:35–1:05 | Pipeline diagram: raw → Gaussian → local maxima + centroid; 19 pixel features → ExtraTrees → reliability. | "One fixed atom finder runs on raw and enhanced images. Our final detector — Gaussian sigma 1.5, minimum separation 2, threshold 0.15 — was selected on validation only by pooled F1. For reliability we compute 19 pixel-only features per image, including relative contrast, log-SNR and multi-scale agreement, and train an ExtraTrees regressor on validation images to predict each image's F1. We report scene-grouped out-of-fold validation estimates, not in-sample fit." |
| 1:05–1:35 | Results table (fig2) and reliability figure (fig1). | "On the 4848 test images the final detector reaches pooled F1 0.978 with 47 failed images, versus 0.956 and 126 for the starter Gaussian, and 0.829 and 1327 for raw. Mean matched error is 0.41 pixels. Learned reliability ranks images with Spearman 0.42, against 0.03 for the local-prominence heuristic. At 75 percent coverage the accepted failure rate is 0.08 percent, and images predicted below 0.8 have a true F1 of 0.61 with an 86 percent failure rate." |
| 1:35–2:05 | Fig4 experimental transfer; fig3 unreliable regions. | "On the ten experimental images the detector reaches F1 0.950 and 0.26 pixels, better than both starter baselines. But confidence does not transfer: all ten images pass, and the ranking correlation is only 0.28, not significant with ten images. The worst image, with 14 extra columns, gets reliability 0.94. Raw intensity units differ by orders of magnitude, so we replaced raw contrast with a scale-invariant encoding; that improved transfer from near zero, but it is still a negative result we report honestly." |
| 2:05–2:25 | Limitations + repo/notebook link. | "What this does not show: these synthetic scenes are procedural Gaussians, not a dose simulation; experimental references are approximate; and exploration history is disclosed in the write-up. Code, an executable walkthrough notebook, per-image results and all five figures are in the repository." |

## Recording tips
- Slides: title / question / data / method / results / experimental transfer / limitations+links.
- Use `submission_outputs/figures/fig1–fig5.png` and `notebooks/02_submission_walkthrough.ipynb`.
- Upload to YouTube (Public or Unlisted); paste link into the Tally form.
