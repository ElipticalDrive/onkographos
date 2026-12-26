# Capture-Conditioned Learning Allowance

Also called: Learning Allowance, Track-Adjusted Pixel Allowance

## Overview
A method to determine the target Gaussian population size for 3D Gaussian Splatting based on capture characteristics, specifically using track-adjusted pixels normalized against standard scenes to replace fixed defaults [S1, unofficial]. It differs from sibling methods by ensuring the model budget is invariant to redundant views, whereas alternatives like total pixel count scale with view count and SfM point counts scale with matched-observation density rather than capture scale [S1, unofficial]. Builds on [TangoGS](10180-tangogs.md).

## How it works
**Inputs and outputs:**
- Input: The set of training images (views) for a capture [S1, unofficial].
- Output: A scalar multiplier or target count for the Gaussian population, derived from the track-adjusted pixel statistic [S1, unofficial].

**Data structures:**
- Not specified in the sources. The method relies on a statistical summary of the capture [S1, unofficial].

**Steps:**
1. **Compute Track-Adjusted Pixels:** Calculate a metric based on the unique visual information in the capture, normalized against a reference set of standard scenes [S1, unofficial]. (Exact formula not provided in the sources.)
2. **Normalize:** Compare the capture's statistic against the baseline of 13 standard captures [S1, unofficial].
3. **Determine Allowance:** Use the normalized statistic to set the Gaussian budget [S1, unofficial]. A fixed 0.5 rule approximates the adaptive rule on captures with the highest training PSNR but selects smaller, lower-quality models on others [S1, unofficial].

**Formulas:**
- Redundant view scaling: Total-pixel allowance scales by $\sqrt{2}$ when every image is duplicated, where $\sqrt{2}$ is the square root of 2 [S1, unofficial].

**Parameters:**
- Reference set: 13 standard captures [S1, unofficial].
- Fixed rule approximation: 0.5 [S1, unofficial].

**Edge cases and pitfalls:**
- **Size Invariance vs. Rendering Invariance:** Even with track-adjusted pixels, duplicating views and halving training epochs causes a loss in large-capture PSNR [S1, unofficial].
- **Comparison with Total Pixels:** Total pixels are sensitive to redundant views; duplicating every image multiplies the total-pixel allowance by $\sqrt{2}$ and increases the mean final count by 36% to 38% [S1, unofficial].
- **Comparison with SfM Points:** SfM point allowances follow matched-observation density per image pixel rather than the capture itself, spending 4% more Gaussians on standard scenes and 12% more on large captures for the same quality [S1, unofficial].

## Subtopics

### Static-Subset Greedy (SSG)
A baseline subset selection method that samples a candidate subset once per stage and keeps it fixed, contrasting with dynamic resampling approaches [S2, unofficial]. It is chosen primarily as a controlled baseline to isolate the effects of static versus dynamic candidate restriction [S2, unofficial]. It uses the same subset size determined by $\epsilon$ as LiTe-GS [S2, unofficial]. A fixed subset can occasionally be favorable but permanently restricts the method to that realization [S2, unofficial]. On Blender (Ship) with $K=4, \epsilon=0.1$, it achieves PSNR 25.40, SSIM 0.829, LPIPS 0.158, and on MipNeRF 360 (Garden) with $K=3, \epsilon=0.40$, it achieves PSNR 20.17, SSIM 0.541, LPIPS 0.436 [S2, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Exact time and memory complexity are not given in the sources, but the method directly controls the Gaussian budget and model size, which scale with the capture's track-adjusted pixel statistic [S1, unofficial].
- **Measured Performance:** On standard scenes, track-adjusted pixels use 4% fewer Gaussians than SfM points and reach the same mean quality (within 0.04 dB and 0.003 LPIPS) [S1, unofficial]. On large captures, they use 12% fewer Gaussians than SfM points [S1, unofficial].
- **Scaling:** Track-adjusted pixels remain stable (within about 10% of the original count) when views are duplicated, whereas total pixels increase by 36% to 38% [S1, unofficial].
- **Strengths and Limitations:** The primary strength is invariance to redundant views [S1, unofficial]. A limitation is that it does not prevent quality loss if the number of training epochs is reduced due to duplicated views [S1, unofficial].
- **When to use:** When the capture may contain redundant or duplicated views and a stable model budget is required [S1, unofficial].
- **When not to use:** When rendering invariance is critical despite changes in training data volume, as size invariance does not guarantee rendering invariance [S1, unofficial].

## Background
Part of the TangoGS framework, which automates density controller decisions including Gaussian budget selection [S1, unofficial]. It was developed to address the sensitivity of fixed defaults and alternative statistics (total pixels, SfM points) to capture scale and redundancy [S1, unofficial].

## Sources
[S1] Gauss What You Need: Compact Gaussian Splatting Across Scene Scales, https://arxiv.org/abs/2609.31248, fetched 2026-10-29 (unofficial)
[S2] LiTe-GS: Oracle-Efficient Next Best View Selection for 3D Gaussian Splatting, https://arxiv.org/abs/2609.30393, fetched 2026-10-29 (unofficial)
