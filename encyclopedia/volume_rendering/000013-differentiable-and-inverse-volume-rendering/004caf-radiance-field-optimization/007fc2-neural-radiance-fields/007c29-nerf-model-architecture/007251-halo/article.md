# HALO

Also called: HALO (Harnessing Low-frequency Neural Fields), Hi-NeRF, Input-space frequency regularization, LoNeRF, Low-frequency regularized NeRF

## Overview
HALO is a few-shot view synthesis method that prevents overfitting in Neural Radiance Fields (NeRF) by using a low-frequency neural field to regularize a high-frequency field [S2, unofficial]. It addresses the problem of poor interpolation and overfitting when training on sparse views by leveraging the different interpolation and extrapolation properties of low- and high-frequency representations [S2, unofficial]. Unlike sibling methods such as DietNeRF, HALO achieves this without requiring extra semantic supervision (e.g., CLIP) or pre-trained priors, maintaining lighting consistency and efficiency [S2, unofficial].

## How it works
HALO trains three components in a sequential, three-stage process: a low-frequency point-based field (Lo-NeRF), a low-frequency ray-based field (Fray), and a high-frequency point-based field (Hi-NeRF) [S2, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of $N$ input images with known camera poses [S2, unofficial]. For dynamic scenes, a time coordinate $t$ is added to the input space [S2, unofficial].
*   **Outputs:** Volume density $\sigma$ and RGB color $\mathbf{c}$ for any 3D point $\mathbf{x}$ and viewing direction $\mathbf{d}$, enabling volume rendering [S2, unofficial].

### Data Structures
The method utilizes three neural networks:
1.  **Lo-NeRF ($F_{point}^{Lo}$):** A standard NeRF architecture (as defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md)) but with a tuned low-frequency positional encoding parameter $L_{Lo}$ [S2, unofficial].
2.  **Fray ($F_{ray}$):** A small MLP taking 6D input $(\mathbf{o}, \mathbf{d})$ where $\mathbf{o}$ is a ray origin on a predefined sphere and $\mathbf{d}$ is a unit view direction [S2, unofficial]. It outputs a scalar depth value $D$ [S2, unofficial].
3.  **Hi-NeRF ($F_{point}^{Hi}$):** A standard NeRF architecture with the default high-frequency positional encoding parameter $L_{Hi} = 10$ [S2, unofficial].

### Numbered Steps

**Stage 1: Train Lo-NeRF**
1.  Initialize Lo-NeRF with a low-frequency positional encoding parameter $L$ [S2, unofficial].
2.  Render $N$ pairs of images with small baselines [S2, unofficial].
3.  Compute the average frequency domain difference $\sigma$ between the pairs:
    $$ \sigma = \frac{1}{N} \sum_{i=1}^{N} \| \mathcal{F}(I_{ia}) - \mathcal{F}(I_{ib}) \| $$
    where $\mathcal{F}()$ is the Fourier transformation and a mask is applied to remove large frequency values for robustness [S2, unofficial].
4.  Reduce $L$ iteratively until $\sigma$ reaches a predefined threshold of 25 [S2, unofficial]. This tuned $L$ defines the Lo-NeRF [S2, unofficial].
5.  Optimize Lo-NeRF using the standard reconstruction loss:
    $$ \mathcal{L}_{rec} = \sum_{r} \| \hat{C}(r) - C_{gt}(r) \|_2^2 $$
    where $\hat{C}(r)$ is the rendered color for ray $r$ and $C_{gt}(r)$ is the ground truth [S2, unofficial].

**Stage 2: Train Ray-based Field (Fray)** [S2, unofficial]
1.  Freeze Lo-NeRF [S2, unofficial].
2.  Randomly initialize Fray [S2, unofficial].
3.  For each random ray $r=(\mathbf{o}, \mathbf{d})$, compute the ground-truth depth $D(r; F_{point}^{Lo})$ by sampling points along the ray and accumulating density outputs from Lo-NeRF [S2, unofficial].
4.  Optimize Fray to predict this depth using the loss:
    $$ \mathcal{L}_{ray} = \sum_{r=(\mathbf{o}, \mathbf{d})} \| F_{ray}(\mathbf{o}, \mathbf{d}) - D(r; F_{point}^{Lo}) \|_2^2 $$
    Note: Fray inputs are 6D $(\mathbf{o}, \mathbf{d})$ but have 4 degrees of freedom since $\mathbf{o}$ lies on a sphere and $\mathbf{d}$ is a unit vector [S2, unofficial].

**Stage 3: Train Hi-NeRF**
1.  Freeze Lo-NeRF and Fray [S2, unofficial].
2.  Randomly initialize Hi-NeRF with default frequency $L=10$ [S2, unofficial].
3.  Sample points along rays according to the depth predicted by Fray (following the DONeRF strategy) [S2, unofficial].
4.  Optimize Hi-NeRF using the combined loss:
    $$ \mathcal{L} = \mathcal{L}_{rec} + \lambda \mathcal{L}_{empty} $$
    where $\lambda$ is a balancing parameter [S2, unofficial].
5.  Compute the empty space loss $\mathcal{L}_{empty}$ to regularize regions where Lo-NeRF predicts empty space [S2, unofficial]. For a ray $r$, the accumulated occupancy is:
    $$ acc(r) = \prod_{k=1}^{K} e^{-\sum_{k_0=1}^{k-1} \sigma_{k_0} \delta_{k_0}} (1 - e^{-\sigma_k \delta_k}) $$
    The loss is applied only to rays where $acc_{Lo}(r) < \tau$ (with $\tau = 0.01$):
    $$ \mathcal{L}_{empty} = \sum_{r: acc_{Lo}(r) < \tau} acc_{Hi}(r) $$
    This forces the Hi-NeRF to have zero occupancy in empty regions identified by Lo-NeRF [S2, unofficial].

### Formulas
*   **Volume Rendering:**
    $$ \hat{C}(r) = \sum_{k=1}^{K} e^{-\sum_{k_0=1}^{k-1} \sigma_{k_0} \delta_{k_0}} (1 - e^{-\sigma_k \delta_k}) c_k $$
    where $\sigma_k = \sigma(r(t_k))$, $c_k = c(r(t_k))$, and $\delta_k = t_{k+1} - t_k$ [S2, unofficial].
*   **Reconstruction Loss:**
    $$ \mathcal{L}_{rec} = \sum_{r} \| \hat{C}(r) - C_{gt}(r) \|_2^2 $$ [S2, unofficial].
*   **Ray Loss:**
    $$ \mathcal{L}_{ray} = \sum_{r=(\mathbf{o}, \mathbf{d})} \| F_{ray}(\mathbf{o}, \mathbf{d}) - D(r; F_{point}^{Lo}) \|_2^2 $$ [S2, unofficial].
*   **Empty Space Loss:**
    $$ \mathcal{L}_{empty} = \sum_{r: acc_{Lo}(r) < \tau} acc_{Hi}(r) $$ [S2, unofficial].

### Parameters
*   **Frequency Threshold:** 25 (for tuning Lo-NeRF) [S2, unofficial].
*   **Empty Space Threshold ($\tau$):** 0.01 [S2, unofficial].
*   **Hi-NeRF Frequency ($L$):** 10 (default NeRF value) [S2, unofficial].
*   **Balancing Parameter ($\lambda$):** Not given in the sources [S2, unofficial].

### Edge Cases and Pitfalls
*   **High-Frequency Interpolation:** High-frequency positional encoding leads to poor interpolation results, which HALO mitigates by using Lo-NeRF for regularization [S2, unofficial].
*   **Blurry Edges:** Ray-based predictions (Fray) may suffer from blurry edges, but this is acceptable as only rough geometry is needed for regularization [S2, unofficial].
*   **Dynamic Scenes:** Using high-frequency encoding for the time axis introduces temporal flickering motion when the dynamic sequence observations are sparse [S2, unofficial].
*   **Small Baselines:** On small baselines with only 4 corner views, vanilla NeRF does not overfit, but HALO still benefits from low-frequency regularization for rendering realistic novel views [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is higher than baseline few-shot methods [S2, unofficial]. On dynamic scenes (TiNeuVox baseline), HALO takes 0.67 GPU/h compared to 0.17 GPU/h for TiNeuVox-S [S2, unofficial].
*   **Memory Complexity:** Requires storing three networks (Lo-NeRF, Fray, Hi-NeRF), increasing memory usage compared to single-network NeRFs [S2, unofficial].
*   **Performance:** On Realistic Synthetic scenes (8 views), HALO achieves PSNR 23.269, SSIM 0.863, LPIPS 0.152, comparable to DietNeRF but with better lighting consistency [S2, unofficial]. On dynamic scenes, HALO achieves PSNR 25.687, SSIM 0.914, LPIPS 0.116, outperforming DietNeRF and RegNeRF [S2, unofficial].
*   **Strengths:** No need for semantic supervision or pre-trained priors; handles few-shot and dynamic scenes effectively; reduces floating outliers [S2, unofficial].
*   **Limitations:** Higher training time; requires careful tuning of the low-frequency parameter [S2, unofficial].

## Background
HALO (Harnessing Low-Frequency Neural Fields) was proposed in the paper "Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis" [S2, unofficial]. It was developed to address the overfitting issues in NeRF when trained on few views, particularly in few-shot view synthesis and dynamic scene reconstruction [S2, unofficial]. The method builds on the observation that low-frequency fields generalize better for coarse geometry, while high-frequency fields capture details but overfit easily [S2, unofficial]. It is evaluated on Realistic Synthetic scenes, Stanford Light Field Archive, LLFF, and D-NeRF dynamic scenes [S2, unofficial].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
