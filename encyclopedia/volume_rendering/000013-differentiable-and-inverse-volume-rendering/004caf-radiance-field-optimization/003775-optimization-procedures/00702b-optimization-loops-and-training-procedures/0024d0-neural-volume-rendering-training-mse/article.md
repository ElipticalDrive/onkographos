# Neural Volume Rendering Training (MSE)

Also called: Hierarchical Geometric Guidance (HGG), Joint Training of Fourier Feature Volume and MLP, Training and Encoding Pipeline

## Overview
Neural Volume Rendering Training (MSE) covers optimization procedures for Implicit Neural Representations (INRs) in volume rendering, specifically the Hierarchical Geometric Guidance (HGG) method for sparse-view inputs and the Plenoptic PNG (PPNG) method for compact real-time rendering [S1][S2, unofficial]. It solves geometric misalignment and bias from direct depth supervision in sparse-view scenarios, and addresses the need for compact, efficiently decodable neural field encodings [S1][S2, unofficial]. Unlike standard NeRF training that suffers depth bias when using sparse Structure-from-Motion (SfM) points, HGG uses depth priors solely to guide sampling region initialization and expansion, avoiding direct geometric supervision [S2, unofficial]. Unlike dense voxel-based methods, PPNG utilizes a Fourier feature volume with run-length encoded density caching for extreme compactness [S1].

## How it works
**Inputs:**
- A set of posed images $I$ with known camera extrinsics and intrinsics [G].
- Sparse depth priors $t_{depth}$ derived from SfM (for HGG) [S2, unofficial].
- Ground truth pixel colors $C_{gt}$ [S1][S2, unofficial].

**Outputs:**
- Optimized model parameters: Fourier feature volume $V$, shallow MLP weights $\theta$, and optionally coarse/fine model parameters $\Theta_c, \Theta_f$ (for HPG variant) [S1][S2, unofficial].
- Encoded binary file containing $V$, $\theta$, and density cache (for PPNG) [S1].

**Data Structures:**
1. **Fourier Feature Volume ($V$):** A 3D grid storing frequency parameters [S1].
    - Dimensions: $Q \times Q \times Q$ where $Q=80$ [S1].
    - Content: Factorized components. For PPNG-1, $R=8$ components; PPNG-2, $R=2$ [S1].
    - Encoding: Run-Length Encoded (RLE) for density cache [S1].
2. **Shallow MLP ($g_\theta$):**
    - Input: Feature vector of size $F=32$ (derived from $2 \times L \times C$, where $L=4$ frequency levels, $C$ channel dim) [S1].
    - Architecture: Single linear layer produces density and a 15-length feature vector, followed by a 2-layer MLP with size 16 hidden layer taking the feature vector and degree-3 spherical harmonics (length 16) of viewing direction to output RGB [S1].
    - Total parameters: 1,072 [S1].
3. **Binary File:** Aggregated using CBOR, containing Fourier feature parameters, MLP weights, and voxel-based density caches [S1].

**Numbered Steps:**

1. **Initialization (HGG Specific):** Initialize near plane $t_n$ and far plane $t_f$ close to the sparse depth prior $t_{depth}$ to define a local sampling region [S2, unofficial]. Set iteration counter $i=0$.
2. **Sampling Region Adjustment (HGG Specific):** Calculate the region adjustment rate $\gamma(i)$:
    $$ \gamma(i) = \frac{1 - \cos((\min(\max(i/N_{hgg}, \epsilon_{hgg}), 1)) \pi)}{2} $$
    where $N_{hgg}$ is the number of iterations until full bounds are reached, and $\epsilon_{hgg}$ is the minimum adjusting rate (typically 0.2) [S2, unofficial]. Update near and far planes for iteration $i$:
    $$ t_n(i) = t_{depth} + (t_n - t_{depth}) \gamma(i) $$
    $$ t_f(i) = t_{depth} + (t_f - t_{depth}) \gamma(i) $$
    where $t_n, t_f$ are the initial bounds [S2, unofficial]. This gradually extends the sampling region from local (near depth prior) to global (full scene bounds) over $N_{hgg}$ iterations (typically 10% of total training iterations) [S2, unofficial].
3. **Volume Rendering Query:** For each ray $r$, sample $N$ points $t_i \in [t_n(i), t_f(i)]$ [S2, unofficial]. Query the neural network (Fourier features + MLP) to obtain density $\sigma_i$ and color $c_i$ at each sample point [S1][S2, unofficial]. Compute transmittance $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ and interval $\delta_i = t_{i+1} - t_i$ [S2, unofficial]. Render predicted color $\hat{C}_{recon}(r)$:
    $$ \hat{C}_{recon}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) c_i $$
    [S2, unofficial].
4. **Loss Computation:** Minimize Huber loss between rendered color $\hat{C}_{recon}$ and ground truth $C_{gt}$ for standard HGG/PPNG training [S1]. For the Hierarchical Photometric Guidance (HPG) variant, query coarse model $f_\Theta$ with stratified samples $t_c$ to get $\hat{C}_{crecon}$ [S2, unofficial]. Query fine model with union of coarse and fine samples $t_c \cup t_f$ (via inverse transform sampling) to get $\hat{C}_{frecon}$ [S2, unofficial]. Compute loss:
    $$ L_{hpg} = \frac{1}{2} \sum_{r \in R} \left( C_{gt}(r) - \hat{C}_{crecon}(r; t_c) \right)^2 + \left( C_{gt}(r) - \hat{C}_{frecon}(r; t_c \cup t_f) \right)^2 $$
    where $R$ is the set of all rays [S2, unofficial].
5. **Optimization:** Update parameters (Fourier features, MLP weights) using Adam optimizer [S1][S2, unofficial]. Typical learning rate: $1 \times 10^{-3}$ exponentially decaying to $1 \times 10^{-5}$ [S2, unofficial]. Sample sizes: 64 points for coarse model, 128 for fine model (in HPG variant) [S2, unofficial].
6. **Encoding (PPNG Specific):** After training, aggregate Fourier feature parameters, shallow MLP weights, and voxel-based density caches into a single binary file using CBOR [S1]. Density cache is RLE-encoded [S1].

**Parameters:**
- $N_{hgg}$: Iterations for full bounds expansion. Typical value: 10% of total training iterations [S2, unofficial].
- $\epsilon_{hgg}$: Minimum adjusting rate. Typical value: 0.2 [S2, unofficial].
- $Q$: Volume quantization size. Typical value: 80 [S1].
- $L$: Frequency levels. Typical value: 4 [S1].
- $D$: Feature dimension. Typical value: 4 [S1].
- $N_{coarse}$: Coarse samples. Typical value: 64 [S2, unofficial].
- $N_{fine}$: Fine samples. Typical value: 128 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Depth Bias:** Direct supervision of sparse depth priors introduces bias $\Delta P$ due to keypoint mismatching ($\Delta d$) and small translations between frames, causing geometric misalignment [S2, unofficial]. HGG avoids this by using depth only for sampling region initialization [S2, unofficial].
- **Precision:** Half-precision floating points are used for storage, resulting in compact sizes (125KB for PPNG-1/2, 32.7MB for PPNG-3 including MLP) [S1].
- **Decoding Time:** RLE and CBOR decoding is efficient, taking less than 20 ms combined [S1].

## Subtopics

### Hierarchical Photometric Guidance
Trains a coarse model and a fine model to improve novel view synthesis performance by combining their predicted colors in the loss function [S2, unofficial]. It differs from single-model training by explicitly supervising both coarse and fine predictions against ground truth, using stratified sampling for the coarse model and inverse transform sampling for the fine model [S2, unofficial]. Choose this when higher fidelity is needed and computational budget allows for two forward passes per ray [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Training time depends on the number of iterations and samples per ray [G]. HGG adds overhead for region adjustment calculations but avoids direct depth supervision bias [S2, unofficial]. PPNG decoding is extremely fast (<20 ms) due to RLE and CBOR efficiency [S1].
- **Memory Complexity:** PPNG is highly compact. PPNG-1/2 size is ~125KB, PPNG-3 is ~32.7MB (including MLP) [S1]. RLE density cache adds 50KB-150KB depending on scene complexity [S1].
- **Performance:** HGG improves geometric accuracy and depth estimation edges on sparse view datasets (e.g., DTU, LLFF) compared to baselines [S2, unofficial]. PPNG enables real-time, interactive viewing with minimal storage [S1].
- **Strengths:** Avoids depth bias (HGG); extremely compact and portable (PPNG); robust to outliers via Huber loss (PPNG) [S1][S2, unofficial].
- **Limitations:** HGG requires sparse depth priors from SfM [S2, unofficial].

## Background
The HGG method originates from the HG3-NeRF paper, which addresses sparse view inputs by guiding NeRF with hierarchical geometric guidance using sparse depth priors for sampling regions [S2, unofficial]. The PPNG method originates from the Plenoptic PNG paper, focusing on real-time neural radiance fields with extreme compactness via Fourier feature volumes and efficient encoding [S1]. The HG3-NeRF paper also introduces Hierarchical Photometric Guidance (HPG) and Hierarchical Semantic Guidance (HSG) as additional components of the full framework [S2, unofficial].

## Sources
[S1] Plenoptic PNG: Real-Time Neural Radiance Fields in 150 KB, https://doi.org/10.1109/3dv66043.2025.00051, fetched 2026-10-26
[S2] HG3-NeRF: Hierarchical Geometric, Semantic, and Photometric Guided Neural Radiance Fields for Sparse View Inputs, https://doi.org/10.48550/arXiv.2401.11711, fetched 2026-10-29 (unofficial)
