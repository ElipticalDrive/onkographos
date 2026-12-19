# V4D (Voxel for 4D Novel View Synthesis)
## Overview
V4D is a voxel-based architecture for 4D novel view synthesis in dynamic scenes using single-view video, modeling the 4D neural radiance field directly without a canonical space [S1]. It differs from its parent [Voxel-based Representation](10852-voxel-based-representation.md) by explicitly separating the density and texture fields into distinct 3D voxel grids and incorporating a conditional positional encoding (CPE) and look-up table (LUT) refinement module to mitigate the over-smoothing inherent in total variation regularization [S1]. Unlike continuous neural radiance fields such as [Neural Radiance Fields](4972-neural-radiance-fields.md) which require per-pixel MLP optimization, V4D uses pre-computed volumetric features to avoid per-pixel network evaluations [S1]. It outperforms methods like D-NeRF, NDVG, and TiNeuVox in PSNR/SSIM on synthetic dynamic scenes, though it requires longer training times due to the lack of canonical space adaptation [S1].
## How it works
**Inputs:** Single-view video frames (image $C(r)$ and corresponding camera poses), time index $t$ [S1].
**Outputs:** Rendered RGB image $\hat{C}(r)$ for novel views and time steps [S1].

**Data Structures:**
1. **Density Volume ($V_{den}$):** A 3D voxel grid of size $160 \times 160 \times 160 \times 12$ storing latent features for density, initialized to zero [S1].
2. **Texture Volume ($V_{tex}$):** A 3D voxel grid of size $160 \times 160 \times 160 \times 12$ storing latent features for texture/color, initialized to zero [S1].
3. **Basic LUTs:** $M=5$ learnable 3D LUTs of resolution $33 \times 33 \times 33$, with one initialized as identity and the rest as zero [S1].

**Numbered Steps:**
1. **Ray Sampling:** For each pixel in the target view, sample $N$ points $\mathbf{x}_i = (x_i, y_i, z_i)$ along the ray $\mathbf{r}$ within the grid bounds [S1]. Calculate depth $t_i$ for each point [S1]. Compute transmittance $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ and step size $\delta_i = t_{i+1} - t_i$ [S1].
2. **Feature Sampling:** For each sample point $\mathbf{x}_i$ and time $t$, retrieve features from the voxel grids using trilinear interpolation: $F_{den} = \text{Trilinear}(V_{den}, \mathbf{x}_i)$ and $F_{tex} = \text{Trilinear}(V_{tex}, \mathbf{x}_i)$ [S1].
3. **Conditional Positional Encoding (CPE):** Apply CPE to the texture feature $F_{tex}$ to recover high-frequency details, but do not apply it to $F_{den}$ to preserve zero initialization [S1].
   $$
   \hat{F}_{tex} = \text{CPE}(F_{tex}, t) = \left( \sin\left(2^\pi F_{tex} + \frac{2\pi}{L-1}t\right), \cos\left(2^\pi F_{tex} + \frac{2\pi}{L-1}t\right) \right)
   $$
   where $L=5$ is the frequency order [S1]. Set $\hat{F}_{den} = F_{den}$ [S1].
4. **Concatenation:** Concatenate the time index $t$, 3D location $(x_i, y_i, z_i)$, view direction $(\theta, \phi)$, and the encoded features $(\hat{F}_{den}, \hat{F}_{tex})$ into a single vector $\mathbf{v}_i$ [S1].
5. **MLP Prediction:** Feed $\mathbf{v}_i$ into a 5-layer MLP to predict density $\sigma_i$ [S1]. Feed $\mathbf{v}_i$ into a separate 5-layer MLP to predict RGB color $\mathbf{c}_i$ [S1].
6. **Volume Rendering:** Compute coarse RGB color $\hat{C}_{coarse}(r)$ using the volume rendering equation:
   $$
   \hat{C}_{coarse}(r) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
   $$
   [S1].
7. **Pseudo-Surface Depth Estimation:** Compute depth $\hat{d}$ for spatial awareness in refinement:
   $$
   \hat{d} = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) t_i
   $$
   [S1].
8. **LUTs Refinement:** Treat $\hat{C}_{coarse}(r)$ as spatial coordinates in RGB space [S1]. Perform trilinear interpolation on each of the $M=5$ basic LUTs to get interpolated colors $\mathbf{c}_{lut}^{(m)}$ [S1]. Use a 10-layer MLP taking $\hat{d}$ as input to predict weights $w_m$ for each LUT [S1]. Combine interpolated colors: $\mathbf{c}_{refined} = \sum_{m=1}^{M} w_m \mathbf{c}_{lut}^{(m)}$ [S1]. Repeat this refinement process for $Z=3$ iterations [S1].
9. **Loss Calculation:** Compute total loss (see Formulas) and backpropagate to update voxel grids and MLPs [S1].

**Formulas:**
* **Total Loss:**
  $$
  Loss = w_1 L_{rgb} + w_2 L_{pt\_rgb} + w_3 L_{bg} + w_4 L_{TV}
  $$
  [S1].
* **RGB Loss:**
  $$
  L_{rgb} = \frac{1}{R} \sum_{r \in R} |\hat{C}(r) - C(r)|^2
  $$
  where $R$ is the set of training rays in a batch, $\hat{C}(r)$ is the ground truth color, and $C(r)$ is the rendered color [S1].
* **Point-wise RGB Loss:**
  $$
  L_{pt\_rgb} = \frac{1}{R} \sum_{r \in R} \sum_{i=1}^{K} (T_i a_i \hat{C}(r) - C(r))^2
  $$
  where $K$ is the number of queried points in the texture volume, $T_i$ is accumulated transmittance, and $a_i$ is the probability of termination at point $i$ [S1].
* **Background Loss:**
  $$
  L_{bg} = -T_{K+1} \log(T_{K+1}) - (1 - T_{K+1}) \log(1 - T_{K+1})
  $$
  Encourages foreground/background separation [S1].
* **Total Variation Loss ($L_{TV}$):** Applied directly to the voxel grids $V_{den}$ and $V_{tex}$ [S1].

**Parameters:**
* Voxel Grid Resolution: $160 \times 160 \times 160$ [S1].
* Voxel Channel Size: 12 [S1].
* MLP Depth (Density/Texture): 5 layers [S1].
* MLP Depth (Weight Prediction): 10 layers [S1].
* Frequency Order $L$: 5 [S1].
* Number of Basic LUTs $M$: 5 [S1].
* LUT Resolution: $33 \times 33 \times 33$ [S1].
* Refinement Iterations $Z$: 3 [S1].
* Learning Rate (Voxels): 0.1 [S1].
* Learning Rate (MLPs Density/Texture): $1e-3$ [S1].
* Learning Rate (LUTs/Weight MLPs): $1e-4$ [S1].
* Batch Size: 8,196 rays (Stage 1), 4,196 rays (Stage 2) [S1].
* Loss Weights: $w_1=1.0, w_2=0.01, w_3=0.001, w_4=0.1$ [S1].
* TV Loss Decay: Exponential decay factor 0.005 for $w_4$ [S1].
* Training Iterations: 250k (Synthetic datasets), 100k (Real datasets) [S1].

**Edge Cases and Pitfalls:**
* **Over-smoothing:** Total variation loss causes blurring and loss of high-frequency details [S1]. Mitigated by CPE and LUTs refinement [S1].
* **Learning Collapse:** Applying CPE to the density field feature $F_{den}$ breaks the zero-initialization rule required for correct volume rendering at the start of training, causing learning collapse. CPE is strictly applied only to the texture field feature $F_{tex}$ [S1].
* **Spatial Awareness Loss:** Using low-resolution images to predict LUT weights loses 3D spatial awareness. Mitigated by using pseudo-surface depth $\hat{d}$ to predict weights via an MLP [S1].
## Subtopics

### MAV3D
MAV3D synthesizes time-varying 3D scenes directly from text by optimizing a 4D neural radiance field under guidance from a pretrained text-to-video diffusion model. It differs from its parent [V4D](8762-v4d-voxel-for-4d-novel-view-synthesis.md) by employing a data-free supervision strategy that uses only text and video priors to create dynamic 3D content without any 4D datasets. It differs from its sibling [Explicit Neural View Synthesis](14921-explicit-neural-view-synthesis-voxel-based-neural-rendering.md) by introducing a hexplane-based 4D representation for efficient spacetime encoding.

### [Explicit Neural View Synthesis (Voxel-based Neural Rendering)](14921-explicit-neural-view-synthesis-voxel-based-neural-rendering.md)
Explicit Neural View Synthesis (ENR) is a novel view synthesis method that explicitly encodes sparse source observations into a volumetric representation (RGBα volume) to enable amortized rendering, avoiding per-pixel ray sampling and scene-specific optimization. Unlike continuous neural radiance fields such as NeRF [26], which require independent ray integrals for each pixel and prevent amortization across views, ENR pre-computes a shared RGBα volume that can be rendered for any target view via geometric transformations. This approach offers rendering speeds over 400x faster than continuous baselines while maintaining comparable or superior reconstruction quality.

### 4K4D
4K4D is a real-time 4D view synthesis method achieving 60FPS at 4K resolution on neural volumetric video [S2]. It introduces a hardware-accelerated differentiable depth-peeling algorithm on point clouds [S2]. It uses parameter-sharing of 4D structures to fuse geometry and appearance features, and pre-computes features on explicit geometry during inference [S2].

## Operating characteristics
* **Time Complexity:** Training is computationally intensive [S1]. V4D requires longer training times (e.g., 6.9 hours on A100 for synthetic datasets) compared to methods with canonical space adaptation like TiNeuVox (0.35 hours) because it relies on TV loss to pass temporal information between frames without a canonical space [S1].
* **Memory Complexity:** Uses two $160^3 \times 12$ voxel grids and 5 $33^3$ LUTs [S1]. This is a fixed memory footprint independent of scene complexity, unlike hash-based methods that may grow with detail [S1].
* **Inference Speed:** Inference time is 0.48 seconds (on A100) for synthetic datasets, which is faster than TiNeuVox (1.42 seconds) because V4D does not use an MLP-based sub-network to predict position offsets for each moment [S1].
* **Performance:** Outperforms D-NeRF, NDVG, and TiNeuVox in PSNR/SSIM on synthetic dynamic scenes (e.g., 33.72 PSNR vs 32.67 for TiNeuVox) [S1]. Competitive on real dynamic scenes [S1].
* **Strengths:** No canonical space required; plug-and-play LUT refinement; high accuracy compared to MLP-only methods; amortized rendering [S1].
* **Limitations:** Long training time; potential over-smoothing without CPE/LUTs; sensitive to CPE application on density fields [S1].
* **When to use:** When high-quality novel view synthesis of dynamic scenes from single-view video is needed, and training time is not the primary constraint, but fast inference is desired [S1].
* **When not to use:** When real-time training or extremely fast convergence is required, or when multi-view constraints are available (canonical space methods may be more efficient) [S1].
## Background
V4D was proposed by Gan et al. in 2023 [S1]. It addresses the limitations of MLP-based neural radiance fields in dynamic scenes, where global optimization is time-consuming and representation ability is limited without multi-view constraints [S1]. The method builds on the voxel-based representation family [10852-voxel-based-representation.md] but extends it to 4D (3D space + time) without relying on a canonical space, which is common in methods like D-NeRF [S1]. It was evaluated on 8 synthetic datasets [23] and 4 real scene datasets [21] [S1]. The code was made available at https://github.com/GANWANSHUI/V4D [S1].
## Sources
[S1] V4D: Voxel for 4D Novel View Synthesis, https://doi.org/10.1109/tvcg.2023.3312127, fetched 2026-10-26
[S2] EasyVolcap: Accelerating Neural Volumetric Video Research, https://doi.org/10.1145/3610543.3626173, fetched 2026-10-28
