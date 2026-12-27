# Laplacian Frequency Hierarchies

Also called: Laplacian Frequency Hierarchies for 3D Gaussian Splatting, Laplacian framework, Laplacian-GS, coarse-to-fine, frequency-staged training, frequency-factorized 3DGS

## Overview
Laplacian Frequency Hierarchies is a training strategy for 3D Gaussian Splatting that decomposes the image supervision signal into a low-frequency base component and high-frequency residual components, optimizing them via separate, frequency-specific Gaussian fields [S1]. Unlike prior frequency-based methods that use frequency cues only for scheduling or resolution adjustment, this method incorporates frequency at the representation level by decomposing the scene into these fields and archiving completed lower-frequency fields to reduce the active primitive burden during subsequent stages [S1]. It is designed as a plug-and-play module that can be stacked onto accelerated backbones like Taming-3DGS and FastGS to significantly reduce training time and peak memory usage, particularly at high resolutions [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of training views at a target resolution (1K, 2K, or 4K); a total iteration count $T_{\text{total}}$; a hierarchy depth $L$; and an iteration split vector $I = [t_1, t_2, \dots, t_L]$ where $\sum_{l=1}^L t_l = T_{\text{total}}$ [S1].
*   **Outputs:** A set of $L$ Gaussian fields $\mathcal{G} = \{\mathcal{G}_1, \mathcal{G}_2, \dots, \mathcal{G}_L\}$, where each $\mathcal{G}_l$ contains primitives optimized for the $l$-th frequency band [S1].

**Data Structures**
Each Gaussian primitive $i$ in a field $\mathcal{G}_l$ is parameterized by:
*   Mean position: $\mu_i \in \mathbb{R}^3$ [S1].
*   Opacity: $\sigma_i \in (0, 1)$ [S1].
*   Covariance matrix: $\Sigma_i \in \mathbb{R}^{3\times3}$, parameterized as $\Sigma_i = R_i S_i S_i^\top R_i^\top$, where $R_i$ is a rotation matrix and $S_i = \text{diag}(s_i)$ is a diagonal scale matrix [S1].
*   View-dependent appearance parameters (e.g., spherical harmonics coefficients) [S1].

The Gaussian density function for a primitive is:
$$ G_i(x) = \exp\left(-\frac{1}{2}(x - \mu_i)^\top \Sigma_i^{-1}(x - \mu_i)\right) $$
where $x$ is a 3D point [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_laplacian_hierarchies(training_views, total_iterations, L, iteration_split):
    fields = [[] for _ in range(L)]
    
    for l in range(L):
        t_l = iteration_split[l]
        # [G] Initialize primitives for the current frequency band using standard 3DGS initialization
        fields[l] = initialize_gaussians()
        
        for step in range(t_l):
            view = random.choice(training_views)
            # Render image using only the primitives of the current field for optimization [S1]
            rendered_image = rasterize(fields[l], view)
            gt_image = view.image
            loss = photometric_loss(rendered_image, gt_image)
            fields[l] = optimize_step(fields[l], loss)
            
        # Archive completed field: freeze parameters and remove from active optimization [S1]
        fields[l] = freeze(fields[l])
        
    return fields

def render_novel_view(novel_view_camera, fields):
    # Sequentially render each archived field [S1]
    base_image = rasterize(fields[0], novel_view_camera)
    final_image = base_image
    for l in range(1, len(fields)):
        residual_image = rasterize(fields[l], novel_view_camera)
        final_image = final_image + residual_image
    return final_image

def initialize_gaussians():
    # [G] Standard 3DGS initialization: sample positions, set scales, rotations, opacities, and SH coefficients
    return []

def rasterize(primitives, camera):
    # [G] Standard 3DGS rasterization: project 3D Gaussians to 2D, sort by depth, alpha-composite
    return rendered_image

def photometric_loss(rendered, ground_truth):
    # [G] Standard photometric loss combining L1 and SSIM
    return 0.8 * L1(rendered, ground_truth) + 0.2 * (1 - SSIM(rendered, ground_truth))

def optimize_step(primitives, loss):
    # [G] Standard gradient descent update on primitive parameters
    return primitives

def freeze(primitives):
    # [G] Mark parameters as read-only to stop optimization
    return primitives
```

**Parameters**
*   **Number of Levels ($L$):** The hierarchy depth. Default is 2 levels for 1K resolution. For 4K resolution, 4 levels are used to reduce peak Gaussians from 1.74M to 0.49M [S1].
*   **Iteration Split ($I$):** The distribution of total training iterations across the $L$ levels. Default for 2-level (1K) is $(10,000, 20,000)$ [S1]. Default for 4-level (4K) is $(15,000, 7,500, 7,500, 15,000)$ [S1]. Performance is relatively insensitive to the iteration split between stages [S1].
*   **Resolution:** Tested at 1K, 2K, and 4K [S1].

**Edge Cases and Pitfalls**
*   **Increasing Levels:** Increasing the number of Laplacian levels ($L$) consistently degrades reconstruction quality due to the accumulation of structural misalignment errors across multiple frequency bands [S1]. Under the 1K setting, a two-level hierarchy achieves the best balance between training efficiency and reconstruction quality [S1].
*   **Loss Design:** Directly fitting the residual (using ground truth Laplacian or rendered residual supervision) underperforms the default reconstructed-image supervision. Supervising the final reconstructed image at each level is more effective [S1].
*   **Inference FPS:** While training efficiency improves, inference FPS may decrease because the final image is reconstructed from separately rendered frequency fields, requiring sequential rendering of all $L$ fields [S1].

## Operating characteristics
*   **Training Speed:** Achieves average training speedups of $1.73\times$ and $1.21\times$ at 1K resolution, and $1.74\times$ and $1.33\times$ at 4K resolution when combined with Taming-3DGS and FastGS backbones, respectively [S1]. On MipNeRF 360 1K with Taming backbone, training time reduced from 8.88 to 5.13 minutes [S1]. With FastGS, from 4.82 to 3.96 minutes [S1].
*   **Memory Usage:** Reduces peak GPU memory requirements and peak Gaussian count by splitting training into smaller fields. For example, at 4K, peak Gaussians reduced from 1.74M to 0.49M with 4 levels [S1].
*   **Quality:** Maintains competitive reconstruction quality. On MipNeRF 360 1K with Taming backbone, PSNR dropped by 0.34 dB; with FastGS, by 0.29 dB [S1]. Slight metric degradation can occur in some cases, which we attribute to additional approximation error introduced by the hierarchical rendering and composition [S1].
*   **Scalability:** Efficiency gains become more pronounced at higher resolutions (2K, 4K) [S1].
*   **Strengths:** Plug-and-play compatibility; orthogonal to existing 3DGS accelerations; reduces active Gaussian workload; interpretable frequency representation [S1].
*   **Limitations:** Potential decrease in inference FPS due to sequential rendering of frequency fields; degradation in quality with too many levels ($L > 2$ for 1K); slight PSNR drop compared to baseline [S1].
*   **When to Use:** When training time and memory are constrained, especially at high resolutions (2K, 4K), and when using backbones like Taming-3DGS or FastGS [S1].
*   **When Not to Use:** When maximum inference FPS is critical (due to sequential rendering overhead) or when maximum possible reconstruction quality is required without any compromise (due to slight PSNR drop and potential misalignment errors) [S1].

## Background
Laplacian Frequency Hierarchies was proposed by Yixiong Yang, Sisheng Zhang, Qingsong Yan, Shaohuai Shi, and Qiang Wang from Harbin Institute of Technology, Shenzhen, and XGRIDS [S1]. The paper was published on arXiv in September 2026 [S1]. The method addresses the bottleneck in 3D Gaussian Splatting training where continual growth of Gaussian primitives increases computation and peak memory usage, especially at high resolutions [S1]. It builds on the observation that novel view synthesis produces image-plane signals with naturally structured frequency components, and leverages Laplacian decomposition to factorize the representation [S1].

## Sources
[S1] Laplacian Frequency Hierarchies for Efficient 3D Gaussian Splatting Training, https://doi.org/10.48550/arxiv.2609.03334, fetched 2026-10-26
