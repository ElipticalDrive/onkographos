# Normal Supervision Loss

Also called: Dense Surface Normal Loss, Geometric Alignment Term (Normal Loss), Monocular Normal Supervision, Monocular Normal Supervision Loss, Normal Loss with Geometric Prior

## Overview
Normal Supervision Loss guides surface orientation by comparing volume-rendered normal maps against geometric priors derived from external sources such as PI3 point maps or DepthAnythingV2 [S1, unofficial][S2]. It solves the problem of noisy or ambiguous surface normals in sparse-view or reflective scenarios by providing explicit geometric constraints [S1, unofficial]. Unlike methods that rely on gradients of rendered depths, which are unstable, this method uses direct normal alignment [S1, unofficial]. It is distinct from [Geometric Prior Guided Geometry Learning](16865-geometric-prior-guided-geometry-learning.md) in its specific formulation of rendering voxel normals and its annealing schedule [S1, unofficial].

## How it works
**Inputs:**
- Volume representation (e.g., trilinearly interpolated grid or SDF field) [S1, unofficial].
- Pretrained monocular outputs: per-view point maps $P_i$ or normal priors [S1, unofficial][S2].
- Image mask $M$ defining valid pixels [S1, unofficial].

**Outputs:**
- Scalar loss value $L_{normal}$ [S1, unofficial].

**Data Structures:**
- **Voxel Normal ($n_v$):** Computed analytically from the interpolation function. For a voxel $v$ with geometry $g_{ov}$, the normal at the voxel center $q_c = (0.5, 0.5, 0.5)$ is:
  $$ n_v = \text{normalize}(\nabla_q \text{interp}(g_{ov}, q_c)) $$
  where $\nabla_q$ is the gradient with respect to local voxel coordinates and $\text{normalize}(\cdot)$ denotes L2 normalization [S1, unofficial].
- **Rendered Normal Map ($N_{rendered}$):** Accumulated along rays using the volumetric rendering equation, replacing color $c_i$ with normal $n_i$:
  $$ N_{rendered}(u) = \sum_{i=1}^{N_{ray}} T_i \alpha_i n_i $$
  where $T_i$ is transmittance, $\alpha_i$ is opacity, and $n_i$ is the interpolated normal at sample point $i$ [S1, unofficial].
- **Prior Normal Map ($N_{prior}$):** Derived from the per-view point map $P_i$ by computing surface normals from the 3D points projected to 2D [S1, unofficial].

**Steps:**
1. **Compute Prior Normals:** For each camera view $i$, generate $N_{prior}$ from the monocular point map $P_i$ [S1, unofficial].
2. **Compute Voxel Normals:** Calculate $n_v$ for all voxels using the analytical gradient of the trilinear interpolation at the voxel center [S1, unofficial].
3. **Render Normals:** For each pixel $u$ in the image, render $N_{rendered}(u)$ by accumulating voxel normals along the ray using the standard alpha-compositing formula [S1, unofficial].
4. **Transform Coordinates:** Ensure $N_{prior}$ is transformed to the same coordinate system as $N_{rendered}$ [S3].
5. **Compute Loss:** Calculate the robust cosine distance loss over valid pixels $u \in M$ [S1, unofficial].
6. **Apply Weight Schedule:** Multiply $L_{normal}$ by $\lambda_n$ based on iteration $\tau$ [S1, unofficial].

**Formulas:**
Implementations vary in their distance metric. Source [S1, unofficial] and [S2] use a cosine distance formulation:
$$ L_{normal} = \frac{1}{|M|} \sum_{u \in M} \left( 1 - N_{rendered}(u) \cdot N_{prior}(u) \right) $$
where $|M|$ is the number of valid pixels [S1, unofficial]. Source [S2] explicitly normalizes the vectors in the denominator:
$$ \mathcal{L}_{\text{normal}} = 1 - \frac{N \cdot N_{\text{pseudo}}}{\|N\|_2 \|N_{\text{pseudo}}\|_2} $$
where $N$ is the rendered voxel surface normal and $N_{\text{pseudo}}$ is the dense pseudo-ground-truth surface normal [S2]. Source [S3] combines angular and L1 losses:
$$ L_{normal} = \sum_{r \in R} \| \hat{N}(r) - \bar{N}(r) \|_1 + \| 1 - \hat{N}(r)^T \bar{N}(r) \|_1 $$
where $\hat{N}$ is the rendered normal, $\bar{N}$ is the prior normal transformed to the same coordinate system, and $R$ is the set of sampled rays [S3].

**Parameters:**
- **DTU Scenes:** $\lambda_n = 0.10$ for $0 \le \tau < 4000$, $\lambda_n = 0.01$ for $4000 \le \tau < 6000$, and $\lambda_n = 0.00$ for $\tau \ge 6000$ [S1, unofficial].
- **Tanks-and-Temples Scenes:** $\lambda_n = 0.01$ for $0 \le \tau < 4000$, $\lambda_n = 0.005$ for $4000 \le \tau < 8000$, and $\lambda_n = 0.00$ for $\tau \ge 8000$ [S1, unofficial].
- **MonoSDF Default:** $\lambda_3 = 0.05$ applied constantly [S3].

**Edge Cases and Pitfalls:**
- **Noisy Priors:** $N_{prior}$ is derived from imperfect monocular estimates and can be noisy [S1, unofficial]. This is mitigated by annealing $\lambda_n$ to zero in final fine-tuning stages [S1, unofficial].
- **Reflective Objects:** Standard training may fail on reflective surfaces (e.g., DTU scan 110) due to specular highlights causing noisy geometry [S1, unofficial]. Extending normal supervision until the end of training reduces floating artifacts and improves mesh smoothness [S1, unofficial].
- **Coordinate Systems:** Failure to transform $N_{prior}$ and $N_{rendered}$ to the same coordinate system results in incorrect loss computation [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_normal_loss(rendered_normals, prior_normals, valid_mask):
    # rendered_normals: (H, W, 3) or (N, 3) float32
    # prior_normals: (H, W, 3) or (N, 3) float32
    # valid_mask: (H, W) bool
    N_r = rendered_normals[valid_mask]
    N_p = prior_normals[valid_mask]
    # L2 normalize to unit length
    N_r = N_r / (np.linalg.norm(N_r, axis=1, keepdims=True) + 1e-8)
    N_p = N_p / (np.linalg.norm(N_p, axis=1, keepdims=True) + 1e-8)
    # Cosine distance loss (S1, S2)
    cosine_sim = np.sum(N_r * N_p, axis=1)
    loss = np.mean(1.0 - cosine_sim)
    return loss
```

## Subtopics

### [Normal and Depth Consistency Loss](23224-normal-and-depth-consistency-loss.md)
A loss term that enforces consistency between the rendered surface normal and the normal estimated from the rendered depth map, stabilizing field geometry. It differs from Normal Supervision Loss by deriving the reference normal from the scene's own rendered depth rather than an external monocular prior, ensuring internal geometric coherence.

## Operating characteristics
- **Time Complexity:** Adds $O(N_{rays} \cdot N_{samples})$ per iteration for normal rendering, similar to color rendering [S1, unofficial]. Prior normal computation is $O(N_{pixels})$ per view [S2].
- **Memory Complexity:** Requires storing $N_{rendered}$ and $N_{prior}$ maps [S1, unofficial]. Not given in the sources.
- **Strengths:** Provides strong geometric guidance for surface orientation, especially in sparse-view settings [S1, unofficial]. Effective at reducing floating artifacts on reflective surfaces [S1, unofficial].
- **Limitations:** Dependent on the quality of the monocular prior network [S1, unofficial]. Noisy priors can mislead optimization if not annealed [S1, unofficial].
- **When to Use:** Sparse-view reconstruction, reflective objects, or when depth gradients are unreliable [S1, unofficial].

## Background
Introduced in [S1, unofficial] and [S3] to leverage monocular geometric cues for neural implicit surface reconstruction [S1, unofficial][S3]. SVRecon introduced the use of PI3 point maps for normal priors with a specific annealing schedule [S1, unofficial]. MonoSDF proposed a similar concept using angular and L1 losses [S3]. The method addresses the limitation of relying solely on photometric and depth losses, which can be ambiguous for surface orientation [S1, unofficial].

## Sources
[S1] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
[S2] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26
[S3] MonoSDF: Exploring Monocular Geometric Cues for Neural Implicit Surface Reconstruction, https://doi.org/10.52202/068431-1814, fetched 2026-10-26
