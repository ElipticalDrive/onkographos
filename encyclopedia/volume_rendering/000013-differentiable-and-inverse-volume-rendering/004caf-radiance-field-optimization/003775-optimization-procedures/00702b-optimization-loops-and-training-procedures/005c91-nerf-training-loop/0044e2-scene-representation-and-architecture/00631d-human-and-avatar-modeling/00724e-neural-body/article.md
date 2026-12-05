# Neural Body

Also called: Neural Actor (NA)

## Overview
Neural Body is a method for novel view synthesis of dynamic human avatars from sparse multi-view videos, addressing the limitation of standard NeRF which struggles with articulated, moving bodies [S1][S2, unofficial][S4]. It solves the problem of rendering dynamic scenes by anchoring a structured latent code to a deformable human body model (SMPL), explicitly unwarping the surrounding 3D space into a canonical pose where a static NeRF is embedded [S2, unofficial][S4]. Unlike standard NeRF or rigid NeRF which assume dense input or static scenes, Neural Body enables interpolation between frames and poses using only a few synchronized input views [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sparse multi-view video frames (e.g., four synchronized views) of a human performer; SMPL model parameters (pose $\beta$, shape $\theta$) estimated from the input video [S1][S2, unofficial].
*   **Outputs:** Rendered RGB images for novel viewpoints and poses; optionally, a 3D mesh extracted from voxel density [S2, unofficial][S3].

**Data Structures:**
1.  **SMPL Model:** A parametric human body model with $V$ vertices [S1]. Each vertex $v_i$ is associated with a latent code $Z_i$ [S1, S4].
2.  **Latent Code:** A 16-dimensional vector $Z \in \mathbb{R}^{16}$ attached to each vertex of the SMPL model [S1].
3.  **NeRF MLPs:** Two coupled Multi-Layer Perceptrons (MLPs) as defined in the parent article [Human and Avatar Modeling](18785-human-and-avatar-modeling.md):
    *   Density network $F_\sigma$: Input $\gamma(\mathbf{x}')$, Output $\sigma$ [G].
    *   Color network $F_c$: Input $\gamma(\mathbf{x}')$, $\mathbf{d}$, and intermediate features, Output $\mathbf{c}$ [G].

**Numbered Steps:**
1.  **SMPL Fitting:** For each input frame $k$, estimate the SMPL pose and shape parameters to fit the human body in the observed images [S1][S2, unofficial].
2.  **Deformation to Canonical Space:** For a query point $\mathbf{p}$ in the current frame's coordinate system:
    *   Compute skinning weights $w^s$ for $\mathbf{p}$ relative to the SMPL skeleton [S5].
    *   Apply the inverse skinning transformation $\mathcal{S}$ defined by the SMPL model parameters to warp $\mathbf{p}$ to the canonical pose $\mathbf{p}'$ [S2, unofficial][S5].
    *   Formula for rigid deformation: $\mathbf{p}' = \mathcal{S}(\mathbf{p}, \mathcal{M}, w^s)$, where $\mathcal{M}$ is the estimated motion and $w^s$ are skinning weights [S5].
3.  **Latent Code Retrieval:** Retrieve the latent code $Z$ associated with the SMPL vertex (or interpolate from vertices using $w^s$) corresponding to the location of $\mathbf{p}'$ [S1, S4].
4.  **NeRF Query:**
    *   Encode the canonical position $\mathbf{p}'$ using positional encoding $\gamma(\mathbf{p}')$ [G].
    *   Encode the viewing direction $\mathbf{d}$ using positional encoding $\gamma(\mathbf{d})$ [G].
    *   Concatenate $\gamma(\mathbf{p}')$, $\gamma(\mathbf{d})$, and the latent code $Z$ as input to the NeRF MLPs [S1, S4]. [G: The exact concatenation order and whether $Z$ is added to the position encoding or passed as a separate condition is not explicitly detailed in the sources, but standard practice for latent-conditioned NeRFs involves concatenation or modulation. The source states latent codes are "anchored" and used to "encode local geometry and appearance" [S4].]
    *   Predict density $\sigma$ and color $\mathbf{c}$ [S2, unofficial].
5.  **Volume Rendering:** Compute the pixel color $C(\mathbf{r})$ using the standard volumetric rendering integral along the ray $\mathbf{r}$ [G]:
    $$
    C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    where $\delta_i$ is the distance between samples [G].

**Parameters:**
*   Latent code dimension: 16 [S1].
*   Number of input views: Typically 4 synchronized views [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Artifacts in 3D Extraction:** Extracting a 3D mesh directly from the voxel density produced by Neural Body results in artifacts [S3].
*   **Sparse Input:** The method is designed for sparse inputs (e.g., 4 views); performance degrades if input is significantly denser or sparser than the training regime [S2, unofficial].
*   **Deformation Accuracy:** Inaccurate SMPL estimation can negatively impact reconstruction results [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_neural_body(ray_origin, ray_direction, smpl_vertices, smpl_skinning_weights, latent_codes, 
                       nerf_sigma_mlp, nerf_color_mlp, near, far, step):
    """
    Renders a single ray for a specific frame using the Neural Body method.
    
    Args:
        ray_origin: (3,) array, origin of the ray in world space.
        ray_direction: (3,) array, direction of the ray in world space (normalized).
        smpl_vertices: (V, 3) array, vertices of the SMPL mesh in world space.
        smpl_skinning_weights: (V, 24) array, skinning weights for each vertex relative to SMPL joints.
        latent_codes: (V, 16) array, latent codes attached to each SMPL vertex.
        nerf_sigma_mlp: Function, density network.
        nerf_color_mlp: Function, color network.
        near: float, near clipping plane distance.
        far: float, far clipping plane distance.
        step: float, fixed sampling step size along the ray.
        
    Returns:
        color: (3,) array, rendered RGB color.
    """
    # 1. Initialize volume rendering accumulators
    color_accum = [0.0, 0.0, 0.0]
    transmittance = 1.0
    
    # 2. Sample points along the ray with fixed step size
    t = near
    while t <= far:
        # Compute world-space query point
        p_world = [ray_origin[0] + t * ray_direction[0],
                   ray_origin[1] + t * ray_direction[1],
                   ray_origin[2] + t * ray_direction[2]]
        
        # 3. Deform to canonical space and retrieve latent code
        # Compute skinning weights for p_world relative to SMPL skeleton [S5]
        # Interpolate latent codes using skinning weights [S1, S4]
        p_canonical, latent_z = warp_to_canonical(p_world, smpl_vertices, smpl_skinning_weights, latent_codes)
        
        # 4. Encode inputs and query NeRF
        # Positional encoding is a standard operation [G]
        gamma_pos = positional_encoding(p_canonical)
        gamma_dir = positional_encoding(ray_direction)
        
        # Concatenate inputs for MLPs [S1, S4]
        input_sigma = gamma_pos + gamma_dir + latent_z
        sigma = nerf_sigma_mlp(input_sigma)
        
        input_color = gamma_pos + gamma_dir + latent_z
        color = nerf_color_mlp(input_color)
        
        # 5. Volume rendering step
        delta = step
        alpha = 1.0 - math.exp(-sigma * delta)
        weight = transmittance * alpha
        
        color_accum[0] += weight * color[0]
        color_accum[1] += weight * color[1]
        color_accum[2] += weight * color[2]
        
        transmittance *= (1.0 - alpha)
        
        if transmittance < 1e-4:
            break
            
        t += delta
        
    return color_accum

def warp_to_canonical(p_world, smpl_vertices, smpl_skinning_weights, latent_codes):
    """
    Warps a world-space point to canonical space and retrieves the associated latent code.
    Uses inverse skinning transformation S and skinning weights w^s [S5].
    """
    # Compute skinning weights w^s for p_world relative to SMPL skeleton [S5]
    # This is a standard skinning computation [G]
    w = compute_skinning_weights(p_world, smpl_skinning_weights)
    
    # Apply inverse skinning transformation S to get canonical position [S5]
    # p_canonical = S(p_world, w) [G]
    p_canonical = apply_inverse_skinning(p_world, w)
    
    # Interpolate latent codes using skinning weights [S1, S4]
    latent_z = [0.0] * 16
    for i in range(len(smpl_vertices)):
        for j in range(16):
            latent_z[j] += w[i] * latent_codes[i][j]
            
    return p_canonical, latent_z

def positional_encoding(x):
    """Standard positional encoding for NeRF [G]."""
    # Placeholder for standard sine/cosine frequency bands [G]
    return x

def compute_skinning_weights(p, smpl_weights):
    """Standard skinning weight computation for a point in space [G]."""
    # Returns normalized weights for the 24 SMPL joints [G]
    return [1.0/24.0] * 24

def apply_inverse_skinning(p, w):
    """Applies inverse skinning transformation S to warp point to canonical space [S5]."""
    # Standard rigid transformation using SMPL pose parameters [G]
    return p
```

## Subtopics

### NECA
A customizable neural avatar framework enabling photorealistic rendering under arbitrary pose, view, and lighting, with fine-grained editing of shape, texture, and shadow [S1]. It learns human representation jointly in a canonical space and a surface-based UV-tangent space to capture both shared structure and high-frequency pose-dependent detail [S1]. It predicts geometry, albedo, and shadow via separate MLPs [S1]. [G: Recommended when fine-grained editing of appearance and lighting is required.]

### Pose Embedded Non-rigid Human Deformation
A deformation field that warps a human body from a current time frame to a common canonical pose to allow NeRF to receive static sampling queries, addressing the limitation of MLPs learning subtle displacements rather than large deformations [S5]. It fits the SMPL model to the current frame, deforms it to a canonical pose using inverse-skinning, and applies a pose-dependent non-rigid deformation field MLP to learn subtle displacements [S5]. The canonical position is calculated as $p' = \mathcal{S}(p, \mathcal{M}, w^s) + \mathbf{MLP}_d (R_d, R_v, F_p)$ [S5]. [G: Recommended when handling large non-rigid deformations is critical.]

### HVTR
A method using the SMPL model to represent deformation states, explicitly unwarping surrounding 3D space into a canonical pose where the NeRF is embedded [S2, unofficial]. It improves recovery of high-fidelity details by using additional 2D texture maps defined on the SMPL surface as additional conditioning to the NeRF MLP [S2, unofficial]. [G: Recommended when high-fidelity texture details are needed.]

### H-NeRF
A technique for temporal 3D reconstructions of humans using a structured implicit body model with signed distance fields, requiring sparse videos from synchronized and calibrated cameras [S2, unofficial]. It results in sharper renderings and more complete geometry for challenging subjects compared to Neural Body [S2, unofficial]. [G: Recommended when sharper geometry and SDF-based representation are preferred.]

### IM Avatar
Extends NeRFace based on skinning fields used to deform the canonical NeRF volume given novel expression and pose parameters [S2, unofficial]. [G: Recommended for facial avatars with expression control.]

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Neural Body enables novel view synthesis from sparse multi-view videos (e.g., four synchronized views) [S2, unofficial]. It competes favorably with rigid NeRF and NeuralVolumes which assume much denser input image sets [S2, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Robust under pose changes for articulated bodies; able to interpolate between frames and poses; works with sparse input; foundational method for neural field rendering of human avatars [S1][S2, unofficial].
*   **Limitations:** Extracting 3D models from voxel density produces artifacts; inaccurate SMPL estimation negatively impacts results; struggles with complex non-rigid deformations on loose clothes [S2, unofficial][S3, S4].
*   **When to use:** When rendering dynamic human avatars from sparse multi-view video is required [S4].
*   **When not to use:** When dense input is available and static scenes are sufficient (use standard NeRF); when high-fidelity 3D mesh extraction without artifacts is required (use H-NeRF or SDF-based methods) [S2, unofficial][S3].

## Background
Neural Body was proposed by Peng et al. in December 2020 [S1] (cited as 2021 in [S4]). It applied NeRF volume rendering to human avatars with moving poses from videos, using a vertex-based deformable human body model (SMPL) [S1]. The use of a baseline SMPL skeleton model with a neural deformation field became a foundational method in the neural field rendering of human avatars [S1]. It inspired a large number of subsequent works such as A-NeRF, Animatable NeRF, DoubleField, and HumanNeRF [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S4] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S5] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
