# ERF Optimization with SVO Priors

Also called: ERF, Explicit Radiance Field Optimization, Hierarchical Optimization for Explicit Radiance Field Reconstruction, SVO Reconstruction

## Overview
ERF is an algorithm that reconstructs a scene from scratch using an Explicit Sparse Voxel Octree (SVO) containing opacity and spherical harmonic (SH) radiance fields, optimized via inverse differentiable rendering and adaptive tree subdivision [S1, unofficial]. It differs from implicit methods like NeRF by using a hierarchical grid structure that allows for explicit free-space exploitation and multi-resolution detail, and from other explicit methods by employing specific SVO priors and a tanh-based opacity constraint to stabilize optimization near boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view images, their sensor poses and calibrations, and a coarse, conservative Axis-Aligned Bounding Box (AABB) for the scene [S1, unofficial].
*   **Outputs:** A scene model containing an SVO (opacity and SLF fields) within the AABB and an environment map $L_\infty$ for distant regions [S1, unofficial].

**Data Structures:**
*   **SVO Node:** Contains 1 floating-point opacity parameter and multiple RGB SH coefficients ($c_{l,m}$) [S1, unofficial]. Inner nodes store these parameters to support Level-of-Detail (LoD) approximations [S1, unofficial].
*   **Opacity Field ($\sigma$):** A continuous scalar volumetric field $\sigma: \mathbb{R}^3 \mapsto [0, 1]$ stored per tree node, representing surface coverage/absorption probability [S1, unofficial].
*   **Surface Light Field (SLF):** A volumetric vector field storing outgoing radiance, represented by SH coefficients [S1, unofficial].
*   **Loss Cache ($C$):** Tracks loss values for all input pixels to drive importance sampling [S1, unofficial].

**Numbered Steps:**
1.  Initialize the SVO as a coarse dense grid within the scene AABB with random opacity and radiance fields [S1, unofficial].
2.  Initialize the environment map $L_\infty$ with random radiance [S1, unofficial].
3.  Initialize a loss cache $C$ with high loss for all input pixels [S1, unofficial].
4.  Loop $n$ from 0 to $N$: Select a batch of pixels $\{\mathbf{p}_i\}$ using importance sampling based on the loss cache $C$ [S1, unofficial].
5.  Cast rays $\{\mathbf{r}_i(t)\}$ for each selected pixel from the sensor center $\mathbf{x}_{c,i}$ in direction $\mathbf{d}_i$ [S1, unofficial].
6.  Perform stratified sampling to determine ray depths $\{t_{i,j}\}$ within the SVO [S1, unofficial].
7.  Randomly select a subset of depths $\{t_{i,k}\}$ uniformly from the stratified samples [S1, unofficial].
8.  Query the SVO for opacity values $\{o(t_{i,k})\}$ at the selected depths [S1, unofficial].
9.  Randomly select a subset of depths $\{t_{i,l}\}$ and corresponding opacities $\{o(t_{i,l})\}$ from the previous subset [S1, unofficial].
10. Query the SVO for the Surface Light Field (SLF) values $\{L_o(t_{i,l}, -\mathbf{d}_i)\}$ at the selected depths [S1, unofficial].
11. Blend the opacity and SLF samples along the ray to estimate pixel radiance $\{L_p(\mathbf{p}_i)\}$ and pixel opacity $\{o_p(\mathbf{p}_i)\}$ [S1, unofficial].
12. Blend the estimated pixel radiance with the environment map radiance $L_\infty$ weighted by pixel opacity [S1, unofficial].
13. Map the estimated radiance to pixel intensities $\{I_p(\mathbf{p}_i)\}$ using the sensor response curve [S1, unofficial].
14. Compute the photo loss $\{l_p(\mathbf{p}_i)\}$ between estimated intensities and ground truth $I_p^{\text{gt}}$ [S1, unofficial].
15. Update the loss cache $C$ with the new losses [S1, unofficial].
16. After the optimization loop, merge leaves in the SVO to compact free space [S1, unofficial].
17. If `subdivideLeaves` returns true based on pixel footprints $\sigma(p_i)$, reset the optimizer and restart the optimization loop [S1, unofficial].

**Formulas:**
*   **Opacity Constraint:** Maps unconstrained raw opacity $\widehat{\sigma}(x)$ to $[0, 1]$ using a tanh variant to prevent optimizer oscillation near borders [S1, unofficial]:
    $$f(x) = 0.5 \cdot (\tanh(4x - 2) + 1)$$
*   **Surface Normal Inference:** Derived from the gradient of the raw opacity field [S1, unofficial]:
    $$\mathbf{n}(\mathbf{x}) = -\frac{\nabla \widehat{\sigma}(\mathbf{x})}{\|\nabla \widehat{\sigma}(\mathbf{x})\|_2}$$
*   **SLF Evaluation:** Uses Spherical Harmonics where $c_{l,m}(\mathbf{x})$ are interpolated SH coefficients and $Y_{l,m}$ are basis functions [S1, unofficial]:
    $$\widehat{L}_0(\mathbf{x}, \mathbf{v}) = \sum_{l=0}^{l=b} \sum_{m=-l}^{m=l} c_{l,m}(\mathbf{x}) \cdot Y_{l,m}(\mathbf{v})$$
*   **Total Loss:** Combines pixel photo consistency loss $l_p$ and SVO priors ($l_{3D}, l_{\text{LoD}}, l_0$) [S1, unofficial]:
    $$l_{\Theta}(\{\mathbf{p}_i\}, \{n_j\}) = \frac{1}{|\{\mathbf{p}_i\}|} \sum_i [l_p(\mathbf{p}_i)] + \frac{1}{|\{n_j\}|} \cdot [l_{3D}(\{n_j\}) + l_{\text{LoD}}(\{n_j\}) + l_0(\{n_j\})]$$

**Parameters:**
*   **Batch Size:** 4096 pixels and 4096 SVO nodes [S1, unofficial].
*   **SVO Priors:** $l_{3D}$ (local smoothness in 3D space), $l_{\text{LoD}}$ (local smoothness along LoD dimension), and $l_0$ (zero opacity/radiance for sparse models) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Optimizer Oscillation:** Using ReLU or Softplus for opacity can cause failure or oscillation near zero gradients or borders [S1, unofficial]. The tanh variant is chosen because it is mostly linear but smoothly approaches borders [S1, unofficial].
*   **Physically Implausible Geometry:** Optimizing only photo consistency can lead to solutions with low error but implausible geometry (e.g., untextured surfaces) [S1, unofficial]. SVO priors prevent this and stop parameters from deranging if gradients are missing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Helper definitions
def create_dense_grid(AABB):
    return SVO  # Creates full shallow octree in AABB, initializes opacity/SLF with random values

def random_env_map_radiance():
    return L_inf  # Initializes environment map with random radiance

def high_loss_for_all_input_pixels():
    return C  # Initializes loss cache with high loss for all pixels

def importance_sample(C):
    return pixels  # Selects batch of pixels weighted by loss cache C

def cast_rays(pixels):
    return rays  # Casts rays from sensor centers x_c,i in directions d_i

def stratified_sampling(SVO, rays):
    return depths_stratified  # Determines ray depths {t_i,j} within SVO cells

def select_randomly(depths, opacities=None):
    if opacities is None:
        return depths_subset  # Uniformly samples subset {t_i,k}
    return depths_subset, opacities_subset  # Selects subset {t_i,l} and {o(t_i,l)}

def get_opacity(SVO, depths):
    return opacities  # Queries SVO for opacity values {o(t)}

def get_slf(SVO, rays, depths):
    return slf_values  # Queries SVO for SLF values {L_o(t, -d)}

def blend(opacities, slf_values):
    return pixel_radiance, pixel_opacity  # Blends along ray to estimate {L_p}, {o_p}

def sensor_response(radiance):
    return pixel_intensities  # Maps radiance to intensities {I_p}

def photo_loss(intensities, ground_truth):
    return losses  # Computes squared pixel photo consistency loss {l_p}

def update_loss_cache(C, losses):
    return C  # Updates cache C with new losses

def gradients(losses):
    return grad  # Computes gradients of total loss including SVO priors

def make_step(SVO, L_inf, grad):
    return SVO, L_inf  # SGD step on SVO and L_inf

def merge_leaves(SVO):
    pass  # Merges leaves to compact free space

def subdivide_leaves(SVO, footprints):
    return True  # Checks if leaves should subdivide based on pixel footprints sigma(p_i)

def reset_optimizer():
    pass  # Resets optimizer due to new unknowns

def restart_optimization_loop():
    pass  # Restarts optimization loop

# Initialization
SVO = create_dense_grid(AABB)
L_inf = random_env_map_radiance()
C = high_loss_for_all_input_pixels()
N = 100  # Not given in the sources

# Optimization Loop
for n in range(N):
    pixels = importance_sample(C)
    rays = cast_rays(pixels)
    depths_stratified = stratified_sampling(SVO, rays)
    depths_subset_1 = select_randomly(depths_stratified)
    opacities = get_opacity(SVO, depths_subset_1)
    depths_subset_2, opacities_subset = select_randomly(depths_subset_1, opacities)
    slf_values = get_slf(SVO, rays, depths_subset_2)
    pixel_radiance, pixel_opacity = blend(opacities_subset, slf_values)
    pixel_radiance = blend(pixel_radiance, pixel_opacity, L_inf(-rays.direction))
    pixel_intensities = sensor_response(pixel_radiance)
    losses = photo_loss(pixel_intensities, ground_truth_intensities)
    C = update_loss_cache(C, losses)
    SVO, L_inf = make_step(SVO, L_inf, gradients(losses))

# Post-optimization
merge_leaves(SVO)

# Adaptive Subdivision
if subdivide_leaves(SVO, pixel_footprints):
    reset_optimizer()
    restart_optimization_loop()
```

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Scaling:** Not given in the sources [S1, unofficial].
*   **Strengths:** Explicit representation allows for free-space exploitation and multi-resolution detail; tanh constraint stabilizes optimization; SVO priors prevent convergence to implausible local minima [S1, unofficial].
*   **Limitations:** Requires careful initialization and adaptive subdivision logic; SVO priors add computational overhead [S1, unofficial].

## Background
*   **Origin:** The method was introduced in "ERF: Explicit Radiance Field Reconstruction From Scratch" [S1, unofficial].
*   **History and Development:** The work builds on previous research in explicit scene representations and differentiable rendering, aiming to combine the benefits of sparse voxel structures with the flexibility of radiance fields [S1, unofficial].
*   **Usage:** Used for 3D scene reconstruction from multi-view images [S1, unofficial].

## Sources
[S1] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
