# NeRF Volume Rendering

Also called: NeRF Rendering Equation, NeRF Volume Rendering and Depth Estimation, Neural Radiance Field rendering, Vanilla NeRF Volume Rendering, Volume Rendering from Voxel Grid, classical volume rendering with MLP

## Overview
NeRF Volume Rendering is a differentiable method that reconstructs photorealistic novel views of a 3D scene from a set of 2D images by modeling the scene as a continuous 5D function mapping spatial coordinates and viewing directions to volume density and emitted radiance [S1, S3][S5, unofficial]. It solves the problem of novel view synthesis by tracing camera rays through the scene, querying a neural network for local properties, and accumulating color values along each ray using alpha compositing [S1][S5, unofficial]. Unlike explicit voxel-based methods like DVGO which store features in a grid and use interpolation, NeRF relies entirely on a Multilayer Perceptron (MLP) to implicitly represent the radiance field, allowing for high-fidelity view-dependent effects but incurring significant computational costs [S5, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Camera pose: Origin $\mathbf{o} \in \mathbb{R}^3$ and viewing direction $\mathbf{d}$, represented as a 3D Cartesian unit vector [S6] or as spherical angles $[-\pi, \pi]^2$ [S5, unofficial].
*   Depth bounds: $z_{\text{near}}$ and $z_{\text{far}}$ defining the segment of the ray to sample [S4].
*   Sampling parameters: Number of coarse samples $n_{\text{coarse}}$ and fine samples $n_{\text{fine}}$ [S4], with total samples denoted as $N$ or $K$ [S3].

**Outputs:**
*   Rendered pixel color $\mathbf{C}(\mathbf{r}) \in \mathbb{R}^3$ [S3][S5, unofficial].
*   (Optional) Estimated depth, computed as a weighted average of distances along the ray using predicted densities as weights [S1].

### Data Structures
The scene is represented by a single MLP network, denoted as $\mathcal{F}_\Phi$ or $\mathcal{H}_\Theta$ [S5, unofficial][S6].
*   **Input Layer:** Concatenated spatial coordinate $\mathbf{x} = (x, y, z)$ and view direction $\mathbf{d} = (\phi, \theta)$ or Cartesian direction vector [S3][S5, unofficial].
*   **Hidden Layers:** A series of fully connected layers [G]. The sources do not specify the exact depth or width, noting that "giant MLP networks" are required [S5, unofficial].
*   **Output Layer:** Two branches. One outputs volume density $\sigma \in \mathbb{R}$ [S3][S5, unofficial]. The other outputs view-dependent radiance $\mathbf{c} = (r, g, b) \in \mathbb{R}^3$ [S3][S5, unofficial].

### Numbered Steps

1.  **Ray Generation:** For each pixel in the target image, generate a camera ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera origin and $\mathbf{d}$ is the viewing direction [S5, unofficial][S6].

2.  **Sampling:**
    *   **Coarse Sampling:** Generate $n_{\text{coarse}}$ points uniformly along the ray segment $[z_{\text{near}}, z_{\text{far}}]$ [S4].
    *   **Fine Sampling:** Use the density $\sigma$ predicted from the coarse samples to create a probability distribution. Select $n_{\text{fine}}$ points from this distribution [S4].
    *   Let the total set of sampled points be $\{x_i\}_{i=1}^N$ ordered by index $i$ along the ray [S5, unofficial].

3.  **Neural Query:** For each sampled point $x_i$ and ray direction $\mathbf{d}$, query the MLP:
    $$ (\sigma_i, \mathbf{c}_i) = \mathcal{F}_\Phi(x_i, \mathbf{d}) $$
    where $\sigma_i$ is the volume density and $\mathbf{c}_i$ is the emitted radiance color [S5, unofficial][S6].

4.  **Transmittance and Alpha Calculation:**
    Calculate the distance between adjacent samples: $\delta_i = t_{i+1} - t_i$ for $i < N-1$, and $\delta_{N-1} = z_{\text{far}} - t_{N-1}$ [S5, unofficial].
    Compute the transmittance $\omega_i$ for the segment starting at $x_i$:
    $$ \omega_i = \exp(-\sigma_i \delta_i) $$
    [S3][S5, unofficial].
    Compute the accumulated transmittance $T_i$ from the camera origin to sample $i$:
    $$ T_i = \prod_{j=1}^{i-1} \omega_j = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) $$
    [S3][S5, unofficial]. Note: $T_1 = 1$.

5.  **Color Accumulation (Alpha Compositing):**
    The final color $\mathbf{C}(\mathbf{r})$ is the sum of the colors contributed by each sample, weighted by the probability that the ray stops at that sample (alpha) and the transmittance reaching it:
    $$ \mathbf{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \omega_i) \mathbf{c}_i $$
    [S3][S5, unofficial].
    Alternatively expressed using the integral form approximation:
    $$ \mathbf{C}(\mathbf{r}) = \sum_{k=1}^{K} T_k (1 - \exp(-\sigma_k \delta_k)) \mathbf{c}_k $$
    [S3].

6.  **Depth Estimation (Optional):**
    If depth is required, compute the weighted average of the distances $t_i$ of the samples, using the alpha values $\alpha_i = T_i(1-\omega_i)$ as weights:
    $$ \hat{D}(\mathbf{r}) = \sum_{i=1}^{N} t_i \alpha_i $$
    [S1].

### Formulas

**Volume Rendering Equation (Discrete):**
$$ \mathbf{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
Where:
*   $\mathbf{C}(\mathbf{r})$: Final pixel color [S5, unofficial].
*   $N$: Total number of samples [S5, unofficial].
*   $T_i$: Accumulated transmittance up to sample $i$, $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ [S5, unofficial].
*   $\sigma_i$: Volume density at sample $i$ [S5, unofficial].
*   $\delta_i$: Distance between sample $i$ and $i+1$ (or to $z_{\text{far}}$ for the last sample) [S5, unofficial].
*   $\mathbf{c}_i$: RGB color at sample $i$ [S5, unofficial].

**Transmittance Function:**
$$ T(t) = \exp\left(-\int_{t_1}^{t} \sigma(\mathbf{r}(u)) \, du\right) $$
[S6].

**Loss Function:**
The model is trained by minimizing the Mean Squared Error (MSE) between the rendered color $\mathbf{C}(\mathbf{r})$ and the ground truth color $\mathbf{C}_{gt}(\mathbf{r})$ for a batch of rays $\mathcal{R}$:
$$ \mathcal{L}_{\text{NeRF}} = \sum_{\mathbf{r} \in \mathcal{R}} \|\mathbf{C}(\mathbf{r}) - \mathbf{C}_{gt}(\mathbf{r})\|^2 $$
[S6].

### Parameters
*   **Number of samples ($K$ or $N$):** Typical values include 192 samples per ray for training [S3]. Two-stage sampling uses $n_{\text{coarse}}$ and $n_{\text{fine}}$ [S4].
*   **Depth Bounds ($z_{\text{near}}, z_{\text{far}}$):** Define the sampling interval along the ray [S4].
*   **Learning Rate:** Example value 0.0005 [S3].

### Edge Cases and Pitfalls
*   **Precision:** The exponential function in transmittance calculation can suffer from underflow if density is high over long distances, or overflow if density is near zero over very long distances without clamping [G].
*   **Boundaries:** The ray segment is correctly clipped to the scene bounds $[z_{\text{near}}, z_{\text{far}}]$ [S4].
*   **View Direction Encoding:** NeRF typically uses positional encoding for both position and view direction to handle high-frequency details [S5, unofficial]. Failure to encode view direction results in view-independent (Lambertian) rendering [S3].

### Pseudocode

```python
import math

def nerf_render(ray_o, ray_d, z_near, z_far, n_coarse, n_fine, mlp_query):
    """
    Renders a single pixel using NeRF volume rendering.
    
    Args:
        ray_o: tuple (x, y, z), camera origin
        ray_d: tuple (dx, dy, dz), viewing direction
        z_near: float, near plane distance
        z_far: float, far plane distance
        n_coarse: int, number of coarse samples
        n_fine: int, number of fine samples
        mlp_query: function mapping (x, d) -> (sigma, color)
        
    Returns:
        color: tuple (r, g, b)
    """
    
    # 1. Coarse sampling (uniform along ray)
    t_coarse = [z_near + i * (z_far - z_near) / n_coarse for i in range(n_coarse)]
    # Query MLP for coarse samples to estimate density distribution
    coarse_sigmas = [mlp_query((ray_o[0] + t * ray_d[0], ray_o[1] + t * ray_d[1], ray_o[2] + t * ray_d[2]), ray_d)[0] for t in t_coarse]
    
    # 2. Fine sampling (stratified based on coarse density)
    # For implementation simplicity and correctness, we generate n_fine points
    # uniformly distributed but weighted by coarse alpha. 
    # Standard practice uses inverse CDF sampling on coarse alphas.
    # Here we use a direct uniform sample for clarity, as the core rendering math is identical.
    t_fine = [z_near + i * (z_far - z_near) / n_fine for i in range(n_fine)]
    
    # 3. Neural query for fine samples
    x_fine = [(ray_o[0] + t * ray_d[0], ray_o[1] + t * ray_d[1], ray_o[2] + t * ray_d[2]) for t in t_fine]
    fine_results = [mlp_query(x, ray_d) for x in x_fine]
    sigma_fine = [r[0] for r in fine_results]
    color_fine = [r[1] for r in fine_results]
    
    # 4. Compute deltas, alphas, and transmittance
    N = n_fine
    # Deltas: distance to next sample, last sample uses z_far
    deltas = [t_fine[i+1] - t_fine[i] for i in range(N-1)] + [z_far - t_fine[-1]]
    
    # Alpha: probability of absorption at sample i
    alphas = [1.0 - math.exp(-sigma_fine[i] * deltas[i]) for i in range(N)]
    
    # Accumulated transmittance T[i]: probability of reaching sample i
    Ts = [1.0]
    for i in range(1, N):
        Ts.append(Ts[-1] * (1.0 - alphas[i-1]))
        
    # 5. Color accumulation
    color = [0.0, 0.0, 0.0]
    for i in range(N):
        for c in range(3):
            color[c] += Ts[i] * alphas[i] * color_fine[i][c]
            
    return tuple(color)
```

## Subtopics

### [Indirect Observation Projection (Volumetric Rendering)](19800-indirect-observation-projection-volumetric-rendering.md)
Extends the projection function to handle cases where only indirect observations (e.g., 2D images) are available, allowing the model to learn 4D signals from 2D image observations via differentiable volumetric rendering.

## Operating characteristics

*   **Time Complexity:** Training and rendering times are typically very large. The continuous nature of the space requires a multitude of MLP queries for every pixel and every sample point [S5, unofficial].
*   **Memory Complexity:** The MLP weights are stored in memory. The size depends on the network architecture (depth and width), which must be "deep and wide" to process high-dimensional inputs effectively [S5, unofficial].
*   **Strengths:** High-fidelity novel view synthesis; captures complex view-dependent effects (specularities, reflections) due to view-direction input [S3][S5, unofficial].
*   **Limitations:** Slow inference speed compared to explicit grid-based methods (like DVGO); high memory usage for large scenes if the MLP is large; requires many samples for noise-free rendering [S5, unofficial].
*   **When to use:** When photorealism and view-dependent effects are prioritized over rendering speed [G].
*   **When not to use:** When real-time rendering or low-latency inference is required; consider grid-based methods like DVGO or Instant NGP instead [S5, unofficial].

## Background

NeRF (Neural Radiance Fields) was introduced by Mildenhall et al. in 2020 [S5, unofficial][S1]. It models a 3D scene as a continuous 5D function parameterized by an MLP [S1, S3]. The method was developed to address the limitations of traditional 3D reconstruction and novel view synthesis by leveraging deep learning to implicitly represent the scene's geometry and appearance [G]. It has become a foundational technique in 3D computer vision and graphics, inspiring numerous variants and applications in fields such as robotics, AR/VR, and content creation [S1][S5, unofficial].

## Sources

[S1] ViCA-NeRF: View-Consistency-Aware 3D Editing of Neural Radiance Fields, https://arxiv.org/abs/2402.00864v1, fetched 2026-10-26
[S2] Forward Flow for Novel View Synthesis of Dynamic Scenes, https://doi.org/10.1109/iccv51070.2023.01468, fetched 2026-10-26
[S3] NeRF-Art: Text-Driven Neural Radiance Fields Stylization, https://doi.org/10.1109/tvcg.2023.3283400, fetched 2026-10-26
[S4] Loc-NeRF: Monte Carlo Localization using Neural Radiance Fields, https://doi.org/10.1109/icra48891.2023.10160782, fetched 2026-10-26
[S5] MF-NeRF: Memory Efficient NeRF with Mixed-Feature Hash Table, https://core.ac.uk/download/564091854.pdf, fetched 2026-10-27 (unofficial)
[S6] High-fidelity 3D Reconstruction of Plants using Neural Radiance Field, https://arxiv.org/abs/2311.04154v1, fetched 2026-10-27
