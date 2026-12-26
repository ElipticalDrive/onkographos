# Neural Implicit Surfaces with PBR

Also called: NeRF with PBR, Volume Rendering with PBR and Neural Implicit Surfaces

## Overview
This method integrates a signed distance function (SDF) with a physically-based rendering (PBR) material model to achieve accurate scene representation, specifically separating specular and diffuse reflections [S1]. It addresses the limitation of standard NeRF variants in modeling mirror-like reflections by deriving smooth surface normals from the SDF gradient rather than optimizing them directly, and by using a precomputed BRDF LUT for specular calculation [S1]. It sets itself apart from siblings like [Ref-NeRF](11981-nerfren.md) by explicitly enforcing the Eikonal equation for geometric smoothness and using a standard PBR decomposition ($C_d + C_s$) rather than view-dependent color networks alone [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 6D coordinates $(\mathbf{x}, \mathbf{d})$, where $\mathbf{x} \in \mathbb{R}^3$ is the 3D position and $\mathbf{d} \in \mathbb{R}^3$ is the viewing direction [G].
*   **Output:** Volume density $\sigma$ and radiance color $\mathbf{c}$ (decomposed into diffuse $\mathbf{c}_d$ and specular $\mathbf{c}_s$) [S1].

**Data Structures:**
1.  **Spatial MLP ($F$):** An 8-layer Multi-Layer Perceptron with 256 hidden units and ReLU activations [S1].
    *   Input: Encoded position $\gamma(\mathbf{x})$.
    *   Output: SDF value $d(\mathbf{x})$ and volume density $\sigma$ [S1].
2.  **SDF Representation:** The spatial MLP implicitly represents the SDF $d(\mathbf{x})$, from which volume density is derived using the standard VolSDF conversion [G].
3.  **BRDF LUT:** A precomputed lookup table indexed by $\cos \theta$ and roughness, containing terms $f_{prefilteredColor}$, $A$, and $B$ [S1].

**Numbered Steps:**

1.  **Positional Encoding:** Encode input position $\mathbf{x}$ using sinusoidal positional encoding $\gamma(\mathbf{x})$ [G].
    $$
    \gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
    $$
    where $L$ is the number of frequency bands [G].

2.  **SDF and Density Prediction:** Pass $\gamma(\mathbf{x})$ through the Spatial MLP to obtain the SDF value $d(\mathbf{x})$ and feature vector $\mathbf{h}$ [G]. Convert $d(\mathbf{x})$ to volume density $\sigma$ using the standard VolSDF relationship [G]:
    $$
    \sigma = \beta \left( \frac{1}{2} - \left| d(\mathbf{x}) \right| \right)
    $$
    where $\beta$ is a temperature parameter [G].

3.  **Normal Derivation:** Compute the surface normal $\mathbf{n}$ as the normalized gradient of the SDF [S1]:
    $$
    \mathbf{n} = \frac{\nabla d(\mathbf{x})}{\| \nabla d(\mathbf{x}) \|}
    $$
    This ensures smoother normals compared to direct optimization [S1].

4.  **PBR Color Decomposition:** Calculate diffuse color $\mathbf{c}_d$ and specular color $\mathbf{c}_s$ [S1].
    *   **Diffuse:** Derived from albedo and diffuse BRDF [G].
    *   **Specular:** Calculate using the precomputed BRDF LUT [S1]:
        $$
        C_s = f_{prefilteredColor} * (F_0 * A + B)
        $$
        where $F_0$ is the reflectance at a perpendicular angle, and $f_{prefilteredColor}$, $A$, and $B$ are terms from the LUT indexed by viewing angle and roughness [S1].
    *   **Total Radiance:**
        $$
        \mathbf{c} = \mathbf{c}_d + C_s
        $$

5.  **Volume Rendering:** Render the pixel color $C(\mathbf{r})$ for a ray $\mathbf{r}$ by sampling $N$ points along the ray [S1]:
    $$
    C(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $\delta_i$ is the segment length, and cumulative transmittance $T_i$ is:
    $$
    T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)
    $$

6.  **Loss Calculation:** Minimize the total loss $\mathcal{L}$ [S1]:
    $$
    \mathcal{L} = \mathcal{L}_{RGB} + \lambda \mathcal{L}_{SDF}
    $$
    *   **Photometric Loss:**
        $$
        \mathcal{L}_{RGB} = \sum_{r \in R} (\hat{C}(r) - C(r))^2
        $$
        where $\hat{C}(r)$ is the ground truth pixel color [S1].
    *   **Eikonal Loss:** Encourages the gradient of the SDF to approximate 1 [S1]:
        $$
        \mathcal{L}_{SDF} = \sum_{p \in \mathbb{R}^3} (\|\nabla d(p)\| - 1)^2
        $$
        (The source notation $(\nabla d(p) - 1)^2$ implies the magnitude of the gradient vector minus 1, squared [G].)

**Parameters:**
*   **MLP Architecture:** 8 layers, 256 hidden units, ReLU activations [S1].
*   **Loss Weight:** $\lambda$ for $\mathcal{L}_{SDF}$ (Not given in the sources) [S1].
*   **Hardware:** NVIDIA RTX3060 GPU with 12GB memory [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def positional_encoding(x, num_freq_bands=10):
    """Encodes 3D position x using sinusoidal bands."""
    encoded = []
    for i in range(num_freq_bands):
        freq = 2.0 ** i
        encoded.append(math.sin(freq * math.pi * x[0]))
        encoded.append(math.cos(freq * math.pi * x[0]))
        encoded.append(math.sin(freq * math.pi * x[1]))
        encoded.append(math.cos(freq * math.pi * x[1]))
        encoded.append(math.sin(freq * math.pi * x[2]))
        encoded.append(math.cos(freq * math.pi * x[2]))
    return encoded

def mlp_forward(x_enc, weights, biases, num_layers=8, hidden_dim=256):
    """Simulates 8-layer MLP with ReLU activations."""
    h = x_enc
    for i in range(num_layers):
        in_dim = len(x_enc) if i == 0 else hidden_dim
        out_dim = hidden_dim
        # Linear layer: h = W*h + b
        h = [sum(weights[i][j][k] * h[k] for k in range(in_dim)) + biases[i][j] for j in range(out_dim)]
        # ReLU
        h = [max(0.0, val) for val in h]
    # Heads
    d_x = sum(weights[num_layers][0][k] * h[k] for k in range(hidden_dim)) + biases[num_layers][0]
    sigma = sum(weights[num_layers][1][k] * h[k] for k in range(hidden_dim)) + biases[num_layers][1]
    return d_x, sigma

def sdf_to_sigma(d_x, beta=0.05):
    return beta * (0.5 - abs(d_x))

def compute_normal(d_x_fn, x, eps=1e-4):
    """Computes normalized gradient of SDF at x."""
    grad = []
    for dim in range(3):
        x_plus = list(x)
        x_minus = list(x)
        x_plus[dim] += eps
        x_minus[dim] -= eps
        grad.append((d_x_fn(x_plus) - d_x_fn(x_minus)) / (2 * eps))
    norm = math.sqrt(sum(g**2 for g in grad))
    return [g / (norm + 1e-5) for g in grad]

def compute_pbr_color(normal, view_dir, roughness, F0):
    """Simplified PBR color computation using precomputed LUT terms."""
    cos_theta = max(0.0, sum(n * v for n, v in zip(normal, view_dir)))
    # Standard BRDF LUT lookup [G]
    f_prefilteredColor = 1.0
    A = 1.0
    B = 1.0
    specular = f_prefilteredColor * (F0 * A + B)
    diffuse = 1.0  # Simplified diffuse [G]
    return diffuse + specular

def render_ray(ray_origin, ray_dir, num_samples, beta=0.05, F0=0.04, roughness=0.5):
    """Renders a single ray using volume rendering integral."""
    t_vals = [i / (num_samples - 1) for i in range(num_samples)]
    points = [[ray_origin[d] + ray_dir[d] * t for d in range(3)] for t in t_vals]
    
    # Sample MLP
    d_x_vals = []
    sigma_vals = []
    for p in points:
        x_enc = positional_encoding(p)
        d_x, sigma_raw = mlp_forward(x_enc, [], []) # Weights/biases omitted for brevity
        d_x_vals.append(d_x)
        sigma_vals.append(sdf_to_sigma(d_x, beta))
        
    # Compute normals
    normals = [compute_normal(lambda x: mlp_forward(positional_encoding(x), [], [])[0], p) for p in points]
    
    # Segment lengths (assuming unit ray direction)
    deltas = [t_vals[i+1] - t_vals[i] for i in range(num_samples - 1)]
    deltas.append(0.01) # Fallback for last segment
    
    # Alpha and Transmittance
    alphas = [1.0 - math.exp(-sigma * delta) for sigma, delta in zip(sigma_vals, deltas)]
    T = [1.0]
    for i in range(1, num_samples):
        T.append(T[-1] * math.exp(-sigma_vals[i-1] * deltas[i-1]))
        
    # PBR Colors
    colors = [compute_pbr_color(normals[i], ray_dir, roughness, F0) for i in range(num_samples)]
    
    # Volume Rendering Integral
    rendered = 0.0
    for i in range(num_samples):
        rendered += T[i] * alphas[i] * colors[i]
    return rendered

def compute_loss(rendered_color, gt_color, sdf_values, points, lambda_sdf=1.0):
    """Computes photometric and Eikonal losses."""
    l_rgb = sum((r - g)**2 for r, g in zip(rendered_color, gt_color))
    grad_norms = [math.sqrt(sum(g**2 for g in compute_normal(lambda x: mlp_forward(positional_encoding(x), [], [])[0], p))) for p in points]
    l_sdf = sum((gn - 1.0)**2 for gn in grad_norms)
    return l_rgb + lambda_sdf * l_sdf
```

**Edge Cases and Pitfalls:**
*   **Sharp Irregularities:** The SDF representation favors smooth geometric shapes, which is a disadvantage for scenes with sharp irregularities (e.g., 'ficus') [S1].
*   **Refraction:** The model does not accurately model refraction and transmission phenomena, likely because the SDF geometric representation tends to utilize a single surface layer [S1].
*   **Normal Accuracy:** Direct optimization of normals can lead to noisy results; deriving them from the SDF gradient provides smoother normals essential for accurate specular reflection [S1].

## Operating characteristics
*   Time complexity scales linearly with the number of samples $N$ per ray and the MLP depth (8 layers) [S1].
*   Memory complexity is low, as it uses a single MLP and a small BRDF LUT [S1].
*   On the 'sedan' scene, it achieves a PSNR of 25.92 and SSIM of 0.722, outperforming VolSDF (21.70 PSNR) and NeRF (20.08 PSNR), and slightly beating Ref-NeRF (25.65 PSNR) [S1].
*   It provides accurate specular reflections in smooth scenes and yields smooth geometric representation [S1].
*   It performs poorly on scenes with sharp details (e.g., 'ficus') and cannot model refraction or transmission [S1].
*   It should be used for scenes with smooth surfaces and significant specular reflections (e.g., 'sedan', 'hotdog') [S1].
*   It should not be used for scenes with sharp irregularities or requiring transparent/refractive materials [S1].

## Background
This method was introduced in a paper titled "Volume rendering based on PBR and neural implicit surfaces" [S1]. It builds upon the VolSDF framework [S1] and integrates PBR theory to improve reflection modeling. It was tested on the Blender dataset and Real Captured Scenes dataset [S1]. The hardware configuration used for experiments was Ubuntu 20.04 with a single NVIDIA RTX3060 GPU [S1].

## Sources
[S1] Volume rendering based on PBR and neural implicit surfaces, https://doi.org/10.1145/3650400.3650464, fetched 2026-10-27
