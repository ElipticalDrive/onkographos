# Unified Neural Implicit Surface and Radiance Field Rendering

Also called: UNISURF rendering, Unified volume/surface rendering

## Overview
UNISURF is a framework for accurate 3D surface reconstruction from multi-view RGB images that unifies volumetric radiance field rendering with implicit surface rendering [S1]. It solves the problem of geometry ambiguity in single-object reconstruction by replacing the continuous volume density $\sigma$ with a discrete occupancy field $o_\theta$, allowing the model to render both through the volume (for coarse structure) and directly on the surface (for geometric precision) [S1]. Unlike NeRF, which requires hierarchical two-stage sampling, UNISURF eliminates this need by using the occupancy field for root-finding and a decaying sampling interval [S1]. Unlike IDR, which requires strong per-pixel object masks, UNISURF operates without mask supervision [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ RGB images with known camera intrinsics and extrinsics [S1].
*   **Outputs:** A rendered RGB image $\hat{C}(\mathbf{r})$ for a given ray $\mathbf{r}$, and implicitly, a 3D mesh extracted via Multiresolution IsoSurface Extraction (MISE) [S1].

**Data Structures:**
1.  **Occupancy Network ($o_\theta$):** An 8-layer MLP with Softplus activation and hidden dimension 256 [S1]. It maps 3D coordinates $\mathbf{x}$ to a scalar occupancy value $o \in [0, 1]$ [S1]. The decision boundary $o_\theta(\mathbf{x}) = 0.5$ defines the surface [S1].
2.  **Color Network ($c_\theta$):** A 4-layer ReLU MLP [S1]. It maps surface points $\mathbf{x}_s$, surface normals $\mathbf{n}_s$, geometry features $\mathbf{h}_s$, and viewing direction $\mathbf{d}$ to an RGB color vector [S1].
3.  **Fourier Feature Encoders:** For 3D location $\mathbf{x}$: $k=6$ octaves [S1]. For viewing direction $\mathbf{d}$: $k=4$ octaves [S1].
4.  **Geometry Features ($\mathbf{h}$):** Intermediate feature vectors extracted from the occupancy network layers, used to condition the color network [S1].

**Parameters:**
*   Sampling points in interval: $N=64$ [S1].
*   Free space samples: 32 points between camera and interval lower bound [S1].
*   Root-finding samples: 256 uniform points along ray [S1].
*   Secant method steps: 8 [S1].
*   Decay rate: $\beta = 1.5 \times 10^{-5}$ [S1].
*   Max interval width: $\Delta_{\max} = 1.0$ [S1].
*   Min interval width: $\Delta_{\min} = 0.05$ [S1].
*   Learning rate: $10^{-4}$ (Adam optimizer) [S1].
*   Batch size: $M=1024$ pixels per iteration [S1].
*   Total iterations: 450,000 [S1].

**Algorithm Steps:**

1.  **Network Initialization:** Initialize the occupancy network such that the decision boundary is a sphere [S1].
2.  **Ray Casting:** For each pixel in the batch, define ray $\mathbf{r} = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the camera center and $\mathbf{d}$ is the normalized viewing direction [S1].
3.  **Surface Intersection (Root-Finding):** Sample 256 uniformly spaced points along the ray [S1]. Evaluate $o_\theta$ at these points [S1]. Apply the secant method for 8 steps to find the surface intersection depth $t_s$ where $o_\theta(\mathbf{x}_s) \approx 0.5$ [S1]. The intersection point is $\mathbf{x}_s = \mathbf{o} + t_s\mathbf{d}$ [S1]. If no intersection is found, treat the ray as background or use stratified sampling on the entire ray [S1].
4.  **Surface Property Computation:** Compute surface normal $\mathbf{n}_s$ using double backpropagation through $o_\theta$:
    $$ \mathbf{n}(\mathbf{x}_s) = \frac{\nabla_{\mathbf{x}_s} o_\theta(\mathbf{x}_s)}{\|\nabla_{\mathbf{x}_s} o_\theta(\mathbf{x}_s)\|_2} $$
    [S1]. Extract geometry features $\mathbf{h}_s$ from the occupancy network at $\mathbf{x}_s$ [S1].
5.  **Volume Rendering Sampling:** Determine current sampling interval width $\Delta_k$ based on iteration $k$ [S1]. Generate $N=64$ sample depths $t_i$ using stratified sampling within the interval $[t_s - \Delta_k, t_s + \Delta_k]$:
    $$ t_i \sim \mathcal{U} \left[ t_s + \left( \frac{2i - 2}{N} - 1 \right) \Delta_k, t_s + \left( \frac{2i}{N} - 1 \right) \Delta_k \right] $$
    for $i=1 \dots N$ [S1]. Sample 32 additional points randomly in the free space between the camera and $t_s - \Delta_k$ [S1]. Compute 3D positions $\mathbf{x}_i = \mathbf{o} + t_i\mathbf{d}$ for all samples [S1].
6.  **Rendering:** Evaluate occupancy $o_\theta(\mathbf{x}_i)$ and color $c_\theta(\mathbf{x}_i, \mathbf{n}_i, \mathbf{h}_i, \mathbf{d})$ for all volume samples [S1]. Note: $\mathbf{n}_i$ and $\mathbf{h}_i$ are computed at each $\mathbf{x}_i$ similarly to step 4 [S1]. Compute transmittance $T_i = \prod_{j < i} (1 - o_\theta(\mathbf{x}_j))$ [S1]. Compute volume rendered color:
    $$ \hat{C}_v(\mathbf{r}) = \sum_{i=1}^N o_\theta(\mathbf{x}_i) T_i c_\theta(\mathbf{x}_i, \mathbf{n}_i, \mathbf{h}_i, \mathbf{d}) $$
    [S1]. Alternatively, for surface rendering (inference only), use:
    $$ \hat{C}_s(\mathbf{r}) = c_\theta(\mathbf{x}_s, \mathbf{n}_s, \mathbf{h}_s, \mathbf{d}) $$
    [S1].
7.  **Loss Computation:** Reconstruction Loss ($\mathcal{L}_{rec}$): $\ell_1$ distance between rendered color $\hat{C}_v(\mathbf{r})$ and observed color $C(\mathbf{r})$ [S1]. Regularization Loss ($\mathcal{L}_{reg}$): Encourage normal consistency by comparing $\mathbf{n}(\mathbf{x}_s)$ with $\mathbf{n}(\mathbf{x}_s + \boldsymbol{\epsilon})$, where $\boldsymbol{\epsilon}$ is a small random uniform 3D perturbation [S1]. Total Loss: $\mathcal{L} = \mathcal{L}_{rec} + \lambda \mathcal{L}_{reg}$ [S1].
8.  **Optimization:** Update network parameters using Adam optimizer [S1].

**Decay Schedule:**
The sampling interval width $\Delta$ decreases monotonically during training to bootstrap coarse geometry and refine surface details:
$$ \Delta_k = \max(\Delta_{\max} \exp(-k\beta), \Delta_{\min}) $$
where $k$ is the iteration number [S1]. Decay steps occur after 200k and 400k iterations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def fourier_encode(p, octaves):
    """Standard positional encoding for 3D points or directions."""
    encoded = []
    for i in range(octaves):
        freq = 2.0 ** i * math.pi
        for dim in p:
            encoded.append(math.sin(freq * dim))
            encoded.append(math.cos(freq * dim))
    return encoded

class MLP:
    def __init__(self, layers, activation):
        self.layers = layers
        self.activation = activation
        self.weights = []
        self.biases = []
        for i in range(len(layers) - 1):
            w = [[random.gauss(0, 0.1) for _ in range(layers[i+1])] for _ in range(layers[i])]
            b = [0.0] * layers[i+1]
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x):
        h = x
        features = None
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = [sum(h[j] * w[j][k] for j in range(len(h))) + b[k] for k in range(len(b))]
            if i < len(self.weights) - 1:
                h = [self.activation(zk) for zk in z]
                features = h[:]
            else:
                h = z
        return h[0], features

def softplus(x):
    return math.log(1 + math.exp(min(x, 20)))

def relu(x):
    return max(0.0, x)

def secant_method(f, x0, x1, steps=8):
    """Find root of f(x) = 0 using secant method."""
    for _ in range(steps):
        if abs(x1 - x0) < 1e-6:
            break
        y0, y1 = f(x0), f(x1)
        if abs(y1 - y0) < 1e-6:
            break
        x_new = x1 - y1 * (x1 - x0) / (y1 - y0)
        x0, x1 = x1, x_new
    return x1

def compute_normal_and_features(occ_net, x):
    """Compute normal via finite differences [G] and extract features."""
    eps = 1e-4
    o, h = occ_net(fourier_encode(x, 6))
    grad = []
    for i in range(3):
        x_plus = x[:]
        x_plus[i] += eps
        o_plus, _ = occ_net(fourier_encode(x_plus, 6))
        grad.append((o_plus - o) / eps)
    norm = math.sqrt(sum(g*g for g in grad))
    normal = [g / (norm + 1e-8) for g in grad]
    return normal, h

def render_ray(ray_o, ray_d, occ_net, col_net, iteration, N=64, N_free=32, beta=1.5e-5, delta_max=1.0, delta_min=0.05):
    # 1. Root finding
    t_uniform = [i * 10.0 / 255.0 for i in range(256)]
    t0, t1 = 0.0, 10.0
    for i in range(255):
        o0, _ = occ_net(fourier_encode([ray_o[j] + t0 * ray_d[j] for j in range(3)], 6))
        o1, _ = occ_net(fourier_encode([ray_o[j] + t1 * ray_d[j] for j in range(3)], 6))
        if (o0 - 0.5) * (o1 - 0.5) < 0:
            break
        t0, t1 = t1, t1 + 10.0/255.0
    t_s = secant_method(lambda t: occ_net(fourier_encode([ray_o[j] + t * ray_d[j] for j in range(3)], 6))[0] - 0.5, t0, t1, 8)

    # 2. Surface properties
    x_s = [ray_o[j] + t_s * ray_d[j] for j in range(3)]
    n_s, h_s = compute_normal_and_features(occ_net, x_s)

    # 3. Volume sampling
    delta_k = max(delta_max * math.exp(-iteration * beta), delta_min)
    t_samples = []
    for i in range(1, N + 1):
        low = t_s + ((2*i - 2)/N - 1) * delta_k
        high = t_s + ((2*i)/N - 1) * delta_k
        t_samples.append(random.uniform(low, high))
    t_free = [random.uniform(0, t_s - delta_k) for _ in range(N_free)]
    t_all = t_free + t_samples

    # 4. Evaluate & Render
    alpha_vals = []
    color_vals = []
    for t in t_all:
        x = [ray_o[j] + t * ray_d[j] for j in range(3)]
        o, h = occ_net(fourier_encode(x, 6))
        n, _ = compute_normal_and_features(occ_net, x)
        d_enc = fourier_encode(ray_d, 4)
        c, _ = col_net(fourier_encode(x, 6) + n + h + d_enc)
        alpha_vals.append(o)
        color_vals.append(c)

    # Transmittance accumulation
    T = 1.0
    rendered_color = [0.0, 0.0, 0.0]
    for i in range(len(alpha_vals)):
        rendered_color = [rendered_color[j] + alpha_vals[i] * T * color_vals[i][j] for j in range(3)]
        T *= (1.0 - alpha_vals[i])
    return rendered_color
```

## Subtopics

### Neural Surface Field
A resolution-independent representation for modeling 3D surfaces, formulated as an implicit function $f_s$ mapping 3D points $\mathbf{x}$ to a surface field value $s \in [0, 1]$ [S3]. Unlike UNISURF which unifies volume and surface rendering, Neural Surface Fields (e.g., in PIFu) often isolate geometry and texture, predicting RGB color $c$ only on points $\mathbf{x}_c$ where $f_s(\mathbf{x}_c) = 0.5$ [S3]. This separation can hinder geometry optimization under texture supervision because the learning spaces for geometry and texture are discontinuous [S3].

## Operating characteristics
*   **Time Complexity:** Surface rendering is twice as fast as volume rendering because it avoids the integration step over multiple samples [S1]. Volume rendering requires evaluating the network at $N$ points per ray [S1].
*   **Memory Complexity:** Depends on the number of samples $N$ and the batch size [S1]. The occupancy network is an 8-layer MLP with 256 hidden units, and the color network is a 4-layer MLP [S1].
*   **Performance:** On the DTU MVS dataset, UNISURF achieves results competitive with state-of-the-art implicit neural reconstruction methods like IDR, which uses strong mask supervision [S1]. It outperforms baseline NeRF models using density thresholds [S2].
*   **Strengths:** Does not require per-pixel object masks; combines coarse structure learning (volume) with precise surface refinement (surface); eliminates hierarchical two-stage sampling required by NeRF [S1].
*   **Limitations:** Requires careful tuning of the decay schedule for the sampling interval; initialization as a sphere is critical [S1].
*   **When to use:** Multi-view 3D reconstruction of solid objects from RGB images without masks [S1].
*   **When not to use:** Scenes with transparent objects or complex lighting where continuous density is necessary for accurate appearance modeling, as the method assumes solid surfaces for primary geometry [S1].

## Background
UNISURF was introduced in 2021 by Yariv et al. [S1]. It builds on the principles of implicit neural representations for surfaces (like [38, 61]) and neural radiance fields (NeRF [34]) [S1]. The method was developed to address the limitations of surface rendering methods (which require masks and local gradients) and volume rendering methods (which lack geometric precision and require hierarchical sampling) [S1]. It has been used in autonomous driving modules for 3D understanding [S2] and serves as a foundation for later works like Neural Surface Field (NeuS) and DoubleField [S3].

## Sources
[S1] UNISURF: Unifying Neural Implicit Surfaces and Radiance Fields for Multi-View Reconstruction, https://doi.org/10.1109/iccv48922.2021.00554, fetched 2026-10-26
[S2] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S3] DoubleField: Bridging the Neural Surface and Radiance Fields for High-fidelity Human Reconstruction and Rendering, https://doi.org/10.1109/cvpr52688.2022.01541, fetched 2026-10-29
