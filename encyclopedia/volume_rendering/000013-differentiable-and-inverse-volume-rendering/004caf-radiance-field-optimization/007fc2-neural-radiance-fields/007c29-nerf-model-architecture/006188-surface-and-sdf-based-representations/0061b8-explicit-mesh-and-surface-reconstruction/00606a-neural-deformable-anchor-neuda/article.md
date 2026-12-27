# Neural Deformable Anchor (NeuDA)


## Overview
NeuDA is a neural implicit representation for high-fidelity surface reconstruction that replaces learnable feature vectors at voxel vertices with optimized 3D positions (anchors) to adaptively encode local geometry [S1]. It solves the limitation of standard voxel grids where uniformly distributed features fail to capture small structures with complicated topologies, by allowing anchors to move from corners to the vicinity of abrupt geometry-changing areas [S1]. Unlike Instant-NGP which uses multi-resolution hash encoding and may suffer from hash collision, NeuDA uses hierarchical voxel grids with deformable anchors [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera parameters (origin $o$, direction $d$), hierarchical voxel grid structure $G$ [S1].
*   **Output:** Rendered color $\hat{C}$ for each pixel [S1].

**Data Structures:**
*   **Hierarchical Anchor Grid ($G$):** A set of levels [S1]. At each level, the grid consists of vertices [S1]. Unlike standard grids storing fixed embeddings, each vertex $v$ stores a deformable anchor defined by a base position $p_v$ and an offset $\Delta p_v$ [S1].
*   **Anchor Set ($\psi(G)$):** $\psi(G) = \{ p_v, \Delta p_v \mid v \in G \}$ [S1].
*   **SDF Network ($F$):** A 4-layer Multi-Layer Perceptron (MLP) [S1]. Input: 3D point $x$. Output: Signed Distance Function value $f(x; \theta) \in \mathbb{R}$ and geometric feature $z(x; \theta) \in \mathbb{R}^{256}$ [S1].
*   **Color Network ($M$):** A 4-layer MLP [S1]. Input: View direction $d$, surface normal $n$, and geometric feature $\hat{z} = z(x; \theta)$. Output: Color $c \in \mathbb{R}^3$ [S1].

**Parameters:**
*   **Grid Size ($N$):** The resolution of the voxel grid at a specific level [S1].
*   **Trainable Sharpness ($s$):** A scalar parameter controlling the sigmoid approximation of the SDF zero-level set. As optimization converges, $1/s \to 0$ [S1].
*   **Frequency Bands:** Hierarchical Positional Encoding (HPE) applies higher frequency bands to finer grid levels [S1].

**Step-by-Step Method:**

1.  **Ray Sampling:** The rendered color is accumulated along the ray with $N$ discrete sampled points [S1].
2.  **Anchor Interpolation (Feature Extraction):**
    For a sample point $p \in \mathbb{R}^3$:
    a. Normalize $p$ to the grid's scale to get $x$ [S1].
    b. Identify the voxel $V$ containing $x$: $V = \{ v \mid \lfloor x \cdot N \rfloor \le v < \lceil x \cdot N \rceil \}$ [S1]. The anchors are stored at the eight vertices of this voxel [S1].
    c. Compute the input feature $\phi(p, \psi(G))$ by interpolating the frequency-encoded positions of the 8 adjacent anchors:
       $$ \phi(p, \psi(G)) = \sum_{v \in V} w(p_v) \cdot \gamma(p_v + \Delta p_v) $$
       where $\gamma$ is the frequency encoding function and $w(p_v)$ is the interpolation weight [S1].
    d. The weight $w(p_n)$ is calculated using cosine similarity between the sample point $p$ and the anchor position $p_n$:
       $$ \hat{w}(p_n) = \frac{p \cdot p_n}{\| p \| \| p_n \|} $$
       $$ w(p_n) = \frac{\hat{w}(p_n)}{\sum_n \hat{w}(p_n)} $$
       [S1].
    e. The frequency encoding $\gamma(p_l)$ for a coordinate $p_l$ at level $l$ is:
       $$ \gamma(p_l) = (\sin(2^l \pi p_l), \cos(2^l \pi p_l)) $$
       The frequency encoding function is applied to each of the three coordinate values of the deformed anchor position $p_v + \Delta p_v$ individually, yielding a 6-dimensional embedding per grid level [S1].
3.  **SDF and Feature Prediction:**
    The interpolated feature $\phi$ is fed into the SDF network $F$ [S1].
    *   Output: $f(x; \theta)$ (SDF value) and $z(x; \theta)$ (geometric feature) [S1].
4.  **Opacity Calculation:**
    Compute discrete opacity $\alpha_i$ for sample point $t_i$ based on the SDF values at $t_i$ and $t_{i+1}$:
    $$ \alpha_i = \max \left( \frac{\Phi_s(f(p(t_i))) - \Phi_s(f(p(t_{i+1})))}{\Phi_s(f(p(t_i)))}, 0 \right) $$
    where $\Phi_s(x) = (1 + e^{-sx})^{-1}$ [S1].
5.  **Color Prediction:**
    Compute the surface normal $n$ from the gradient of the SDF $\nabla f$ [G].
    Feed view direction $d$, normal $n$, and geometric feature $\hat{z} = z(x; \theta)$ into the color network $M$ [S1].
    Output: Color $c_i$ [S1].
6.  **Volume Rendering:**
    Accumulate color along the ray:
    $$ \hat{C} = \sum_{i=1}^{N} T_i \alpha_i c_i $$
    $$ T_i = \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    where $T_i$ is the accumulated transmittance [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def frequency_encoding(coord, level):
    """Applies hierarchical positional encoding to a single coordinate value."""
    freq = 2**level * math.pi
    return (math.sin(freq * coord), math.cos(freq * coord))

def cosine_weight(p_sample, p_anchor):
    """Computes normalized cosine similarity weight between sample point and anchor."""
    dot_product = sum(a * b for a, b in zip(p_sample, p_anchor))
    norm_p = math.sqrt(sum(a**2 for a in p_sample))
    norm_a = math.sqrt(sum(a**2 for a in p_anchor))
    if norm_p == 0 or norm_a == 0:
        return 0.0
    raw_weight = dot_product / (norm_p * norm_a)
    return raw_weight

def sigmoid_sdf(sdf_val, s_param):
    """Computes the soft SDF approximation Phi_s(x)."""
    return 1.0 / (1.0 + math.exp(-s_param * sdf_val))

def compute_normal(sdf_fn, p, eps=1e-4):
    """Computes surface normal via central finite differences [G]."""
    grad = [0.0, 0.0, 0.0]
    for axis in range(3):
        p_plus = p.copy()
        p_minus = p.copy()
        p_plus[axis] += eps
        p_minus[axis] -= eps
        grad[axis] = (sdf_fn(p_plus) - sdf_fn(p_minus)) / (2 * eps)
    norm = math.sqrt(sum(g**2 for g in grad))
    if norm == 0:
        return [0.0, 0.0, 1.0]
    return [g / norm for g in grad]

def interpolate_anchors(p_sample, grid_scale, N, level, voxel_vertices):
    """Interpolates features from 8 nearest anchors in a specific grid level."""
    x = [p / grid_scale for p in p_sample]
    v_min = [math.floor(v * N) for v in x]
    v_max = [math.ceil(v * N) for v in x]
    
    total_weight = 0.0
    weighted_feature = [0.0] * 6
    
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = dx * 4 + dy * 2 + dz
                pos_v, offset_v = voxel_vertices[idx]
                p_v = [pos_v[j] + offset_v[j] for j in range(3)]
                
                w = cosine_weight(p_sample, pos_v)
                total_weight += w
                
                enc = []
                for coord in p_v:
                    enc.extend(frequency_encoding(coord, level))
                    
                for k in range(6):
                    weighted_feature[k] += w * enc[k]
                    
    if total_weight > 0:
        for k in range(6):
            weighted_feature[k] /= total_weight
    return weighted_feature

def render_pixel(ray_origin, ray_direction, grid, s_param, sdf_net, color_net, t_min=0.0, t_max=1.0, num_samples=100):
    """Renders a single pixel using NeuDA."""
    accumulated_transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    for i in range(num_samples):
        t_i = t_min + i * (t_max - t_min) / num_samples
        t_next = t_min + (i + 1) * (t_max - t_min) / num_samples
        
        p_i = [ray_origin[j] + ray_direction[j] * t_i for j in range(3)]
        p_next = [ray_origin[j] + ray_direction[j] * t_next for j in range(3)]
        
        # 1. Get SDF and Geometry Feature
        sdf_val, geo_feat = sdf_net(p_i)
        
        # 2. Compute Opacity
        phi_i = sigmoid_sdf(sdf_val, s_param)
        sdf_next, _ = sdf_net(p_next)
        phi_next = sigmoid_sdf(sdf_next, s_param)
        
        if phi_i == 0:
            alpha = 0.0
        else:
            alpha = max((phi_i - phi_next) / phi_i, 0.0)
            
        # 3. Compute Color
        normal = compute_normal(sdf_net, p_i)
        view_dir = ray_direction
        color = color_net(view_dir, normal, geo_feat)
        color = [float(c) for c in color]
        
        # 4. Accumulate
        for j in range(3):
            accumulated_color[j] += accumulated_transmittance * alpha * color[j]
        accumulated_transmittance *= (1.0 - alpha)
        
        if accumulated_transmittance < 1e-5:
            break
            
    return accumulated_color
```

**Pitfalls:**
*   Standard voxel grids store uniformly distributed features which may fail to capture small structures with complicated topologies; NeuDA solves this by optimizing anchor positions [S1].
*   Precision and boundary handling: The voxel index mapping uses floor and ceiling operations on scaled coordinates, requiring careful handling of grid boundaries and scale normalization to avoid out-of-bounds anchor access [S1].

## Operating characteristics
*   **Complexity:** Time complexity is dominated by the ray marching and MLP evaluations. Not given in the sources.
*   **Performance:** NeuDA employs a shallower MLP (4 layers vs. 8 layers for NeuS and volSDF) to achieve better surface reconstruction performance due to the promising scene representation capability of the hierarchical deformable anchor structure [S1].
*   **Strengths:** Improves flexibility of voxel grid representation; spatial context in 3D space is better exploited; anchors adaptively move to abrupt geometry-changing areas; superior in recovering high-quality geometry with fine-grained details compared to baselines and SOTA methods on DTU and BlendedMVS datasets [S1].
*   **Limitations:** Standard voxel grids store uniformly distributed features which may fail to capture small structures with complicated topologies; NeuDA solves this but requires optimization of anchor positions [S1].
*   **When to use:** High-fidelity implicit surface reconstruction where sharp local topologies (small holes, structures) are present [S1].
*   **When not to use:** Not given in the sources.

## Background
NeuDA was introduced by Bowen Cai, Jinchi Huang, Rongfei Jia, Chengfei Lv, and Huan Fu from Alibaba Group [S1]. It was published on arXiv on March 26, 2023 (arXiv:2303.02375v2) [S1]. The method builds on [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md) for the underlying implicit field representation [G]. It addresses limitations in previous works such as IDR and NeuS, which overlook spatial context in 3D space when predicting and rendering the surface [S1].

## Sources
[S1] NeuDA: Neural Deformable Anchor for High-Fidelity Implicit Surface Reconstruction, https://doi.org/10.1109/cvpr52729.2023.00819, fetched 2026-10-26
