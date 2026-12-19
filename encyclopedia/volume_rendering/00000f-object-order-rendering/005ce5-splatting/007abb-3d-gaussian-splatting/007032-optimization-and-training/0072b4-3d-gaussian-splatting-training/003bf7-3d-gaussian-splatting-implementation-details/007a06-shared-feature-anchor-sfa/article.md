# Shared Feature Anchor (SFA)

Also called: Shared Feature Aggregation

## Overview
Shared Feature Anchor (SFA) is a representation technique that reduces redundancy in 3D Gaussian Splatting by extracting global shared priors into a shared hash-grid representation, thereby lowering the dimensionality of the entropy-coded individual features while maintaining the total aggregated feature dimensionality [S1]. It differs from standard hash-grid context models (e.g., HAC) by injecting the shared feature directly into the anchor representation for Gaussian generation, rather than using it solely to predict entropy distribution parameters [S1].

## How it works
**Inputs:**
*   Anchor position $x^a$ [S1].
*   Entropy-coded individual feature $f_i \in \mathbb{R}^{D_i}$ [S1].
*   Global binary hash grid $\mathcal{H}_s$ [S1].
*   Neural Gaussian generation module $F_s$ (lightweight MLP) [S1].
*   Point position $x$ and center $x_c$ for relative geometry calculation [S1].

**Outputs:**
*   Optimized 3D Gaussian primitives: positions $\{\mu_i\}$, colors $c_i$, rotations $r_i$, scales $s_i$, opacities $\alpha_i$ [S1].

**Data Structures:**
*   **Shared Hash Grid ($\mathcal{H}_s$):** A global binary hash grid storing shared features, queried using the anchor's spatial position [S1].
*   **Shared Feature ($f_s$):** Vector in $\mathbb{R}^{D_s}$, obtained by interpolating/querying $\mathcal{H}_s$ at $x^a$ [S1].
*   **Individual Feature ($f_i$):** Vector in $\mathbb{R}^{D_i}$, entropy-coded and specific to the anchor [S1].
*   **Aggregated Feature ($f_a$):** Vector in $\mathbb{R}^{D_0}$, formed by concatenating $f_s$ and $f_i$ [S1].

**Parameters:**
*   $D_0$: Original anchor feature dimensionality. Default value: 50 (following HAC baseline) [S1].
*   $\rho$: Shared feature ratio. Fraction of $D_0$ allocated to $f_s$. Typical value: 0.4 (40%) [S1].
*   $D_s$: Shared feature dimension. Calculated as $D_s = \lfloor \rho D_0 \rfloor$. With $\rho=0.4, D_0=50$, $D_s=20$ [S1].
*   $D_i$: Individual feature dimension. Calculated as $D_i = D_0 - D_s$. With $\rho=0.4, D_0=50$, $D_i=30$ [S1].
*   $l$: Scaling factor for Gaussian positioning [S1].

**Steps:**
1.  **Quantize Position:** Quantize the anchor position $x^a$ to index into the hash grid [S1].
2.  **Query Shared Feature:** Query the binary hash grid $\mathcal{H}_s$ using the quantized position $x^a$ to obtain the shared feature $f_s \in \mathbb{R}^{D_s}$ [S1].
    $$f_s = \text{Interp}(x^a, \mathcal{H}_s)$$
3.  **Aggregate Features:** Concatenate the shared feature $f_s$ with the entropy-coded individual feature $f_i \in \mathbb{R}^{D_i}$ to form the aggregated feature $f_a \in \mathbb{R}^{D_0}$ [S1].
    $$f_a = f_s \oplus f_i$$
    where $\oplus$ denotes concatenation [S1].
4.  **Compute Relative Geometry:** Calculate the relative distance $\delta_c$ and normalized direction vector $\vec{d}_c$ from the center $x_c$ to the point $x$ [S1].
    $$\delta_c = \|x - x_c\|_2$$
    $$\vec{d}_c = \frac{x - x_c}{\|x - x_c\|_2}$$
5.  **Generate Gaussians:** Feed $f_a$, $\delta_c$, and $\vec{d}_c$ into the neural Gaussian generation module $F_s$ to produce the Gaussian parameters [S1].
    $$\{c_i, r_i, s_i, \alpha_i\}_{i=1}^K = F_s(f_a, \delta_c, \vec{d}_c)$$
6.  **Compute Positions:** Calculate the 3D positions $\{\mu_i\}_{i=1}^K$ by adding the offset scaled by $l$ to the anchor position $x^a$ [S1].
    $$\{\mu_i\}_{i=1}^K = x^a + \{o_i\}_{i=1}^K \cdot l$$
    where $\{o_i\}_{i=1}^K$ are the offsets produced by $F_s$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def quantize(x):
    """Round coordinate to nearest integer for hash grid indexing."""
    return int(round(x))

def interpolate_hash_grid(grid, coords):
    """Standard hash grid query with trilinear interpolation."""
    return grid.query(coords)

def concatenate(a, b):
    """Concatenate two 1D feature vectors."""
    return a + b

def euclidean_distance(p1, p2):
    """Compute L2 distance between two points."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

def normalize(v):
    """Normalize a vector to unit length."""
    norm = math.sqrt(sum(x ** 2 for x in v))
    return [x / norm for x in v] if norm > 0 else v

def shared_feature_anchor(anchor_position, individual_feature, hash_grid, generation_mlp, point, center, scale_factor):
    """
    Implements the Shared Feature Anchor (SFA) mechanism.
    
    Args:
        anchor_position: 3D position of the anchor (x^a).
        individual_feature: Entropy-coded individual feature vector (f_i).
        hash_grid: Global binary hash grid (H_s).
        generation_mlp: Neural Gaussian generation module (F_s).
        point: 3D point position (x).
        center: 3D center position (x_c).
        scale_factor: Scaling factor for Gaussian positioning (l).
        
    Returns:
        gaussian_params: Dictionary containing colors, rotations, scales, opacities, and positions.
    """
    # Step 1 & 2: Quantize position and query shared feature
    quantized_pos = quantize(anchor_position)
    shared_feature = interpolate_hash_grid(hash_grid, quantized_pos)
    
    # Step 3: Aggregate features
    aggregated_feature = concatenate(shared_feature, individual_feature)
    
    # Step 4: Compute relative geometry
    relative_distance = euclidean_distance(point, center)
    direction_vector = normalize([point[i] - center[i] for i in range(len(point))])
    
    # Step 5: Generate Gaussian parameters (excluding positions)
    raw_params = generation_mlp(aggregated_feature, relative_distance, direction_vector)
    
    # Extract components
    colors = raw_params['colors']
    rotations = raw_params['rotations']
    scales = raw_params['scales']
    opacities = raw_params['opacities']
    offsets = raw_params['offsets']
    
    # Step 6: Compute 3D positions
    positions = [anchor_position[i] + offsets[i] * scale_factor for i in range(len(anchor_position))]
    
    return {
        'positions': positions,
        'colors': colors,
        'rotations': rotations,
        'scales': scales,
        'opacities': opacities
    }
```

**Edge Cases and Pitfalls:**
*   The shared feature $f_s$ is **not** entropy-coded; it is generated from the global hash grid and serves as a global prior [S1]. Only the individual feature $f_i$ is entropy-coded [S1].
*   Unlike HAC, which uses hash features as auxiliary context for entropy coding distribution parameters, SFA injects hash features directly into the anchor representation at the rendering level [S1].
*   The shared feature captures scene-wide, low-frequency appearance cues, while high-frequency details remain encoded in individual anchor features [S1].

## Operating characteristics
*   **Compression Efficiency:** By reducing the dimensionality of the entropy-coded individual feature from $D_0$ to $D_i$, SFA suppresses redundancy and reduces the conditional entropy $H(f_i | f_s)$ [S1].
*   **Rendering Quality:** The aggregated feature $f_a$ produces a more coherent reconstruction than using only the individual feature, as the shared feature provides global consistency [S1].
*   **Complexity:** The overhead is manageable under typical training budgets [S1]. At deployment, inference decoding does not require online feature retrieval or all-pair candidate search, only storing the active-anchor mask and compact link vector [S1].
*   **Compression Control:** The loss weight $\lambda_e$ controls the compression ratio, with a typical range of $1 \times 10^{-4}$ to $4 \times 10^{-3}$ [S1].

## Background
SFA was introduced in the CRP-GS (Compressing 3D Gaussian Splatting via Cross-Representation Priors) framework [S1]. It addresses the limitation of previous methods (like Scaffold-GS) that process each anchor independently without leveraging potential interactions during Gaussian generation [S1]. Anchors often share globally consistent scene information, which SFA captures by moving reusable low-frequency information into a shared hash-grid representation [S1].

## Sources
[S1] Compressing 3D Gaussian Splatting via Cross-Representation Priors, https://doi.org/10.1109/tip.2026.3734453, fetched 2026-10-26
