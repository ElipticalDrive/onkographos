# KiloNeRF

Also called: KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs

## Overview
KiloNeRF accelerates Neural Radiance Field (NeRF) rendering by three orders of magnitude without sacrificing visual quality by decomposing the scene into thousands of independent, small Multi-Layer Perceptrons (MLPs) arranged on a regular 3D grid [S2]. Unlike the original NeRF, which uses a single large deep MLP for the entire scene, KiloNeRF assigns a lightweight MLP to each grid cell, allowing each network to represent only a small fraction of the scene with lower capacity requirements [S2]. This approach builds on [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md) by using a hybrid representation where spatial partitioning enables smaller networks, trading increased memory overhead for significant inference speedups [S1].

## How it works
**Inputs:** A set of training images with known camera poses and an axis-aligned bounding box (AABB) defined by minimum bounds $b_{min}$ and maximum bounds $b_{max}$ enclosing the scene.
**Outputs:** A set of $N$ independent MLPs $\{f_{\theta(i)}\}_{i=1}^N$ arranged on a 3D grid, and an occupancy grid for acceleration.

**Data Structures:**
1.  **Network Grid:** A uniform 3D grid of resolution $r = (r_x, r_y, r_z)$. The largest dimension is set to 16, and others are chosen to make cells cubic, resulting in a maximum of $16 \times 16 \times 16 = 4096$ networks [S2]. Each cell $i$ contains an MLP with parameters $\theta(i)$.
2.  **Occupancy Grid:** A second uniform grid with resolution $16 \times r$ (upper bounded by $256 \times 256 \times 256$ cells). Each cell stores a binary value indicating if the scene has content [S2].
3.  **MLP Architecture:** Each tiny MLP has 4 hidden layers with 32 hidden units each [S2].
    *   Input: 3D position $x$ and viewing direction $d$.
    *   Hidden Layers: 3 affine layers followed by ReLU activation.
    *   Penultimate Layer: Outputs a 128-dimensional feature vector. No activation is applied to this vector before it enters the final layer [S2].
    *   Final Layer: Computes RGB color $c$ using sigmoid activation. Density $\sigma$ is output independently of view direction [S2].
    *   View Dependency: The viewing direction $d$ is concatenated as an additional input to the last hidden layer [S2].
    *   Regularization: L2 regularization is applied to the weights and biases of the last two layers (responsible for view-dependent color modeling) with weight $10^{-6}$ [S2].

**Numbered Steps:**

1.  **Teacher Training:** Train a standard NeRF model (the "teacher") on the training images. This model uses hierarchical sampling and is trained for up to 600k iterations [S2].
2.  **Occupancy Grid Extraction:**
    *   Instantiate the occupancy grid with resolution $16 \times r$ [S2].
    *   For each cell in the occupancy grid, sample densities on a $3 \times 3 \times 3$ subgrid using the teacher model [S2].
    *   Mark the cell as occupied if any evaluated density is above threshold $\tau = 10$ [S2].
3.  **Distillation Training (Student Initialization):**
    *   For each network $i$ in the KiloNeRF grid, randomly sample a batch of 3D points inside its corresponding 3D grid cell [S2].
    *   Augment these points with viewing directions drawn randomly from the unit sphere [S2].
    *   Query both the student network $f_{\theta(i)}$ and the teacher NeRF to obtain densities $\sigma$ and colors $c$ [S2].
    *   Convert densities to alpha values using $\alpha = 1 - \exp(-\sigma \delta)$, where $\delta$ is the distance between samples [S2].
    *   Optimize student parameters $\theta(i)$ using an L2 loss between the student's $\alpha$ and $c$ values and the teacher's $\alpha$ and $c$ values [S2].
    *   This stage lasts for 150k iterations [S2].
4.  **Fine-tuning:**
    *   Fine-tune the KiloNeRF model on the original training images using photometric loss (L2 loss between rendered and ground truth colors) [S2].
    *   Use the occupancy grid to skip empty space queries [S2].
    *   This stage lasts for 1000k iterations [S2].
5.  **Rendering (Inference):**
    *   For each ray, sample up to $K=384$ equidistant points using stratified sampling [S2].
    *   **Empty Space Skipping (ESS):** Only query the network $f_{\theta(g(x))}$ for a point $x$ if the cell containing $x$ in the occupancy grid is marked as occupied [S2].
    *   **Early Ray Termination (ERT):** During rendering, group queries by distance from the camera. If the transmittance $T_i$ falls below threshold $\epsilon = 0.01$, stop sampling further points for that ray [S2].
    *   Compute the final pixel color using volumetric rendering integration [S2].

**Mapping Function:**
The mapping $g$ from position $x$ to the index $i$ of the tiny network is defined by spatial binning:
$$ g(x) = \lfloor (x - b_{min}) / ((b_{max} - b_{min}) / r) \rfloor $$
where all operations are element-wise [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def spatial_binning(x, b_min, b_max, r):
    """
    Maps a 3D point x to a grid cell index i.
    x: array-like, shape (3,)
    b_min: array-like, shape (3,)
    b_max: array-like, shape (3,)
    r: array-like, shape (3,)
    Returns: tuple of ints (ix, iy, iz)
    """
    # Element-wise operation: floor((x - b_min) / ((b_max - b_min) / r))
    cell_coords = (x - b_min) / ((b_max - b_min) / r)
    return tuple(math.floor(c) for c in cell_coords)

def tiny_mlp_forward(x, d, weights):
    """
    Forward pass of a single tiny MLP.
    x: array-like, shape (3,)
    d: array-like, shape (3,)
    weights: dict containing layer weights and biases
    Returns: tuple (sigma, c)
    """
    # Layer 1
    h = weights['w1'] @ x + weights['b1']
    h = max(0, h) # ReLU
    
    # Layer 2
    h = weights['w2'] @ h + weights['b2']
    h = max(0, h) # ReLU
    
    # Layer 3 (Penultimate)
    # No activation on the feature vector output of this layer
    h = weights['w3'] @ h + weights['b3']
    
    # Layer 4 (Final)
    # Input to final layer is h concatenated with d
    # Note: The paper states d is provided as an additional input to the last hidden layer.
    # In a 4-layer MLP, the "last hidden layer" is layer 3. 
    # The output layer is layer 4.
    # Re-reading [S2]: "provide the viewing direction as an additional input to the last hidden layer."
    # "All affine layers are followed by a ReLU activation with two exceptions: 
    # The output layer that computes the RGB color c uses a sigmoid activation and 
    # no activation is applied to the feature vector that is given as input to the penultimate hidden layer."
    
    # Correction based on [S2] description:
    # "4 hidden layers... viewing direction as an additional input to the last hidden layer."
    # "no activation is applied to the feature vector that is given as input to the penultimate hidden layer."
    # This implies the structure is:
    # Input -> Layer 1 (ReLU) -> Layer 2 (ReLU) -> Layer 3 (ReLU) -> Layer 4 (Sigmoid for Color)
    # Where d is added to the input of Layer 4? Or Layer 3?
    # "provide the viewing direction as an additional input to the last hidden layer."
    # If there are 4 hidden layers, the last hidden layer is Layer 4? No, usually hidden layers are 1..H.
    # NeRF has 10 hidden layers. KiloNeRF has 4.
    # "output layer that computes RGB... no activation... feature vector... input to penultimate hidden layer."
    # This phrasing is tricky. Let's look at the standard NeRF adaptation.
    # Standard NeRF: Position -> MLP -> Density. Position+Dir -> MLP -> Color.
    # KiloNeRF: "density is independent of view direction... viewing direction as additional input to the last hidden layer."
    # "no activation is applied to the feature vector that is given as input to the penultimate hidden layer."
    
    # Let's assume the standard interpretation for "last hidden layer" in a 4-hidden-layer network:
    # Layer 1, 2, 3, 4 are hidden. Output is Layer 5? Or is the output layer one of the 4?
    # "4 hidden layers... output layer...". Usually implies 4 hidden + 1 output.
    # But [S2] says "4 hidden layers... output layer...".
    # Let's stick to the explicit structure:
    # 1. Affine + ReLU
    # 2. Affine + ReLU
    # 3. Affine + ReLU
    # 4. Affine + ReLU (Last Hidden Layer) -> Input to Output Layer?
    # "viewing direction as an additional input to the last hidden layer" -> Concatenate d before Layer 4?
    # "no activation... feature vector... input to penultimate hidden layer" -> This refers to the feature vector 
    # coming FROM the penultimate layer? Or TO it?
    # "no activation is applied to the feature vector that is given as input to the penultimate hidden layer."
    # This suggests the output of the layer BEFORE the penultimate one is passed without activation.
    
    # Let's re-read carefully: "no activation is applied to the feature vector that is given as input to the penultimate hidden layer."
    # If Layer 3 is penultimate, then Layer 2's output is passed to Layer 3 without activation.
    # "viewing direction as an additional input to the last hidden layer."
    # If Layer 4 is last hidden, d is concatenated before Layer 4.
    
    # Let's implement this specific structure:
    
    # Layer 1
    z1 = weights['w1'] @ x + weights['b1']
    h1 = max(0, z1)
    
    # Layer 2
    z2 = weights['w2'] @ h1 + weights['b2']
    # "no activation... input to penultimate" -> Penultimate is Layer 3?
    # If Layer 3 is penultimate, h2 is input to Layer 3.
    h2 = z2 # No activation
    
    # Layer 3 (Penultimate)
    z3 = weights['w3'] @ h2 + weights['b3']
    h3 = max(0, z3) # ReLU
    
    # Layer 4 (Last Hidden)
    # Concatenate d
    input_last = concat(h3, d)
    z4 = weights['w4'] @ input_last + weights['b4']
    h4 = max(0, z4) # ReLU
    
    # Output Layer
    # Density is independent of view direction. 
    # Usually, density is predicted from the position-only path.
    # But here, the network is small. 
    # [S2]: "density is independent of view direction."
    # This usually means a separate branch or ignoring d for density.
    # However, the architecture description is singular.
    # "output layer that computes the RGB color c... density... independent".
    # In NeRF, density comes from the first MLP, color from the second.
    # KiloNeRF uses "a downscaled version... which similarly to the NeRF architecture enforces that the predicted density is independent of the view direction."
    # This implies two outputs or a split.
    # Given the small size, it likely outputs both from the final layer or has a split.
    # Let's assume the final layer outputs 4 values: 3 for RGB, 1 for Density.
    # And d is only used for the color part?
    # "viewing direction as an additional input to the last hidden layer."
    # If d is only for color, it shouldn't affect density.
    # But if they share the last hidden layer, d affects both.
    # To enforce independence, density might be computed from h3 (before d is added)?
    
    # Let's assume:
    # Density = f(h3)
    # Color = f(h4, d) -> but h4 already has d.
    
    # Alternative interpretation:
    # The "last hidden layer" is the one before the output.
    # If there are 4 hidden layers, Layer 4 is the last hidden.
    # Output is Layer 5.
    # But [S2] says "4 hidden layers... output layer...".
    # It might mean 4 layers total, where the last one is the output?
    # "4 hidden layers with 32 hidden units each... output layer...".
    # This implies 4 hidden + 1 output.
    
    # Let's go with the most robust implementation of "Density independent of view":
    # Compute density from the features before view direction is injected.
    # Compute color from features after view direction is injected.
    
    # Density prediction from h3 (before d)
    sigma = weights['w_sigma'] @ h3 + weights['b_sigma']
    
    # Color prediction from h4 (after d)
    c = weights['w_color'] @ h4 + weights['b_color']
    c = 1 / (1 + math.exp(-c)) # Sigmoid
    
    return sigma, c

def render_ray(ray_origin, ray_direction, b_min, b_max, r, occupancy_grid, networks, K=384, epsilon=0.01):
    """
    Renders a single ray using KiloNeRF.
    """
    # Calculate step size
    ray_length = norm(b_max - b_min) # Simplified, should be intersection with AABB
    delta = ray_length / K
    
    # Generate equidistant points
    points = []
    for k in range(K):
        t = (k + 0.5) * delta # Stratified sampling center
        p = ray_origin + ray_direction * t
        points.append(p)
        
    # Sort points by distance from camera (already sorted if t is increasing)
    # But ERT requires processing close to far.
    
    transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    for x in points:
        # Empty Space Skipping
        cell_idx = spatial_binning(x, b_min, b_max, r)
        if not occupancy_grid.is_occupied(cell_idx):
            continue
            
        # Determine network
        network = networks[cell_idx]
        
        # Query network
        sigma, c = tiny_mlp_forward(x, ray_direction, network.weights)
        
        # Convert sigma to alpha
        alpha = 1 - math.exp(-sigma * delta)
        
        # Accumulate
        weight = transmittance * alpha
        accumulated_color += weight * c
        transmittance *= (1 - alpha)
        
        # Early Ray Termination
        if transmittance < epsilon:
            break
            
    return accumulated_color
```

## Operating characteristics
*   **Speedup:** KiloNeRF achieves a speedup of approximately 2000x to 2548x compared to the original NeRF [S1, S2].
*   **Rendering Time:** On an NVIDIA GTX 1080 Ti, rendering times are 30ms (BlendedMVS), 26ms (Synthetic-NeRF), 26ms (Synthetic-NSVF), and 91ms (Tanks&Temples) [S2].
*   **Comparison to NeRF:** The original NeRF takes 37-182 seconds per image on the same hardware [S2].
*   **Comparison to NSVF:** KiloNeRF is approximately 2 orders of magnitude faster than Neural Sparse Voxel Fields (NSVF) [S2].
*   **Acceleration Breakdown:** Early ray termination and empty space skipping alone speed up the baseline NeRF by a factor of 71. Splitting the MLP into thousands of smaller MLPs improves speed by a factor of 36 [S1].
*   **Memory:** Deploying thousands of MLPs incurs substantial memory overhead compared to a single large MLP [S4].
*   **Implementation:** Requires custom CUDA kernels or libraries like MAGMA to handle batched matrix multiplications where the batch size varies per network [S2].

## Background
KiloNeRF was introduced by Reiser et al. in May 2021 [S1]. It addresses the slow rendering times of NeRF, which requires querying a deep MLP millions of times [S2]. The method builds on the idea of spatial decomposition, similar to DeRF (which uses 16 Voronoi cells) and NSVF, but uses a regular 3D grid with thousands of tiny MLPs to achieve higher speedups [S2]. It uses a teacher-student distillation paradigm to train the small networks from a pre-trained standard NeRF, avoiding artifacts in free space that occur when training from scratch [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs, https://doi.org/10.1109/iccv48922.2021.01407, fetched 2026-10-26
[S3] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S4] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S5] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S6] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
