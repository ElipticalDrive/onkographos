# k-SDF

Also called: Volumetric Surfaces, k-SDF network

## Overview
k-SDF is a representation for real-time view synthesis of fuzzy geometries using $k$ lightweight, semi-transparent mesh shells rendered via rasterization in a fixed order, bounding the number of sampling locations per ray to a small range ($3 \le k \le 9$) [S1]. It models implicit geometry as $k$ distinct signed distance fields combined with a view-dependent transparency field and a color field [S1]. Unlike 3D Gaussian Splatting or SMERF, it is sorting-free and bounds samples per ray, enabling real-time rendering on low-cost smartphones [S1]. Unlike AdaptiveShells, it learns multiple SDFs and finds sampling locations via rasterization using 2D textures rather than volume rendering [S1].

## How it works
**Inputs:** Multi-view images of a fuzzy scene [S1].
**Outputs:** A set of $k$ simplified meshes, UV atlases, and baked neural texture images (PNGs) representing color and transparency [S1].

**Data Structures:**
1. **k-SDF Network:** Encodes 3D points to output a signed distance $d$ and a geometric feature vector $z$ [S1].
2. **Offset MLP Heads:** $k-1$ tiny MLPs, each taking $z$ as input to predict relative offsets $\hat{o}_i$ [S1].
3. **Appearance Network:** Encodes position, view direction, normal, and feature vector to predict SH coefficients for color and transparency [S1].
4. **Neural Textures:** Hash-grid based representation discretized into $(deg+1)^2$ PNG images per mesh, storing RGBA channels [S1].
5. **Occupancy Grid:** Binary $256^3$ grid marking occupied space [S1].

**Parameters:**
* $k$: Number of shells, typically $3 \le k \le 9$ [S1].
* $\beta$: Controls density spread in the logistic distribution. Scheduled during training [S1].
* $\Delta_o$: Initialization spacing for support surfaces, $\Delta_o = \frac{1}{\beta_2} \frac{\pi}{\sqrt{3}}$ [S1].
* Grid resolution: $256^3$ [S1].
* Texture resolutions: Base color at $2048^2$, highest SH degree coefficients at $256^2$ [S1].
* Range $[v_{min}, v_{max}]$: $[-15, 15]$ for texture rescaling [S1].

**Steps:**
1. **Implicit Surface Training:** Train a standard NeuS-like model for 100k iterations to learn a single opaque main SDF $d$. Schedule $\beta$ exponentially from $\phi_{\beta_1}$ to $\phi_{\beta_2}$ [S1]. Initialize $k-1$ support surfaces as shells uniformly spaced from the main surface by $\Delta_o$. Initialize all on the inside to increase capacity [S1]. Train the k-SDF model for 50k iterations starting from $\phi_{\beta_2}$ until $\phi_{\beta_3}$, where densities are peaked [S1]. Loss function: $L = L_c + \lambda_e L_e + \lambda_s L_s$, with $\lambda_e = 0.04, \lambda_s = 0.65$ [S1].
2. **Sampling:** Compute per-surface binary occupancy: a voxel is occupied if its center's $|d|$ value, combined with $\beta$ and the voxel's space diagonal, allows any point in the volume to have density $> 10^{-4}$ [S1]. Aggregate occupancy with OR operation to form a single binary grid [S1]. Traverse grid to sample $n$ points uniformly in occupied space [S1]. Perform hierarchical importance sampling: Evaluate all $k$ SDFs to compute $k$ CDFs, sum and normalize to get probability distribution [S1]. Sample $m/2$ additional points, add to previous $n$ [S1]. Repeat once to add $m/2$ more samples. Total samples per ray: $n+m$ [S1]. In the first importance sampling iteration, use $\beta$ half of the rendering value; in the second, match it [S1].
3. **Rendering (Implicit):** For each surface $i$, compute color $\mathcal{C}_i(\mathbf{r})$ and transparency $\mathcal{A}_i(\mathbf{r})$ using sample weights $w_{i,j}$ [S1]. Compute final color using order-dependent blending weights $w_i$ [S1]. Apply transparency attenuation $\alpha_w$ to predicted transparencies [S1].
4. **Mesh Extraction and Baking:** Extract zero-level sets of $d_{1:k}$ as high-resolution meshes using marching cubes [S1]. Simplify meshes to 0.02% of original triangle count [S1]. Generate UV atlases [S1]. Train per-surface view-dependent appearance model using neural textures on the fixed geometry [S1]. Discretize neural textures: Map $x \in \mathbb{R}^3$ to $x \in [0,1]^2$ in UV space [S1]. Squeeze values: $\hat{sh} = \text{Sigmoid}(sh)$. Quantize: $q(x) = \text{round}(255x)/255$. Rescale: $sh = v_{min} + (v_{max}-v_{min})q(\hat{sh})$ [S1]. Bake to $(deg+1)^2$ PNG images per mesh, where the $i$-th image stores the $i$-th coefficient of RGBA channels [S1].
5. **Rasterization (Explicit):** Rasterize all meshes in a fixed order (outermost to innermost) in a WebGL renderer [S1]. Blend them in the final frame buffer using the baked textures [S1].

**Formulas:**
* Rendering equation for a ray $\mathbf{r}$: $\mathcal{R}(\mathbf{r} \mid \sigma, \xi) = \int_0^\infty \sigma(\mathbf{r}(t)) \xi(\mathbf{r}(t), \mathbf{v}) w_r(t) dt$, where $w_r(t) = e^{-\int_0^t \sigma(\mathbf{r}(s)) ds}$ [S1].
* NeuS density mapping from distance $d$: $\phi_\beta(d) = \beta e^{-\beta d} / (1 + e^{-\beta d})^2$, where $\beta$ controls the spread of densities around the zero-level set [S1].
* k-SDF rendering: $\mathcal{R}_\beta(\mathbf{r} \mid d_{1:k}, \alpha, \boldsymbol{\xi}) = \sum_{i=1}^k \mathcal{R}_\beta(\mathbf{r} \mid d_i, \boldsymbol{\xi}) \mathcal{R}_\beta(\mathbf{r} \mid d_i, \alpha) w_i$, where $w_i = \prod_{j=1}^{i-1} (1 - \mathcal{R}_\beta(\mathbf{r} \mid d_j, \alpha))$ and $\mathcal{R}_\beta(\mathbf{r} \mid d_i, \gamma)$ stands for $\mathcal{R}(\mathbf{r} \mid \phi_\beta \circ d_i, \gamma)$ [S1].
* Surface distances: $d_{1:k} = (d, d + o_2, \dots, d + o_k)$, where a positive offset is contained inside the main surface and a negative offset yields a surface containing the main one [S1].
* Per-surface color and transparency: $\mathcal{C}_j(\mathbf{r}) = \sum_{i=1}^n w_{i,j} \xi(\mathbf{x}_i, \mathbf{v}, \mathbf{n}_{i,j}, \mathbf{z}_i)$ and $\mathcal{A}_j(\mathbf{r}) = \sum_{i=1}^n w_{i,j} \alpha(\mathbf{x}_i, \mathbf{v}, \mathbf{n}_{i,j}, \mathbf{z}_i)$, where sample weights $w_{i,j}$ are computed as in Wang et al. [54] [S1].
* Final composite: $\mathcal{R}(\mathbf{r}) = \sum_{i=1}^k \mathcal{C}_i(\mathbf{r}) \mathcal{A}_i(\mathbf{r}) w_i$, where $w_i = \prod_{j=1}^{i-1} (1 - \mathcal{A}_j(\mathbf{r}))$ [S1].
* Transparency attenuation: $\alpha_w = 2 \cdot \text{Sigmoid}(10 \cdot |\mathbf{v} \cdot \mathbf{n}|) - 1$, used to multiply predicted transparencies to achieve smoother transitions towards full transparency at grazing angles [S1].
* Loss function: $L = L_c + \lambda_e L_e + \lambda_s L_s$, where $L_c$ is standard L1 pixel-wise color loss, $\lambda_e = 0.04$, and $\lambda_s = 0.65$ [S1].
* Neural texture output: The $i$-th neural texture predicts $sh_i \in \mathbb{R}^{4 \times c_{deg}}$, with $c \in \{1, 3, 5, 7\}$. Outputs concatenated over coefficient dimension ($sh \in \mathbb{R}^{4 \times (deg+1)^2}$) and decoded with view direction $\mathbf{v}$ to predict RGBA [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def phi_beta(d, beta):
    """NeuS density mapping from distance d."""
    return beta * np.exp(-beta * d) / (1 + np.exp(-beta * d))**2

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def schedule_beta(v):
    """Convert scheduling parameter v to beta."""
    return np.exp(10 * v)

def compute_occupancy_grid(sdf_func, offsets, beta, grid_res=256, threshold=1e-4):
    """Compute binary occupancy grid based on density threshold."""
    grid = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
    diag = np.sqrt(3) / grid_res
    for i in range(grid_res):
        for j in range(grid_res):
            for l in range(grid_res):
                center = np.array([i, j, l]) / grid_res
                d_main = sdf_func(center)
                for o in offsets:
                    d_val = d_main + o
                    # Check if any point in voxel volume exceeds threshold
                    if phi_beta(np.abs(d_val), beta) > threshold:
                        grid[i, j, l] = True
    return grid

def importance_sample(points, sdf_funcs, beta, m):
    """Hierarchical importance sampling extending NeuS to k surfaces."""
    cdfs = []
    for sdf in sdf_funcs:
        dens = phi_beta(np.abs(sdf(points)), beta)
        cdf = np.cumsum(dens)
        cdf /= cdf[-1]
        cdfs.append(cdf)
    combined_cdf = np.sum(cdfs, axis=0)
    combined_cdf /= combined_cdf[-1]
    
    new_points = []
    for _ in range(m // 2):
        u = np.random.rand()
        idx = np.searchsorted(combined_cdf, u)
        new_points.append(points[idx])
    points = np.concatenate([points, new_points])
    
    # Repeat once for second iteration
    cdfs = []
    for sdf in sdf_funcs:
        dens = phi_beta(np.abs(sdf(points)), beta)
        cdf = np.cumsum(dens)
        cdf /= cdf[-1]
        cdfs.append(cdf)
    combined_cdf = np.sum(cdfs, axis=0)
    combined_cdf /= combined_cdf[-1]
    for _ in range(m // 2):
        u = np.random.rand()
        idx = np.searchsorted(combined_cdf, u)
        new_points.append(points[idx])
    points = np.concatenate([points, new_points])
    return points

def render_ray(points, sdf_funcs, offsets, beta, view_dir):
    """Render a single ray through k surfaces."""
    total_color = np.zeros(3)
    alpha_accum = 1.0
    
    for i in range(len(sdf_funcs)):
        d_vals = sdf_funcs[i](points) + (offsets[i] if i > 0 else 0)
        dens = phi_beta(np.abs(d_vals), beta)
        # Standard volume rendering weights [G]
        w_ij = dens / np.sum(dens)
        
        # Predict color and transparency at samples [S1]
        C_i = np.sum(w_ij * color_field(points, i))
        A_i = np.sum(w_ij * alpha_field(points, i))
        
        # Transparency attenuation [S1]
        normals = normal_field(points, i)
        alpha_w = 2.0 * sigmoid(10.0 * np.abs(np.dot(view_dir, normals))) - 1.0
        A_i *= alpha_w
        
        total_color += C_i * A_i * alpha_accum
        alpha_accum *= (1.0 - A_i)
        
    return total_color

def bake_textures(meshes, k_sdf_model, deg=3):
    """Bake neural textures to PNG images."""
    for mesh in meshes:
        # Generate UV atlas [S1]
        uv_coords = map_to_uv(mesh)
        
        # Initialize hash-grid texture [S1]
        hash_grid = {}
        for uv in uv_coords:
            sh = hash_grid.predict(uv)
            rgba = decode_sh(sh, view_direction) # Standard SH evaluation [G]
            loss = np.mean(np.abs(rgba - target_rgba))
            hash_grid.update(loss)
            
        # Quantize and rescale [S1]
        for texel in hash_grid.texels:
            sh = texel.value
            sh_sigmoid = sigmoid(sh)
            sh_quant = np.round(255 * sh_sigmoid) / 255.0
            sh_final = -15.0 + (15.0 - (-15.0)) * sh_quant
            save_png(sh_final, filename)
```

## Subtopics

### k-SDF Architecture
A neural network architecture that encodes 3D points to output a signed distance $d$ and a geometric feature vector $z$, used to predict relative offsets for layered meshes [S1].
- **Input:** 3D point coordinates [S1].
- **Encoding:** Trainable positional encoding from Rosu and Behnke [S1].
- **Main MLP:** Three layers, each with 32 features. Hidden layers use GELU activations. Final layer uses linear activation [S1].
- **Output:** Signed distance $d$ and geometric feature vector $z$ [S1].
- **Offset Prediction:** Tiny MLP heads (single layer, 32 units) with independent parameters. Input is only $z$ [S1].
- **Step:** Enforce sign of predicted offset: Apply softplus activation multiplied by the desired sign [S1].
- **Step:** Compute final ordered offsets: Perform a cumulative sum over the predicted relative offsets, separately for negative and positive values [S1].

### k-SDF Beta Scheduling
A training schedule for the parameter $\beta$ that controls the sharpness of the logistic distribution used for density peaks in the k-SDF model [S1].
- **Step:** During the main surface training phase, $v$ linearly transitions from $v_1 = 0.3$ to $v_2 = 0.7$ [S1].
- **Step:** During the training of k-SDF, $v$ further progresses from $v_2 = 0.7$ to $v_3 = 1.0$ [S1].
- **Parameter:** At $\beta_2$ (corresponding to $v_2=0.7$), the logistic distribution standard deviation is approximately 0.001. This value is used to initialize offsets as constants ($\Delta_o$) [S1].
- **Parameter:** By the end of implicit surface training ($\beta_3$, corresponding to $v_3=1.0$), the standard deviation decreases to 0.00008, resulting in fully peaked densities [S1].

## Operating characteristics
- **Time Complexity:** Rendering is $O(k \cdot n)$ per ray, where $k$ is the number of shells and $n$ is the number of samples. Since $k$ is small ($3-9$) and $n$ is bounded by the occupancy grid and importance sampling, it is significantly faster than dense volume rendering [S1].
- **Memory Complexity:** Memory usage is dominated by the neural textures. With mixed resolutions ($2048^2$ for base color, $256^2$ for high SH degrees), memory footprint is approximately 14 MB per mesh [S1]. Meshes are simplified to 0.02% of original triangle count [S1].
- **Measured Performance:** Enables real-time rendering on low-cost smartphones, outperforming 3DGS and SMERF in speed on mobile hardware [S1].
- **Strengths:** Sorting-free rendering, bounded samples per ray, high quality for fuzzy geometry, efficient mobile rendering [S1].
- **When to use:** Real-time view synthesis of fuzzy geometries on mobile or low-power devices [S1].

## Background
k-SDF, also known as Volumetric Surfaces, was proposed by Stefano Esposito, Anpei Chen, Christian Reiser, Samuel Rota Bulò, Lorenzo Porzi, Katja Schwarz, Christian Richardt, Michael Zollhofer, Peter Kontschieder, and Andreas Geiger from the University of Tübingen and Meta Reality Labs [S1]. It was published in CVPR 2025 [S1]. The method builds on NeuS [S1] and is inspired by textured shells used in game production [S1].

## Sources
[S1] Volumetric Surfaces: Representing Fuzzy Geometries with Layered Meshes, https://doi.org/10.1109/cvpr52734.2025.01991, fetched 2026-10-26
