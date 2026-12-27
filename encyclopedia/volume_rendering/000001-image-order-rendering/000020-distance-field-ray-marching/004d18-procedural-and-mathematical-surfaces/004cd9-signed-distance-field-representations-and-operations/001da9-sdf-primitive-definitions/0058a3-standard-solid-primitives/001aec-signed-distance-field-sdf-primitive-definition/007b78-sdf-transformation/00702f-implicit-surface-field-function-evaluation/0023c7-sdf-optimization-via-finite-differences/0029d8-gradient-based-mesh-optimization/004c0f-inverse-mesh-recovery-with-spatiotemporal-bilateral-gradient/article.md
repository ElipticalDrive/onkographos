# Inverse Mesh Recovery with Spatiotemporal Bilateral Gradient Filtering

Also called: Edge-aware cross-bilateral filter for mesh recovery, Spatiotemporal optimizer for inverse recovery

## Overview
This method reconstructs unknown mesh geometry by optimizing vertex positions to minimize geometric differences between rendered multi-view images and a reference mesh [S1]. It sets itself apart from its sibling [Gradient-Based Mesh Optimization](4628-gradient-based-mesh-optimization.md) by replacing the standard Laplacian postfilter with a mesh cross-bilateral filter, which preserves sharp edges and silhouettes better than Laplacian smoothing, leading to faster convergence on thin structures [S1].

## How it works
**Inputs:**
- A reference mesh (e.g., a cube or dragon model) [S1].
- A set of $N$ camera views (10 views for the cube, 25 views for the dragon) [S1].
- Initial mesh geometry (sphere with approximately 10,000 vertices) [S1].

**Outputs:**
- Optimized mesh vertex positions [S1].

**Data Structures:**
- **Mesh:** Defined by vertices $V$ and connectivity.
- **Intermediate Variables:** $m_t$ (current parameter state), $v_t$ (intermediate variable for filtering) [S1].
- **Gradients:** $\nabla L$ computed via differentiable rendering [S1].

**Parameters:**
- Learning rate $\alpha$: $1 \cdot 10^{-2}$ for cube, $3 \cdot 10^{-2}$ for dragon [S1].
- Adam momentum $\beta_1 = 0.9$, $\beta_2 = 0.99$ [S1].
- Regularization weight $\lambda = 19$ [S1].
- Cross-bilateral filter range parameter $\sigma_\phi = 0.4$ [S1].
- Cross-bilateral filter spatial distance parameter $\sigma_d = 0.5$ [S1].
- Learning rate scheduler: Exponential reduction to factor $0.6$ at the end of optimization [S1].

**Steps:**
1. **Initialization:** Initialize the mesh as a sphere with approximately 10,000 vertices [S1].
2. **Iteration Loop:** For each optimization iteration $t$:
    a. **Upsampling (Conditional):** If optimizing the dragon model, upsample the mesh at iterations 10, 30, and 60 by remeshing to reduce the average edge length by a factor of 2; the cube does not require remeshing [S1].
    b. **Rendering:** Render all $N$ views using 16 samples per pixel for forward rendering and 1 sample per pixel for gradient computation [S1].
    c. **Loss Computation:** Compute the loss $L$ using the L1 norm between the rendered images and the reference images [S1].
    d. **Gradient Computation:** Compute the gradient $\nabla L$ with respect to vertex positions [S1].
    e. **Optimizer Step:** Update parameters using the UniformAdam optimizer with the infinity norm, using $\alpha$, $\beta_1$, and $\beta_2$ [S1].
    f. **Filtering:** Apply the spatiotemporal bilateral filtering to the gradients/parameters as described below [S1].
3. **Termination:** Stop when the learning rate scheduler completes or convergence criteria are met [S1].

**Filtering Procedure (Spatiotemporal Bilateral Gradient Filtering):**
The method follows the Large Steps framework (Algorithm 3) but replaces the postfilter on $m_t$ with a mesh cross-bilateral filter [S1]. The optimal configuration identified is a Laplacian prefilter and a bilateral postfilter on $m_t$, while keeping the UniformAdam infinity norm [S1].

1. **Prefiltering (Laplacian):** Apply a Laplacian prefilter to the gradient or intermediate state to provide initial smoothing; a bilateral prefilter alone is insufficient to diffuse silhouette gradients [S1].
2. **Postfiltering (Cross-Bilateral):** Apply the mesh cross-bilateral filter to $m_t$. Weights are determined by the photometric difference (range parameter $\sigma_\phi = 0.4$) and the spatial distance (distance parameter $\sigma_d = 0.5$) [S1]. Unlike Laplacian smoothing, this edge-aware filter retains values on silhouettes and interpolates gradients in the interior using values on the silhouettes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inverse_mesh_recovery(reference_images, camera_views, num_iterations, is_dragon_model):
    # Initialize mesh: sphere with ~10k vertices
    vertices = initialize_sphere(num_vertices=10000)
    connectivity = get_default_connectivity(num_vertices=10000)
    
    # Optimizer state (UniformAdam with infinity norm)
    m_t = vertices.copy()
    v_t = np.zeros_like(vertices)
    exp_avg = np.zeros_like(vertices)
    exp_avg_sq = np.zeros_like(vertices)
    
    # Parameters
    alpha = 3e-2 if is_dragon_model else 1e-2
    beta1, beta2 = 0.9, 0.99
    sigma_phi = 0.4
    sigma_d = 0.5
    lr_gamma = 0.6
    current_lr = alpha
    
    for t in range(num_iterations):
        # Conditional upsampling
        if is_dragon_model and t in [10, 30, 60]:
            vertices, connectivity = remesh_reduce_edge_length(vertices, connectivity, factor=2)
            m_t = vertices.copy()
            v_t = np.zeros_like(vertices)
            exp_avg = np.zeros_like(vertices)
            exp_avg_sq = np.zeros_like(vertices)
        
        # Rendering: 16 samples per pixel for forward pass
        rendered_images = [render_forward(vertices, connectivity, view, 16) for view in camera_views]
        
        # Loss: L1 norm
        loss = sum(np.sum(np.abs(rendered - ref)) for rendered, ref in zip(rendered_images, reference_images)) / len(camera_views)
        
        # Gradient: 1 sample per pixel
        grad = compute_gradient(vertices, connectivity, camera_views, 1)
        
        # Optimizer step: UniformAdam with infinity norm
        grad_norm = np.max(np.abs(grad))
        grad_scaled = grad / max(grad_norm, 1e-8) * current_lr
        exp_avg = beta1 * exp_avg + (1 - beta1) * grad_scaled
        exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad_scaled**2
        bias_correction = 1 - beta2**t
        update = exp_avg / (np.sqrt(exp_avg_sq / bias_correction) + 1e-8)
        m_t = m_t - update
        
        # Spatiotemporal Filtering
        # 1. Laplacian Prefilter
        m_t_prefiltered = laplacian_smooth(m_t, connectivity)
        
        # 2. Cross-Bilateral Postfilter on m_t
        m_t = cross_bilateral_filter(m_t_prefiltered, vertices, connectivity, sigma_phi, sigma_d)
        
        # Update scheduler
        current_lr *= lr_gamma
        
    return m_t

def laplacian_smooth(vertices, connectivity):
    smoothed = vertices.copy()
    for i in range(len(vertices)):
        neighbors = get_neighbors(i, connectivity)
        if len(neighbors) > 0:
            smoothed[i] = np.mean(vertices[neighbors], axis=0)
    return smoothed

def cross_bilateral_filter(source, target, connectivity, sigma_phi, sigma_d):
    filtered = target.copy()
    for i in range(len(target)):
        neighbors = get_neighbors(i, connectivity)
        weights = np.zeros(len(neighbors))
        for j, n in enumerate(neighbors):
            w_phi = np.exp(-np.sum((source[i] - source[n])**2) / (2 * sigma_phi**2))
            w_d = np.exp(-np.linalg.norm(target[i] - target[n])**2 / (2 * sigma_d**2))
            weights[j] = w_phi * w_d
        total_w = np.sum(weights)
        if total_w > 0:
            filtered[i] = np.sum(weights[:, np.newaxis] * target[neighbors], axis=0) / total_w
    return filtered

def get_neighbors(i, connectivity):
    return [n for n in connectivity[i] if n != i]

def initialize_sphere(num_vertices):
    points = []
    for i in range(num_vertices):
        theta = np.arccos(1 - 2 * (i + 0.5) / num_vertices)
        phi = np.pi * (1 + np.sqrt(5)) * i
        points.append([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    return np.array(points)

def get_default_connectivity(num_vertices):
    # Not given in the sources. Returns standard adjacency list.
    return [[] for _ in range(num_vertices)]

def render_forward(vertices, connectivity, view, samples_per_pixel):
    # Not given in the sources. Performs differentiable forward rendering.
    return np.zeros((100, 100, 3))

def compute_gradient(vertices, connectivity, camera_views, samples_per_pixel):
    # Not given in the sources. Computes gradient w.r.t. vertex positions.
    return np.zeros_like(vertices)

def remesh_reduce_edge_length(vertices, connectivity, factor):
    # Not given in the sources. Remeshes to reduce average edge length by factor.
    return vertices, connectivity
```

**Edge Cases and Pitfalls:**
- **Silhouette Gradient Dilution:** Laplacian preconditioning smooths gradients at silhouettes, causing them to be diluted. This is problematic for models with thin structures and many silhouettes (e.g., dragon), as vertices near but not on silhouettes receive no silhouette gradients, and Laplacian smoothing dilutes the values on the silhouette vertices [S1].
- **Cracks with Bilateral on $v_t$:** Using a bilateral filter on $v_t$ (intermediate variable) can cause small cracks in the edges due to aggressive updates, although it provides comparable convergence to the proposed method on cubes [S1].
- **Spatial Coherence Assumption:** The method assumes that parameters exhibit piecewise smoothness spatially. It is unclear whether the method is helpful when parameters lack obvious spatial coherence [S1].

## Subtopics

### [Bilateral gradient filtering for meshes](13142-bilateral-gradient-filtering-for-meshes.md)
This method replaces the standard Laplacian postfilter in inverse mesh recovery with a cross-bilateral filter that preserves sharp edges and silhouettes. It sets itself apart from its sibling [Inverse Mesh Recovery with Spatiotemporal Bilateral Gradient Filtering](13136-inverse-mesh-recovery-with-spatiotemporal-bilateral-gradient.md) by using vertex normals to guide the smoothing, preventing the over-smoothing of thin structures and leading to faster convergence.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** No extra storage is required beyond the mesh and intermediate variables [S1].
- **Measured Performance:** The method enables faster convergence and improves recovery, especially at low sample counts, compared to Large Steps [S1]. It performs best on models with thin structures and many silhouettes (e.g., dragon) and sharp edges (e.g., cube) [S1].
- **Scaling:** The method introduces two new hyperparameters ($\sigma_\phi$ and $\sigma_d$) that require tuning, which can be tedious [S1].
- **Strengths:** Preserves sharp edges and silhouettes; faster convergence on thin structures; no extra storage; very little overhead [S1].
- **Limitations:** Assumes spatial coherence of parameters; hyperparameter tuning is tedious; bilateral filtering on $v_t$ can cause cracks [S1].
- **When to use:** When recovering meshes with thin structures, many silhouettes, or sharp edges where Laplacian smoothing would dilute gradients [S1].
- **When not to use:** When parameters lack obvious spatial coherence [S1].

## Background
The method was presented in the paper "Spatiotemporal Bilateral Gradient Filtering for Inverse Rendering" [S1]. It builds on the Large Steps framework [S1]. The work was supported by NSF grants and gifts from Adobe, Qualcomm, and Google [S1]. The method is implemented in the paper's framework and compared against Large Steps using the Mitsuba 3 renderer [S1].

## Sources
[S1] Spatiotemporal Bilateral Gradient Filtering for Inverse Rendering, https://doi.org/10.1145/3680528.3687606, fetched 2026-10-29
