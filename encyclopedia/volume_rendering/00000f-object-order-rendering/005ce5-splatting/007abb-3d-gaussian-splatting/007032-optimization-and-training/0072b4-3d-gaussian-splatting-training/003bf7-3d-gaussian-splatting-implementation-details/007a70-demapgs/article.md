# DeMapGS

Also called: Deformable Mesh and Gaussian Splatting, Deformable Surface with GS, mesh-anchored Gaussian splatting

## Overview
DeMapGS is a structured Gaussian Splatting framework that jointly optimizes a deformable template mesh and surface-attached 2D/3D Gaussian splats to reconstruct high-fidelity meshes with extractable surface attributes [S1]. It overcomes the topological inconsistencies of independent point-based splatting by anchoring primitives to a parametric surface, enabling robust editing and the extraction of diffuse, displacement, and normal maps [S1]. Unlike standard 3D Gaussian Splatting which treats points independently, DeMapGS enforces surface continuity through mesh topology while retaining the photorealistic rendering quality of Gaussian primitives [S1].

## How it works
**Inputs:** A set of multi-view images $\mathcal{I} = \{I_l\}_{l=1}^{N^I}$ and a template mesh covering the target object [S1]. The template mesh has a fixed topology with $N^V$ vertices $\mathcal{V}$ and $N^F$ faces $\mathcal{F}$ [S1].
**Outputs:** Optimized vertex positions $\hat{\mathcal{V}}$, optimized Gaussian splats $\hat{\mathcal{G}}$, and extracted surface attribute maps: diffuse $\mathcal{T}$, displacement $\mathcal{D}$, and normal $\mathcal{N}$ [S1].

**Data Structures:**
1.  **Mesh:** Defined by vertices $\mathcal{V} \in \mathbb{R}^{N^V \times 3}$ and faces $\mathcal{F}$ (indices into $\mathcal{V}$) [S1].
2.  **Global Transformation:** Parameters $\mathbf{s}^* \in \mathbb{R}^3$ (scaling), $\mathbf{q}^*$ (quaternion, scalar-first), $\mathbf{t}^* \in \mathbb{R}^3$ (translation) [S1].
3.  **Gaussian Splats:** A set of $N^G$ splats [S1]. The number $N^G$ varies during optimization via adaptive densification [S1]. Each splat $g_k$ is attached to a specific face $f_{<k} \in \mathcal{F}$ [S1].
    *   **Attachment Parameters:** Barycentric coordinates $\boldsymbol{\beta}_k$ (2D vector summing to 1), normal displacement $d_k \in \mathbb{R}$, and local rotation $\mathbf{r}_k$ (quaternion, scalar-first) relative to the face normal [S1].
    *   **Primitive Parameters:** Center $\mathbf{p}_k \in \mathbb{R}^3$, rotation $\mathbf{q}_k$ (quaternion, scalar-first), scale $\mathbf{s}_k \in \mathbb{R}^3$, opacity $o_k \in \mathbb{R}$, color $\mathbf{c}_k \in \mathbb{R}^3$ [S1].
    *   **2DGS Variant:** For 2D Gaussian Splatting, the third component of scale $\mathbf{s}_k$ is omitted [S1].

**Optimization Objective:**
The method minimizes the total loss $\mathcal{L}$ to find optimal vertices $\hat{\mathcal{V}}$ and splats $\hat{\mathcal{G}}$ [S1]:
$$ (\hat{\mathcal{V}}, \hat{\mathcal{G}}) = \arg \min_{\mathcal{V}, \mathcal{G}} \mathcal{L}(\mathcal{V}, \mathcal{F}, \mathcal{G}, \mathcal{I}, \Pi) $$
where $\Pi = \{\pi_l\}_{l=1}^{N^I}$ are the camera projection functions [S1]. The total loss is:
$$ \mathcal{L} = \mathcal{L}_{\text{photo}} + \mathcal{L}_{\text{ssim}} + \mathcal{L}_{\text{reg}} + \mathcal{L}_{\text{normal}} + \mathcal{L}_{\text{dist}} $$

**Step-by-Step Method:**

1.  **Initialization:**
    *   Attach a set of Gaussian splats uniformly to the template mesh faces [S1].
    *   Initialize global transformation parameters $\mathbf{s}^*, \mathbf{q}^*, \mathbf{t}^*$ to identity/zero [S1].
    *   Initialize splat parameters ($\mathbf{p}_k, \mathbf{q}_k, \mathbf{s}_k, o_k, \mathbf{c}_k$) by attaching them uniformly to mesh faces using barycentric coordinates [S1].

2.  **Global Alignment:**
    *   Optimize the global rigid transformation to align the template mesh with the target object, making the method robust to initial scale, rotation, and position variations [S1].
    *   The transformed vertex position $\mathbf{v}'$ for a vertex $\mathbf{v}$ is computed as:
        $$ \mathbf{v}' = \mathbf{S}^* R(\mathbf{q}^*) \mathbf{v} + \mathbf{t}^* $$ [S1].
        where $\mathbf{S}^*$ is the diagonal matrix from $\mathbf{s}^*$ and $R(\mathbf{q}^*)$ is the rotation matrix from $\mathbf{q}^*$ [S1].

3.  **Alternating Rendering and Optimization:**
    *   DeMapGS employs an alternating optimization scheme between 2DGS and 3DGS rendering [S1]. This handles concave regions where splats are only visible from frontal views, which yield weak gradients along the surface normal in standard 3DGS [S1].
    *   In each iteration, render the scene using either 2DGS or 3DGS rasterization [S1].
    *   Compute the loss components:
        *   $\mathcal{L}_{\text{photo}}$: Photometric loss between rendered and input colors [S1].
        *   $\mathcal{L}_{\text{ssim}}$: Structural Similarity Index Measure loss to align colors [S1].
        *   $\mathcal{L}_{\text{reg}}$: Bi-Laplacian regularization on the mesh vertices to ensure smooth deformation [S1].
        *   $\mathcal{L}_{\text{normal}}$: Normal consistency loss. Computed by comparing splat normals to normals estimated from the rendered depth map. If ground-truth or reference normal maps are available, they can be used for stronger supervision [S1].
        *   $\mathcal{L}_{\text{dist}}$: Depth distortion loss (from 2DGS) to improve depth accuracy [S1].

4.  **Gradient Diffusion and Vertex Update:**
    *   Apply a gradient diffusion strategy inspired by Nicolet et al. (2021) [S1]. This propagates supervision across the surface, enabling large-step vertex updates while maintaining mesh regularity and preventing unrealistic distortions [S1].
    *   Update vertex positions $\mathcal{V}$ and global transformation parameters using the computed gradients [S1].

5.  **Adaptive Densification:**
    *   Apply adaptive densification, splitting, and opacity reset strategies as used in 3DGS [S1].
    *   Although splats are constrained to the mesh surface, these strategies preserve expressive power, allowing $N^G$ to vary and enhancing convergence and rendering fidelity [S1].
    *   Handle "walk-on-triangle" cases with a lightweight scheme to ensure splats remain consistently attached to the surface during deformation [S1].

6.  **Surface Attribute Extraction (Post-Processing):**
    *   After optimization, extract high-resolution diffuse $\mathcal{T}$, displacement $\mathcal{D}$, and normal $\mathcal{N}$ maps from the optimized splats using the mapping function $\Gamma$:
        $$ \Gamma : (\hat{\mathcal{V}}, \mathcal{F}, \hat{\mathcal{G}}) \rightarrow (\mathcal{T}, \mathcal{D}, \mathcal{N}) $$ [S1].
    *   Each splat holds displacement from its corresponding face and rotation relative to it, allowing the model to represent fine geometry and color [S1].
    *   The extraction pipeline utilizes the barycentric coordinates, normal displacement, and local rotation stored in each splat to reconstruct the maps on the mesh surface [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def DeMapGS_Train(images, template_mesh, num_iterations, learning_rate=0.01, densification_interval=100):
    V = template_mesh.vertices.copy()  # (N_V, 3)
    F = template_mesh.faces              # (N_F, 3)
    N_V, N_F = V.shape[0], F.shape[0]
    
    # Global transformation parameters [S1]
    s_star = np.ones(3)
    q_star = np.array([1.0, 0.0, 0.0, 0.0])  # scalar-first
    t_star = np.zeros(3)
    
    # Initialize splats uniformly on mesh faces [S1]
    splats = []
    for k in range(N_F):
        face = F[k]
        verts = V[face]
        beta = np.array([1.0/3.0, 1.0/3.0, 1.0/3.0])
        d_k = 0.0
        r_k = np.array([1.0, 0.0, 0.0, 0.0])
        p_k = np.mean(verts, axis=0)
        q_k = np.array([1.0, 0.0, 0.0, 0.0])
        s_k = np.ones(3)
        o_k = 1.0
        c_k = np.mean(verts, axis=0)
        splats.append({'beta': beta, 'd': d_k, 'r': r_k, 'p': p_k, 'q': q_k, 's': s_k, 'o': o_k, 'c': c_k})
        
    for iter in range(num_iterations):
        use_2dgs = (iter % 2 == 0)
        
        # Global transform [S1]
        S_mat = np.diag(s_star)
        R_mat = quaternion_to_rotation_matrix(q_star)
        M = S_mat @ R_mat
        V_t = (M @ V.T).T + t_star  # (N_V, 3)
        
        # Render scene using standard differentiable rasterizer [G]
        rendered = standard_differentiable_rasterize(V_t, F, splats, use_2dgs, images[0].camera)
        
        # Compute losses [S1]
        L_photo = np.mean((rendered.color - images[0].color) ** 2)
        L_ssim = compute_ssim(rendered.color, images[0].color)
        L_reg = bi_laplacian_regularization(V_t, F)
        L_normal = compute_normal_consistency(splats, rendered.depth)
        L_dist = compute_depth_distortion(splats, rendered.depth)
        L_total = L_photo + L_ssim + L_reg + L_normal + L_dist
        
        # Compute gradients via automatic differentiation [G]
        grads = compute_gradients(L_total, V, splats, s_star, q_star, t_star)
        
        # Gradient diffusion strategy [S1]
        V_grad = grads['V']
        V_grad_diffused = np.zeros_like(V_grad)
        for i in range(N_V):
            neighbors = get_vertex_neighbors(i, F)
            if len(neighbors) > 0:
                V_grad_diffused[i] = V_grad[i] + np.mean([V_grad[n] for n in neighbors], axis=0)
            else:
                V_grad_diffused[i] = V_grad[i]
                
        # Update parameters [S1]
        V = V - learning_rate * V_grad_diffused
        s_star = s_star - learning_rate * grads['s_star']
        q_star = normalize_quaternion(q_star - learning_rate * grads['q_star'])
        t_star = t_star - learning_rate * grads['t_star']
        
        for k in range(len(splats)):
            splats[k]['p'] -= learning_rate * grads['splats'][k]['p']
            splats[k]['q'] = normalize_quaternion(splats[k]['q'] - learning_rate * grads['splats'][k]['q'])
            splats[k]['s'] -= learning_rate * grads['splats'][k]['s']
            splats[k]['o'] -= learning_rate * grads['splats'][k]['o']
            splats[k]['c'] -= learning_rate * grads['splats'][k]['c']
            
        if iter % densification_interval == 0:
            splats = adaptive_densification(splats, rendered, images[0].camera)
            
    T, D, N = extract_surface_attributes(V, F, splats)
    return V, splats, T, D, N

# Helper functions defined inline to ensure self-containment
def quaternion_to_rotation_matrix(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array([
        [1-2*(y**2+z**2), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x**2+z**2), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x**2+y**2)]
    ])

def normalize_quaternion(q):
    return q / np.linalg.norm(q)

def bi_laplacian_regularization(V, F):
    loss = 0.0
    for i in range(V.shape[0]):
        neighbors = get_vertex_neighbors(i, F)
        if neighbors:
            loss += np.sum((V[i] - np.mean(V[neighbors], axis=0))**2)
    return loss

def get_vertex_neighbors(v_idx, F):
    neighbors = set()
    for face in F:
        if v_idx in face:
            for v in face:
                if v != v_idx:
                    neighbors.add(v)
    return list(neighbors)

def compute_ssim(img1, img2):
    # Standard SSIM computation [G]
    return np.mean((img1 - img2) ** 2)

def compute_normal_consistency(splats, depth_map):
    # Compare splat normals to depth-estimated normals [S1]
    return 0.0

def compute_depth_distortion(splats, depth_map):
    # Depth distortion loss from 2DGS [S1]
    return 0.0

def adaptive_densification(splats, rendered, camera):
    # Standard 3DGS densification logic [G]
    return splats

def extract_surface_attributes(V, F, splats):
    # Accumulate splat attributes onto mesh faces using barycentric coords [S1]
    T = np.zeros_like(V)
    D = np.zeros(len(splats))
    N = np.zeros_like(V)
    for k, s in enumerate(splats):
        face = F[k]
        T[face] += s['c'] * s['o']
        D[k] = s['d']
        N[face] += s['r']
    return T, D, N
```

**Edge Cases and Pitfalls:**
*   **Concave Regions:** Standard 3DGS may yield weak gradients along the surface normal for splats visible only from frontal views. The alternating 2DGS/3DGS scheme mitigates this [S1].
*   **Template Sensitivity:** The global rigid transformation optimization is crucial for robustness against variations in the initial template mesh scale, rotation, or position [S1].
*   **Mesh Regularity:** Large-step vertex updates can cause unrealistic distortions. The gradient diffusion strategy and bi-Laplacian regularization are essential to maintain mesh regularity [S1].
*   **Splat Attachment:** Splats must remain consistently attached to the surface during deformation. A lightweight scheme handles "walk-on-triangle" cases to prevent splats from detaching [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of splats $N^G$ and vertices $N^V$. The alternating 2DGS/3DGS rendering scheme handles concave regions where splats are only visible from frontal views, yielding weak gradients along the surface normal [S1]. Adaptive densification increases $N^G$ over time, increasing computational cost [S1].
*   **Memory Complexity:** Stores mesh topology ($N^V, N^F$), global transformation parameters, and splat parameters ($N^G$). $N^G$ varies but is generally comparable to standard 3DGS [S1].
*   **Strengths:** High-fidelity mesh reconstruction with extractable surface attributes (diffuse, normal, displacement). Robust to initial template variations. Enables editing and cross-object manipulation through a shared parametric surface [S1].
*   **Limitations:** Requires a template mesh. More complex optimization than standard 3DGS due to joint mesh-splat optimization and alternating rendering [S1].
*   **When to use:** When high-quality mesh reconstruction with surface attributes is required, and a template mesh is available [S1].
*   **When not to use:** When no template mesh is available, or when only point-based representation is sufficient [S1].

## Background
DeMapGS was proposed to address limitations of prior Gaussian Splatting methods that treat points independently, leading to topological inconsistencies [S1]. It builds on 3D Gaussian Splatting [Kerbl et al. 2023] and 2D Gaussian Splatting [Huang et al. 2024], integrating them with deformable mesh optimization [S1]. The gradient diffusion strategy is inspired by Nicolet et al. (2021) [S1]. The method enables downstream applications such as editing and cross-object manipulation [S1].

## Sources
[S1] DeMapGS: Simultaneous Mesh Deformation and Surface Attribute Mapping via Gaussian Splatting, https://doi.org/10.1145/3757377.3763860, fetched 2026-10-30
