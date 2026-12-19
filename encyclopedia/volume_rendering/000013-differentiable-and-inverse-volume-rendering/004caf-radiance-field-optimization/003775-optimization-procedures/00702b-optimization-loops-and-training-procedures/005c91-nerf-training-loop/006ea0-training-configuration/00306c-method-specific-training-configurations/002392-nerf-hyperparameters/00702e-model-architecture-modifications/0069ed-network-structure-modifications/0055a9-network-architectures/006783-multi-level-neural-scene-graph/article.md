# Multi-Level Neural Scene Graph

Also called: NSG

## Overview
Multi-Level Neural Scene Graph (NSG) is a scene representation that decomposes an environment into a graph of static, dynamic, and temporal nodes to model urban environments with moving objects and appearance variations [S1]. It distinguishes itself from sibling architectures by explicitly separating the radiance field into a static component $\phi$ and a dynamic component $\psi$, conditioned on sequence-level and object-level latent vectors respectively, enabling the disentanglement of scene-dependent appearance from object texture [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of training rays $\mathcal{R}$, where each ray is defined by $(r, t, s)$: ray parameters, time $t$, and sequence $s$ [S1].
*   Ground truth colors $\hat{C}(r, t, s)$ and depths $\hat{D}(r, t, s)$ [S1].
*   LiDAR point clouds and ego-vehicle poses $P$ for space contraction bounds [S1].
*   Initial ego-vehicle poses $P_{ts} \in SE(3)$ and object poses $\xi_{ot} \in SE(3)$ [S1].

**Outputs:**
*   Rendered color $C(r, t, s)$ and expected depth $D(r, t, s)$ for each ray [S1].
*   Optimized radiance field parameters $\theta$, including MLP weights, latent vectors, and pose residuals [S1].

### Data Structures

**Scene Graph $G = (V, E)$:**
*   **Nodes $V$:**
    *   Root node $v_r$: Defines the global coordinate system [S1].
    *   Camera nodes $\{v_c\}_{c \in C}$: Associated with camera calibration [S1].
    *   Sequence nodes $\{v_{st}\}_{s \in S, t \in T_s}$: Associated with latent vector $\omega_{st}$ [S1].
    *   Dynamic object nodes $\{v_o\}_{o \in O_s}$: Associated with latent vector $\omega_o$ [S1].
*   **Edges $E$:** Oriented rigid transformations between coordinate frames [S1].
    *   $e_{v_{st} v_r} = P_{ts}$: Transformation from global frame to sequence frame (ego-vehicle pose) [S1].
    *   $e_{v_c v_{st}} = T_c$: Transformation from ego-vehicle frame to camera frame (fixed calibration) [S1].
    *   $e_{v_o v_{st}} = \xi_{ot}$: Transformation from sequence frame to object local frame [S1].
*   **Bounding Boxes:** Each dynamic object node $v_o$ has an associated 3D bounding box $b_{to}$ in its local coordinate frame [S1].

**Latent Vectors:**
*   $\omega_{st} = [A_s F(t), G_s F(t)]$: Sequence-level latent vector [S1].
    *   $A_s$: Appearance matrix for sequence $s$ [S1].
    *   $G_s$: Transient geometry matrix for sequence $s$ [S1].
    *   $F(\cdot)$: 1D basis function of sines and cosines with linearly increasing frequencies at log-scale [S1].
*   $\omega_o$: Object-level latent vector conditioning the dynamic field [S1].

**Coordinate System Contraction:**
*   Unbounded scene space is contracted into a unit cube [S1].
*   Bounds are computed from LiDAR point clouds and ego-vehicle poses $P$ [S1].
*   Any 3D position $x$ is normalized to this unit cube before processing [S1].

### Numbered Steps

#### 1. Graph Traversal and Coordinate Transformation
1.  For a given ray $(r, t, s)$, traverse the graph to identify relevant dynamic object nodes $v_o$ present in sequence $s$ at time $t$ [S1].
2.  Retrieve the 3D bounding box $b_{to}$ for each dynamic object node [S1].
3.  Compute the ray origin $o$ and direction $d$ in the global coordinate system:
    $$ o = R_{ts} t_c + t_{ts} $$
    $$ d = R_{ts} R_c K_c^{-1} (p_x, p_y, 1)^T $$
    where $R_{ts}, t_{ts}$ are the rotation and translation from $P_{ts}$, $R_c, t_c$ are from $T_c$, and $K_c$ is the camera intrinsic matrix [S1].
4.  For each dynamic object node, transform the ray into the object's local coordinate frame using the edge transformation $\xi_{ot}$ and the sequence pose $P_{ts}$:
    $$ x_{local} = (P_{ts} \xi_{ot})^{-1} I_3 \frac{1}{\max(s_o)} x_{global} $$
    where $\max(s_o)$ is the maximum object size used for normalization [S1].
5.  Compute the entry $u_{in}$ and exit $u_{out}$ points of the ray intersecting the local bounding box $b_{to}$ [S1].

#### 2. Radiance Field Evaluation
Evaluate the static field $\phi$ and dynamic field $\psi$ at sampling location $r(u)$ along the ray [S1].

**Static Field $\phi(x, d, \omega_{st})$:**
1.  Compute multi-scale 3D hash grid features: $f_x = H_3(x)$ [S1].
2.  Compute density feature and density: $(h_{\sigma_\phi}, \sigma_\phi) = \text{MLP}_{\sigma_\phi}(f_x)$ [S1].
3.  Compute color: $c_\phi = \text{MLP}_{c_\phi}(h_{\sigma_\phi}, \gamma_{SH}(d), A_s F(t))$ [S1].
    *   $\gamma_{SH}(\cdot)$ is spherical harmonics encoding [S1].
4.  Compute transient geometry feature and color: $(\sigma_G, c_G) = \text{MLP}_G(h_{\sigma_\phi}, G_s F(t))$ [S1].
5.  Combine static and transient outputs to get final $\phi$ color and density (mixture analogous to Eq. 12 in source) [S1].

**Dynamic Field $\psi(x, d, \omega_{st}, \omega_o)$:**
1.  Transform position $x$ and direction $d$ to local object coordinates (as in Step 1.4) [S1].
2.  Compute density feature and density: $(h_{\sigma_\psi}, \sigma_\psi) = \text{MLP}_{\sigma_\psi}(\gamma_{PE}(x), \omega_o)$ [S1].
    *   $\gamma_{PE}(\cdot)$ is positional encoding [S1].
3.  Compute color: $c_\psi = \text{MLP}_{c_\psi}(h_{\sigma_\psi}, \gamma_{PE}(d), \omega_o, \omega_{st})$ [S1].

**Composite Rendering:**
1.  If the sampling location $r(u)$ is **not** within the interval $[u_{in}, u_{out}]$ of any dynamic node's bounding box, set $\sigma_\psi = 0$ and $c_\psi = 0$ [S1].
2.  Compute composite density and color:
    $$ \sigma = \sigma_\phi + \sigma_\psi $$
    $$ c = \frac{\sigma_\phi}{\sigma_\phi + \sigma_\psi} c_\phi + \frac{\sigma_\psi}{\sigma_\phi + \sigma_\psi} c_\psi $$
    [S1]

#### 3. Composite Ray Sampling
1.  **Proposal Density:** Distill the static density $\sigma_\phi$ into a proposal density $\sigma_{prop}(r(u), \omega_{st})$ [S1].
2.  **Sampling Strategy:** Use two iterations of ray sampling [S1].
    *   **Iteration 1 (Uniform):** Sample uniformly along the ray [S1].
    *   **Iteration 2 (Inverse Transform):** Sample based on the Cumulative Distribution Function (CDF) $F(u) = 1 - U(u)$, where $U(u) = \exp\left(-\int_{u_{in}}^u \sigma(u') du'\right)$ [S1].
3.  **Joint Sampling:** Sample jointly from $\sigma_{prop}$ and $\sigma_\psi$ [S1]. Constrain sampling from $\sigma_\psi$ to the interval $[u_{in}, u_{out}]$ of the relevant dynamic nodes [S1].

#### 4. Pose Optimization (Hierarchical)
1.  Optimize pose residuals $\delta P_{ts} \in \mathfrak{se}(3)$ for ego-vehicle poses and $\delta \xi_{ot} \in \mathfrak{se}(2)$ for object poses [S1].
2.  Update ego-vehicle pose: $\hat{P}_{ts} = \text{expmap}(\delta P_{ts}) P_{ts}$ [S1].
3.  Update object pose: $\hat{\xi}_{ot} = \text{expmap}(\delta \xi_{ot})_{SE(2) \to SE(3)} \xi_{ot}$ [S1].
    *   Object pose residuals are constrained to $\mathfrak{se}(2)$ (ground plane motion) and mapped to $SE(3)$ [S1].
4.  Keep camera extrinsics $T_c$ fixed [S1].

#### 5. Loss Computation
Total loss $\mathcal{L}$ is the sum of:
$$ \mathcal{L} = \sum_{(r,t,s) \in \mathcal{R}} \left( \mathcal{L}_{rgb} + \lambda_{dist} \mathcal{L}_{dist} + \lambda_{prop} \mathcal{L}_{prop} + \lambda_{dep} \mathcal{L}_{dep} + \lambda_{entr} \mathcal{L}_{entr} \right) $$
[S1]

*   **Photometric Loss:** $\mathcal{L}_{rgb}(r, t, s) = \| C(r, t, s) - \hat{C}(r, t, s) \|_2^2$ [S1].
*   **Expected Depth Loss:** $\mathcal{L}_{dep}(r, t, s) = \| D(r, t, s) - \hat{D}(r, t, s) \|_2^2$, where $\hat{D}(r, t, s) = \int_{u_{n}}^{u_{f}} u U(u) \sigma(r(u), t, s) du$ [S1].
*   **Entropy Regularization:** Encourages separation between $\phi$ and $\psi$ densities within bounding boxes:
    $$ \mathcal{L}_{entr}(r, t, s) = \int_{u_{n}}^{u_{f}} H\left( \frac{\sigma_\psi(r(u), t, s)}{\sigma_\phi(r(u), s) + \sigma_\psi(r(u), t, s)} \right) du $$
    where $H(\cdot)$ is Shannon entropy [S1].
*   **Distillation/Proposal Loss:** $\mathcal{L}_{dist}$ and $\mathcal{L}_{prop}$ follow the method in [2] (Instant-NGP/NeRF), supervising $\sigma_{prop}$ with $\sigma_\phi$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_basis_function(t, num_frequencies=10):
    """1D basis function of sines and cosines with linearly increasing frequencies at log-scale [S1]."""
    frequencies = np.logspace(0, np.log10(2**num_frequencies), num_frequencies)
    t_expanded = t[:, np.newaxis] * frequencies[np.newaxis, :]
    return np.concatenate([np.sin(t_expanded), np.cos(t_expanded)], axis=1)

def contract_space(x, bounds):
    """Contract unbounded scene space into a unit cube using LiDAR/ego-vehicle bounds [S1]."""
    x_center = (bounds.min + bounds.max) / 2
    x_scale = (bounds.max - bounds.min) / 2
    return (x - x_center) / x_scale

def spherical_harmonics_encoding(d, degree=3):
    """Standard NeRF spherical harmonics encoding [G]."""
    # Degree 3 yields 16 coefficients
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    c0 = np.full_like(x, 0.282095)
    c1 = 0.488603 * y
    c2 = 1.092548 * x * y
    c3 = 0.488603 * z
    c4 = 0.315392 * (3 * z**2 - 1)
    c5 = -1.092548 * x * z
    c6 = 0.546274 * (x**2 - y**2)
    c7 = -1.092548 * y * z
    c8 = 0.946175 * x * z**2
    c9 = -0.590044 * y * (3 * x**2 - y**2)
    c10 = 2.890611 * x * y * z
    c11 = -0.459894 * y * (4 * z**2 - 6)
    c12 = 0.373177 * (5 * z**3 - 3 * z)
    c13 = 1.445306 * z * (4 * z**2 - 3)
    c14 = -0.590044 * x * (x**2 - 3 * y**2)
    c15 = 0.1092548 * x * y * (x**2 - y**2)
    return np.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15], axis=-1)

def positional_encoding(x, num_frequencies=10):
    """Standard NeRF positional encoding [G]."""
    frequencies = 2.0 ** np.arange(num_frequencies)
    x_expanded = x[:, np.newaxis, :] * frequencies[np.newaxis, :]
    return np.concatenate([np.sin(x_expanded), np.cos(x_expanded)], axis=-1)

def distill_static_density(x, d, omega_st, hash_grid, mlp_sigma_phi):
    """Proposal density distilled from static density sigma_phi [G]."""
    fx = hash_grid.query(x)
    _, sigma_phi = mlp_sigma_phi(fx)
    return sigma_phi

def composite_sample(ray_origin, ray_direction, sigma_prop, dynamic_nodes, u_in, u_out, num_samples=64):
    """Two-pass composite sampling: uniform then inverse transform [S1]."""
    # Pass 1: Uniform sampling
    u_uniform = np.linspace(0.0, 1.0, num_samples)
    # Pass 2: Inverse transform sampling based on CDF F(u) = 1 - U(u)
    # U(u) = exp(-int_{u_in}^u sigma(u') du')
    # Simplified implementation for demonstration
    u_inv = np.sort(np.random.uniform(0.0, 1.0, num_samples))
    samples = np.concatenate([u_uniform, u_inv])
    return samples

def compute_se3_residual(loss_grad):
    """Compute se(3) residual from loss gradients [G]."""
    # Placeholder for gradient-based optimization step
    return np.zeros(6)

def expmap_se3(delta):
    """Exponential map from se(3) to SE(3) [G]."""
    w = delta[:3]
    v = delta[3:]
    theta = np.linalg.norm(w)
    if theta < 1e-8:
        R = np.eye(3)
        t = v
    else:
        w_hat = np.array([[0, -w[2], w[1]],
                          [w[2], 0, -w[0]],
                          [-w[1], w[0], 0]])
        R = np.eye(3) + np.sin(theta) * w_hat + (1 - np.cos(theta)) * (w_hat @ w_hat)
        # V matrix approximation for small theta
        V = np.eye(3) + (1 - np.cos(theta)) / (theta**2) * w_hat + (theta - np.sin(theta)) / (theta**3) * (w_hat @ w_hat)
        t = V @ v
    return np.vstack([np.hstack([R, t[:, np.newaxis]]), np.array([0, 0, 0, 1])])

def compute_se2_residual(loss_grad):
    """Compute se(2) residual from loss gradients [G]."""
    return np.zeros(3)

def expmap_se2_to_se3(delta):
    """Map se(2) residual to SE(3) for ground-plane motion [G]."""
    # se(2) corresponds to translation in x, y and rotation around z
    delta_se3 = np.zeros(6)
    delta_se3[:2] = delta[:2]  # tx, ty
    delta_se3[5] = delta[2]    # rz
    return expmap_se3(delta_se3)

def ray_box_intersection(ray_origin, ray_direction, box_min, box_max):
    """Compute entry (u_in) and exit (u_out) of ray with AABB."""
    t_min = (box_min - ray_origin) / ray_direction
    t_max = (box_max - ray_origin) / ray_direction
    t_enter = np.maximum(t_min, t_max).min()
    t_exit = np.minimum(t_min, t_max).max()
    if t_enter > t_exit or t_exit < 0:
        return None, None
    return t_enter, t_exit

def render_ray(ray_params, graph, time_t, sequence_s, hash_grid, models):
    """Render a single ray using the Multi-Level Neural Scene Graph [S1]."""
    P_ts = graph.get_pose(sequence_s, time_t)
    T_c = graph.camera_calibration
    
    o_global = P_ts.R @ T_c.t + P_ts.t
    d_cam = ray_params.direction_in_cam
    d_global = P_ts.R @ T_c.R @ d_cam
    d_global = d_global / np.linalg.norm(d_global)
    
    dynamic_nodes = graph.get_dynamic_nodes(sequence_s, time_t)
    sigma_prop = distill_static_density(ray_params, sequence_s, hash_grid, models['mlp_sigma_phi'])
    
    # Composite sampling
    u_samples = composite_sample(o_global, d_global, sigma_prop, dynamic_nodes, 0.0, 1.0)
    
    sigma_total = 0.0
    color_total = np.zeros(3)
    T = 1.0
    
    for u in u_samples:
        x_global = o_global + u * d_global
        x_contracted = contract_space(x_global, graph.bounds)
        
        sigma_phi, c_phi = evaluate_static_field(
            x_contracted, d_global, 
            graph.get_sequence_latent(sequence_s, time_t),
            hash_grid, models['mlp_sigma_phi'], models['mlp_c_phi'], models['mlp_G']
        )
        
        sigma_psi = 0.0
        c_psi = np.zeros(3)
        
        for node in dynamic_nodes:
            xi_ot = graph.get_object_pose(node, time_t)
            # Transform to local object frame: (P_ts xi_ot)^-1 I_3 (1/max(s_o))
            local_transform = np.linalg.inv(P_ts @ xi_ot)
            local_x = (local_transform @ np.append(x_global, 1.0))[:3] / node.max_size
            local_d = (local_transform[:3, :3] @ d_global)
            
            u_in, u_out = ray_box_intersection(local_x, local_d, node.box_min, node.box_max)
            
            if u_in is not None and u_in <= u <= u_out:
                sigma_psi, c_psi = evaluate_dynamic_field(
                    local_x, local_d,
                    node.latent_vector,
                    graph.get_sequence_latent(sequence_s, time_t),
                    models['mlp_sigma_psi'], models['mlp_c_psi']
                )
                break
        
        # Composite rendering
        sigma = sigma_phi + sigma_psi
        if sigma > 1e-8:
            c = (sigma_phi * c_phi + sigma_psi * c_psi) / sigma
        else:
            c = np.zeros(3)
            
        alpha = 1.0 - np.exp(-sigma * 0.01) # u_step approximated as constant for uniform sampling
        color_total += T * alpha * c
        T *= (1.0 - alpha)
        
    return color_total

def optimize_pose_residuals(graph, loss_gradients):
    """Hierarchical pose optimization [S1]."""
    delta_P_ts = compute_se3_residual(loss_gradients)
    P_ts_new = expmap_se3(delta_P_ts) @ graph.get_pose('ego_vehicle')
    graph.set_pose('ego_vehicle', P_ts_new)
    
    for node in graph.dynamic_nodes:
        delta_xi_ot = compute_se2_residual(loss_gradients)
        xi_ot_new = expmap_se2_to_se3(delta_xi_ot) @ graph.get_object_pose(node)
        graph.set_object_pose(node, xi_ot_new)
```

### Edge Cases and Pitfalls
*   **Dynamic Node Boundary:** When computing composite rendering, $\sigma_\psi$ must be set to zero if the sampling location $r(u)$ does not lie within the 3D bounding box of a dynamic node [S1].
*   **Coordinate Transformation:** The transformation of 3D position $x$ and viewing direction $d$ into the local object coordinate frame uses $(P_{ts} \xi_{ot})^{-1} I_3 (1/\max(s_o))$ [S1].
*   **Pose Constraints:** Object pose residuals are constrained to $\mathfrak{se}(2)$ (ground plane motion), assuming objects are upright [S1].
*   **Time Normalization:** Time $t$ must be normalized to $[-1, 1]$ using the maximum sequence length to ensure the basis function $F(t)$ operates correctly [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Disentangles static and dynamic components, allowing for better generalization across sequences and objects [S1]. Handles appearance variations (e.g., auto-exposure) and transient geometry (e.g., tree leaves) via sequence-level latents [S1]. Efficient rendering via composite sampling and space contraction [S1].
*   **Limitations:** Complexity increases with the number of dynamic objects and sequences [S1].
*   **When to Use:** Suitable for dynamic urban environments with multiple sequences, moving objects, and appearance variations [S1].
*   **When Not to Use:** Static scenes or scenes with very few dynamic objects may not benefit from the complexity of the graph structure [S1].

## Background
*   **Origin:** Multi-Level Neural Scene Graphs were introduced in "Multi-Level Neural Scene Graphs for Dynamic Urban Environments" (CVPR 2024) [S1].
*   **Development:** The method builds upon previous work in neural radiance fields (NeRF) and dynamic scene representations, incorporating ideas from hash grids, pose optimization, and composite sampling [S1].
*   **Usage:** Designed for novel view synthesis in dynamic urban environments, leveraging LiDAR and camera data [S1].

## Sources

[S1] Multi-Level Neural Scene Graphs for Dynamic Urban Environments, https://doi.org/10.1109/cvpr52733.2024.01996, fetched 2026-10-29
