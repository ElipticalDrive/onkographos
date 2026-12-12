# Neural Scene Graph

Also called: NSG

## Overview
Neural Scene Graph (NSG) is a hierarchical scene representation that decomposes dynamic scenes into static and dynamic components without additional supervision, representing each object as an individual node [S1]. It solves the temporal inconsistency and ghosting artifacts inherent in single-representation methods like SRNs and NeRF by reconstructing objects individually, thereby improving temporal consistency and enabling novel view synthesis with physically accurate shadows and reflections [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Camera intrinsics $K \in \mathbb{R}^{3 \times 3}$, camera-to-world transformation $T_c^W$, a set of training images with ground truth pixel colors, and 3D tracking data providing object poses $p_o$ and bounding box dimensions $s_o = [L_o, H_o, W_o]$ [S1].
*   **Outputs:** Rendered image pixel colors $\hat{C}(r)$ for rays $r$ generated from the camera [S1].

**Data Structures**
The scene is defined as a directed acyclic graph $S = (W, C, F, L, E)$ [S1]:
*   $C$: Leaf node representing the camera and its intrinsics $K$ [S1].
*   $F$: Leaf nodes representing representation models. This set includes the static background model $F_{\theta_{bckg}}$ and dynamic object models $F_{\theta_c}$ [S1].
*   $L$: Leaf nodes assigning latent object codes $l_o$ to each representation leaf node [S1].
*   $E$: Edges defining the hierarchy, including transformations $T_o$ and scaling $S_o$ [S1].
*   $W$: Implicitly defined by the graph structure and weights [S1].

**Parameters**
*   $N_s$: Number of planes for static background sampling. Typical value: 6 [S1].
*   $N_d$: Number of sampling points per dynamic object. Typical value: 7 [S1].
*   $\sigma$: Standard deviation for the spherical covariance prior distribution over latent codes [S1].
*   $\gamma(\cdot)$: Fourier feature mapping function applied to low-dimensional inputs [S1].

**Algorithm Steps**

1.  **Graph Construction:** Define the scene graph $S$ [S1]. For the static background, create a node with weights $\theta_{bckg}$ [S1]. For each dynamic object $o$ of class $c$, create a node with shared weights $\theta_c$ and a unique latent code $l_o$ [S1]. Compute the scaling matrix $S_o = \text{diag}(1/s_o)$ and transformation matrix $T_o$ from tracking data [S1].
2.  **Ray Generation:** For each pixel in the image of size $H \times W$, generate a ray $r = o + td$ using the camera intrinsics $K$ and transformation $T_c^W$ [S1].
3.  **Static Background Sampling:** Define $N_s$ planes parallel to the initial camera pose $T_{c,0}^W$, equispaced between near clip $d_n$ and far clip $d_f$ [S1]. Calculate intersections $\{t_i\}_{i=1}^{N_s}$ of ray $r$ with these planes [S1]. For each intersection $t_i$, compute the global point $x = r(t_i)$ [S1]. Compute density $\sigma(x)$ and intermediate feature $y(x)$ using the first stage of the background model: $[\sigma(x), y(x)] = F_{\theta_{bckg},1}(\gamma_x(x), l_o)$ [S1]. Compute color $c(x)$ using the second stage: $c(x) = F_{\theta_{bckg},2}(\gamma_d(d), y(x))$ [S1].
4.  **Dynamic Object Intersection:** For each dynamic object node, translate the ray to the object's local frame [S1]. The transformation from global frame $F_W$ to local object frame $F_o$ is $x_o = S_o T_o x$ [S1]. Perform an Axis-Aligned Bounding Box (AABB) ray intersection test in the local frame to find entrance and exit points $(t_{o,1}, t_{o,N_d})$ [S1].
5.  **Dynamic Object Sampling:** Sample $N_d$ equidistant quadrature points between the entrance and exit points: $t_{o,n} = t_{o,1} + \frac{n-1}{N_d-1}(t_{o,N_d} - t_{o,1}), \quad n \in [1, N_d]$ [S1]. For each sample $t_{o,n}$, compute the local point $x_o = r(t_{o,n})$ in the global frame (or transform appropriately) and local direction $d_o$ [S1]. Compute color and density using the dynamic object model [S1]. The pose $p_o$ is included in the color prediction but not density to ensure volumetric consistency [S1]: $[c(x_o), \sigma(x_o)] = F_{\theta_c}(l_o, p_o, x_o, d_o)$ [S1].
6.  **Integration:** Order all sampling points and model outputs along the ray $r(t)$ such that $t_{i-1} < t_i$ [S1]. Compute the transmitted color $\hat{C}(r)$ using numerical quadrature: $\hat{C}(r) = \sum_{i=1}^{N_s + m_j N_d} T_i \alpha_i c_i$, where $T_i = \exp\left(-\sum_{k=1}^{i-1} \sigma_k \delta_k\right)$, $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, and $\delta_i = t_{i+1} - t_i$ [S1].
7.  **Optimization:** Minimize the loss function over a batch of rays $R$: $L = \sum_{r \in R} \|\hat{C}(r) - C(r)\|_2^2 + \frac{1}{2\sigma^2} \|z\|_2^2$, where $C(r)$ is the ground truth color and $z$ represents the latent codes [S1]. Backpropagate gradients to each trainable node in $L$ and $F$ intersecting with the rays in $R$ [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fourier_encoding(x, freq_bands=10):
    """Standard Fourier feature mapping [G]."""
    scales = 2.0 ** np.arange(freq_bands) * np.pi
    x_scaled = np.concatenate([x * s for s in scales], axis=-1)
    return np.concatenate([x, np.sin(x_scaled), np.cos(x_scaled)], axis=-1)

def ray_plane_intersection(ray_origin, ray_direction, camera_forward, camera_origin, dn, df, Ns):
    """Intersect ray with Ns planes parallel to the initial camera pose, equispaced between dn and df [S1]."""
    step = (df - dn) / (Ns - 1) if Ns > 1 else 0
    plane_distances = np.linspace(dn, df, Ns)
    # Planes are located at camera_origin + d * camera_forward
    # Solve: ray_origin + t * ray_direction = camera_origin + d * camera_forward
    # Dot both sides with camera_forward (assuming unit vectors)
    t_vals = (plane_distances - np.dot(ray_origin - camera_origin, camera_forward)) / np.dot(ray_direction, camera_forward)
    return np.sort(t_vals[t_vals > 0])

def aabb_ray_intersection(ray_origin, ray_direction, bbox_min, bbox_max):
    """Slab method for AABB intersection [G]. Returns (t_entry, t_exit) or None."""
    t_min = (bbox_min - ray_origin) / ray_direction
    t_max = (bbox_max - ray_origin) / ray_direction
    t_entry = np.maximum(t_min, t_max).min()
    t_exit = np.minimum(t_min, t_max).max()
    if t_entry > t_exit or t_exit < 0:
        return None
    return t_entry, t_exit

def neural_radiance_field_background(x_global, direction, latent_code, model_bckg):
    """Background node function [S1]."""
    gamma_x = fourier_encoding(x_global)
    gamma_d = fourier_encoding(direction)
    y, sigma = model_bckg.stage1(gamma_x, latent_code)
    c = model_bckg.stage2(gamma_d, y)
    return sigma, c

def neural_radiance_field_dynamic(x_local, direction_local, pose, latent_code, model_obj):
    """Dynamic object node function [S1]. Pose affects color, not density."""
    gamma_x = fourier_encoding(x_local)
    gamma_d = fourier_encoding(direction_local)
    gamma_p = fourier_encoding(pose)
    # Density depends only on x and latent code
    y, sigma = model_obj.stage1(gamma_x, latent_code)
    # Color depends on direction, y, and pose
    c = model_obj.stage2(gamma_d, y, gamma_p)
    return sigma, c

def render_scene_graph(scene_graph, camera_intrinsics, camera_transform, images, optimizer):
    """Main training loop [S1]."""
    N_s = 6
    N_d = 7
    num_iterations = 350000  # [S1]
    camera_forward = camera_transform[:3, 2]
    camera_origin = camera_transform[:3, 3]

    for iteration in range(num_iterations):
        total_loss = 0.0
        optimizer.zero_grad()

        rays = []
        H, W = images.shape[:2]
        for i in range(H):
            for j in range(W):
                # Unproject pixel to ray direction
                uv = np.array([j, i, 1.0])
                ray_dir = np.linalg.inv(camera_intrinsics) @ uv
                ray_dir = camera_transform[:3, :3] @ ray_dir
                ray_dir /= np.linalg.norm(ray_dir)
                rays.append((camera_origin, ray_dir, i, j))

        for ray_origin, ray_direction, pi, pj in rays:
            # 1. Static Background Sampling
            t_static = ray_plane_intersection(ray_origin, ray_direction, camera_forward,
                                              camera_origin, scene_graph.dn, scene_graph.df, N_s)
            static_points = []
            for t in t_static:
                x = ray_origin + t * ray_direction
                sigma, c = neural_radiance_field_background(x, ray_direction, scene_graph.background_latent, scene_graph.bckg_model)
                static_points.append((t, sigma, c))

            # 2. Dynamic Object Sampling
            dynamic_points = []
            for obj_node in scene_graph.dynamic_nodes:
                # Transform ray to object local frame: x_o = S_o T_o x [S1]
                origin_local = obj_node.S @ obj_node.T @ ray_origin
                direction_local = obj_node.S @ obj_node.T @ ray_direction
                direction_local /= np.linalg.norm(direction_local)

                hit = aabb_ray_intersection(origin_local, direction_local, obj_node.bbox_min, obj_node.bbox_max)

                if hit:
                    t_entry, t_exit = hit
                    for n in range(1, N_d + 1):
                        t_local = t_entry + (n - 1) / (N_d - 1) * (t_exit - t_entry)
                        x_local = origin_local + t_local * direction_local
                        # Transform back to global to find t on original ray
                        x_global = np.linalg.inv(obj_node.S @ obj_node.T) @ x_local
                        t_global = np.dot(x_global - ray_origin, ray_direction)

                        sigma, c = neural_radiance_field_dynamic(x_local, direction_local, obj_node.pose, obj_node.latent, obj_node.model)
                        dynamic_points.append((t_global, sigma, c))

            # 3. Integration
            all_points = static_points + dynamic_points
            all_points.sort(key=lambda p: p[0])

            accumulated_transmittance = 1.0
            color = np.zeros(3)

            for i, (t, sigma, c) in enumerate(all_points):
                delta = all_points[i+1][0] - t if i + 1 < len(all_points) else 0.1
                alpha = 1.0 - np.exp(-sigma * delta)
                color += accumulated_transmittance * alpha * c
                accumulated_transmittance *= (1 - alpha)

            gt_color = images[pi, pj]
            pixel_loss = np.sum((color - gt_color)**2)
            total_loss += pixel_loss

            latent_loss = np.sum([np.sum(l**2) for l in scene_graph.latents]) / (2 * scene_graph.sigma**2)
            total_loss += latent_loss

            # Conceptual gradient update
            # loss.backward()
        optimizer.step()
```

## Subtopics

### [Neural Scene Graph Representation and Rendering](14688-neural-scene-graph-representation-and-rendering.md)
Neural Scene Graph Representation and Rendering is a hierarchical scene representation that decomposes dynamic scenes into static and dynamic components without additional supervision, representing each object as an individual node. It solves the temporal inconsistency and ghosting artifacts inherent in single-representation methods like SRNs and NeRF by reconstructing objects individually, thereby improving temporal consistency and enabling novel view synthesis with physically accurate shadows and reflections.

## Operating characteristics
*   **Time Complexity:** Rendering is efficient due to sparse sampling [S1]. The static background uses $N_s$ planes (typically 6) instead of volumetric marching, and dynamic objects use $N_d$ points (typically 7) per object [S1].
*   **Memory Complexity:** Depends on the number of objects and the size of the neural networks [S1]. Latent codes are stored per object [S1].
*   **Measured Performance:** Optimization for a scene takes about a full day or 350k iterations to converge on a single NVIDIA TITAN Xp GPU [S1].
*   **Strengths:** Improves temporal consistency, enables physically accurate shadows and reflections, and allows for novel view synthesis of dynamic scenes [S1].
*   **Limitations:** Requires 3D tracking data for object poses and bounding boxes [S1]. Not limited to automotive datasets but primarily evaluated on KITTI and Virtual KITTI 2 [S1].
*   **When to use:** Dynamic scene reconstruction and novel view synthesis where temporal consistency is critical [S1].
*   **When not to use:** Static scenes where simpler NeRF variants may suffice, or scenes without reliable tracking data [S1].

## Background
Neural Scene Graphs were introduced in the paper "Neural Scene Graphs for Dynamic Scenes" [S1]. The method builds on prior work in neural radiance fields and sparse plane representations [S1]. It is used on automotive datasets like KITTI and Virtual KITTI 2 for dynamic scene reconstruction and novel view synthesis [S1].

## Sources
[S1] Neural Scene Graphs for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.00288, fetched 2026-10-26
