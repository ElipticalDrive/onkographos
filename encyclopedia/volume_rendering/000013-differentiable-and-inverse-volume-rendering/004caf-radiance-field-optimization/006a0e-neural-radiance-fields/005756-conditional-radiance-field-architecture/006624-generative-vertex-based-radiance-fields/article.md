# Generative Vertex-based Radiance Fields

Also called: VeRi3D, Vertex-based Radiance Fields

## Overview
VeRi3D is a generative radiance field method that maps 3D points to color and density using the $K$ nearest SMPL vertices and their local coordinate systems, enabling free control over camera pose, human pose, shape, and part-level editing [S1]. It differs from surface-based warping methods (which suffer from ghosting artifacts due to inaccurate mapping) and blend-weight-field methods (which struggle to generalize to out-of-distribution poses) by using fixed SMPL skinning weights and individual local coordinate systems for each point [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Noise vector $z \sim \mathcal{N}(0,1)$, camera pose $\xi \sim p_\xi$, human pose $\theta$, human shape $\beta$, and a 3D point $x_w$ in the observation space [S1].
*   **Outputs:** RGB color $c \in \mathbb{R}^3$ and density $\sigma \in \mathbb{R}^+$ for the point, which are volume-rendered into an image of size $H \times W$ [S1].

**Data Structures:**
*   **SMPL Vertices ($V_w$):** A set of $M$ vertices in the observation space, parameterized by pose $\theta$ and shape $\beta$ [S1].
*   **Local Coordinate System ($T^l_{wk}$):** For each vertex $v_k$, a $4 \times 4$ transformation matrix defining a local frame [S1].
*   **Vertex Features ($f_k$):** A feature vector of dimension $L_F$ associated with each vertex $v_k$ [S1].
*   **Local Coordinate Vector ($x_l$):** A vector of length 7 containing aggregated local geometric information [S1].

**Numbered Steps:**

1.  **Vertex Feature Generation:** Project the $M$ SMPL vertices $V \in \mathbb{R}^{M \times 3}$ to a 2D UV map [S1]. Generate a 2D feature map $F \in \mathbb{R}^{H_F \times W_F \times L_F}$ using a 2D CNN $G_{\theta}^{2D}$ conditioned on noise $z$ [S1]. Typical dimensions are $H_F=256, W_F=256, L_F=64$ [S1]. Query the feature $f_k \in \mathbb{R}^{L_F}$ for each vertex $v_k$ using bilinear interpolation on $F$ [S1].
2.  **Local Coordinate System Definition:** Define a fixed local coordinate system $\bar{T}^l_{wk}$ under the T-pose for each vertex [S1]. The origin is the vertex position $\bar{v}^k_w$ in T-pose [S1]. The Z-axis is the vertex normal (weighted average of face normals) [S1]. The X-axis is the cross product of the Z-axis and $[0,0,1]^T$ [S1]. The Y-axis is the cross product of the X-axis and Z-axis [S1]. Transform $\bar{T}^l_{wk}$ to the current pose $T^l_{wk}$ using linear blend skinning: $T^l_{wk} = \sum_{p=1}^{P} W(\bar{v}^k_w) G_p(\theta) \bar{T}^l_{wk}$, where $P$ is the number of SMPL parts, $W(\bar{v}^k_w)$ are skinning weights, and $G_p(\theta) \in SE(3)$ is the transformation matrix for part $p$ [S1].
3.  **Point Sampling and Neighbor Retrieval:** Sample a ray based on camera pose $\xi$ [S1]. Sample $N$ points $x^w_i$ along the ray in the observation space [S1]. For each point $x^w_i$, retrieve its $K$ nearest neighbors $\{v_k\}_{k=1}^K$ from the set of $M$ SMPL vertices $V_w$ [S1].
4.  **Local Coordinate Transformation:** For each neighbor $v_k$, transform the 3D point $x^w_i$ to the vertex's local coordinate system: $x^l_{ik} = (T^l_{wk})^{-1} x^w_i = T^l_{wk} x^w_i$, where $x^l_{ik} \in \mathbb{R}^3$ is the local coordinate [S1].
5.  **Aggregation of Local Coordinates:** Compute the local coordinate vector $x_l \in \mathbb{R}^7$ to be order-invariant with respect to the $K$ neighbors [S1]. Average the directions of $\{x^l_{ik}\}_{k=1}^K$ (3 dimensions) [S1]. Compute statistics (min, max, mean, variance) of the norms $\|x^l_{ik}\|$ (4 dimensions) [S1]. Concatenate the 3-dimensional averaged directions and 4-dimensional norm statistics to form $x_l$ [S1].
6.  **Aggregation of Vertex Features:** Combine the weighted feature vectors $\{f_k\}$ of the $K$ neighbors using inverse-distance weights $p_k$ widely used in scattered data interpolation [S1]. Compute the accumulated feature $\bar{f}$ (dimension $L_F$) [S1].
7.  **Color and Density Prediction:** Apply positional encoding $\gamma(\cdot)$ to $x_l$ [S1]. Pass $\bar{f}$ and $\gamma(x_l)$ through an MLP $G_{\theta}^{3D}$: $(c_i, \sigma_i) = G_{\theta}^{3D}(\bar{f}, \gamma(x_l))$, where $c_i \in \mathbb{R}^3$ and $\sigma_i \in \mathbb{R}^+$ [S1].
8.  **Volume Rendering:** Render the pixel color $c$ from the sampled points $\{(c_i, \sigma_i)\}_{i=1}^N$: $c = \sum_{i=1}^{N} T_i \alpha_i c_i$, $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$, $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, where $\delta_i$ is the distance interval between adjacent sample points [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(x, num_freq_bands=6):
    # Standard sine/cosine positional encoding [G]
    freq_bands = 2.0 ** np.linspace(0, num_freq_bands - 1, num_freq_bands)
    out = []
    for freq in freq_bands:
        out.append(np.sin(x * freq))
        out.append(np.cos(x * freq))
    return np.concatenate(out, axis=-1)

def bilinear_interpolate(feature_map, uv_coords):
    # Standard bilinear interpolation on a 2D grid [G]
    h, w, c = feature_map.shape
    u = uv_coords[:, 0] * (w - 1)
    v = uv_coords[:, 1] * (h - 1)
    u0, u1 = np.floor(u).astype(int), np.ceil(u).astype(int)
    v0, v1 = np.floor(v).astype(int), np.ceil(v).astype(int)
    u0 = np.clip(u0, 0, w - 2)
    u1 = np.clip(u1, 0, w - 1)
    v0 = np.clip(v0, 0, h - 2)
    v1 = np.clip(v1, 0, h - 1)
    f00 = feature_map[v0, u0, :]
    f01 = feature_map[v0, u1, :]
    f10 = feature_map[v1, u0, :]
    f11 = feature_map[v1, u1, :]
    w_u = u - u0
    w_v = v - v0
    return ((1 - w_u) * (1 - w_v) * f00 + w_u * (1 - w_v) * f01 + 
            (1 - w_u) * w_v * f10 + w_u * w_v * f11)

def compute_vertex_normal(vertices, face_indices):
    # Weighted average of face normals [G]
    v0 = vertices[face_indices[:, 0]]
    v1 = vertices[face_indices[:, 1]]
    v2 = vertices[face_indices[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(vertices)
    for i in range(3):
        normals += np.bincount(face_indices[:, i], weights=face_normals, minlength=vertices.shape[0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return normals / norms

def sample_points_along_ray(origin, direction, n_samples, near_plane, far_plane):
    # Linear spacing along ray [G]
    t = np.linspace(near_plane, far_plane, n_samples)
    return origin + t[:, np.newaxis] * direction

def find_k_nearest_neighbors(point, vertices, k):
    # Brute force KNN [G]
    dists = np.linalg.norm(vertices - point, axis=1)
    return np.argsort(dists)[:k]

def generate_vertex_features(smpl_vertices, face_indices, noise_z, cnn_generator):
    # [G] Standard UV coordinate extraction from mesh topology
    uv_coords = np.random.rand(smpl_vertices.shape[0], 2) # Placeholder for actual UV map
    feature_map = cnn_generator(noise_z)
    return bilinear_interpolate(feature_map, uv_coords)

def build_local_coordinate_systems(smpl_vertices_tpose, face_indices, skinning_weights, part_transforms):
    M = smpl_vertices_tpose.shape[0]
    P = len(part_transforms)
    local_transforms = np.zeros((M, 4, 4))
    normals = compute_vertex_normal(smpl_vertices_tpose, face_indices)
    up = np.array([0, 0, 1])
    for k in range(M):
        origin = smpl_vertices_tpose[k]
        z_axis = normals[k]
        x_axis = np.cross(z_axis, up)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1, 0, 0])
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R_bar = np.column_stack([x_axis, y_axis, z_axis])
        T_bar = np.eye(4)
        T_bar[:3, :3] = R_bar
        T_bar[:3, 3] = origin
        T_lwk = np.zeros((4, 4))
        for p in range(P):
            T_lwk += skinning_weights[k, p] @ part_transforms[p] @ T_bar
        local_transforms[k] = T_lwk
    return local_transforms

def render_image(camera_origin, camera_directions, noise_z, pose_params, shape_params,
                 cnn_generator, mlp_generator, smpl_model, H, W, N, K, near_plane, far_plane):
    vertex_features = generate_vertex_features(smpl_model.vertices_tpose, smpl_model.faces, noise_z, cnn_generator)
    smpl_vertices = smpl_model.get_vertices(pose_params, shape_params)
    local_transforms = build_local_coordinate_systems(smpl_model.vertices_tpose, smpl_model.faces,
                                                      smpl_model.skinning_weights,
                                                      smpl_model.get_part_transforms(pose_params))
    image = np.zeros((H, W, 3))
    for y in range(H):
        for x in range(W):
            ray_dir = camera_directions[y, x]
            points = sample_points_along_ray(camera_origin, ray_dir, N, near_plane, far_plane)
            T_i = 1.0
            pixel_color = np.zeros(3)
            for i, x_w in enumerate(points):
                k_indices = find_k_nearest_neighbors(x_w, smpl_vertices, K)
                k_vertices = smpl_vertices[k_indices]
                k_features = vertex_features[k_indices]
                local_coords = []
                norms = []
                for idx in k_indices:
                    T_lwk = local_transforms[idx]
                    x_w_h = np.append(x_w, 1.0)
                    x_l_k = T_lwk @ x_w_h
                    local_coords.append(x_l_k[:3])
                    norms.append(np.linalg.norm(x_l_k[:3]))
                directions = np.mean(local_coords, axis=0)
                directions /= (np.linalg.norm(directions) + 1e-6)
                norm_stats = np.array([np.min(norms), np.max(norms), np.mean(norms), np.var(norms)])
                x_l = np.concatenate([directions, norm_stats])
                dists = np.linalg.norm(k_vertices - x_w, axis=1)
                weights = 1.0 / (dists + 1e-6)
                weights /= np.sum(weights)
                f_bar = np.sum(weights[:, np.newaxis] * k_features, axis=0)
                c, sigma = mlp_generator(np.concatenate([f_bar, positional_encoding(x_l)]))
                delta = np.linalg.norm(x_w - points[i-1]) if i > 0 else (far_plane - near_plane) / N
                alpha = 1.0 - np.exp(-sigma * delta)
                pixel_color += T_i * alpha * c
                T_i *= (1.0 - alpha)
            image[y, x] = pixel_color
    return image
```

**Parameters:**
*   $K$: Number of nearest neighbors retrieved for each 3D point. Not given in the sources.
*   $N$: Number of sampling points on each ray. Not given in the sources.
*   $H, W$: Height and width of the output image. Not given in the sources.
*   $L_F$: Feature dimension. 64 [S1].
*   $H_F, W_F$: Feature map dimensions. 256 [S1].
*   $x_l$ length: 7 [S1].
*   $\lambda$: R1 regularization weight. Not given in the sources.
*   Part-level control PCA: Top 30 components with largest eigenvalues for each body part [S1].

**Edge Cases and Pitfalls:**
*   **Ghosting Artifacts:** Surface-based mapping can be inaccurate, causing unoccupied background points in observation space to map to occupied foreground points in canonical space, leading to ghosting [S1]. VeRi3D avoids this by using individual local coordinate systems [S1].
*   **Controllability:** Naive approaches generating articulated humans in observation space lack controllability [S1]. VeRi3D solves this by leveraging SMPL parameters [S1].
*   **Generalization:** Learned blend weight fields (e.g., ENARF) struggle to generalize to out-of-distribution poses [S1]. VeRi3D uses fixed SMPL skinning weights, improving generalization [S1].

## Operating characteristics
*   **Time Complexity:** The feature generation is performed once per image using a 2D CNN [S1]. For each pixel and each of the $N$ sample points, $K$ nearest neighbor searches and aggregations are performed [S1]. The complexity is roughly $O(H \cdot W \cdot N \cdot K \log M)$ or $O(H \cdot W \cdot N \cdot K)$ with spatial indexing, plus the cost of the 2D CNN and the final MLP evaluation [S1].
*   **Memory Complexity:** Requires storing $M$ vertex features and the SMPL mesh data [S1]. The 2D feature map size is $H_F \times W_F \times L_F$ [S1].
*   **Performance:** On DeepFashion (512x512), FID is 21.4, PCKh@0.5 is 0.991 [S1]. On Surreal (128x128), FID is 6.7, PCKh@0.5 is 0.984 [S1].
*   **Strengths:** Free control over pose, shape, and part-level editing; avoids ghosting artifacts; better generalization to novel poses compared to learned weight fields [S1].
*   **Limitations:** Relies on the accuracy of the SMPL model for vertex initialization [S1].

## Background
VeRi3D was proposed to bridge the gap between the full controllability of parametric human models (like SMPL) and the image fidelity of 3D-aware GANs [S1]. Previous methods either learned blend weight fields (which are hard to train and generalize poorly) or used surface-based warping (which causes ghosting artifacts) [S1]. VeRi3D was introduced in 2023 [S1]. It is used for generating photorealistic human images with free control over camera pose, human pose, shape, and part-level editing [S1].

## Sources
[S1] VeRi3D: Generative Vertex-based Radiance Fields for 3D Controllable Human Image Synthesis, https://doi.org/10.1109/iccv51070.2023.00825, fetched 2026-10-29
