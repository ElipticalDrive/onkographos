# NeurMiPs

Also called: NeurMiPs (Neural Mixture of Planar Experts), Neural Mixture of Planar Experts, Neural Mixture of Planar Experts for View Synthesis

## Overview
NeurMiPs represents a 3D scene as a mixture of $K$ learnable rectangular planar surfaces, where each surface acts as an independent expert predicting view-dependent color and transparency via a local neural radiance field [S1]. It alleviates the frontal-parallel limitation of Multi-Plane Imagery (MPI) while remaining efficient via ray-casting, and captures detailed textures on planar surfaces with sharp boundaries compared to NeRF [S1]. Voxel-based methods prune redundant voxels during training and cannot estimate appearances of unseen regions, whereas NeurMiPs represents geometry with multiple planes and generalizes better in view extrapolation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sparse 3D point cloud $\{x_i\}$ from Structure-from-Motion (SfM) [S1]; a set of training images with known camera poses [S1].
*   **Outputs:** Rendered pixel color $c(\mathbf{r})$ and expected depth $d(\mathbf{r})$ for a ray $\mathbf{r}$ [S1].

**Data Structures:**
1.  **Planar Expert Geometry ($s_k$):** A tuple for each expert $k \in \{1, \dots, K\}$ containing:
    *   $p_k \in \mathbb{R}^3$: Center coordinate of the rectangle [S1].
    *   $n_k \in \mathbb{R}^3$: Normalized 3D normal vector of the plane [S1].
    *   $u_k \in \mathbb{R}^3$: Normalized up vector defining the y-axis direction of the plane's local coordinate system [S1].
    *   $w_k, h_k \in \mathbb{R}$: Width and height of the rectangle [S1].
2.  **Student Radiance Field ($f_k$):** A Multi-Layer Perceptron (MLP) for each expert $k$ [S1].
    *   **Architecture:** Three fully-connected hidden layers with ReLU activation; final output layer with sigmoid activation [S1].
    *   **Input:** 3D coordinate $\mathbf{x}_k$ on the plane and normalized ray direction $\mathbf{d} \in S^2$ [S1]. The direction $\mathbf{d}$ is transformed into a higher-dimensional space using high-frequency positional encoding before entering the network [S1].
    *   **Output:** Color $\mathbf{c}_k \in \mathbb{R}^3$ and transparency $\alpha_k \in \mathbb{R}$ [S1].
3.  **Alpha Textures ($A_i$):** Optional pre-baked textures of size $w \times h$ for each plane $i$, storing view-independent alpha values for accelerated inference [S1].

**Numbered Steps:**

1.  **Plane Initialization:**
    Initialize plane parameters $\{s_k\}$ using the coarse 3D point cloud $\{x_i\}$ from SfM [S1]. Optimize the geometry parameters by minimizing the geometry loss $\mathcal{L}_g$:
    $$ \mathcal{L}_g = \sum_i \min_k d(\mathbf{x}_i, \mathbf{s}_k) + \lambda \sum_k (w_k h_k)^2 $$
    where $d(\mathbf{x}_i, \mathbf{s}_k)$ is the distance from point $\mathbf{x}_i$ to the closest rectangular surface $\mathbf{s}_k$, and $(w_k h_k)^2$ is an area regularization term to prevent arbitrarily large rectangles [S1]. $\lambda$ is a weighting factor [S1].

2.  **Teacher Model Training:**
    Train a large-capacity ordinary NeRF as the teacher model [S1]. Point sampling is conducted through NeurMiPs's ray-plane intersection [S1]. Jointly optimize the planar experts' geometric parameters and the teacher's weights using the total loss:
    $$ \mathcal{L}_{total} = \mathcal{L}_g + \mathcal{L}_c $$
    where $\mathcal{L}_c$ is the photometric loss [S1].

3.  **Distillation:**
    Distill knowledge from the teacher to the student experts ($f_k$) [S1]. For each planar expert, draw random points uniformly from its rectangle and random view directions from the half unit sphere [S1]. Update the student network parameters by minimizing the L2 loss between the teacher's output $(\mathbf{c}_{teacher}, \alpha_{teacher})$ and the student's output $(\mathbf{c}_k, \alpha_k)$ for both color and alpha values [S1].

4.  **Fine-Tuning:**
    Fix the plane parameters $\{s_k\}$ [S1]. Fine-tune the student radiance field models $f_k$ to improve rendering quality by minimizing the L2-photometric loss $\mathcal{L}_c$ between the rendered pixel color and the ground-truth color:
    $$ \mathcal{L}_c = \sum_{\mathbf{r}} \|c(\mathbf{r}) - c_{\text{gt}}(\mathbf{r})\|_2^2 $$
    [S1].

5.  **Ray-Plane Intersection:**
    For a ray $r = \{o, d\}$ (origin $o$, direction $d$) and plane $k$ (normal $n_k$, center $p_k$), compute the intersection point $x_k$:
    $$ x_k = o + \frac{(p_k - o) \cdot n_k}{d \cdot n_k} d $$
    Only keep rectangles that are actually intersected by the ray [S1].

6.  **Radiance Evaluation:**
    For each intersecting planar expert $k$, evaluate the neural radiance function $f_k$ using the intersection point coordinate $x_{p,k}$ and ray direction $d$ to output transparency $\alpha_k$ and color $c_k$ [S1].
    *Note: If Alpha Baking is enabled, retrieve $\alpha_k$ by bilinear interpolation from the baked texture $A_k$ instead of evaluating the network for alpha [S1].*

7.  **Alpha Composition:**
    Collect the set of point samples $\{x_j, c_j, \alpha_j\}$ from all intersecting experts [S1]. Sort the points from closest to furthest relative to the eye $o$ [S1]. Compute the final ray color:
    $$ c(\mathbf{r}) = \sum_j \left( \prod_{i}^{j-1} (1 - \alpha_i) \right) \alpha_j c_j $$
    [S1].

8.  **Early Ray Termination (Optional):**
    Avoid evaluating radiance for all intersecting rectangles if the accumulated transmittance $\prod (1 - \alpha_i)$ is close to zero [S1]. Re-normalize if the sum of alpha values is smaller than 1 [S1].

9.  **Depth Estimation (Optional):**
    Estimate expected depth $d(\mathbf{r})$ along the ray using alpha composition:
    $$ d(\mathbf{r}) = \sum_j \left( \prod_{i}^{j-1} (1 - \alpha_i) \right) \alpha_j t_j $$
    where $t_j$ is the depth (distance from origin) of sampled point $j$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def positional_encoding(v, num_freq_bands=6):
    """Standard NeRF positional encoding [G]."""
    scales = np.array([2**i for i in range(num_freq_bands)])
    xb = np.reshape((v * scales), (-1, num_freq_bands))
    emb = np.sin(xb)
    emb = np.concatenate((emb, np.cos(xb)), axis=-1)
    return emb

def bilinear_interpolate(texture, u, v):
    """Standard 2D bilinear interpolation [G]."""
    h, w = texture.shape
    u = np.clip(u * (w - 1), 0, w - 2)
    v = np.clip(v * (h - 1), 0, h - 2)
    u0, u1 = int(np.floor(u)), int(np.ceil(u))
    v0, v1 = int(np.floor(v)), int(np.ceil(v))
    w_u = u - u0
    w_v = v - v0
    val = (1 - w_u) * (1 - w_v) * texture[v0, u0] + \
          (1 - w_u) * w_v * texture[v1, u0] + \
          w_u * (1 - w_v) * texture[v0, u1] + \
          w_u * w_v * texture[v1, u1]
    return val

def ray_plane_intersection(ray_origin, ray_dir, plane_center, plane_normal):
    """
    Computes intersection of ray with infinite plane.
    Returns distance t along ray, or None if parallel/no intersection.
    """
    denom = np.dot(ray_dir, plane_normal)
    if np.isclose(denom, 0.0):
        return None
    t = np.dot(plane_center - ray_origin, plane_normal) / denom
    if t < 1e-6: # Intersection behind ray origin
        return None
    return t

def project_to_plane(point, plane_center, plane_normal, plane_up):
    """
    Projects 3D point to 2D coordinates on the plane.
    Assumes plane_up is orthogonal to plane_normal.
    """
    plane_right = np.cross(plane_normal, plane_up)
    plane_right = plane_right / np.linalg.norm(plane_right)
    v = point - plane_center
    x_coord = np.dot(v, plane_right)
    y_coord = np.dot(v, plane_up)
    return np.array([x_coord, y_coord])

def render_ray_neurmiips(ray_origin, ray_dir, planes, student_networks, use_alpha_baking, alpha_textures):
    """
    Renders a single ray using NeurMiPs.
    planes: List of dicts with keys 'center', 'normal', 'up', 'width', 'height'
    student_networks: List of MLP functions f_k [S1]
    use_alpha_baking: Boolean
    alpha_textures: List of 2D arrays (w x h) for baked alpha values [S1]
    """
    intersections = []
    
    # Step 5: Ray-Plane Intersection
    for k, plane in enumerate(planes):
        t = ray_plane_intersection(ray_origin, ray_dir, plane['center'], plane['normal'])
        if t is not None:
            intersection_point = ray_origin + t * ray_dir
            local_coords = project_to_plane(intersection_point, plane['center'], plane['normal'], plane['up'])
            half_w = plane['width'] / 2.0
            half_h = plane['height'] / 2.0
            if -half_w <= local_coords[0] <= half_w and -half_h <= local_coords[1] <= half_h:
                intersections.append({
                    'k': k,
                    't': t,
                    'local_coords': local_coords,
                    'point': intersection_point
                })
    
    # Sort by distance (closest to furthest)
    intersections.sort(key=lambda x: x['t'])
    
    accumulated_transmittance = 1.0
    final_color = np.zeros(3)
    
    # Step 6 & 7: Radiance Evaluation and Alpha Composition
    for item in intersections:
        k = item['k']
        local_coords = item['local_coords']
        input_coord = item['point']
        input_dir = ray_dir
        encoded_dir = positional_encoding(input_dir)
        
        # Student Network Evaluation
        color_raw, alpha_raw = student_networks[k](input_coord, encoded_dir)
        alpha = float(alpha_raw) if hasattr(alpha_raw, 'item') else float(alpha_raw)
        color = np.asarray(color_raw, dtype=np.float32)
        
        # Alpha Baking (Optional Optimization)
        if use_alpha_baking:
            h, w = alpha_textures[k].shape
            u = (local_coords[0] + planes[k]['width']/2) / planes[k]['width']
            v = (local_coords[1] + planes[k]['height']/2) / planes[k]['height']
            alpha = bilinear_interpolate(alpha_textures[k], u, v)
            
        # Early Ray Termination
        if accumulated_transmittance < 1e-4:
            break
            
        # Alpha Composition
        weight = accumulated_transmittance * alpha
        final_color += weight * color
        accumulated_transmittance *= (1 - alpha)
        
    # Re-normalize if sum of alpha values is smaller than 1 [S1]
    return final_color

def train_neurmiips(planes, student_networks, teacher_network, point_cloud, training_images, optimizer):
    """
    Training loop for NeurMiPs.
    """
    # Hyperparameters
    teacher_epochs = 6000
    distill_epochs = 1500
    finetune_epochs = 2500
    lr = 5e-4
    
    # Step 1: Plane Initialization
    # Optimize plane geometry parameters {s_k} using point cloud to minimize L_g [S1]
    # (Standard optimization step [G])
    
    # Step 2: Teacher Model Training
    # Train teacher NeRF. Point sampling conducted through NeurMiPs ray-plane intersection [S1]
    # Jointly optimize planar experts' geometric parameters and teacher weights using L_total = L_g + L_c [S1]
    # (Standard optimization step [G])
    
    # Step 3: Distillation
    # For each planar expert, draw random points uniformly from rectangle and random view directions from half unit sphere [S1]
    # Update student network parameters by minimizing L2 loss of alpha and color between teacher and student outputs [S1]
    # (Standard optimization step [G])
    
    # Step 4: Fine-Tuning
    # Fix plane parameters [S1]
    # Fine-tune student radiance field models to minimize L_c between rendered pixel color and ground-truth color [S1]
    # (Standard optimization step [G])
```

**Parameters:**
*   $K$: Number of planar experts. Typical values: 500 for Replica dataset, 1000 for Tanks & Temples dataset [S1].
*   Optimizer: Adam with learning rate $5 \times 10^{-4}$ [S1].
*   Training Epochs: Teacher model: 6,000 epochs; Distillation: 1,500 epochs; Fine-tuning: 2,500 epochs [S1].
*   $\lambda$: Weighting factor for area regularization in $\mathcal{L}_g$. Value not specified in sources [S1].

**Edge Cases and Pitfalls:**
*   **Finite Plane Size:** Planes may not cover all regions in extreme viewpoints, inducing higher depth error for scenes modeled by the background [S1]. This can be resolved by adopting multiple-layer boxes [S1].
*   **SfM Dependency:** The method relies heavily on SfM point clouds for plane initialization [S1]. If sparse point clouds are noisy or unavailable, performance degrades significantly [S1].
*   **Unbounded Scenes:** NeurMiPs currently cannot handle unbounded scenes natively [S1]. A solution involves incorporating techniques from NeRF++ to model background texture with non-Euclidean coordinates [S1].
*   **Alpha Baking Artifacts:** Texture baking accelerates rendering speed but increases memory consumption and causes a small rendering quality drop due to discretization of the continuous radiance field [S1]. Applying alpha baking directly during inference might also bring a minor rendering performance drop [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is efficient due to closed-form ray-plane intersection and the fact that each ray hits only a handful of planes [S1]. Custom CUDA kernels fuse network evaluation, allowing parallel rendering of all experts [S1].
*   **Memory Complexity:** Significantly lower memory footprint compared to voxel-based approaches (e.g., PlenOctrees, KiloNeRF) because it uses compact planar parameters and small MLPs [S1]. Alpha baking increases memory usage for textures [S1].
*   **Measured Performance:**
    *   **Replica Dataset:** Achieves 19.16 frames per second (FPS) on a single TITAN RTX using customized CUDA kernels [S1].
    *   **Tanks & Temples (Truck Scene):** Achieves 976 FPS at 1920x1080 resolution on a single RTX 3090 desktop using texture baking [S1].
    *   **Quality (Tanks & Temples):** PSNR 28.46, SSIM 0.908, LPIPS 0.089 [S1].
    *   **Quality (Replica):** PSNR 30.80, SSIM 0.900, LPIPS 0.088 [S1].
*   **Strengths:** More sample-efficient than volume rendering; better extrapolation than voxel-based methods; captures detailed textures on planar surfaces with sharp boundaries; avoids "fog-like" artifacts of NeRF and "stack-of-cards" effects of MPI [S1].
*   **Limitations:** Cannot handle unbounded scenes without modification; performance degrades with poor/no SfM data; finite plane size causes depth errors in extreme viewpoints [S1].

## Background
NeurMiPs (Neural Mixture of Planar Experts) was introduced in the paper "NeurMiPs: Neural Mixture of Planar Experts for View Synthesis" [S1]. It builds upon the success of neural radiance fields (NeRF) and multi-plane imagery (MPI), aiming to combine the geometric flexibility of neural rendering with the efficiency of explicit planar representations [S1]. The method was developed to address the limitations of existing approaches in view extrapolation [S1].

## Sources
[S1] NeurMiPs: Neural Mixture of Planar Experts for View Synthesis, https://doi.org/10.1109/cvpr52688.2022.01525, fetched 2026-10-26
