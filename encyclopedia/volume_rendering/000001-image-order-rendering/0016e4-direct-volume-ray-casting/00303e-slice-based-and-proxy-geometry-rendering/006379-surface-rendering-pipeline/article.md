# Surface Rendering Pipeline

Also called: Surface Oriented Rendering, Surface Rendering (R_so, Surface Rendering from Volume

## Overview
Surface rendering (also known as indirect volume rendering or surface-oriented rendering) computes the color and depth of a volumetric dataset by identifying a specific surface—typically an iso-surface where the scalar field equals a threshold value—and rendering that surface geometry [S3, S4, unofficial][S5]. Unlike direct volume rendering which integrates opacity along the entire ray, surface rendering stops at the first detected surface point, shading it with normals derived from the data gradient [S2, unofficial]. This approach exposes the discrete nature of the volume data (e.g., slice spacing terracing) rather than smoothing it out, making it distinct from volume rendering methods that integrate over slice spacing [S2, unofficial]. It is primarily used for visualizing well-defined boundaries in medical or scientific data, such as bone or skin surfaces [S3, unofficial].

## How it works
The method operates in view space, scene space, or object space depending on the normal estimation technique [S5]. It generally follows one of two paradigms: rasterizing explicit geometric primitives fitted to the data [S3, unofficial], or ray-casting against an implicit function/sampler to find surface intersections [S1, S4, unofficial]. The following steps describe the ray-casting based pipeline, which is the most general implementation found in modern neural and implicit surface rendering contexts [S1, S4, unofficial].

### Inputs and Outputs
*   **Input:** 3D volumetric scalar field $V(x,y,z)$, camera parameters (intrinsics $K$, extrinsics $C2W$), image resolution $(W, H)$, and rendering configuration (threshold value $\tau$, ray-casting algorithm) [S1, S4, G, unofficial].
*   **Output:** RGB image $I \in \mathbb{R}^{H \times W \times 3}$ and optionally depth/normal maps [S1, S4, unofficial].

### Data Structures
1.  **Ray Bundle:** A structure containing origins $O \in \mathbb{R}^{N \times 3}$ and directions $D \in \mathbb{R}^{N \times 3}$ for $N = W \times H$ pixels [S4, unofficial].
2.  **Implicit Function/Sampler:** A model (e.g., MLP or 3D texture) that evaluates the scalar field $S(p)$ and optionally its gradient $\nabla S(p)$ at a point $p$ [S4, unofficial].
3.  **Surface Point:** A 3D coordinate $p_{surf}$ where $S(p_{surf}) \approx \tau$ [S3, unofficial].

### Numbered Steps

1.  **Camera Setup and Ray Generation:**
    For each pixel $(u, v)$ in the image plane, compute the normalized device coordinates (NDC) or image plane coordinates [S4, unofficial]. Generate the ray origin $O$ (camera position) and direction $D$ (from camera center through pixel) [S4, unofficial].
    $$ D = \text{unproject}(u, v, K, C2W) - O $$
    Normalize the ray directions:
    $$ D_{norm} = \frac{D}{\|D\|} $$
    [S1, S4, unofficial]

2.  **Surface Intersection (Ray Casting):**
    Find the point $p_{pred}$ along the ray $O + t D_{norm}$ where the scalar field intersects the threshold $\tau$. The method depends on the chosen algorithm [S1, unofficial]:
    *   **Root Finding (L-Tracing):** Iteratively refine the distance $t$ to find the root of $S(O + t D_{norm}) - \tau = 0$.
    *   **Sphere Tracing:** Step along the ray by the minimum value of the implicit function (if Lipschitz continuous) until the threshold is crossed.
    
    Let $mask$ be a boolean array indicating which rays successfully hit the surface within a valid range [S1, unofficial].

3.  **Normal Estimation:**
    Compute the surface normal $n$ at the hit point $p_{pred}$. The normal is typically the normalized gradient of the scalar field:
    $$ n = \frac{\nabla S(p_{pred})}{\|\nabla S(p_{pred})\|} $$
    If `calc_normal` is true, normalize the surface normals and set them to grey (0.5) for non-hit rays [S1, unofficial].

4.  **Color and Shading Query:**
    Query the model for the color $c$ and potentially other attributes at $p_{pred}$ using the view direction $D_{norm}$ and normal $n$ [S1, unofficial]:
    $$ c, \dots = \text{Model}(p_{pred}, D_{norm}) $$
    If the ray missed, set color to black (0) [S1, unofficial].

5.  **Image Composition:**
    Assemble the colors into the final image buffer. If gradients are not required for training, wrap the process in a no-gradient context [S1, S4, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def render_surface_pipeline(
    model, 
    cameras, 
    image_size, 
    rayschunk=8192, 
    ray_casting_algo='root_finding',
    threshold=0.0
):
    """
    Renders surface from volume data using ray casting.
    
    Args:
        model: Implicit function/sampler/renderer model.
        cameras: List of camera objects with intrinsics and extrinsics.
        image_size: Tuple (W, H).
        rayschunk: Batch size for ray processing.
        ray_casting_algo: 'root_finding' or 'ltracing'.
        threshold: Scalar value defining the iso-surface.
        
    Returns:
        image: Tensor of shape (H, W, 3).
    """
    device = next(model.parameters()).device
    W, H = image_size
    
    # 1. Generate normalized image plane coordinates [S4, unofficial]
    x = torch.linspace(-1, 1, steps=W, device=device)
    y = torch.linspace(-1, 1, steps=H, device=device)
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    xy_grid = torch.stack((grid_x, grid_y), dim=-1).view(-1, 2) # (H*W, 2)
    
    all_images = []
    
    for camera in cameras:
        camera = camera.to(device)
        
        # 2. Generate rays from pixels [S4, G, unofficial]
        ndc_pts = torch.cat([xy_grid, torch.ones_like(xy_grid[:, :1])], dim=-1) # (N, 3)
        origins = camera.position.to(device)
        # Standard pinhole unprojection [G]
        inv_K = camera.intrinsics.inverse()
        dirs = (inv_K @ ndc_pts.t()).t()[:, :3]
        dirs = F.normalize(dirs, dim=-1)
        
        N = dirs.shape[0]
        image = torch.zeros((H, W, 3), device=device)
        
        # 3. Process rays in chunks [S1, unofficial]
        for i in range(0, N, rayschunk):
            chunk_idx = slice(i, i + rayschunk)
            ray_origins = origins[chunk_idx]
            ray_dirs = dirs[chunk_idx]
            
            # 4. Find surface intersection [S1, unofficial]
            if ray_casting_algo == 'root_finding':
                pt_pred, mask = find_surface_intersection_root_finding(
                    ray_origins, ray_dirs, model, threshold
                )
            elif ray_casting_algo == 'ltracing':
                pt_pred, mask = find_surface_intersection_sphere_tracing(
                    ray_origins, ray_dirs, model, threshold
                )
            else:
                raise ValueError("Unknown ray casting algorithm")
            
            # 5. Query color and normals [S1, unofficial]
            with torch.no_grad():
                color, _, nablas = model.forward(pt_pred, ray_dirs)
                
            # 6. Handle normals and misses [S1, unofficial]
            if nablas is not None:
                normals = F.normalize(nablas, dim=-1)
            else:
                normals = torch.zeros_like(pt_pred)
            
            # Set color to black for misses [S1, unofficial]
            valid_mask = mask.unsqueeze(-1).expand_as(color)
            color[~valid_mask] = 0.0
            
            # Set normals to grey for misses [S1, unofficial]
            normals[~valid_mask] = 0.5
            
            # 7. Reshape chunk results to image [S4, unofficial]
            chunk_image = color.view(H, W, 3)
            image[chunk_idx] = chunk_image
            
        all_images.append(image)
        
    return all_images[0]

def find_surface_intersection_sphere_tracing(origins, dirs, model, threshold, max_steps=1000, step_scale=1.0):
    """
    Sphere tracing for implicit surfaces [G].
    Iterates t += SDF(p) until threshold is crossed or max_steps reached.
    """
    t = torch.zeros(origins.shape[0], device=origins.device)
    mask = torch.zeros(origins.shape[0], dtype=torch.bool, device=origins.device)
    
    for _ in range(max_steps):
        pts = origins + t.unsqueeze(1) * dirs
        dist = model(pts) - threshold
        hit = dist <= 0.0
        mask = mask | hit
        t = t + dist.clamp(min=0.0) * step_scale
        if mask.all():
            break
            
    return origins + t.unsqueeze(1) * dirs, mask

def find_surface_intersection_root_finding(origins, dirs, model, threshold, max_steps=50, step_size=0.01):
    """
    Root finding (L-Tracing) for surface intersection [G].
    Marches along ray and refines distance using bisection when sign change detected.
    """
    t = torch.zeros(origins.shape[0], device=origins.device)
    mask = torch.zeros(origins.shape[0], dtype=torch.bool, device=origins.device)
    
    # Initial march
    for _ in range(max_steps):
        pts = origins + t.unsqueeze(1) * dirs
        dist = model(pts) - threshold
        hit = dist <= 0.0
        mask = mask | hit
        t = t + step_size
        if mask.all():
            break
            
    # Bisection refinement for unhit rays
    unhit = ~mask
    if unhit.any():
        t_lo = t[unhit].clone()
        t_hi = t_lo + step_size * 10.0
        for _ in range(20):
            t_mid = (t_lo + t_hi) / 2.0
            pts_mid = origins[unhit] + t_mid.unsqueeze(1) * dirs[unhit]
            dist_mid = model(pts_mid) - threshold
            hit_mid = dist_mid <= 0.0
            t_lo[hit_mid] = t_mid[hit_mid]
            t_hi[~hit_mid] = t_mid[~hit_mid]
        t[unhit] = t_lo
        
    return origins + t.unsqueeze(1) * dirs, mask
```

### Parameters
*   `rayschunk`: Number of rays processed in a single batch. Default: 8192 [S1, unofficial].
*   `netchunk`: Number of points queried from the network in each batch (if using neural implicit models). Default: 1,048,576 [S1, unofficial].
*   `ray_casting_algo`: Algorithm for finding surface points. Options: `'root_finding'` (L-Tracing) or `'ltracing'` (Sphere Tracing) [S1, unofficial].
*   `threshold`: The scalar value defining the iso-surface.

### Edge Cases and Pitfalls
*   **Unnormalized Rays:** Ray directions must be normalized. If not, distance calculations and surface intersection steps will be incorrect [S1, unofficial].
*   **Gradients:** The code uses `torch.no_grad()` for the entire rendering process, meaning gradients are not computed during rendering. Gradients are only needed for the ray-casting step if training the surface position [S1, unofficial].
*   **Resolution Limits:** Surface-oriented methods leave problems unsolved for tissues that have no defined surface or blood vessels whose size is close to the limit of imaging resolution [S3, unofficial].
*   **Terracing Artifacts:** The terracing visible in surface mode is the slice spacing: volume mode integrates over it, surface mode exposes it [S2, unofficial].

## Subtopics

### [Real Time Cutting Operations](3494-real-time-cutting-operations.md)
A technique for clipping volume surfaces using cutting planes by maintaining near and far depth buffers per pixel, avoiding full re-rendering when planes change. It differs from static cutting methods by avoiding full re-rendering through per-pixel depth buffer updates, whereas static methods typically pre-filter and discard cut voxels.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Measured at 390x844 on the same synthetic 700 HU sphere: Volume lights 9.3% of the canvas at peak 238, Surface 9.8% at 255, Both 9.8% at 245 [S2, unofficial].
*   **Strengths:** Sharp boundaries, efficient for well-defined surfaces, standard hardware acceleration for primitives [S3, unofficial].
*   **Limitations:** Cannot represent semi-transparent or internal structures; suffers from terracing artifacts due to discrete sampling; fails for ambiguous boundaries [S2, S3, unofficial].
*   **When to use:** When the volume data has clear, high-contrast boundaries (e.g., bone/skin in CT) and real-time performance is needed [S3, unofficial].
*   **When not to use:** For visualizing internal structures, semi-transparent tissues, or data with low resolution relative to feature size [S3, unofficial].

## Background
Surface rendering, also known as indirect volume rendering, was developed as a standard approach for 3D visualization problems where explicit surfaces are desired [S3, unofficial]. It transforms volumetric data into a different domain, typically a set of polygons representing an iso-surface, which are then rendered using conventional 3D graphics hardware [S3, unofficial]. Early implementations relied on dedicated vector hardware such as the Reality Engine, HP, SUN, IBM, and PIXAR systems to calculate these models efficiently [S3, unofficial]. The method is classified into scene space, object space, and view space operations based on the normal estimation technique used [S5]. It remains a fundamental technique in medical and scientific visualization for rendering boundaries like air/skin or brain/bone [S3, unofficial].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] feat(body-exposure): render a DICOM series in 3D, not a description of one, https://github.com/rizkyazhar486/Panacea/pull/1585, fetched 2026-10-26 (unofficial)
[S3] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S4] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S5] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29
