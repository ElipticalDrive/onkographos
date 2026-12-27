# Ray Casting for Normal Maps

Also called: Mesh Geometry Rasterization, NVIDIA OptiX ray tracing, Normal Map Ray Casting, Open3D Ray Casting for Normals, Open3D RaycastingScene, OptiX Ray Casting for Normal Maps, Ray Casting for Surface Normals, raycasting for depth/normal extraction

## Overview
This method queries surface normals and depth from a reconstructed triangle mesh by casting rays from a camera through each pixel [S1]. It uses NVIDIA OptiX, a general-purpose ray tracing engine combining a programmable ray tracing pipeline with a lightweight scene representation, to render hundreds of normal maps efficiently [S1].

## How it works
**Inputs:**
- Triangle mesh (vertices and faces) [S2, unofficial].
- Camera intrinsic matrix $K$ ($3 \times 3$) [S2, unofficial].
- Camera-to-world pose $\mathbf{C}_{2W}$ and optional face-to-base transformation $\mathbf{F}_{2B}$ [S2, unofficial].
- Image resolution $(W, H)$ [S2, unofficial].
- Rasterization scaling factor $r$ (integer, default 1) [S2, unofficial].

**Outputs:**
- Normal map: $H \times W \times 3$ tensor of unit normals in camera space [S2, unofficial].
- Depth map: $H \times W$ tensor of distances from camera origin to hit points [S2, unofficial].
- Validity mask: $H \times W$ boolean tensor indicating pixels that hit the mesh [S2, unofficial].

**Data Structures:**
- Ray tracing scene structure containing the triangle mesh [S2, unofficial].
- Ray array containing ray origins $\mathbf{o} \in \mathbb{R}^3$ and ray directions $\mathbf{d} \in \mathbb{R}^3$ for each pixel [S2, unofficial].
- Hit record containing hit distance $t$ and primitive normal $\mathbf{n}_{world}$ [S2, unofficial].

**Steps:**
1. **Scene Construction**: Load the triangle mesh into the ray tracing scene structure [S2, unofficial].
2. **Coordinate Transformation**: Compute the world-to-camera matrix $\mathbf{W}_{2C} = (\mathbf{C}_{2W} \cdot \mathbf{F}_{2B})^{-1}$ [S2, unofficial].
3. **Ray Generation**: Generate pinhole rays for the image grid using $K$ and $\mathbf{W}_{2C}$ [S2, unofficial]. If $r > 1$, scale $K \leftarrow K/r$ and round dimensions up: $W' = \lceil W/r \rceil$, $H' = \lceil H/r \rceil$ to maintain projection geometry [S2, unofficial].
4. **Ray Casting**: Cast all rays against the scene to obtain hit distances and primitive normals [S2, unofficial].
5. **Hit Position Calculation**: Compute the 3D hit point in world space: $\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$ [S2, unofficial].
6. **Depth Calculation**: Compute depth as the Euclidean distance from the origin: $d = \|\mathbf{p} - \mathbf{o}\|_2$ [S2, unofficial].
7. **Normal Transformation**: Transform the world-space normal to camera space using the rotation submatrix of $\mathbf{W}_{2C}$: $\mathbf{n}_{cam} = \mathbf{W}_{2C}[0:3, 0:3] \cdot \mathbf{n}_{world}$ [S2, unofficial].
8. **Validity Masking**: Combine ray validity (finite positive $t$) with a face mask to determine final valid pixels [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cast_normal_map(mesh, K, c2w, face_to_base, width, height, raster_factor=1, face_mask=None):
    # 1. Scene Construction: Load triangle mesh into ray tracing scene [S2, unofficial]
    scene = build_ray_tracing_scene(mesh)

    # 2. Coordinate Transformation: Compute world-to-camera matrix [S2, unofficial]
    w2c = np.linalg.inv(c2w @ face_to_base)

    # 3. Ray Generation: Handle rasterization factor and generate pinhole rays [S2, unofficial]
    if raster_factor > 1:
        K_scaled = K / raster_factor
        w_scaled = int(np.ceil(width / raster_factor))
        h_scaled = int(np.ceil(height / raster_factor))
    else:
        K_scaled = K
        w_scaled = width
        h_scaled = height

    # Generate pixel grid and ray directions in camera space [S2, unofficial]
    u = np.arange(w_scaled)
    v = np.arange(h_scaled)
    U, V = np.meshgrid(u, v)
    pixels = np.stack([U, V, np.ones_like(U)], axis=-1).astype(np.float32)
    K_inv = np.linalg.inv(K_scaled)
    directions_cam = np.einsum("ij,hwj->hwi", K_inv, pixels)
    directions_cam = directions_cam / np.linalg.norm(directions_cam, axis=-1, keepdims=True)

    # Transform to world space and set origins [S2, unofficial]
    R_world_from_cam = w2c[:3, :3].T
    directions_world = np.einsum("ij,hwj->hwi", R_world_from_cam, directions_cam)
    origins_world = (c2w @ face_to_base)[:3, 3]
    origins_world = origins_world[np.newaxis, np.newaxis, :]
    origins_world = np.broadcast_to(origins_world, (h_scaled, w_scaled, 3))

    ray_array = np.concatenate([origins_world, directions_world], axis=-1)

    # 4. Ray Casting: Cast rays against scene to get hit distances and normals [S2, unofficial]
    t, normal_world = cast_rays_against_scene(scene, ray_array)

    # 5. Hit Position Calculation: Compute 3D hit point in world space [S2, unofficial]
    hit = ray_array[..., :3] + t[..., None] * ray_array[..., 3:]

    # 6. Depth Calculation: Euclidean distance from origin [S2, unofficial]
    depth_range = np.linalg.norm(hit - ray_array[..., :3], axis=-1).astype(np.float32)

    # 7. Normal Transformation: Transform world-space normal to camera space [S2, unofficial]
    normal_camera = np.einsum("ij,hwj->hwi", w2c[:3, :3], normal_world).astype(np.float32)

    # 8. Validity Masking: Combine finite positive t with face mask [S2, unofficial]
    valid = np.isfinite(t) & (t > 0)
    if face_mask is not None:
        valid = valid & face_mask[:valid.shape[0], :valid.shape[1]]

    # Upscale to original resolution if raster_factor > 1 [S2, unofficial]
    if raster_factor > 1:
        normal_map = nearest_neighbor_upsample(normal_camera, width, height)
        depth_map = nearest_neighbor_upsample(depth_range, width, height)
        valid_mask = nearest_neighbor_upsample(valid, width, height)
    else:
        normal_map = normal_camera
        depth_map = depth_range
        valid_mask = valid

    return normal_map, depth_map, valid_mask

def build_ray_tracing_scene(mesh):
    # [G] Construct a spatial acceleration structure (e.g., BVH) from mesh vertices and faces.
    return {"vertices": mesh.vertices, "faces": mesh.faces}

def cast_rays_against_scene(scene, ray_array):
    # [G] Perform ray-triangle intersection tests against scene geometry.
    # Returns hit distance t and face normal n_world for each ray.
    h, w = ray_array.shape[:2]
    t = np.full((h, w), np.inf, dtype=np.float32)
    normal_world = np.zeros((h, w, 3), dtype=np.float32)
    # Standard intersection logic updates t and normal_world where intersections occur.
    return t, normal_world

def nearest_neighbor_upsample(data, target_w, target_h):
    # [G] Resize tensor using nearest-neighbor interpolation to match original resolution.
    scale_h = target_h // data.shape[0]
    scale_w = target_w // data.shape[1]
    if data.ndim == 2:
        return np.repeat(np.repeat(data, scale_h, axis=0), scale_w, axis=1)
    elif data.ndim == 3:
        up = np.repeat(np.repeat(data, scale_h, axis=0), scale_w, axis=1)
        return up
    return data
```

## Operating characteristics
- **Time Complexity**: $O(N)$, where $N$ is the number of pixels. The bottleneck is the ray-triangle intersection test [S1].
- **Memory Complexity**: $O(N)$ for storing ray data and hit results. The scene representation scales with the number of triangles [S2, unofficial].
- **Performance**: On an NVIDIA RTX 3090, rendering hundreds of normal maps at $640 \times 480$ resolution takes seconds [S1].
- **Strengths**: High accuracy for normal maps; parallelizable on GPU via OptiX [S1].
- **Limitations**: Computationally expensive compared to rasterization; hundreds of thousands of rays need to be cast for each map [S1].
- **When to use**: When generating normal maps from a mesh where high fidelity is required [S1].
- **When not to use**: Not given in the sources.

## Background
The method leverages NVIDIA OptiX, a general-purpose ray tracing engine that combines a programmable ray tracing pipeline with a lightweight scene representation [S1]. It was notably applied in the HelixSurf project to efficiently query normal maps from reconstructed indoor scenes, enabling the generation of hundreds of normal maps in seconds [S1]. The implementation details using Open3D's `RaycastingScene` are documented in the CloudStudio 3DGS repository [S2, unofficial].

## Sources
[S1] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26
[S2] yang498-Peter/cloudstudio-3dgs, https://github.com/yang498-Peter/cloudstudio-3dgs, fetched 2026-11-06 (unofficial)
