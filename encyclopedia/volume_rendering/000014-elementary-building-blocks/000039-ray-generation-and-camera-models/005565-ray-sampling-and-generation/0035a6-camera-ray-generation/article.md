# Camera Ray Generation

Also called: unproject, Ray Unprojection, Ray Generation for Rectilinear Grid Volume Rendering

## Overview
Camera Ray Generation computes the 3D world-space ray origin $\mathbf{o}$ and direction $\mathbf{d}$ for each pixel in a 2D image, mapping discrete screen coordinates to continuous geometric rays defined by a camera model [S1, S2, S4, S8, S16, unofficial]. It solves the problem of converting raster indices into rays suitable for volume rendering, ensuring the rendered volume aligns with the rest of the scene by mimicking the OpenGL camera or using explicit intrinsic/extrinsic parameters [S2, S8, S10, unofficial]. It differs from [Grid Ray Sampler](3930-grid-ray-sampler.md) by generating rays from camera parameters rather than sampling a grid directly, and from [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md) by supporting perspective projection with diverging rays [S4, S16, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Image dimensions ($W, H$), camera position $\mathbf{c}$ (world space), camera orientation (up vector $\mathbf{u}$, right vector $\mathbf{r}$, forward vector $\mathbf{f}$, or view matrix $V$), field of view (FOV) or focal lengths ($f_x, f_y$), and principal point $(c_x, c_y)$ [S4, S8, S16, S20, unofficial].
*   **Outputs:** For each pixel $(i, j)$, a ray structure containing origin $\mathbf{o}$ and normalized direction $\mathbf{d}$ [S19, unofficial].

**Data Structures**
*   **Ray:** A struct containing `origin` (vec3) and `direction` (vec3, normalized) [S19, unofficial].
*   **Camera Parameters:**
    *   Intrinsic Matrix $K$ (3x3): $\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$ [S8, S20, unofficial].
    *   Extrinsic Matrix $C_{2W}$ (4x4): Camera-to-World transformation [S8, S20, unofficial].
    *   View Matrix $V$ (4x4): World-to-Camera transformation [S2, S10, unofficial].
    *   Inverse View Matrix $V^{-1}$ [S2, S18, unofficial].

**Steps**

1.  **Compute Camera Basis (if not provided via matrix):**
    If using explicit vectors, compute the orthonormal basis. Let $\mathbf{look}$ be the vector from camera position to focus point.
    $$ \mathbf{r} = \text{normalize}(\mathbf{look} \times \mathbf{up}) $$
    $$ \mathbf{u} = \text{normalize}(\mathbf{look} \times \mathbf{r}) $$
    $$ \mathbf{f} = \text{normalize}(\mathbf{look}) $$
    [S4, unofficial]

2.  **Compute Pixel Coordinates:**
    For each pixel $(i, j)$ where $0 \le i < W$ and $0 \le j < H$:
    *   **Centered Coordinates:** Calculate the center of the pixel in normalized device coordinates (NDC) or camera space.
        *   Method A (NDC): $x_{ndc} = \frac{2(i + 0.5)}{W} - 1$, $y_{ndc} = 1 - \frac{2(j + 0.5)}{H}$ [S5, S16, unofficial].
        *   Method B (Camera Space via Intrinsics):
            $$ x_{cam} = \frac{i - c_x}{f_x}, \quad y_{cam} = \frac{j - c_y}{f_y} $$
            [S8, S20, unofficial]
    *   **Aspect Correction:** If using NDC, correct for aspect ratio: $x_{ndc} \cdot \frac{W}{H}$ [S11, S16, unofficial].
    *   **Sub-pixel Offsets:** Add offsets $(s_x, s_y)$ to pixel coordinates $(i, j)$ to compute view plane coordinates for anti-aliasing: $vp_x = l + (r - l) \cdot \frac{i + s_x}{W}$, $vp_y = t - (t - b) \cdot \frac{j + s_y}{H}$ [S16, unofficial].

3.  **Compute Ray Direction in Camera Space:**
    *   **Perspective (Intrinsic-based):**
        $$ \mathbf{d}_{cam} = \text{normalize}(x_{cam} \cdot \mathbf{r}_{cam} + y_{cam} \cdot \mathbf{u}_{cam} - \mathbf{f}_{cam}) $$
        Where $\mathbf{r}_{cam}=(1,0,0)$, $\mathbf{u}_{cam}=(0,1,0)$, $\mathbf{f}_{cam}=(0,0,1)$ in a right-handed system where camera looks down -Z, or adjusted for specific conventions (e.g., -Z forward) [S8, S16, S20, unofficial].
        *   Note: In Vulkan/OpenGL clip space, Y may be flipped [S18, unofficial].
    *   **Alternative (FOV based):**
        $$ \mathbf{d}_{cam} = \text{normalize}(x_{ndc} \cdot \tan(\frac{FOV_x}{2}) \cdot \mathbf{r}_{cam} + y_{ndc} \cdot \tan(\frac{FOV_y}{2}) \cdot \mathbf{u}_{cam} - \mathbf{f}_{cam}) $$
        [S3, S18, unofficial]
    *   **Frustum-based:**
        $$ \mathbf{d}_{cam} = \text{normalize}(vp_x \cdot \mathbf{r}_{cam} + vp_y \cdot \mathbf{u}_{cam} - \text{dist} \cdot \mathbf{f}_{cam}) $$
        [S16, unofficial]

4.  **Transform Direction to World Space:**
    *   Using Extrinsics ($C_{2W}$):
        $$ \mathbf{d}_{world} = \text{normalize}(C_{2W} \cdot [\mathbf{d}_{cam}, 0]^T) $$
        [S8, S20, S21, unofficial]
    *   Using Inverse View Matrix ($V^{-1}$):
        $$ \mathbf{d}_{world} = \text{normalize}(V^{-1} \cdot [\mathbf{d}_{cam}, 0]^T) $$
        [S2, S10, unofficial]
    *   *Pitfall:* Do not use the View matrix $V$ or its transpose directly on the direction vector; use the inverse [S2, unofficial].

5.  **Compute Ray Origin:**
    *   The origin is the camera position in world space: $\mathbf{o} = \mathbf{c}_{world}$ [S2, S8, S16, unofficial].
    *   If using extrinsics, $\mathbf{o}$ is the translation component of $C_{2W}$ [S8, S21, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def generate_camera_rays(W, H, cam_pos, cam_rot_mat, fx, fy, cx, cy):
    """
    Generate camera rays for volume rendering.
    
    Args:
        W, H: Image width and height.
        cam_pos: (3,) array, camera position in world space.
        cam_rot_mat: (3, 3) array, rotation matrix from camera to world space.
        fx, fy: Focal lengths in pixels.
        cx, cy: Principal point coordinates.
        
    Returns:
        origins: (H, W, 3) array of ray origins.
        directions: (H, W, 3) array of normalized ray directions.
    """
    # 1. Create pixel coordinate grids (H, W)
    j, i = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # 2. Compute camera-space coordinates
    # Formula: (pixel - principal) / focal
    x_cam = (i - cx) / fx
    y_cam = (j - cy) / fy
    
    # 3. Construct direction in camera space
    # Camera looks down -Z axis in standard OpenGL/Camera space
    # Right vector is (1, 0, 0), Up is (0, 1, 0), Forward is (0, 0, -1)
    # Direction = x_cam * right + y_cam * up - forward
    # Note: Some conventions use +Z forward. Adjust signs accordingly.
    # Here we assume standard pinhole: ray passes through (x_cam, y_cam, -1)
    dirs_cam = np.stack([x_cam, y_cam, -np.ones_like(x_cam)], axis=-1)
    
    # 4. Normalize directions in camera space
    norms = np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    dirs_cam_normalized = dirs_cam / norms
    
    # 5. Transform to world space
    # Rotate the direction vectors
    # dirs_cam_normalized shape: (H, W, 3)
    # cam_rot_mat shape: (3, 3)
    # We need to apply rotation to each vector
    directions = np.einsum('ij,hwj->hwi', cam_rot_mat, dirs_cam_normalized)
    
    # 6. Set origins
    origins = np.broadcast_to(cam_pos, (H, W, 3))
    
    return origins, directions

def generate_rays_matrix_method(W, H, cam_pos, inv_view_mat, fov_x, fov_y):
    """
    Alternative method using inverse view matrix and FOV.
    """
    # 1. NDC coordinates
    # Center of pixel
    x_ndc = (2.0 * (np.arange(W) + 0.5) / W) - 1.0
    y_ndc = 1.0 - (2.0 * (np.arange(H) + 0.5) / H)
    
    # Meshgrid
    x_grid, y_grid = np.meshgrid(x_ndc, y_ndc, indexing='ij')
    
    # 2. Tangent FOV
    tan_fov_x = np.tan(fov_x / 2.0)
    tan_fov_y = np.tan(fov_y / 2.0)
    
    # 3. View space direction (assuming camera looks down -Z)
    # x_ndc is scaled by aspect ratio implicitly if fov_x/fov_y are consistent,
    # or explicitly: x_ndc * (W/H) if using square FOV.
    # Using explicit tan_fov:
    view_x = x_grid * tan_fov_x
    view_y = y_grid * tan_fov_y
    view_z = -np.ones_like(x_grid)
    
    view_dirs = np.stack([view_x, view_y, view_z], axis=-1)
    
    # 4. Normalize
    norms = np.linalg.norm(view_dirs, axis=-1, keepdims=True)
    view_dirs_norm = view_dirs / norms
    
    # 5. Transform to world space using inverse view matrix
    # inv_view_mat is 4x4. We only need the rotation part (top 3x3) for direction
    rot_part = inv_view_mat[:3, :3]
    
    # Apply rotation
    directions = np.einsum('ij,hwj->hwi', rot_part, view_dirs_norm)
    
    # 6. Origin
    origins = np.broadcast_to(cam_pos, (H, W, 3))
    
    return origins, directions
```

**Parameters**
*   `FOV`: Field of view in radians or degrees [S4, S16, unofficial].
*   `Aspect Ratio`: $W/H$ [S5, unofficial].
*   `Near/Far`: Clipping planes. The near parameter can be used as the Z-component of the ray direction in camera space (e.g., $-c_{pp}.near$) [S2, S14, unofficial].
*   `Downsample`: Factor to reduce resolution [S20, unofficial].

**Edge Cases and Pitfalls**
*   **Coordinate System Mismatch:** Ensure the 3D texture/model coordinate system matches the camera system. If the model is at $(0,0,0)$ and texture at $(63,63,63)$, remap camera movements [S10, unofficial].
*   **Matrix Inversion:** Using the View matrix instead of Inverse View matrix for direction transformation fails [S2, unofficial].
*   **Sign Errors:** Initial sign for `u` scaling was incorrect in some implementations (used `-c_pp.right` instead of `c_pp.right`) [S2, unofficial].
*   **Vulkan Y-Flip:** Vulkan's clip space has a flipped Y-axis; negate Y during view-space reconstruction [S18, unofficial].
*   **Zero Division:** Ray traversal algorithms may divide by direction components; protect against zero direction elements by replacing them with a tiny non-zero value [S27, unofficial].

## Subtopics

### [Sample Streaming Payload Ray Computation](1509-sample-streaming-payload-ray-computation.md)
Regenerates ray geometry from stored pixel indices and camera parameters for sample streaming and resumption. Chosen when rays must persist across frames or batches.

### [OptiX Ray Generation & Traversal Setup](1552-optix-ray-generation-traversal-setup.md)
Implements ray generation within the NVIDIA OptiX 7 API, integrating SBT indexing and visibility masks. Chosen for OptiX-based volume rendering pipelines.

### [Object Space Ray Setup](1642-object-space-ray-setup.md)
Constructs rays in the local coordinate system of a mesh, ensuring rigid body transformation. Chosen when the volume must move, scale, and rotate with an object.

### [Custom Frustum Ray Generation via Vertex Z-Index](1753-custom-frustum-ray-generation-via-vertex-z-index.md)
Encodes frustum corner vectors in vertex Z-coordinates for lookup-based direction calculation. Chosen to avoid per-fragment matrix multiplications.

### [Ray Origin Offset Noise](2118-ray-origin-offset-noise.md)
Perturbs ray origins to avoid banding artifacts. Chosen when regular sampling patterns cause visual artifacts.

### [Basic GPU Ray Generation via Fragment Shader](2208-basic-gpu-ray-generation-via-fragment-shader.md)
Renders a full-screen quad to compute rays in the fragment shader. Chosen for simple GPU-based ray generation without explicit matrix math.

### [Ray Position Calculation](2895-ray-position-calculation.md)
Computes 3D sampling positions along generated rays. Chosen when discretizing a continuous ray into finite 3D locations is required.

### [Epipolar Ray Intersection](7644-epipolar-ray-intersection.md)
Intersects rays with epipolar lines for multi-view geometry. Chosen for finding precise 3D locations on epipolar lines.

### [Flattened Ray Generation for Training](8180-flattened-ray-generation-for-training.md)
Flattens ray indices for training batches. Chosen for training neural radiance fields from image batches.

### [Spherical Ray Casting](14104-spherical-ray-casting.md)
Samples rays from spherical coordinates. Chosen for perspective projection from a spherical domain.

### [Voxel Picking](16443-voxel-picking.md)
Selects specific positions along rays based on contribution. Chosen for interactive volume selection.

### [Standard Camera Model Ray Generation](23950-standard-camera-model-ray-generation.md)
Maps screen coordinates to world rays using explicit camera parameters [G]. Chosen for arbitrary poses and non-square pixels [G].

### PathCamera
A camera that glides forward along a procedural road centerline, yawing to follow bends and banking gently, producing an orthonormal ray basis for the shader [S11, unofficial].
*   **Step:** Update position $z += speed \cdot dt$; Compute eye position $[roadX(z), height, z]$; Compute target $[roadX(z + lookAhead), lookHeight, z + lookAhead]$; Compute forward, right, and up vectors via cross products [S11, unofficial].
*   **Parameter:** Eye height: 3.5; Look-ahead: 15; Look height: 1.5; World up: $[0, 1, 0]$ [S11, unofficial].

### 2D Eraser
A 2D sculpting tool that removes voxels inside a selection volume defined by perspective projection from the user's point of view through a circular cursor on the view plane [S22].
*   **Step:** Set cursor as a circle aligned with the view plane; project voxel centers onto the view plane; calculate 2D Euclidean distance $d$ from projected center to cursor center $P$; if $d < r$, remove voxel [S22].
*   **Formula:** Selection condition $d < r$ [S22].
*   **Pitfall:** Perspective projection creates a cone selection volume, dependent on viewing parameters; orthographic projection yields a cylinder, preferred for 3D tools [S22].

### Ray Extraction
Selects a point on a plane surface of the volume cube aligned with two axes and casts a ray down the third axis to derive ray representations [S23].
*   **Step:** Select point on plane (e.g., Y-Z); cast ray along X; derive image pairs, intensity profile, SOI label profile, and entry/exit coordinates [S23].
*   **Parameter:** 64 rays per axis, 192 total per volume [S23].

### Front of Camera Check
Checks if 3D points in camera space are in front of the camera ($Z > -\epsilon$) [S12, unofficial].
*   **Step:** Return `xyz[..., -1] > -epsilon` [S12, unofficial].
*   **Parameter:** $\epsilon = 10^{-6}$ [S12, unofficial].

### Camera Projection Box Calculation
Determines the spatial extent of a camera's view by projecting image corners onto a fitted ground plane [S24].
*   **Step:** Compute union of camera projection boxes for a sub-scene; compute minimum bounding rectangle [S24].
*   **Formula:** Normalized direction vectors for corners $(0,0), (w,0), (w,h), (0,h)$ are $d_k^i = [(x-c_x)/f_i, (y-c_y)/f_i, 1]^T$ [S24].

### Ray-Plane Intersection
Computes intersection distance between a camera ray and a plane for synthetic depth generation [S25, unofficial].
*   **Step:** Unproject pixel to camera ray $r_c$; compute depth $depth = -1 / (N_c \cdot r_c)$; apply closest-hit logic [S25, unofficial].
*   **Parameter:** Plane distance implicitly $-1$ [S25, unofficial].

### Camera Ray Generation — Ray Packet Generation
Generates a packet of primary rays for a tile, setting direction and marking shared origin [S26, unofficial].
*   **Step:** Loop $y$ from $0$ to $TILESIZE-1$, $x$ from $0$ to $TILESIZE-1$, incrementing $idx$. Generate ray from camera for screen coordinate $(tileorg.x+x, tileorg.y+y)$. Set ray direction in packet: $p.setdir(ray.dir, idx)$. After loops, set ray count: $p.raynum = TILESIZE \times TILESIZE$. Set shared origin: $p.sharedorg = cam.org$. Set flag: $p.flags = raypacket::SHAREDORG$ [S26, unofficial].
*   **Parameter:** $TILESIZE$: constant defining the dimension of the square ray packet tile [S26, unofficial].

### Camera Ray Generation with Zero-Division Protection
Adjusts ray direction elements to avoid divide-by-zero errors in traversal [S27, unofficial].
*   **Step:** Project pixel to virtual image plane; replace any zero direction element with a tiny non-zero value [S27, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H)$ for generating rays for all pixels, where $W$ and $H$ are image dimensions [S4, S16, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Computation is highly parallelizable on GPU, mapping one thread per pixel [G].
*   **Strengths:** Accurate alignment with OpenGL cameras; supports arbitrary camera movements and orientations [S2, S10, unofficial].
*   **Limitations:** Requires precise matrix inversion and coordinate system handling; sensitive to aspect ratio and FOV parameters [S2, S10, S18, unofficial].
*   **When to Use:** When volume rendering must integrate with a standard OpenGL/DirectX scene or when camera parameters are known [S2, S8, unofficial].

## Background
The method is foundational for aligning volume rendering with standard graphics pipelines. Early implementations used fixed camera positions, but modern pipelines require dynamic camera support, leading to methods that utilize inverse view matrices and intrinsic/extrinsic parameters [S10, unofficial]. The technique is frequently implemented in CUDA or fragment shaders to mimic OpenGL cameras for scene alignment [S2, S10, unofficial].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] Ray setup in CUDA using OpenGL-supplied matrices, https://stackoverflow.com/questions/6699367/ray-setup-in-cuda-using-opengl-supplied-matrices, fetched 2026-10-26 (unofficial)
[S3] xwghua/clearvolume-plus, https://github.com/xwghua/clearvolume-plus, fetched 2026-10-26 (unofficial)
[S4] CKPalk/Astro-VTK, https://github.com/CKPalk/Astro-VTK, fetched 2026-10-26 (unofficial)
[S5] balazsbanto/VolumetricRayCasting-GL, https://github.com/balazsbanto/VolumetricRayCasting-GL, fetched 2026-10-26 (unofficial)
[S6] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S7] sjtuytc/UnboundedNeRFPytorch, https://github.com/sjtuytc/UnboundedNeRFPytorch, fetched 2026-10-26 (unofficial)
[S8] Jumpat/SegmentAnythingin3D, https://github.com/Jumpat/SegmentAnythingin3D, fetched 2026-10-26 (unofficial)
[S9] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S10] Display voxels using shaders in openGL, https://stackoverflow.com/questions/24394580/display-voxels-using-shaders-in-opengl, fetched 2026-10-27 (unofficial)
[S11] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
[S12] cvg/NoPoSplat, https://github.com/cvg/NoPoSplat, fetched 2026-10-27 (unofficial)
[S13] Ne0nWinds/WebGPU-Volumetrics-Demo, https://github.com/Ne0nWinds/WebGPU-Volumetrics-Demo, fetched 2026-10-27 (unofficial)
[S14] whoiszzj/FDS-GS, https://github.com/whoiszzj/FDS-GS, fetched 2026-10-27 (unofficial)
[S15] ziplab/VolSplat, https://github.com/ziplab/VolSplat, fetched 2026-10-27 (unofficial)
[S16] SRaimondi/VolumeRender, https://github.com/SRaimondi/VolumeRender, fetched 2026-10-27 (unofficial)
[S17] aivv73/bend-voxel, https://github.com/aivv73/bend-voxel, fetched 2026-10-28 (unofficial)
[S18] migaelstrydom/VoxelPhase, https://github.com/migaelstrydom/VoxelPhase, fetched 2026-10-28 (unofficial)
[S19] Implement Visualization/RayCaster, https://github.com/rp-bot/ASE-final-project/issues/54, fetched 2026-10-29 (unofficial)
[S20] GitHub - apchenstu/TensoRF: [ECCV 2022] Tensorial Radiance Fields, a ..., https://github.com/apchenstu/TensoRF, fetched 2026-10-29 (unofficial)
[S21] https://github.com/CPREgroup/CaSE-NeRF, fetched 2026-10-30 (unofficial)
[S22] Volume sculpting based on geometric tools, https://doi.org/10.1007/bf03194498, fetched 2026-10-26
[S23] A Transfer Function Design for Medical Volume Data Using a Knowledge Database Based on Deep Image and Primitive Intensity Profile Features Retrieval, https://doi.org/10.1007/s11390-024-3419-7, fetched 2026-10-27
[S24] BirdNeRF: fast neural reconstruction of large-scale scenes from aerial imagery., https://doi.org/10.1038/s41598-025-21206-z, fetched 2026-10-26
[S25] Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, https://github.com/Southparketeer/SLAM-Large-Dense-Scene-Real-Time-3D-Reconstruction, fetched 2026-10-26 (unofficial)
[S26] bsegovia/mini.q, https://github.com/bsegovia/mini.q, fetched 2026-10-26 (unofficial)
[S27] Volumetric Ray Tracing with Vulkan, https://theses.liacs.nl/pdf/2018-2019-VoetterRF.pdf, fetched 2026-10-25 (unofficial)
