# Voxel Coloring

Also called: Photorealistic Scene Reconstruction by Voxel Coloring, Voxel Colouring Reconstruction, Voxel-based 3D reconstruction

## Overview
Voxel Coloring is a volumetric reconstruction technique that computes photo-realistic 3D models from multiple color images by assigning colors (radiances) to voxels in a 3D volume while guaranteeing consistency with the input images [S1]. It distinguishes itself from its siblings by using a "carving" approach: it initializes a volume as opaque and removes (carves) voxels that fail a color consistency test across views, rather than building up geometry from a transparent state [S2, unofficial]. Unlike [Reference Reconstruction](11599-reference-reconstruction.md) which may rely on explicit surface intersection, Voxel Coloring relies purely on color consistency criteria to distinguish object surface voxels from background [S2, unofficial].

## How it works
**Inputs:**
- A set of $N$ color images $V_0, \dots, V_{N-1}$ [S1].
- Camera parameters for each image: position, focal angles (vertical and horizontal), and depth information [S1].
- A 3D grid defining the spatial domain with resolution $(N_x, N_y, N_z)$ and a bounding box [G].

**Outputs:**
- A 3D volume where each voxel stores a color value (RGB) and an alpha value (transparency) [S1].

**Data Structures:**
- **Voxel Grid:** A 3D array of voxels. Each voxel contains four components: three color channels and one transparency channel (RGBA format) [S1].
- **Pixel Map ($\pi$):** A set or boolean mask tracking which image pixels have been associated with a voxel to ensure coverage [S1].

**Parameters:**
- `thresh`: The maximum allowable correlation error [S1]. A low value yields precise but incomplete reconstruction; a larger value yields complete reconstruction with potential false voxels [S1].
- **Ordinal Visibility Constraint:** Camera locations must be arranged such that voxels can be visited in a single near-to-far scan relative to every camera, preventing cameras from surrounding the scene [S2, unofficial].

**Algorithm Steps:**

1. **Initialize Volume:** Construct a 3D grid of voxels. Initialize all voxels as opaque ($\alpha = 255$) [S2, unofficial]. (Note: A variant described in the literature initializes transparent voxels ($\alpha = 0$) and paints them, but the standard algorithm begins opaque and carves [S1][S2, unofficial]).
2. **Compute Transformation Matrix:** For each camera, compute the change of scale matrix $M$ between object space and camera space [S1]:
   $$ M = R_X \times R_Y \times T $$
   Where $R_X$ and $R_Y$ are rotation matrices that bring the vision vector to the OZ axis, and $T$ is the translation matrix bringing the camera to the center of the scene [S1].
3. **Traverse Voxels:** Traverse the voxels in a monotonic order (near-to-far relative to the cameras) to ensure correct visibility handling [S2, unofficial].
4. **Project and Test Consistency:** For each opaque voxel $v$:
   a. Project the voxel center into each input image $V_i$ using the camera parameters and matrix $M$ to retrieve the corresponding pixel color $C_i$ [S2, unofficial]. (The painting variant reverses this: it projects pixel depths into scene space to find the corresponding voxel [S1]).
   b. Check if the voxel is consistent across all views by comparing the projected colors $C_i$ against a threshold `thresh` using a correlation error metric [S1].
   c. If the voxel is consistent (error $\le$ `thresh`) in all views, it remains opaque [S2, unofficial].
   d. If the voxel is inconsistent in any view, carve it (set $\alpha = 0$) [S2, unofficial].
5. **Iterate:** Repeat steps 3-4 until all remaining opaque voxels are color consistent [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_coloring(images, cameras, grid_resolution, bounding_box, thresh):
    """
    Reconstructs a 3D volume using Voxel Coloring.
    """
    Nx, Ny, Nz = grid_resolution
    # Initialize volume as opaque (alpha=255) [S2, unofficial]
    volume = [[[{'color': [0.0, 0.0, 0.0], 'alpha': 255} for _ in range(Nz)] for _ in range(Ny)] for _ in range(Nx)]

    # Precompute transformation matrices for each camera: M = Rx * Ry * T [S1]
    transformation_matrices = []
    for cam in cameras:
        # Standard rotation to align vision vector to OZ axis [G]
        Rx = compute_rotation_to_oz(cam.vision_vector, 'x')
        Ry = compute_rotation_to_oz(cam.vision_vector, 'y')
        # Translation to scene center [G]
        T = compute_translation_to_center(cam.position, bounding_box.center)
        M = mat_mul(Rx, mat_mul(Ry, T))
        transformation_matrices.append(M)

    # Traverse voxels in monotonic order (near-to-far) [S2, unofficial]
    # Sources do not specify exact traversal algorithm [G]
    voxel_indices = sorted(range(Nx * Ny * Nz), key=lambda i: distance_to_cameras(i, cameras))

    for idx in voxel_indices:
        x, y, z = idx // (Ny * Nz), (idx // Nz) % Ny, idx % Nz
        if volume[x][y][z]['alpha'] == 0:
            continue

        voxel_color = volume[x][y][z]['color']
        is_consistent = True
        last_image_color = None

        for i, M in enumerate(transformation_matrices):
            # Project voxel to image plane using M and camera intrinsics [G]
            voxel_center = voxel_to_world(x, y, z, bounding_box)
            pixel_coords = project_to_image_plane(voxel_center, M, cameras[i].intrinsics)

            if not (0 <= pixel_coords[0] < images[i].shape[1] and 0 <= pixel_coords[1] < images[i].shape[0]):
                is_consistent = False
                break

            image_color = images[i][pixel_coords[1]][pixel_coords[0]]
            last_image_color = image_color

            # Compare colors using correlation error metric [S1]
            error = compute_correlation_error(voxel_color, image_color)

            if error > thresh:
                is_consistent = False
                break

        if not is_consistent:
            volume[x][y][z]['alpha'] = 0
        else:
            if voxel_color == [0.0, 0.0, 0.0]:
                volume[x][y][z]['color'] = last_image_color

    return volume

# Standard mathematical/graphics operations not detailed in sources [G]
def compute_rotation_to_oz(v, axis):
    # Standard rotation matrix computation to align vector v to OZ axis [G]
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
def compute_translation_to_center(pos, center):
    # Translation matrix moving pos to center [G]
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
def mat_mul(A, B):
    # Standard 3x3 matrix multiplication [G]
    return [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def project_to_image_plane(voxel_center, M, intrinsics):
    # Standard projection: P_cam = M @ voxel_center, then intrinsics mapping [G]
    return [0, 0]
def voxel_to_world(x, y, z, bbox):
    # Map grid indices to world coordinates [G]
    return [0, 0, 0]
def distance_to_cameras(idx, cams):
    # Compute distance to nearest camera [G]
    return 0.0
def compute_correlation_error(c1, c2):
    # Standard correlation or Euclidean distance between color vectors [G]
    return 0.0
```

**Edge Cases and Pitfalls:**
- **Ordinal Visibility Constraint:** If cameras surround the scene, the monotonic traversal fails, and visibility handling becomes incorrect [S2, unofficial].
- **Threshold Selection:** A low `thresh` yields precise but incomplete models; a high `thresh` yields complete models with false voxels [S1].
- **Initialization Mode:** Sources describe both an opaque "carving" initialization [S2, unofficial] and a transparent "painting" initialization [S1]. The painting variant projects pixel depths into scene space to locate voxels, whereas the carving variant projects voxels to image planes to test consistency [S1][S2, unofficial].

## Subtopics

### [Generalized Voxel Coloring](5526-generalized-voxel-coloring.md)
Extends standard Voxel Coloring by computing visibility exactly using Item Buffers or Layered Depth Images, yielding numerically more consistent models.

### [Multi-view Color Consistency and Smoothing](6445-multi-view-color-consistency-and-smoothing.md)
A post-processing method for handling noise, non-Lambertian reflectance, and preserving sharp edges via blur groups.

### [Volumetric Texture Rendering via Image Layers](11395-volumetric-texture-rendering-via-image-layers.md)
A real-time rendering method using 2D image layers to represent volumetric textures, exploiting Z-buffer compositing.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Produces photo-realistic volume models; simple consistency criterion [S1].
- **Limitations:** Requires ordinal visibility constraint (cameras cannot surround the scene) [S2, unofficial].
- **When to Use:** Reconstructing scenes from multiple color images with controlled camera placement [S1][S2, unofficial].
- **When Not to Use:** When cameras surround the scene (use Space Carving instead) [S2, unofficial].

## Background
Voxel Coloring was introduced by Seitz and Dyer in 1997 in the paper "Photorealistic Scene Reconstruction by Voxel Coloring" [S1]. It was developed as a method to reconstruct 3D scenes from multiple color images using color consistency to distinguish surface voxels from background [S2, unofficial]. It is a foundational technique in volumetric reconstruction [S1].

## Sources
[S1] Integration of Voxel Colouring Technique in the Volumetric Textures Representation Based on Image Layers, https://doi.org/10.3844/jcssp.2006.600.606, fetched 2026-10-26
[S2] Accelerated volumetric reconstruction from uncalibrated camera views, http://doras.dcu.ie/157/, fetched 2026-10-26 (unofficial)
