# Point Sampling from Mesh
Also called: Barycentric Triangle Sampling, Triangle Sampling SDF

## Overview
Point Sampling from Mesh generates a surface point cloud by directly sampling points from the mesh triangles [S2, S3, unofficial]. It solves the problem of converting explicit triangular mesh representations into discrete point sets for downstream tasks such as Signed Distance Field (SDF) computation, neural rendering initialization, or physics simulation [S2, unofficial][S5, S6]. It differs from sibling methods that rely on spatial proximity constraints (e.g., [KD-Tree Guided Point Cloud Sampling](4715-kd-tree-guided-point-cloud-sampling.md)) by using direct geometric probability over triangle surfaces [S1, S3, unofficial].

## How it works
**Inputs:**
- Mesh vertices: Array of 3D coordinates [G].
- Mesh faces: Array of vertex indices defining triangles [G].
- `num_points`: Total number of points to sample. Default: 100,000,000 [S1, unofficial] or 10,000,000 [S2, unofficial].
- `device`: Execution device, either 'cpu' or a GPU identifier [S1, unofficial].

**Outputs:**
- Sampled points: Array of 3D coordinates [G].
- Face indices (optional): Array indicating which triangle each point lies on [S2, unofficial].
- Normals (optional): Array computed from the face normals of the corresponding triangles [S2, unofficial].

**Data Structures:**
- The mesh is represented as vertex and face arrays [G]. In GPU implementations, these are batched tensors of shape $(1, V, 3)$ and $(1, F, 3)$ [S1, unofficial].

**Algorithm Steps:**

1. **Preprocessing**:
   - If the input is a scene containing multiple meshes, combine them into a single mesh [S2, unofficial].
   - Compute the bounding radius if required by downstream consumers (e.g., SDF calculators) [G]. The bounding radius $R$ is calculated as $1.1 \times \max(\|v_i\|)$ for all vertices $v_i$ [S2, unofficial].

2. **Sampling Strategy Selection**:
   - **GPU Path**: Use a library function (e.g., PyTorch3D's `sample_points_from_meshes`) [S1, unofficial].
   - **CPU Path**: Use a library function (e.g., Trimesh's `sample_surface`) [S1, S2, unofficial].
   - **Manual Implementation**: Use Barycentric Coordinate Sampling [S3, unofficial].

3. **Barycentric Triangle Sampling (Manual Implementation)**:
   To sample uniformly from a triangle with vertices $A, B, C$:
   - Generate two independent random numbers $r_1, r_2 \sim U[0, 1]$ [S3, unofficial].
   - Compute the point $P$ using the formula:
     $$ P = (1 - \sqrt{r_1})A + \sqrt{r_1}(1 - r_2)B + r_2 C $$
   - This formula ensures uniform distribution over the triangle area [S3, unofficial].

4. **Batching**:
   - If `num_points` exceeds the memory or performance limits of a single call, split the sampling into batches [S1, unofficial].
   - For each batch, sample `batch_size` points (default 10,000,000) [S1, unofficial].
   - Concatenate the results and truncate to exactly `num_points` if oversampling occurs [S1, unofficial].

5. **Normal Computation**:
   - Retrieve the face normal for each sampled point using the associated face index [S2, unofficial].
   - Ensure normal orientation is consistent if required for SDF sign determination [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def sample_points_from_mesh(vertices, faces, num_points, batch_size=10000000):
    """
    Samples points uniformly from a mesh surface using barycentric coordinates.
    
    Args:
        vertices: np.ndarray of shape (V, 3)
        faces: np.ndarray of shape (F, 3)
        num_points: int, total points to sample
        batch_size: int, points per batch
        
    Returns:
        points: np.ndarray of shape (num_points, 3)
        face_indices: np.ndarray of shape (num_points,)
    """
    points_list = []
    face_indices_list = []
    
    num_batches = (num_points + batch_size - 1) // batch_size
    
    for i in range(num_batches):
        current_batch_size = min(batch_size, num_points - i * batch_size)
        
        # Select triangles uniformly
        triangle_indices = np.random.randint(0, len(faces), current_batch_size)
        
        # Get vertices for selected triangles
        A = vertices[faces[triangle_indices, 0]]
        B = vertices[faces[triangle_indices, 1]]
        C = vertices[faces[triangle_indices, 2]]
        
        # Generate random numbers for barycentric sampling [S3, unofficial]
        r1 = np.random.uniform(0, 1, current_batch_size)
        r2 = np.random.uniform(0, 1, current_batch_size)
        
        # Compute barycentric weights matching P = (1 - sqrt(r1))A + sqrt(r1)(1 - r2)B + r2C
        sqrt_r1 = np.sqrt(r1)
        w1 = 1.0 - sqrt_r1
        w2 = sqrt_r1 * (1.0 - r2)
        w3 = r2
        
        # Compute points
        sampled_pts = (w1[:, None] * A) + (w2[:, None] * B) + (w3[:, None] * C)
        
        points_list.append(sampled_pts)
        face_indices_list.append(triangle_indices)
        
    all_points = np.concatenate(points_list, axis=0)
    all_face_indices = np.concatenate(face_indices_list, axis=0)
    
    # Truncate to exact num_points if oversampled
    all_points = all_points[:num_points]
    all_face_indices = all_face_indices[:num_points]
    
    return all_points, all_face_indices
```

**Parameters:**
- `num_points`: Default 100,000,000 [S1, unofficial] or 10,000,000 [S2, unofficial].
- `batch_size`: Default 10,000,000 [S1, unofficial].
- `bounding_radius`: Optional. If `None`, calculated as $1.1 \times \max(\|v_i\|)$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Watertight Requirement**: The method assumes watertight meshes with correct face normals [S2, unofficial].
- **Incompatible Methods**: If using an SDF calculator that supports both 'sample' and 'depth' sign methods, selecting both is incompatible; the system automatically overrides `sign_method` to 'normal' [S2, unofficial].

## Subtopics

### [KD-Tree Guided Point Cloud Sampling](4715-kd-tree-guided-point-cloud-sampling.md)
Preprocesses ground truth point clouds by normalizing coordinates, estimating local surface density via KD-tree nearest neighbor distances, and generating augmented samples using noise scaled by the local density estimate. It differs from standard point sampling by relying on spatial proximity constraints to maintain density uniformity, whereas standard sampling relies on area-proportional probability. Choose it when uniform spatial distribution is required over irregular surfaces [G].

### [Area-Based Mesh Sampling](14310-area-based-mesh-sampling.md)
Generates points on a mesh surface where the number of points per triangle is determined by the triangle's area and a surface density parameter. It differs from [KD-Tree Guided Point Cloud Sampling](4715-kd-tree-guided-point-cloud-sampling.md) by relying on area-proportional probability rather than spatial proximity constraints to determine sampling density. Choose it when sampling density must strictly follow geometric area [G].

### Latent Vector to Point Cloud Generation
Determines the temporary filename for the mesh based on the input `fname` or a default 'create_trimesh_object_tmpfile' [S4, unofficial]. Calls either `create_mesh` or `create_mesh_speedup` depending on `meshcreator_type` ('original' or 'speedup') to generate the PLY mesh [S4, unofficial]. If mesh creation fails, returns `None` [S4, unofficial]. Samples points from the generated PLY mesh using `trimesh.sample.sample_surface` with the specified `num_points` [S4, unofficial]. Cleans up the temporary PLY file by removing it if `fname` was `None`, or renaming it to `fname` if provided [S4, unofficial]. Choose it when point clouds must be derived directly from learned latent representations [G].

### Gaussian Kernel Sampling for Simulation
Samples points from a NeuS mesh surface specifically for physics simulation to ensure uniform distribution, distinct from the trained Gaussian kernels used for rendering [S5]. It initializes GMLS kernels on simulation points $S_s$ and finds $k$ nearest neighbors from $S_s$ for each rendering point $p_{r,i}$ in $S_r$ [S5]. It interpolates deformation gradients $F$ similarly to positions [S5]. Sampling directly from trained Gaussian kernels is avoided as it results in uneven distribution and sparsely sampled regions [S5]. Choose it when simulation accuracy requires uniform surface coverage [G].

### Surface Point Cloud Generation
Returns an intermediate data structure containing a surface point cloud, scans, and a KD-tree, used for calculating SDFs multiple times or debugging [S2, unofficial]. It supports two methods: 'scan' (creating from scans) and 'sample' (sampling from mesh) [S2, unofficial]. It calculates a bounding radius if not provided [S2, unofficial]. Choose it when repeated SDF queries or debugging on the same mesh are needed [G].

### Farthest-Point Sampling for Kernel Initialization
Uses uniform area-based sampling to oversample points, then applies Farthest-Point Sampling (FPS) to select kernel locations [S6]. It also samples kernel attributes (colors, angles, anisotropies, sharpness, thresholds) from specific distributions (Uniform, Beta) and scales them to target ranges (e.g., sharpness 10-50, threshold 0.9-1.0) [S6]. Choose it when initializing Gaussian splatting kernels requires maximally spaced locations [G].

## Operating characteristics
- **Performance**: Not given in the sources.
- **Strengths**: Simple to implement; provides uniform coverage proportional to surface area; no need for explicit edge connectivity handling [S3, unofficial].
- **Limitations**: Requires watertight meshes [S2, unofficial].

## Background
The method originates from standard computational geometry techniques for uniform triangle sampling [S3, unofficial]. It has been widely adopted in computer graphics pipelines for generating point clouds from mesh assets, particularly in the context of neural rendering (e.g., NeuS, 3DGS) and SDF reconstruction [S1, S2, unofficial][S5, S6]. The specific implementation details (PyTorch3D vs. Trimesh) reflect a technical choice between GPU-accelerated workflows and CPU-based geometry processing [S1, S2, unofficial].

## Sources
[S1] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S2] mesh_to_sdf, https://github.com/marian42/mesh_to_sdf, fetched 2026-10-28 (unofficial)
[S3] PDF Generating Signed Distance Fields from Triangle Meshes using Vulkan ..., https://williamwhitehouse.dev/assets/projects/2023/sdf-gen/gen-sdf-from-meshes-using-vulkan-compute-report.pdf, fetched 2026-10-30 (unofficial)
[S4] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S5] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S6] Heat Kernel Textures the Geodesic Gaussians That Do Not Splat, https://doi.org/10.1007/978-3-032-37595-7_17, fetched 2026-10-29
