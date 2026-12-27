# Volume Rendering Pipeline

Also called: CRIO Process, Classification, Reflection, Illumination, Opacity, Rendering Stages, Direct Volume Rendering (DVR) Pipeline, Shading and Classification Pipeline, VolumeRenderer forward method

## Overview
The Volume Rendering Pipeline is a conceptual and implementation structure for Direct Volume Rendering (DVR) that processes scalar field data through a sequence of stages to generate a 2D image without fitting geometric primitives [S1, unofficial][S2, unofficial][S3, unofficial]. It solves the problem of visualizing internal structures of 3D volumetric data by treating each sample point as a semi-transparent, light-emitting, and reflective cloud [S4, unofficial][S5, unofficial]. Unlike [Fragment List-Based Rendering Pipeline](3488-fragment-list-based-rendering-pipeline.md) which aggregates fragments, or [Deferred Rendering Pipeline](10584-deferred-rendering-pipeline.md) which decouples shading from visibility, this pipeline typically follows a sequential object-order or image-order flow where classification and shading are applied to sample values before compositing [S2, unofficial][S3, unofficial].

## How it works
The pipeline consists of six primary stages: Data Traversal, Interpolation, Gradient Computation, Classification, Shading and Illumination, and Compositing [S1, unofficial]. While implementations vary (e.g., pre-classification vs. post-classification), the canonical structure described in foundational literature [S2, unofficial][S3, unofficial] operates as follows:

### Inputs and Outputs
*   **Input:** A 3D scalar field $f_0(x_i)$ defined at voxel locations $x_i = (x_i, y_j, z_k)$ [S3, unofficial].
*   **Output:** A 2D image where each pixel $(u, v)$ has a color $C_\lambda(u, v)$ and opacity $\alpha(u, v)$ [S3, unofficial].

### Data Structures
*   **Voxel Database:** Stores prepared scalar values $f_1(x_i)$, colors $c_\lambda(x_i)$, and opacities $\alpha(x_i)$ for each voxel [S3, unofficial].
*   **Ray Bundle:** A set of rays cast from the observer eyepoint, each defined by an origin and direction [S2, unofficial][S3, unofficial].
*   **Sample Locations:** For each ray, $K$ evenly spaced locations $x_j$ are computed along the ray segment within the volume bounds [S2, unofficial][S3, unofficial].

### Numbered Steps

1.  **Data Preparation and Traversal:**
    Acquired values $f_0(x_i)$ are processed to correct for non-orthogonal grids, motion, or contrast, producing prepared values $f_1(x_i)$ [S3, unofficial]. Data traversal determines which voxels or cells are intersected by the viewing rays [S1, unofficial].

2.  **Shading (Pre-Interpolation Variant):**
    In the pipeline described by Levoy [S2, unofficial][S3, unofficial], shading is applied to the voxel values *before* ray casting. The prepared values $f_1(x_i)$ are input to a shading model (e.g., using local gradient vectors as surface normals) to yield an array of voxel colors $c_\lambda(x_i)$ for $\lambda \in \{r, g, b\}$ [S3, unofficial].

3.  **Classification (Pre-Interpolation Variant):**
    In parallel or subsequent to shading, $f_1(x_i)$ is input to a classification procedure (transfer functions) to yield an array of voxel opacities $\alpha(x_i)$ [S3, unofficial]. Unwanted data values are assigned an opacity of zero [S6].

4.  **Ray Casting and Resampling (Interpolation):**
    Rays are cast from the observer eyepoint [S2, unofficial][S3, unofficial]. For each ray, sample colors $c_\lambda(\tilde{x}_i)$ and opacities $\alpha(\tilde{x}_i)$ are computed by resampling the voxel database at $K$ evenly spaced locations $\tilde{x}_i$ along the ray [S3, unofficial].
    *   **Interpolation Method:** Trilinear interpolation is performed using the colors and opacities of the eight voxels closest to each sample location $\tilde{x}_i$ [S2, unofficial][S3, unofficial][S6].

5.  **Gradient Computation (Optional/Alternative):**
    If not done in step 2, gradients $\nabla f$ are computed at sample positions (typically via central differences) to provide surface normals for directional lighting or Phong shading [S1, unofficial].

6.  **Compositing:**
    A fully opaque background of color $c_{bkg, \lambda}$ is draped behind the dataset [S3, unofficial]. Colors and opacities are merged in back-to-front order using the transparency formula [S2, unofficial][S3, unofficial]:
    $$
    C_{out, \lambda}(\tilde{u}_i) = C_{in, \lambda}(\tilde{u}_i)(1 - \alpha(\tilde{x}_i)) + c_\lambda(\tilde{x}_i)\alpha(\tilde{x}_i)
    $$
    where $C_{in}$ is the accumulated color from previous samples (or background for the first sample), and $C_{out}$ is the result after incorporating the current sample [S3, unofficial]. This is repeated for all $K$ samples to yield the final pixel color $C_\lambda(\tilde{u}_i)$ [S3, unofficial].

### Pseudocode
The following pseudocode implements the canonical pre-classification pipeline described in [S3, unofficial] and [S2, unofficial]. It is self-contained and defines all required operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_rendering_pipeline(volume_data, camera, image_width, image_height, num_samples_per_ray):
    """
    Implements the standard Direct Volume Rendering pipeline with pre-classification.
    
    Args:
        volume_data: 3D list of scalars f0(xi).
        camera: Dict with 'origin' (x,y,z) and 'direction' (x,y,z).
        image_width: Width of the output image.
        image_height: Height of the output image.
        num_samples_per_ray: K, number of sample locations along each ray.
        
    Returns:
        image_color: 2D list of RGB colors.
        image_opacity: 2D list of opacities.
    """
    # Step 1: Data Preparation (identity for this implementation)
    prepared_values = volume_data 
    
    # Step 2 & 3: Pre-classification (Shading and Classification per voxel)
    voxel_colors = compute_voxel_colors(prepared_values)
    voxel_opacities = compute_voxel_opacities(prepared_values)
    
    # Initialize output buffers
    image_color = [[[0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]
    image_opacity = [[0.0 for _ in range(image_width)] for _ in range(image_height)]
    
    # Background color (fully opaque)
    background_color = [0.0, 0.0, 0.0]
    background_opacity = 1.0
    
    # Step 4 & 6: Ray Casting, Resampling, and Compositing
    for y in range(image_height):
        for x in range(image_width):
            ray_origin = camera['origin']
            ray_direction = camera['direction']
            
            # Determine intersection with volume bounding box [G]
            t_min, t_max = compute_ray_box_intersection(ray_origin, ray_direction, volume_data)
            
            if t_max <= t_min:
                image_color[y][x] = background_color
                image_opacity[y][x] = background_opacity
                continue
                
            # Step 4: Resampling
            step_size = (t_max - t_min) / num_samples_per_ray
            sample_positions = []
            for k in range(num_samples_per_ray):
                t = t_min + (k + 0.5) * step_size
                pos = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
                sample_positions.append(pos)
            
            # Interpolate colors and opacities at sample positions
            sample_colors = []
            sample_opacities = []
            for pos in sample_positions:
                c = trilinear_interpolate(voxel_colors, pos)
                a = trilinear_interpolate(voxel_opacities, pos)
                sample_colors.append(c)
                sample_opacities.append(a)
            
            # Step 6: Back-to-Front Compositing
            acc_color = list(background_color)
            acc_opacity = background_opacity
            
            for k in range(num_samples_per_ray - 1, -1, -1):
                c_k = sample_colors[k]
                a_k = sample_opacities[k]
                
                acc_color = [acc_color[i] * (1 - a_k) + c_k[i] * a_k for i in range(3)]
                acc_opacity = acc_opacity * (1 - a_k)
                
            image_color[y][x] = acc_color
            image_opacity[y][x] = 1.0 - acc_opacity
            
    return image_color, image_opacity

def compute_gradients(values):
    dims = (len(values), len(values[0]), len(values[0][0]))
    grads = [[[0.0, 0.0, 0.0] for _ in range(dims[2])] for _ in range(dims[1])]
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                dx = values[i][j][min(k+1, dims[2]-1)] - values[i][j][max(k-1, 0)]
                dy = values[i][min(j+1, dims[1]-1)][k] - values[i][max(j-1, 0)][k]
                dz = values[min(i+1, dims[0]-1)][j][k] - values[max(i-1, 0)][j][k]
                grads[i][j][k] = [dx, dy, dz]
    return grads

def compute_voxel_colors(values):
    grads = compute_gradients(values)
    colors = [[[0.0, 0.0, 0.0] for _ in range(len(values[0][0]))] for _ in range(len(values[0]))]
    light_dir = [0.0, 0.0, 1.0] # [G] Standard default light direction
    for i in range(len(values)):
        for j in range(len(values[0])):
            for k in range(len(values[0][0])):
                normal = grads[i][j][k]
                norm_len = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
                if norm_len > 0:
                    normal = [n/norm_len for n in normal]
                intensity = max(0.0, normal[0]*light_dir[0] + normal[1]*light_dir[1] + normal[2]*light_dir[2])
                val = values[i][j][k]
                colors[i][j][k] = [val * intensity, val * intensity, val * intensity]
    return colors

def compute_voxel_opacities(values):
    opacities = [[[0.0 for _ in range(len(values[0][0]))] for _ in range(len(values[0]))] for _ in range(len(values))]
    for i in range(len(values)):
        for j in range(len(values[0])):
            for k in range(len(values[0][0])):
                val = values[i][j][k]
                opacities[i][j][k] = map_opacity(val)
    return opacities

def map_opacity(val):
    # [G] Simple linear transfer function mapping [0, 1] to [0, 1]
    return max(0.0, min(1.0, val))

def trilinear_interpolate(data, point):
    # [G] Standard trilinear interpolation
    dims = (len(data), len(data[0]), len(data[0][0]))
    x, y, z = point
    x0, x1 = int(x), min(int(x)+1, dims[0]-1)
    y0, y1 = int(y), min(int(y)+1, dims[1]-1)
    z0, z1 = int(z), min(int(z)+1, dims[2]-1)
    fx, fy, fz = x-x0, y-y0, z-z0
    
    def lerp(a, b, t): return a + t * (b - a)
    
    c000 = data[x0][y0][z0]; c100 = data[x1][y0][z0]
    c010 = data[x0][y1][z0]; c110 = data[x1][y1][z0]
    c001 = data[x0][y0][z1]; c101 = data[x1][y0][z1]
    c011 = data[x0][y1][z1]; c111 = data[x1][y1][z1]
    
    if isinstance(c000, list): # Vector (color)
        res = [0.0, 0.0, 0.0]
        for i in range(3):
            v00 = lerp(c000[i], c100[i], fx); v10 = lerp(c010[i], c110[i], fx)
            v01 = lerp(c001[i], c101[i], fx); v11 = lerp(c011[i], c111[i], fx)
            v0 = lerp(v00, v10, fy); v1 = lerp(v01, v11, fy)
            res[i] = lerp(v0, v1, fz)
        return res
    else: # Scalar (opacity)
        v00 = lerp(c000, c100, fx); v10 = lerp(c010, c110, fx)
        v01 = lerp(c001, c101, fx); v11 = lerp(c011, c111, fx)
        v0 = lerp(v00, v10, fy); v1 = lerp(v01, v11, fy)
        return lerp(v0, v1, fz)

def compute_ray_box_intersection(origin, direction, volume_data):
    # [G] Standard slab method for AABB intersection
    dims = (len(volume_data), len(volume_data[0]), len(volume_data[0][0]))
    t_min = -float('inf'); t_max = float('inf')
    for i in range(3):
        d = direction[i]
        if abs(d) < 1e-8:
            if origin[i] < 0 or origin[i] >= dims[i]:
                return 0.0, 0.0
        else:
            t1 = (0 - origin[i]) / d
            t2 = (dims[i] - 1 - origin[i]) / d
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_max < t_min:
        return 0.0, 0.0
    return t_min, t_max
```

### Parameters
*   **K:** Number of evenly spaced sample locations along a viewing ray [S2, unofficial][S3, unofficial].
*   **Interpolation Method:** Trilinear interpolation is standard for resampling from the eight closest voxels [S6].
*   **Shading Parameters:** Light source position and viewpoint position are adjustable [S6].

### Edge Cases and Pitfalls
*   **Performance Cost:** Shading and interpolation between the eight voxels of a cell are high-cost operations; they can be switched off for performance but reduce quality [S6].
*   **Precision:** The recursive transparency formula is robust despite garbled LaTeX expansions in some sources [S2, unofficial].
*   **Boundary Conditions:** Rays that do not intersect the volume bounding box return the background color [G].

## Subtopics

### [Post-classification Shading Pipeline](7545-post-classification-shading-pipeline.md)
The Post-classification Shading Pipeline (also known as Post-DVRI) is a volume rendering model where raw volume density values are interpolated by the ray first, and the resulting interpolated values are then mapped to color and opacity via transfer functions, followed by shading. This approach solves the blurring artifacts inherent in pre-classification methods by ensuring that high-frequency details in transfer functions are resolved after interpolation. It is distinct from the Pre-classification Shading Pipeline, which classifies discrete voxel values before interpolation, resulting in blurry edges and loss of fine detail under magnification.

### Two-stage Rendering Pipeline for Non-Clipped Structures
A pipeline split into two parallel stages to render important pathological structures with different parameters even if they lie in a clipping area, while rendering anatomical structures normally [S7]. Stage 1 renders anatomical structures that are not clipped away using standard volume rendering steps. Stage 2 renders important structures (e.g., vessels, pathological tissue) that are excluded from clipping, using specific rendering parameters (gradient computation, classification, lighting) [S7].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Conceptually simple; allows independent tuning of shading and classification [S2, unofficial]; effective for visualizing surfaces from sampled scalar functions [S2, unofficial].
*   **Limitations:** Pre-classification can cause blurring of transfer function details [S3, unofficial]; high computational cost for shading and interpolation [S6]; requires careful handling of gradient computation for accurate normals [S1, unofficial].
*   **When to use:** When high-quality surface visualization is required and computational resources allow for per-voxel shading or per-sample interpolation [S2, unofficial][S6].

## Background
The volume rendering pipeline was formalized in the late 1980s, specifically with Marc Levoy's 1988 presentation at the SPIE Medical Imaging II conference describing the pipeline with data preparation, shading, classification, ray casting, and compositing [S2, unofficial][S3, unofficial]. The term "CRIO" (Classification, Reflection, Illumination, Opacity) was used in early feed-forward splatting algorithms to describe the conceptual treatment of samples [S4, unofficial]. The pipeline is a foundational component of Direct Volume Rendering (DVR) and is implemented in various tools, including the freeware DVR by G. Matzka [S6].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA193649: Rendering of Surfaces from Volume Data,, https://archive.org/details/DTIC_ADA193649, fetched 2026-10-26 (unofficial)
[S3] [PDF] Display of Surfaces from Volume Data, https://graphics.stanford.edu/papers/volume-cga88/volume.pdf, fetched 2026-10-26 (unofficial)
[S4] A Parallel, Feed-Forward Volume Rendering Algorithm, https://www.cs.unc.edu/techreports/91-029.pdf, fetched 2026-10-27 (unofficial)
[S5] Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, https://github.com/Fhz2346/Neural-Volume-Rendering-and-Surface-Rendering, fetched 2026-10-27 (unofficial)
[S6] Direct Volume Rendering, https://www.cg.tuwien.ac.at/courses/Visualisierung/1999-2000/Ergebnisse/MatzkaG/index.html, fetched 2026-10-30
[S7] High-Quality Multimodal Volume Visualization of Intracerebral Pathological Tissue, https://doi.org/10.2312/vcbm/vcbm08/167-176, fetched 2026-10-26
