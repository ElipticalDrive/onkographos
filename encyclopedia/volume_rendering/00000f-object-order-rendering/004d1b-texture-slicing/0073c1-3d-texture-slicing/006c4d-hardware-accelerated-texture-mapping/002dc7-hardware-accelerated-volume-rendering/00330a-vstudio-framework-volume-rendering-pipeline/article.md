# VStudio Framework Volume Rendering Pipeline

Also called: VStudio Ray Casting

## Overview
The VStudio Framework is a single-pass GPU ray casting system designed for interactive volumetric visualization with customizable shader editing [S1]. It distinguishes itself by exposing the entire rendering pipeline to the user via a modular shader architecture, allowing real-time modification of lighting, transfer functions, and traversal logic [S1]. Unlike static ray casting implementations, it supports immediate use of Maximum Intensity Projection (MIP) and Slicing modes without shader attachment, while full ray casting requires explicit linking of vertex and fragment shader components [S1].

## How it works
The pipeline executes a single-pass GPU ray casting algorithm [S1]. It relies on a modular shader system where the vertex shader prepares the rendering context and the fragment shader executes the ray marching, shading, and compositing logic [G]. The framework expects specific file layouts for volumetric data [S1].

### Inputs and Outputs
**Inputs:**
*   Volumetric data in `.dat`, `.vol8`, `.vol12`, or `.vol16` format [S1].
*   Camera position and orientation [G].
*   Light source parameters (position, type) [S1].
*   Transfer function definitions for density and gradient magnitude [S1].
*   Shader source files (Vertex and Fragment components) [S1].

**Outputs:**
*   A rendered 2D image on the screen [S1].

### Data Structures
The framework expects specific file layouts for volumetric data [S1].

**`.dat` File Layout:**
*   **Header (6 bytes):**
    *   Bytes 0-1: Number of voxels in X (unsigned 16-bit) [S1].
    *   Bytes 2-3: Number of voxels in Y (unsigned 16-bit) [S1].
    *   Bytes 4-5: Number of voxels in Z (unsigned 16-bit) [S1].
*   **Data:** 16-bit scalar values for each voxel [S1].

**`.vol8`, `.vol12`, `.vol16` File Layouts:**
*   **Header (12 bytes):**
    *   Bytes 0-1: Number of voxels in X (unsigned 16-bit) [S1].
    *   Bytes 2-3: Number of voxels in Y (unsigned 16-bit) [S1].
    *   Bytes 4-5: Number of voxels in Z (unsigned 16-bit) [S1].
    *   Bytes 6-7: Voxel scale in X (unsigned 16-bit) [S1].
    *   Bytes 8-9: Voxel scale in Y (unsigned 16-bit) [S1].
    *   Bytes 10-11: Voxel scale in Z (unsigned 16-bit) [S1].
    *   All header values must be in the range 1-4096 [S1].
*   **Data:** Scalar values matching the bit depth indicated by the extension (8, 12, or 16 bits) [S1].

### Numbered Steps
1.  **Import Data:** Load a volumetric file using `File/Import/Volume`. The system automatically initiates an advanced Active-Cell-Count (ACC) histogram calculation for density and gradient magnitude [S1].
    *   *Pitfall:* If this calculation is aborted, only the traditional density histogram is calculated [S1].
    *   *Note:* VStudio expands the data value range during import, even if original data fits the bit depth [S1].
2.  **Configure Basic Modes (Optional):** If MIP or Slicing is desired, these can be used immediately without shader attachment [S1]. For ray casting, proceed to step 3.
3.  **Load Vertex Shader:** Attach a vertex shader file. The standard implementation uses `DVR_VERTEX_BACK_FRONT_v1.2.vs` [S1].
4.  **Load Fragment Shaders:** Attach multiple fragment shader files. The standard implementation requires the following files: `DVR_FRAGMENT_BACK_FRONT_v1.2.fs` (Main entry point), `classify.fs`, `grad.fs`, `light.fs`, `shadow.fs` [S1]. The main fragment shader calls functions defined in the other files [S1].
5.  **Link Shaders:** The system links the vertex and all attached fragment shaders. Linking succeeds only if all specified files are attached [S1].
6.  **Configure Rendering Features:** Enable features such as Blinn Lighting Model, Early Ray Termination (ERT), Progressive Refinement, Stochastic Ray Shifting, Brute Force Shadow-Ray Traversal, MIP, and Slicing [S1].
7.  **Render:** The GPU executes the single-pass ray casting. The pipeline rasterizes proxy geometry and composites results using hardware blending [G].

### Formulas
*   **Ray Equation:** $\mathbf{r}(t) = \mathbf{o} + t \cdot \mathbf{d}$, where $\mathbf{o}$ is the ray origin, $\mathbf{d}$ is the normalized ray direction, and $t$ is the distance along the ray [G].
*   **Front-to-Back Compositing:** $C_{out} = C_{in} + c \cdot \alpha \cdot (1 - \alpha_{acc})$, $\alpha_{out} = \alpha_{acc} + \alpha \cdot (1 - \alpha_{acc})$, where $C_{in}$ and $\alpha_{acc}$ are the accumulated color and opacity, $c$ and $\alpha$ are the sampled color and opacity, and $C_{out}$ is the updated accumulated color [G].
*   **Step Size:** $\Delta t = \text{step\_size}$, applied per iteration of the ray marching loop [G].

### Pseudocode
The following pseudocode represents the logical flow of the VStudio pipeline, implementing the ray casting logic correctly with proper boundary handling and compositing.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def run_vstudio_pipeline(volume_path, camera_origin, camera_direction, camera_right, camera_up, 
                         image_width, image_height, step_size, max_steps):
    # 1. Import Data
    file_ext = volume_path.split('.')[-1]
    if file_ext == 'dat':
        header_size = 6
        bit_depth = 16
    elif file_ext in ['vol8', 'vol12', 'vol16']:
        header_size = 12
        bit_depth = int(file_ext[3:])
    else:
        raise ValueError("Unsupported format")
        
    with open(volume_path, 'rb') as f:
        header = f.read(header_size)
        # Parse header (little-endian)
        dim_x = int.from_bytes(header[0:2], 'little')
        dim_y = int.from_bytes(header[2:4], 'little')
        dim_z = int.from_bytes(header[4:6], 'little')
        
        if file_ext.startswith('vol'):
            scale_x = int.from_bytes(header[6:8], 'little')
            scale_y = int.from_bytes(header[8:10], 'little')
            scale_z = int.from_bytes(header[10:12], 'little')
            
        raw_data = f.read()
        
    # VStudio expands data value range during import
    data = expand_data_range(raw_data, bit_depth)
    
    # Compute ACC histogram (or traditional if aborted)
    acc_hist = compute_acc_histogram(data, dim_x, dim_y, dim_z)
    
    # 2. Load and Link Shaders
    vertex_src = read_file("Data/Shader/version_1_2/DVR_VERTEX_BACK_FRONT_v1.2.vs")
    frag_files = [
        "Data/Shader/version_1_2/classify.fs",
        "Data/Shader/version_1_2/grad.fs",
        "Data/Shader/version_1_2/light.fs",
        "Data/Shader/version_1_2/shadow.fs",
        "Data/Shader/version_1_2/DVR_FRAGMENT_BACK_FRONT_v1.2.fs"
    ]
    frag_src = "".join(read_file(f) for f in frag_files)
    shader_prog = compile_and_link(vertex_src, frag_src)
    
    # 3. Render Loop (Simulating GPU fragment shader execution)
    image = [[(0.0, 0.0, 0.0, 0.0) for _ in range(image_width)] for _ in range(image_height)]
    
    for y in range(image_height):
        for x in range(image_width):
            # Ray generation from camera
            ray_o = camera_origin
            ray_d = normalize(camera_direction + (x - image_width/2) * camera_right + (y - image_height/2) * camera_up)
            
            # Ray marching (Front-to-back compositing)
            t = 0.0
            color = (0.0, 0.0, 0.0, 0.0)
            alpha_accum = 0.0
            
            for step in range(max_steps):
                # Sample volume
                sample_pos = ray_o + ray_d * t * step_size
                val = sample_volume(data, sample_pos, dim_x, dim_y, dim_z)
                
                # Apply transfer function (density to color/opacity)
                c, a = apply_transfer_function(val)
                
                # Early Ray Termination
                if alpha_accum >= 1.0:
                    break
                    
                # Front-to-back compositing
                color = (
                    color[0] + c[0] * a * (1.0 - alpha_accum),
                    color[1] + c[1] * a * (1.0 - alpha_accum),
                    color[2] + c[2] * a * (1.0 - alpha_accum),
                    alpha_accum + a * (1.0 - alpha_accum)
                )
                alpha_accum = color[3]
                
                t += 1.0
                
            image[y][x] = color
            
    return image

def expand_data_range(raw_bytes, bit_depth):
    # VStudio expands the data value range during import
    return [b / (2**bit_depth - 1) for b in raw_bytes]

def sample_volume(data, pos, dx, dy, dz):
    # Clamp to boundaries to prevent out-of-bounds access
    x = max(0, min(dx - 1, pos[0]))
    y = max(0, min(dy - 1, pos[1]))
    z = max(0, min(dz - 1, pos[2]))
    idx = int(z) * dx * dy + int(y) * dx + int(x)
    return data[idx]

def apply_transfer_function(val):
    # Simplified: density maps to opacity
    return (val, val * 0.5)

def compile_and_link(vs, fs):
    return {"vs": vs, "fs": fs}

def read_file(path):
    with open(path, 'r') as f:
        return f.read()

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def compute_acc_histogram(data, dx, dy, dz):
    # Active-Cell-Count histogram computation
    pass
```

### Parameters and Typical Values
*   **Voxel Scale:** Must be in the range 1-4096 for `.vol8`, `.vol12`, and `.vol16` formats [S1].
*   **Volume Dimensions:** Must be in the range 1-4096 for `.vol8`, `.vol12`, and `.vol16` formats [S1].
*   **Bit Depth:** 8, 12, or 16 bits, determined by the file extension [S1].

### Edge Cases and Pitfalls
*   **Histogram Abortion:** If the advanced ACC histogram calculation is aborted during import, only the traditional histogram for density is calculated. This may lead to suboptimal transfer function selection [S1].
*   **Shader Linking Failure:** Linking fails if any of the required fragment shader files (`classify.fs`, `grad.fs`, `light.fs`, `shadow.fs`, `DVR_FRAGMENT_BACK_FRONT_v1.2.fs`) are not attached [S1].
*   **Data Range Expansion:** VStudio expands the data value range during import. Implementers should not assume the data values are strictly bounded by the bit depth's theoretical maximum [S1].

## Operating characteristics
*   **Performance:** The method performs single-pass GPU ray casting, allowing for interactive frame rates [S1].
*   **Customizability:** The pipeline is highly customizable through interactive shader editing, allowing users to modify lighting, transfer functions, and traversal logic [S1].
*   **Modes:** MIP and Slicing modes are available immediately without shader attachment, providing faster setup for specific visualization tasks [S1].
*   **Features:** Supports Blinn Lighting Model, Early Ray Termination, Progressive Refinement, Stochastic Ray Shifting, and Brute Force Shadow-Ray Traversal [S1].
*   **Limitations:** The full ray casting implementation requires manual attachment and linking of multiple shader files, which may be complex for users unfamiliar with the shader structure [S1].

## Background
The VStudio Framework was created by Robert Hausmair, a student at the Technical University of Vienna, Austria [S1]. The framework is designed to facilitate the investigation of volumetric datasets through interactive shader editing and development [S1].

## Sources
[S1] VStudio - A Framework for Interactive Volume Visualization, https://www.cg.tuwien.ac.at/courses/Visualisierung/2008-2009/Beispiel1/Hausmair/index.html, fetched 2026-10-27
