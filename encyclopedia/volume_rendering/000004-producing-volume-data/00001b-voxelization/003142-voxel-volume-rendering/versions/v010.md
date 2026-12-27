# Voxel Volume Rendering

Also called: Block model rendering, Shader-driven voxel volume, Voxel Space Volume Rendering

## Overview
Voxel Volume Rendering is a technique that renders a 3D scalar field directly by projecting light absorption and emission through a discretized grid of voxels, visualizing internal density variations without surface extraction [S1, unofficial][S3, unofficial][S4, unofficial]. It solves the problem of visualizing volumetric data by mapping opacity and color at voxel locations, relying on ray shooting through the volume rather than polygon intersection checks [S1, unofficial][S2, unofficial]. Unlike traditional polygon-based methods, its performance is independent of the geometric complexity of the underlying data; increasing the voxel field resolution increases memory usage but does not significantly impact rendering speed because the number of rays shot remains constant [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A 3D scalar field represented as a voxel grid (e.g., `Float32Array` of dimensions $N_x \times N_y \times N_z$) [S4, unofficial].
- **Input**: A transfer function mapping scalar values to color and opacity [S3, unofficial][S4, unofficial].
- **Input**: Camera parameters (position, focal point, view-up) [S3, unofficial].
- **Output**: A 2D image where each pixel represents the accumulated color and opacity along a ray cast through the volume [S1, unofficial][S4, unofficial].

**Data Structures**
- **Voxel Grid**: A 1D array (e.g., `Float32Array`) storing scalar values for each voxel. Memory usage scales with $N^3$ (e.g., $64^3 \approx 1$ MB, $128^3 \approx 8$ MB) [S4, unofficial].
- **Texture**: The grid is uploaded as a 3D texture (e.g., `Data3DTexture`) for GPU sampling [S4, unofficial].
- **Transfer Function**: A mapping (e.g., "Viridis" preset or two-stop gradient) defining color $C(v)$ and opacity $\alpha(v)$ for scalar value $v$ [S3, unofficial][S4, unofficial].

**Steps**
1. **Data Preparation**: Load the 3D dataset and associate the scalar array with the rendering proxy [S3, unofficial]. If generating from samples, evaluate an interpolation kernel (e.g., IDW) onto a voxel grid of specified dimensions [S4, unofficial].
2. **Transfer Function Application**: Apply a transfer function to map scalar values to color and opacity. Parameters include `displayMin`/`displayMax` for the value range, `opacity` for global scaling, and `threshold` for alpha cutoff [S3, unofficial][S4, unofficial].
3. **Camera Setup**: Reset the camera and set explicit position, focal point, and view-up vector [S3, unofficial].
4. **Ray Marching**: For each pixel, cast a ray through the volume. Sample the 3D texture at regular intervals along the ray [S4, unofficial].
5. **Compositing**: Perform front-to-back compositing. For each step, sample the texture value $v$. [S4, unofficial] If $v$ is a nodata sentinel (e.g., $< -1e29$), skip the step [S4, unofficial]. Otherwise, compute color $C$ and opacity $\alpha$ using the transfer function. [S4, unofficial] Update the accumulated color $C_{acc}$ and opacity $A_{acc}$:
   $$ C_{acc} = C_{acc} + C \cdot \alpha \cdot (1 - A_{acc}) $$
   $$ A_{acc} = A_{acc} + \alpha \cdot (1 - A_{acc}) $$
6. **Rendering**: Render the accumulated color to the screen. Support "block mode" (snapping raymarching to voxel centers for a crisp look) or "smooth compositing" [S4, unofficial].

**Pseudocode**
```python
def render_voxel_volume(voxel_grid, dims, transfer_function, camera, image_width, image_height):
    """
    Render a voxel volume using front-to-back ray marching.
    Assumes the volume occupies the unit cube [0,1]^3.
    """
    image = [[ [0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]
    
    for y in range(image_height):
        for x in range(image_width):
            ray_origin = camera.position
            ray_direction = normalize([x - image_width/2, y - image_height/2, -1.0])
            
            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_opacity = 0.0
            
            step_size = 1.0 / max(dims)
            max_steps = sum(dims) * 2
            
            for step in range(max_steps):
                current_pos = [ray_origin[i] + ray_direction[i] * (step * step_size) for i in range(3)]
                
                if not is_inside_volume(current_pos, dims):
                    break
                
                voxel_value = sample_voxel(voxel_grid, current_pos, dims)
                
                if voxel_value < -1e29:
                    continue
                
                color, opacity = transfer_function(voxel_value)
                
                alpha_contribution = opacity * (1.0 - accumulated_opacity)
                accumulated_color = [accumulated_color[i] + color[i] * alpha_contribution for i in range(3)]
                accumulated_opacity = accumulated_opacity + alpha_contribution
                
                if accumulated_opacity >= 1.0:
                    break
            
            image[y][x] = accumulated_color
            
    return image

def sample_voxel(voxel_grid, pos, dims):
    x = pos[0] * dims[0]
    y = pos[1] * dims[1]
    z = pos[2] * dims[2]
    
    if x < 0 or x >= dims[0] or y < 0 or y >= dims[1] or z < 0 or z >= dims[2]:
        return -1e30
    
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = min(x0 + 1, dims[0] - 1), min(y0 + 1, dims[1] - 1), min(z0 + 1, dims[2] - 1)
    fx, fy, fz = x - x0, y - y0, z - z0
    
    def get_val(ix, iy, iz):
        return voxel_grid[ix + iy * dims[0] + iz * dims[0] * dims[1]]
        
    v000 = get_val(x0, y0, z0)
    v100 = get_val(x1, y0, z0)
    v010 = get_val(x0, y1, z0)
    v110 = get_val(x1, y1, z0)
    v001 = get_val(x0, y0, z1)
    v101 = get_val(x1, y0, z1)
    v011 = get_val(x0, y1, z1)
    v111 = get_val(x1, y1, z1)
    
    v00 = v000 + fx * (v100 - v000)
    v10 = v010 + fx * (v110 - v010)
    v01 = v001 + fx * (v101 - v001)
    v11 = v011 + fx * (v111 - v011)
    
    v0 = v00 + fy * (v10 - v00)
    v1 = v01 + fy * (v11 - v01)
    
    return v0 + fz * (v1 - v0)

def is_inside_volume(pos, dims):
    x, y, z = pos[0] * dims[0], pos[1] * dims[1], pos[2] * dims[2]
    return 0 <= x < dims[0] and 0 <= y < dims[1] and 0 <= z < dims[2]

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/length, v[1]/length, v[2]/length]
```

**Parameters**
- **Resolution**: Voxel grid dimensions (e.g., $64 \times 64 \times 64$) [S1, unofficial][S4, unofficial].
- **Image Resolution**: Output image dimensions (e.g., $1600 \times 1200$) [S3, unofficial].
- **Transfer Function Preset**: Colormap and opacity mapping (e.g., "Viridis") [S3, unofficial].
- **Display Min/Max**: Range of values mapped to the color transfer function (e.g., 0 to 500) [S4, unofficial].
- **Opacity**: Global opacity of the volume (e.g., 0.4) [S4, unofficial].
- **Threshold**: Minimum value for a voxel to be rendered (alpha cutoff, e.g., 0.1) [S4, unofficial].
- **Re-sampling Distance**: Distance between samples along the ray. [S2, unofficial] Commonly equal to or slightly smaller than the voxel size [S2, unofficial].

**Edge Cases and Pitfalls**
- **Numeric Instability**: Observed in software implementations, resolved using rounding functions [S1, unofficial].
- **Nodata Values**: Voxels with sentinel values (e.g., $< -1e29$) must be skipped to avoid artifacts [S4, unofficial].
- **Spatial Error**: The spatial error bound is maximal for points in the center of a unit cell, appearing as vague cubes. [S2, unofficial] Decreasing re-sampling distance has little effect on perceived quality [S2, unofficial].
- **Performance Scaling**: Rendering time depends on the number of voxels. [S2, unofficial] Reducing error bound by a factor of two increases dataset size by a factor of eight [S2, unofficial].

## Subtopics

### [Simple Shader (3D Texture Mapping)](12431-simple-shader-3d-texture-mapping.md)
The Simple Shader performs basic volume rendering of a 3D scalar field by mapping the volume texture onto polygonal geometry generated from slicing the volumetric data. It solves the problem of visualizing voxel data without applying complex shading models or transfer functions, relying instead on the hardware's native 3D texture interpolation and blending capabilities. Unlike the Tagging Shader, which masks regions via a secondary volume, or the LUT Shader, which applies dynamic color mapping, the Simple Shader relies on hardware 3D texture interpolation and blending of the raw volume data. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) by utilizing the `vzTMRenderAction` infrastructure to manage the rendering pass and back-to-front compositing.

### [Super resolution volume rendering](15901-super-resolution-volume-rendering.md)
Super resolution volume rendering is a technique that visualizes sharp surfaces located between voxels by calculating and shading the intermediate difference volume gradient at re-sampling locations, rather than interpolating voxel opacities. It solves the problem of low perceived resolution in standard voxel volume rendering, where classification at voxel locations causes semi-transparent artifacts and limits detail to the voxel size. It sets itself apart from [Voxel Volume Rendering](6488-voxel-volume-rendering.md) by performing classification and shading at arbitrary re-sampling locations on the ray instead of at discrete voxel centers, and from [Simple Shader (3D Texture Mapping)](12431-simple-shader-3d-texture-mapping.md) by explicitly computing volume gradients for shading at these intermediate points.

### [Layered Voxel Rendering](21422-layered-voxel-rendering.md)
Layered Voxel Rendering is a real-time technique that converts a 3D voxel scene into a stack of 2D pre-shaded image slices, composited from bottom to top to simulate depth. It differs from standard ray-marched voxel rendering by moving volumetric shading and occlusion calculations to a static pre-processing phase, leaving only 2D image transformations for the final render. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) and contrasts with [Simple Shader (3D Texture Mapping)](12431-simple-shader-3d-texture-mapping.md) and [Super resolution volume rendering](15901-super-resolution-volume-rendering.md).

### [Layered Volume Rendering with Domain Splitting](24213-layered-volume-rendering-with-domain-splitting.md)
This method renders a 3D scalar field by splitting the ray traversal domain into distinct spatial regions (domains) based on volume bounding boxes, accumulating color and opacity per layer to support multi-layer compositing. It differs from standard voxel volume rendering by explicitly managing domain boundaries and storing intermediate layer results in separate image buffers, allowing for post-processing or multi-pass compositing of distinct volume segments. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) by adding domain-aware ray marching and layer storage.

### GPU Volume Ray Casting with Transform Support
A rendering technique that displays volumetric data on the GPU via a fragment shader using volume ray casting [S1, unofficial]. It extends the base Three.js volume shader to support independent translation, rotation, and scaling of the volume, which the original shader did not support [S5]. It solves the problem of rigid volume rendering by allowing the volume to be transformed independently of the camera [S5]. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) by rewriting the shader to include matrix transformations for the volumetric data [S5].

## Operating characteristics
**Time and Memory Complexity**
- **Memory**: Scales with the volume of the voxel grid, $O(N_x N_y N_z)$. For a $64^3$ grid, memory is $\approx 1$ MB; for $128^3$, $\approx 8$ MB; for $256^3$, $\approx 64$ MB [S4, unofficial].
- **Time**: Rendering time is largely independent of the voxel count for a fixed image resolution, as the number of rays is constant. [S1, unofficial] However, it depends on the number of voxels traversed per ray [S1, unofficial]. Reducing the spatial error bound by a factor of two increases dataset size and rendering time by a factor of eight [S2, unofficial].

**Measured Performance**
- Pure software rendering achieved 25 fps at 600x600 resolution with a $64^3$ voxel field [S1, unofficial].
- GPU-based rendering allows for real-time tweaking of display parameters (min/max, opacity, threshold) without re-uploading the texture [S4, unofficial].

**Strengths and Limitations**
- **Strengths**: Performance is independent of geometric complexity; increasing voxel resolution increases memory but not ray count [S1, unofficial]. Supports real-time parameter adjustment [S4, unofficial].
- **Limitations**: Perceived quality is limited by voxel size, appearing as vague cubes [S2, unofficial]. Decreasing re-sampling distance has little effect on quality [S2, unofficial]. High resolution requires significant memory [S4, unofficial].

**When to Use**
- Use for visualizing large scalar fields where geometric complexity is high or unknown [S1, unofficial].
- Use when real-time parameter adjustment is needed [S4, unofficial].

**When Not to Use**
- Use when high perceived resolution is critical without significant memory overhead [S2, unofficial].
- Use when complex shading models are required beyond simple transfer functions [S1, unofficial].

## Background
Voxel Volume Rendering was implemented by Jeroen Baert, who demonstrated its efficiency by achieving 25 fps at 600x600 resolution with a $64^3$ voxel field using pure software rendering [S1, unofficial]. The method is based on the principle of ray shooting through a discretized field, avoiding polygon intersection checks [S1, unofficial]. It has been extended to support GPU acceleration and transform support [S5], and is used in various visualization pipelines, including Three.js-based applications [S4, unofficial] and ParaView/VTK workflows [S3, unofficial].

## Sources
[S1] Voxel Renderer: got it right this time - Jeroen Baert's Blog, https://forceflow.be/2012/03/06/voxel-renderer-got-it-right-this-time/, fetched 2026-10-24 (unofficial)
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] cjcamp16/sciviz-paraview, https://github.com/cjcamp16/sciviz-paraview, fetched 2026-10-26 (unofficial)
[S4] feat: 3D IDW interpolation volume and voxel visualisation, https://github.com/darkmine-oss/baselode/pull/50, fetched 2026-10-27 (unofficial)
[S5] QuickVol: A lightweight browser tool for immersive visualizations of volumetric data., https://doi.org/10.1016/j.isci.2024.111379, fetched 2026-10-26
