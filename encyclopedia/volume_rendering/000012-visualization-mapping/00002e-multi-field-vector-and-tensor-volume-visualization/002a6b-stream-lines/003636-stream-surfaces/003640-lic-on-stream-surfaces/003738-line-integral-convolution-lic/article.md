# Line Integral Convolution (LIC)

Also called: DDA approach to LIC, Line Integral Convolution (LIC) with DDA Streamline Advection, SurfaceLIC representation, 线积分卷积

## Overview
Line Integral Convolution (LIC) is a texture-based visualization method that maps a scalar noise field onto a vector field by convolving the noise along local streamlines, producing a streak-like texture that reveals global flow direction without requiring seed points [S1, S2, S8, unofficial]. Unlike explicit geometric primitives like streamlines, which leave uncovered zones and require user supervision, LIC densely displays direction information across the entire field, though it is computationally more expensive and does not inherently display flow speed or directionality (positive/negative flow appears symmetric) [S3, S8, unofficial].

## How it works
**Inputs and Outputs:**
- **Input Vector Field:** A 2D or 3D vector field $\mathbf{v}(x,y,z)$ defined on a grid [S1, unofficial][S4].
- **Input Texture:** A scalar field, typically white noise, where intensity, chrominance, and saturation are random and uniformly distributed [S3, unofficial]. The texture resolution should match the vector field resolution; if the texture is too small, periodicity from tiling becomes visible [S4]. If too large, it is cropped to the vector field dimensions [S4].
- **Output:** A scalar field (image) where pixel values are correlated with the vector field's direction and velocity [S3, unofficial].

**Data Structures:**
- **Vector Field Grid:** Stored as a 2D or 3D array of vectors [S4].
- **Noise Texture:** Stored as a 2D or 3D array of scalar values [S4].
- **Sum Tables:** Precomputed tables for the integral of the convolution kernel to avoid costly arithmetic in the innermost loop [S4].

**Parameters:**
- **Filter Length ($L$):** The length parameter of the LIC filter. It dramatically affects performance and contrast. A value of 10 is typical for many figures [S4].
- **Convolution Kernel ($k(w)$):** A one-dimensional low-pass filter. A Hanning ripple function with a period of $2\pi$ is commonly used [S2, unofficial].
- **Angle Threshold ($\theta$):** Used to detect false singularities; typically $3^\circ$ [S4].

**Algorithm Steps:**
1. **Initialization:** For each output pixel $(x,y)$ corresponding to a grid point $P_0$, initialize the streamline position $P'_0 = P_0$ [S4].
2. **Streamline Advection (Forward):** Advect the streamline forward from $P'_{i-1}$ to $P'_i$ using the positive direction of the vector field:
   $$ P'_i = P'_{i-1} + \mathbf{S}_i + \Delta S_i \cdot \mathbf{t}_i $$
   where $\mathbf{S}_i$ is the directional component and $\Delta S_i$ is the parametric distance along the line parallel to the vector field from $P'_{i-1}$ to the nearest cell edge [S4].
   - **Singularity Check:** If the vector field magnitude is zero, terminate advection. If the vector is in the starting cell, return the input pixel value or a constant [S4].
   - **False Singularity Check:** If the vector is nearly parallel to an edge (angle $< \theta$), adjust the test to avoid false singularities where vectors in adjacent cells point to the same shared edge [S4].
   - **Round-off Correction:** Add a small round-off term to $\Delta S_i$ to ensure the advected coordinates lie strictly within the $(i+1)$-th cell, preventing errors where coordinates remain in the current cell [S4].
3. **Streamline Advection (Backward):** Advect the streamline backward from $P'_0$ to $P'_{-1}$ using the negative direction to maintain symmetry:
   $$ P'_{-1} = P'_0 - \|\mathbf{v}\| \cdot \Delta S'_{-1} $$
   where $\Delta S'_{-1}$ is always positive [S4].
4. **Integration (Line Integrals of the First Kind):** Treat each continuous section of the local streamline as a parameterized space curve $s$ [S4]. Map the input texture pixel to a cell as a continuous scalar function [S4]. Integrate the input texture $F_{in}$ along the curve, weighted by the exact integral of the convolution kernel $k(w)$:
   $$ h_i = \int_{s_i}^{s_{i+1}} k(w) \, dw $$
   Sum these integrals in a piecewise $C^1$ fashion [S4].
5. **Normalization:** Compute the output value $F_{out}(x,y)$ by normalizing the sum of weighted texture values by the sum of weights:
   $$ F_{out}(x,y) = \frac{\sum_{i=0}^{n} h_i F_{in}(P_i) + \sum_{i=0}^{n'} h'_i F_{in}(P'_i)}{\sum_{i=0}^{n} h_i + \sum_{i=0}^{n'} h'_i} $$
   - **Note:** The denominator cannot be precomputed if variable normalization is used because the actual length of the LIC varies from pixel to pixel [S4]. Using fixed normalization attenuates truncated stream lines, highlighting singularities [S4].
6. **Post-Processing (Optional):**
   - **Contrast Stretching:** Amplify the input or contrast stretch the output as a function of $L$ to ameliorate contrast reduction [S4].
   - **Magnitude Multiplication:** Multiply the output by a color image of the vector magnitude to add magnitude information while retaining fine-grained detail [S4].
   - **Periodic Motion:** Shift the phase of the convolution filter function while performing convolution to generate periodic motion effects [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def line_integral_convolution(vector_field, noise_texture, kernel_function, length_param, angle_threshold_degrees=3.0):
    """
    Computes Line Integral Convolution for a 2D vector field using DDA streamline advection.
    
    Args:
        vector_field: 2D list of tuples (vx, vy).
        noise_texture: 2D list of scalar noise values.
        kernel_function: Function k(w) defining the low-pass filter.
        length_param: L, the length parameter for the filter.
        angle_threshold_degrees: Theta for false singularity detection.
        
    Returns:
        output_image: 2D list of convolved values.
    """
    height = len(vector_field)
    width = len(vector_field[0])
    output_image = [[0.0] * width for _ in range(height)]
    
    def bilinear_interpolate(grid, x, y):
        x0, y0 = int(math.floor(x)), int(math.floor(y))
        x1, y1 = x0 + 1, y0 + 1
        dx, dy = x - x0, y - y0
        x0, y0 = max(0, min(x0, width-1)), max(0, min(y0, height-1))
        x1, y1 = max(0, min(x1, width-1)), max(0, min(y1, height-1))
        top = grid[y0][x0] * (1 - dx) + grid[y0][x1] * dx
        bottom = grid[y1][x0] * (1 - dx) + grid[y1][x1] * dx
        return top * (1 - dy) + bottom * dy

    def compute_delta_s(pos, vec):
        vx, vy = vec
        if vx == 0 and vy == 0:
            return 0.0
        # DDA step to nearest cell edge (unit grid assumed)
        if abs(vx) > abs(vy):
            if vx > 0:
                return (1.0 - pos[0]) / vx
            else:
                return -pos[0] / vx
        else:
            if vy > 0:
                return (1.0 - pos[1]) / vy
            else:
                return -pos[1] / vy

    def integrate_kernel(k_func, delta_s):
        # Approximate integral of k(w) over segment length delta_s
        # Using midpoint rule for standard implementation [G]
        mid = delta_s / 2.0
        return k_func(mid) * delta_s

    def check_false_singularity(vec, pos, theta_deg):
        vx, vy = vec
        # Check if vector is nearly parallel to grid edges
        angle_x = math.degrees(math.atan2(abs(vy), abs(vx)))
        angle_y = math.degrees(math.atan2(abs(vx), abs(vy)))
        return angle_x < theta_deg or angle_y < theta_deg

    for y in range(height):
        for x in range(width):
            current_pos = [float(x), float(y)]
            samples = []
            weights = []
            
            # Forward advection
            pos = current_pos[:]
            for i in range(1, length_param + 1):
                vec = vector_field[int(pos[1]) % height][int(pos[0]) % width]
                mag = math.hypot(vec[0], vec[1])
                
                if mag < 1e-9:
                    break
                
                delta_s = compute_delta_s(pos, vec)
                delta_s += 1e-9 # Round-off term [S4]
                
                # Advect: P'_i = P'_{i-1} + directional_component * delta_s
                dir_x, dir_y = vec[0]/mag, vec[1]/mag
                next_pos = [pos[0] + dir_x * delta_s, pos[1] + dir_y * delta_s]
                
                if check_false_singularity(vec, pos, angle_threshold_degrees):
                    break
                    
                noise_val = bilinear_interpolate(noise_texture, next_pos[0], next_pos[1])
                weight = integrate_kernel(kernel_function, delta_s)
                
                samples.append(noise_val)
                weights.append(weight)
                pos = next_pos

            # Backward advection
            pos = current_pos[:]
            for i in range(1, length_param + 1):
                vec = vector_field[int(pos[1]) % height][int(pos[0]) % width]
                mag = math.hypot(vec[0], vec[1])
                
                if mag < 1e-9:
                    break
                    
                delta_s = compute_delta_s(pos, (-vec[0], -vec[1]))
                delta_s += 1e-9
                
                dir_x, dir_y = -vec[0]/mag, -vec[1]/mag
                next_pos = [pos[0] + dir_x * delta_s, pos[1] + dir_y * delta_s]
                
                if check_false_singularity((-vec[0], -vec[1]), pos, angle_threshold_degrees):
                    break
                    
                noise_val = bilinear_interpolate(noise_texture, next_pos[0], next_pos[1])
                weight = integrate_kernel(kernel_function, delta_s)
                
                samples.append(noise_val)
                weights.append(weight)
                pos = next_pos

            numerator = sum(s * w for s, w in zip(samples, weights))
            denominator = sum(weights)
            
            if denominator > 0:
                output_image[y][x] = numerator / denominator
            else:
                output_image[y][x] = noise_texture[y][x]
                
    return output_image
```

## Subtopics

### [Seed Line Integral Convolution](8864-seed-line-integral-convolution.md)
Seed Line Integral Convolution (Seed LIC) is a volume rendering method for visualizing 3D vector fields that computes Line Integral Convolution only along field lines originating from a sparse set of seed points, rather than covering every voxel in the output texture. It solves the problem of high computational cost associated with Fast LIC when applied to large 3D datasets by exploiting the sparsity of the input texture. Unlike its sibling [Image Space Fabric Visualization](10569-image-space-fabric-visualization.md) which renders explicit geometric primitives, Seed LIC generates a sparse texture of field lines, setting it apart from [Line Integral Convolution (LIC)](7940-line-integral-convolution-lic.md) by avoiding unnecessary computations in areas where field lines do not coincide with cells containing seed points.

### [Image Space Fabric Visualization](10569-image-space-fabric-visualization.md)
Image Space Fabric Visualization is a method to visualize symmetric tensor fields on arbitrary non-self-intersecting surfaces by projecting tensor data into image space, advecting a noise texture along eigenvectors, and blending with lighting and edge information to create a fabric-like appearance. It differs from CPU-based or multi-pass geometry rendering methods by performing all intermediate calculations in GPU offscreen framebuffer objects (FBOs), leading to large speed gains and real-time performance.

### [Variable Convolution Length for Dye](12158-variable-convolution-length-for-dye.md)
Variable Convolution Length for Dye decouples the convolution length of the dye advection from the global Line Integral Convolution (LIC) texture. It solves the problem where extending the global convolution length to highlight long-range flow features degrades the contrast of the LIC texture and increases computational cost. By allowing a separate, longer convolution length for the dye, it enables long dye trails without compromising the efficiency or visual quality of the underlying LIC.

### [Variable Step Euler LIC](12778-variable-step-euler-lic.md)
Variable Step Euler LIC is a texture-based filtering technique that blurs an input texture locally along given vector field lines, causing voxel intensities to be highly correlated along the field lines but independent in directions perpendicular to them. It is a 2D Line Integral Convolution method where field lines are computed using a variable step Euler's method to approximate local vector field behavior. It sets itself apart from its siblings by explicitly computing curved field line paths via numerical integration for each pixel, rather than using straight-line approximations (like DDA) or pre-computed streamline seeds, allowing it to capture small-scale structures like eddies and vortices that straight-line methods miss.

### [Three-Dimensional LIC](19624-three-dimensional-lic.md)
Three-Dimensional Line Integral Convolution (3D LIC) generalizes the 2D LIC algorithm to three dimensions, applying a noise texture along streamlines within a 3D vector field to produce a 3D scalar output texture where voxel values are locally correlated with the flow direction. It differs from its siblings by operating on volumetric data rather than surfaces or 2D slices, allowing for the visualization of internal flow structures, though it suffers from higher computational cost and perceptual difficulties in conveying directionality from 2D projections.

### [Haloed Line Integral Convolution](20040-haloed-line-integral-convolution.md)
Haloed Line Integral Convolution is a volume rendering technique that uses an asymmetric filter kernel and halo detection to emphasize depth discontinuities between overlapping streamlines, preventing visibility-impeding artifacts. It builds on [Line Integral Convolution (LIC)](7940-line-integral-convolution-lic.md) by generating two simultaneous textures (streamlines and halos) and modifying the raycasting accumulation to boost opacity when exiting a halo region, thereby highlighting the depth extent of 3D flow structures.

### [Filtering and Aliasing Reduction](20171-filtering-and-aliasing-reduction.md)
Filtering and Aliasing Reduction is a family of techniques applied to Line Integral Convolution (LIC) to mitigate visual artifacts such as stair-stepping, high-frequency noise, and incoherent textures. It addresses the problem that standard LIC, which convolves noise along streamlines, can produce jagged or noisy results due to discrete sampling and the nature of the underlying vector field. What sets this family apart from its parent [Line Integral Convolution (LIC)](7940-line-integral-convolution-lic.md) is the explicit modification of the input texture, the convolution kernel, or the rendering pipeline to smooth or structure the output, rather than just integrating raw noise.

### Cumulative Line Integral Convolution (CLIC)
Cumulative Line Integral Convolution (CLIC) is a technique that combines the advantages of streamlines and LIC, specifically offering speed and quality, and allowing the user to trade precision for computation time [S3, unofficial]. Applying CLIC iteratively (e.g., 'Double CLIC') produces notable improvements with a single iteration, but no further improvements beyond that [S3, unofficial].

### LIC Normalization
LIC Normalization is a normalization step performed on the convolution integral to ensure that the apparent brightness and contrast of the resultant image remains well-behaved as a function of kernel shape, phase, and length [S4]. It divides the numerator of the convolution integral by the integral of the convolution kernel, ensuring the normalized area under the convolution kernel is always unity [S4]. A pitfall is that the denominator cannot be precomputed because the actual length of the LIC may vary from pixel to pixel; using fixed normalization causes truncated stream lines to be attenuated, highlighting singularities [S4].

### Variable Length LIC
Variable Length LIC is a variant of LIC where the length of the line integral, $2L$, varies as a function of the vector field magnitude [S4]. A pitfall is that in low magnitude areas, variable length LIC results in 'clumpiness' in cloud-like structures [S4].

### LIC Motion Blur
LIC Motion Blur uses LIC to post-process images to generate motion blur by specifying a pixel-by-pixel velocity field and using a biased triangle filter with variable length LIC [S4].

### Fixed Normalization LIC with Magnitude Multiplication
Fixed Normalization LIC with Magnitude Multiplication involves multiplying the fixed normalization LIC output by a color image of the vector magnitude to add magnitude information while retaining fine-grained detail [S4].

### Surface Integral Convolution (SLC)
Surface Integral Convolution (SLC) is a generalization of LIC for three-dimensional vector fields where the filter support is a differential surface whose normals are defined by the vector field, allowing an arbitrary 2D filter to filter a 3D input image [S4].

## Operating characteristics
- **Time Complexity:** LIC is computationally expensive compared to optimized versions that reuse calculations [S1, unofficial]. On an unloaded IBM 550 RISC 6000, LIC averages about 3,000 cells processed per second (CPS), while the DDA convolution algorithm averages about 30,000 CPS [S4]. LIC is roughly an order of magnitude slower than the DDA method [S4].
- **Memory Complexity:** Requires storage for the input vector field, the input noise texture, and the output image [S4]. Precomputed sum tables can reduce arithmetic cost but increase memory usage [S4].
- **Strengths:** Densely displays direction information across the entire field without requiring seed points [S8, unofficial]. Produces results that are adequate without user supervision, have no uncovered zones, and are robust to numerical evaluation parameters [S3, unofficial]. It is a local operator requiring no information outside a fixed area of interest and does not warp texture coordinates [S4].
- **Limitations:** Does not display flow direction (positive/negative looks the same) and does not show flow speed magnitude inherently [S8, unofficial]. Computationally expensive compared to optimized versions [S1, unofficial]. If the input texture is too small, periodicity from tiling is visible [S4]. Singularities (zero vectors or geometric alignments) can truncate streamlines [S4].
- **When to use:** When global flow direction visualization is needed without user interaction or seed point placement, and computational resources allow for the higher cost [S3, unofficial].
- **When not to use:** When real-time performance is critical and optimized variants (like Seed LIC) are not feasible, or when explicit directionality (sign) and speed magnitude are required without post-processing [S8, unofficial].

## Background
Line Integral Convolution was originally developed by Cabral and Leedom for 2D vector fields on a plane [S5, unofficial]. It has since been extended to curved surfaces and implemented on GPUs [S5, unofficial]. The method is incorporated into visualization systems such as VFIVE, where it is applied to specified vector fields at slice planes [S7]. It is also available in ParaView as the SurfaceLIC representation for surface datasets with vector point data arrays [S6].

## Sources
[S1] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19970011183: Visualizing Vector Fields Using Line Integral Convolution and Dye Advection, https://archive.org/details/NASA_NTRS_Archive_19970011183, fetched 2026-10-26 (unofficial)
[S3] Nuevos resultados en la visualización de campos vectoriales, http://sedici.unlp.edu.ar/handle/10915/21371, fetched 2026-10-26 (unofficial)
[S4] Imaging vector fields using Line Integral Convolution, https://digital.library.unt.edu/ark:/67531/metadc1399414/?q=vector field volume rendering, fetched 2026-10-28
[S5] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
[S6] 5. Displaying data — ParaView Documentation 6.2.0 documentation, https://docs.paraview.org/en/latest/UsersGuide/displayingData.html, fetched 2026-10-29
[S7] IMMERSIVE VR VISUALIZATIONS BY VFIVE PART 1: DEVELOPMENT, https://doi.org/10.1142/s1793962313400035, fetched 2026-10-29
[S8] 第9 章：科学可视化, http://simingchen.me/smart-textbook/ch9/index.html, fetched 2026-10-30 (unofficial)
