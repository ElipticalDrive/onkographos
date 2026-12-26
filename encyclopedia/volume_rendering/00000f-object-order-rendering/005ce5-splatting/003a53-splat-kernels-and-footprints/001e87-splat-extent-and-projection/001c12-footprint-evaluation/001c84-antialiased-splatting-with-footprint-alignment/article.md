# Antialiased Splatting with Footprint Alignment

Also called: Antialiased splatting method, Distance-dependent Footprint Stretching, Elliptical Weighted Average Splatting, Perspective Anti-Aliased Splatting, Perspective lowpassing via kernel stretching, Westover Splatting

## Overview
Antialiased Splatting with Footprint Alignment is a forward-mapping volume rendering technique that prevents sample-rate aliasing in perspective views by dynamically scaling splat sizes and attenuating splat energy for voxels beyond a critical distance [S1, unofficial][S2, unofficial]. It sets itself apart from standard splatting by varying the kernel size and energy as a function of depth to match the diverging integration grid rays, ensuring the integration grid sampling frequency remains above twice the maximum volume raster frequency [S1, unofficial][S2, unofficial]. Unlike standard splatting which uses a constant kernel size and energy regardless of depth, this method scales footprints to counter undersampling caused by ray divergence [S1, unofficial][S2, unofficial]. It builds on [Footprint Evaluation](1180-footprint-evaluation.md) and differs from [Separable Footprint (SF) Projector](2900-separable-footprint-sf-projector.md) and [Footprint Function Mechanism](4731-footprint-function-mechanism.md) by using distance-dependent footprint stretching and explicit energy attenuation [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A volume dataset (typically stored as a subset of extracted voxels), camera parameters (eye position, view plane distance $z_{img}$, pixel extent $p$, viewing frustum half-angle $\phi_c$), and a transfer function [S1, unofficial][S2, unofficial].
- **Output:** A 2D image with anti-aliased volume rendering.

**Data Structures:**
The volume subset is stored as a 2D array of splat rows. Each row is an array of voxels. Each voxel stores its location $(x, y, z)$ in eye space, a normal vector, and a pre-computed transfer function value (e.g., color, opacity) [S1, unofficial][S2, unofficial]. Voxels in a row are not necessarily contiguous [S1, unofficial][S2, unofficial]. The splat kernel is pre-computed and stored in a $256 \times 256$ table, which is texture-mapped onto the polygon representing the splat [S1, unofficial][S2, unofficial].

**Critical Distance ($z_k$ or $k$):**
The distance $z_k$ along the z-axis where the volume raster sampling frequency $p$ equals the integration grid sampling frequency $\phi(z)$ divides eye space into two regions [S1, unofficial][S2, unofficial]:
- **Region 1 ($z < z_k$):** No aliasing; standard splatting is sufficient [S1, unofficial][S2, unofficial].
- **Region 2 ($z > z_k$):** Aliasing possible; low-pass filtering (scaling/attenuation) is required [S1, unofficial][S2, unofficial].

The critical distance is calculated from similar triangles [S2, unofficial]:
$$ z_k = \frac{p \cdot z_{img}}{p - 1} $$
where $p$ is the extent of a pixel and $z_{img}$ is the distance from the eye point to the view plane [S2, unofficial]. Note: [S1, unofficial] uses $k$ for this distance.

**Algorithm Steps:**
1. **Traverse the volume:** Iterate through the voxels in back-to-front or front-to-back order [S1, unofficial][S2, unofficial].
2. **Determine Distance:** For each voxel, compute its distance $z_v$ (or $d$) from the eye point along the viewing axis [S1, unofficial][S2, unofficial].
3. **Check Region:**
   - If $z_v < z_k$ (or $d < k$):
     - Draw the splat with its standard size in eye space [S2, unofficial].
     - The polygon can be aligned parallel to the x-y plane or perpendicular to the ray [S2, unofficial].
   - If $z_v \ge z_k$ (or $d \ge k$):
     - **Scale Radius:** Scale the splat footprint radius to match the diverging rays. Using similar triangles [S1, unofficial][S2, unofficial]:
       $$ r_2 = r_1 \cdot \frac{z_v}{z_k} $$
       where $r_1$ is the radius at $z_k$ and $r_2$ is the radius at $z_v$ [S2, unofficial]. [S1, unofficial] expresses this equivalently as $r_2 = (d/k) \cdot r_1$ where $r_1$ is the radius at distance $k$ [S1, unofficial].
     - **Attenuate Energy:** Attenuate the splat's energy to preserve total projected energy and avoid brightness artifacts [S1, unofficial][S2, unofficial]. The total energy attenuation factor is $(z_k / z_v)^2$ [S1, unofficial][S2, unofficial]. [S1, unofficial] states $E_2 = (k^2 / d^2) \cdot E_1$. [S2, unofficial] explicitly states that the alpha channel is attenuated according to the value of $(z_k/z_v)$ [S2, unofficial].
     - **Footprint Alignment:** Rotate the splat polygon so it is perpendicular to the ray passing from the eye point through the voxel position [S1, unofficial][S2, unofficial]. Two alignment strategies exist [S2, unofficial]:
       1. **Grid-aligned:** Align stretched footprint with the y-axis of the grid [S2, unofficial].
       2. **Ray-perpendicular:** Rotate stretched footprint to be perpendicular to the ray [S2, unofficial].
       Ray-perpendicular alignment is more accurate near $z_k$, while grid-aligned alignment is better far from $z_k$ [S2, unofficial].
4. **Render:** Texture map the pre-computed kernel onto the polygon and composite into the screen buffer [S1, unofficial][S2, unofficial].

**Voxel Interpolation (Tri-Linear):**
For trilinear interpolation, the value is distributed to 8 surrounding voxels [S4, unofficial]:
1. Offset voxel-space position by -0.5 to align with voxel centers: $p = (x-0.5, y-0.5, z-0.5)$ [S4, unofficial].
2. Find lower-left corner: $corner = (\lfloor p_x \rfloor, \lfloor p_y \rfloor, \lfloor p_z \rfloor)$ [S4, unofficial].
3. Calculate fraction vector: $f = (1.0, 1.0, 1.0) - (\lfloor p \rfloor + 1 - p)$ [S4, unofficial].
4. Loop over $i, j, k \in \{0, 1\}$:
   - Invert fraction component for each axis at start of loop [S4, unofficial].
   - Weight $w = f_x \cdot f_y \cdot f_z$ [S4, unofficial].
   - Add $value \cdot w$ to voxel at $corner + (i, j, k)$ if in bounds [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_antialiased_splats(volume_subset, camera, kernel_table):
    # Calculate critical distance z_k where volume raster and integration grid sampling rates match
    z_k = (camera.p * camera.z_img) / (camera.p - 1)
    
    for row in volume_subset:
        for voxel in row:
            z_v = voxel.pos.z
            
            if z_v < z_k:
                scale_factor = 1.0
                alpha_scale = 1.0
            else:
                scale_factor = z_v / z_k
                alpha_scale = z_k / z_v
            
            radius = voxel.base_radius * scale_factor
            center = voxel.pos
            ray_dir = normalize(center - camera.eye_pos)
            
            # Generate a quad centered at center with radius, rotated so its normal aligns with ray_dir
            polygon = create_polygon(center, radius, ray_dir)
            
            polygon.texture = kernel_table
            polygon.alpha *= alpha_scale
            # Standard rasterization: transform polygon vertices to screen space, clip, and rasterize into framebuffer with alpha blending
            composite_polygon(polygon)

def tri_linear_interpolate(value, pos, buffer):
    p = (pos[0] - 0.5, pos[1] - 0.5, pos[2] - 0.5)
    corner = (math.floor(p[0]), math.floor(p[1]), math.floor(p[2]))
    f = (1.0 - (math.floor(p[0]) + 1 - p[0]),
         1.0 - (math.floor(p[1]) + 1 - p[1]),
         1.0 - (math.floor(p[2]) + 1 - p[2]))
    
    for k in range(2):
        f[2] = 1.0 - f[2]
        for j in range(2):
            f[1] = 1.0 - f[1]
            for i in range(2):
                f[0] = 1.0 - f[0]
                weight = f[0] * f[1] * f[2]
                tx, ty, tz = corner[0] + i, corner[1] + j, corner[2] + k
                if buffer.is_in_bounds(tx, ty, tz):
                    buffer.add(tx, ty, tz, value * weight)

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l)

def create_polygon(center, radius, normal):
    # Generate a quad centered at center with radius, rotated so its normal aligns with ray_dir
    return {"center": center, "radius": radius, "normal": normal}

def composite_polygon(polygon):
    # Standard rasterization: transform polygon vertices to screen space, clip, and rasterize into framebuffer with alpha blending
    pass
```

**Edge Cases and Pitfalls:**
- **Energy Attenuation:** If splat energy is not attenuated when scaling size, the projected area changes incorrectly, leading to brightness artifacts [S1, unofficial].
- **Alignment Errors:** Footprint polygon not aligned perpendicularly with the sight ray causes errors in projected polygon extent, largest at the viewing frustum boundary [S1, unofficial]. Sight rays from pixels other than the center traverse the footprint at an oblique angle. There is no known efficient solution outside of ray-driven splatting [S1, unofficial].
- **Pre-integration:** Pre-integrating a distorted kernel for one z-location and scaling it for another does not yield the correct footprint because relative kernel distortion varies with z [S2, unofficial].
- **Grid Alignment:** Aligning footprints with the grid causes indexed ray integrals to differ significantly from true ray integrals for rays maintaining a large angle with the viewing axis [S2, unofficial].
- **Projection Error:** For a $256^3$ volume, $\phi_c=30^\circ$, and $ext=2.0$, the maximum absolute error in projected extent is $0.36$ times the kernel size, occurring for voxels close to the viewplane and frustum boundary [S1, unofficial]. The lookup table index error due to oblique ray traversal is $t_{corr} = t_{approx} \cdot \cos \phi'$ [S1, unofficial]. For an 8-bit texture map, bit-error for voxels along the viewing axis is less than 1 bit, less than 2 bits for ray-perpendicular kernel near $z_k$, more than 25 bits for grid-aligned kernel near $z_k$, and less than 8 bits far from $z_k$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels in the subset [S1, unofficial]. Per-voxel cost involves distance calculation, scaling factor computation, and polygon setup/compositing [S1, unofficial].
- **Memory Complexity:** Depends on the volume subset size. Storing a 2D array of splat rows with non-contiguous voxels requires storing location and normal for each voxel [S1, unofficial][S2, unofficial]. Kernel table is $256 \times 256$ [S1, unofficial][S2, unofficial].
- **Performance:** Achieved real-time performance on Silicon Graphics hardware for datasets like $512 \times 512 \times 103$ (386K splats) [S1, unofficial].
- **Strengths:** Prevents sample-rate aliasing in perspective views [S1, unofficial][S2, unofficial]. Efficient compared to ray-driven splatting or computing unique footprints for every voxel with diverging rays [S2, unofficial]. Can be implemented using standard rendering hardware (texture-mapped polygons) [S1, unofficial][S2, unofficial].
- **Limitations:** Approximation errors in footprint alignment and projection [S1, unofficial]. Grid-aligned alignment is less accurate for rays at large angles [S2, unofficial]. Ray-perpendicular alignment is more accurate but requires rotation per voxel [S1, unofficial][S2, unofficial]. Does not address aliasing from non-ideal reconstruction filters, only sample-rate aliasing [S2, unofficial].
- **When to Use:** Perspective volume rendering where aliasing artifacts are visible due to diverging rays or high volume resolution relative to image resolution [S1, unofficial][S2, unofficial].
- **When Not to Use:** Orthographic views with low resolution (aliasing is uniform and less severe, or handled by standard filtering) [S2, unofficial].

## Background
- **Origin:** The method was introduced in the late 1990s. [S1, unofficial] references "Perspective Splatting" (DTIC ADA363073) and [S2, unofficial] "Splatting Errors and Antialiasing" (DTIC ADA606764, IEEE TVCG 1998).
- **Development:** Standard splatting (Westover) was designed for orthographic views. Perspective splatting introduced aliasing issues due to non-uniform sampling. This method extends splatting to perspective by scaling kernels and attenuating energy [S1, unofficial][S2, unofficial].
- **Usage:** Used in the "Tenderer" implementation on Silicon Graphics hardware [S1, unofficial]. Applied to terrain datasets from satellite photographs and microtubule studies from confocal microscopy [S1, unofficial].

## Sources

[S1] Perspective Splatting, https://archive.org/details/DTIC_ADA363073, fetched 2026-10-26 (unofficial)
[S2] Splatting Errors and Antialiasing, https://archive.org/details/DTIC_ADA606764, fetched 2026-10-26 (unofficial)
[S3] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S4] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S5] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S6] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
