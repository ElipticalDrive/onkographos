# Forward Raymarching Volume Rendering

Also called: Gradient-based Phong Volume Rendering, MIP/ISO Volume Rendering, Three.js Volume Shader

## Overview
Forward Raymarching Volume Rendering is a direct volume rendering technique that samples a 3D texture along view rays to support Maximum Intensity Projection (MIP) and threshold-based isosurface rendering with gradient-based Phong lighting [S1, unofficial]. It differs from standard front-to-back ray casting by discarding accumulated opacity in favor of either storing the global maximum intensity (MIP) or stopping at the first sample exceeding a threshold (ISO) [S1, unofficial]. This method is optimized for WebGL 1 environments where loop bounds must be constant, using a fixed maximum iteration count with early termination [S1, unofficial].

## How it works
**Inputs and Outputs**:
*   **Input**: A 3D texture (`u_data`) of type `Data3DTexture` with format `RGBAFormat` and type `UnsignedByteType` [S1, unofficial].
*   **Uniforms**:
    *   `u_size` (`vec3`): Dimensions of the volume in voxels [S1, unofficial].
    *   `u_renderstyle` (`int`): 0 for MIP, 1 for ISO [S1, unofficial].
    *   `u_renderthreshold` (`float`): Threshold value for ISO mode [S1, unofficial].
    *   `u_clim` (`vec2`): Clipping limits for colormap normalization [S1, unofficial].
    *   `u_cmdata` (`sampler2D`): Colormap texture (used in original implementation, optional for direct RGB) [S1, unofficial].
    *   `v_position` (`vec3`): Back face position of the volume bounding box [S1, unofficial].
    *   `v_nearpos` / `v_farpos` (`vec4`): Clip-space coordinates for near and far planes [S1, unofficial].
*   **Output**: `gl_FragColor` (`vec4`) containing the final RGB color and alpha [S1, unofficial].

**Data Structures**:
The volume data is stored in a 3D texture. Sampling is performed using trilinear interpolation (`LinearFilter`) [S1, unofficial].

**Parameters**:
*   `MAX_STEPS`: Hard-coded integer constant limiting iterations. Typical values: 887 for $512^3$ volumes, 1774 for $1024^3$ volumes [S1, unofficial].
*   `relative_step_size`: Float constant, typically 1.0 [S1, unofficial].
*   `REFINEMENT_STEPS`: Integer constant, typically 4 [S1, unofficial].
*   `ambient_color`, `diffuse_color`, `specular_color`: Hard-coded lighting vectors [S1, unofficial].

**Algorithm Steps**:

1.  **Ray Setup**:
    Calculate the view direction $\mathbf{v}$ from the fragment's near and far positions:
    $$ \mathbf{v} = \text{normalize}(\mathbf{p}_{near} - \mathbf{p}_{far}) $$
    where $\mathbf{p}_{near} = \text{v\_nearpos}.xyz / \text{v\_nearpos}.w$ and $\mathbf{p}_{far} = \text{v\_farpos}.xyz / \text{v\_farpos}.w$ [S1, unofficial].

2.  **Intersection**:
    Compute the distance $d$ from the back face position $\mathbf{p}_{back}$ (uniform `v_position`) to the front intersection of the ray with the volume bounding box. The box boundaries are defined by $-0.5$ and $\mathbf{u\_size} - 0.5$ [S1, unofficial].
    $$ d = \mathbf{v} \cdot (\mathbf{p}_{near} - \mathbf{p}_{back}) $$
    $$ d = \max \left( d, \min \left( \frac{-0.5 - p_{back,x}}{v_x}, \frac{u_{size,x} - 0.5 - p_{back,x}}{v_x} \right) \right) $$
    $$ d = \max \left( d, \min \left( \frac{-0.5 - p_{back,y}}{v_y}, \frac{u_{size,y} - 0.5 - p_{back,y}}{v_y} \right) \right) $$
    $$ d = \max \left( d, \min \left( \frac{-0.5 - p_{back,z}}{v_z}, \frac{u_{size,z} - 0.5 - p_{back,z}}{v_z} \right) \right) $$
    The starting position on the front surface is:
    $$ \mathbf{p}_{start} = \mathbf{p}_{back} + \mathbf{v} \cdot d $$
    If $d \le 0$, the ray does not enter the volume from the back face perspective used in this specific shader logic, and the fragment is discarded [S1, unofficial].

3.  **Discretization**:
    Calculate the number of steps $N$:
    $$ N = \lfloor -d / \text{relative\_step\_size} + 0.5 \rfloor $$
    If $N < 1$, discard the fragment [S1, unofficial].
    Calculate the step vector in texture coordinates $\mathbf{s}$ and the starting location $\mathbf{l}_{start}$:
    $$ \mathbf{s} = \frac{\mathbf{p}_{back} - \mathbf{p}_{start}}{\mathbf{u\_size} \cdot N} $$
    $$ \mathbf{l}_{start} = \frac{\mathbf{p}_{start}}{\mathbf{u\_size}} $$
    Note: The source code uses `v_position - front` which corresponds to the vector from start to back, divided by size and steps [S1, unofficial].

4.  **Rendering Mode Execution**:
    *   **MIP Mode** (`u_renderstyle == 0`):
        Iterate $i$ from 0 to $MAX\_STEPS - 1$. If $i \ge N$, break.
        Sample the scalar value $V_i$ at current location $\mathbf{l}_i$ using luminance.
        Update maximum: if $V_i > V_{max}$, set $V_{max} = V_i$ and store index $i_{max} = i$.
        Advance $\mathbf{l}_{i+1} = \mathbf{l}_i + \mathbf{s}$ [S1, unofficial].
        
        **Refinement**:
        Start at $\mathbf{l}_{ref} = \mathbf{l}_{start} + \mathbf{s} \cdot (i_{max} - 0.5)$.
        Step size $\mathbf{s}_{fine} = \mathbf{s} / \text{REFINEMENT\_STEPS}$.
        Iterate $j$ from 0 to $\text{REFINEMENT\_STEPS} - 1$.
        Update $V_{max} = \max(V_{max}, \text{sample}(\mathbf{l}_{ref}))$.
        Advance $\mathbf{l}_{ref} += \mathbf{s}_{fine}$ [S1, unofficial].
        
        **Output**:
        Return the RGB color from the texture at $\mathbf{l}_{ref}$: $\mathbf{C} = \text{texture}(\mathbf{l}_{ref})$ [S1, unofficial]. (Note: Original code also supports colormap mapping, but direct RGB is cited as a modification) [S1, unofficial].

    *   **ISO Mode** (`u_renderstyle == 1`):
        Initialize `gl_FragColor` to transparent black [S1, unofficial].
        Calculate `low_threshold` = $T - 0.02 \cdot (C_{max} - C_{min})$, where $T$ is `u_renderthreshold` and $[C_{min}, C_{max}]$ is `u_clim` [S1, unofficial].
        Iterate $i$ from 0 to $MAX\_STEPS - 1$. If $i \ge N$, break.
        Sample $V_i$ at $\mathbf{l}_i$.
        If $V_i > \text{low\_threshold}$:
            Perform refinement search backwards from $\mathbf{l}_{ref} = \mathbf{l}_i - 0.5 \cdot \mathbf{s}$ with step $\mathbf{s}_{fine} = \mathbf{s} / \text{REFINEMENT\_STEPS}$.
            Iterate $j$ from 0 to $\text{REFINEMENT\_STEPS} - 1$.
            Sample $V_{ref} = \text{sample}(\mathbf{l}_{ref})$.
            If $V_{ref} > T$:
                Compute lighting at $\mathbf{l}_{ref}$ and set `gl_FragColor`.
                Return immediately [S1, unofficial].
            Advance $\mathbf{l}_{ref} += \mathbf{s}_{fine}$ [S1, unofficial].
        Advance $\mathbf{l}_{i+1} = \mathbf{l}_i + \mathbf{s}$ [S1, unofficial].

5.  **Lighting (ISO Mode)**:
    Compute the gradient $\nabla V$ at $\mathbf{l}$ using central differences with step size $\mathbf{dstep} = 1.5 / \mathbf{u\_size}$ [S1, unofficial]:
    $$ N_x = V(\mathbf{l} - \mathbf{dstep} \cdot \mathbf{e}_x) - V(\mathbf{l} + \mathbf{dstep} \cdot \mathbf{e}_x) $$
    $$ N_y = V(\mathbf{l} - \mathbf{dstep} \cdot \mathbf{e}_y) - V(\mathbf{l} + \mathbf{dstep} \cdot \mathbf{e}_y) $$
    $$ N_z = V(\mathbf{l} - \mathbf{dstep} \cdot \mathbf{e}_z) - V(\mathbf{l} + \mathbf{dstep} \cdot \mathbf{e}_z) $$
    $$ \mathbf{n} = \text{normalize}(N_x, N_y, N_z) $$
    Flip the normal to point towards the viewer $\mathbf{v}$:
    $$ \mathbf{n} = (2 \cdot \text{step}(\mathbf{n} \cdot \mathbf{v} - 0.5) - 1) \cdot \mathbf{n} $$
    Compute Phong lighting with a single light aligned with the view direction $\mathbf{L} = \mathbf{v}$:
    $$ \mathbf{C}_{final} = \mathbf{C}_{tex} \cdot (\mathbf{C}_{ambient} + \mathbf{C}_{diffuse} \cdot \max(0, \mathbf{n} \cdot \mathbf{L})) + \mathbf{C}_{specular} \cdot \max(0, \text{normalize}(\mathbf{L}+\mathbf{v}) \cdot \mathbf{n})^{\text{shininess}} $$
    The alpha channel of the result is taken from the texture sample's alpha [S1, unofficial].

**Pseudocode**:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self): l = self.length(); return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else Vec3(0,0,0)

class Vec4:
    def __init__(self, x, y, z, w): self.x, self.y, self.z, self.w = x, y, z, w
    def __add__(self, o): return Vec4(self.x+o.x, self.y+o.y, self.z+o.z, self.w+o.w)
    def __mul__(self, s): return Vec4(self.x*s, self.y*s, self.z*s, self.w*s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z + self.w*o.w

def sample_3d_texture(tex, coords):
    # Standard trilinear interpolation of tex at coords (returns Vec4) [G]
    pass 

def cast_mip(start_loc, step, nsteps, view_ray, u_data, u_clim, u_renderthreshold):
    max_val = -1e6
    max_i = 0
    loc = start_loc
    for iter in range(887): # MAX_STEPS
        if iter >= nsteps:
            break
        val = sample_3d_texture(u_data, loc).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0))
        if val > max_val:
            max_val = val
            max_i = iter
        loc = loc + step
    iloc = start_loc + step * (float(max_i) - 0.5)
    istep = step / 4.0 # REFINEMENT_STEPS
    for i in range(4):
        val = sample_3d_texture(u_data, iloc).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0))
        if val > max_val:
            max_val = val
        iloc = iloc + istep
    return sample_3d_texture(u_data, iloc)

def cast_iso(start_loc, step, nsteps, view_ray, u_data, u_clim, u_renderthreshold, u_size):
    low_threshold = u_renderthreshold - 0.02 * (u_clim[1] - u_clim[0])
    loc = start_loc
    dstep = Vec3(1.5, 1.5, 1.5) / u_size # Component-wise division [S1, unofficial]
    for iter in range(887):
        if iter >= nsteps:
            break
        val = sample_3d_texture(u_data, loc).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0))
        if val > low_threshold:
            iloc = loc - step * 0.5
            istep = step / 4.0
            for i in range(4):
                val_ref = sample_3d_texture(u_data, iloc).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0))
                if val_ref > u_renderthreshold:
                    return add_lighting(val_ref, iloc, dstep, view_ray, u_data)
                iloc = iloc + istep
        loc = loc + step
    return Vec4(0.0, 0.0, 0.0, 0.0)

def add_lighting(val, loc, step, view_ray, u_data):
    N = Vec3(
        sample_3d_texture(u_data, loc + Vec3(-step.x, 0, 0)).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0)) - sample_3d_texture(u_data, loc + Vec3(step.x, 0, 0)).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0)),
        sample_3d_texture(u_data, loc + Vec3(0, -step.y, 0)).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0)) - sample_3d_texture(u_data, loc + Vec3(0, step.y, 0)).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0)),
        sample_3d_texture(u_data, loc + Vec3(0, 0, -step.z)).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0)) - sample_3d_texture(u_data, loc + Vec3(0, 0, step.z)).dot(Vec4(0.2125, 0.7154, 0.0721, 1.0))
    )
    gm = N.length()
    if gm == 0:
        return Vec4(0.0, 0.0, 0.0, 0.0)
    N = N.normalize()
    Nselect = 1.0 if N.dot(view_ray) > 0.0 else 0.0
    N = Vec3((2.0 * Nselect - 1.0) * N.x, (2.0 * Nselect - 1.0) * N.y, (2.0 * Nselect - 1.0) * N.z)
    L = view_ray.normalize()
    H = (L + view_ray).normalize()
    lambert = max(0.0, min(1.0, N.dot(L)))
    specular = pow(max(0.0, H.dot(N)), 32.0)
    tex_color = sample_3d_texture(u_data, loc)
    final_color = Vec4(
        tex_color.x * (0.2 + 0.8 * lambert) + 1.0 * specular,
        tex_color.y * (0.4 + 0.2 * lambert) + 1.0 * specular,
        tex_color.z * (0.2 + 0.2 * lambert) + 1.0 * specular,
        tex_color.w
    )
    return final_color

def main(v_nearpos, v_farpos, v_position, u_size, u_renderstyle, u_renderthreshold, u_clim, u_data):
    farpos = Vec3(v_farpos.x, v_farpos.y, v_farpos.z) / v_farpos.w
    nearpos = Vec3(v_nearpos.x, v_nearpos.y, v_nearpos.z) / v_nearpos.w
    view_ray = (nearpos - farpos).normalize()
    
    distance = (nearpos - v_position).dot(view_ray)
    distance = max(distance, min((-0.5 - v_position.x) / view_ray.x, (u_size.x - 0.5 - v_position.x) / view_ray.x))
    distance = max(distance, min((-0.5 - v_position.y) / view_ray.y, (u_size.y - 0.5 - v_position.y) / view_ray.y))
    distance = max(distance, min((-0.5 - v_position.z) / view_ray.z, (u_size.z - 0.5 - v_position.z) / view_ray.z))
    
    front = v_position + view_ray * distance
    nsteps = int(-distance / 1.0 + 0.5)
    
    if nsteps < 1:
        return Vec4(0.0, 0.0, 0.0, 0.0) # Corresponds to discard [G]
        
    step = ((v_position - front) / u_size) / float(nsteps)
    start_loc = front / u_size
    
    if u_renderstyle == 0:
        gl_FragColor = cast_mip(start_loc, step, nsteps, view_ray, u_data, u_clim, u_renderthreshold)
    else:
        gl_FragColor = cast_iso(start_loc, step, nsteps, view_ray, u_data, u_clim, u_renderthreshold, u_size)
        
    if gl_FragColor.w < 0.05:
        return Vec4(0.0, 0.0, 0.0, 0.0) # Corresponds to discard [G]
    return gl_FragColor
```

## Operating characteristics
*   **Time Complexity**: $O(N)$ per pixel, where $N$ is the number of steps along the ray. In WebGL 1, the loop is bounded by `MAX_STEPS`, making it effectively $O(\min(N, \text{MAX\_STEPS}))$ [S1, unofficial].
*   **Memory Complexity**: $O(1)$ auxiliary memory per fragment, plus the storage for the 3D texture [S1, unofficial].
*   **Performance**: Optimized for WebGL 1 constraints by avoiding dynamic loop bounds. The refinement step adds a small constant overhead ($\text{REFINEMENT\_STEPS}$) but improves visual quality for MIP peaks and ISO surfaces [S1, unofficial].
*   **Strengths**: Simple implementation; supports both MIP and ISO rendering in a single pass; efficient for large volumes when early termination (ISO) occurs [S1, unofficial].
*   **Limitations**: No opacity accumulation (unsuitable for translucent volume visualization); WebGL 1 loop constraints require hard-coded limits; luminance-based thresholding in ISO mode can cause artifacts if the volume data is not grayscale or if RGB sampling is mixed with luminance thresholding [S1, unofficial].
*   **When to use**: Real-time visualization of dense volumetric data (e.g., medical imaging) where surface extraction (ISO) or maximum intensity (MIP) is desired, and hardware supports WebGL 1 [S1, unofficial].
*   **When not to use**: Translucent volume rendering, or when dynamic loop bounds are required (WebGL 2+ allows dynamic loops, but this specific shader is designed for WebGL 1 compatibility) [S1, unofficial].

## Background
This method is implemented in the `three.js` library as `VolumeShader.js` [S1, unofficial]. It was discussed in a 2024 forum post regarding rendering colored volume data with `Data3DTexture` and `RGBAFormat` [S1, unofficial]. The shader uses a forward raymarching approach, distinct from back-to-front compositing, and relies on gradient-based Phong shading for surface appearance in ISO mode [S1, unofficial].

## Sources
[S1] How to render coloured volume with Data3DTexture and RGBAFormat?, https://discourse.threejs.org/t/how-to-render-coloured-volume-with-data3dtexture-and-rgbaformat/62047, fetched 2026-10-29 (unofficial)
