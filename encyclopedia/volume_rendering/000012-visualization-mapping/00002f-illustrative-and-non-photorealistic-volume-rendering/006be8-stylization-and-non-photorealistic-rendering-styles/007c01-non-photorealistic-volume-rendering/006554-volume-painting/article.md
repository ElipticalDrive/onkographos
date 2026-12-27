# Volume Painting

Also called: Artistic brush-stroke volume rendering, Non-photorealistic volume rendering with brush strokes

## Overview
Volume Painting is a non-photorealistic volume rendering technique that visualizes 3D datasets using artistic brush-strokes controlled by user-defined directional texture maps [S1, unofficial]. Unlike general volume rendering which produces photorealistic results, it simulates the brush-stroke of traditional painting by combining volumetric ray casting with vector fields derived from texture maps and Perlin noise [S1, unofficial]. It sets itself apart from siblings like [Volume Illustration](810-volume-illustration.md) by explicitly using user-defined directional texture maps to control stroke direction and style, rather than relying solely on geometric features or automatic stylization rules [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A triangular mesh model (created in Alias Maya or Topmod), a user-defined directional texture map (vector field), and camera parameters [S1, unofficial].
*   **Outputs:** A 2D image with artistic brush-stroke effects [S1, unofficial].

**Data Structures:**
The volume dataset is a 3D voxel array. The file structure contains four components for each voxel [S1, unofficial]:
1.  **Voxel Index:** Identifier for the voxel [S1, unofficial].
2.  **Signed Distance Field (SDF):** A float value [S1, unofficial]. Positive values indicate outside the surface, negative values indicate inside, and zero indicates the boundary [S1, unofficial]. The absolute value is the distance to the closest surface point [S1, unofficial].
3.  **Color:** Color information associated with the voxel [S1, unofficial].
4.  **Directional Information:** Vector data derived from UV texture coordinates [S1, unofficial].

**Voxelization (Preprocessing):**
1.  Generate the SDF for the input mesh. The sign is determined by the dot product of the surface normal and the vector from the voxel center to the closest surface point [S1, unofficial].
2.  Assign color and directional values to each voxel by accessing UV texture coordinates based on the quadratic equation for triangles [S1, unofficial].
3.  Convert the SDF to density information using a transfer function for rendering [S1, unofficial].

**Volume Ray Casting and Surface Estimation:**
1.  Emit rays from the camera through the voxel block [S1, unofficial].
2.  Instead of standard compositing, use the **bisection method** to find the surface boundary [S1, unofficial]. Divide the distance between temporary exterior (positive SDF) and interior (negative SDF) intersection points in half [S1, unofficial]. Place the surface point between them until the distance is less than a given threshold [S1, unofficial].
3.  Estimate the real boundary by adding the voxel density to the value of Perlin noise applied with Line Integral Convolution (LIC) to create a new value [S1, unofficial]. Check if this new value is within defined threshold parameters [S1, unofficial].

**Gradient Estimation:**
Two methods are provided for estimating the gradient vector $\vec{N} = [N_x, N_y, N_z]$ from the voxel density function $f(x,y,z)$ [S1, unofficial]:

*   **Central Difference Method:**
    $$N_x = f(x-1, y, z) - f(x+1, y, z)$$
    $$N_y = f(x, y-1, z) - f(x, y+1, z)$$
    $$N_z = f(x, y, z-1) - f(x, y, z+1)$$
    This method requires the derivative of voxel densities to exist [S1, unofficial].

*   **Geo-Dome Method:**
    Used when derivatives do not exist [S1, unofficial]. Position a Geo-Dome (spherical geometry with unit-length vertices) at the surface point [S1, unofficial]. Calculate the gradient approximation:
    $$\nabla f \approx \sum_{i=0}^{K} a_i \vec{v}_i$$
    where $\vec{v}_i$ are Geo-Dome vertices and $a_i = 1$ if $f(\vec{v}_i + p) \ge 0$ (outside) and $a_i = 0$ otherwise (inside) [S1, unofficial]. Sum outside vectors and subtract inside vectors [S1, unofficial]. Normalize the result [S1, unofficial]. Rotate the Geo-Dome around a random axis with random magnitude to remove artifacts caused by limited vertex count [S1, unofficial].

**Brush-Stroke Noise Generation:**
1.  Normalize the surface point $P$ to get $h(p) = \text{normalize}(P(wp))$, where $w$ is the frequency of Perlin noise [S1, unofficial].
2.  Compute the noise value $g(p)$ along the brush-stroke direction $\vec{v}$:
    $$g(p) = \frac{1}{N} \sum_{i=0}^{N} h(p_i)$$
    where $p_i$ are sample positions along the direction $\vec{v}$, and $N$ is the number of samples [S1, unofficial].

**Opacity Calculation:**
The opacity $\alpha$ is computed based on the desired internal structure [S1, unofficial]:
1.  **Solid Internal Structure:**
    $$\alpha = g(p) + f(p)$$
2.  **Empty Inside:**
    $$\alpha = g(p) + |f(p) - a|$$
    where $a$ is an arbitrary real number that changes the thickness of the painted area, and $f(p)$ normalizes the signed distance field between 0 and 1 [S1, unofficial].

**Surface Point Estimation:**
Estimate the painted object surface point $\tilde{p}$ by determining if the computed opacity $\alpha$ is larger than a given threshold [S1, unofficial].

**Illumination and Shading:**
The color value is convoluted along the brush-stroke direction $\vec{v}$ to become the diffuse color $C(\tilde{p})$ in the Phong illumination model [S1, unofficial]:
$$I = k_a C(\tilde{p}) + \sum_{i=1}^{n} [k_d C(\tilde{p})(\vec{N} \cdot \vec{L}_i) + k_s O_s (\vec{R}_i \cdot \vec{V}_n)]$$
where $I$ is the illumination color, $k_a, k_d, k_s$ are ambient, diffuse, and specular coefficients, $\vec{L}_i$ are light vectors, $\vec{R}_i$ are reflection vectors, and $\vec{V}_n$ is the view vector [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_paint(ray_origin, ray_direction, volume_data, texture_map, threshold, noise_freq, a_param, light_dir, view_dir):
    # 1. Find initial exterior (positive SDF) and interior (negative SDF) along ray
    t_ext, t_int = find_boundary_intervals(ray_origin, ray_direction, volume_data)
    if t_ext is None or t_int is None:
        return (0.0, 0.0, 0.0), 0.0

    # 2. Bisection to find precise surface point
    t_surface = bisect_surface(t_ext, t_int, volume_data, threshold, ray_origin, ray_direction)
    surface_point = ray_origin + t_surface * ray_direction

    # 3. Gradient Estimation (Central Difference)
    grad = central_difference_gradient(surface_point, volume_data)
    grad = normalize_vec3(grad)

    # 4. Brush-Stroke Noise Generation
    brush_dir = get_direction_from_texture(surface_point, texture_map)
    noise_sum = 0.0
    num_samples = 10
    for i in range(num_samples):
        sample_pos = surface_point + i * brush_dir * noise_freq
        h_p = normalize_vec3(sample_pos * noise_freq)
        noise_sum += perlin_noise(h_p)
    g_p = noise_sum / num_samples

    # 5. Opacity Calculation
    f_p = normalize_sdf(volume_data, surface_point)
    alpha = g_p + abs(f_p - a_param)

    # 6. Surface Point Estimation & Illumination
    if alpha > threshold:
        diffuse_color = convolve_color_along_direction(surface_point, brush_dir, volume_data)
        ambient = 0.2 * diffuse_color
        diffuse = 0.8 * diffuse_color * max(0.0, dot_vec3(grad, light_dir))
        reflect_dir = reflect_vec3(-light_dir, grad)
        specular = 0.5 * pow(max(0.0, dot_vec3(reflect_dir, view_dir)), 32)
        final_color = ambient + diffuse + specular
        return final_color, alpha
    else:
        return (0.0, 0.0, 0.0), 0.0

def find_boundary_intervals(origin, direction, volume_data):
    t = 0.0
    step = 0.1
    t_ext, t_int = None, None
    while t < 100.0:
        pt = origin + direction * t
        sdf = get_sdf(pt, volume_data)
        if sdf > 0 and t_ext is None:
            t_ext = t
        if sdf < 0 and t_int is None:
            t_int = t
        if t_ext is not None and t_int is not None:
            break
        t += step
    return t_ext, t_int

def bisect_surface(t_ext, t_int, volume_data, threshold, origin, direction):
    while abs(t_ext - t_int) > threshold:
        t_mid = (t_ext + t_int) / 2.0
        pt = origin + direction * t_mid
        sdf_val = get_sdf(pt, volume_data)
        if sdf_val > 0:
            t_ext = t_mid
        else:
            t_int = t_mid
    return (t_ext + t_int) / 2.0

def get_sdf(point, volume_data):
    x, y, z = point
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    # Clamp indices to avoid out-of-bounds access
    ix = max(0, min(ix, volume_data.width - 2))
    iy = max(0, min(iy, volume_data.height - 2))
    iz = max(0, min(iz, volume_data.depth - 2))
    s00 = volume_data.sdf[ix, iy, iz] * (1-fx) + volume_data.sdf[ix+1, iy, iz] * fx
    s10 = volume_data.sdf[ix, iy+1, iz] * (1-fx) + volume_data.sdf[ix+1, iy+1, iz] * fx
    s0 = s00 * (1-fy) + s10 * fy
    s1 = volume_data.sdf[ix, iy, iz+1] * (1-fx) + volume_data.sdf[ix+1, iy, iz+1] * fx
    s2 = volume_data.sdf[ix, iy+1, iz+1] * (1-fx) + volume_data.sdf[ix+1, iy+1, iz+1] * fx
    s = s0 * (1-fz) + s2 * fz
    return s

def central_difference_gradient(point, volume_data):
    x, y, z = point
    nx = get_sdf(point + vec3(-1, 0, 0), volume_data) - get_sdf(point + vec3(1, 0, 0), volume_data)
    ny = get_sdf(point + vec3(0, -1, 0), volume_data) - get_sdf(point + vec3(0, 1, 0), volume_data)
    nz = get_sdf(point + vec3(0, 0, -1), volume_data) - get_sdf(point + vec3(0, 0, 1), volume_data)
    return vec3(nx, ny, nz)

def get_direction_from_texture(point, texture_map):
    u, v = point_to_uv(point)
    return normalize_vec3(texture_map[u, v])

def normalize_sdf(volume_data, point):
    # [G] Normalizes SDF to [0, 1] range; exact scaling depends on dataset bounds
    sdf_val = get_sdf(point, volume_data)
    return max(0.0, min(1.0, sdf_val))

def perlin_noise(p):
    # [G] Standard 3D Perlin noise implementation
    return hash_noise(p)

def convolve_color_along_direction(point, direction, volume_data):
    color_sum = vec3(0.0, 0.0, 0.0)
    for i in range(5):
        sample_pt = point + i * direction * 0.1
        color_sum += volume_data.color[int(sample_pt.x), int(sample_pt.y), int(sample_pt.z)]
    return color_sum / 5.0

# Helper vector math
class vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return vec3(self.x * s, self.y * s, self.z * s)
    def __rmul__(self, s): return self.__mul__(s)
    def __getitem__(self, i): return [self.x, self.y, self.z][i]
def dot_vec3(a, b): return a.x*b.x + a.y*b.y + a.z*b.z
def normalize_vec3(v):
    l = (v.x**2 + v.y**2 + v.z**2)**0.5
    return vec3(v.x/l, v.y/l, v.z/l) if l > 0 else vec3(0,0,0)
def reflect_vec3(I, N): return I - 2 * dot_vec3(I, N) * N
def point_to_uv(point): return (point.x % 1.0, point.y % 1.0)
def hash_noise(p): return (p.x * 12.9898 + p.y * 78.233 + p.z * 45.164) % 1.0 # [G] Placeholder hash for noise
```

**Parameters:**
*   **Voxel Array Size:** Typically 30x30x30, 50x50x50, or the maximum size allowed by physical memory [S1, unofficial].
*   **Threshold Parameters:** Used to determine if the calculated new value (voxel density + Perlin noise) defines the surface boundary [S1, unofficial].
*   **Frequency of Perlin Noise:** Adjusts the width of the brush-stroke [S1, unofficial].
*   **Vector Field:** Obtained from a user-defined texture map, controls the direction and style of the brush-stroke [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Gradient Estimation Failure:** The Central Difference Method cannot estimate the gradient if the derivative of voxel densities does not exist [S1, unofficial]. The Geo-Dome method must be used in these situations [S1, unofficial].
*   **Geo-Dome Artifacts:** Limited vertex count in the Geo-Dome can cause artifacts [S1, unofficial]. Rotating the Geo-Dome around a random axis with random magnitude helps remove these artifacts [S1, unofficial].
*   **Memory Constraints:** Larger voxel sizes generate higher quality images but require large amounts of physical memory and longer processing times [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dependent on voxel array size and ray casting steps [S1, unofficial]. Larger voxel sizes increase processing time significantly [S1, unofficial].
*   **Memory Complexity:** Proportional to the voxel array size [S1, unofficial]. 30x30x30 and 50x50x50 are common, but larger sizes are limited by physical memory [S1, unofficial].
*   **Strengths:** Produces artistic, painterly effects [S1, unofficial]. Allows intuitive user control over brush-stroke direction via texture maps [S1, unofficial]. Can be animated by simulating the vector field [S1, unofficial].
*   **Limitations:** Requires preprocessing (voxelization) [S1, unofficial]. Sensitive to voxel size (quality vs. memory trade-off) [S1, unofficial]. Standard compositing is replaced by bisection, which may be slower for complex boundaries [S1, unofficial].
*   **When to use:** When an artistic, non-photorealistic look with specific brush-stroke directions is desired [G].
*   **When not to use:** When photorealism is required or when computational resources are severely limited for large datasets [G].

## Background
Volume Painting was proposed by Funda et al. [S1, unofficial]. It builds on earlier non-photorealistic volume rendering concepts, such as the 2D spatial domain LIC technique proposed by Ebert and Rheingans [S1, unofficial]. The method is used in computer graphics for artistic visualization of 3D data, such as medical or scientific datasets, to enhance aesthetic appeal and interpretability through brush-stroke simulation [S1, unofficial].

## Sources
[S1] Volume painting: incorporating volumetric rendering with line ..., http://oaktrust.library.tamu.edu/handle/1969.1/2642, fetched 2026-10-27 (unofficial)
