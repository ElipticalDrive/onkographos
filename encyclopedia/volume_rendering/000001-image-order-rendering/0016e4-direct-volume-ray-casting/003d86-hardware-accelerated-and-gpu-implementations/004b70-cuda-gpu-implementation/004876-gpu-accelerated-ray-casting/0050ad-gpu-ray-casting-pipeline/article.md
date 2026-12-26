# GPU Ray Casting Pipeline

Also called: CUDA-based Ray-casting

## Overview
The GPU Ray Casting Pipeline is a hardware-accelerated direct volume rendering method that offloads ray traversal and front-to-back compositing to the graphics processing unit to generate a 2D image from volumetric data [S2, unofficial]. It builds on the [GPU-accelerated ray casting](12256-gpu-accelerated-ray-casting.md) method [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric data sets, typically derived from CT and MRI images [S2, unofficial].
*   **Output:** A final 2D image rendered by the GPU [S2, unofficial].

**Data Structures:**
1.  **Volume Model:** The volumetric data is stored in a 3D texture on the GPU [S2, unofficial]. The CPU reads the original data set and builds this volume model [S2, unofficial].
2.  **Ray Definition:** Implicitly defined by the camera position and viewport geometry for each output pixel [G].

**Optical and Illumination Models:**
*   **Optical Model:** An emission-absorption model estimates the volume-rendering integral [S2, unofficial].
*   **Illumination Model:** A Blinn-Phong illumination model approximates light scattering [S2, unofficial].

**Algorithm Steps:**
1.  **Data Preparation:** The CPU reads the original volumetric data set [S2, unofficial].
2.  **Texture Upload:** The CPU builds a volume model from the data and stores it in a 3D texture [S2, unofficial].
3.  **Transfer:** The 3D texture is passed to the GPU [S2, unofficial].
4.  **Ray Casting:** The GPU performs ray casting on the 3D texture to generate the final image [S2, unofficial]. Rays are cast from the camera through the volume, and color and opacity are accumulated along each ray path using front-to-back compositing [S2, unofficial].

**Formulas:**
The rendering integral is estimated using the standard emission-absorption model [G]:
$$C = \int_{t_0}^{t_1} c(t) e^{-\int_{t_0}^t \alpha(\tau) d\tau} dt$$
where $c(t)$ is the emitted color and $\alpha(t)$ is the absorption coefficient at position $t$ [G]. Discretized with step size $\Delta t$, the front-to-back compositing updates are:
$$C_{out} = C_{in} + c_i (1 - \alpha_{in})$$
$$\alpha_{out} = \alpha_{in} + \alpha_i (1 - \alpha_{in})$$
where $\alpha_i = 1 - e^{-\alpha(t_i) \Delta t}$ is the segment opacity [G]. The illumination $L$ at a sample point is calculated using the Blinn-Phong model [G]:
$$L = k_a I_a + \sum k_d I_d \max(0, \mathbf{n} \cdot \mathbf{l}) + k_s I_s (\mathbf{r} \cdot \mathbf{v})^p$$
where $\mathbf{n}$ is the surface normal, $\mathbf{l}$ is the light direction, $\mathbf{v}$ is the view direction, and $\mathbf{r}$ is the reflection vector [G].

**Parameters:**
*   `step_size`: Distance between samples along the ray (typical: 0.01 to 0.05 world units) [G].
*   `max_traversal`: Maximum ray length before termination (typical: 1000.0) [G].
*   `opacity_threshold`: Early exit threshold for accumulated opacity (typical: 0.99) [G].

**Edge Cases and Pitfalls:**
*   **Zero-length rays:** Normalizing a zero vector yields undefined results; a guard clause returns a zero vector [G].
*   **Out-of-bounds access:** Ray positions outside the volume domain must be clipped or cause early termination to prevent memory errors [G].
*   **Degenerate gradients:** Flat regions produce zero gradients; a fallback normal (e.g., ray direction) prevents division-by-zero in shading [G].
*   **Precision:** Floating-point accumulation order affects color bleeding; front-to-back compositing is numerically stable for translucent volumes [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec3(r, g, b):
    return (r, g, b)

def floor(x):
    return int(x) if x >= 0 else int(x) - 1

def normalize(v):
    l = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return (v[0]/l, v[1]/l, v[2]/l) if l > 1e-8 else (0.0, 0.0, 0.0)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def tri_linear_sample(data, p):
    ix, iy, iz = p[0] * (data.shape[0]-1), p[1] * (data.shape[1]-1), p[2] * (data.shape[2]-1)
    x0, y0, z0 = floor(ix), floor(iy), floor(iz)
    x1, y1, z1 = x0+1, y0+1, z0+1
    dx, dy, dz = ix-x0, iy-y0, iz-z0
    def v(x, y, z):
        return data[min(x, data.shape[0]-1)][min(y, data.shape[1]-1)][min(z, data.shape[2]-1)]
    c00 = v(x0, y0, z0) * (1-dx) + v(x1, y0, z0) * dx
    c10 = v(x0, y1, z0) * (1-dx) + v(x1, y1, z0) * dx
    c01 = v(x0, y0, z1) * (1-dx) + v(x1, y0, z1) * dx
    c11 = v(x0, y1, z1) * (1-dx) + v(x1, y1, z1) * dx
    return c00 * (1-dy) * (1-dz) + c10 * dx * (1-dy) * (1-dz) + c01 * (1-dy) * dz + c11 * dx * (1-dy) * dz

def compute_gradient(data, p):
    eps = 0.001
    def v(x, y, z):
        return data[min(max(floor(x*(data.shape[0]-1)),0), data.shape[0]-1)][min(max(floor(y*(data.shape[1]-1)),0), data.shape[1]-1)][min(max(floor(z*(data.shape[2]-1)),0), data.shape[2]-1)]
    gx = v(p[0]+eps, p[1], p[2]) - v(p[0]-eps, p[1], p[2])
    gy = v(p[0], p[1]+eps, p[2]) - v(p[0], p[1]-eps, p[2])
    gz = v(p[0], p[1], p[2]+eps) - v(p[0], p[1], p[2]-eps)
    return (gx, gy, gz)

def gpu_ray_casting_pipeline(volume_data, camera_origin, ray_directions, res_x, res_y, step_size):
    output_color = [[vec3(0.0, 0.0, 0.0) for _ in range(res_x)] for _ in range(res_y)]
    output_alpha = [[0.0 for _ in range(res_x)] for _ in range(res_y)]

    for y in range(res_y):
        for x in range(res_x):
            ray_o = camera_origin
            ray_d = normalize(ray_directions[y][x])
            color = vec3(0.0, 0.0, 0.0)
            alpha = 0.0
            t = 0.0

            while t < 1000.0:
                pos = (ray_o[0] + t * ray_d[0], ray_o[1] + t * ray_d[1], ray_o[2] + t * ray_d[2])
                if not (0.0 <= pos[0] < 1.0 and 0.0 <= pos[1] < 1.0 and 0.0 <= pos[2] < 1.0):
                    break
                density = tri_linear_sample(volume_data, pos)
                alpha_seg = 1.0 - math.exp(-density * step_size)
                grad = compute_gradient(volume_data, pos)
                normal = normalize(grad)
                view_dir = normalize((-ray_d[0], -ray_d[1], -ray_d[2]))
                light_dir = normalize((0.5, 1.0, 0.3))
                half_vec = normalize((light_dir[0] + view_dir[0], light_dir[1] + view_dir[1], light_dir[2] + view_dir[2]))
                diff = max(dot(normal, light_dir), 0.0)
                spec = pow(max(dot(normal, half_vec), 0.0), 32.0)
                base_color = 0.2 + 0.6 * diff + 0.2 * spec
                color_seg_r = 0.8 * base_color
                color_seg_g = 0.8 * base_color
                color_seg_b = 0.8 * base_color
                weight = alpha_seg * (1.0 - alpha)
                color = vec3(color[0] + color_seg_r * weight, color[1] + color_seg_g * weight, color[2] + color_seg_b * weight)
                alpha = alpha + weight
                if alpha >= 0.99:
                    break
                t += step_size
            output_color[y][x] = color
            output_alpha[y][x] = alpha
    return output_color, output_alpha
```

## Subtopics

### [GPU-based Raycasting Rendering](14516-gpu-based-raycasting-rendering.md)
GPU-based raycasting renders volumetric datasets by casting rays from the camera through the volume on the GPU, accumulating color and opacity along each ray path. It builds on the [GPU Ray Casting Pipeline](14281-gpu-ray-casting-pipeline.md) [G].

### [GPU Raycasting for Stack-Based Terrains](15741-gpu-raycasting-for-stack-based-terrains.md)
GPU Raycasting for Stack-Based Terrains (SBRT) is a direct volume rendering technique adapted for geoscientific terrain data, implemented on the GPU to enable real-time visualization. It solves the problem of efficiently rendering complex, layered subsurface structures by casting rays from a virtual camera through each output buffer pixel and composing sampled colors along the ray path. What sets it apart from standard raycasting is its specific adaptation to the SBRT data structure, which uses a stack-based representation of geological intervals, and its hybrid deferred strategy for normal calculation to avoid the performance bottlenecks associated with 3D convolution on sparse stack data.

### Single-pass GPU Ray-casting
Performs GPU ray-casting using a single-pass approach, taking advantage of dynamic looping and branching [S1].

### OpenCL Raycast Pipeline Launch
Copies screen and back buffers between frame 0 and 1 using `ocl_memcpy` [S3, unofficial]. Launches `raycast_fillhole2` kernel with 2D workgroup size `res_x, res_y`, local size `16, 16`, passing `mem_screenbuffer`, `mem_backbuffer`, `res_x`, `res_y`, `frame` as parameters [S3, unofficial]. Begins PBO mapping for `mem_screenbuffer_tex` [S3, unofficial]. Launches `raycast_colorize` kernel with 2D workgroup size `res_x, res_y`, local size `16, 16`, passing `mem_screenbuffer`, `mem_screenbuffer_tex`, `res_x`, `res_y` as parameters [S3, unofficial]. Ends all OpenCL kernels [S3, unofficial].

### Ray Casting Engine Pipeline (ASQ, REX, COLOSSUS, COMET)
A hardware pipeline architecture mapping algorithmic steps to VLSI units: ASQ (Address Sequencer), REX (Reconstructor and EXtractor), COLOSSUS (Shading), and COMET (Compositing), achieving one resample location processed per clock cycle at peak performance [S4]. ASQ generates ray points, clips against clip planes and volume boundaries, computes memory addresses, and schedules access types for High-Speed/High-Quality modes [S4]. REX performs tri-linear interpolation, gradient approximation (both modes), and gradient magnitude calculation [S4]. Lookup tables provide opacity (Q), color (RGB), and specular coefficient (ks) based on function value (D) and gradient magnitude (G) [S4]. COLOSSUS evaluates the Phong illumination model using logarithmic arithmetic [S4]. COMET sums up intensity contributions of all points on a ray in front-to-back order and passes pixel color to the framebuffer [S4]. Peak performance completes one resample location per clock cycle [S4]. Rendering speed is approximately 2.5Hz for 256^3 data sets with the basic unit (4 VLSI chips + volume memory) [S4].

## Operating characteristics
Not given in the sources.

## Background
The basic rendering pipeline described here is intended to familiarize the reader with the different topics that appear in the rest of the thesis [S2, unofficial]. The methods proposed are based on the ray casting algorithm using the front-to-back compositing scheme [S2, unofficial]. The approaches presented in this thesis propose different modifications to this basic pipeline in order to obtain the desired results [S2, unofficial]. For a detailed overview on Visualization, recommended books include *The Visualization Handbook* edited by Charles D. Hansen and Christopher R. Johnson [S2, unofficial], *Visualization in Medicine* by Bernhard Preim and Dirk Bartz [S2, unofficial], and *Real-Time Volume Graphics* by Klaus Engel, Markus Hadwiger, Joe M. Kniss, Christoph Rezk-Salama and Daniel Weiskopf [S2, unofficial], which also presents technical details for the implementation of different visualization methods [S2, unofficial].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S3] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)
[S4] A scalable architecture for volume rendering, https://doi.org/10.1016/0097-8493(95)00044-5, fetched 2026-10-24
