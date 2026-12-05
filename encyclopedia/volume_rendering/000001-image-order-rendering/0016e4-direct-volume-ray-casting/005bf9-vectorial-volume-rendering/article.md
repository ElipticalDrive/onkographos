# Vectorial Volume Rendering

Also called: Direct Volume Rendering with Ray Casting, Vectorial Volume Ray Casting, Volume Rendering for Vectorial Volumes

## Overview
Vectorial Volume Rendering extends standard scalar direct volume ray casting to handle input data where each voxel contains a distribution of material probabilities rather than a single scalar intensity [S1, S2]. It solves the problem of visualizing classified multi-material volumes by computing gradients and optical properties from weighted material contributions, allowing for the simultaneous rendering of multiple material types with distinct visual attributes [S1, S2].

## How it works
**Inputs and Outputs**
*   **Input**: $K$ material probability volumes $P_k$, where $P_k(x,y,z)$ represents the probability of the $k$-th material at each voxel location, and a set of user-defined material properties for each material $k$, consisting of a color vector $\mathbf{C}_k$ (RGB) and an opacity scalar $\alpha_k$ [S1, S2].
*   **Output**: A 2D image where each pixel contains the composited color $\mathbf{C}_{out}$ and accumulated opacity $\alpha_{out}$ [S1, S2].

**Data Structures**
The input consists of $K$ 3D arrays of floating-point values representing material probabilities, and a list of size $K$ storing the material properties $\mathbf{C}_k \in \mathbb{R}^3$ and $\alpha_k \in [0, 1]$ [S1, S2]. An intermediate 3D array $D$ of the same dimensions is used for gradient calculation [S1].

**Numbered Steps**
1.  **Ray Definition**: For each pixel, define a ray $r(t) = \mathbf{o} + t\mathbf{d}$ intersecting the volume bounding box at $t_{near}$ and $t_{far}$ [G]. Discretize the segment into $N$ samples with step $\Delta t = (t_{far} - t_{near}) / N$ [G].
2.  **Sampling Material Probabilities**: For each sample position $\mathbf{p}_i$ along the ray, retrieve the probability $p_{k,i}$ for each material $k \in \{1, \dots, K\}$ using tri-linear interpolation from the $K$ probability volumes [S2].
3.  **Density Volume Construction**: To enable gradient calculation, construct a scalar density volume $D$ where the value at each voxel is the weighted sum of material opacities:
    $$D(x,y,z) = \sum_{k=1}^{K} p_k(x,y,z) \alpha_k$$
    Here, $p_k$ is the material probability and $\alpha_k$ is the user-assigned opacity for material $k$ [S1]. This replaces the traditional density $\rho_k$ to simplify user input by avoiding confusion between density and opacity [S1].
4.  **Gradient Calculation**: Compute the gradient $\nabla D(\mathbf{p}_i)$ at the current sample position $\mathbf{p}_i$ using the constructed density volume $D$. Any standard scalar volume gradient calculation method (e.g., central differences) may be applied [S1]. This gradient serves as the surface normal for shading [S1, S2].
5.  **Transfer Function and Shading**: Determine the sample color $\mathbf{c}_i$ and opacity $\alpha_i$ using one of two methods:
    *   **Class Decision Method**: Calculate the first derivative of each material probability $p_k$ along the ray direction. Select the material $k^*$ that yields the maximum derivative. Assign the sample color $\mathbf{c}_i = \mathbf{C}_{k^*}$ and opacity $\alpha_i = \alpha_{k^*}$ [S1].
    *   **Composed Color and Opacity Method**: Compute the sample color and opacity directly from the interpolated probabilities and material properties. The sample color is the weighted sum of material colors: $\mathbf{c}_i = \sum_{k=1}^{K} p_{k,i} \mathbf{C}_k$. The sample opacity is derived from the total density or a specific transfer function applied to the probabilities, often enhanced by boundary detection using the gradient $\nabla D$ to increase opacity in heterogeneous regions and decrease it in homogeneous ones [S1, S2].
    *   **Shading**: Apply Phong’s shading model using the gradient $\nabla D(\mathbf{p}_i)$ as the normal vector to modulate the base color $\mathbf{c}_i$ into a shaded color $\mathbf{c}'_i$ [S2].
6.  **Compositing**: Composite the shaded sample $(\mathbf{c}'_i, \alpha_i)$ into the accumulated pixel color and opacity using the front-to-back volume rendering equation [G]:
    $$\mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}'_i \cdot \alpha_i$$
    $$\alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_i$$
    Initialize $\mathbf{C}_{acc} = (0,0,0)$ and $\alpha_{acc} = 0$ [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vectorial_volume_rendering(probability_volumes, material_properties, ray, num_samples):
    K = len(probability_volumes)
    dims = probability_volumes[0].shape
    
    # Precompute Density Volume: D = sum(p_k * alpha_k)
    density_volume = [[[0.0]*dims[2] for _ in range(dims[1])] for _ in range(dims[0])]
    for k in range(K):
        alpha_k = material_properties[k].opacity
        for x in range(dims[0]):
            for y in range(dims[1]):
                for z in range(dims[2]):
                    density_volume[x][y][z] += probability_volumes[k][x][y][z] * alpha_k

    # Compute Gradient of Density Volume using central differences
    grad_D = [[[None]*dims[2] for _ in range(dims[1])] for _ in range(dims[0])]
    for x in range(1, dims[0]-1):
        for y in range(1, dims[1]-1):
            for z in range(1, dims[2]-1):
                grad_D[x][y][z] = (
                    (density_volume[x+1][y][z] - density_volume[x-1][y][z]) / 2.0,
                    (density_volume[x][y+1][z] - density_volume[x][y-1][z]) / 2.0,
                    (density_volume[x][y][z+1] - density_volume[x][y][z-1]) / 2.0
                )

    acc_color = (0.0, 0.0, 0.0)
    acc_alpha = 0.0
    dt = (ray.t_far - ray.t_near) / num_samples

    for i in range(num_samples):
        t = ray.t_near + i * dt
        pos = (ray.o[0] + t * ray.d[0], ray.o[1] + t * ray.d[1], ray.o[2] + t * ray.d[2])

        # Sample probabilities
        probs = [trilinear_interpolate(probability_volumes[k], pos) for k in range(K)]
        # Sample gradient
        normal = trilinear_interpolate_vector(grad_D, pos)

        # Composed Color and Opacity
        sample_color = (0.0, 0.0, 0.0)
        sample_alpha = 0.0
        for k in range(K):
            c_k = material_properties[k].color
            sample_color = (sample_color[0] + probs[k]*c_k[0], 
                            sample_color[1] + probs[k]*c_k[1], 
                            sample_color[2] + probs[k]*c_k[2])
            sample_alpha += probs[k] * material_properties[k].opacity
        sample_alpha = min(sample_alpha, 1.0)

        # Phong Shading
        shaded_color = apply_phong_shading(sample_color, normal, ray.d)

        # Front-to-Back Compositing
        if sample_alpha > 0:
            contribution = (1.0 - acc_alpha) * shaded_color * sample_alpha
            acc_color = (acc_color[0] + contribution[0], 
                         acc_color[1] + contribution[1], 
                         acc_color[2] + contribution[2])
            acc_alpha += (1.0 - acc_alpha) * sample_alpha

    return acc_color, acc_alpha

def trilinear_interpolate(volume, pos):
    x, y, z = pos
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = x0+1, y0+1, z0+1
    fx, fy, fz = x-x0, y-y0, z-z0
    def v(x, y, z): return volume[max(0,min(x, volume.shape[0]-1))][max(0,min(y, volume.shape[1]-1))][max(0,min(z, volume.shape[2]-1))]
    c00 = v(x0,y0,z0)*(1-fx) + v(x1,y0,z0)*fx
    c01 = v(x0,y1,z0)*(1-fx) + v(x1,y1,z0)*fx
    c10 = v(x0,y0,z1)*(1-fx) + v(x1,y0,z1)*fx
    c11 = v(x0,y1,z1)*(1-fx) + v(x1,y1,z1)*fx
    return (c00*(1-fy) + c01*fy)*(1-fz) + (c10*(1-fy) + c11*fy)*fz

def trilinear_interpolate_vector(grad_volume, pos):
    x, y, z = pos
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = x0+1, y0+1, z0+1
    fx, fy, fz = x-x0, y-y0, z-z0
    def g(x, y, z): return grad_volume[max(0,min(x, grad_volume.shape[0]-1))][max(0,min(y, grad_volume.shape[1]-1))][max(0,min(z, grad_volume.shape[2]-1))]
    def interp_v(vx, vy, vz):
        c00 = g(x0,y0,z0)*(1-fx) + g(x1,y0,z0)*fx
        c01 = g(x0,y1,z0)*(1-fx) + g(x1,y1,z0)*fx
        c10 = g(x0,y0,z1)*(1-fx) + g(x1,y0,z1)*fx
        c11 = g(x0,y1,z1)*(1-fx) + g(x1,y1,z1)*fx
        return (c00*(1-fy) + c01*fy)*(1-fz) + (c10*(1-fy) + c11*fy)*fz
    return (interp_v(0,0,0), interp_v(1,0,0), interp_v(2,0,0))

def apply_phong_shading(base_color, normal, view_dir):
    # Simplified Phong: diffuse + specular, assuming light_dir=(0,1,1) normalized
    import math
    n = normal / math.sqrt(sum(c*c for c in normal))
    l = (0.0, 1.0, 1.0) / math.sqrt(2.0)
    r = (2.0 * sum(n[i]*l[i] for i in range(3)) * n[i] - l[i] for i in range(3))
    r = tuple(r)
    v = view_dir / math.sqrt(sum(c*c for c in view_dir))
    spec = max(0.0, sum(r[i]*v[i] for i in range(3))) ** 32.0
    diff = max(0.0, sum(n[i]*l[i] for i in range(3)))
    return (base_color[0]*(0.5 + 0.5*diff) + 0.3*spec,
            base_color[1]*(0.5 + 0.5*diff) + 0.3*spec,
            base_color[2]*(0.5 + 0.5*diff) + 0.3*spec)
```

**Parameters**
*   $K$: Number of materials. Typical values depend on the segmentation (e.g., 3-10 for medical tissues) [S1, S2].
*   $\alpha_k$: User-assigned opacity for material $k$. Range $[0, 1]$ [S1, S2].
*   $\mathbf{C}_k$: User-assigned color for material $k$. Range $[0, 1]$ per channel [S1, S2].

**Edge Cases and Pitfalls**
*   **Gradient Noise**: Since the density volume $D$ is a weighted sum of probabilities, noise in probability estimates can lead to noisy gradients, affecting shading quality [S1].
*   **Class Decision Ambiguity**: In the Class Decision method, if multiple materials have similar derivatives along the ray, the selection may be unstable [S1].
*   **Boundary Opacity Modulation**: The Composed method relies on gradient magnitude to modulate opacity at material boundaries, which requires careful tuning to avoid over-enhancement or washing out of internal structures [S2].

## Operating characteristics
*   **Time Complexity**: The method requires $K$ texture fetches and interpolations per sample position, making it computationally heavier than scalar rendering [S2].
*   **Memory Complexity**: Storage scales with $K$ probability volumes plus the intermediate density volume and its gradient array [S1].
*   **Strengths**: Allows for the simultaneous visualization of multiple classified materials with distinct colors and opacities without requiring separate rendering passes for each material [S1]. The use of a density volume for gradients provides a consistent normal field for shading across material boundaries [S1].
*   **Limitations**: Computationally heavier than scalar rendering due to multiple texture fetches and interpolation operations per sample [S2]. The quality of shading depends heavily on the accuracy of the probability volumes and the constructed density field [S1].
*   **When to Use**: When visualizing multi-material volumes where material boundaries and internal structures of different classes need to be seen simultaneously with distinct visual cues [S1, S2].

## Background
Vectorial Volume Rendering expands on the scalar volume rendering pipeline by introducing specific techniques for gradient calculation (using a weighted density volume) and transfer function design (Class Decision or Composed Color/Opacity) [S1]. It addresses the limitations of scalar methods when applied to classified multi-material data, where voxels contain probabilistic mixtures rather than single intensity values [S1, S2]. The approach builds on the foundational work of Drebin et al. regarding density-based gradient calculation for shading [S1, S2].

## Sources
[S1] A Multi-Volume Visualization Framework for Spatial Aligned Volumes after 3D/3D Image Registration, https://doi.org/10.1109/ICISE.2009.77, fetched 2026-10-26
[S2] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
