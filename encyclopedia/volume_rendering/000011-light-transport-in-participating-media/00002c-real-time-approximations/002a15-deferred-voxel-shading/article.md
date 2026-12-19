# Deferred Voxel Shading

Also called: Deferred Voxel Cone Tracing, Villegas Voxel Cone Tracing, Villegas Voxel Shading

## Overview
Deferred Voxel Shading is a real-time global illumination technique that merges voxel cone tracing with deferred shading to compute indirect lighting effects including diffuse/specular reflection, color blending, emissive materials, and shadows [S2, unofficial]. It solves the problem of redundant lighting calculations for overlapping polygons in scenes with many light sources by delaying lighting computations until after all geometry is rendered, applying voxel-based indirect illumination per-pixel in screen space [S1, unofficial]. Unlike forward voxel cone tracing, it integrates direct illumination and emission data directly into the voxelization stage, enabling accurate approximation of indirect light contribution from bright surfaces even in occluded areas [S1, unofficial][S2, unofficial].

## How it works
The method consists of four sequential steps: Voxelization, Voxel Illumination, Anisotropic Voxel Generation, and Voxel Cone Tracing [S2, unofficial].

### Inputs and Outputs
**Inputs:** Scene geometry, material properties (albedo $\rho$, normal $N$, emission $E$), light sources (point, spot, directional with intensity $L_i$ and direction $\Psi$), and camera parameters [S2, unofficial].
**Outputs:** Final pixel color with indirect illumination [S2, unofficial].

### Data Structures
The voxel structure relies on several 3D textures bound as `uimage3D` (unsigned integer) or standard 3D textures for interpolation [S2, unofficial].
1. **Voxelization Storage:** Three 3D textures with `r32ui` format. `voxelAlbedo` stores averaged albedo per voxel, `voxelNormal` stores averaged surface normal per voxel, and `voxelEmission` stores light emission per voxel. Atomic averaging operations are used to average values from fragments surrounding the voxel volume during conservative voxelization [S2, unofficial].
2. **Radiance Volume:** A 3D texture storing the maximum level of detail (LOD) for the voxelized scene. It holds the computed outgoing radiance per voxel after direct illumination and emission are added [S2, unofficial].
3. **Directional Volumes:** Six 3D textures at half the resolution of the Radiance Volume. One texture per axis direction (positive/negative X, Y, Z). Mipmap levels store directional values for anisotropic sampling [S2, unofficial].
4. **Flag Volume:** A single-value 3D texture used to identify voxels as static. Used during dynamic updates to prevent overwriting static geometry [S2, unofficial].

### Numbered Steps

#### Step 1: Voxelization
1. Perform conservative voxelization of the scene geometry [S2, unofficial].
2. For each voxel generated, use atomic operations to average and store albedo into `voxelAlbedo`, normal into `voxelNormal`, and emission into `voxelEmission` [S2, unofficial].
3. **Dynamic Update Handling:** Maintain a `Flag Volume`. During static voxelization, write to `Flag Volume` to mark positions as static. During dynamic voxelization, read `Flag Volume` before writing; if the position is marked static, discard the write. Clear previous dynamic voxels using compute shaders by checking `Flag Volume`: clear if the voxel exists and is dynamic [S2, unofficial].

#### Step 2: Voxel Illumination
Compute direct lighting per voxel in a compute shader. This step calculates outgoing radiance using the voxel's normal and position [S2, unofficial].
1. **Voxel Position:** Extract world-space position from voxel 3D coordinates [S2, unofficial].
2. **Normal Weighted Attenuation:** To handle uneven normals within a voxel, calculate attenuation per face:
   $$ D_{x,y,z} = (\hat{i}\cdot\Psi, \hat{j}\cdot\Psi, \hat{k}\cdot\Psi) $$
   where $\Psi$ is the light direction and $\hat{i}, \hat{j}, \hat{k}$ are the voxel axes [S2, unofficial].
3. **Dominant Face Selection:** Select dominant faces based on the sign of the voxel averaged normal vector component $N_\omega$:
   $$ D_{\omega} = \begin{cases} \max\{D_\omega, 0\}, & N_\omega>0 \\ \max\{-D_\omega, 0\}, & \text{otherwise} \end{cases} $$
4. **Reflectance Model:** Compute the direct illumination contribution $V_r$:
   $$ W = N^2 $$
   $$ V_{r} = L_{i}\frac{\rho}{\pi}(W_x D_x + W_y D_y + W_z D_z) $$
   where $L_i$ is light intensity, $\rho$ is voxel albedo, and $N$ is the voxel normal vector [S2, unofficial].
5. **Emission Handling:** Add the emission term from `voxelEmission` to $V_r$ [S2, unofficial].
6. **Voxel Occlusion (Soft Shadows):** Trace a ray from the voxel position in the direction of the light $\Psi$. Sample the voxelized volume to determine if a voxel exists at the ray position. Accumulate soft shadows using:
   $$ \nu = \nu + (1 - \nu)\kappa\div t $$
   where $\kappa$ is the value accumulated per collision, $t$ is the traced distance, and $1 - \nu$ represents the final occlusion value. If a voxel is found, it is considered occluded [S2, unofficial].
7. Store the final radiance value in the **Radiance Volume** [S2, unofficial].

#### Step 3: Generate Anisotropic Voxels
Generate mipmaps for the directional volumes to enable precise cone tracing [S2, unofficial].
1. For each mipmap level, execute a compute shader thread per voxel using values from the previous level [S2, unofficial].
2. Perform volumetric integration in depth to compute directional values [S2, unofficial].
3. Average directional values from the previous level to obtain the resulting value for a certain direction [S2, unofficial].
4. Store results in the six **Directional Volumes** [S2, unofficial].

#### Step 4: Voxel Cone Tracing
Performed in the fragment shader as a screen-space effect [S2, unofficial].
1. **Cone Parameters:** Each cone is defined by an origin $C_o$, a direction $C_d$, and an aperture angle $\theta$ [S2, unofficial].
2. **Cone Diameter:** Calculate diameter $d$ at traced distance $t$:
   $$ d=2t\times\tan(\theta\div 2) $$
3. **Mipmap Level Selection:** Determine which mipmap level $V_{level}$ to sample:
   $$ V_{level} = \log_2(d\div V_{size}) $$
   where $V_{size}$ is the size of a voxel at the maximum level of detail [S2, unofficial].
4. **Directional Sampling:** Determine which three directional volumes to sample based on the cone direction $C_d$. Linearly interpolate the three samples from the selected directional volumes. If the required mipmap level ranges between the maximum level and the first filtered level, use linear interpolation between samples from the Radiance Volume and Directional Volumes [S2, unofficial].
5. **Volumetric Front-to-Back Accumulation:** Initialize accumulated color $c = 0$ and occlusion $\alpha = 0$. In each step, retrieve outgoing radiance $c_2$ and occlusion $\alpha_2$ from the voxel structure. Update values:
   $$ c = \alpha c + (1-\alpha)\alpha_2c_2 $$
   $$ \alpha = \alpha + (1-\alpha)\alpha_2 $$
6. **Step Size:** Modify the distance $d'$ between cone steps by a factor $\beta$. $\beta = 1$ makes $d'$ equivalent to current diameter $d$. Values $< 1$ produce higher quality but require more samples [S2, unofficial].
7. **Indirect Illumination Approximation:** Partition the hemisphere integral into a sum of integrals resembling cones. For a Blinn-Phong material, use few large cones distributed over the normal-oriented hemisphere for diffuse reflection, and a single cone in the reflected direction for specular reflection, where aperture depends on the specular exponent [S2, unofficial].
8. **Ambient Occlusion:** Use the same cones as diffuse reflection. Accumulate the occlusion value $\alpha_2$ at each step, multiplied with a weighting function $f(r) = \frac{1}{1+\lambda r}$ based on the current cone radius $r$ [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def atomic_average_texture(texture, pos, value):
    """Simulates imageAtomicRGBA8Avg: reads current value, averages with new value, writes back."""
    current = texture.read(pos)
    texture.write(pos, (current + value) / 2.0)

def conservative_voxelize(position, voxel_size):
    """Standard conservative voxelization: projects world position to voxel grid coordinates."""
    return (position / voxel_size).floor()

def voxel_exists_at(volume, pos):
    """Checks if a voxel exists at a position using any voxelization volume."""
    return volume.read(pos) != 0.0

def sample_directional_volumes(cone_dir, level, dir_volumes, radiance_vol, v_size):
    """[G] Linear interpolation between three directional volumes based on cone direction signs,
    blended with radiance volume if LOD is between max and first filtered level."""
    # Standard 3D texture sampling logic
    return {'radiance': 0.0, 'occlusion': 0.0}

def average_directional_values(dir_volumes, pos, prev_level):
    """[G] Volumetric integration in depth and averaging from previous mipmap level."""
    # Standard compute shader reduction logic
    return 0.0

def deferred_voxel_shading(geometry, lights, camera, flag_volume, voxel_albedo, voxel_normal, voxel_emission, radiance_volume, directional_volumes, V_size, beta):
    # Step 1: Voxelization
    # Clear previous dynamic voxels first
    for voxel_pos in flag_volume.indices():
        if flag_volume.read(voxel_pos) == 0: # 0 indicates dynamic
            voxel_albedo.write(voxel_pos, 0.0)
            voxel_normal.write(voxel_pos, 0.0)
            voxel_emission.write(voxel_pos, 0.0)

    for fragment in geometry:
        voxel_pos = conservative_voxelize(fragment.position, V_size)
        if flag_volume.read(voxel_pos) == 1: # 1 indicates static
            continue
        atomic_average_texture(voxel_albedo, voxel_pos, fragment.albedo)
        atomic_average_texture(voxel_normal, voxel_pos, fragment.normal)
        atomic_average_texture(voxel_emission, voxel_pos, fragment.emission)
        flag_volume.write(voxel_pos, 0) # Mark as dynamic

    # Step 2: Voxel Illumination
    for voxel_pos in radiance_volume.indices():
        normal = normalize(voxel_normal.read(voxel_pos))
        albedo = voxel_albedo.read(voxel_pos)
        emission = voxel_emission.read(voxel_pos)
        direct_light = 0.0
        occlusion = 0.0

        for light in lights:
            # Normal Weighted Attenuation
            D_x = dot(vec3(1, 0, 0), light.direction)
            D_y = dot(vec3(0, 1, 0), light.direction)
            D_z = dot(vec3(0, 0, 1), light.direction)
            # Dominant face selection
            D_x = max(D_x, 0.0) if normal.x > 0 else max(-D_x, 0.0)
            D_y = max(D_y, 0.0) if normal.y > 0 else max(-D_y, 0.0)
            D_z = max(D_z, 0.0) if normal.z > 0 else max(-D_z, 0.0)
            W = normal * normal
            V_r = light.intensity * (albedo / math.pi) * (W.x * D_x + W.y * D_y + W.z * D_z)

            # Soft Voxel Shadows
            nu = 0.0
            t = 0.0
            while t < 100.0:
                ray_pos = voxel_pos + light.direction * t
                t += 0.1
                if voxel_exists_at(voxel_albedo, ray_pos):
                    kappa = 1.0
                    nu = nu + (1.0 - nu) * kappa / t
            occlusion = 1.0 - nu
            direct_light += V_r * occlusion

        final_radiance = direct_light + emission
        radiance_volume.write(voxel_pos, final_radiance)

    # Step 3: Anisotropic Voxels
    for level in range(8, 0, -1):
        for voxel_pos in directional_volumes.indices():
            prev_level = level - 1
            directional_value = average_directional_values(directional_volumes, voxel_pos, prev_level)
            directional_volumes.write(voxel_pos, directional_value, level)

    # Step 4: Voxel Cone Tracing (Fragment Shader)
    C_o = camera.position
    C_d = normalize(camera.view_direction)
    theta = camera.specular_aperture
    c = 0.0
    alpha = 0.0
    t = 0.0
    while t < 100.0:
        d = 2.0 * t * math.tan(theta / 2.0)
        V_level = math.log2(max(d, 1e-6) / max(V_size, 1e-6))
        samples = sample_directional_volumes(C_d, V_level, directional_volumes, radiance_volume, V_size)
        c_2 = samples['radiance']
        alpha_2 = samples['occlusion']
        c = alpha * c + (1.0 - alpha) * alpha_2 * c_2
        alpha = alpha + (1.0 - alpha) * alpha_2
        d_prime = beta * d
        t += d_prime
    return c
```

### Parameters
*   $\beta$: Factor modifying the distance $d'$ between cone steps. $\beta = 1$ makes $d'$ equivalent to current diameter $d$. Values $< 1$ produce higher quality but require more samples [S2, unofficial].
*   $V_{size}$: Size of a voxel at the maximum level of detail [S2, unofficial].

### Edge Cases and Pitfalls
*   **Uneven Normals:** Normals within a voxel space may be uneven. The normal-weighted attenuation method mitigates this but requires careful implementation of dominant face selection [S2, unofficial].
*   **Dynamic Updates:** Static voxels must be protected from overwriting. The Flag Volume mechanism prevents overwriting static geometry during dynamic updates [S2, unofficial].
*   **Precision:** Voxel cone tracing can suffer from precision issues at large distances or high LODs. Quadrilinear interpolation helps smooth variation but may introduce blurring [S2, unofficial].
*   **Performance:** Cone tracing is expensive. The number of samples is controlled by $\beta$ and the aperture angle. High-quality settings ($\beta < 1$) significantly reduce performance [S2, unofficial].

## Subtopics

### [Light Transition Function](24000-light-transition-function.md)
The Light Transition Function is a real-time global illumination approximation that models light transport as a discrete Markov chain across a voxel grid. Unlike Monte Carlo path tracing, which requires many samples and cannot be used in real-time, this method uses a deterministic transition matrix approach. It serves as the core light propagation step within [Deferred Voxel Shading](4685-deferred-voxel-shading.md), distinguishing itself by treating the voxel grid as a state machine where the irradiance at time $t$ depends solely on the state at $t-1$.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Strengths:** Handles complex lighting effects like emissive materials and multiple light bounces. Efficient in scenes with many light sources due to deferred shading. Compatible with point, spot, and directional lights without requiring shadow maps [S1, unofficial][S2, unofficial].
*   **Limitations:** Approximate nature leads to blurring and artifacts. Performance degrades with high-quality settings ($\beta < 1$). Dynamic updates require careful management of static and dynamic voxels [S2, unofficial].
*   **When to Use:** Real-time applications requiring global illumination effects, especially with emissive materials and many lights [S2, unofficial].

## Background
Deferred Voxel Shading was presented by Jose Villegas as an expansion upon rudimentary voxel cone tracing by merging it with deferred shading [S1, unofficial]. It was developed to address limitations in forward rendering voxel cone tracing, particularly regarding emissive materials and complex light bounces [S1, unofficial]. The technique is inspired by voxel cone tracing and deferred rendering principles [S2, unofficial]. It is used in real-time global illumination applications where performance is critical but visual quality of indirect lighting is desired [S1, unofficial][S2, unofficial].

## Sources
[S1] Real-Time Global Illumination Using OpenGL And Voxel Cone Tracing, https://doi.org/10.48550/arxiv.2104.00618, fetched 2026-10-26 (unofficial)
[S2] Deferred Voxel Shading for Real Time Global Illumination, https://jose-villegas.github.io/post/deferred_voxel_shading/, fetched 2026-10-27 (unofficial)
