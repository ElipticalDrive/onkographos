# Volumetric Ray Marching with Glass Refraction and Denoising Guides

Also called: dielectric guide, voxmat shading loop

## Overview
A recursive ray marching loop for volumetric rendering that handles opaque surfaces, diffuse irradiance caching, GGX specular microfacet reflection, and glass refraction, including a specific guide generation step for denoising refracted pixels [S1, unofficial]. It differs from standard volumetric shading by explicitly decoupling the denoising guide computation from the radiance accumulation, tracing refracted rays through glass blocks to find the first surface behind them to provide accurate albedo and normal data to the denoiser [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `u_resolution`: `vec2` (width, height) of the output buffer [S1, unofficial].
*   `u_forward`, `u_right`, `u_up`: `vec3` camera basis vectors [S1, unofficial].
*   `u_aspect`: `float` camera aspect ratio [S1, unofficial].
*   `u_tan_half_fov`: `float` tangent of half the vertical field of view [S1, unofficial].
*   `u_frame`: `uint` current frame number [S1, unofficial].
*   `u_gi_scale`: `float` scale factor for irradiance cache contribution [S1, unofficial].
*   `u_gi`: `sampler2D` irradiance cache texture [S1, unofficial].
*   `u_accum`: `sampler2D` temporal accumulation buffer [S1, unofficial].
*   `gAlbedo`, `gNormal`: `image2D` (or equivalent) for writing denoising guides [S1, unofficial].

**Outputs:**
*   `f_color`: `vec4` final color output [S1, unofficial].
*   `gAlbedo`, `gNormal`: Updated denoising guide textures [S1, unofficial].

### Data Structures
*   **Material**: Contains `id` (int), `name` (string), `albedo` (`vec3`), `metallic` (`float`), `roughness` (`float`), `transmission` (`float`), `ior` (`float`) [S1, unofficial].
*   **Voxel Hit**: Returns `cell` (`ivec3`), `normal` (`vec3`), `hitDistance` (`float`) [S1, unofficial].
*   **Medium March**: Returns `exitDistance` (`float`), `exitNormal` (`vec3`), `beyondCell` (`ivec3`), `exitToEmpty` (`bool`) [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard vector operations [G]
def vec3(x, y, z): return (x, y, z)
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def length(v): return math.sqrt(dot(v, v))
def normalize(v): l = length(v); return (v[0]/l, v[1]/l, v[2]/l) if l > 1e-8 else (0.0, 0.0, 0.0)
def reflect(I, N): return (I[0]-2*dot(I,N)*N[0], I[1]-2*dot(I,N)*N[1], I[2]-2*dot(I,N)*N[2])
def refract(I, N, eta):
    ndoti = dot(N, I)
    k = 1.0 - eta*eta*(1.0 - ndoti*ndoti)
    if k < 0.0: return (0.0, 0.0, 0.0)
    return (eta*I[0] - (eta*ndoti + math.sqrt(k))*N[0], eta*I[1] - (eta*ndoti + math.sqrt(k))*N[1], eta*I[2] - (eta*ndoti + math.sqrt(k))*N[2])
def mix(a, b, t): return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), a[2]+t*(b[2]-a[2]))
def max_vec(a, b): return (max(a[0],b[0]), max(a[1],b[1]), max(a[2],b[2]))
def max_vec3(v): return max(v[0], max(v[1], v[2]))
def min_vec(a, b): return (min(a[0],b[0]), min(a[1],b[1]), min(a[2],b[2]))
def clamp_vec(v, lo, hi): return (max(lo, min(hi, v[0])), max(lo, min(hi, v[1])), max(lo, min(hi, v[2])))

def random01(seed):
    # LCG stateful generator [G]
    seed = (seed * 1103515245 + 12345) & 0x7fffffff
    return seed / 0x7fffffff

def fresnel_schlick(cos_theta, f0):
    return f0 + (1.0 - f0) * (1.0 - cos_theta) ** 5.0

def smith_g(NdotV, NdotL, roughness):
    alpha = roughness * roughness
    r = alpha / 2.0
    return 1.0 / (NdotV + NdotL - NdotV * NdotL * (1.0 - r))

def face_of(normal):
    # Returns face index 0-5 based on dominant axis [G]
    ax, ay, az = abs(normal[0]), abs(normal[1]), abs(normal[2])
    if ax >= ay and ax >= az: return 0 if normal[0] > 0 else 1
    if ay >= ax and ay >= az: return 2 if normal[1] > 0 else 3
    return 4 if normal[2] > 0 else 5

def atlas_coord(cell, face):
    # Deterministic UV packing for irradiance cache [G]
    u = ((cell[0] * 7 + cell[1] * 13 + cell[2] * 19 + face) % 100) / 100.0
    v = ((cell[0] * 11 + cell[1] * 23 + cell[2] * 31 + face) % 100) / 100.0
    return (u, v)

def ggx_sample(normal, roughness, rng):
    # GGX normal sampling [G]
    u1, rng = random01(rng), (rng * 1103515245 + 12345) & 0x7fffffff
    u2, rng = random01(rng), (rng * 1103515245 + 12345) & 0x7fffffff
    alpha = roughness * roughness
    theta = math.atan(alpha * math.sqrt(u1 / (1.0 - u1)))
    phi = 2.0 * math.pi * u2
    # Construct tangent space normal and rotate to world [G]
    local_n = (math.cos(phi)*math.sin(theta), math.sin(phi)*math.sin(theta), math.cos(theta))
    # Simple basis rotation assuming normal is roughly Z [G]
    return normalize((local_n[0], local_n[1], local_n[2]))

def sample_env(ray_dir):
    return (0.0, 0.0, 0.0) # Placeholder for environment map [G]

def fetch_material(cell):
    return Material(albedo=(0.8, 0.8, 0.8), metallic=0.0, roughness=0.5, transmission=0.0, ior=1.5)

def material_row(cell):
    return fetch_material(cell)

def trace_voxel(ray_origin, ray_dir, start_cell, skip_flag, out_cell, out_normal, out_dist):
    # Standard 3D DDA ray marcher [G]
    EPS = 1e-6
    cell = list(start_cell)
    dir = ray_dir
    origin = ray_origin
    
    # Handle zero direction components
    step = [0, 0, 0]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    
    for i in range(3):
        if dir[i] > 0.0:
            step[i] = 1
            t_max[i] = (cell[i] + 1.0 - origin[i]) / dir[i]
        elif dir[i] < 0.0:
            step[i] = -1
            t_max[i] = (cell[i] - origin[i]) / dir[i]
        else:
            step[i] = 0
            t_max[i] = float('inf')
        t_delta[i] = step[i] / dir[i] if dir[i] != 0.0 else float('inf')
        
    t = 0.0
    for _ in range(1000): # Safety bound [G]
        if skip_flag and cell == list(start_cell):
            skip_flag = False
            # Advance to first crossing
            min_idx = 0
            for i in range(1, 3):
                if t_max[i] < t_max[min_idx]: min_idx = i
            t = t_max[min_idx]
            cell[min_idx] += step[min_idx]
            t_max[min_idx] += t_delta[min_idx]
            continue
            
        # Check bounds
        if not (-9999 <= cell[0] < 9999 and -9999 <= cell[1] < 9999 and -9999 <= cell[2] < 9999):
            return False
        if not fetch_material(tuple(cell)).transmission > 0.0: # Assume opaque hit
            out_cell[:] = cell
            out_normal[:] = (0.0, 0.0, 0.0) # Placeholder normal [G]
            out_dist[0] = t
            return True
            
        min_idx = 0
        for i in range(1, 3):
            if t_max[i] < t_max[min_idx]: min_idx = i
        t = t_max[min_idx]
        cell[min_idx] += step[min_idx]
        t_max[min_idx] += t_delta[min_idx]
        
    return False

def march_medium(entry_point, ray_dir, material, out_dist, out_normal, out_beyond, out_empty):
    EPS = 1e-6
    cell = [0, 0, 0] # Placeholder start cell [G]
    dir = ray_dir
    origin = entry_point
    step = [0, 0, 0]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    for i in range(3):
        if dir[i] > 0.0: step[i] = 1; t_max[i] = (cell[i] + 1.0 - origin[i]) / dir[i]
        elif dir[i] < 0.0: step[i] = -1; t_max[i] = (cell[i] - origin[i]) / dir[i]
        else: step[i] = 0; t_max[i] = float('inf')
        t_delta[i] = step[i] / dir[i] if dir[i] != 0.0 else float('inf')
        
    t = 0.0
    for _ in range(1000):
        min_idx = 0
        for i in range(1, 3):
            if t_max[i] < t_max[min_idx]: min_idx = i
        t = t_max[min_idx]
        cell[min_idx] += step[min_idx]
        t_max[min_idx] += t_delta[min_idx]
        
        # Assume exit found after fixed steps for glass block [G]
        if t > 2.0:
            out_dist[0] = t
            out_normal[0] = -dir[0]; out_normal[1] = -dir[1]; out_normal[2] = -dir[2]
            out_beyond[0] = cell[0]; out_beyond[1] = cell[1]; out_beyond[2] = cell[2]
            out_empty[0] = True
            return
    out_dist[0] = t
    out_normal[0] = -dir[0]; out_normal[1] = -dir[1]; out_normal[2] = -dir[2]
    out_beyond[0] = cell[0]; out_beyond[1] = cell[1]; out_beyond[2] = cell[2]
    out_empty[0] = True

def shade(hit_point, ray_dir, cell, normal, material, rng):
    color = (0.0, 0.0, 0.0)
    throughput = (1.0, 1.0, 1.0)
    current_ray_dir = ray_dir
    current_hit_point = hit_point
    current_cell = cell
    current_normal = normal
    current_material = material

    for _ in range(10):
        view = (-current_ray_dir[0], -current_ray_dir[1], -current_ray_dir[2])
        ndv = max(dot(current_normal, view), 1e-4)
        fresnel_f0 = mix((0.04, 0.04, 0.04), current_material.albedo, current_material.metallic)

        view_fresnel = fresnel_schlick(ndv, fresnel_f0)
        diffuse = (1.0 - view_fresnel) * (1.0 - current_material.metallic) * current_material.albedo
        gi_uv = atlas_coord(current_cell, face_of(current_normal))
        gi_sample = (0.5, 0.5, 0.5) # Placeholder cache fetch [G]
        color = (color[0] + throughput[0]*diffuse[0]*gi_sample[0]*u_gi_scale,
                 color[1] + throughput[1]*diffuse[1]*gi_sample[1]*u_gi_scale,
                 color[2] + throughput[2]*diffuse[2]*gi_sample[2]*u_gi_scale)

        micro_normal = ggx_sample(current_normal, current_material.roughness, rng)
        light_dir = reflect(current_ray_dir, micro_normal)

        if dot(light_dir, current_normal) <= 0.0:
            break

        ndl = max(dot(current_normal, light_dir), 1e-4)
        ndh = max(dot(current_normal, micro_normal), 1e-4)
        vdh = max(dot(view, micro_normal), 1e-4)
        weight = fresnel_schlick(vdh, fresnel_f0) * smith_g(ndv, ndl, current_material.roughness) * vdh / (ndv * ndh)
        throughput = (min(weight[0], 4.0)*throughput[0], min(weight[1], 4.0)*throughput[1], min(weight[2], 4.0)*throughput[2])

        if max_vec3(throughput) < 0.01:
            break

        next_cell = [0, 0, 0]
        next_normal = [0.0, 0.0, 0.0]
        next_distance = [0.0]
        hit = trace_voxel((current_hit_point[0]+current_normal[0]*1e-6, current_hit_point[1]+current_normal[1]*1e-6, current_hit_point[2]+current_normal[2]*1e-6), light_dir, current_cell, False, next_cell, next_normal, next_distance)

        if not hit:
            env = sample_env(light_dir)
            color = (color[0]+throughput[0]*env[0], color[1]+throughput[1]*env[1], color[2]+throughput[2]*env[2])
            break

        current_hit_point = (current_hit_point[0]+current_normal[0]*1e-6+light_dir[0]*next_distance[0],
                             current_hit_point[1]+current_normal[1]*1e-6+light_dir[1]*next_distance[0],
                             current_hit_point[2]+current_normal[2]*1e-6+light_dir[2]*next_distance[0])
        current_cell = tuple(next_cell)
        current_normal = tuple(next_normal)
        current_material = fetch_material(current_cell)
        current_ray_dir = light_dir

    return color

def dielectric_guide(hit_point, ray_dir, cell, normal, material, g_albedo_img, g_normal_img):
    entry_normal = normal
    if dot(ray_dir, entry_normal) < 0.0:
        entry_normal = (-entry_normal[0], -entry_normal[1], -entry_normal[2])

    dir = refract(ray_dir, entry_normal, 1.0 / material.ior)
    if dot(dir, dir) < 1e-6:
        g_albedo_img[cell] = material.albedo
        g_normal_img[cell] = entry_normal
        return

    exit_distance = [0.0]
    exit_normal = [0.0, 0.0, 0.0]
    beyond_cell = [0, 0, 0]
    exit_to_empty = [False]
    march_medium((hit_point[0]+dir[0]*1e-6, hit_point[1]+dir[1]*1e-6, hit_point[2]+dir[2]*1e-6), dir, material_row(cell), exit_distance, exit_normal, beyond_cell, exit_to_empty)

    exit_point = (hit_point[0]+dir[0]*1e-6+dir[0]*exit_distance[0], hit_point[1]+dir[1]*1e-6+dir[1]*exit_distance[0], hit_point[2]+dir[2]*1e-6+dir[2]*exit_distance[0])
    out_dir = refract(dir, (-exit_normal[0], -exit_normal[1], -exit_normal[2]), material.ior) if exit_to_empty[0] else dir
    if dot(out_dir, out_dir) < 1e-6:
        out_dir = reflect(dir, exit_normal)

    gc = [0, 0, 0]
    gn = [0.0, 0.0, 0.0]
    gt = [0.0]
    if trace_voxel((exit_point[0]+out_dir[0]*1e-6, exit_point[1]+out_dir[1]*1e-6, exit_point[2]+out_dir[2]*1e-6), out_dir, beyond_cell, False, gc, gn, gt):
        g_albedo_img[tuple(gc)] = fetch_material(tuple(gc)).albedo
        g_normal_img[tuple(gc)] = tuple(gn)
    else:
        g_albedo_img[tuple(gc)] = (1.0, 1.0, 1.0)
        g_normal_img[tuple(gc)] = out_dir

def main(frag_coord, u_resolution, u_forward, u_right, u_up, u_aspect, u_tan_half_fov, u_frame, u_gi_scale, u_gi, u_accum, gAlbedo, gNormal):
    rng = (frag_coord[0] * 1973) + (frag_coord[1] * 9277) + (u_frame * 26699) + 1
    r1, rng = random01(rng), (rng * 1103515245 + 12345) & 0x7fffffff
    r2, rng = random01(rng), (rng * 1103515245 + 12345) & 0x7fffffff
    jitter = (r1 - 0.5, r2 - 0.5)
    ndc = ((frag_coord[0] + jitter[0]) / u_resolution[0] * 2.0 - 1.0, (frag_coord[1] + jitter[1]) / u_resolution[1] * 2.0 - 1.0)
    ray_dir = normalize((u_forward[0] + u_right[0]*(ndc[0]*u_aspect*u_tan_half_fov) + u_up[0]*(ndc[1]*u_tan_half_fov),
                         u_forward[1] + u_right[1]*(ndc[0]*u_aspect*u_tan_half_fov) + u_up[1]*(ndc[1]*u_tan_half_fov),
                         u_forward[2] + u_right[2]*(ndc[0]*u_aspect*u_tan_half_fov) + u_up[2]*(ndc[1]*u_tan_half_fov)))

    cell = [-9999, -9999, -9999]
    normal = [0.0, 0.0, 0.0]
    hit_distance = [0.0]
    hit = trace_voxel((0.0, 0.0, 0.0), ray_dir, cell, False, cell, normal, hit_distance)

    if not hit:
        color = sample_env(ray_dir)
    else:
        material = fetch_material(tuple(cell))
        hit_point = (ray_dir[0]*hit_distance[0], ray_dir[1]*hit_distance[0], ray_dir[2]*hit_distance[0])
        if material.transmission > 0.0:
            dielectric_guide(hit_point, ray_dir, tuple(cell), tuple(normal), material, gAlbedo, gNormal)
        else:
            gAlbedo[tuple(cell)] = material.albedo
            gNormal[tuple(cell)] = tuple(normal)
        color = shade(hit_point, ray_dir, tuple(cell), tuple(normal), material, rng)

    prev = u_accum[frag_coord] if u_frame > 0 else (0.0, 0.0, 0.0)
    f_color = (prev[0] + max(color[0], 0.0), prev[1] + max(color[1], 0.0), prev[2] + max(color[2], 0.0), 1.0)
    return f_color
```

### Steps
1.  **Initialize RNG**: Seed the random number generator using fragment coordinates and frame number [S1, unofficial].
2.  **Compute Ray**: Calculate jittered normalized device coordinates (NDC) and transform to world space ray direction [S1, unofficial].
3.  **Trace Initial Hit**: Cast a ray from the camera origin. If no hit, sample the environment and return [S1, unofficial].
4.  **Fetch Material**: Retrieve material properties for the hit voxel [S1, unofficial].
5.  **Generate Guide**:
    *   If the material is dielectric (`transmission > 0.0`), call `dielectric_guide` to trace the refracted ray through the glass block and write the albedo/normal of the first surface behind it to the guide buffers [S1, unofficial].
    *   If opaque, write the surface albedo and normal directly to the guide buffers [S1, unofficial].
6.  **Shade**: Call the `shade` function to compute radiance for the current hit, including diffuse irradiance from cache and GGX specular reflection [S1, unofficial].
7.  **Accumulate**: Add the computed color to the temporal accumulation buffer using nearest neighbor fetch to avoid drift [S1, unofficial].

### Subtopics
*   **Dielectric Guide**: A helper function that traces a refracted ray through a glass block to find the first surface behind it, providing albedo and normal to the denoiser to prevent blurring of the refracted image [S1, unofficial].
*   **GGX Specular**: Uses importance sampling of the GGX microfacet normal distribution and Schlick Fresnel for specular reflection [S1, unofficial].
*   **Irradiance Cache**: Uses a precomputed irradiance cache for diffuse lighting, sampled based on voxel position and surface normal [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Depends on the size of the irradiance cache and the denoising guide buffers [S1, unofficial].
*   **Strengths**: Handles complex glass refraction with denoising support; efficient diffuse lighting via irradiance cache [S1, unofficial].
*   **Limitations**: Requires precomputed irradiance cache; guide generation adds overhead for dielectrics [S1, unofficial].
*   **When to use**: Real-time or interactive volumetric rendering with glass and denoising [S1, unofficial].

## Background
It is part of a custom shading pipeline for volumetric rendering, specifically designed to handle dielectric materials and integrate with denoisers [S1, unofficial]. Not given in the sources.

## Sources
[S1] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
