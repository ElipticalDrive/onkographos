# Extinction-based Shading and Illumination

Also called: 3D Summed Area Tables for illumination, Extinction-based shading, SAT-based illumination, Schlegel et al

## Overview
Extinction-based Shading and Illumination is a GPU-accelerated technique that computes global illumination effects—specifically ambient occlusion, color bleeding, and directional soft shadows—by aggregating exponential extinction coefficients using 3D Summed Area Tables (SATs) [S1][S3, unofficial]. Unlike traditional ray-casting shading which estimates occlusion via expensive shadow ray sampling, this method approximates spherical and conical neighborhoods with axis-aligned cuboids to enable constant-time aggregation [S3, unofficial]. It is distinguished from sibling methods like [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) by replacing purely local gradient-based shading with pre-computed, transfer-function-dependent illumination caches, and from [Image Plane Sweep Volume Illumination](10705-image-plane-sweep-volume-illumination.md) by operating in volume space rather than image space [S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scalar volume data $V$, Transfer Function $T$ (mapping $V \rightarrow (\mathbf{c}, \alpha)$), light source positions/directions, and camera parameters [G].
*   **Output:** Shaded color $\mathbf{c}_{shaded}$ and opacity $\alpha$ for each sample along the viewing ray, ready for front-to-back compositing [G].

**Data Structures:**
1.  **Extinction SAT Texture:** A 3D texture storing the summed area table of extinction coefficients $\tau$ [S3, unofficial].
2.  **Color Bleeding SAT Texture:** A 3D texture storing summed vectors $\tau_{C_{RGB}}$, constructed simultaneously with the extinction SAT [S3, unofficial].
3.  **Light Cache Texture:** A ping-pong 3D texture used during SAT generation to store accumulated ambient occlusion and shadow attenuation factors [S3, unofficial].
*   *Note:* These auxiliary textures can be of arbitrary size (within OpenGL limits) and do not need to match the input volume resolution [S3, unofficial].

**Numbered Steps:**

1.  **Precompute Extinction Coefficients:**
    For each voxel in the volume, compute the extinction coefficient $\tau$ based on the current Transfer Function [S3, unofficial]. If the TF changes, this step must be repeated [S3, unofficial].

2.  **Construct 3D Summed Area Tables:**
    Compute the 3D SAT for $\tau$ and the vector SAT for $\tau_{C_{RGB}}$ using a recursive doubling technique [S3, unofficial]. This requires a logarithmic number of passes relative to the texture dimensions [S3, unofficial]. The two SATs can be stored in the same 3D texture by processing four values (one RGB color vector) per operation [S3, unofficial].

3.  **Compute Ambient Occlusion (AO) and Color Bleeding:**
    Approximate the spherical neighborhood $\Omega_A$ around each voxel using a series of concentric cuboid shells $Sh_i$ [S3, unofficial].
    *   **Shell Accumulation:** Query the SAT for each shell to get the aggregate sum of extinction coefficients [S3, unofficial]. Accumulate the AO value iteratively:
        $$ \tau_{Sh_0} = SAT(Sh_0) \cdot r_{Sh_0}^{-2} $$
        $$ \tau_{Sh_{i+1}} = \tau_{Sh_i} + (SAT(Sh_{i+1}) - SAT(Sh_i)) \cdot r_{Sh_{i+1}}^{-2} $$
        where $r_{Sh_i}$ is the radius of the $i$-th shell [S3, unofficial].
    *   **Weighting:** The weighting function for AO is $w_A = r^{-2}$ [S3, unofficial].
    *   **Storage:** Store the final accumulated AO value and the color bleeding vector in the Light Cache texture [S3, unofficial].
    *   *Parameter:* As few as three shells are sufficient for image quality indistinguishable from large neighborhood sampling [S3, unofficial]. More shells are needed if the radius of $\Omega_A$ exceeds 10% of the dataset radius [S3, unofficial].

4.  **Compute Directional Soft Shadows (Static Lights):**
    If the light source is static relative to the volume:
    *   Approximate the attenuation cone $\Psi$ for each voxel and light source using a series of cuboids [S3, unofficial].
    *   Determine the **primary cone axis** as the coordinate axis with the smallest angle to the vector towards the light source [S3, unofficial].
    *   Define two **secondary axes** from the remaining four possibilities to form two axis-aligned planes [S1].
    *   Place cuboids along these two axis-aligned planes with the largest projection size of the cone towards the light [S1].
    *   Query the extinction SAT for these cuboids to compute attenuation factors [S3, unofficial].
    *   Store the attenuation factors in the Light Cache texture [S3, unofficial].
    *   *Weighting:* The weighting function for directional shadows is $w_L = V^{-1}$, where $V$ is the aggregate query size [S3, unofficial].

5.  **Compute Directional Soft Shadows (Dynamic Lights):**
    If the light source moves relative to the volume:
    *   Recompute attenuation factors every frame by querying the extinction SAT for the sampling cone $\Omega_L = \Psi$ defined by the current light position [S3, unofficial].

6.  **Rendering (Ray Casting):**
    For each sample point $\mathbf{p}$ along the viewing ray:
    *   Retrieve the base color $\mathbf{c}$ and opacity $\alpha$ from the Transfer Function [G].
    *   Look up the pre-computed illumination values from the Light Cache texture [S3, unofficial].
    *   Compute the reflected light $E_i$ using the formula:
        $$ E_i = I_{A,L} \cdot e^{-w_{A,L} \sum_{\Omega_{A,L}} \Delta^{\tau_j} \cdot k} \cdot C_{RGB} $$
        where:
        *   $I_{A,L}$ is the ambient or light source intensity [S3, unofficial].
        *   $w_{A,L}$ is the weighting function ($r^{-2}$ for AO, $V^{-1}$ for shadows) [S3, unofficial].
        *   $\sum_{\Omega_{A,L}} \Delta^{\tau_j}$ is the sum of extinction coefficients over the query region (obtained from SAT lookups or Light Cache) [S3, unofficial].
        *   $k$ is a local illumination factor (e.g., Phong shading term based on normal $\mathbf{n}$) [S3, unofficial].
        *   $C_{RGB}$ is the color contribution (for color bleeding) [S3, unofficial].
    *   Modulate the base color $\mathbf{c}$ with $E_i$ to get $\mathbf{c}_{shaded}$ [S3, unofficial].
    *   Composite $\mathbf{c}_{shaded}$ and $\alpha$ using front-to-back alpha compositing [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_sat(volume_data, transfer_function, step_size):
    """Computes 3D Summed Area Tables for extinction and color bleeding."""
    # 1. Compute extinction coefficients: tau = 1 - exp(-sigma * delta_s)
    # sigma = alpha / step_size, so tau = 1 - exp(-alpha)
    extinction_coeffs = []
    for v in volume_data:
        _, alpha = transfer_function(v)
        extinction_coeffs.append(1.0 - math.exp(-alpha))
    
    # 2. Construct 3D SAT using recursive doubling (logarithmic passes)
    sat_extinction = build_3d_prefix_sum(extinction_coeffs)
    
    # 3. Construct SAT for color bleeding (RGB vectors) simultaneously
    # Processes four values per operation to save memory bandwidth
    sat_color = build_3d_prefix_sum_vector(extinction_coeffs)
    
    return sat_extinction, sat_color

def build_3d_prefix_sum(data):
    """Standard 3D prefix sum via recursive doubling."""
    # Implementation performs log2(N) passes along each axis
    # Returns a 3D texture/array where each element stores the sum of the cuboid
    # from (0,0,0) to (x,y,z)
    pass # Standard GPU prefix sum kernel

def build_3d_prefix_sum_vector(data):
    """Constructs SAT for RGB vectors simultaneously with scalar SAT."""
    # Processes four values per operation with OpenGL textures
    pass # Standard GPU prefix sum kernel for vec4

def query_sat_cuboid(sat, cuboid):
    """Standard 3D SAT lookup: returns sum of elements inside an arbitrary cuboid
    using at most eight table lookups."""
    # O(1) time, 8 texture fetches
    pass # Standard inclusion-exclusion on prefix sums

def get_shell(index, base_radius, growth_rate):
    """Returns a Cuboid object representing the i-th concentric shell."""
    radius = base_radius * (growth_rate ** index)
    return Cuboid(min=(-radius, -radius, -radius), max=(radius, radius, radius))

def get_primary_axis(light_direction):
    """Returns the coordinate axis (x, y, or z) with the smallest angle to the light vector."""
    axes = [(1,0,0), (0,1,0), (0,0,1)]
    return min(axes, key=lambda a: math.acos(max(0, min(1, abs(sum(a[i]*light_direction[i] for i in range(3)))))))

def get_secondary_axes(primary_axis):
    """Returns the two remaining coordinate axes."""
    all_axes = [(1,0,0), (0,1,0), (0,0,1)]
    return [a for a in all_axes if a != primary_axis]

def approximate_cone_with_cuboids(voxel_pos, light_dir, primary_axis, secondary_axes):
    """Approximates the attenuation cone using cuboids along two axis-aligned planes."""
    # Projects cone onto planes defined by secondary axes
    # Returns list of Cuboid objects
    pass # Standard geometric projection logic

def compute_ambient_occlusion(sat_extinction, light_cache, num_shells=3, base_radius=1.0, growth_rate=1.5):
    """Computes AO by querying SAT with cuboid shells."""
    tau_accum = 0.0
    for i in range(num_shells):
        shell = get_shell(i, base_radius, growth_rate)
        radius = shell.radius
        weight = 1.0 / (radius * radius)
        
        sum_i = query_sat_cuboid(sat_extinction, shell)
        sum_prev = query_sat_cuboid(sat_extinction, get_shell(i-1, base_radius, growth_rate)) if i > 0 else 0.0
        
        tau_accum = tau_accum + (sum_i - sum_prev) * weight
        
        # Store accumulated AO value in light cache for all voxels in shell
        for v in shell.voxels:
            light_cache[v] = tau_accum

def compute_directional_shadows(sat_extinction, light_cache, light_source, is_static):
    """Computes directional soft shadows by approximating cones with cuboids."""
    if is_static:
        # Compute once and store in light cache
        for v in volume_voxels:
            primary_axis = get_primary_axis(light_source.direction)
            secondary_axes = get_secondary_axes(primary_axis)
            cuboids = approximate_cone_with_cuboids(v, light_source.direction, primary_axis, secondary_axes)
            
            total_extinction = 0.0
            for cuboid in cuboids:
                total_extinction += query_sat_cuboid(sat_extinction, cuboid)
            
            # Weight w_L = V^{-1} (inverse of aggregate query size)
            light_cache[v] = total_extinction * (1.0 / cuboid.volume)
    else:
        # Recompute every frame for dynamic lights
        compute_directional_shadows(sat_extinction, light_cache, light_source, is_static=True)

def render_ray_casting(volume_data, transfer_function, light_cache, light_sources, camera):
    """Main rendering loop."""
    for pixel in camera.rays():
        color = [0.0, 0.0, 0.0]
        alpha = 0.0
        
        for sample in pixel.samples:
            # 1. Get base color and opacity from TF
            v = sample_volume(volume_data, sample.point)
            c_base, alpha_sample = transfer_function(v)
            
            # 2. Get illumination from light cache
            illumination = light_cache[sample.point]
            
            # 3. Compute local shading factor k (e.g., Phong)
            normal = compute_gradient_normal(volume_data, sample.point)
            k = phong_shading(normal, light_sources, sample.point, camera.eye)
            
            # 4. Apply illumination: c_shaded = c_base * illumination * k
            c_shaded = [c * illumination * k for c in c_base]
            
            # 5. Front-to-back compositing
            alpha_new = alpha + alpha_sample * (1.0 - alpha)
            color = [c + c_s * alpha_sample * (1.0 - alpha) for c, c_s in zip(color, c_shaded)]
            alpha = alpha_new
            
        yield color

def sample_volume(volume_data, point):
    """Trilinear interpolation or nearest neighbor lookup."""
    pass # Standard volume sampling

def compute_gradient_normal(volume_data, point):
    """Estimates normal via central finite differences."""
    # n = normalize((V(p+dx)-V(p-dx), V(p+dy)-V(p-dy), V(p+dz)-V(p-dz)))
    pass # Standard gradient estimation

def phong_shading(normal, light_sources, point, eye):
    """Standard Phong illumination model."""
    # L = k_a + k_d * max(0, n.l) + k_s * max(0, r.v)^n
    pass # Standard lighting model
```

**Parameters:**
*   **Number of shells:** 3 is sufficient for most cases; increase if AO radius > 10% of dataset radius [S3, unofficial].
*   **Cone sampling:** User-defined sampling frequency and growth rate on the primary axis [S3, unofficial].
*   **SAT Resolution:** Can be lower than volume resolution (e.g., 192^3 for 256^3 volume) [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **TF Changes:** The SAT and Light Cache must be recomputed whenever the Transfer Function changes, as extinction coefficients are TF-dependent [S3, unofficial].
*   **Light Sources:** Rendering time increases linearly with the number of light sources, as extinction must be estimated for each [S1].
*   **Precision:** SAT queries are axis-aligned; non-axis-aligned cones are approximated by cuboids, which may introduce slight inaccuracies in shadow boundaries [S1].
*   **Strengths:** Interactive frame rates for global illumination effects; efficient constant-time aggregation; decouples illumination computation from ray casting [S1][S3, unofficial].
*   **Limitations:** Requires additional memory for SATs; TF changes invalidate caches; approximation errors from cuboid cone modeling; performance degrades with many light sources [S1][S3, unofficial].

## Operating characteristics
*   **Time Complexity:** SAT construction is $O(N \log N)$ where $N$ is the number of voxels in the SAT texture [S3, unofficial]. Rendering is $O(1)$ per sample for AO/static shadows (texture lookup) and $O(K)$ for dynamic shadows ($K$ cuboid queries) [S3, unofficial].
*   **Memory Complexity:** Requires two auxiliary 3D textures (SAT and Light Cache) [S3, unofficial]. Memory usage depends on SAT resolution, which can be lower than volume resolution [S1].
*   **Performance:**
    *   Head (128x256x256, SAT 192^3, 15 shells): 111fps (AO only), 143fps (dynamic illumination) [S3, unofficial].
    *   Engine (256x256x128, SAT 64^3, 50 cone samples): 57fps (AO only), 130fps (dynamic illumination) [S3, unofficial].
    *   Cornell box (256^3, SAT 256^3, 5 shells, 60 cone samples, static light): 133fps (AO only), 161fps (static illumination) [S3, unofficial].
    *   Pelvis (512x512x461, SAT 64^3, 5 shells, 50 cone samples, dynamic light): 15fps (AO only), 26fps (dynamic illumination) [S3, unofficial].
*   **Strengths:** Interactive frame rates for global illumination effects; efficient constant-time aggregation; decouples illumination computation from ray casting [S1][S3, unofficial].
*   **Limitations:** Requires additional memory for SATs; TF changes invalidate caches; approximation errors from cuboid cone modeling; performance degrades with many light sources [S1][S3, unofficial].

## Background
Extinction-based Shading and Illumination was introduced by Schlegel et al. in 2011 [S1][S3, unofficial]. It builds upon earlier work on SAT-based volume rendering, such as Diaz et al. [4], but distinguishes itself by using extinction coefficients (rather than opacity) and approximating neighborhoods with cuboid shells (rather than octants) to allow distance-based weighting [S3, unofficial]. The method enables interactive integration of local and global illumination properties in GPU volume ray-casting [S1].

## Sources
[S1] Interactive Volume Rendering with Volumetric Illumination, https://doi.org/10.2312/conf/eg2012/stars/053-074, fetched 2026-10-26
[S2] Enhanced perception in volume visualization, https://doi.org/10.5821/dissertation-2117-94929, fetched 2026-10-26 (unofficial)
[S3] PDF Extinction-based Shading and Illumination in GPU Volume Ray-Casting - UZH, https://www.ifi.uzh.ch/dam/jcr:ffffffff-9e7f-2af5-ffff-ffffcf9259bb/FastShadows.pdf, fetched 2026-10-30 (unofficial)
