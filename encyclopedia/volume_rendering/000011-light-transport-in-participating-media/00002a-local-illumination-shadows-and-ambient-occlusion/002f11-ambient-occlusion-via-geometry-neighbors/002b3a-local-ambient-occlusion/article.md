# Local Ambient Occlusion
## Overview
Local Ambient Occlusion (LAO) is a family of local illumination techniques that compute shadowing and occlusion factors within a defined neighborhood around each sample point, replacing the constant ambient term in the volume rendering equation [S1, unofficial][S3][S4, unofficial]. By restricting occlusion queries to the immediate vicinity, these methods prevent regions from being fully shadowed by distant dense objects while avoiding the computational cost of global illumination, standing apart from sibling methods by integrating opacity over local distributions, sampling directional rays, or separating occlusion per feature layer [S1, unofficial][S3][S4, unofficial].
## Shared principles
The family shares the core mechanism of approximating ambient occlusion by evaluating the immediate vicinity of a sample point $\mathbf{x}$, rather than tracing rays to infinity or the entire volume boundary [S1, unofficial][S3][S4, unofficial].

1.  **Local Neighborhood Definition:** A local region $\Omega$ is defined around the sample point $\mathbf{x}$, typically using a spherical radius $R_\Omega$ or a cubic window of size $n \times n \times n$ [S3][S4, unofficial].
2.  **Occlusion Estimation:** The method estimates the amount of light blocked by surrounding geometry or tissue density [S1, S4, unofficial]. This is achieved either by assuming a probability distribution of voxel values within $\Omega$ and integrating the Transfer Function (TF) against it, or by casting $K$ rays into the neighborhood and accumulating opacity/translucency along them using front-to-back compositing [S3][S4, unofficial].
3.  **View Independence & Integration:** The computed occlusion factor $AO(x)$ or $A(x)$ is generally view-independent and modulates the final color by replacing or mixing with the ambient/diffuse lighting term [S1, unofficial][S3][S4, unofficial].
## Subtopics

### [Local Ambient Occlusion for Volume Rendering](4300-local-ambient-occlusion-for-volume-rendering.md)
Computes shadowing by structures in the immediate vicinity of each voxel, avoiding the computational cost of global illumination while preventing regions from being fully shadowed by distant dense objects (e.g., a skull occluding a tumor). It replaces the standard ambient term in the volume rendering equation with a local approximation that considers voxels in a neighborhood around each voxel. Unlike sibling methods that may rely on ray casting or pure geometry, this variant specifically assumes CT values in the local vicinity follow a normal distribution to estimate the probability of occlusion, allowing for high-speed rendering via piecewise linear Transfer Function (TF) integration. It provides better spatial and depth cues than local illumination alone.

**Inputs and Outputs**
*   **Input:** Volume data $V$ (scalar grid, e.g., CT values), Transfer Function $TF$ (defined as $k$ connected line segments), local neighborhood window size $n \times n \times n$, and ambient bias $I_{bias}$.
*   **Output:** An occlusion intensity map $I(x)$ or per-sample occlusion factor $AO(x)$ for each voxel $x$, which modulates the final rendered color.

**Data Structures**
1.  **Volume Data:** 3D grid of scalar values.
2.  **Local Statistics Map:** For each voxel $x$, store the mean $\mu_x$ and standard deviation $\sigma_x$ of the CT values in the local vicinity.
    *   *Layout:* Two 3D arrays of floats, same dimensions as $V$ [G].
    *   *Computation:* Calculated in constant time per voxel using integral images or box filters for the mean and squared mean.
3.  **Transfer Function:** Defined as $k$ piecewise linear segments.
    *   *Layout:* Array of $k$ structs, each containing coefficients $(a_i, b_i)$ and bounds $(n_i, n_{i+1})$.
    *   *Formula:* $TF(x) = a_i x + b_i$ for $n_i \le x < n_{i+1}$.
4.  **Lookup Table (LUT):** Precomputed values for the cumulative standard normal distribution $N(x)$ for $O(1)$ access.

**Numbered Steps**
1.  **Preprocessing: Compute Local Statistics**
    For each voxel $x$ at coordinates $(s, t, u)$:
    *   Define a cubic window of size $n \times n \times n$ centered at $x$.
    *   Calculate the average CT value $\mu_x$ and the average squared CT value $SqAvg_x$ within this window.
    *   Compute the standard deviation $\sigma_x = \sqrt{SqAvg_x - \mu_x^2}$.
    *   Store $\mu_x$ and $\sigma_x$ in the statistics map.
2.  **Rendering: Compute Ambient Occlusion Factor**
    For each sample point $x$ during volume rendering:
    *   Retrieve $\mu_x$ and $\sigma_x$ from the statistics map.
    *   Assume the CT values in the vicinity follow a normal distribution $\rho(x) = N(\mu_x, \sigma_x^2)$.
    *   Calculate the occlusion factor $AO(x)$ by integrating the TF opacity $\alpha(x)$ against the probability density $\rho(x)$:
        $$ AO(x) = \int_{-\infty}^{\infty} \alpha(x) \rho(x) dx $$
    *   Since $\alpha(x)$ is piecewise linear, decompose the integral into $k$ segments:
        $$ AO(x) = \sum_{i=1}^{k} Seg_i $$
    *   For each segment $i$ with coefficients $(a_i, b_i)$ and bounds $(n_i, n_{i+1})$:
        *   Transform the segment coefficients and bounds to the standard normal space $N(0,1)$ using the normalized variable $z = \frac{x - \mu_x}{\sigma_x}$:
            $$ a'_i = \sigma_x a_i $$
            $$ b'_i = b_i + a_i \mu_x $$
            $$ n'_i = \frac{n_i - \mu_x}{\sigma_x} $$
            $$ n'_{i+1} = \frac{n_{i+1} - \mu_x}{\sigma_x} $$
        *   Calculate the contribution $Seg_i$ using the precomputed cumulative normal distribution $N(\cdot)$:
            $$ Seg_i = \frac{a'_i}{\sqrt{2\pi}} \left( e^{-n_i'^2/2} - e^{-n_{i+1}'^2/2} \right) + b'_i \left( N(n'_{i+1}) - N(n'_i) \right) $$
            *(Note: The source paper contains a typographical error in Eq. 7 writing $2\pi$ instead of $\sqrt{2\pi}$ in the denominator; the corrected formula above is used for implementation).*
    *   The resulting $AO(x)$ is a value where closer to 1.0 means darker (more occlusion).
3.  **Final Shading**
    *   The occlusion factor modulates the lighting. In the basic model, it replaces the ambient term. In the emissive model, it combines with light emission.
    *   If using the ray-casting variant (LAO family general approach), the intensity $I(x)$ is computed as:
        $$ I(x) = I_{bias} + \frac{1}{K} \sum_{k=1}^{K} w_k I_k(x) $$
        where $I_k(x)$ is the incident light from ray $k$, computed via front-to-back compositing.
    *   For the specific "Local Vicinity Statistics" method, the $AO(x)$ calculated in Step 2 is used directly as the occlusion multiplier for the diffuse/ambient component.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def N(x):
    """Cumulative standard normal distribution using the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def compute_local_stats(volume, window_size):
    """
    Preprocess volume to compute mean and std dev for each voxel's neighborhood.
    Uses a 3D integral image for O(1) sum queries.
    """
    height, width, depth = volume.shape
    half_w = window_size // 2
    
    # Initialize integral images with padding
    int_img = [[[0.0 for _ in range(depth + 1)] for _ in range(width + 1)] for _ in range(height + 1)]
    int_sq_img = [[[0.0 for _ in range(depth + 1)] for _ in range(width + 1)] for _ in range(height + 1)]
    
    # Build integral images
    for x in range(height):
        for y in range(width):
            for z in range(depth):
                val = volume[x][y][z]
                int_img[x+1][y+1][z+1] = val + int_img[x][y+1][z+1] + int_img[x+1][y][z+1] + int_img[x+1][y+1][z] - int_img[x][y][z+1] - int_img[x][y+1][z] - int_img[x+1][y][z] + int_img[x][y][z]
                int_sq_img[x+1][y+1][z+1] = val*val + int_sq_img[x][y+1][z+1] + int_sq_img[x+1][y][z+1] + int_sq_img[x+1][y+1][z] - int_sq_img[x][y][z+1] - int_sq_img[x][y+1][z] - int_sq_img[x+1][y][z] + int_sq_img[x][y][z]

    mean_map = [[[0.0 for _ in range(depth)] for _ in range(width)] for _ in range(height)]
    std_map = [[[0.0 for _ in range(depth)] for _ in range(width)] for _ in range(height)]
    
    # Query windows
    for x in range(height):
        for y in range(width):
            for z in range(depth):
                x1, x2 = max(0, x - half_w), min(height, x + half_w + 1)
                y1, y2 = max(0, y - half_w), min(width, y + half_w + 1)
                z1, z2 = max(0, z - half_w), min(depth, z + half_w + 1)
                
                count = (x2 - x1) * (y2 - y1) * (z2 - z1)
                
                # 3D integral image query
                sum_val = (int_img[x2][y2][z2] - int_img[x1][y2][z2] - int_img[x2][y1][z2] - int_img[x2][y2][z1] + int_img[x1][y1][z2] + int_img[x1][y2][z1] + int_img[x2][y1][z1] - int_img[x1][y1][z1])
                sum_sq = (int_sq_img[x2][y2][z2] - int_sq_img[x1][y2][z2] - int_sq_img[x2][y1][z2] - int_sq_img[x2][y2][z1] + int_sq_img[x1][y1][z2] + int_sq_img[x1][y2][z1] + int_sq_img[x2][y1][z1] - int_sq_img[x1][y1][z1])
                
                mu = sum_val / count
                sigma = math.sqrt((sum_sq / count) - mu**2)
                mean_map[x][y][z] = mu
                std_map[x][y][z] = sigma
    return mean_map, std_map

def compute_ao_factor(mu, sigma, tf_segments):
    """
    Compute Ambient Occlusion factor for a voxel given local statistics and TF.
    """
    ao = 0.0
    for seg in tf_segments:
        a_i, b_i = seg['a'], seg['b']
        n_i, n_next = seg['n_start'], seg['n_end']
        
        if sigma == 0.0:
            # Delta function case: distribution is a point mass at mu
            if n_i <= mu < n_next:
                ao += a_i * mu + b_i
            continue
            
        a_prime = sigma * a_i
        b_prime = b_i + a_i * mu
        n_prime_i = (n_i - mu) / sigma
        n_prime_next = (n_next - mu) / sigma
        
        pdf_i = math.exp(-n_prime_i**2 / 2.0) / math.sqrt(2.0 * math.pi)
        pdf_next = math.exp(-n_prime_next**2 / 2.0) / math.sqrt(2.0 * math.pi)
        
        term1 = a_prime * (pdf_i - pdf_next)
        term2 = b_prime * (N(n_prime_next) - N(n_prime_i))
        ao += term1 + term2
    return ao
```

**Parameters**
*   **Window Size:** The size of the local vicinity ($n \times n \times n$). A window size of 10 gradually stabilizes the trade-off between rendering speed and image quality.
*   **TF Segments ($k$):** The number of line segments in the piecewise linear TF. Performance is proportional to $k$.
*   **Ambient Bias ($I_{bias}$):** Specifies the amount of minimum lighting.
*   **Ray Weights ($w_k$):** In the ray-casting variant, weights in $[0, 1]$ enable directional weighting.

**Edge Cases and Pitfalls**
*   **Distribution Mismatch:** The method assumes CT values follow a normal distribution. If the actual data distribution is binary or bimodal with the same mean and standard deviation, the lighting will be inaccurate (e.g., regions with different transparent voxel counts but identical stats receive the same AO).
*   **Zero Standard Deviation:** If $\sigma_x = 0$ (homogeneous region), the transformation to standard normal space involves division by zero [G].
*   **TF Changes:** The multiresolution data structure (or statistics map) must be updated whenever the transfer function changes if the method relies on precomputed intensity maps. However, the statistical method computes AO per-sample using the current TF, so it handles dynamic TFs naturally without full recomputation of the map, only the per-voxel stats which are TF-independent.
*   **Sharp Shadows:** In ray-casting variants, contributing light only at the boundary of $\Omega$ causes sharp shadows.

### [Local Ambient Occlusion (LAO)](4502-local-ambient-occlusion-lao.md)
Local Ambient Occlusion (LAO) is a local shading technique in Direct Volume Rendering (DVR) that estimates incident light for each voxel by sampling a spherical neighborhood around it, rather than using a constant ambient factor or tracing rays to infinity. It creates softer shadows than global illumination methods and avoids fully shadowed regions where dense objects (e.g., the skull) might occlude relevant features (e.g., tumors). Unlike gradient-based shading, LAO is gradient-free, making it robust for noisy data and clip plane borders.

**Inputs and Outputs:**
*   **Input:** Volume scalar field $V$, Transfer Function $TF$ (mapping scalar values to opacity $\alpha$ and color $c$), spherical neighborhood radius $R_\Omega$, small offset $a$ to avoid self-occlusion, number of ray directions $K$, and ray directions $\mathbf{d}_k$.
*   **Output:** Ambient occlusion factor $A(x)$ for each voxel $x$, stored in an LAO map (Frame Buffer Object).

**Data Structures:**
*   **LAO Map:** A 3D texture or Frame Buffer Object (FBO) storing the accumulated ambient intensity $A(x)$ for each voxel.
*   **Ray Directions:** Precomputed unit vectors $\mathbf{d}_k$ distributed uniformly over the sphere, typically generated by subdividing a tetrahedron, icosahedron, or octahedron.

**Parameters:**
*   $R_\Omega$: Radius of the spherical neighborhood.
*   $a$: Small offset to avoid self-occlusion.
*   $K$: Number of ray directions.
*   $w_k$: Weight for direction $k$.

**Formulas:**
The traditional volume rendering integral is:
$$I(D) = I_0 \cdot e^{-\int_0^D \tau(t)dt} + \int_0^D g(s) \cdot e^{-\int_s^D \tau(t)dt} ds$$
where $g_R(s)$ is the light contribution term, traditionally $g_R(s) = A(s) + k_d(\mathbf{L} \cdot \mathbf{N})c(s) + k_s(\mathbf{N} \cdot \mathbf{H})^pc(s)$. LAO replaces the constant ambient term $A(s)$ with a locally computed $A(x)$.

For a single ray direction $k$ at voxel $x$, the light contribution is:
$$A_k(x) = \int_a^{R_\Omega} g_A(s) \cdot e^{-\int_a^s \tau(t) dt} ds$$
where $g_A(s)$ is the light contribution function. To avoid sharp shadow boundaries from boundary-only sources, a volumetric light source distribution is used:
$$g_A(s) = \frac{1}{R_\Omega - a}$$
The discretized integral using front-to-back compositing is:
$$A_k(x) = \frac{1}{M} \sum_{m=1}^M g_m \prod_{i=1}^{m-1} (1 - \alpha_i)$$
where $g_m = 1$ (since the scaling factor $1/M$ is outside) and $\alpha_i$ is the opacity at sample $i$.

The combined local ambient occlusion is:
$$A(x) = \frac{1}{K} \sum_{k=1}^K w_k A_k(x)$$

**Incremental Update:**
LAO is computed incrementally, updating one ray direction per frame to maintain interactivity. The update rule is:
$$A^k = \frac{1}{k} \cdot A_k + \left(1 - \frac{1}{k}\right) \cdot A^{k-1}$$
with $A^0 = 0$.

**Emissive Variation:**
To include emissive tissues, the light contribution function is extended:
$$g_A(s) = \frac{1}{R_\Omega - a} + c_E(s)$$
where $c_E(s)$ is the color emission component based on user-defined tissue/material density ranges or TF primitives. Alternatively, the integral is modified as:
$$I_k(x) = \int_a^{R_\Omega} \frac{1 + c_E(s)}{R_\Omega - a} \exp\left(-\int_a^s \tau(u)du\right) ds$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_lao_map(volume, tf, ray_directions, R_Omega, a, K):
    # Initialize LAO map with zeros
    A_map = zeros_like(volume)
    k = 0  # Number of directions processed

    while k < K:
        d = ray_directions[k]
        # Determine number of samples M based on resolution and R_Omega
        M = max(1, int(R_Omega / volume.step_size))

        for x in volume.all_voxels():
            accum = 0.0
            transmittance = 1.0

            for m in range(1, M + 1):
                # Sample position along ray direction d from x
                s = a + (m / M) * (R_Omega - a)
                pos = x + d * s

                # Sample volume and transfer function
                if volume.is_inside(pos):
                    val = volume.sample(pos)
                    alpha = tf.opacity(val)
                    # g_m = 1 for standard LAO, or 1 + c_E(s) for emissive
                    g_m = 1.0
                else:
                    alpha = 0.0
                    g_m = 1.0

                # Front-to-back compositing: sum(g_m * product(1-alpha_i))
                accum += g_m * transmittance
                transmittance *= (1.0 - alpha)

            A_k_x = accum / M

            # Incremental update: A^k = (1/k) * A_k + (1 - 1/k) * A^{k-1}
            current_k = k + 1
            A_map[x] = (1.0 / current_k) * A_k_x + (1.0 - 1.0 / current_k) * A_map[x]

        k += 1
    return A_map

def render_with_lao(volume, tf, A_map, ray_origin, ray_dir, background_color):
    color = vec3(0.0)
    transmittance = 1.0
    t = 0.0
    step = volume.step_size

    while t < volume.max_distance:
        pos = ray_origin + ray_dir * t
        if not volume.is_inside(pos):
            t += step
            continue

        val = volume.sample(pos)
        alpha = tf.opacity(val)
        c = tf.color(val)
        A = A_map.sample(pos)  # Lookup precomputed LAO

        # Light contribution: LAO replaces the ambient term A(s)
        # g_R(s) = A(s) + k_d(L.N)c(s) + k_s(N.H)^p c(s)
        # For LAO-only shading, g_R(s) = A(s)
        light = A

        # Volume rendering integral term
        color += light * transmittance * c * alpha
        transmittance *= (1.0 - alpha)
        t += step

    color += background_color * transmittance
    return vec4(color, 1.0 - transmittance)
```

### [Feature-Driven Ambient Occlusion](8903-feature-driven-ambient-occlusion.md)
Feature-Driven Ambient Occlusion is a shading technique for direct volume rendering that computes ambient occlusion separately for identified features (layers) to prevent the overdarkening of internal layers caused by inter-occlusions from neighboring features, while preserving auto-occlusions. Unlike classical ambient occlusion which darkens internal layers in multi-layer volumes due to inter-occlusions, this method neglects inter-occlusions between features to prevent overdarkening while keeping auto-occlusions. It is distinct from [Local Ambient Occlusion](4977-local-ambient-occlusion.md) and [Local Ambient Occlusion (LAO)](4502-local-ambient-occlusion-lao.md) by explicitly segmenting the volume into features and computing independent occlusion volumes for each, rather than treating the volume as a single homogeneous medium or using statistical distributions.

**Inputs and Outputs:**
*   **Input:** A 3D scalar dataset $V$, a set of identified features $F$ where $F(v) \in [1, n_f]$ and $n_f$ is the number of features, a transfer function mapping scalar values to opacity $\alpha$, the sphere radius $R_\Omega$, the number of rays $L$, and the number of samples per ray $M$.
*   **Output:** A final 3D ambient occlusion volume $AO$.

**Data Structures:**
*   **Bricks:** The 3D dataset is decomposed into equal-sized bricks. Each brick stores a boolean indicating if it contains only empty voxels. Bricks overlap to prevent discontinuities at borders.
*   **Occlusion Textures:** A set of 3D textures $T_k$, one for each feature $k \in [1, n_f]$, storing the precomputed ambient occlusion factor for that feature.
*   **Final AO Volume:** A 3D texture storing the recombined ambient occlusion values.

**Parameters:**
*   $L$: Number of cast rays used to sample the sphere for ambient occlusion computation.
*   $M$: Number of samples used to approximate the integral for light contribution along a single ray.
*   $R_\Omega$: Sphere radius used for the occlusion region. If too large, it causes overocclusion; if too small, it results in poor shading.
*   $n_f$: Number of features identified in the dataset.
*   $\alpha_i$: Opacity of sample $i$, obtained via the transfer function.

**Steps:**
1.  **Preprocessing (Bricking):** Decompose the 3D dataset into equal-sized bricks. Scan each brick to determine if it contains only empty voxels, storing this as a boolean. Use overlapping bricks to prevent discontinuities at borders.
2.  **Per-Feature Occlusion Computation:** For each feature $k$ from $1$ to $n_f$: Initialize an empty 3D texture $T_k$ of the same dimensions as the dataset. For each voxel $v$ belonging to feature $k$, compute the ambient occlusion factor by casting $L$ rays. For each ray, compute the light contribution $I_l(v)$ using $M$ samples in a front-to-back compositing scheme. For every sample along the ray, if the sample belongs to feature $k$, use its actual opacity $\alpha_i$; if it does not belong to feature $k$, set its opacity to $0$. Average the light contributions over $L$ rays to get $AO_k(v)$. Store $AO_k(v)$ in $T_k(v)$.
3.  **Recombination:** For each voxel $v$, compute the final ambient occlusion value $AO(v)$ by taking the maximum of the per-feature occlusion values:
    $$AO(v) = \max \{T_k(v) \mid \forall k \in [1, n_f]\}$$
    This operator is preferred over averaging because it reduces artifacts, improves contrast, and extends the influence of opaque features to neighboring less opaque ones, which is acceptable as less opaque features are less visible.
4.  **Rendering:** Perform final rendering using a traditional volume raycasting algorithm in GLSL. Fetch one additional texture for the precomputed ambient occlusion factor and two additional textures for preintegrated volume rendering.

**Formulas:**
The light contribution $I_l(x_v)$ for a single ray is approximated using $M$ samples in a front-to-back compositing scheme:
$$I_l(x_v) = \frac{1}{M} \sum_{m=0}^{M-1} \prod_{i=0}^{m-1} (1 - \alpha_{i,k})$$
where $\alpha_{i,k}$ is the feature-dependent opacity of the $i$-th sample along the ray. The total light contribution for a voxel is the sum over all features:
$$I_l(x_v) = \sum_{k=1}^{n_f} I_l(x_v, k)$$
The final ambient occlusion factor for voxel $v$ is the average over $L$ rays:
$$AO(v) = \frac{1}{L} \sum_{l=1}^{L} I_l(x_v)$$
[Note: While the classic definition integrates over a hemisphere, volume rendering typically lacks surface normals; the source specifies using a sphere with rays uniformly scattered using polar coordinates.]

**Pitfalls and Edge Cases:**
*   **Border Artifacts:** Naively setting the opacity of neighboring features to $0$ causes visual artifacts (white dots) at feature borders due to ray sampling and trilinear interpolation when there is a connected area with a different ambient occlusion value.
*   **Recombination Choice:** Averaging all occlusion textures $T_k$ results in inaccurate ambient occlusion values. The maximum operator is required to maintain correct visibility cues.
*   **Radius Sensitivity:** Choosing $R_\Omega$ too large causes overocclusion, while choosing it too small results in poor shading.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_feature_driven_ao(dataset, features, transfer_function, R_omega, L, M, brick_size):
    """
    dataset: 3D numpy array of scalars
    features: 3D numpy array of feature IDs (0 for empty/background)
    transfer_function: callable(scalar) -> float opacity in [0, 1]
    R_omega: float, occlusion sphere radius
    L: int, number of rays
    M: int, number of samples per ray
    brick_size: int, size of each brick dimension
    """
    n_f = int(features.max()) + 1
    volume_shape = dataset.shape
    H, W, D = volume_shape

    # Helper: Trilinear interpolation with boundary clamping
    def trilinear_interpolate(arr, x, y, z):
        x, y, z = np.clip([x, y, z], 0, [W-1, H-1, D-1])
        x0, y0, z0 = np.floor([x, y, z]).astype(int)
        x1, y1, z1 = np.clip(x0 + 1, 0, W-1), np.clip(y0 + 1, 0, H-1), np.clip(z0 + 1, 0, D-1)
        fx, fy, fz = x - x0, y - y0, z - z0
        v000 = arr[z0, y0, x0]; v100 = arr[z0, y0, x1]
        v010 = arr[z0, y1, x0]; v110 = arr[z0, y1, x1]
        v001 = arr[z1, y0, x0]; v101 = arr[z1, y0, x1]
        v011 = arr[z1, y1, x0]; v111 = arr[z1, y1, x1]
        c00 = v000*(1-fx) + v100*fx; c10 = v010*(1-fx) + v110*fx
        c01 = v001*(1-fx) + v101*fx; c11 = v011*(1-fx) + v111*fx
        c0 = c00*(1-fy) + c10*fy; c1 = c01*(1-fy) + c11*fy
        return c0*(1-fz) + c1*fz

    # Helper: Generate L rays uniformly on a sphere
    def generate_uniform_rays(num_rays):
        rays = []
        for _ in range(num_rays):
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.arccos(np.random.uniform(-1, 1))
            x = np.sin(phi) * np.cos(theta)
            y = np.sin(phi) * np.sin(theta)
            z = np.cos(phi)
            rays.append(np.array([x, y, z]))
        return rays

    # Preprocessing: Bricks
    # Decompose dataset into equal-sized bricks and scan for empty voxels per feature
    # Overlapping bricks are used to prevent discontinuities at borders
    brick_masks = {}
    for k in range(1, n_f):
        brick_masks[k] = np.zeros((H // brick_size + 1, W // brick_size + 1, D // brick_size + 1), dtype=bool)
        for bz in range(brick_masks[k].shape[0]):
            for by in range(brick_masks[k].shape[1]):
                for bx in range(brick_masks[k].shape[2]):
                    z_start, z_end = bz * brick_size, min((bz + 1) * brick_size, D)
                    y_start, y_end = by * brick_size, min((by + 1) * brick_size, H)
                    x_start, x_end = bx * brick_size, min((bx + 1) * brick_size, W)
                    brick_region = features[z_start:z_end, y_start:y_end, x_start:x_end]
                    brick_masks[k][bz, by, bx] = np.any(brick_region == k)

    rays = generate_uniform_rays(L)
    occlusion_textures = []

    # Per-Feature Occlusion Computation
    for k in range(1, n_f):
        T_k = np.zeros(volume_shape)
        for z in range(D):
            for y in range(H):
                for x in range(W):
                    if features[z, y, x] != k:
                        T_k[z, y, x] = 1.0
                        continue

                        # Optimization: skip bricks marked as empty for feature k
                    bz, by, bx = z // brick_size, y // brick_size, x // brick_size
                    if not brick_masks[k][bz, by, bx]:
                        T_k[z, y, x] = 1.0
                        continue

                    ao_sum = 0.0
                    for ray in rays:
                        light_contribution = 0.0
                        product_term = 1.0
                        for m in range(M):
                            # Sample position along ray within R_omega
                            sample_dist = (m + 0.5) * (R_omega / M)
                            sx, sy, sz = x + ray[0] * sample_dist, y + ray[1] * sample_dist, z + ray[2] * sample_dist
                            val = trilinear_interpolate(dataset, sx, sy, sz)
                            alpha = transfer_function(val)

                            # Ignore other features by setting opacity to 0
                            feat_id = int(trilinear_interpolate(features, sx, sy, sz))
                            if feat_id != k:
                                alpha = 0.0

                            light_contribution += product_term
                            product_term *= (1.0 - alpha)
                        ao_sum += light_contribution / M
                    T_k[z, y, x] = ao_sum / L
        occlusion_textures.append(T_k)

    # Recombination
    final_ao = np.zeros(volume_shape)
    for z in range(D):
        for y in range(H):
            for x in range(W):
                max_val = 0.0
                for T_k in occlusion_textures:
                    val = T_k[z, y, x]
                    if val > max_val:
                        max_val = val
                final_ao[z, y, x] = max_val
    return final_ao
```

### Lambertian Lighting with AO and Shadows
[S1, unofficial] Combines Lambertian diffuse shading with Local Ambient Occlusion and Soft Shadows contributions to produce the final volume color. It computes the normal from the gradient and mixes the base color with darkened variants based on LAO and shadow contributions [S1, unofficial].

### Deferred Shading for Ambient Occlusion
[S2] Renders world position and surface normal pixels of the image from the current point of view to a buffer, then executes AO computation in the fragment shader on each pixel using the underlying normal and position to avoid evaluating hidden geometry.

### Pose-Based Ambient Occlusion Approximation
[S3] A shading model that approximates ambient occlusion by modulating Gaussian RGB color based on local body pose, handling self-occlusions and shadows from garment wrinkles, assuming Lambertian reflectance. It uses an MLP to output a scaling factor $s \in [0, 2]$ that multiplies the RGB color of each Gaussian, which is then clipped to $[0, 1]$ [S3].

### LAO Clip Plane Interaction
[S4, unofficial] A method to handle clip planes in LAO-illuminated volumes by letting the clip plane affect sample opacity during LAO computation, avoiding the undefined gradients and low-quality illumination of diffuse shading at clip plane boundaries. Outside the clip plane, samples' opacities are reduced to zero, allowing full light contribution outside the clip plane [S4, unofficial].

## Background
Local Ambient Occlusion techniques are implemented across various volume rendering pipelines to approximate indirect illumination efficiently. The method is integrated into frameworks like the Volume Rendering Toolkit (VPT) to combine diffuse shading with occlusion and soft shadows [S1, unofficial]. GPU-accelerated approaches utilize voxel cone tracing and deferred shading pipelines to evaluate AO in the fragment shader, avoiding hidden geometry computation [S2]. In direct volume rendering, LAO replaces constant ambient terms with locally computed factors to prevent over-shadowing by dense structures [S4, unofficial]. Multiresolution structures and incremental update schemes have been applied to optimize LAO map computation and LOD selection [S4, unofficial]. More recently, pose-based LAO approximations have been adapted for neural rendering and Gaussian Splatting to handle self-occlusions in animatable avatars [S3].
## Sources
[S1] terier/vpt, https://github.com/terier/vpt, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Indirect Illumination Using Voxel Cone Tracing, https://research.nvidia.com/sites/default/files/publications/GIVoxels-pg2011-authors.pdf, fetched 2026-10-27
[S3] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S4] PDF Local Ambient Occlusion in Direct Volume Rendering - DiVA, https://www.diva-portal.org/smash/get/diva2:321233/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
