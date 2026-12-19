# HyRF (Hybrid Radiance Fields)
Also called: Hybrid Radiance Fields

## Overview
HyRF is a novel view synthesis method that combines explicit 3D Gaussian Splatting (3DGS) for foreground geometry with a multi-resolution hash-encoded neural radiance field for background modeling [S1]. It solves the problem of high memory consumption and optimization instability in pure 3DGS, particularly for distant objects and large-scale scenes, by offloading background representation to a compact neural field [S1]. Unlike sibling methods like [HashNeRF](8678-hashnerf.md) which rely solely on neural fields, or [Grid-NeRF](6871-grid-nerf.md) which uses dense grids, HyRF decouples geometry and appearance into separate neural fields and aggregates them with explicit Gaussians, achieving significantly smaller model sizes than 3DGS while maintaining real-time rendering speeds [S1].

## How it works
**Inputs:**
*   Camera poses (rotation matrix $R$, translation vector $t$) [S1].
*   Initial set of 3D Gaussians (position $p_e$, opacity $\alpha_e$, scale $s_e$, color $c_e$, rotation $r_e$) [S1].
*   Scene bounding box defined by min/max camera positions [S1].

**Outputs:**
*   Rendered pixel color $C$ for each camera view [S1].

**Data Structures:**
1.  **Hash Tables:** Two sets of hash tables, one for geometry ($\Theta_{geo}$) and one for radiance ($\Theta_{rad}$) [S1].
    *   **Levels:** $L=16$ levels [S1].
    *   **Feature Size:** Each hash entry stores a feature vector of size $C=2$ [S1].
    *   **Table Sizes ($T$):** Radiance field: $2^{17}$ (synthetic), $2^{18}$ (standard), $2^{21}$ (large) [S1]. Geometry field: Half the size of the radiance field [S1].
    *   **Layout:** Flat arrays indexed by hash values [G].
2.  **Decoder MLPs:** Fully-fused MLPs with 2 hidden layers, each containing 64 neurons [S1].
    *   $\Phi_{geo}$: Decodes geometry features to raw opacity, scale, rotation [S1].
    *   $\Phi_{c}$: Decodes radiance features concatenated with view direction to raw color [S1].
3.  **Background Sphere:** A sphere with radius $r=100$ centered at the scene origin [S1].

**Method Steps:**

1.  **Scene Contraction:**
    Normalize input 3D point coordinates $p_i$ using the axis-aligned bounding box (AABB) $B_0$ of the scene (min/max camera positions) [S1]. Contract normalized points to the range $(0, 1)$ using [S1]:
    $$
    \text{contract}(p_i) = 
    \begin{cases} 
    0.25 \cdot p_i + 1 & \text{if } \|p_i\| \le 1 \\
    \frac{p_i}{0.25 \cdot (2 - \|p_i\|) + 1} & \text{otherwise}
    \end{cases}
    $$
    This contraction maps the infinite space to $(0,1)$, meeting the input requirements for the multi-resolution hash encoding [S1]. Note that MipNeRF360 contracts to $(-2, 2)$, but HyRF uses $(0, 1)$ [S1].

2.  **Decoupled Neural Field Encoding:**
    Encode the contracted point $p_i$ into two high-dimensional feature vectors using separate multi-resolution hash encodings [S1]:
    $$
    f_{rad} = \text{enc}(p_i; \Theta_{rad})
    $$
    $$
    f_{geo} = \text{enc}(p_i; \Theta_{geo})
    $$
    The encoding uses the standard multi-resolution hash encoding process described in [Standard Multi-resolution Hash Encoding](13152-standard-multi-resolution-hash-encoding.md) [S1].

3.  **Geometry Decoding:**
    Decode $f_{geo}$ into raw view-independent properties using MLP $\Phi_{geo}$ [S1]:
    $$
    (\alpha_n, s_n, r_n) = \text{dec}(f_{geo}, \Phi_{geo})
    $$
    These are raw outputs without activations [S1].

4.  **View Direction Encoding:**
    Calculate the view direction vector $v = \frac{p_i - p_{cam}}{\|p_i - p_{cam}\|}$ and apply positional encoding $\text{PE}(\cdot)$ [S1]:
    $$
    f_{dir} = \text{PE}\left(\frac{p_i - p_{cam}}{\|p_i - p_{cam}\|}\right)
    $$

5.  **Color Decoding:**
    Decode view-dependent color by concatenating the radiance feature and direction encoding, then passing through MLP $\Phi_{c}$ [S1]:
    $$
    c_n = \text{dec}(f_{rad} \oplus f_{dir}, \Phi_{c})
    $$
    where $\oplus$ denotes tensor concatenation [S1].

6.  **Aggregation with Explicit Gaussians:**
    Combine neural outputs (subscript $n$) with explicit Gaussian parameters (subscript $e$) and apply activations [S1]:
    $$
    \alpha = \sigma(\alpha_n + \alpha_e)
    $$
    $$
    c = \sigma(c_n + c_e)
    $$
    $$
    r = \text{Normalize}(r_n)
    $$
    $$
    s = \sigma(s_n + s_e)
    $$
    where $\sigma$ is the sigmoid function and $\text{Normalize}(\cdot)$ is L2 normalization of the quaternion [S1].

7.  **Visibility Pre-culling:**
    To reduce computational overhead, eliminate points not projected onto the image plane before neural decoding [S1].
    *   Calculate camera-space coordinates: $p'_i = R p_i + t$ [S1].
    *   Retain point only if projected within image frame with tolerance $tol$:
        $$
        (|x'_i| \le 1 + tol) \land (|y'_i| \le 1 + tol)
        $$
        where $x'_i, y'_i$ are the first two elements of $p'_i$ [S1].
    *   Discard Gaussians positioned too close to the image plane to avoid optimization instability [S1].

8.  **Hybrid Rendering:**
    *   **Foreground:** Render foreground color $C_{fg}$ using the aggregated Gaussian properties $(\alpha, r, s, c)$ via the 3DGS rasterizer [S1].
    *   **Background:**
        *   Compute intersection point $p_s$ between the camera ray and the background sphere (radius $r=100$) [S1].
        *   Predict background color $c_s$ at $p_s$ using the radiance field (steps 1-5) [S1].
        *   Calculate accumulated transmittance $T = \prod_{i=1}^{N} (1 - \alpha_i)$ [S1].
        *   If $T < \tau_T$ (threshold $\tau_T = 0.2$), compute background contribution [S1]:
            $$
            C_{bg} = T \cdot c_s
            $$
        *   Otherwise, $C_{bg} = 0$ [S1].
    *   **Composite:**
        $$
        C = C_{fg} + C_{bg}
        $$
        [S1].

9.  **Optimization:**
    Minimize loss $\mathcal{L}$ using L1 and SSIM losses [S1]:
    $$
    \mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{ssim}
    $$
    where $\lambda$ is the SSIM weight (consistent with original 3DGS) [S1]. Periodically reset explicit opacity to a small value during densification and prune Gaussians with low opacity [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def contract_point(p):
    """Contract 3D point p to range (0, 1) for hash encoding input [S1]."""
    norm = math.sqrt(p[0]**2 + p[1]**2 + p[2]**2)
    if norm <= 1.0:
        return [0.25 * p[0] + 1.0, 0.25 * p[1] + 1.0, 0.25 * p[2] + 1.0]
    else:
        denom = 0.25 * (2.0 - norm) + 1.0
        return [p[0] / denom, p[1] / denom, p[2] / denom]

def hash_function(v_x, v_y, v_z, table_size):
    """Simple XOR-based hash function for voxel indices [G]."""
    h = v_x ^ (v_y << 16) ^ (v_z << 32)
    h = h & 0xFFFFFFFF
    return h % table_size

def trilinear_interpolation(feature_vectors, u_x, u_y, u_z):
    """Interpolate 8 feature vectors based on fractional coordinates [G]."""
    w000 = (1 - u_x) * (1 - u_y) * (1 - u_z)
    w100 = u_x * (1 - u_y) * (1 - u_z)
    w010 = (1 - u_x) * u_y * (1 - u_z)
    w110 = u_x * u_y * (1 - u_z)
    w001 = (1 - u_x) * (1 - u_y) * u_z
    w101 = u_x * (1 - u_y) * u_z
    w011 = (1 - u_x) * u_y * u_z
    w111 = u_x * u_y * u_z
    weights = [w000, w100, w010, w110, w001, w101, w011, w111]
    result = [0.0] * len(feature_vectors[0])
    for i, w in enumerate(weights):
        for j, val in enumerate(feature_vectors[i]):
            result[j] += w * val
    return result

def multi_resolution_hash_encode(x, y, z, hash_tables, num_levels, table_size):
    """Multi-resolution hash encoding [G]."""
    concatenated_features = []
    for l in range(num_levels):
        scale = 2 ** l
        x_scaled = x * scale
        y_scaled = y * scale
        z_scaled = z * scale
        v_x = math.floor(x_scaled)
        v_y = math.floor(y_scaled)
        v_z = math.floor(z_scaled)
        u_x = x_scaled - v_x
        u_y = y_scaled - v_y
        u_z = z_scaled - v_z
        table = hash_tables[l]
        neighbors = []
        for dx in [0, 1]:
            for dy in [0, 1]:
                for dz in [0, 1]:
                    nx = v_x + dx
                    ny = v_y + dy
                    nz = v_z + dz
                    idx = hash_function(nx, ny, nz, table_size)
                    neighbors.append(table[idx])
        interpolated_feature = trilinear_interpolation(neighbors, u_x, u_y, u_z)
        concatenated_features.extend(interpolated_feature)
    return concatenated_features

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def normalize_quaternion(q):
    """L2 normalization of quaternion [S1]."""
    norm = math.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2)
    if norm == 0:
        return [1.0, 0.0, 0.0, 0.0]
    return [q[0]/norm, q[1]/norm, q[2]/norm, q[3]/norm]

def positional_encoding(v, num_frequencies=10):
    """Simple positional encoding for view direction [S1]."""
    encoded = []
    for k in range(num_frequencies):
        freq = 2.0 ** k * math.pi
        encoded.append(math.sin(freq * v[0]))
        encoded.append(math.cos(freq * v[0]))
        encoded.append(math.sin(freq * v[1]))
        encoded.append(math.cos(freq * v[1]))
        encoded.append(math.sin(freq * v[2]))
        encoded.append(math.cos(freq * v[2]))
    return encoded

def linear_layer(x, W, b):
    """Standard linear transformation y = Wx + b [G]."""
    return [sum(W[i][j] * x[j] for j in range(len(x))) + b[i] for i in range(len(b))]

def mlp_forward(x, layers):
    """Multi-layer perceptron with ReLU activations [G]."""
    h = x
    for i in range(len(layers) - 1):
        h = [max(0.0, val) for val in linear_layer(h, layers[i]['W'], layers[i]['b'])]
    return linear_layer(h, layers[-1]['W'], layers[-1]['b'])

def apply_transform(point, R, t):
    """Apply rotation R and translation t to point [G]."""
    x, y, z = point
    return [
        R[0][0]*x + R[0][1]*y + R[0][2]*z + t[0],
        R[1][0]*x + R[1][1]*y + R[1][2]*z + t[1],
        R[2][0]*x + R[2][1]*y + R[2][2]*z + t[2]
    ]

def render_hyrf(point, camera_pos, camera_rot, camera_trans, 
                geo_hash_tables, rad_hash_tables, geo_mlp, color_mlp,
                num_levels=16, table_size_rad=2**18, table_size_geo=2**17,
                tol=0.0, tau_T=0.2, r_bg=100.0):
    """Render a single point's contribution to the background or determine if it should be processed [S1]."""
    # 1. Visibility Pre-culling
    p_cam = apply_transform(point, camera_rot, camera_trans)
    x_prime, y_prime, z_prime = p_cam
    if abs(x_prime) > 1 + tol or abs(y_prime) > 1 + tol:
        return None
    if z_prime < 0.1:
        return None

    # 2. Scene Contraction
    p_contracted = contract_point(point)
    
    # 3. Decoupled Neural Field Encoding
    f_geo = multi_resolution_hash_encode(p_contracted[0], p_contracted[1], p_contracted[2], 
                                         geo_hash_tables, num_levels, table_size_geo)
    f_rad = multi_resolution_hash_encode(p_contracted[0], p_contracted[1], p_contracted[2], 
                                         rad_hash_tables, num_levels, table_size_rad)
    
    # 4. Geometry Decoding
    raw_geo = mlp_forward(f_geo, geo_mlp)
    alpha_n = raw_geo[0]
    s_n = raw_geo[1:4]
    r_n = raw_geo[4:8]
    
    # 5. View Direction Encoding
    view_dir = [point[0] - camera_pos[0], point[1] - camera_pos[1], point[2] - camera_pos[2]]
    norm_dir = math.sqrt(view_dir[0]**2 + view_dir[1]**2 + view_dir[2]**2)
    if norm_dir == 0:
        view_dir_norm = [0, 0, 1]
    else:
        view_dir_norm = [v / norm_dir for v in view_dir]
    f_dir = positional_encoding(view_dir_norm)
    
    # 6. Color Decoding
    f_concat = f_rad + f_dir
    c_n = mlp_forward(f_concat, color_mlp)
    
    return {'alpha_n': alpha_n, 's_n': s_n, 'r_n': r_n, 'c_n': c_n}

def render_background(ray_origin, ray_direction, rad_hash_tables, rad_mlp, r_bg=100.0):
    """Render background color by intersecting ray with background sphere [S1]."""
    a = 1.0
    b = 2.0 * (ray_origin[0]*ray_direction[0] + ray_origin[1]*ray_direction[1] + ray_origin[2]*ray_direction[2])
    c = (ray_origin[0]**2 + ray_origin[1]**2 + ray_origin[2]**2) - r_bg**2
    discriminant = b**2 - 4*a*c
    if discriminant < 0:
        return [0.0, 0.0, 0.0]
    t = (-b - math.sqrt(discriminant)) / (2*a)
    if t < 0:
        return [0.0, 0.0, 0.0]
    p_s = [ray_origin[i] + t * ray_direction[i] for i in range(3)]
    p_contracted = contract_point(p_s)
    f_rad = multi_resolution_hash_encode(p_contracted[0], p_contracted[1], p_contracted[2], 
                                         rad_hash_tables, 16, 2**18)
    f_dir_bg = [0.0] * 60
    c_s = mlp_forward(f_rad + f_dir_bg, rad_mlp)
    return c_s
```

## Operating characteristics
*   **Time Complexity:** Real-time rendering speeds comparable to 3DGS [S1]. FPS ranges from 75 to 130 depending on scene complexity and dataset [S1].
*   **Memory Complexity:** Significantly more compact than 3DGS [S1]. Model size is 1.5 to 5 times smaller than Scaffold-GS and over 12 times smaller than 3DGS on standard real-world scenes [S1]. On urban-scale datasets, it is 4 to 7 times smaller than 3DGS-based methods [S1].
*   **Measured Performance:**
    *   **MipNeRF360:** PSNR 27.78, SSIM 0.816, LPIPS 0.211, FPS 102, Size 6.79 MB [S1].
    *   **Tanks & Temples:** PSNR 23.96, SSIM 0.853, LPIPS 0.177, FPS 130, Size 14.4 MB [S1].
    *   **Deep Blending:** PSNR 30.21, SSIM 0.906, LPIPS 0.254, FPS 112, Size 2.79 MB [S1].
    *   **NeRF Synthetic:** PSNR 33.72, Size 13 MB [S1].
    *   **Mill19 (Urban):** PSNR 23.52, SSIM 0.709, LPIPS 0.319, FPS 75, Size 215 MB [S1].
    *   **Urbanscene3D (Urban):** PSNR 24.68, SSIM 0.791, LPIPS 0.272, FPS 77, Size 202 MB [S1].
*   **Scaling:** HyRF is over 7000 times faster than NeRF-based methods on urban-scale datasets [S1].
*   **Strengths:** Compact model size, real-time rendering, better background modeling than pure 3DGS, handles large-scale scenes well [S1].
*   **Limitations:** Requires careful tuning of background sphere radius and transmittance threshold [S1]. Struggles with extremely distant objects if not using the background field [S1].
*   **When to use:** When memory efficiency and rendering speed are critical, especially for large-scale or outdoor scenes with distant backgrounds [S1].
*   **When not to use:** If highest possible PSNR on synthetic object-centered scenes is required over model size (Instant-NGP is slightly smaller (12 MB vs 13 MB) but HyRF achieves higher PSNR (33.72 vs 33.18)) [S1].

## Background
HyRF was introduced in the paper "HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis" [S1]. It builds upon the original 3DGS implementation [S1]. The method addresses the limitations of 3DGS in handling background regions and the high memory cost of storing millions of Gaussians [S1]. It leverages the efficiency of multi-resolution hash encoding (InstantNGP) [S1] to create a compact neural field representation. The decoupling of geometry and appearance was motivated by the weak correlation between these attributes, which makes joint learning difficult in a single neural field [S1]. Experiments were conducted on NVIDIA 3090 GPUs [S1].

## Sources
[S1] HyRF: Hybrid Radiance Fields for Memory-efficient and High-quality Novel View Synthesis, https://doi.org/10.52202/085713-0617, fetched 2026-10-30
