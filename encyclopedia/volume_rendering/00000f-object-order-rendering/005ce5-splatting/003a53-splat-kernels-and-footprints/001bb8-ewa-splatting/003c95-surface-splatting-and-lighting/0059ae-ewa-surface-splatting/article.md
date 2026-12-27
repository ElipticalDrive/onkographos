# EWA Surface Splatting

Also called: Flattened surface splats, Surface Kernel Splatting

## Overview
EWA Surface Splatting is a high-quality point rendering algorithm that renders point samples by superimposing band-limited reconstruction kernels, called surface splats, in the image domain [S1]. It efficiently suppresses aliasing artifacts and guarantees hole-free reconstructions even for moderate sampling densities and under arbitrary transformations [S1]. Unlike simple forward-projection of pure point-samples which causes holes if sampling density is insufficient, EWA splatting uses splats with spatial extent to ensure hole-free results [S1]. It is equivalent to Heckbert's EWA filter for texture mapping, derived here from volume kernel principles [S2, unofficial].

## How it works
**Inputs:** A set of surfels, where each surfel $k$ is defined by position $\mathbf{P}_k$, normal $\mathbf{n}_k$, color/attribute $c_k$, and two orthogonal tangent vectors $\mathbf{e}_k^0, \mathbf{e}_k^1$ spanning the tangent plane [S4, unofficial].
**Outputs:** A 2D image with accumulated color and depth information [S4, unofficial].

**Data Structures:**
*   **Surfel:** Struct containing $\mathbf{P}_k \in \mathbb{R}^3$, $\mathbf{n}_k \in \mathbb{R}^3$, $\mathbf{e}_k^0, \mathbf{e}_k^1 \in \mathbb{R}^3$, $c_k \in \mathbb{R}^3$ (or $\mathbb{R}^4$), and scalar $\sigma_k$ (radius parameter) [S4, unofficial].
*   **Frame Buffer:** A Z-buffer for depth handling, optionally extended to a multi-layered Z-buffer (A-buffer) for semitransparent surfaces [S4, unofficial].

**Parameters:**
*   $\sigma_k$: The scaling factor for the variance matrix, typically the average distance to the 6 nearest neighbors [S4, unofficial].
*   $s$: The flattening factor. In the limit $s \to \infty$, the kernel becomes a circular 2D kernel [S2, unofficial].

**Steps:**

1.  **Local Parameterization:**
    Construct the local surface parameterization $\psi_k$ at point $\mathbf{P}_k$ [S4, unofficial]. Define a $3 \times 2$ matrix $\mathbf{S}_k$ consisting of the orthogonal unit vectors $\mathbf{e}_k^0$ and $\mathbf{e}_k^1$ [S4, unofficial].
    $$ \hat{\mathbf{u}} = \psi_k(\mathbf{u}) = \mathbf{P}_k + \mathbf{S}_k \mathbf{u} $$
    where $\mathbf{u} = (u_0, u_1)^T$ is in the parameter domain [S4, unofficial].

2.  **Viewing Transformation:**
    Map object coordinates $\hat{\mathbf{u}}$ to camera coordinates $\mathbf{t}$ using the viewing transformation matrix $\mathbf{W}$ and translation $\mathbf{d}$:
    $$ \mathbf{t} = \varphi(\hat{\mathbf{u}}) = \mathbf{W}\hat{\mathbf{u}} + \mathbf{d} $$
    Let $\mathbf{t}_k = \mathbf{W}\mathbf{P}_k + \mathbf{d}$ be the camera-space position of the surfel center [S4, unofficial].

3.  **Perspective Projection and Jacobian:**
    Project camera coordinates $\mathbf{t}$ to 2D screen space $\mathbf{x}$:
    $$ \begin{pmatrix} x_0 \\ x_1 \end{pmatrix} = \phi(\mathbf{t}) = \begin{pmatrix} t_0/t_2 \\ t_1/t_2 \end{pmatrix} $$
    Compute the local affine approximation Jacobian $\mathbf{J}_k$ (a $2 \times 3$ matrix) at $\mathbf{t}_k$:
    $$ \mathbf{J}_k = \begin{pmatrix} 1/t_{k,2} & 0 & -t_{k,0}/t_{k,2}^2 \\ 0 & 1/t_{k,2} & -t_{k,1}/t_{k,2}^2 \end{pmatrix} $$
    [S4, unofficial]

4.  **Mapping Matrix Construction:**
    Concatenate the parameterization, viewing transformation, and perspective projection to get the local affine approximation $\mathbf{m}_k$ from source space (parameter domain) to screen space:
    $$ \mathbf{m}_k(\mathbf{u}) = \mathbf{J}_k \mathbf{W} \mathbf{S}_k \mathbf{u} + \mathbf{x}_k $$
    The $2 \times 2$ mapping matrix $\mathbf{T}^{2D}$ is defined as $\mathbf{J}_k \mathbf{W} \mathbf{S}_k$ [S4, unofficial].
    Alternatively, $\mathbf{T}^{2D}$ can be factored into a 2D-to-3D parameterization matrix and a 3D-to-2D projection matrix:
    $$ \mathbf{T}^{2D} = \begin{pmatrix} 1/t_{k,2} & 0 & -t_{k,0}/t_{k,2}^2 \\ 0 & 1/t_{k,2} & -t_{k,1}/t_{k,2}^2 \end{pmatrix} \begin{pmatrix} w_{00} & w_{01} \\ w_{10} & w_{11} \\ w_{20} & w_{21} \end{pmatrix} $$
    where $w_{ij}$ are elements of $\mathbf{W}$ and $t_{k,i}$ are components of $\mathbf{t}_k$ [S2, unofficial].

5.  **Variance Matrix Computation:**
    For radially symmetric kernels, the source variance matrix is $\mathbf{V}_k = \sigma^2 \mathbf{I}$ (where $\mathbf{I}$ is the $2 \times 2$ identity matrix) [S4, unofficial].
    The screen-space footprint variance matrix $\hat{\mathbf{V}}_k$ is computed by transforming the source variance by the mapping matrix:
    $$ \hat{\mathbf{V}}_k = \mathbf{T}^{2D} (\sigma^2 \mathbf{I}) \mathbf{T}^{2DT} = \sigma^2 \mathbf{T}^{2D} \mathbf{T}^{2DT} $$
    [S4, unofficial]

6.  **Rasterization and Accumulation:**
    Rasterize the elliptical footprint defined by $\hat{\mathbf{V}}_k$ centered at $\mathbf{x}_k$ [S4, unofficial].
    *   **Depth Handling:** Compute the $z$ value of the tangent plane at each pixel covered by the splat using forward differencing [S4, unofficial].
    *   **Comparison:** Compare the new $z$ value with the value stored in the Z-buffer.
    *   **Thresholding:** If the difference is smaller than a threshold, add the contribution to the pixel. Otherwise, if the new contribution is closer to the eye-point, replace the frame buffer data [S4, unofficial].
    *   **Transparency:** For semitransparent surfaces, use a multi-layered Z-buffer (A-buffer) to allow display of semitransparent surfaces and edge antialiasing [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ewa_surface_splatting(surfels, view_matrix, frame_buffer, z_buffer, depth_thresh=1e-4, weight_thresh=1e-4):
    """
    Renders a list of surfels using EWA surface splatting.
    """
    H, W = len(frame_buffer), len(frame_buffer[0])
    
    def dot(a, b): return sum(a[i]*b[i] for i in range(len(a)))
    def mat_mul(A, B): return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
    def inv_2x2(M):
        det = M[0][0]*M[1][1] - M[0][1]*M[1][0]
        return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]
    def compute_ellipse_bbox(center, cov, margin=3.0):
        a, b, c = cov[0][0], cov[0][1], cov[1][1]
        trace = a + c
        disc = trace*trace - 4*(a*c - b*b)
        sqrt_disc = math.sqrt(max(0, disc))
        r1 = margin * math.sqrt(max(0, (trace + sqrt_disc)/2))
        r2 = margin * math.sqrt(max(0, (trace - sqrt_disc)/2))
        return [max(0, center[0]-r1-r2), max(0, center[1]-r1-r2),
                min(W, center[0]+r1+r2), min(H, center[1]+r1+r2)]

    for surfel in surfels:
        P, n, e0, e1, color, sigma = surfel.position, surfel.normal, surfel.tangent0, surfel.tangent1, surfel.color, surfel.radius
        # Extract 3x3 rotation/scaling part and translation vector from view matrix
        W_mat = [row[:3] for row in view_matrix]
        d = [view_matrix[i][3] for i in range(3)]
        
        # Camera space position
        t_k = [dot(W_mat[i], P) + d[i] for i in range(3)]
        t2 = t_k[2]
        if abs(t2) < 1e-6: continue
        inv_t2 = 1.0/t2
        inv_t2_sq = inv_t2*inv_t2
        
        # Jacobian J_k (2x3)
        J_k = [[inv_t2, 0.0, -t_k[0]*inv_t2_sq], [0.0, inv_t2, -t_k[1]*inv_t2_sq]]
        
        # Tangent plane basis S_k (3x2)
        S_k = [[e0[0], e1[0]], [e0[1], e1[1]], [e0[2], e1[2]]]
        
        # Mapping matrix T_2D (2x2) = J_k * W_mat * S_k
        T_2D = mat_mul(mat_mul(J_k, W_mat), S_k)
        
        # Screen-space footprint variance V_hat (2x2)
        V_hat = [[sigma*sigma * dot(T_2D[i], T_2D[j]) for j in range(2)] for i in range(2)]
        inv_V_hat = inv_2x2(V_hat)
        
        # Screen center x_k
        x_k = [t_k[0]*inv_t2, t_k[1]*inv_t2]
        
        bbox = compute_ellipse_bbox(x_k, V_hat)
        for y in range(int(bbox[1]), int(bbox[3])+1):
            for x in range(int(bbox[0]), int(bbox[2])+1):
                dist = [x - x_k[0], y - x_k[1]]
                # Quadratic form: dist^T * inv_V_hat * dist
                temp = [inv_V_hat[0][0]*dist[0] + inv_V_hat[0][1]*dist[1],
                        inv_V_hat[1][0]*dist[0] + inv_V_hat[1][1]*dist[1]]
                weight = math.exp(-0.5 * (dist[0]*temp[0] + dist[1]*temp[1]))
                
                if weight < weight_thresh: continue
                
                # Transformed normal for depth plane
                n_cam = [dot(W_mat[i], n) for i in range(3)]
                D = dot(n_cam, t_k)
                
                # Camera-space depth of tangent plane at screen pixel (x, y)
                # Plane: n_cam . t = D, with t = (x*t2, y*t2, t2) => t2 = D / (n_x*x + n_y*y + n_z)
                z_plane = D / (n_cam[0]*x + n_cam[1]*y + n_cam[2])
                z_curr = z_buffer[x][y]
                
                if abs(z_plane - z_curr) < depth_thresh:
                    # Accumulate contribution
                    frame_buffer[x][y] = [frame_buffer[x][y][i] + color[i]*weight for i in range(len(color))]
                elif z_plane < z_curr:
                    # Replace if closer
                    z_buffer[x][y] = z_plane
                    frame_buffer[x][y] = [color[i]*weight for i in range(len(color))]
```

## Operating characteristics
*   **Performance:** On a 1.1 GHz AMD Athlon system with 1.5 GByte memory:
    *   Scanned Head (429,075 points): 1.3 fps at 256x256, 0.7 fps at 512x512.
    *   Matterhorn (4,782,011 points): 0.2 fps at 256x256, 0.1 fps at 512x512.
    *   Helicopter (987,552 points): 0.6 fps at 256x256, 0.3 fps at 512x512 [S4, unofficial].
*   **Strengths:** High-quality anisotropic filtering; hole-free rendering; supports arbitrary transformations; compatible with standard graphics hardware via texture-mapped quads [S1][S4, unofficial].
*   **Limitations:** Depth complexity is handled via a Z-buffer with threshold comparison; a multi-layered Z-buffer (A-buffer) can be used for semitransparent surfaces [S4, unofficial].

## Background
EWA Surface Splatting was introduced by Zwicker et al. in 2001 [S1]. Perspective accurate variants were introduced starting with Zwicker et al. 2004 and Botsch et al. 2004 [S1]. It is used for rendering semitransparent surfaces on complex models, textured terrain data, and laser range scanner data (e.g., human face) [S4, unofficial].

## Sources
[S1] A hardware architecture for surface splatting, https://doi.org/10.1145/1275808.1276490, fetched 2026-10-28
[S2] PDF EWA Volume Splatting, https://www.cs.umd.edu/~zwicker/publications/EWAVolumeSplatting-VIS01.pdf, fetched 2026-10-27 (unofficial)
[S3] Hardware-Accelerated Volume Rendering, https://vcg.seas.harvard.edu/publications/20040101-hardware-accelerated-volume-rendering/paper, fetched 2026-10-27 (unofficial)
[S4] EWA Splatting - Computer Graphics Laboratory, https://cgl.ethz.ch/Downloads/Publications/Papers/2002/p_Zwi02b.pdf, fetched 2026-10-29 (unofficial)
