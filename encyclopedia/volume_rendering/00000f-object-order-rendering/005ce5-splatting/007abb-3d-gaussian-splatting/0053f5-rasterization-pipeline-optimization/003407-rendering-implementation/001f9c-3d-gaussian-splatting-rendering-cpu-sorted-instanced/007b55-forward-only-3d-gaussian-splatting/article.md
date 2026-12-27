# Forward-only 3D Gaussian Splatting

Also called: GPU 3D Gaussian Splatting Renderer (Isotropic), Isotropic Gaussian Splatting, alpha-composite Gaussian splatting

## Overview
A forward-only GPU renderer for 3D Gaussian Splatting that uses isotropic Gaussians and avoids tile-based rasterization for small scene scales [S1, unofficial]. It projects Gaussians into screen space, sorts them by depth on the CPU, and renders them using standard alpha-compositing [S1, unofficial]. Unlike tiled rasterization methods, this approach relies on a simple per-pixel iteration over a depth-sorted list, trading off scalability for implementation simplicity and low overhead in sparse scenarios [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ isotropic 3D Gaussians. Each Gaussian $i$ is defined by its center $\mathbf{c}_i$, a scalar variance $\sigma_i^2$ (or radius), and a color $\mathbf{c}_i^{color}$ [G]. The camera parameters (view matrix $\mathbf{V}$, projection matrix $\mathbf{P}$, and focal length $f$) are also required [G].
*   **Output:** A 2D image of resolution $W \times H$ [S1, unofficial].

**Data Structures:**
*   **Gaussian List:** An array of $N$ Gaussian objects [G]. For isotropic Gaussians, the covariance is reduced to a scalar radius $\sigma_i$ in screen space [S1, unofficial].
*   **Sorted Indices:** An array of integers of size $N$, storing the indices of Gaussians sorted by view-space depth [S1, unofficial].

**Steps:**

1.  **Projection (`project_kernel`):**
    For each Gaussian $i$:
    a.  Transform the center $\mathbf{c}_i$ from world space to view space using $\mathbf{V}$ [G].
    b.  Perform perspective projection to screen space [G].
    c.  Calculate the screen-space isotropic radius $r_i$ [G]. For an isotropic Gaussian with variance $\sigma_i^2$ in 3D, the projected radius depends on the Jacobian of the projection and the depth [G]. A common approximation for the screen-space standard deviation $\sigma_{screen}$ involves scaling the 3D variance by the squared projection scale factor [G].
    d.  Perform frustum culling. Discard Gaussians whose bounding box (center $\pm$ radius) lies entirely outside the view frustum [S1, unofficial].

2.  **Sorting (Host Sort):**
    Sort the remaining Gaussians in front-to-back order based on their view-space depth $z_i$ on the CPU [S1, unofficial]. For small $N$ (e.g., $N \approx 1000$), this overhead is negligible [S1, unofficial].

3.  **Rendering (`render_kernel`):**
    For each pixel $(u, v)$ in the image:
    a.  Initialize accumulated color $C = \mathbf{0}$ and transmittance $T = 1.0$ [G].
    b.  Iterate through the depth-sorted Gaussian list [S1, unofficial]. For each Gaussian $i$ covering pixel $(u, v)$:
        i.  Calculate the 2D Gaussian value $\alpha_i$ at $(u, v)$:
            $$ \alpha_i = \exp\left(-\frac{(u - u_i)^2 + (v - v_i)^2}{2 \sigma_{screen, i}^2}\right) $$
            where $(u_i, v_i)$ is the projected center and $\sigma_{screen, i}$ is the screen-space standard deviation [G]. The opacity $\alpha_i$ is typically scaled by a base opacity parameter $\alpha_0$ such that the final alpha contribution is $\alpha_i^{final} = \alpha_i \cdot \alpha_0$ [G].
        ii. Update color and transmittance:
            $$ C \leftarrow C + T \cdot \alpha_i^{final} \cdot \mathbf{c}_i^{color} $$
            $$ T \leftarrow T \cdot (1 - \alpha_i^{final}) $$
        iii. **Early Exit:** If $T < 0.005$, terminate the loop for this pixel [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def forward_only_gaussian_splatting(gaussians, camera, width, height):
    # 1. Project and Cull
    projected_gaussians = []
    for g in gaussians:
        # View transform
        c_view = [
            camera.view_matrix[0][0]*g.center[0] + camera.view_matrix[0][1]*g.center[1] + camera.view_matrix[0][2]*g.center[2] + camera.view_matrix[0][3],
            camera.view_matrix[1][0]*g.center[0] + camera.view_matrix[1][1]*g.center[1] + camera.view_matrix[1][2]*g.center[2] + camera.view_matrix[1][3],
            camera.view_matrix[2][0]*g.center[0] + camera.view_matrix[2][1]*g.center[1] + camera.view_matrix[2][2]*g.center[2] + camera.view_matrix[2][3],
            camera.view_matrix[3][0]*g.center[0] + camera.view_matrix[3][1]*g.center[1] + camera.view_matrix[3][2]*g.center[2] + camera.view_matrix[3][3]
        ]
        z_view = c_view[2]
        
        # Perspective projection
        c_proj = [
            camera.projection_matrix[0][0]*c_view[0] + camera.projection_matrix[0][1]*c_view[1] + camera.projection_matrix[0][2]*c_view[2] + camera.projection_matrix[0][3]*c_view[3],
            camera.projection_matrix[1][0]*c_view[0] + camera.projection_matrix[1][1]*c_view[1] + camera.projection_matrix[1][2]*c_view[2] + camera.projection_matrix[1][3]*c_view[3],
            camera.projection_matrix[2][0]*c_view[0] + camera.projection_matrix[2][1]*c_view[1] + camera.projection_matrix[2][2]*c_view[2] + camera.projection_matrix[2][3]*c_view[3],
            camera.projection_matrix[3][0]*c_view[0] + camera.projection_matrix[3][1]*c_view[1] + camera.projection_matrix[3][2]*c_view[2] + camera.projection_matrix[3][3]*c_view[3]
        ]
        u = c_proj[0] / c_proj[3]
        v = c_proj[1] / c_proj[3]
        
        # Calculate screen-space radius (isotropic)
        scale = camera.focal_length / z_view
        sigma_screen = g.sigma_3d * scale
        
        # Frustum culling (simple bounding box check against image bounds)
        if u - sigma_screen < 0 or u + sigma_screen > width or v - sigma_screen < 0 or v + sigma_screen > height:
            continue
                            
        projected_gaussians.append({
            'index': g.index,
            'u': u,
            'v': v,
            'sigma': sigma_screen,
            'z': z_view,
            'color': g.color,
            'alpha': g.alpha
        })

    # 2. Host Sort
    projected_gaussians.sort(key=lambda g: g['z'])

    # 3. Render
    image = [[0.0, 0.0, 0.0] for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            C = [0.0, 0.0, 0.0]
            T = 1.0
            
            for g in projected_gaussians:
                dx = x - g['u']
                dy = y - g['v']
                dist_sq = dx*dx + dy*dy
                
                # Early exit if too far
                if dist_sq > 4 * g['sigma']**2:
                    continue
                
                # Calculate alpha
                alpha_2d = math.exp(-dist_sq / (2 * g['sigma']**2))
                alpha_final = alpha_2d * g['alpha']
                
                # Composite
                C[0] += T * alpha_final * g['color'][0]
                C[1] += T * alpha_final * g['color'][1]
                C[2] += T * alpha_final * g['color'][2]
                T *= (1 - alpha_final)
                
                # Early exit threshold
                if T < 0.005:
                    break
            
            image[y][x] = C
            
    return image
```

## Operating characteristics
*   **Performance:** At 720x480 resolution with ~1,376 Gaussians, the render time is 0.94 ms per frame, achieving a rate of >1 kHz [S1, unofficial]. The CPU sort overhead is negligible for $N \approx 1000$ [S1, unofficial].
*   **Strengths:** Simple implementation; avoids complex tile-based rasterization logic; low overhead for small scenes [S1, unofficial].
*   **Limitations:** The per-pixel iteration and CPU sorting do not scale to large numbers of Gaussians, as the method is designed for small scene scales [S1, unofficial].
*   **Time and Memory Complexity:** Not given in the sources [S1, unofficial].

## Background
This method was introduced as a forward-only GPU renderer for 3D Gaussian Splatting using isotropic Gaussians [S1, unofficial]. It was tested on a hand-built indoor environment consisting of a floor, four walls, and three colored object clusters, representing approximately 1,376 Gaussians [S2, unofficial]. The implementation avoids the complexity of tiled rasterization, which is unnecessary for small scene scales [S1, unofficial].

## Sources
[S1] Add GPU 3D Gaussian Splatting renderer, https://github.com/rsasaki0109/CudaRobotics/pull/59, fetched 2026-11-03 (unofficial)
[S2] Add GPU 3D Gaussian Splatting renderer (isotropic, alpha-composite) Add GPU 3D Gaussian Splatting renderer (isotropic, alpha-composite) - ~1376 isotropic Gaussians as a hand-built indoor scene (flo, https://github.com/rsasaki0109/CudaRobotics/pull/59/commits/2becc7f034b1f1306fd6d6d70bcdd44fead08982, fetched 2026-11-07 (unofficial)
