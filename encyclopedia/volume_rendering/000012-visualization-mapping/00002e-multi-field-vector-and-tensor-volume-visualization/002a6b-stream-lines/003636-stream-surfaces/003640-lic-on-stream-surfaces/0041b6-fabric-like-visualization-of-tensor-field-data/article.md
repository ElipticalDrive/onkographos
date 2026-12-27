# Fabric-like Visualization of Tensor Field Data

Also called: Fabric-like visualization, Image-space tensor fabric visualization

## Overview
Fabric-like visualization is a multi-pass image-space rendering technique that visualizes symmetric second-order tensor fields on arbitrary, non-self-intersecting surfaces by mapping the two surface-projected eigendirections as thread-like structures [S1, book]. It solves the problem of visualizing complex directional data on complex geometries without requiring explicit surface parameterization or 3D noise textures, distinguishing itself from standard Line Integral Convolution (LIC) by using smooth reaction-diffusion noise instead of high-frequency white noise to allow the compositing of two distinct eigenvector textures [S1, book].

## How it works
The method consists of four major rendering passes: Projection, Silhouette Detection, Advection, and Compositing [S1, book]. Data is transferred between passes using textures [S1, book].

### Inputs and Outputs
*   **Inputs**: A surface representation (mesh or implicit) providing depth and normals; a 2D or 3D tensor field defined in world space; camera parameters (modelview $M_M$ and projection $M_P$ matrices) [S1, book].
*   **Outputs**: A final image where the surface is textured with two thread-like structures representing the principal eigendirections [S1, book].

### Data Structures
*   **Surface Textures**: Depth and surface normal information obtained in Pass 1 [S1, book].
*   **Eigenvector Textures**: Two 8-bit integer textures storing the scaled projected eigenvectors [S1, book].
*   **Noise Textures**: Two 2D textures (channels $a$ and $b$) generated via reaction-diffusion, mapped to the surface geometry [S1, book].

### Parameters
*   $D_a = 0.125$: Diffusion constant for chemical $a$ [S1, book].
*   $D_b = 0.031$: Diffusion constant for chemical $b$ [S1, book].
*   $s$: Scalar controlling spot size; smaller $s$ yields larger spots [S1, book].
*   $l$: Edge length of the implicit voxel grid defining the parameterization resolution [S1, book].
*   $b_{min}$: Minimum coordinate of the geometry's bounding box [S1, book].

### Step 1: Projection into Image Space
1.  Render the surface using the standard OpenGL pipeline to obtain depth and surface normal $n$ for each pixel [S1, book].
2.  Interpolate the tensor field $T$ from the world-space tensor field at the surface point [S1, book].
3.  Project $T$ onto the surface tangent plane using the projection matrix $P$ derived from the surface normal $n$:
    $$ T' = P \cdot T \cdot P^T $$
    where $P$ is defined as:
    $$ P = \begin{pmatrix} 1 - n_x^2 & -n_y n_x & -n_z n_x \\ -n_x n_y & 1 - n_y^2 & -n_z n_y \\ -n_x n_z & -n_y n_z & 1 - n_z^2 \end{pmatrix} $$
    [S1, book]
4.  Decompose the projected tensor $T'$ into eigenvectors $v_{\lambda_i}$ and eigenvalues using the method from Hasan et al. [10] [S1, book].
5.  Project the 3D eigenvectors $v_{\lambda_i}$ (where $i \in \{1, 2\}$) into 2D image space:
    $$ \gamma'_{\lambda_i} = M_P \times M_M \times v_{\lambda_i} $$
    [S1, book]
6.  Scale the projected 2D eigenvectors to fit 8-bit storage and avoid numerical instability. Calculate the infinity norm:
    $$ \|v'_{\lambda_i}\|_\infty = \max\{|v_x|, |v_y|\} $$
    Scale the vector:
    $$ v'_{\lambda_i}' = \frac{v'_{\lambda_i}}{\|v'_{\lambda_i}\|_\infty} $$
    If $\|v'_{\lambda_i}\|_\infty = 0$ (surface normal perpendicular to view direction), ignore the division [S1, book].

### Step 2: Silhouette Detection
Perform silhouette detection on the surface to identify boundaries. This step guarantees the integrity of the advection step in Pass 3 [S1, book].

### Step 3: Advection
This pass produces the two eigenvector textures by advecting a noise field along the projected eigenvector fields [S1, book].

#### 3.1 Generate Initial Noise Texture
Generate a seamless 2D noise texture using a reaction-diffusion scheme (Turing [24]) to create smooth "spots" rather than high-frequency white noise [S1, book]. The discrete equations for channels $a$ and $b$ are:
$$ \Delta a_{i,j} = F(i,j) + D_a \cdot (a_{i+1,j} + a_{i-1,j} + a_{i,j+1} + a_{i,j-1} - 4 \cdot a_{i,j}) $$
$$ \Delta b_{i,j} = G(i,j) + D_b \cdot (b_{i+1,j} + b_{i-1,j} + b_{i,j+1} + b_{i,j-1} - 4 \cdot b_{i,j}) $$
Source terms:
$$ F(i,j) = s(16 - a_{i,j} \cdot b_{i,j}) $$
$$ G(i,j) = s(a_{i,j} \cdot b_{i,j} - b_{i,j} - \beta_{i,j}) $$
[Note: $\beta_{i,j}$ is not defined in the provided sources; assumed to be a constant or external input] [S1, book].
Use continuous boundary conditions to ensure the texture is seamless in both directions [S1, book].

#### 3.2 Map Noise to Geometry (Implicit Parameterization)
Map the 2D reaction-diffusion texture to the 3D surface geometry using an implicit voxel-based parameterization [S1, book].

1.  Define a regular grid of voxels filling the geometry's bounding box. Each voxel has base coordinate $b_i$ and edge length $l$ [S1, book].
2.  Transform an object-space vertex coordinate $v_g$ to voxel space $v_{voxel}$:
    $$ v_{voxel} = v_g \cdot M $$
    where $M$ is a $4 \times 4$ matrix:
    $$ M = \begin{pmatrix} l & 0 & 0 & -b_{\min_x} \\ 0 & l & 0 & -b_{\min_y} \\ 0 & 0 & l & -b_{\min_z} \\ 0 & 0 & 0 & 1 \end{pmatrix} $$
    [S1, book]
3.  Transform to local coordinate system $v_{hit}$ (components in $[0,1]$):
    $$ v_{hit} = v_{voxel} - [v_{voxel}] $$
    where $[v_{voxel}]$ denotes the integer part (floor) [S1, book].
4.  Determine texture coordinates $t = (v_{hit_i}, v_{hit_j})$ by selecting the two components of $v_{hit}$ corresponding to the voxel side-plane whose normal is most similar to the surface normal $n$. Specifically, if $n_k = \max\{n_i, n_j, n_k\}$, then $i \neq j \neq k$:
    $$ t = (v_{hit_i}, v_{hit_j}) $$
    [S1, book]
5.  Sample the reaction-diffusion texture at $t$ to initialize the noise field on the surface [S1, book].
6.  Advect the noise field along the projected eigenvector fields $\gamma'_{\lambda_1}$ and $\gamma'_{\lambda_2}$ to produce the two eigenvector textures [S1, book].

### Step 4: Compositing and Postprocessing
1.  Compose the intermediate textures (silhouette mask, eigenvector textures) in a final rendering pass [S1, book].
2.  Apply postprocessing steps to add shading and improve perceptual quality [S1, book].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fabric_visualization(surface, tensor_field, camera, l, s, Da, Db):
    # Pass 1: Projection
    depth_buffer = surface.render_depth(camera)
    normal_buffer = surface.render_normals(camera)
    
    eig_tex_1 = [[0.0] * 2 for _ in range(camera.height)]
    eig_tex_2 = [[0.0] * 2 for _ in range(camera.height)]
    
    noise_a, noise_b = generate_reaction_diffusion_noise(l, s, Da, Db)
    
    bbox_min = surface.get_bounding_box_min()
    M_voxel = [[l, 0, 0, -bbox_min[0]],
               [0, l, 0, -bbox_min[1]],
               [0, 0, l, -bbox_min[2]],
               [0, 0, 0, 1]]
    
    for y in range(camera.height):
        for x in range(camera.width):
            n = normal_buffer.get(x, y)
            if n is None: continue
            
            p_world = camera.unproject(x, y, depth_buffer.get(x, y))
            T_world = tensor_field.interpolate(p_world)
            
            P = compute_projection_matrix(n)
            T_prime = mat_mul(mat_mul(P, T_world), transpose(P))
            
            # Compute eigenvectors of symmetric 3x3 matrix T_prime [G]
            eig_vals, eig_vecs_3d = decompose_tensor(T_prime)
            
            v1_3d = eig_vecs_3d[:, 0]
            v2_3d = eig_vecs_3d[:, 1]
            
            v1_4d = v1_3d + [0.0]
            v2_4d = v2_3d + [0.0]
            
            v1_img = mat_mul(mat_mul(camera.M_P, camera.M_M), v1_4d)
            v2_img = mat_mul(mat_mul(camera.M_P, camera.M_M), v2_4d)
            
            v1_2d = [v1_img[0]/v1_img[3], v1_img[1]/v1_img[3]]
            v2_2d = [v2_img[0]/v2_img[3], v2_img[1]/v2_img[3]]
            
            v1_scaled = scale_for_8bit(v1_2d)
            v2_scaled = scale_for_8bit(v2_2d)
            
            eig_tex_1[y][x] = v1_scaled
            eig_tex_2[y][x] = v2_scaled
            
            v_g = p_world
            v_voxel = mat_mul(M_voxel, v_g + [1.0])
            v_hit = [v_voxel[i] - int(v_voxel[i]) for i in range(3)]
            
            k = argmax([abs(n[0]), abs(n[1]), abs(n[2])])
            indices = [0, 1, 2]
            indices.remove(k)
            t = (v_hit[indices[0]], v_hit[indices[1]])
            
            val_a = noise_a.sample(t)
            val_b = noise_b.sample(t)
            
    # Pass 3: Advection (Standard LIC step [G])
    final_tex_1 = [[0.0] * 2 for _ in range(camera.height)]
    final_tex_2 = [[0.0] * 2 for _ in range(camera.height)]
    for _ in range(10):
        new_tex_1 = [[0.0] * 2 for _ in range(camera.height)]
        new_tex_2 = [[0.0] * 2 for _ in range(camera.height)]
        for y in range(camera.height):
            for x in range(camera.width):
                dir1 = eig_tex_1[y][x]
                dir2 = eig_tex_2[y][x]
                src_x1, src_y1 = x - dir1[0], y - dir1[1]
                src_x2, src_y2 = x - dir2[0], y - dir2[1]
                new_tex_1[y][x] = noise_a.sample(src_x1, src_y1)
                new_tex_2[y][x] = noise_b.sample(src_x2, src_y2)
        noise_a, noise_b = new_tex_1, new_tex_2
    final_tex_1, final_tex_2 = noise_a, noise_b
    
    # Pass 4: Compositing and Postprocessing
    # Sources do not specify the exact compositing and postprocessing implementation.
    image = composite(final_tex_1, final_tex_2, silhouette_mask)
    image = apply_postprocessing(image)
    
    return image

def compute_projection_matrix(n):
    nx, ny, nz = n
    return [[1 - nx**2, -ny*nx, -nz*nx],
            [-nx*ny, 1 - ny**2, -nz*ny],
            [-nx*nz, -ny*nz, 1 - nz**2]]

def scale_for_8bit(v_2d):
    norm_inf = max(abs(v_2d[0]), abs(v_2d[1]))
    if norm_inf == 0:
        return [0, 0]
    v_scaled = [v / norm_inf for v in v_2d]
    return [int((v + 1.0) * 127.5) for v in v_scaled]

def generate_reaction_diffusion_noise(l, s, Da, Db):
    # Not given in the sources.
    pass # Not given in the sources.

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(A[0]))) for j in range(len(B[0]))] for i in range(len(A))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def decompose_tensor(T):
    # Standard symmetric 3x3 eigendecomposition [G]
    pass

def composite(tex1, tex2, mask):
    # Combine textures based on mask and shading [G]
    pass

def apply_postprocessing(img):
    # Add shading and improve perceptual quality [G]
    pass
```

### Edge Cases and Pitfalls
*   **Zero Infinity Norm**: If $\|v'_{\lambda_i}\|_\infty = 0$, the scaling division is undefined. This occurs when the surface normal is perpendicular to the view direction. The method states this case can be ignored [S1, book].
*   **Non-Orthogonality**: Projected 3D eigenvectors are not necessarily orthogonal in 2D image space. The method handles this by treating them independently as texture directions [S1, book].
*   **Parameterization**: The implicit voxel parameterization avoids the need for explicit texture atlases or 3D noise textures, but the choice of $l$ affects the level of detail and coherence [S1, book].

## Operating characteristics
*   **Time Complexity**: The algorithm performs at interactive frame rates for large datasets on current desktop PCs [S1, book].
*   **Memory Complexity**: Requires storage for depth/normal buffers, two eigenvector textures (8-bit), and two noise textures [S1, book].
*   **Strengths**: Works on arbitrary non-self-intersecting surfaces; no explicit parameterization required; maintains local coherence during transformation; uses smooth noise suitable for compositing two directions [S1, book].
*   **Limitations**: Limited to non-self-intersecting surfaces; relies on image-space rendering which may suffer from aliasing if not supersampled; the reaction-diffusion noise generation is a pre-processing step [S1, book].
*   **When to use**: When visualizing tensor fields on complex surfaces (e.g., neural pathways in the brain) where standard LIC's white noise is visually cluttered or unsuitable for multi-direction compositing [S1, book].
*   **When not to use**: For self-intersecting surfaces or when explicit surface parameterization is already available and preferred [S1, book].

## Background
The method was introduced by Bernd Hamann and Gerik Scheuermann [S1, book]. It is motivated by image-space Line Integral Convolution (LIC) but adapts it for tensor visualization using a fabric metaphor [S1, book]. It overcomes drawbacks of previous image-space LIC implementations by defining a fixed parameterization on the surface via implicit voxel space, avoiding the need for 3D noise textures at sub-voxel resolution [S1, book].

## Sources
[S1] Fabric-Like Visualization of Tensor Field Data on Arbitrary Surfaces in Image Space, https://doi.org/10.1007/978-3-642-27343-8_4, fetched 2026-10-27 (book)
