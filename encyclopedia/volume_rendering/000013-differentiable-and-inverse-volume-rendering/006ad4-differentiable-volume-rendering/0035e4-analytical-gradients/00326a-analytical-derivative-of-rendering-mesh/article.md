# Analytical Derivative of Rendering (Mesh)
Also called: Analytical Differentiable Mesh Rendering
## Overview
Analytical derivative of rendering for meshes computes exact gradients of the output image with respect to input parameters (shape, camera, material, lighting) by analytically differentiating the differentiable steps of the rendering pipeline, excluding the discrete triangle selection step [S1, unofficial]. It operates on discrete polygonal surfaces, unlike [Differentiable Volume Rendering with Analytical Gradients](5983-differentiable-volume-rendering-with-analytical-gradients.md) which handles continuous volumetric integrals, and unlike [Implicit Surface Differentiable Rendering](10720-implicit-surface-differentiable-rendering.md) which relies on signed distance fields [G]. Its primary limitation is that it yields zero gradients for occluded or background triangles, as the discrete selection of a single triangle per pixel breaks differentiability with respect to non-selected geometry [S1, unofficial].
## How it works
**Inputs and outputs:** Not given in the sources.
**Data structures:** Not given in the sources.
**Steps:**
1. **Projection:** Project mesh triangles from world space to camera space using matrix products, then transform to screen space using matrix products [S1, unofficial]. These operations are differentiable [S1, unofficial].
   $$ \mathbf{v}_{cam} = \mathbf{V} \mathbf{v}, \quad \mathbf{v}_{screen} = \mathbf{P} \mathbf{v}_{cam} $$
   where $\mathbf{V}$ and $\mathbf{P}$ are the view and projection matrices, and $\mathbf{v}$ are vertex positions [S1, unofficial].
2. **Rasterization:** For each pixel, determine the covering triangle [S1, unofficial]. Compute pixel coordinates as a weighted sum of the three vertices of the selected triangle [S1, unofficial].
   $$ \mathbf{p}_{pixel} = \sum_{j=1}^3 w_j \mathbf{v}_j $$
3. **Barycentric Weights:** Compute barycentric weights $\mathbf{w} = [w_1, w_2, w_3]$ by solving differentiable linear programs [S1, unofficial].
   $$ \sum_{j=1}^3 w_j \mathbf{v}_j = \mathbf{p}_{pixel}, \quad \sum_{j=1}^3 w_j = 1 $$
4. **Interpolation:** Compute pixel depth $d_p$ by interpolating the depth of the three vertices in camera space [S1, unofficial].
   $$ d_p = \sum_{j=1}^3 w_j d_j $$
5. **Attribute Interpolation:** Express material and normal vectors at the pixel as a weighted sum of the material and normal vectors defined at the triangle's vertices [S1, unofficial].
   $$ \mathbf{n}_p = \sum_{j=1}^3 w_j \mathbf{n}_j, \quad \mathbf{c}_p = \sum_{j=1}^3 w_j \mathbf{c}_j $$
6. **Shading:** Compute pixel color using a differentiable local illumination reflection model (e.g., Phong, Lambertian, Spherical Harmonics) given material, lighting, and normal vectors [S1, unofficial].
   $$ \mathbf{I}_p = f(\mathbf{n}_p, \mathbf{l}, \mathbf{m}) $$
   where $f$ is the chosen reflection model [S1, unofficial].
7. **Gradient Computation:** Apply the chain rule to compute gradients analytically [S1, unofficial]. Since triangle selection is discrete, gradients are computed only with respect to the vertices of the *selected* triangle. For a pixel $p$ covered by triangle $T$ with vertices $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$:
   $$ \frac{\partial \mathbf{I}_p}{\partial \mathbf{v}_k} = \frac{\partial \mathbf{I}_p}{\partial \mathbf{c}_p} \frac{\partial \mathbf{c}_p}{\partial w_k} \frac{\partial w_k}{\partial \mathbf{v}_k} + \frac{\partial \mathbf{I}_p}{\partial \mathbf{n}_p} \frac{\partial \mathbf{n}_p}{\partial w_k} \frac{\partial w_k}{\partial \mathbf{v}_k} $$
   The term $\frac{\partial w_k}{\partial \mathbf{v}_k}$ is derived from the linear system defining barycentric coordinates [S1, unofficial]. Gradients for vertices of non-selected triangles are zero [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward(mesh, camera, lights, material):
    # 1. Projection
    v_cam = camera.view @ mesh.vertices
    v_screen = camera.proj @ v_cam
    intermediates = []
    for p in pixels:
        # 2. Rasterization (discrete selection)
        T = get_triangle(p)
        v1, v2, v3 = T.vertices
        # 3. Barycentric weights via linear program
        A = np.array([[v1[0], v2[0], v3[0]],
                      [v1[1], v2[1], v3[1]],
                      [1.0, 1.0, 1.0]])
        b = np.array([p[0], p[1], 1.0])
        w = np.linalg.solve(A, b)
        # 4. Interpolation
        d_p = w @ T.depths
        n_p = w @ T.normals
        c_p = w @ T.colors
        # 5. Shading
        I_p = shading(n_p, lights, material)
        intermediates.append((p, T, w, n_p, c_p, I_p))
    return I_p, intermediates

def backward(mesh, camera, lights, material, grad_I, intermediates):
    grad_v = np.zeros_like(mesh.vertices)
    grad_c = np.zeros_like(mesh.vertex_colors)
    grad_n = np.zeros_like(mesh.vertex_normals)
    grad_cam = np.zeros_like(camera.params)
    grad_light = np.zeros_like(lights.params)
    grad_mat = np.zeros_like(material.params)

    for p, T, w, n_p, c_p, I_p in intermediates:
        # Gradient w.r.t interpolated attributes
        grad_c_p = grad_I[p]
        grad_n_p = grad_c_p * d_shading_dn(n_p, lights, material)

        # Gradient w.r.t barycentric weights
        grad_w = np.zeros(3)
        for j in range(3):
            grad_w[j] = np.dot(grad_c_p, T.colors[j]) + np.dot(grad_n_p, T.normals[j])

        # Gradient w.r.t vertex positions [G]
        A = np.array([[T.vertices[0][0], T.vertices[1][0], T.vertices[2][0]],
                      [T.vertices[0][1], T.vertices[1][1], T.vertices[2][1]],
                      [1.0, 1.0, 1.0]])
        A_inv = np.linalg.inv(A)
        for j in range(3):
            dA = np.zeros((3, 3))
            dA[:, j] = np.array([T.vertices[j][0], T.vertices[j][1], 1.0])
            dw = -A_inv @ dA @ w
            grad_v[j] += dw[0] * grad_w[0] + dw[1] * grad_w[1] + dw[2] * grad_w[2]

    # Camera, light, and material gradients follow standard chain rule [G]
    # Sources do not provide explicit formulas for these components.
    return grad_v, grad_c, grad_n, grad_cam, grad_light, grad_mat
```

**Parameters:**
- Reflection model: Phong, Lambertian, or Spherical Harmonics [S1, unofficial].
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Zero Gradient for Occluded Geometry:** If a pixel's color is determined solely by a single triangle, the gradient with respect to vertices of other triangles is zero. This prevents optimization of occluded or background geometry [S1, unofficial].
- **Discrete Selection:** The derivative of pixel color with respect to vertex position is always zero for all pixels and vertices in the analytical formulation if the triangle selection does not change. This means analytical derivatives do not help optimize geometry when vertex movement changes which triangle is selected [S1, unofficial].
## Subtopics

### [DIB-R](6798-dib-r.md)
DIB-R is a differentiable rendering framework that computes analytical gradients for all pixels in an image by treating foreground rasterization as weighted interpolation of local vertex attributes and background rasterization as distance-based aggregation of global geometry. It solves the problem of non-differentiable standard rasterization by dividing pixels into foreground (covered by faces) and background (uncovered) regions, avoiding the blurriness of soft rasterizers and the vanishing gradients of hard rasterizers. Unlike [Neural 3D Mesh Renderer (NMR)](7042-neural-3d-mesh-renderer-nmr.md) which influences all pixels by all faces causing blurriness, DIB-R assigns each foreground pixel to the single closest face, matching the OpenGL pipeline while enabling gradient flow to occluded faces via the background channel.

### [Neural 3D Mesh Renderer (NMR)](7042-neural-3d-mesh-renderer-nmr.md)
Neural 3D Mesh Renderer (NMR) is a differentiable rendering method for 3D polygon meshes that enables end-to-end training via back-propagation by approximating the non-differentiable rasterization step. It solves the discontinuity problem of standard rasterization by replacing sudden visibility changes with linear interpolations, allowing gradients to flow from pixel colors to geometry vertices, textures, and lighting parameters. Unlike local gradient approximations such as OpenDR, NMR provides non-local gradients that allow pixels beyond the boundary to influence vertices, avoiding poor local minima. It is distinguished from siblings like SoftRas by retaining standard z-culling, which saves computation but prevents gradient flow to occluded triangles.

## Operating characteristics
Not given in the sources.
## Background
Not given in the sources.
## Sources
[S1] Differentiable Rendering: A Survey, https://doi.org/10.48550/arxiv.2006.12057, fetched 2026-10-26 (unofficial)
