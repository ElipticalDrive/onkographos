# Rusinkiewicz Coordinate BRDF Evaluation

Also called: BSDF Neural Network Parameterization, Local Frame BRDF, Rusinkiewicz BRDF

## Overview
This method evaluates a learned Bidirectional Reflectance Distribution Function (BRDF) by transforming view and light directions into a local coordinate frame aligned with the surface normal, converting them to Rusinkiewicz coordinates, and querying a neural network [S1, unofficial][S2]. It solves the problem of efficiently parameterizing complex anisotropic or isotropic reflectance properties in neural inverse rendering by leveraging the geometric symmetries of the half-vector and difference vector parameterization [S2]. It sets itself apart from siblings like [TensoRF Feature Decoding Architecture](8181-tensorf-feature-decoding-architecture.md) by explicitly using the Rusinkiewicz parameterization ($\hat{\mathbf{h}}, \hat{\mathbf{d}}$) rather than raw directions or spherical harmonics of raw directions, and from [Reflectance NeRF](14040-reflectance-nerf.md) by integrating this specific local-frame transformation into the neural decoding step [S2].

## How it works
**Inputs:**
*   Surface normal $\hat{\mathbf{n}}$ (world space, unit vector) [S2].
*   Outgoing view direction $\hat{\omega}_o$ (world space, unit vector, often denoted as `pts2c`) [S1, unofficial][S2].
*   Incoming light direction $\hat{\omega}_i$ (world space, unit vector, often denoted as `pts2l`) [S1, unofficial][S2].
*   BRDF latent code $Z$ (tensor of shape $[N, z\_dim]$ or broadcastable to light count) [S1, unofficial].
*   Albedo $C_{albedo}$ (RGB color) [S1, unofficial].
*   Embedder function $E(\cdot)$ (e.g., Spherical Harmonics up to degree 4) [S2].
*   Neural network $h(\cdot)$ (MLP decoder) [S2].

**Outputs:**
*   BRDF value $f_r$ (RGB) [S1, unofficial].

**Data Structures:**
*   Local Frame Matrix $F(\hat{\mathbf{n}})$: A $3 \times 3$ rotation matrix where rows are the tangent, bitangent, and normal vectors [S2].
*   Rusinkiewicz Coordinates: A 3D vector representing the direction in the local frame, derived from $\hat{\mathbf{h}}$ and $\hat{\mathbf{d}}$ [S1, unofficial].
*   Input Tensor to Network: Shape $[N, 3 + z\_dim]$ (or higher if full SH coefficients are used), where the first dimensions are the embedded Rusinkiewicz coordinates and the remaining $z\_dim$ dimensions are the latent code $Z$ [S1, unofficial][S2].

**Steps:**

1.  **Construct Local Shading Frame:**
    Compute the tangent vector $T$ and the local frame matrix $F(\hat{\mathbf{n}})$ [S2]:
    $$ T = [0, 0, 1]^\top \times \hat{\mathbf{n}} $$
    $$ F(\hat{\mathbf{n}}) = [T, \hat{\mathbf{n}} \times T, \hat{\mathbf{n}}]^\top $$
    If $T$ is near zero (normal parallel to $[0,0,1]$), a fallback reference vector (e.g., $[1,0,0]$) must be used [G].

2.  **Transform Directions to Local Frame:**
    Transform the outgoing view direction $\hat{\omega}_o$ and incoming light direction $\hat{\omega}_i$ into the local frame defined by $F(\hat{\mathbf{n}})$ [S1, unofficial][S2]:
    $$ \hat{\omega}_o^{\text{local}} = F(\hat{\mathbf{n}}) \hat{\omega}_o $$
    $$ \hat{\omega}_i^{\text{local}} = F(\hat{\mathbf{n}}) \hat{\omega}_i $$
    In implementation, this is performed via matrix multiplication or `einsum` operations [S1, unofficial].

3.  **Compute Halfway and Difference Vectors:**
    Calculate the halfway vector $\hat{\mathbf{h}}$ in the local frame [S2]:
    $$ \hat{\mathbf{h}} = F(\hat{\mathbf{n}}) \frac{\hat{\omega}_i + \hat{\omega}_o}{\|\hat{\omega}_i + \hat{\omega}_o\|_2} $$
    Calculate the difference vector $\hat{\mathbf{d}}$ by rotating $\hat{\omega}_i^{\text{local}}$ into the frame defined by $\hat{\mathbf{h}}$ [S2]:
    $$ \hat{\mathbf{d}} = F(\hat{\mathbf{h}}) \hat{\omega}_i^{\text{local}} $$
    Where $F(\hat{\mathbf{h}})$ is constructed identically to $F(\hat{\mathbf{n}})$ using $\hat{\mathbf{h}}$ as the up vector [G].

4.  **Encode Directions:**
    Encode the directions $\hat{\mathbf{h}}$ and $\hat{\mathbf{d}}$ using spherical harmonics up to degree 4 [S2]. Let $E(\hat{\mathbf{h}}, \hat{\mathbf{d}})$ be the concatenated feature vector [S2].

5.  **Prepare Network Input:**
    Concatenate the encoded directions with the BRDF latent code $Z$ [S1, unofficial][S2]:
    $$ \text{input} = \text{concat}(E(\hat{\mathbf{h}}, \hat{\mathbf{d}}), Z) $$
    The shape is $[N, 3 + z\_dim]$ if the embedder outputs a 3D vector, or higher if using full SH coefficients [S1, unofficial].

6.  **Query Neural Network:**
    Pass the input through the neural network $h$ to get the specular component [S1, unofficial][S2]:
    $$ \text{spec} = h(\text{input}) $$

7.  **Handle Backlit Directions:**
    Mask out directions where the light is behind the surface [S1, unofficial]. Compute the cosine of the angle between the light direction and the normal in the local frame [S1, unofficial]:
    $$ \cos = \hat{\omega}_i^{\text{local}} \cdot [0, 0, 1]^\top $$
    If $\cos \le 0$, the specular contribution is masked to zero [S1, unofficial].

8.  **Combine with Lambertian Term:**
    The final BRDF value is the sum of the specular output and a Lambertian diffuse term [S1, unofficial]:
    $$ f_r = \frac{C_{albedo}}{\pi} + \text{spec} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rusinkiewicz_brdf_eval(normal, omega_o, omega_i, albedo, z_latent, embedder, brdf_net):
    """
    Evaluate BRDF using Rusinkiewicz coordinates.
    
    Args:
        normal: [N, 3] surface normals in world space.
        omega_o: [N, 3] outgoing view directions in world space.
        omega_i: [N, 3] incoming light directions in world space.
        albedo: [N, 3] albedo colors.
        z_latent: [N, z_dim] BRDF latent codes.
        embedder: Function to embed directions (e.g., SH degree 4).
        brdf_net: Neural network MLP.
        
    Returns:
        brdf: [N, 3] final BRDF values.
    """
    # Standard vector operations (framework-agnostic)
    def cross(a, b): return np.cross(a, b, axis=-1)
    def dot(a, b): return np.sum(a * b, axis=-1, keepdims=True)
    def normalize(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
    def matmul(R, v): return np.einsum('...ij,...j->...i', R, v)
    def stack(arrays, axis=-2): return np.stack(arrays, axis=axis)
    def concat(arrays, axis=-1): return np.concatenate(arrays, axis=axis)
    def where(condition, x, y): return np.where(condition, x, y)

    # 1. Construct Local Shading Frame F(n)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    T = cross(ref, normal)
    # [G] Fallback if normal is parallel to ref
    mask_parallel = np.linalg.norm(T, axis=-1, keepdims=True) < 1e-6
    T = where(mask_parallel, cross(np.array([1.0, 0.0, 0.0], dtype=np.float32), normal), T)
    T = normalize(T)
    bitangent = normalize(cross(normal, T))
    
    # F(n) rows are T, bitangent, normal
    R_local = stack([T, bitangent, normal], axis=-2)
    
    # 2. Transform directions to local frame
    omega_o_local = matmul(R_local, omega_o)
    omega_i_local = matmul(R_local, omega_i)
    
    # 3. Compute Halfway Vector h
    sum_dir = omega_o_local + omega_i_local
    h_local = normalize(sum_dir)
    
    # 4. Compute Difference Vector d
    T_h = cross(ref, h_local)
    T_h = normalize(T_h)
    bitangent_h = normalize(cross(h_local, T_h))
    R_h = stack([T_h, bitangent_h, h_local], axis=-2)
    d_local = matmul(R_h, omega_i_local)
    
    # 5. Encode directions
    feat_h = embedder(h_local)
    feat_d = embedder(d_local)
    rusink_feat = concat([feat_h, feat_d], axis=-1)
    
    # 6. Prepare input & Query Network
    input_tensor = concat([rusink_feat, z_latent], axis=-1)
    spec = brdf_net(input_tensor)
    
    # 7. Handle backlit directions (cos = omega_i_local dot [0,0,1])
    cos = omega_i_local[:, 2]
    front_lit = cos > 0
    spec = where(front_lit, spec, 0.0)
    
    # 8. Combine with Lambertian term
    brdf = albedo / np.pi + spec
    
    return brdf
```

**Parameters:**
*   $z\_dim$: Dimension of the BRDF latent code $Z$. Typical values depend on scene complexity, often 16-64 [S1, unofficial].
*   SH Degree: 4 is used for encoding [S2].

**Edge Cases and Pitfalls:**
*   **Degenerate Normal:** If the surface normal is parallel to the reference vector $[0,0,1]$, the tangent $T$ becomes zero. A fallback reference vector (e.g., $[1,0,0]$) must be used [G].
*   **Zero Sum Direction:** If $\hat{\omega}_i = -\hat{\omega}_o$, the halfway vector is undefined. Clamp the norm to a small epsilon (e.g., $10^{-8}$) [G].
*   **Backlit Faces:** Directions where $\cos \le 0$ must be masked to prevent incorrect specular contributions [S1, unofficial].

## Subtopics

### Local Frame Construction
Constructs a rotation matrix aligning the surface normal to the local up-axis [S2]. Sets it apart by providing a consistent coordinate system for BRDF parameterization regardless of world orientation [G]. Choose when rendering anisotropic materials requiring consistent tangent-space alignment [G]. Link: [Local Frame BRDF](8139-neural-brdf-and-geometry-decoding.md#local-frame-brdf).

### Halfway/Difference Parameterization
Represents incoming and outgoing directions using the halfway vector and the incoming direction rotated into the halfway frame [S2]. Sets it apart by exploiting BRDF symmetry around the halfway vector, reducing dimensionality compared to raw angles [G]. Choose for smooth interpolation of complex specular lobes [G]. Link: [Rusinkiewicz Parameterization](8139-neural-brdf-and-geometry-decoding.md#rusinkiewicz-parameterization).

## Operating characteristics
*   **Time Complexity:** Dominated by the neural network evaluation $O(N \cdot (3 + z\_dim) \cdot W)$, where $W$ is the network width [G]. The coordinate transformation is $O(N)$ [G].
*   **Memory Complexity:** $O(N \cdot z\_dim)$ for storing latents, plus $O(N)$ for directions [G].
*   **Strengths:** Physically motivated parameterization leads to smoother interpolation and better generalization [G]. Handles anisotropy naturally [G].
*   **Limitations:** Requires accurate normals [G]. Degenerate cases need handling [G].
*   **When to use:** When rendering materials with complex anisotropic reflections or when training data includes varied viewing angles [G].
*   **When not to use:** For simple isotropic diffuse materials where a Lambertian term suffices [G].

## Background
The Rusinkiewicz parameterization was introduced by Szymon Rusinkiewicz in "Half-Angle Lights" [34], providing a compact representation for BRDFs using the halfway and difference vectors [S2]. This method was adopted in neural inverse rendering, specifically in "Neural Microfacet Fields for Inverse Rendering" [S2], to parameterize the neural shading network. It builds on the idea that BRDFs are often symmetric around the halfway vector [G].

## Sources
[S1] ziyc/L-Tracing, https://github.com/ziyc/L-Tracing, fetched 2026-10-26 (unofficial)
[S2] Neural Microfacet Fields for Inverse Rendering, https://doi.org/10.1109/iccv51070.2023.00044, fetched 2026-10-26
