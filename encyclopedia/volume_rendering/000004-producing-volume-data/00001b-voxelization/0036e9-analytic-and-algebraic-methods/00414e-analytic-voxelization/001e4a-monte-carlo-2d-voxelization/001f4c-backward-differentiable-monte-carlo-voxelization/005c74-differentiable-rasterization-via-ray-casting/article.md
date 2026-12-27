# Differentiable Rasterization via Ray Casting

Also called: CUDA rasterize kernel, voxel2mesh rasterization

## Overview
This method converts a triangle mesh into a 3D voxel volume by casting random rays from voxel centers to the top plane of the bounding box, enabling gradient-based optimization of mesh geometry from voxel supervision [S1, unofficial]. It differs from standard rasterization by providing a backward pass that computes gradients with respect to vertex positions, allowing the mesh to be refined to match a target voxel occupancy [S1, unofficial]. Unlike [Backward Differentiable Monte Carlo Voxelization](1997-backward-differentiable-monte-carlo-voxelization.md), which relies on Monte Carlo sampling for the backward pass, this method uses a deterministic ray-casting forward pass with a specialized geometric gradient approximation for the backward pass [S1, unofficial].

## How it works
**Inputs:**
- Mesh defined by vertices $V \in \mathbb{R}^{N \times 3}$ and faces $F \in \mathbb{R}^{M \times 3}$ (indices into $V$) [S1, unofficial].
- Voxel grid dimensions $W, H, D$ (width, height, depth) [S1, unofficial].
- Bounding box depth $D$ (used for gradient scaling) [S1, unofficial].

**Outputs:**
- Voxel occupancy volume $Vol \in \{0, 1\}^{D \times H \times W}$ [S1, unofficial].
- Gradients $\frac{\partial \text{Loss}}{\partial V}$ with respect to vertex positions [S1, unofficial].

**Data Structures:**
- `Vol[z][y][x]`: Integer (0 or 1) indicating voxel occupancy [S1, unofficial].
- `grad_V`: Array storing gradients for each vertex [S1, unofficial].

**Parameters:**
- `diag`: Scaling factor $1.732 \cdot D$, approximating the diagonal of the voxel grid [S1, unofficial].
- `border_intersection`: Counter for ambiguous ray intersections [S1, unofficial].

**Steps:**
1. **Forward Pass (Occupancy):** For each voxel at coordinates $(x, y, z)$, initialize a random number generator state with seed $S = H \cdot W \cdot z + W \cdot y + x$ [S1, unofficial]. Generate a random point $P_1$ on the top plane ($z=D$) with $P_1.x = W \cdot \text{uniform}(S)$ and $P_1.y = H \cdot \text{uniform}(S)$ [S1, unofficial]. Set ray origin $P_0 = (x, y, z)$ [S1, unofficial]. Initialize counters `face_intersection = 0` and `border_intersection = 0` [S1, unofficial]. Iterate over all faces: compute edge vectors $u = V_1 - V_0$, $v = V_2 - V_0$, and normal $n = \text{cross}(u, v)$ [S1, unofficial]. Compute ray direction $dir = P_1 - P_0$ and vector $w_0 = P_0 - V_0$ [S1, unofficial]. Calculate $a = -\text{dot}(n, w_0)$ and $b = \text{dot}(n, dir)$ [S1, unofficial]. If $|b| < 10^{-8}$, skip (ray parallel to face) [S1, unofficial]. Calculate intersection distance $r = a / b$ [S1, unofficial]. If $r < 0$, skip (intersection behind ray origin) [S1, unofficial]. Compute intersection point $I = P_0 + r \cdot dir$ [S1, unofficial]. Check if $I$ is inside triangle $V_0 V_1 V_2$ using barycentric coordinates: $uu = \text{dot}(u, u)$, $vv = \text{dot}(v, v)$, $uv = \text{dot}(u, v)$ [S1, unofficial]. Compute $w = I - V_0$, $wu = \text{dot}(w, u)$, $wv = \text{dot}(w, v)$ [S1, unofficial]. Calculate $d = uv^2 - uu \cdot vv$ [S1, unofficial]. Compute $s = \frac{uv \cdot wv - vv \cdot wu}{d}$ and $t = \frac{uv \cdot wu - uu \cdot wv}{d}$ [S1, unofficial]. If $s < 0$ or $s > 1$ or $t < 0$ or $s + t > 1$, skip [S1, unofficial]. If $s == 0$ or $t == 0$ or $s + t == 1$, increment `border_intersection` [S1, unofficial]. Otherwise, increment `face_intersection` [S1, unofficial]. After checking all faces, if `border_intersection > 0`, restart the ray for this voxel [S1, unofficial]. If `face_intersection` is odd, set $Vol[z][y][x] = 1$ (inside); else set $0$ (outside) [S1, unofficial].
2. **Backward Pass (Gradients):** For each voxel $(x, y, z)$, retrieve $voxel = Vol[z][y][x]$ and $grad\_voxel = \frac{\partial \text{Loss}}{\partial Vol[z][y][x]}$ [S1, unofficial]. Compute diagonal scaling factor $diag = 1.732 \cdot D$ [S1, unofficial]. For each face with vertices $V_0, V_1, V_2$, compute gradients for each vertex using `compute_grad` [S1, unofficial]. In `compute_grad` for vertex $V_2$ (relative to ray origin $P$ and other vertices $V_0, V_1$), define plane through $P, V_0, V_1$ and compute normal $n = \text{cross}(V_0 - P, V_1 - P)$ [S1, unofficial]. For each axis $axis \in \{x, y, z\}$, calculate potential shifted position $V_2^{shifted}$ by intersecting the plane with a line parallel to the axis passing through $V_2$ [S1, unofficial]. Example for $x$-axis shift: $V_2^{shifted}_x = -\frac{n_y V_2.y + n_z V_2.z}{n_x}$, $V_2^{shifted}_y = V_2.y$, $V_2^{shifted}_z = V_2.z$ (similar formulas apply for $y$ and $z$ shifts) [S1, unofficial]. Check if $V_2^{shifted}$ lies on the face triangle $V_0, V_1, V_2^{shifted}$ using `P_is_on_face` [S1, unofficial]. The check solves $a(V_0 - V_2^{shifted}) + b(V_1 - V_2^{shifted}) = P - V_2^{shifted}$ for coefficients $a, b$ [S1, unofficial]. If $n_{axis} \neq 0$ and the shift is non-zero and `P_is_on_face` returns true, update gradient: $\text{grad}_{V2}[axis] = -\text{grad}_{\text{voxel}} \cdot \frac{|V_2^{shifted} - V_2|}{\text{diag}}$ if the sign of the shift relative to the voxel boundary matches the gradient direction (i.e., $d \cdot \text{grad}_{\text{voxel}} < 0$ for outside voxels, $> 0$ for inside), where $d = V_2^{shifted} - V_2$ [S1, unofficial]. Else gradient contribution for this axis is 0 [S1, unofficial].

**Formulas:**
- Barycentric coordinate check for point $I$ inside triangle defined by $V_0, V_1, V_2$: $s = \frac{uv \cdot wv - vv \cdot wu}{uv^2 - uu \cdot vv}$, $t = \frac{uv \cdot wu - uu \cdot wv}{uv^2 - uu \cdot vv}$, where $u=V_1-V_0$, $v=V_2-V_0$, $w=I-V_0$, $uu=u\cdot u$, $vv=v\cdot v$, $uv=u\cdot v$, $wu=w\cdot u$, $wv=w\cdot v$ [S1, unofficial]. Point is inside if $s \ge 0, t \ge 0, s+t \le 1$ [S1, unofficial].
- Gradient update rule for a vertex component: $\text{grad}_{V2} = -\text{grad}_{\text{voxel}} \cdot \frac{|V2_{\text{shifted}} - V2|}{\text{diag}}$ if the sign of the shift relative to the voxel boundary matches the gradient direction (i.e., $d \cdot \text{grad}_{\text{voxel}} < 0$ for outside voxels, $> 0$ for inside), where $d = V2_{\text{shifted}} - V2$ and $\text{diag} = 1.732 \cdot D$ [S1, unofficial].

**Pitfalls:**
- **Border Intersections:** If the ray intersects any triangle edge or vertex, the `border_intersection` counter increments [S1, unofficial]. If this counter is $> 0$ after checking all faces, the voxel result is discarded and the ray is re-cast to avoid ambiguity [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def uniform():
    return random.random()

def forward_pass(mesh_vertices, mesh_faces, W, H, D):
    Vol = [[[[0 for _ in range(W)] for _ in range(H)] for _ in range(D)]]
    for z in range(D):
        for y in range(H):
            for x in range(W):
                seed = H * W * z + W * y + x
                border = True
                while border:
                    border = False
                    u1 = uniform()
                    u2 = uniform()
                    P1 = (W * u1, H * u2, D)
                    P0 = (x, y, z)
                    dir_vec = (P1[0]-P0[0], P1[1]-P0[1], P1[2]-P0[2])
                    face_count = 0
                    for face in mesh_faces:
                        V0 = mesh_vertices[face[0]]
                        V1 = mesh_vertices[face[1]]
                        V2 = mesh_vertices[face[2]]
                        u = (V1[0]-V0[0], V1[1]-V0[1], V1[2]-V0[2])
                        v = (V2[0]-V0[0], V2[1]-V0[1], V2[2]-V0[2])
                        n = cross(u, v)
                        w0 = (P0[0]-V0[0], P0[1]-V0[1], P0[2]-V0[2])
                        a = -dot(n, w0)
                        b = dot(n, dir_vec)
                        if abs(b) < 1e-8:
                            continue
                        r = a / b
                        if r < 0:
                            continue
                        I = (P0[0]+r*dir_vec[0], P0[1]+r*dir_vec[1], P0[2]+r*dir_vec[2])
                        w = (I[0]-V0[0], I[1]-V0[1], I[2]-V0[2])
                        uu = dot(u, u)
                        vv = dot(v, v)
                        uv = dot(u, v)
                        wu = dot(w, u)
                        wv = dot(w, v)
                        d = uv * uv - uu * vv
                        s = (uv * wv - vv * wu) / d
                        t = (uv * wu - uu * wv) / d
                        if s < 0 or s > 1 or t < 0 or s + t > 1:
                            continue
                        if s == 0 or t == 0 or s + t == 1:
                            border = True
                            break
                        face_count += 1
                    if border:
                        continue
                Vol[z][y][x] = 1 if (face_count % 2 == 1) else 0
    return Vol

def backward_pass(Vol, grad_Vol, mesh_vertices, mesh_faces, W, H, D):
    grad_V = [[0.0, 0.0, 0.0] for _ in range(len(mesh_vertices))]
    diag = 1.732 * D
    for z in range(D):
        for y in range(H):
            for x in range(W):
                voxel_val = Vol[z][y][x]
                g_vox = grad_Vol[z][y][x]
                P0 = (x, y, z)
                for face in mesh_faces:
                    V0 = mesh_vertices[face[0]]
                    V1 = mesh_vertices[face[1]]
                    V2 = mesh_vertices[face[2]]
                    vertices = [V0, V1, V2]
                    for vi_idx in range(3):
                        Vi = vertices[vi_idx]
                        others = [vertices[j] for j in range(3) if j != vi_idx]
                        Vp, Vq = others[0], others[1]
                        n = cross((Vp[0]-P0[0], Vp[1]-P0[1], Vp[2]-P0[2]), (Vq[0]-P0[0], Vq[1]-P0[1], Vq[2]-P0[2]))
                        for axis in range(3):
                            if n[axis] == 0:
                                continue
                            shifted = list(Vi)
                            shifted[axis] = -(n[(axis+1)%3]*Vi[(axis+1)%3] + n[(axis+2)%3]*Vi[(axis+2)%3]) / n[axis]
                            e1 = (Vp[0]-shifted[0], Vp[1]-shifted[1], Vp[2]-shifted[2])
                            e2 = (Vq[0]-shifted[0], Vq[1]-shifted[1], Vq[2]-shifted[2])
                            w = (P0[0]-shifted[0], P0[1]-shifted[1], P0[2]-shifted[2])
                            uu = dot(e1, e1)
                            vv = dot(e2, e2)
                            uv = dot(e1, e2)
                            wu = dot(w, e1)
                            wv = dot(w, e2)
                            d_denom = uv*uv - uu*vv
                            if abs(d_denom) < 1e-12:
                                continue
                            sa = (uv*wv - vv*wu) / d_denom
                            sb = (uv*wu - uu*wv) / d_denom
                            if sa >= 0 and sb >= 0 and sa + sb <= 1:
                                d_shift = shifted[axis] - Vi[axis]
                                if (voxel_val == 0 and d_shift * g_vox < 0) or (voxel_val == 1 and d_shift * g_vox > 0):
                                    grad_V[face[vi_idx]][axis] -= g_vox * abs(d_shift) / diag
    return grad_V
```

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Performance:** Performance depends heavily on the number of faces and voxel resolution [S1, unofficial].
- **Strengths:** Provides differentiable mesh optimization from voxel supervision and handles complex geometries via ray casting [S1, unofficial].
- **Limitations:** Stochastic nature requires careful seed management for reproducibility and border intersection handling adds complexity [S1, unofficial].
- **When to use:** When optimizing mesh geometry to match a target voxel volume is required [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
This method is part of the Voxel2Mesh framework, which aims to generate meshes from voxel data using deep learning [S1, unofficial]. It was introduced in the context of differentiable rendering for 3D shape optimization [S1, unofficial].

## Sources
[S1] cvlab-epfl/voxel2mesh, https://github.com/cvlab-epfl/voxel2mesh, fetched 2026-10-27 (unofficial)
