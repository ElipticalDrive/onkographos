# Smart Seed Preparation

Also called: Seed Region Classification, Texture T_EXp Generation

## Overview
Smart Seed Preparation generates a preparation texture ($T_{EXp}$) that classifies mesh fragments into specific seed regions (Core, Halo, Contact) to guide subsequent line search algorithms for vector field visualization [S1]. It differs from basic voxelization by encoding semantic region data and permeability factors directly into texture channels, allowing for seamless stroke generation that prevents merging [S1].

## How it works
**Inputs:**
- Mesh $M$ with geometry and normals [S1].
- Vector field $\mathbf{k}$ defined on the mesh [S1].
- Grid cell size $c_s$ [S1].
- View vector $\mathbf{v}$ and camera parameters [S1].

**Outputs:**
- Preparation texture $T_{EXp}$ (RGB format) [S1].
  - Red channel ($R$): Stroke color/region ID [S1].
  - Green channel ($G$): Permeability factor $\rho$ [S1].
  - Blue channel ($B$): Not specified in the sources.

**Data Structures:**
- $T_{EXp}$: 2D texture mapping screen-space fragments to mesh properties [S1].

**Parameters:**
- $c_s$: Cell size, chosen dependent on field magnitude $F$ and mesh-to-camera distance [S1].
- $s_r$: Seed radius, set to $s_r = \frac{1}{4} c_s$ [S1].
- $\beta$: Contact region factor, set to $\beta = 1.8$ [S1].

**Steps:**
1. **Render Mesh:** Render mesh $M$ into $T_{EXp}$ using a fragment shader [S1].
2. **Project Geometry:** For each fragment with 3D location $\mathbf{p}$ and normal $\mathbf{n}$:
   - Project $\mathbf{p}$ based on its normal to get projected point $\mathbf{p}_0$ [S1].
   - Project the normalized vector $\mathbf{k}(\mathbf{p})$ onto the corresponding grid cell face to yield normalized vector $\mathbf{k}_0(\mathbf{p})$ [S1].
   - Let $\mathbf{c}$ be the center of the grid cell face [S1].
3. **Trimming Validation:**
   - Calculate intermediate points:
     $$ \mathbf{q}_1 = \mathbf{c} + \frac{s_r \cdot \mathbf{k}_0(\mathbf{p})}{4} $$
     $$ \mathbf{q}_2 = \mathbf{c} - \frac{s_r \cdot \mathbf{k}_0(\mathbf{p})}{4} $$
   - Calculate dot products:
     $$ d_1 = \langle \mathbf{k}_0(\mathbf{p}), \mathbf{q}_1 - \mathbf{p}_0 \rangle $$
     $$ d_2 = \langle \mathbf{k}_0(\mathbf{p}), \mathbf{q}_2 - \mathbf{p}_0 \rangle $$
   - If $d_1$ and $d_2$ have the same sign, the fragment is invalid and discarded [S1].
4. **Modify Seed Radius:**
   - Calculate modified seed radius $s_{rm}$ for faces turning away from the viewer:
     $$ s_{rm} = s_r (2 - |\langle \mathbf{v}, \mathbf{n} \rangle|) $$
     where $\mathbf{v}$ is the view vector and $\mathbf{n}$ is the normal [S1].
5. **Classify Region:**
   - Calculate distance $d = \|\mathbf{p}_0 - \mathbf{c}\|$ [S1].
   - Classify region $C \in \{\text{Core}, \text{Halo}, \text{Contact}\}$ based on $d$ and $s_r$:
     - **Core:** $d < \frac{1}{2} s_r$ [S1].
     - **Halo:** $\frac{1}{2} s_r \le d < s_r$ [S1].
     - **Contact:** $s_r \le d < \beta \cdot s_r$ [S1].
     - **Outside:** $d \ge \beta \cdot s_r$ [S1].
6. **Encode Channels:**
   - **Red Channel ($R$):** Core: $R = 0$ [S1]. Halo: $R = 0.6$ (typical value) [S1]. Contact: $R = 1$ (background color, no stroke) [S1].
   - **Green Channel ($G$):** Permeability factor $\rho$. Core/Halo: $\rho = 0$ [S1]. Contact:
     $$ \rho = \frac{\|\mathbf{p}_0 - \mathbf{c}\| - s_r}{s_r \cdot (\beta - s_r)} $$
     This creates a smooth gradient from the contact region edge to the halo edge [S1]. Outside: $\rho$ not explicitly defined, but $R=1$ implies no stroke [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def norm(a):
    return math.sqrt(a[0]**2 + a[1]**2 + a[2]**2)

def vec3(x, y, z):
    return (x, y, z)

def smart_seed_prepare(p, n, k_vec, c, cs, v):
    """
    Compute smart seed properties for a single fragment.
    Args:
        p: 3D tuple, fragment location.
        n: 3D tuple, fragment normal.
        k_vec: 3D tuple, vector field at fragment.
        c: 3D tuple, grid cell face center.
        cs: Float, cell size.
        v: 3D tuple, view vector.
    Returns:
        R: Float, red channel value.
        G: Float, green channel value (permeability).
        valid: Boolean, whether the fragment is valid.
    """
    sr = 0.25 * cs
    beta = 1.8
    
    # Project p onto the cell face plane (assumed through c with normal n)
    t = dot(c[0]-p[0], n[0]) + dot(c[1]-p[1], n[1]) + dot(c[2]-p[2], n[2])
    t = t / (n[0]**2 + n[1]**2 + n[2]**2)
    p0 = vec3(p[0] + t*n[0], p[1] + t*n[1], p[2] + t*n[2])
    
    # Project k onto the cell face and normalize
    k_proj = vec3(k_vec[0] - dot(k_vec, n)*n[0], 
                  k_vec[1] - dot(k_vec, n)*n[1], 
                  k_vec[2] - dot(k_vec, n)*n[2])
    k_norm = norm(k_proj)
    k0 = vec3(k_proj[0]/k_norm, k_proj[1]/k_norm, k_proj[2]/k_norm) if k_norm > 1e-9 else vec3(0,0,0)
    
    # Trimming validation
    q1 = vec3(c[0] + sr*k0[0]/4.0, c[1] + sr*k0[1]/4.0, c[2] + sr*k0[2]/4.0)
    q2 = vec3(c[0] - sr*k0[0]/4.0, c[1] - sr*k0[1]/4.0, c[2] - sr*k0[2]/4.0)
    
    d1 = dot(k0, vec3(q1[0]-p0[0], q1[1]-p0[1], q1[2]-p0[2]))
    d2 = dot(k0, vec3(q2[0]-p0[0], q2[1]-p0[1], q2[2]-p0[2]))
    
    if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
        return None, None, False
    
    # Modified seed radius
    srm = sr * (2.0 - abs(dot(v, n)))
    
    # Classification
    dist = norm(vec3(p0[0]-c[0], p0[1]-c[1], p0[2]-c[2]))
    
    if dist < 0.5 * sr:
        region = "Core"
    elif dist < sr:
        region = "Halo"
    elif dist < beta * sr:
        region = "Contact"
    else:
        region = "Outside"
        
    # Encoding
    if region == "Core":
        R, G = 0.0, 0.0
    elif region == "Halo":
        R, G = 0.6, 0.0
    elif region == "Contact":
        R, G = 1.0, (dist - sr) / (sr * (beta - sr))
    else:
        R, G = 1.0, 0.0
        
    return R, G, True
```

**Edge Cases and Pitfalls:**
- **Invalid Fragments:** If $d_1$ and $d_2$ have the same sign, the fragment is discarded [S1].
- **Precision:** The gradient for $\rho$ in the Contact region requires careful handling near the boundaries to avoid division by zero or NaNs [G].
- **View Vector:** The modified seed radius $s_{rm}$ depends on the view vector, requiring consistent camera state [S1].

## Operating characteristics
- **Strengths:** Prevents stroke merging via permeability factors; adapts to vector field direction via trimming [S1].
- **Limitations:** Requires rendering pass; dependent on camera position for $s_{rm}$ [S1].

## Background
Smart Seed Preparation was introduced in the Sline paper for seamless line illustration in biomedical visualization [S1]. It is part of a pipeline that includes line search and stroke generation [S1].

## Sources
[S1] Sline: Seamless Line Illustration for Interactive Biomedical Visualization, https://doi.org/10.2312/vcbm.20161281, fetched 2026-10-29
