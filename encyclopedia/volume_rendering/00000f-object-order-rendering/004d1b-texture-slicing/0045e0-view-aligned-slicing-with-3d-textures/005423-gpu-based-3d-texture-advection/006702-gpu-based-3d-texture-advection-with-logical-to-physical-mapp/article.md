# GPU-based 3D Texture Advection with Logical-to-Physical Mapping

Also called: 2D texture-based implementation, 3D GPU-based texture advection, Semi-Lagrangian 3D Texture Advection

## Overview
This method visualizes unsteady 3D flow by advecting a property field $\rho(x,t)$ along a vector field $v(x,t)$ using a semi-Lagrangian approach, implemented on GPUs by mapping logical 3D grid memory to physical 2D texture memory to avoid slow 3D texture updates [S1]. It sets itself apart from its parent [GPU-based 3D Texture Advection](15149-gpu-based-3d-texture-advection.md) by replacing expensive 3D texture read/write operations with efficient 2D texture operations, and from its sibling [Texture Advection](18803-texture-advection.md) by explicitly defining the logical-to-physical coordinate mapping required to simulate 3D advection on 2D hardware [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A uniform 3D grid representing the property field $\rho$ and the vector field $v$ at time $t$, with logical coordinates $x = (x, y, z)$ [S1].
*   **Output:** The updated property field $\rho$ at time $t + \Delta t$, stored in physical 2D texture memory [S1].

**Data Structures:**
*   **Logical Memory:** A uniform 3D grid with coordinates $x = (x, y, z)$ [S1].
*   **Physical Memory:** A 2D uniform grid represented by one or more 2D textures with coordinates $u = (u, v)$ [S1].
*   **Tile Mapping:** A slice of constant $z$ in logical memory corresponds to a tile in physical memory [S1]. Tiles are positioned in row-first order [S1]. If the 3D domain exceeds the maximum size of a single 2D texture, multiple 2D textures are used, labeled by an integer index $i_{tex}$ [S1].
*   **Borders:** A one-texel-wide border is added around each tile in physical memory to prevent erroneous influence from neighboring tiles during bilinear interpolation [S1].

**Mapping Function:**
The mapping from logical to physical memory is defined as $\Phi : (x, y, z) \mapsto ((u, v); i_{tex})$ [S1]. This is decomposed into:
$$ \Phi : (x, y, z) \mapsto (u_0 + u_{local}; i_{tex}) $$
where:
*   $u_0 = \Phi^0_u(z)$ is the origin of the tile in physical memory [S1].
*   $i_{tex} = \Phi^0_{i_{tex}}(z)$ is the texture index for the tile [S1].
*   $u_{local} = (s_x x, s_y y)$ are the local coordinates within the tile [S1].
*   $s_x, s_y$ are scaling factors accounting for the different relative sizes of texels in logical and physical memory [S1].
*   $\Phi^0$ maps the logical $z$ value to the tile origin and texture index, typically implemented via a lookup table or dependent texture lookup [S1].

**Algorithm Steps:**
1.  **Initialize:** Set up physical 2D textures, ensuring each tile has a one-texel-wide border [S1].
2.  **Iterate Slices:** For each slice $z$ in the logical 3D domain:
    a.  Determine the corresponding tile origin $u_0$, texture index $i_{tex}$, and local scaling $s_x, s_y$ using $\Phi^0$ [S1].
    b.  Render a quadrilateral representing the 2D subset of the full 3D domain (the current slice) into the physical 2D texture, restricting the viewport to the corresponding subregion [S1].
    c.  In the fragment program, for each fragment (representing a grid point in the current slice):
        i.  Compute the backward position $x_{prev}$ using first-order Euler integration:
            $$ x_{prev} = x(t) - \Delta t v(x(t), t) $$
            where $x(t)$ is the current logical position, $\Delta t$ is the time step, and $v$ is the vector field at $x(t)$ and $t$ [S1].
        ii. Map $x_{prev}$ to physical coordinates using $\Phi$ [S1].
        iii. Determine the two closest tiles along the $z$-axis in physical memory that contain the $z$-coordinate of $x_{prev}$ [S1].
        iv. Map the $x_{prev}, y_{prev}$ coordinates to local coordinates within the two tiles:
            $$ u_{local,1} = (s_x x_{prev}, s_y y_{prev}) $$
            $$ u_{local,2} = (s_x x_{prev}, s_y y_{prev}) $$
            (Note: $s_x, s_y$ are constant for the slice, but may vary if the mapping $\Phi^0$ changes with $z$ [S1]).
        v.  Perform bilinear interpolation in the first tile at $u_{local,1}$ to get value $\rho_1$ [S1].
        vi. Perform bilinear interpolation in the second tile at $u_{local,2}$ to get value $\rho_2$ [S1].
        vii. Perform linear interpolation between $\rho_1$ and $\rho_2$ based on the relative position of $z_{prev}$ between the two tiles to get $\rho(x_{prev}, t - \Delta t)$ [S1].
        viii. Write $\rho(x_{prev}, t - \Delta t)$ to the current fragment's position in the physical texture; write access is restricted to grid points (single texels) and does not need interpolation [S1].
3.  **Boundary Handling:** Use different fragment programs for boundary tiles (near the boundary between two physical textures) and internal tiles [S1]. Boundary tiles may require sampling from multiple 2D textures, while internal tiles only sample from one [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def advect_3d_to_2d(rho_old, v, dt, Phi0, s_x, s_y, tile_w, tile_h):
    # rho_old: list of 2D arrays representing physical textures
    # v: callable returning (vx, vy, vz) for logical (x, y, z)
    # Phi0: list mapping logical z -> (u0_u, u0_v, i_tex)
    # s_x, s_y: scaling factors for logical x,y to physical u,v
    # tile_w, tile_h: dimensions of a logical slice in grid units
    # Returns: rho_new (list of 2D arrays)
    
    rho_new = [[row[:] for row in tex] for tex in rho_old]
    Nz = len(Phi0)
    
    for z in range(Nz):
        u0_u, u0_v, i_tex = Phi0[z]
        
        # Iterate over logical grid points in the current slice
        for x in range(tile_w):
            for y in range(tile_h):
                # Current logical position
                x_curr, y_curr, z_curr = float(x), float(y), float(z)
                
                # Backward Euler integration
                vx, vy, vz = v(x_curr, y_curr, z_curr)
                x_prev = x_curr - dt * vx
                y_prev = y_curr - dt * vy
                z_prev = z_curr - dt * vz
                
                # Find bounding logical z slices for trilinear interpolation
                z_floor = max(0.0, min(float(Nz - 1), floor(z_prev)))
                z_ceil = max(0.0, min(float(Nz - 1), ceil(z_prev)))
                
                # Get tile info for bounding slices
                u0_u_f, u0_v_f, i_tex_f = Phi0[int(z_floor)]
                u0_u_c, u0_v_c, i_tex_c = Phi0[int(z_ceil)]
                
                # Local coordinates in each tile
                u_loc_f = (s_x * x_prev, s_y * y_prev)
                u_loc_c = (s_x * x_prev, s_y * y_prev)
                
                # Physical coordinates for sampling
                p_f = (u0_u_f + u_loc_f[0], u0_v_f + u_loc_f[1])
                p_c = (u0_u_c + u_loc_c[0], u0_v_c + u_loc_c[1])
                
                # Bilinear interpolation in each tile
                rho_f = bilinear(rho_old[i_tex_f], p_f[0], p_f[1])
                rho_c = bilinear(rho_old[i_tex_c], p_c[0], p_c[1])
                
                # Linear interpolation along z
                weight = (z_prev - z_floor) / (z_ceil - z_floor) if z_ceil != z_floor else 0.0
                rho_prev = lerp(rho_f, rho_c, weight)
                
                # Write to current fragment's physical position (grid points only)
                p_curr = (u0_u + s_x * x_curr, u0_v + s_y * y_curr)
                idx_u, idx_v = int(round(p_curr[0])), int(round(p_curr[1]))
                rho_new[i_tex][idx_v][idx_u] = rho_prev
                
    return rho_new

def bilinear(tex, u, v):
    u0, v0 = floor(u), floor(v)
    u1, v1 = u0 + 1, v0 + 1
    w_u, w_v = u - u0, v - v0
    c00 = tex[v0][u0]
    c10 = tex[v0][u1]
    c01 = tex[v1][u0]
    c11 = tex[v1][u1]
    top = lerp(c00, c10, w_u)
    bot = lerp(c01, c11, w_u)
    return lerp(top, bot, w_v)

def lerp(a, b, t):
    return a + t * (b - a)
```

**Parameters:**
*   $\Delta t$: The physical time step, which corresponds directly to the step size in computational (texture) space [S1].
*   $s_x, s_y$: Scaling factors that take into account the different relative sizes of texels in logical and physical memory [S1].
*   $v_{max}$: The maximum velocity of the data set. The maximum difference vector for the backward lookup is bounded by $\Delta t v_{max}$ [S1].

**Edge Cases and Pitfalls:**
*   **Trilinear Interpolation Boundaries:** Trilinear interpolation requires handling tile boundaries [S1]. A one-texel-wide border is added around each tile to avoid erroneous influence by neighboring tiles during bilinear interpolation [S1].
*   **Multiple Textures:** If the 3D domain is large, multiple 2D textures are used [S1]. The mapping $\Phi$ must correctly identify which texture to sample from for the backward lookup [S1]. Multiple 2D textures are only required in tiles close to the boundary between two physical textures because the backward lookup distance is bounded by $\Delta t v_{max}$ [S1].
*   **Write Access:** Write access is restricted to grid points (single texels) and does not need interpolation [S1]. This simplifies the write operation but requires careful mapping of logical grid points to physical texel centers [S1].

## Subtopics

### [2D Texture-Based Advection with Volumetric Illumination](19825-2d-texture-based-advection-with-volumetric-illumination.md)
This method provides an interactive technique for the dense texture-based visualization of unsteady 3D flow by achieving efficient 3D texture advection through the mapping of logical 3D memory to physical 2D memory. It sets itself apart from its sibling [2D Texture-Based Advection with Tile Reordering](19839-2d-texture-based-advection-with-tile-reordering.md) by utilizing a generic volumetric importance function to modify the transfer function, thereby addressing clutter and occlusion by emphasizing important flow regions and reducing visual complexity in less interesting parts. Unlike the parent [GPU-based 3D Texture Advection with Logical-to-Physical Mapping](19774-gpu-based-3d-texture-advection-with-logical-to-physical-mapp.md) which focuses on the general mapping strategy, this specific implementation integrates volumetric illumination and particle injection schemes directly into the 2D texture pipeline to optimize for real-time performance on specific hardware architectures.

### [2D Texture-Based Advection with Tile Reordering](19839-2d-texture-based-advection-with-tile-reordering.md)
A method for advecting particle traces in 3D unsteady flow using a single 2D texture on the GPU, avoiding the need for multiple copies of volume data or 3D textures by reordering the stacking direction dynamically. It sets itself apart from its parent [GPU-based 3D Texture Advection with Logical-to-Physical Mapping](19774-gpu-based-3d-texture-advection-with-logical-to-physical-mapp.md) by dynamically changing the stacking axis during advection to maintain visual quality, whereas the parent uses a fixed logical-to-physical mapping. It differs from its sibling [2D Texture-Based Advection with Volumetric Illumination](19825-2d-texture-based-advection-with-volumetric-illumination.md) by focusing specifically on the advection mechanism and memory layout rather than the illumination integration.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Measured Performance:** Not given in the sources. [S1]
*   **Scaling:** Not given in the sources. [S1]
*   **Strengths:** Fast read and write access to physical memory, independent of GPU architecture, because it uses 2D textures instead of 3D textures [S1]. 2D textures support efficient bilinear resampling and extremely fast write access via render-to-texture functionality [S1].
*   **Limitations:** Requires careful management of the logical-to-physical mapping, especially when multiple 2D textures are needed [S1]. Trilinear interpolation is more complex to implement than bilinear interpolation [S1].
*   **When to Use:** When visualizing unsteady 3D flow on GPUs where 3D texture updates are slow or unsupported [S1].
*   **When Not to Use:** Not given in the sources.

## Background
This method was presented by Daniel Weiskopf, Tobias Schafhitzel, and Thomas Ertl from the Institute of Visualization and Interactive Systems, University of Stuttgart, in the paper "Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow" [S1]. The paper was published in 2005 [S1]. The method addresses the computational efficiency of 3D texture advection on GPUs by mapping logical 3D grid structures to physical 2D textures [S1].

## Sources
[S1] Real-Time Advection and Volumetric Illumination for the Visualization of 3D Unsteady Flow, https://doi.org/10.2312/vissym/eurovis05/013-020, fetched 2026-10-30
