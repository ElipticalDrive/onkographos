# Structured Grid Cell Generation

Also called: Quad Index Generation, Structured Grid Cell Vertex Index Generation, Vertex Index Generation, Wave Simulation Grid Update

## Overview
Generates the volume mesh (hexahedra or quads) for a structured grid, returning a list of vertex indices per cell in z-major order [S1, unofficial]. It provides the underlying vertex connectivity for structured grids [S1, unofficial]. Unlike triangle-based surface representations, this method explicitly defines volumetric cells (quads in 2D/1D slices, hexahedra in 3D) suitable for scalar field visualization or physical simulation [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Inputs**: Grid dimensions $dX, dY, dZ$ (number of vertices along each axis) [S1, unofficial].
- **Outputs**: `cellToVertices` array containing vertex indices per cell; `init_vertices` array containing vertex positions; optional simulation state arrays (`p`, `vx`, `vy`, `ax`, `ay`) for wave simulation [S1, unofficial][S2, unofficial].

**Data Structures**
- **Vertex Struct**:
  ```cpp
  struct Vertex {
      GLfloat x, y, z; // Position
      GLfloat r, g, b; // Color
  };
  ```
  [S2, unofficial]
- **Grid Dimensions**:
  - `GRIDW = 50`, `GRIDH = 50` [S2, unofficial].
  - Total vertices: `VERTEXNUM = GRIDW * GRIDH` [S2, unofficial].
  - Total quads: `QUADNUM = (GRIDW - 1) * (GRIDH - 1)` [S2, unofficial].
- **State Arrays** (for wave simulation):
  - `double p[GRIDW][GRIDH]` (pressure) [S2, unofficial].
  - `vx[GRIDW][GRIDH]`, `vy[GRIDW][GRIDH]` (velocities) [S2, unofficial].
  - `ax[GRIDW][GRIDH]`, `ay[GRIDW][GRIDH]` (accelerations) [S2, unofficial].
- **Cell Index Array**:
  - Size: `cx * cy * cz`, where `cx = max(1, dX-1)`, `cy = max(1, dY-1)`, `cz = max(1, dZ-1)` [S1, unofficial].
  - Layout: Z-major order [S1, unofficial].

**Index Formula**
The linear index for a vertex at $(x, y, z)$ is:
$$ idx(x, y, z) = x + y \cdot dX + z \cdot dX \cdot dY $$
[S1, unofficial]

**Steps**

1. **Memory Reservation**: Reserve memory for `cellToVertices` of size `cx * cy * cz` [S1, unofficial].
2. **Vertex Initialization**: Initialize vertex positions in `init_vertices`:
   $$ x = \frac{x_{idx} - GRIDW/2}{GRIDW/2} $$
   $$ y = \frac{y_{idx} - GRIDH/2}{GRIDH/2} $$
   $$ z = 0 $$
   [S2, unofficial]
3. **Vertex Color Initialization**:
   - Red: $1.0$ if `(x % 4 < 2) ^ (y % 4 < 2)` is false, else $0.0$ [S2, unofficial].
   - Green: $y / GRIDH$ [S2, unofficial].
   - Blue: $1 - (x / GRIDW + y / GRIDH) / 2$ [S2, unofficial].
   [S2, unofficial]
4. **Cell Generation**:
   - **If 3D ($dZ > 1$)**: Iterate $z$ from $0$ to $dZ-2$, $y$ from $0$ to $dY-2$, $x$ from $0$ to $dX-2$ [S1, unofficial]. Construct a hexahedron with 8 vertices: bottom face ($z$) indices $i_0..i_3$, top face ($z+1$) indices $i_4..i_7$ [S1, unofficial].
   - **If 2D ($dZ == 1$)**: Iterate $y$ from $0$ to $dY-2$, $x$ from $0$ to $dX-2$ [S1, unofficial]. Construct a quad with 4 vertices at $z=0$ [S1, unofficial]. Indices are $y \cdot GRIDW + x$, $y \cdot GRIDW + x + 1$, $(y+1) \cdot GRIDW + x + 1$, $(y+1) \cdot GRIDW + x$ [S2, unofficial].
   - **If 1D Strip ($dY == 1$)**: Iterate $z$ from $0$ to $dZ-2$, $x$ from $0$ to $dX-2$ [S1, unofficial]. Construct a quad with 4 vertices at $y=0$ [S1, unofficial].
   - **If 1D Line ($dX == 1$)**: Iterate $z$ from $0$ to $dZ-2$, $y$ from $0$ to $dY-2$ [S1, unofficial]. Construct a quad with 4 vertices at $x=0$ [S1, unofficial].
5. **Wave Simulation Initialization** (Optional, if `init_grid` is called):
   - If distance $d$ from center $< 0.1 \cdot (GRIDW/2)$:
     $$ p[x][y] = -\cos\left(\frac{d \cdot 10.0 \cdot \pi}{GRIDW \cdot 4}\right) \cdot 100.0 $$
     Else $0.0$. Velocities initialized to $0$ [S2, unofficial].
6. **Wave Simulation Update** (Optional, if `adjust_grid`/`calc_grid` is called):
   - Update vertex Z: `vertex[pos].z = p[x][y] / 50.0` [S2, unofficial].
   - Calculate accelerations:
     $$ ax[x][y] = p[x][y] - p[(x+1) \% GRIDW][y] $$
     $$ ay[x][y] = p[x][y] - p[x][(y+1) \% GRIDH] $$
     [S2, unofficial]
   - Update velocities:
     $$ vx[x][y] += ax[x][y] \cdot time\_step $$
     $$ vy[x][y] += ay[x][y] \cdot time\_step $$
     [S2, unofficial]
   - Update pressure:
     $$ p[x][y] += (vx[x-1][y] - vx[x][y] + vy[x][y-1] - vy[x][y]) \cdot time\_step $$
     Loop bounds: $x$ from $1$ to $GRIDW-1$, $y$ from $1$ to $GRIDH-1$ [S2, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def generate_structured_grid_cells(dX, dY, dZ, GRIDW=50, GRIDH=50, time_step=0.01):
    # 1. Memory Reservation
    cx = max(1, dX - 1)
    cy = max(1, dY - 1)
    cz = max(1, dZ - 1)
    cell_to_vertices = [0] * (cx * cy * cz)
    
    # 2. Vertex Initialization
    init_vertices = []
    for z in range(dZ):
        for y in range(dY):
            for x_idx in range(dX):
                vx = (x_idx - GRIDW / 2) / (GRIDW / 2)
                vy = (y - GRIDH / 2) / (GRIDH / 2)
                vz = 0.0
                
                # 3. Vertex Color Initialization
                xor_result = (x_idx % 4 < 2) ^ (y % 4 < 2)
                r = 1.0 if not xor_result else 0.0
                g = y / GRIDH
                b = 1.0 - (x_idx / GRIDW + y / GRIDH) / 2.0
                
                init_vertices.append({'x': vx, 'y': vy, 'z': vz, 'r': r, 'g': g, 'b': b})

    # 4. Cell Generation
    cell_idx = 0
    if dZ > 1:
        # 3D Hexahedra
        for z in range(dZ - 1):
            for y in range(dY - 1):
                for x in range(dX - 1):
                    i0 = x + y * dX + z * dX * dY
                    i1 = (x + 1) + y * dX + z * dX * dY
                    i2 = (x + 1) + (y + 1) * dX + z * dX * dY
                    i3 = x + (y + 1) * dX + z * dX * dY
                    i4 = x + y * dX + (z + 1) * dX * dY
                    i5 = (x + 1) + y * dX + (z + 1) * dX * dY
                    i6 = (x + 1) + (y + 1) * dX + (z + 1) * dX * dY
                    i7 = x + (y + 1) * dX + (z + 1) * dX * dY
                    cell_to_vertices[cell_idx * 8 : cell_idx * 8 + 8] = [i0, i1, i2, i3, i4, i5, i6, i7]
                    cell_idx += 1
    elif dZ == 1:
        # 2D Quads
        for y in range(dY - 1):
            for x in range(dX - 1):
                i0 = y * GRIDW + x
                i1 = y * GRIDW + x + 1
                i2 = (y + 1) * GRIDW + x + 1
                i3 = (y + 1) * GRIDW + x
                cell_to_vertices[cell_idx * 4 : cell_idx * 4 + 4] = [i0, i1, i2, i3]
                cell_idx += 1
                
    if dY == 1 and dZ > 1:
        # 1D Strip (Quads in XZ plane)
        for z in range(dZ - 1):
            for x in range(dX - 1):
                i0 = x + 0 * dX + z * dX * dY
                i1 = (x + 1) + 0 * dX + z * dX * dY
                i2 = (x + 1) + 0 * dX + (z + 1) * dX * dY
                i3 = x + 0 * dX + (z + 1) * dX * dY
                cell_to_vertices[cell_idx * 4 : cell_idx * 4 + 4] = [i0, i1, i2, i3]
                cell_idx += 1
                
    if dX == 1 and dZ > 1:
        # 1D Line (Quads in YZ plane)
        for z in range(dZ - 1):
            for y in range(dY - 1):
                i0 = 0 + y * dX + z * dX * dY
                i1 = 0 + (y + 1) * dX + z * dX * dY
                i2 = 0 + (y + 1) * dX + (z + 1) * dX * dY
                i3 = 0 + y * dX + (z + 1) * dX * dY
                cell_to_vertices[cell_idx * 4 : cell_idx * 4 + 4] = [i0, i1, i2, i3]
                cell_idx += 1

    # 5. Wave Simulation Initialization (Optional)
    p = [[0.0 for _ in range(GRIDH)] for _ in range(GRIDW)]
    vx = [[0.0 for _ in range(GRIDH)] for _ in range(GRIDW)]
    vy = [[0.0 for _ in range(GRIDH)] for _ in range(GRIDW)]
    
    center_x = GRIDW / 2
    center_y = GRIDH / 2
    for x in range(GRIDW):
        for y in range(GRIDH):
            d = math.sqrt((x - center_x)**2 + (y - center_y)**2)
            if d < 0.1 * (GRIDW / 2):
                p[x][y] = -math.cos((d * 10.0 * math.pi) / (GRIDW * 4)) * 100.0
            else:
                p[x][y] = 0.0

    return init_vertices, cell_to_vertices, p, vx, vy

def update_wave_simulation(p, vx, vy, GRIDW, GRIDH, time_step):
    # 6. Wave Simulation Update
    ax = [[0.0 for _ in range(GRIDH)] for _ in range(GRIDW)]
    ay = [[0.0 for _ in range(GRIDH)] for _ in range(GRIDW)]
    
    for x in range(GRIDW):
        for y in range(GRIDH):
            ax[x][y] = p[x][y] - p[(x + 1) % GRIDW][y]
            ay[x][y] = p[x][y] - p[x][(y + 1) % GRIDH]
            
    for x in range(GRIDW):
        for y in range(GRIDH):
            vx[x][y] += ax[x][y] * time_step
            vy[x][y] += ay[x][y] * time_step
            
    for x in range(1, GRIDW):
        for y in range(1, GRIDH):
            p[x][y] += (vx[x - 1][y] - vx[x][y] + vy[x][y - 1] - vy[x][y]) * time_step
            
    return p, vx, vy
```

**Edge Cases and Pitfalls**
- **Boundaries**: The pressure update loop excludes boundaries ($x=0, x=GRIDW-1, y=0, y=GRIDH-1$), leaving them unchanged [S2, unofficial]. Acceleration calculations use modulo arithmetic for boundary wrapping in the x and y directions for the pressure difference, but the pressure update itself does not wrap [S2, unofficial].
- **Degenerate Input**: If $dX=1, dY=1, dZ=1$, no cells are generated [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(dX \cdot dY \cdot dZ)$ for cell generation [S1, unofficial]. Wave simulation update is $O(GRIDW \cdot GRIDH)$ per step [S2, unofficial].
- **Memory Complexity**: $O(dX \cdot dY \cdot dZ)$ for cell indices [S1, unofficial]. $O(GRIDW \cdot GRIDH)$ for simulation state [S2, unofficial].
- **Strengths**: Simple indexing scheme; suitable for structured volume data [S1, unofficial].
- **Limitations**: Fixed grid structure; not adaptive [S1, unofficial].
- **When to use**: Not given in the sources.
- **When not to use**: For unstructured or adaptive meshes [S1, unofficial].

## Background
The method provides the foundational connectivity for subsequent triangle list generation and wave simulation updates [S1, unofficial][S2, unofficial].

## Sources
[S1] thermeng/SciRender, https://github.com/thermeng/SciRender, fetched 2026-10-26 (unofficial)
[S2] YDancer/sdfRendering, https://github.com/YDancer/sdfRendering, fetched 2026-11-03 (unofficial)
