# Level Set Water Representation

Also called: Level Set Method for Liquid Surface

## Overview
The Level Set Water Representation uses a signed distance field to track the interface between liquid and air in a 3D grid, enabling efficient fluid simulation and rendering on GPUs [S1, unofficial]. It distinguishes itself by explicitly defining the fluid domain for physics calculations based on the sign of the distance field, rather than merely representing static geometry [S1, unofficial]. It builds on the shared principles of [Analytic and Algebraic Methods](7913-analytic-and-algebraic-methods.md) [G]. It differs from [Signed Distance Field (SDF) Generation from Scanned Surfaces](854-signed-distance-field-sdf-generation-from-scanned-surfaces.md), [SDF-based Binary Voxelization](2402-sdf-based-binary-voxelization.md), [MeshIntegrator Integration](3630-meshintegrator-integration.md), and [Dense Volume SDF Generation](4499-dense-volume-sdf-generation.md) by tracking a dynamic fluid interface rather than static geometry or scanned meshes [S1, unofficial].

## How it works
**Inputs:**
- A 3D grid of cell centers [S1, unofficial].
- Fluid velocity field $\mathbf{u}$ [S1, unofficial].
- Initial level set function $\phi^0$ [S1, unofficial].

**Outputs:**
- Updated level set function $\phi^{n+1}$ representing the signed distance to the water surface [S1, unofficial].

**Data Structures:**
- **Level Set Texture/Array:** A 3D texture or array storing scalar values $\phi_{i,j,k}$ [S1, unofficial].
- **Layout:** Indexed by grid coordinates $(i, j, k)$ [S1, unofficial].
- **Value:** $\phi$ represents the shortest signed distance from the cell center to the zero set (water surface) [S1, unofficial].

**Classification:**
- If $\phi < 0$, the cell contains water [S1, unofficial].
- If $\phi \ge 0$, the cell contains air [S1, unofficial].
- The zero set ($\phi = 0$) defines the water-air interface [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Record the shortest signed distance $\phi$ from each cell center to the initial water surface [S1, unofficial].
2. **Domain Definition:** Use $\phi$ to define the simulation domain [S1, unofficial]. Assume air has a negligible effect on the liquid; do not perform simulation (pressure solve, external forces) where $\phi \ge 0$ [S1, unofficial]. In practice, set pressure outside the liquid to zero and modify pressure only in liquid cells ($\phi < 0$) [S1, unofficial].
3. **Advection:** Advect the level set field by the fluid velocity $\mathbf{u}$ [S1, unofficial].
4. **Reinitialization (Optional):** Periodically reinitialize the level set to ensure each cell stores the shortest distance to the zero set, though this is optional for real-time animation [S1, unofficial].
5. **Equilibrium Damping (Optional):** Blend advected level set values with a known equilibrium level set to force liquid toward static equilibrium when the pressure solve is under-converged [S1, unofficial].

**Formulas:**
- **Equilibrium Damping:** 
  $$\phi_{i,j,k}^{n+1} = \begin{cases} A(\phi^n)_{i,j,k} & \phi_{i,j,k}^{\infty} \geq 0 \\ (1-\beta)A(\phi^n)_{i,j,k} + \beta\phi_{i,j,k}^{\infty} & \phi_{i,j,k}^{\infty} < 0 \end{cases}$$
  where $A$ is the advection operator, $\beta \in [0, 1]$ is the damping parameter, $\phi^n$ is the current level set, and $\phi^{\infty}$ is the equilibrium level set (e.g., $y - h$ for water height $h$) [S1, unofficial].

**Parameters:**
- **Reinitialization Frequency:** Not specified in the sources [S1, unofficial].
- **Time Step ($dt$):** Not specified in the sources [S1, unofficial].
- **$\beta$:** Damping parameter controlling the amount of damping applied to the solution from advection. Range: $[0, 1]$. Larger values permit fewer solver iterations but decrease liveliness [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Advection does not preserve the distance field property, leading to inaccurate distances over time if not reinitialized [S1, unofficial].
- **Boundaries:** The method assumes air has a negligible effect. Forces like gravity are not applied outside the liquid ($\phi \ge 0$) [S1, unofficial].
- **Degenerate Input:** If the initial level set is not a signed distance field, the classification may be incorrect [G].
- **Damping Domain:** Damping is applied only where $\phi^{\infty} < 0$ [S1, unofficial]. This keeps splashes outside the equilibrium domain lively but can result in temporary volume gain [S1, unofficial].
- **Nonphysical Behavior:** This damping is a nonphysical hack; it fails in environments where the equilibrium level set is unknown beforehand (e.g., water in a bowl set at an arbitrary location) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trilinear_interpolate(field, x, y, z):
    I, J, K = len(field), len(field[0]), len(field[0][0])
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    ix = max(0, min(ix, I - 2))
    iy = max(0, min(iy, J - 2))
    iz = max(0, min(iz, K - 2))
    def lerp(a, b, t): return a + t * (b - a)
    c000 = field[ix][iy][iz]
    c100 = field[ix+1][iy][iz]
    c010 = field[ix][iy+1][iz]
    c110 = field[ix+1][iy+1][iz]
    c001 = field[ix][iy][iz+1]
    c101 = field[ix+1][iy][iz+1]
    c011 = field[ix][iy+1][iz+1]
    c111 = field[ix+1][iy+1][iz+1]
    return lerp(
        lerp(lerp(c000, c100, fx), lerp(c010, c110, fx), fy),
        lerp(lerp(c001, c101, fx), lerp(c011, c111, fx), fy),
        fz
    )

def advect_level_set(phi, velocity, dt, I, J, K):
    new_phi = [[[0.0] * K for _ in range(J)] for _ in range(I)]
    for i in range(I):
        for j in range(J):
            for k in range(K):
                x, y, z = i + 0.5, j + 0.5, k + 0.5
                x_prev = x - velocity[i][j][k][0] * dt
                y_prev = y - velocity[i][j][k][1] * dt
                z_prev = z - velocity[i][j][k][2] * dt
                new_phi[i][j][k] = trilinear_interpolate(phi, x_prev, y_prev, z_prev)
    return new_phi

def apply_equilibrium_damping(advected_phi, phi_inf, beta, I, J, K):
    damped_phi = [[[0.0] * K for _ in range(J)] for _ in range(I)]
    for i in range(I):
        for j in range(J):
            for k in range(K):
                if phi_inf[i][j][k] >= 0:
                    damped_phi[i][j][k] = advected_phi[i][j][k]
                else:
                    damped_phi[i][j][k] = (1 - beta) * advected_phi[i][j][k] + beta * phi_inf[i][j][k]
    return damped_phi

def level_set_water_step(phi, velocity, dt, phi_inf=None, beta=0.0, reinitialize=False):
    I, J, K = len(phi), len(phi[0]), len(phi[0][0])
    advected_phi = advect_level_set(phi, velocity, dt, I, J, K)
    if phi_inf is not None:
        phi = apply_equilibrium_damping(advected_phi, phi_inf, beta, I, J, K)
    else:
        phi = advected_phi
    if reinitialize:
        # Restore signed distance property via standard PDE reinitialization [G].
        # Not detailed in the sources.
        pass
    return phi
```

## Subtopics

### Equilibrium Level Set Damping
A technique to force liquid toward static equilibrium when the pressure solve is under-converged, preventing sinking through tank floors [S1, unofficial]. It blends advected level set values with a known equilibrium level set $\phi^{\infty}$ [S1, unofficial]. It differs from its parent by manipulating the level set directly to compensate for solver under-convergence rather than adjusting fluid dynamics [S1, unofficial]. It is chosen when computational budget limits pressure solver iterations and a static equilibrium state is known [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Computation time is constrained by the target frame rate and the resource requirements of other concurrent processes [S1, unofficial].
- **Memory Complexity:** Requires storing a 3D texture for $\phi$ [S1, unofficial].
- **Performance:** Well-suited for GPU implementation due to scalar value storage per cell [S1, unofficial].
- **Strengths:** Simple representation, efficient advection, clear domain definition for physics [S1, unofficial].
- **Limitations:** Requires reinitialization for accurate physics; damping hack is nonphysical and limited to known equilibrium states [S1, unofficial].
- **When to Use:** Real-time fluid simulation where visual quality is prioritized over physical accuracy, or when equilibrium states are known [S1, unofficial].
- **When Not to Use:** When precise volume conservation is critical, or in complex environments with unknown equilibrium states [S1, unofficial].

## Background
The level set method for liquid surface representation was popularized by Sethian (1999) and adapted for real-time fluid simulation in GPU-based frameworks [S1, unofficial].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
