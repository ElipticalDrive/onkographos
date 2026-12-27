# Boundary Handling

Also called: Clamping at Boundaries, Open Boundary Handling

## Overview
Boundary handling defines how a simulation or rendering process treats data access at the edges of a discrete volume grid [S1]. It solves the problem of undefined values when sampling neighbors or advecting particles outside the computational domain [G]. This method employs "open" boundaries where edge values are preserved via clamping, allowing the simulation to interact with an infinite, static exterior [S1].

## How it works
The implementation depends on whether the context is differentiable fluid reconstruction (clamping) or explicit GPU kernel dispatch (enforcement) [S1][S2, unofficial].

### Inputs and Outputs
- **Input**: A 3D grid of values (density $\rho$, velocity $\mathbf{u}$, or scalar fields) with dimensions $W \times H \times D$ [S1][S2, unofficial].
- **Output**: The same grid, modified such that boundary conditions are satisfied [S1][S2, unofficial].

### Data Structures
- **Grid**: A 1D array or texture representing the 3D volume. Indices $i, j, k$ map to $x, y, z$ [G].
- **Bounds**: The grid limits are $[0, W-1]$, $[0, H-1]$, $[0, D-1]$ [G].

### Steps

#### Variant 1: Clamping for Advection (Open Boundaries)
Used in differentiable fluid reconstruction where velocities at boundaries are not constrained [S1].

1. **Advection Lookup**: When computing the new state at position $\mathbf{x}$ by sampling the previous state at $\mathbf{x} - \mathbf{u}\Delta t$:
   - If the sample coordinate falls within $[0, W-1] \times [0, H-1] \times [0, D-1]$, perform tri-linear interpolation [S1].
   - If the sample coordinate falls outside these bounds, clamp the coordinate to the nearest boundary value. For example, if $x_{sample} < 0$, use $x=0$; if $x_{sample} \ge W$, use $x=W-1$ [S1].
2. **Gradient Accumulation**: During back-propagation, gradients are accumulated at the boundaries corresponding to the clamped values [S1].

#### Variant 2: Explicit Boundary Condition Enforcement
Used in GPU-based stable fluid solvers to enforce conditions on domain faces [S2, unofficial]. This is executed in three passes for XY, YZ, and ZX planes [S2, unofficial].

1. **Initialize Kernels**: Identify compute kernels for boundary setting: `SetBoundsX`, `SetBoundsY`, `SetBoundsXY`, `SetBoundsYZ`, `SetBoundsZX` [S2, unofficial].
2. **Execute Passes**:
   - **X-Boundary**: Dispatch `SetBoundsX` kernel. Input texture is `_XIn`, output is `_XOut` [S2, unofficial].
   - **Y-Boundary**: Dispatch `SetBoundsY` kernel. Input texture is `_XIn`, output is `_XOut` [S2, unofficial].
   - **XY Boundary**: Dispatch `SetBoundsXY` kernel [S2, unofficial].
     - First dispatch: `_XIn` as `outTexture`, `_XOut` as `inTexture` [S2, unofficial]. Thread groups: `_setBoundsXYThreadGroups` [S2, unofficial].
     - Second dispatch: `_XIn` as `inTexture`, `_XOut` as `outTexture` [S2, unofficial].
   - **YZ Boundary**: Dispatch `SetBoundsYZ` kernel [S2, unofficial].
     - First dispatch: `_XIn` as `outTexture`, `_XOut` as `inTexture` [S2, unofficial]. Thread groups: `_setBoundsYZThreadGroups` [S2, unofficial].
     - Second dispatch: `_XIn` as `inTexture`, `_XOut` as `outTexture` [S2, unofficial].
   - **ZX Boundary**: Dispatch `SetBoundsZX` kernel [S2, unofficial].
     - First dispatch: `_XIn` as `outTexture`, `_XOut` as `inTexture` [S2, unofficial]. Thread groups: `_setBoundsZXThreadGroups` [S2, unofficial].
     - Second dispatch: `_XIn` as `inTexture`, `_XOut` as `outTexture` [S2, unofficial].

### Pseudocode (Clamping Variant)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def advect_with_clamping(field, velocity, dt, width, height, depth):
    """
    Advects field using velocity with open boundary clamping.
    """
    new_field = [[[0.0 for _ in range(depth)] for _ in range(height)] for _ in range(width)]
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                # Backtrace position
                bx = x - velocity[x][y][z][0] * dt
                by = y - velocity[x][y][z][1] * dt
                bz = z - velocity[x][y][z][2] * dt
                
                # Clamp coordinates to grid bounds [0, N-1]
                cx = max(0, min(bx, width - 1))
                cy = max(0, min(by, height - 1))
                cz = max(0, min(bz, depth - 1))
                
                # Tri-linear interpolation at clamped position
                new_field[x][y][z] = trilinear_interpolate(field, cx, cy, cz, width, height, depth)
    return new_field

def trilinear_interpolate(field, x, y, z, width, height, depth):
    """Standard tri-linear interpolation at integer or fractional coordinates."""
    ix, fx = int(x), x - int(x)
    iy, fy = int(y), y - int(y)
    iz, fz = int(z), z - int(z)
    ix = max(0, min(ix, width - 2))
    iy = max(0, min(iy, height - 2))
    iz = max(0, min(iz, depth - 2))
    c000 = field[ix][iy][iz]
    c100 = field[ix+1][iy][iz]
    c010 = field[ix][iy+1][iz]
    c110 = field[ix+1][iy+1][iz]
    c001 = field[ix][iy][iz+1]
    c101 = field[ix+1][iy][iz+1]
    c011 = field[ix][iy+1][iz+1]
    c111 = field[ix+1][iy+1][iz+1]
    return (c000*(1-fx)*(1-fy)*(1-fz) + c100*fx*(1-fy)*(1-fz) +
            c010*(1-fx)*fy*(1-fz) + c110*fx*fy*(1-fz) +
            c001*(1-fx)*(1-fy)*fz + c101*fx*(1-fy)*fz +
            c011*(1-fx)*fy*fz + c111*fx*fy*fz)
```

### Parameters
- **Clamping Mode**: "Open" (preserve edge values) [S1].
- **Interpolation**: Tri-linear [S1].

### Edge Cases and Pitfalls
- **Precision**: Clamping can introduce discontinuities in gradients at the boundary if not handled carefully during back-propagation [S1].
- **Degenerate Input**: If the entire volume is empty or uniform, clamping ensures no NaNs propagate from out-of-bounds reads [G].

## Subtopics

### Boundary Condition Enforcement
A specific implementation strategy used in GPU-based stable fluid solvers where boundary conditions are explicitly enforced via dedicated compute kernels dispatched for each axis and plane combination (XY, YZ, ZX) [S2, unofficial]. It differs from simple clamping by using structured kernel launches to modify texture data directly on the GPU, ensuring that specific boundary types are applied to the faces of the simulation domain [S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ for clamping, where $N$ is the number of voxels, as it involves a single pass over the grid during advection [G]. For explicit enforcement, it involves multiple kernel dispatches proportional to the surface area of the domain boundaries [S2, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary memory for clamping (just coordinate storage) [G]. Explicit enforcement may require ping-pong buffers (`_XIn`, `_XOut`) doubling the memory footprint for the boundary pass [S2, unofficial].
- **Strengths**: Simple to implement; prevents simulation blow-up from out-of-bounds access; preserves mass/energy at boundaries in open systems [S1].
- **Limitations**: Can create artificial reflections or stagnation at boundaries if not designed for open flow; gradients may be inaccurate at the very edge pixels [S1].
- **When to use**: When simulating fluids or fields in a bounded container where the exterior is static or irrelevant, and periodicity is not desired [S1].

## Background
The concept of open boundaries with clamping is prevalent in differentiable fluid reconstruction and neural rendering, where gradients must flow back through the advection step without artificial constraints on velocity at the edges [S1]. Explicit boundary enforcement kernels are common in GPU-based real-time fluid simulations, such as those based on the Stable Fluids algorithm, where performance requires explicit handling of domain faces via compute shaders [S2, unofficial].

## Sources
[S1] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
[S2] matthiasbroske/GPUStableFluids, https://github.com/matthiasbroske/GPUStableFluids, fetched 2026-11-16 (unofficial)
