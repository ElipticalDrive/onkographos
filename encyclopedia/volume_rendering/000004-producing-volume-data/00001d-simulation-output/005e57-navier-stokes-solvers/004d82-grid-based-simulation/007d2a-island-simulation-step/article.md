# Island Simulation Step
## Overview
The Island Simulation Step is a complete per-island simulation routine that advances the fluid state for a single island slot within a volumetric world simulation [S1, unofficial]. It integrates rasterization of solid geometry, density and velocity injection, advection, pressure projection via Jacobi iteration, density correction, and volume writing into a single sequence [S1, unofficial]. It differs from general grid-based solvers by encapsulating the full lifecycle of an island's contribution, including explicit mass renormalization and volume commitment, into one atomic pass [S1, unofficial].
## How it works
The method operates on a structured 3D grid associated with a specific island slot [S1, unofficial]. It processes a fixed sequence of 19 kernel computations to advance the state from time $t$ to $t + dt$ [S1, unofficial].
**Inputs and Outputs:**
* **Inputs:** Solid geometry (for rasterization), source density and velocity fields, simulation parameters (viscosity, pressure iterations), and the current state of the island's velocity, pressure, and density fields [S1, unofficial].
* **Outputs:** Updated velocity field $\mathbf{u}$, updated density field $\rho$, and the committed volumetric data for rendering [S1, unofficial].
**Data Structures:**
The implementation relies on a kernel registry `k` and a compute runner `r` [S1, unofficial]. The specific kernel names are opaque identifiers for shader programs or compute kernels [S1, unofficial]. The state fields typically include velocity, pressure, density, and scratch buffers for divergence and curl calculations [S1, unofficial].
**Parameters:**
* `jacobiEvenIters`: The number of Jacobi iterations for the pressure solve. It is calculated as `Math.ceil(preset.pressureIters / 2) * 2` to ensure an even number of iterations [S1, unofficial].
**Step-by-Step Procedure:**
1. **Rasterize Solid Geometry:** Compute the intersection of solid geometry with the grid to determine solid voxels [S1, unofficial].
2. **Inject Density:** Add initial or source density to the grid [S1, unofficial].
3. **Compute Downsampled Mass:** Calculate the total mass for conservation renormalization by downsampling and summing the current mass [S1, unofficial].
4. **Inject Velocity:** Inject velocity components from sources or boundary conditions [S1, unofficial].
5. **Advect Velocity:** Transport the velocity field using semi-Lagrangian tracing [S1, unofficial].
6. **Compute Curl:** Calculate the curl of the velocity field [S1, unofficial].
7. **Apply Forces:** Apply external forces to the velocity field [S1, unofficial].
8. **Compute Divergence (Scratch):** Compute the divergence of the tentative velocity field into a scratch buffer [S1, unofficial].
9. **Clear Pressure Field:** Reset the pressure field to zero or previous state before the solve [S1, unofficial].
10. **Jacobi Iteration Loop:** Solve the Poisson equation for pressure using Jacobi iteration. The loop runs for `jacobiEvenIters / 2` pairs of updates [S1, unofficial].
11. **Project Velocity:** Execute projection kernels to enforce incompressibility [S1, unofficial].
12. **Density Forward:** Advect the density field forward in time [S1, unofficial].
13. **Density Reverse:** Perform a reverse pass for density [S1, unofficial].
14. **Density Correction:** Apply corrections to the density field [S1, unofficial].
15. **Downsample Mass Till:** Continue downsampling mass for renormalization checks [S1, unofficial].
16. **Sum Mass Post:** Sum the post-simulation mass for comparison with pre-simulation mass [S1, unofficial].
17. **Commit Density:** Finalize the density field, applying mass conservation renormalization if necessary [S1, unofficial].
18. **Write Volume:** Write the current state to the output volume buffer for rendering [S1, unofficial].
19. **Light March (Optional):** If lighting flags are enabled, perform a light marching pass for volumetric lighting effects [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def island_simulation_step(r, k, flags, jacobiEvenIters):
    # r: compute runner executing kernels
    # k: registry of kernel identifiers (iterables for injectVel, advect, forces, project)
    # flags: boolean configuration object
    # jacobiEvenIters: even integer iteration count for pressure solve
    r.compute(k.rasterize)
    r.compute(k.injectDensity)
    r.compute(k.downMass)
    r.compute(k.sumMassPre)
    for n in k.injectVel:
        r.compute(n)
    for n in k.advect:
        r.compute(n)
    r.compute(k.curl)
    for n in k.forces:
        r.compute(n)
    r.compute(k.divScratch)
    r.compute(k.clearP)
    for i in range(jacobiEvenIters // 2):
        r.compute(k.jacobi01)
        r.compute(k.jacobi10)
    for n in k.project:
        r.compute(n)
    r.compute(k.densFwd)
    r.compute(k.densRev)
    r.compute(k.densCorr)
    r.compute(k.downMassTil)
    r.compute(k.sumMassPost)
    r.compute(k.densCommit)
    r.compute(k.writeVolume)
    if flags.light:
        r.compute(k.light)
```
**Edge Cases and Pitfalls:**
* **Precision:** The codebase guards against division by zero in related packet calculations using `Math.max(norm, 1e-6)`, indicating that near-zero norms must be handled to prevent NaN propagation [S1, unofficial].
* **Mass Conservation:** The explicit mass computation steps (`downMass`, `sumMassPre`, `sumMassPost`) indicate that mass conservation is a critical concern [S1, unofficial].
## Operating characteristics
* **Time Complexity:** Not given in the sources. [S1, unofficial]
* **Memory Complexity:** Not given in the sources. [S1, unofficial]
* **Measured Performance:** Not given in the sources. [S1, unofficial]
* **Scaling:** Not given in the sources. [S1, unofficial]
* **Strengths:** Not given in the sources. [S1, unofficial]
* **Limitations:** Not given in the sources. [S1, unofficial]
* **When to Use:** Not given in the sources. [S1, unofficial]
* **When Not to Use:** Not given in the sources. [S1, unofficial]
## Background
The Island Simulation Step originates from the `volumetric-world` project by Glavin001, an unofficial implementation of volumetric fluid simulation techniques [S1, unofficial]. It is designed to handle the simulation of discrete volumetric entities within a larger world context, providing a structured approach to advancing each entity's state [S1, unofficial].
## Sources
[S1] Glavin001/volumetric-world, https://github.com/Glavin001/volumetric-world, fetched 2026-11-08 (unofficial)
