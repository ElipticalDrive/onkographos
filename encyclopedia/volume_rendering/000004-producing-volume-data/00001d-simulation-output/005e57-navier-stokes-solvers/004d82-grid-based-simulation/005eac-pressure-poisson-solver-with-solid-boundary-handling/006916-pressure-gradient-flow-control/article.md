# Pressure Gradient Flow Control

Also called: External Pressure Controller, Pressure-based Fluid Flow

## Overview
Pressure Gradient Flow Control manipulates the direction of fluid surface flow by explicitly setting pressure values in Surface cells, causing fluid to move from high-pressure regions to low-pressure regions [S1, unofficial]. It is distinct from the Internal Pressure Controller, which adds internal pressure to existing pressures to influence bulk fluid behavior rather than defining the gradient direction for surface flow [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A grid/mesh where cells are classified as "Surface" or other types. A scalar pressure field defined on these cells [G].
*   **Output:** Modified velocity field or force vector applied to Surface cells to drive flow according to the pressure gradient [G].

**Data Structures:**
*   **Grid:** A structured grid where each cell has a type flag (`Surface`, `Solid`, `Fluid`) [G].
*   **Pressure Field:** A scalar array $P[i,j,k]$ aligned with the grid cells [G].

**Steps:**
1.  **Identify Surface Cells:** Iterate through the grid to identify all cells marked as `Surface` [G].
2.  **Assign Pressure Values:** Set the pressure value $P$ for each Surface cell. Higher values indicate regions the fluid should flow away from; lower values indicate regions the fluid should flow toward [S1, unofficial].
3.  **Compute Gradient:** Calculate the pressure gradient $\nabla P$ at each Surface cell using finite differences with neighbors:
    $$ \nabla P \approx \left( \frac{P_{i+1,j,k} - P_{i-1,j,k}}{2\Delta x}, \frac{P_{i,j+1,k} - P_{i,j-1,k}}{2\Delta y}, \frac{P_{i,j,k+1} - P_{i,j,k-1}}{2\Delta z} \right) $$
    Where $P_{i,j,k}$ is the pressure at cell $(i,j,k)$, and $\Delta x, \Delta y, \Delta z$ are the grid spacings [G].
4.  **Apply Force/Velocity:** Apply a force or velocity update proportional to the negative pressure gradient to drive flow from high to low pressure:
    $$ \mathbf{v}_{new} = \mathbf{v}_{old} - \alpha \nabla P $$
    Where $\mathbf{v}_{new}$ and $\mathbf{v}_{old}$ are the updated and previous velocity vectors, and $\alpha$ is a scaling factor [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_pressure_gradient_control(grid, pressure_field, velocity_field, dt, alpha):
    # Iterate over all cells marked as Surface [G]
    for cell in grid.surface_cells:
        # Compute pressure gradient using central differences [G]
        grad_p = (
            (pressure_field[cell.i+1, cell.j, cell.k] - pressure_field[cell.i-1, cell.j, cell.k]) / (2 * grid.dx),
            (pressure_field[cell.i, cell.j+1, cell.k] - pressure_field[cell.i, cell.j-1, cell.k]) / (2 * grid.dy),
            (pressure_field[cell.i, cell.j, cell.k+1] - pressure_field[cell.i, cell.j, cell.k-1]) / (2 * grid.dz)
        )
        # Update velocity proportional to negative gradient [G]
        velocity_field[cell.i, cell.j, cell.k] -= alpha * grad_p * dt
```

**Parameters:**
*   **Pressure Magnitude:** Controls the intensity of the flow. Typical values depend on the scale of the simulation [G].
*   **Scaling Factor ($\alpha$):** Controls how strongly the pressure gradient influences velocity [G].

**Edge Cases and Pitfalls:**
*   **Zero Gradient:** If pressure is uniform, no flow is induced [G].
*   **Discontinuities:** Sharp changes in pressure can cause numerical instability or unrealistic fluid behavior [G].

## Subtopics

### Surface Tension Controller
Affects surface cohesion by creating a small negative pressure in each Surface cell, causing bonding between cells to form droplets or sheeting effects [S1, unofficial]. It differs from Pressure Gradient Flow Control by focusing on inter-cell cohesion rather than directional flow [S1, unofficial].

### Animator Control Mechanism
A controller is a procedure that takes a function from the animator and uses that function on Navier-Stokes calculations to influence the animation outcome, bridging the gap between simulation logistics and aesthetic properties [S1, unofficial]. The control mechanism consists of a set of controllers and a set of user-defined functions, where the animator specifies which controller to implement and what it should do [S1, unofficial].

## Operating characteristics
Not given in the sources [G].

## Background
Originated in grid-based fluid and smoke animation systems that use explicit pressure controllers to bridge simulation logistics and aesthetic properties [S1, unofficial]. It belongs to a control mechanism comprising six controllers across three categories: initial value, boundary level, and higher level controllers [S1, unofficial].

## Sources
[S1] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
