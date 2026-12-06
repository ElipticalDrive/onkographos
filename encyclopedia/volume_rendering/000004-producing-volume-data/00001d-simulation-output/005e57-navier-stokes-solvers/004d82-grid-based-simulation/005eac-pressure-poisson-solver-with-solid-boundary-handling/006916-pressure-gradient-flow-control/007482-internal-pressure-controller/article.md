# Internal Pressure Controller
## Overview
The Internal Pressure Controller adds internal pressure values to existing pressures within a grid-based fluid simulation to direct fluid flow, creating effects such as explosions, splashes, and air bubbles [S1, unofficial]. Unlike the External Pressure Controller, which manipulates surface cell pressures to control surface flow direction, the Internal Pressure Controller modifies the pressure field internally to influence the bulk fluid behavior [S1, unofficial].
## How it works
The method operates on a grid mesh where cells are labeled as Surface, Fluid, or Obstacle [S1, unofficial]. The controller identifies cells designated for internal pressure application and adds a specified pressure value to the existing pressure field at those locations [S1, unofficial]. It directs fluid flow by adding internal pressure to already existing pressures, creating effects such as explosions, splashes, and air bubbles [S1, unofficial].

Inputs:
- Grid mesh data structure containing cell labels (Surface, Fluid, Obstacle) [S1, unofficial].
- Existing pressure field values for each cell [S1, unofficial].
- Target cells for pressure application [S1, unofficial].
- Pressure magnitude to add [S1, unofficial].

Outputs:
- Updated pressure field with added internal pressures [S1, unofficial].

Data Structures:
- Grid mesh: A 3D array where each cell contains a label and physical properties (pressure, velocity) [G].
- Pressure field: A 3D array of scalar values representing pressure at each cell [G].

Steps:
1. Identify cells in the grid mesh that are labeled as Surface or designated for internal pressure application [S1, unofficial].
2. For each identified cell, add the specified internal pressure value to the existing pressure value at that cell [S1, unofficial].
3. The modified pressure field is then used in the subsequent pressure Poisson solver step to compute the velocity field, ensuring incompressibility [G].
4. The resulting pressure gradients drive fluid flow, creating the desired effects (explosions, splashes, etc.) [S1, unofficial].

Formulas:
Not given in the sources.

Parameters:
- Pressure magnitude: The amount of pressure to add to each target cell. Not given in the sources.

Edge cases and pitfalls:
Not given in the sources.

Pseudocode:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_internal_pressure(grid, pressure_field, target_cells, pressure_magnitude):
    """
    Adds internal pressure to existing pressures in the grid.
    
    Args:
        grid: Grid mesh data structure with cell labels.
        pressure_field: 3D array of existing pressure values.
        target_cells: List of cell indices or coordinates to apply pressure.
        pressure_magnitude: Scalar value to add to each target cell.
    """
    for cell in target_cells:
        pressure_field[cell] += pressure_magnitude
    return pressure_field
```
## Subtopics

### Basic Property Controller
The Basic Property Controller sets basic fluid properties including density, viscosity, body forces, and obstacle friction to produce effects like hardening, melting, and mixing [S1, unofficial]. It differs from the Internal Pressure Controller by modifying physical properties rather than pressure values directly [S1, unofficial]. Choose this controller when you need to alter fluid material properties rather than just flow direction [S1, unofficial].

## Operating characteristics
The Internal Pressure Controller is a higher-level controller that can create interesting effects such as explosions, splashes, and air bubbles [S1, unofficial]. It is similar to the External Pressure Controller in that it can direct fluid flow, but it is different in that it adds internal pressure to already existing pressures [S1, unofficial]. The method is ideal for creating explosions or animating objects moving within the fluid [S1, unofficial].
## Background
The Internal Pressure Controller is part of a set of controllers used in fluid simulation, including the external pressure controller, the moving boundary property controller, and the velocity controller [S1, unofficial].
## Sources
[S1] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
