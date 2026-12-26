# Helicity Visualization

Also called: Helicity Calculation

## Overview
Helicity Visualization maps the scalar helicity field to color and opacity to identify vortices and their rotation direction in fluid flows [S1, unofficial][S2]. It sets itself apart from siblings like [Metric Scalar Field Rendering from Vector Fields](14065-metric-scalar-field-rendering-from-vector-fields.md) by explicitly utilizing the directional relationship between velocity and vorticity via a dot product, allowing distinction of vortex rotation direction through signed color mapping [S1, unofficial].

## How it works
**Inputs:**
- Velocity field $\mathbf{F}(\mathbf{x})$ defined on a discrete grid [S1, unofficial][S2].

**Outputs:**
- Color and opacity for each grid location [S1, unofficial].

**Data Structures:**
- The helicity scalar field $h(\mathbf{x})$ is computed at each discrete grid location [S1, unofficial][S2].
- Transfer function maps scalar value to color and opacity [S1, unofficial].

**Steps:**
1. **Compute Vorticity:** Treat vorticity as the curl of the velocity field at each grid location [S2].
2. **Compute Helicity:** Calculate the dot product of the velocity and vorticity vectors:
   $$ h(\mathbf{x}) = \nabla \times \mathbf{F}(\mathbf{x}) \cdot \mathbf{F}(\mathbf{x}) $$
   [S1, unofficial][S2]
   This scalar represents the curl in the direction of the velocity [S2].
3. **Map Opacity:** Map the magnitude of helicity $|h(\mathbf{x})|$ to opacity: large magnitude maps to high opacity, and small magnitude maps to near transparency [S1, unofficial].
4. **Map Color:** Map the signed value of helicity to color: extreme negative values map to cyan, extreme positive values map to magenta, and values near zero map to yellow [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_helicity_visualization(velocity_field, grid_spacing=1.0):
    # velocity_field: 3D list of shape (Nx, Ny, Nz, 3) containing (u, v, w)
    nx, ny, nz = len(velocity_field), len(velocity_field[0]), len(velocity_field[0][0])
    output = [[[None for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    # 1. Compute Vorticity (Curl) using central differences
    vorticity = [[[None for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                # omega_x = dW/dy - dV/dz
                # omega_y = dU/dz - dW/dx
                # omega_z = dV/dx - dU/dy
                vorticity[i][j][k] = [
                    (velocity_field[i][j+1][k][2] - velocity_field[i][j-1][k][2]) / (2 * grid_spacing) - (velocity_field[i][j][k+1][1] - velocity_field[i][j][k-1][1]) / (2 * grid_spacing),
                    (velocity_field[i][j][k+1][0] - velocity_field[i][j][k-1][0]) / (2 * grid_spacing) - (velocity_field[i+1][j][k][2] - velocity_field[i-1][j][k][2]) / (2 * grid_spacing),
                    (velocity_field[i+1][j][k][1] - velocity_field[i-1][j][k][1]) / (2 * grid_spacing) - (velocity_field[i][j+1][k][0] - velocity_field[i][j-1][k][0]) / (2 * grid_spacing)
                ]
    
    # 2. Compute Helicity & 3. Apply Transfer Function
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Handle boundaries by zero-padding (standard practice) [G]
                if vorticity[i][j][k] is None:
                    vorticity[i][j][k] = [0.0, 0.0, 0.0]
                
                h = (velocity_field[i][j][k][0] * vorticity[i][j][k][0] +
                     velocity_field[i][j][k][1] * vorticity[i][j][k][1] +
                     velocity_field[i][j][k][2] * vorticity[i][j][k][2])
                
                mag_h = abs(h)
                
                # Map Opacity: large magnitude -> opaque, small -> transparent [S1, unofficial]
                # Exact scaling function not provided in sources [G]
                alpha = min(1.0, mag_h / 10.0)  # Unspecified magnitude-to-opacity scale [G]
                
                # Map Color based on sign and magnitude thresholds [S1, unofficial]
                # Exact thresholds for "extreme" and "near zero" not provided in sources [G]
                if h > 0:
                    color = [1.0, 0.0, 1.0] # Magenta
                elif h < 0:
                    color = [0.0, 1.0, 1.0] # Cyan
                else:
                    color = [1.0, 1.0, 0.0] # Yellow
                
                output[i][j][k] = color + [alpha]
    return output
```

**Parameters:**
- Thresholds for "extreme" positive/negative and "near zero" are not explicitly defined in the sources [S1, unofficial].
- The exact functional form for scaling magnitude to opacity is not specified in the sources [S1, unofficial].

**Edge Cases:**
- **Zero Helicity:** Values near zero map to yellow; opacity is determined by magnitude, so near-zero values yield low opacity [S1, unofficial].
- **Flow Reversal:** Negative velocity components indicate flow separation, which is of particular interest in the source data [S1, unofficial].

## Subtopics

### [Perturbation Velocity Visualization](8398-perturbation-velocity-visualization.md)
Isolates flow disturbances by mapping perturbation velocity magnitude to opacity, making bulk free-stream flow invisible to highlight wakes or boundary layers.

## Operating characteristics
- **Strengths:** Effectively visualizes vortices and distinguishes rotation direction using color [S1, unofficial]. Maps magnitude to opacity to make features like "lambda" shocks and vortex cores visible [S1, unofficial].
- **Limitations:** Requires accurate computation of both velocity and its curl [S2]. The transfer function uses magnitude-based opacity and sign-based color mapping, though exact thresholds and scaling functions are unspecified [S1, unofficial].
- **Performance:** Depends on the cost of computing the curl and dot product per grid location. No specific hardware performance metrics are provided in the sources.

## Background
- **History:** Helicity is defined as the scalar function representing the curl in the direction of the velocity [S2]. It was used to visualize vortices generated by fins in flow fields, identifying features like the "lambda" shock [S1, unofficial].
- **Usage:** Used in Computational Fluid Dynamics (CFD) to isolate flow disturbances and identify vortices [S1, unofficial][S2].

## Sources
[S1] Volume Rendering for Computational Fluid Dynamics: Initial Results, https://www.nas.nasa.gov/assets/nas/pdf/techreports/1991/rnr-91-026.pdf, fetched 2026-10-26 (unofficial)
[S2] Multi-dimensional Transfer Functions for Interactive 3D Flow Visualization, https://web.cs.ucdavis.edu/~hamann/ParkBudgeLinsenHamannJoy2004.pdf, fetched 2026-10-27
