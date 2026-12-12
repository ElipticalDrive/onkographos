# Euler Angle Rotation Matrix Computation

Also called: Rotated unit vectors calculation, Z-Y-X Euler Rotation Matrix

## Overview
This method computes the $3 \times 3$ rotation matrix for Z-Y-X Euler angles to transform unit vectors from object space to display space [S1, unofficial]. The resulting matrix components are stored as global variables named `unit.step.xx` through `unit.step.zz` [S1, unofficial].

## How it works
**Inputs:**
- `X.rot.degr`: Rotation angle around the X-axis in degrees [S1, unofficial].
- `Y.rot.degr`: Rotation angle around the Y-axis in degrees [S1, unofficial].
- `Z.rot.degr`: Rotation angle around the Z-axis in degrees [S1, unofficial].

**Outputs:**
- Global variables `unit.step.xx` through `unit.step.zz` (9 values), representing the elements of the rotation matrix $R$ [S1, unofficial]. Specifically, `unit.step.ab` corresponds to $R_{ab}$ where $a$ is the row and $b$ is the column [S1, unofficial].

**Data Structures:**
- Constants: `DR180` is defined as `180.0` (REAL32) and `PI` is the mathematical constant $\pi$ [S1, unofficial].
- The source uses explicit type declarations (`REAL32`) and stores outputs as nine distinct global identifiers rather than a contiguous array [S1, unofficial].

**Steps:**
1. **Degree to Radian Conversion:** Convert each input angle from degrees to radians using the formula $\theta_{rad} = \frac{\text{ROUND}(\theta_{deg}) \times \pi}{180.0}$ [S1, unofficial].
2. **Trigonometric Pre-computation:** Calculate the sine and cosine for each axis's radian angle [S1, unofficial].
3. **Matrix Element Calculation:** Compute the 9 elements of the rotation matrix using the Z-Y-X intrinsic rotation order [S1, unofficial].

**Formulas:**
The rotation matrix $R$ is defined as:
$$
R = \begin{bmatrix}
R_{xx} & R_{xy} & R_{xz} \\
R_{yx} & R_{yy} & R_{yz} \\
R_{zx} & R_{zy} & R_{zz}
\end{bmatrix}
$$
The elements are calculated as follows [S1, unofficial]:
$$
\begin{aligned}
R_{xx} &= C_Y C_Z \\
R_{xy} &= C_Y S_Z \\
R_{xz} &= -S_Y \\
R_{yx} &= S_X S_Y C_Z - C_X S_Z \\
R_{yy} &= S_X S_Y S_Z + C_X C_Z \\
R_{yz} &= S_X C_Y \\
R_{zx} &= C_X S_Y C_Z + S_X S_Z \\
R_{zy} &= C_X S_Y S_Z - S_X C_Z \\
R_{zz} &= C_X C_Y
\end{aligned}
$$
where $S_X = \sin(X_{rad})$, $C_X = \cos(X_{rad})$, and similarly for $Y$ and $Z$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_euler_rotation_matrix(x_deg, y_deg, z_deg):
    """
    Computes the Z-Y-X Euler rotation matrix elements.
    Inputs are in degrees. Outputs are the 9 matrix elements.
    """
    # Constants
    DR180 = 180.0
    PI = 3.14159265358979323846

    # Step 1: Convert degrees to radians
    # Source specifies rounding the degree input to integer first [S1, unofficial]
    x_rad = ((round(x_deg) * PI) / DR180)
    y_rad = ((round(y_deg) * PI) / DR180)
    z_rad = ((round(z_deg) * PI) / DR180)

    # Step 2: Calculate sine and cosine factors
    sin_x = math.sin(x_rad)
    cos_x = math.cos(x_rad)
    sin_y = math.sin(y_rad)
    cos_y = math.cos(y_rad)
    sin_z = math.sin(z_rad)
    cos_z = math.cos(z_rad)

    # Step 3: Compute unit steps (matrix elements)
    # Source stores these in global variables unit.step.* [S1, unofficial]
    unit_step_xx = cos_y * cos_z
    unit_step_xy = cos_y * sin_z
    unit_step_xz = -sin_y
    
    unit_step_yx = (sin_x * sin_y * cos_z) - (cos_x * sin_z)
    unit_step_yy = (sin_x * sin_y * sin_z) + (cos_x * cos_z)
    unit_step_yz = sin_x * cos_y
    
    unit_step_zx = (cos_x * sin_y * cos_z) + (sin_x * sin_z)
    unit_step_zy = (cos_x * sin_y * sin_z) - (sin_x * cos_z)
    unit_step_zz = cos_x * cos_y

    return {
        'xx': unit_step_xx, 'xy': unit_step_xy, 'xz': unit_step_xz,
        'yx': unit_step_yx, 'yy': unit_step_yy, 'yz': unit_step_yz,
        'zx': unit_step_zx, 'zy': unit_step_zy, 'zz': unit_step_zz
    }
```

**Edge Cases and Pitfalls:**
- **Rounding:** The source explicitly rounds the input degree values to the nearest integer before conversion [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$, involving a fixed number of trigonometric evaluations and arithmetic operations [S1, unofficial].
- **Memory Complexity:** $O(1)$, requiring only a few temporary variables and the nine output values [S1, unofficial].
- **Strengths:** Directly computes the transformed unit vectors required for coordinate transformation [S1, unofficial].
- **Limitations:** The source implementation stores results in global variables rather than returning a structured object [S1, unofficial].

## Background
The method is documented in a report on voxel data processing [S1, unofficial]. It implements a procedure named `rotate` that takes three user-supplied rotation angles in degrees and applies the corresponding rotation matrix to unit vectors in object space [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
