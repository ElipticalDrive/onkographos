# Additive Metaball Modification for Marching Cubes

Also called: Meta-ball addition to Perlin noise, User-defined function modification

## Overview
This method enables dynamic, local modification of a Marching Cubes terrain (such as digging or placing blocks) by adding user-defined density functions (metaballs) to the base noise function [S1, unofficial]. It allows smooth integration of changes without altering the underlying pseudo-random sequence of the base field [S1, unofficial]. Unlike modifying the base noise directly, which is disastrous on a large scale, this approach preserves the base terrain structure by adding a lowered density to the pure Perlin result [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point $(x, y, z)$, a list of active user-defined functions, the base noise function, and the isovalue [S1, unofficial].
*   **Output:** A modified scalar value used for material selection or isovalue comparison [S1, unofficial].

**Data Structures:**
*   `UserBallFunctions`: A class or struct storing the parameters of a single metaball [S1, unofficial].
    *   `x0, y0, z0`: Integer coordinates defining the center of the metaball [S1, unofficial].
    *   `ballDensity`: A double-precision floating-point number representing the density parameter [S1, unofficial].
*   `userDefinedFunctions`: A list (or array) of `UserBallFunctions` objects [S1, unofficial].

**Numbered Steps:**
1. Initialize a list `userDefinedFunctions` to store user-defined functions [S1, unofficial].
2. For a given point $(x, y, z)$, calculate the base terrain value using the Perlin noise function [S1, unofficial].
3. Initialize a user modification accumulator to zero [S1, unofficial].
4. Iterate through all user-defined functions in the list and sum their values at the current point [S1, unofficial].
5. Return the result of selecting the appropriate material based on the sum of the isovalue and the user modification, or return the total field value for standard Marching Cubes traversal [S1, unofficial].

**Formulas:**
The value of a user-defined ball function at point $(x, y, z)$ is calculated as [S1, unofficial]:
$$
value = \frac{ballDensity}{(x-x_0)^2 + (y-y_0)^2 + (z-z_0)^2}
$$
The total modified field value $f(x,y,z)$ is:
$$
f(x,y,z) = \text{perlin}(x, y, z) + \sum_{i} \text{func}_i.valueAt(x, y, z)
$$

**Parameters:**
*   `ballDensity`: The density parameter of the metaball, used in the numerator of the value calculation [S1, unofficial].
*   `x0, y0, z0`: The integer coordinates defining the center of the metaball [S1, unofficial].
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **High Base Density:** If the base Perlin density is very high, subtracting density (using negative `ballDensity`) might not drop the total value below the isovalue immediately [S1, unofficial]. This causes a gradual material transition instead of immediate disappearance [S1, unofficial]. To fix this, increase the ball function's density increments, use higher order powers in the function, or change the mixing function from additive '+' to a conditional 'if' or max function [S1, unofficial].
*   **Boundary Effects:** Metaballs may influence voxels beyond their assigned chunk boundary [S1, unofficial]. To mitigate side-effects, use a ball function with bounded support or save metaball definitions per-chunk carefully [S1, unofficial].
*   **Singularity:** Evaluating exactly at the center $(x_0, y_0, z_0)$ results in division by zero [G]. The pseudocode handles this by returning infinity, which effectively makes the point solid (or void, depending on sign) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class UserBallFunctions:
    def __init__(self, x0: int, y0: int, z0: int, ballDensity: float):
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0
        self.ballDensity = ballDensity

    def valueAt(self, x: int, y: int, z: int) -> float:
        dx = x - self.x0
        dy = y - self.y0
        dz = z - self.z0
        dist_sq = dx*dx + dy*dy + dz*dz
        if dist_sq == 0:
            return float('inf') if self.ballDensity > 0 else float('-inf')
        return self.ballDensity / dist_sq

def evaluate_field(x: int, y: int, z: int, 
                   userDefinedFunctions: list, 
                   perlin_func, 
                   isovalue: float) -> float:
    terrainValue = perlin_func(x, y, z)
    userModification = 0.0
    for func in userDefinedFunctions:
        userModification += func.valueAt(x, y, z)
    return terrainValue + userModification
```

## Operating characteristics
The time complexity is $O(N \cdot M)$, where $N$ is the number of voxels evaluated and $M$ is the number of active metaballs [G]. Each voxel requires one Perlin noise evaluation and $M$ metaball evaluations [G]. The memory complexity is $O(M)$ to store the list of metaball definitions [G]. The method allows dynamic, persistent changes to the terrain without regenerating the base noise [S1, unofficial]. It provides smooth integration with existing geometry [S1, unofficial]. Performance degrades linearly with the number of metaballs [G]. Unbounded metaballs can cause artifacts across chunk boundaries [S1, unofficial]. It is suitable for destructible environments, terrain editing tools, or any application requiring local, additive modifications to a noise-based field [S1, unofficial]. It is not suitable when the number of dynamic elements is extremely large (consider spatial partitioning or GPU-based field evaluation), or when abrupt, non-smooth changes are required without custom mixing functions [G].

## Background
This technique was described in a 2017 Game Development Stack Exchange answer by user MrBrushy [S1, unofficial]. It was proposed as a solution for implementing destructible environments in games using Marching Cubes, specifically addressing the difficulty of modifying Perlin noise-based terrains dynamically [S1, unofficial]. The method contrasts with directly altering the pseudo-random sequence of the noise function, which is noted as being disastrous on a large scale [S1, unofficial].

## Sources
[S1] Marching cubes with destructible environment, https://gamedev.stackexchange.com/questions/136510/marching-cubes-with-destructible-environment, fetched 2026-10-27 (unofficial)
