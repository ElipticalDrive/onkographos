# Voxel Refraction & Total Internal Reflection Handling

Also called: Ray Refraction in Voxels, TIR Fallback

## Overview
This method modifies the ray direction upon entering a refractive voxel using Snell's law, with a fallback to the original direction if total internal reflection (TIR) occurs to prevent infinite ray bouncing and performance degradation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current ray state (`rayPos`, `rayDir`, `invRayDir`), voxel entry data (`voxel.normal`, `hitNormal`), previous voxel refractive index (`lastVoxRefract`), boundary distances (`lastSideDist`), and a boolean flag `enableRefraction` [S1, unofficial].
*   **Output:** Updated `rayDir`, `invRayDir`, `rayPos`, `lastSideDist`, and a `refracted` flag [S1, unofficial].

**Data Structures:**
*   `rayPos`: `vec3` representing the ray origin [S1, unofficial].
*   `rayDir`: `vec3` representing the ray direction [S1, unofficial].
*   `invRayDir`: `vec3` storing the component-wise inverse of `rayDir` for DDA stepping [S1, unofficial].
*   `voxel.normal`: `vec3` representing the voxel face normal at the entry point [S1, unofficial].
*   `hitNormal`: `vec3` representing a pre-computed surface normal [S1, unofficial].
*   `lastVoxRefract`: `float` representing the refractive index of the medium the ray is leaving [S1, unofficial].
*   `lastSideDist`: `vec3` storing distances to the next voxel boundaries along each axis [S1, unofficial].

**Parameters:**
*   `enableRefraction`: Boolean flag controlling whether refraction calculations are performed [S1, unofficial].
*   `lastVoxRefract`: Refractive index of the current voxel, used in `refract()` [S1, unofficial]. Default/reset value: `1.0` [S1, unofficial].
*   `EPSILON`: Small positive constant added to the entry distance to prevent self-intersection [S1, unofficial]. Value not given in the sources [G].

**Steps:**
1.  Check if refraction is enabled: `if(enableRefraction)` [S1, unofficial]. If not, skip to the next DDA step [S1, unofficial].
2.  Mark the ray as refracted: `refracted = true` [S1, unofficial].
3.  Advance the ray position to the exact entry point of the new voxel to avoid self-intersection:
    $$ \text{rayPos} \leftarrow \text{rayPos} + \text{rayDir} \times (\min(\min(\text{lastSideDist}.x, \text{lastSideDist}.y), \text{lastSideDist}.z) + \text{EPSILON}) $$
4.  Store the original direction for potential fallback:
    $$ \text{oldRayDir} \leftarrow \text{rayDir} $$
5.  Compute the surface normal. If the ray enters from inside the voxel (dot product of inward ray and voxel normal is negative), flip the normal:
    $$ \text{normal} \leftarrow \begin{cases} \text{normalize}(-\text{voxel.normal}) & \text{if } \text{dot}(-\text{voxel.normal}, \text{rayDir}) < 0.0 \\ \text{hitNormal} & \text{otherwise} \end{cases} $$
6.  Refract the ray direction using the voxel's refractive index:
    $$ \text{rayDir} \leftarrow \text{refract}(\text{rayDir}, \text{normal}, \text{lastVoxRefract}) $$
7.  Handle Total Internal Reflection (TIR). If `refract()` returns a zero vector (indicating TIR), fall back to the original direction:
    $$ \text{if } \text{rayDir} == \vec{0} \text{ then } \text{rayDir} \leftarrow \text{oldRayDir} $$
8.  Update the inverse ray direction for the DDA algorithm:
    $$ \text{invRayDir} \leftarrow \frac{1}{\text{rayDir}} $$
9.  Reinitialize DDA parameters with the new ray direction and reset `lastSideDist` to zero [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar): return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)
    def __truediv__(self, scalar): return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)
    def __eq__(self, other): return math.isclose(self.x, other.x) and math.isclose(self.y, other.y) and math.isclose(self.z, other.z)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def normalize(self):
        l = self.length()
        return Vec3(self.x / l, self.y / l, self.z / l) if l > 0 else Vec3(0, 0, 0)

def refract(I, N, eta):
    """Standard Snell's law implementation. Returns Vec3(0,0,0) on TIR [G]."""
    cos_theta = N.dot(I)
    r2 = 1.0 - eta * eta * (1.0 - cos_theta * cos_theta)
    if r2 < 0.0:
        return Vec3(0.0, 0.0, 0.0)
    return I * eta + (eta * cos_theta - math.sqrt(r2)) * N

def handle_voxel_refraction(ray_pos, ray_dir, inv_ray_dir, voxel_normal, hit_normal, last_vox_refract, last_side_dist, enable_refraction, epsilon):
    if not enable_refraction:
        return ray_pos, ray_dir, inv_ray_dir, False

    refracted = True
    
    # Advance to exact entry point
    min_dist = min(last_side_dist.x, last_side_dist.y, last_side_dist.z)
    ray_pos = ray_pos + ray_dir * (min_dist + epsilon)
    
    # Store original direction
    old_ray_dir = ray_dir
    
    # Compute normal
    if (-voxel_normal).dot(ray_dir) < 0.0:
        normal = (-voxel_normal).normalize()
    else:
        normal = hit_normal
        
    # Refract
    ray_dir = refract(ray_dir, normal, last_vox_refract)
    
    # Handle TIR
    if ray_dir == Vec3(0.0, 0.0, 0.0):
        ray_dir = old_ray_dir
        
    # Update inverse direction
    inv_ray_dir = Vec3(1.0 / ray_dir.x, 1.0 / ray_dir.y, 1.0 / ray_dir.z)
    
    # Reset side distances for new DDA step
    last_side_dist = Vec3(0.0, 0.0, 0.0)
    
    return ray_pos, ray_dir, inv_ray_dir, refracted
```

## Subtopics

### [Transparent Voxel Rendering with Refraction](8631-transparent-voxel-rendering-with-refraction.md)
This method handles semi-transparent voxels by accumulating color and modulating ray intensity based on material opacity, while applying Snell's law to refract the ray direction upon entering or exiting refractive media. It differs from opaque voxel rendering by allowing light to pass through volumes, and from pure refraction methods by integrating standard volumetric color accumulation with directional bending.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Prevents infinite recursion and performance degradation caused by TIR by falling back to the original direction [S1, unofficial].
*   **Strengths:** Not given in the sources [S1, unofficial].
*   **Limitations:** Not given in the sources [S1, unofficial].
*   **When to use:** Not given in the sources [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
