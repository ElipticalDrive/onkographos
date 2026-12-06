# Pinhole Camera with Depth of Field

Also called: Aperture Sampling, Camera Ray Generation with Depth of Field

## Overview
This method extends the pinhole camera model by generating rays from a random point on a lens disk rather than a single focal point, simulating defocus blur (depth of field) [S1, unofficial][S2, unofficial]. It differs from the standard pinhole model by introducing an aperture radius parameter that controls the spread of ray origins, allowing for realistic focus falloff based on scene depth [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Pixel coordinates $(s, t)$ in $[0, 1] \times [0, 1]$, camera position (`Origin`), camera orientation basis vectors ($U, V, W$), vertical field of view ($vfov$), aspect ratio, focus distance ($focus\_dist$), and aperture diameter ($aperture$) [S1, unofficial][S2, unofficial].
- **Output:** A `Ray` struct containing an origin point and a direction vector [S1, unofficial][S2, unofficial].

**Data Structures:**
The `Camera` object stores precomputed geometric constants to accelerate ray generation [S1, unofficial][S2, unofficial]:
- `Origin`: `vec3` (camera position) [S1, unofficial][S2, unofficial].
- `U`, `V`, `W`: `vec3` (orthonormal basis vectors; $W$ is the view direction, $U$ is right, $V$ is up) [S1, unofficial][S2, unofficial].
- `Horizontal`: `vec3` (viewport width vector) [S1, unofficial][S2, unofficial].
- `Vertical`: `vec3` (viewport height vector) [S1, unofficial][S2, unofficial].
- `LowerLeftCorner`: `vec3` (bottom-left corner of the viewport plane) [S1, unofficial][S2, unofficial].
- `LensRadius`: `float` (radius of the aperture disk, $aperture / 2$) [S1, unofficial][S2, unofficial].
- `AspectRatio`: `float` [S2, unofficial].
- `ViewportHeight`: `float` [S1, unofficial][S2, unofficial].
- `ViewportWidth`: `float` [S1, unofficial][S2, unofficial].
- `FocalLength`: `float` (often equivalent to $focus\_dist$) [S2, unofficial].

**Precomputation (Constructor):**
1. Convert vertical field of view to radians: $\theta = \text{degrees\_to\_radians}(vfov)$ [S1, unofficial][S2, unofficial].
2. Calculate half-height of the viewport at distance 1: $h = \tan(\theta / 2)$ [S1, unofficial][S2, unofficial].
3. Calculate viewport dimensions:
   - $viewport\_height = 2.0 \times h$ [S1, unofficial][S2, unofficial].
   - $viewport\_width = aspect\_ratio \times viewport\_height$ [S1, unofficial][S2, unofficial].
4. Calculate lens radius: $lens\_radius = aperture / 2$ [S1, unofficial][S2, unofficial].
5. Compute viewport vectors scaled by focus distance:
   - $Horizontal = U \times viewport\_width \times focus\_dist$ [S1, unofficial][S2, unofficial].
   - $Vertical = V \times viewport\_height \times focus\_dist$ [S1, unofficial][S2, unofficial].
6. Compute the lower-left corner of the viewport plane:
   - $LowerLeftCorner = Origin - Horizontal / 2 - Vertical / 2 - W \times focus\_dist$ [S1, unofficial][S2, unofficial].

**Ray Generation Steps:**
For a given pixel $(s, t)$:
1. Sample a random point on the lens disk:
   - Generate a random 2D vector $rd$ inside the unit disk (e.g., using rejection sampling) [S1, unofficial][S2, unofficial].
   - Scale by lens radius: $rd = rd \times lens\_radius$ [S1, unofficial][S2, unofficial].
2. Compute the offset from the optical axis:
   - $offset = U \times rd.x + V \times rd.y$ [S1, unofficial][S2, unofficial].
3. Determine the ray origin:
   - $ray\_origin = Origin + offset$ [S1, unofficial][S2, unofficial].
4. Determine the ray direction:
   - Calculate the target point on the viewport plane corresponding to pixel $(s, t)$: $target = LowerLeftCorner + Horizontal \times s + Vertical \times t$ [S1, unofficial][S2, unofficial].
   - $direction = target - ray\_origin$ [S1, unofficial][S2, unofficial].
5. Return `Ray{ray_origin, direction}` [S1, unofficial][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z
    def __mul__(self, t):
        return vec3(self.x * t, self.y * t, self.z * t)
    def __rmul__(self, t):
        return self * t
    def __add__(self, other):
        return vec3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other):
        return vec3(self.x - other.x, self.y - other.y, self.z - other.z)
    def length_squared(self):
        return self.x**2 + self.y**2 + self.z**2
    def length(self):
        return math.sqrt(self.length_squared())
    def unit_vector(self):
        return self / self.length()

def degrees_to_radians(degrees):
    return degrees * math.pi / 180.0

def random_in_unit_disk():
    while True:
        p = vec3(2.0 * random.random() - 1.0, 2.0 * random.random() - 1.0, 0.0)
        if p.length_squared() < 1.0:
            return p

class Camera:
    def __init__(self, origin, u, v, w, vfov, aspect_ratio, aperture, focus_dist):
        self.origin = origin
        self.u = u
        self.v = v
        self.w = w
        self.aspect_ratio = aspect_ratio
        self.lens_radius = aperture / 2.0
        self.focus_dist = focus_dist
        
        theta = degrees_to_radians(vfov)
        h = math.tan(theta / 2.0)
        viewport_height = 2.0 * h
        viewport_width = aspect_ratio * viewport_height
        
        self.horizontal = u * (viewport_width * focus_dist)
        self.vertical = v * (viewport_height * focus_dist)
        self.lower_left_corner = origin - (self.horizontal / 2.0) - (self.vertical / 2.0) - (w * focus_dist)

    def get_ray(self, s, t):
        rd = random_in_unit_disk()
        rd = rd * self.lens_radius
        offset = self.u * rd.x + self.v * rd.y
        
        ray_origin = self.origin + offset
        target = self.lower_left_corner + (self.horizontal * s) + (self.vertical * t)
        direction = target - ray_origin
        
        return Ray(ray_origin, direction)

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction
```

**Edge Cases and Pitfalls:**
- **Zero Aperture:** If $aperture = 0$, $lens\_radius = 0$, and the method degenerates to a standard pinhole camera [S1, unofficial][S2, unofficial].
- **Focus Distance:** The blur effect is centered around $focus\_dist$ [S1, unofficial][S2, unofficial].
- **Precision:** Ensure $focus\_dist$ is positive. Negative distances may invert the view direction depending on the coordinate system [G].

## Subtopics

### Pinhole Camera Ray Generation
The base model with no aperture sampling, producing sharp images for all depths. Choose when depth of field is not required or for performance-critical applications. [Pinhole Camera Ray Generation](5058-pinhole-camera-ray-generation.md)

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
This method is a standard extension in physically based rendering for simulating defocus blur [S1, unofficial][S2, unofficial].

## Sources
[S1] OWMarko/CPP_RayTracer_to_Medical_Application, https://github.com/OWMarko/CPP_RayTracer_to_Medical_Application, fetched 2026-10-26 (unofficial)
[S2] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
