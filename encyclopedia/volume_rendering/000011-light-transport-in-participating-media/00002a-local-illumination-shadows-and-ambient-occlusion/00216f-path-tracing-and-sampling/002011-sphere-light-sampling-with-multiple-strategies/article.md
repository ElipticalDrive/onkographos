# Sphere Light Sampling with Multiple Strategies

Also called: getPixelColorWithSphereLightDBG

## Overview
This method estimates direct illumination from a spherical light source using Monte Carlo integration with multiple sampling strategies [S1, unofficial]. It unifies several approaches (Importance Solid Angle, Importance Surface Area, Uniform Solid Angle, etc.) into a single estimator framework [S1, unofficial].

## How it works
**Inputs:**
- Surface point $X$ and surface normal $N$ [S1, unofficial].
- Spherical light source defined by center $C$, radius $R$, and emitted radiance $L_i$ [S1, unofficial].
- Material properties: type (DIFFUSE, SPECULAR) and exponent (for Phong) [S1, unofficial].
- Sampling strategy `sampleMode` (enum: `Importance_Solid_Angle`, `Importance_Surface_Area`, `Uniform_Solid_Angle`, `Uniform_Hemisphere_Solid_Angle`, `Importance_Phong`, `Cosine_Weighted`) [S1, unofficial].
- Number of samples $N$ [S1, unofficial].
- Outgoing view direction $V_{out}$ [S1, unofficial].

**Outputs:**
- Estimated radiance $L_r$ at point $X$ from the spherical light [S1, unofficial].

**Data Structures:**
- `Vec3`: 3D vector with components $x, y, z$ and standard arithmetic/dot/cross operations [G].
- `Color`: Radiance value (RGB) with component-wise multiplication and addition [G].
- `Ray`: Origin $O$ and direction $D$ [G].

**Steps:**

1. **Calculate Geometry:**
   Compute the distance $d = \|X - C\|$.
   Calculate $\sin\theta_{max} = R / d$ and $\cos\theta_{max} = \sqrt{1 - \sin^2\theta_{max}}$ [S1, unofficial].

2. **Sample Direction:**
   Call `getSample(sphere, X, sampleMode, normal, sinThetaMax)` to obtain a sample direction $D_{sample}$ and potentially a surface normal $N_{sample}$ at the light intersection [S1, unofficial].

3. **Trace to Light:**
   Construct a ray $R_{light}$ from $X$ in direction $D_{sample}$.
   Find intersection distance $t$ with the light sphere.
   If $t < \epsilon$ (where $\epsilon$ is a small epsilon, e.g., $10^{-9}$), the sample missed or is invalid; discard [S1, unofficial].

4. **Shadow Check:**
   Construct a shadow ray $R_{shadow}$ from $X + \epsilon N$ (offset by $10^{-9}$ along normal to prevent self-intersection) to the intersection point $P_{hit} = X + t D_{sample}$.
   Check for intersections with scene geometry.
   If an intersection occurs at distance $t_{near}$ such that $t_{near}^2 < d^2$ (or simply $t_{near} < t$), the point is in shadow ($inShadow = true$). Otherwise, $inShadow = false$ [S1, unofficial].

5. **Calculate Angles and BRDF:**
   Let $L_{dir} = D_{sample}$ be the normalized light direction.
   Calculate $\cos\theta_I = \max(0, L_{dir} \cdot N)$ [S1, unofficial].
   If $N_{sample}$ is available (from Importance Surface Area or Solid Angle sampling), calculate $\cos\theta_O = \max(0, -N_{sample} \cdot L_{dir})$ [S1, unofficial].
   Calculate BRDF $f_r$:
   - If DIFFUSE: $f_r = 1 / \pi$ [S1, unofficial].
   - If SPECULAR (Phong): Let $temp = V_{out} \cdot D_{sample}$. The formula is $f_r = \text{pow}(-temp, \text{exponent}) \cdot (\text{exponent} + 2) / (2\pi)$ [S1, unofficial].

6. **Accumulate Radiance:**
   Initialize $L_r = 0$.
   Based on `sampleMode`, update $L_r$:
   - **Importance_Solid_Angle**: $pdf = 2\pi(1 - \cos\theta_{max})$. $L_r \leftarrow L_r + L_i \cdot (1 - inShadow) \cdot f_r \cdot \cos\theta_I / pdf$ [S1, unofficial].
   - **Importance_Surface_Area**: $Area = 2\pi(1 - \sin\theta_{max}) R^2 / d^2$. $L_r \leftarrow L_r + L_i \cdot (1 - inShadow) \cdot \cos\theta_I \cdot \cos\theta_O \cdot Area \cdot f_r$ [S1, unofficial].
   - **Uniform_Solid_Angle**: $L_r \leftarrow L_r + L_i \cdot (1 - inShadow) \cdot f_r \cdot \cos\theta_I \cdot 4\pi$ [S1, unofficial].
   - **Uniform_Hemisphere_Solid_Angle**: $L_r \leftarrow L_r + L_i \cdot (1 - inShadow) \cdot f_r \cdot \cos\theta_I \cdot 2\pi$ [S1, unofficial].
   - **Importance_Phong**: $L_r \leftarrow L_r + L_i \cdot (1 - inShadow) \cdot \cos\theta_I$ [S1, unofficial].
   - **Cosine_Weighted**: $L_r \leftarrow L_r + L_i \cdot (1 - inShadow) \cdot f_r$ [S1, unofficial].

7. **Average:**
   $L_r = L_r / N$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- If $d \le R$, the point is inside the light; return $0$ [G].
- Shadow ray origin must be offset by $10^{-9}$ along the normal to prevent self-intersection artifacts [S1, unofficial].
- The Phong BRDF requires the outgoing view direction $V_{out}$; if unavailable, the specular term cannot be evaluated correctly [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x+other.x, self.y+other.y, self.z+other.z)
    def __sub__(self, other): return Vec3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self.__mul__(s)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def cross(self, other): return Vec3(self.y*other.z-self.z*other.y, self.z*other.x-self.x*other.z, self.x*other.y-self.y*other.x)
    def length(self): return math.sqrt(self.dot(self))
    def norm(self): l = self.length(); return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else Vec3(0,0,0)

class Color:
    def __init__(self, r, g, b): self.r, self.g, self.b = r, g, b
    def __mul__(self, s): return Color(self.r*s, self.g*s, self.b*s)
    def __rmul__(self, s): return self.__mul__(s)
    def __add__(self, other): return Color(self.r+other.r, self.g+other.g, self.b+other.b)

class Ray:
    def __init__(self, origin, direction): self.origin, self.direction = origin, direction

def create_coordinate_system(ref):
    if abs(ref.x) < 0.9: up = Vec3(1, 0, 0)
    else: up = Vec3(0, 1, 0)
    V = up.cross(ref).norm()
    W = ref.cross(V).norm()
    return V, W

def get_sample_uniform_solid_angle(X, normal):
    eta1 = random.random()
    eta2 = random.random()
    z = 2.0 * eta1 - 1.0
    r = math.sqrt(1.0 - z * z)
    phi = 2.0 * math.pi * eta2
    x = r * math.cos(phi)
    y = r * math.sin(phi)
    sample_dir = Vec3(x, y, z)
    return sample_dir.norm()

def get_sample_importance_solid_angle(sphere, X, normal, sin_theta_max):
    cos_theta_max = math.sqrt(1.0 - sin_theta_max * sin_theta_max)
    phi = 2.0 * math.pi * random.random()
    cos_theta = cos_theta_max + (1.0 - cos_theta_max) * random.random()
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    ref = (sphere.center - X).norm()
    V, W = create_coordinate_system(ref)
    x = sin_theta * math.cos(phi)
    y = sin_theta * math.sin(phi)
    z = cos_theta
    sample_dir = V * x + W * y + ref * z
    return sample_dir.norm()

def get_sample_uniform_hemisphere(X, normal):
    cos_theta = random.random()
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    phi = 2.0 * math.pi * random.random()
    V, W = create_coordinate_system(normal)
    sample_dir = V * (sin_theta * math.cos(phi)) + W * (sin_theta * math.sin(phi)) + normal * cos_theta
    return sample_dir.norm()

def trace_intersection(origin, direction, objects):
    t_min = float('inf')
    for obj in objects:
        t = obj.intersect(origin, direction)
        if 0 < t < t_min: t_min = t
    return t_min

def sphere_light_sampling(X, normal, sphere, material, sample_mode, N, outgoing, scene_objects):
    C = sphere.center
    R = sphere.radius
    L_i = sphere.color
    d = (X - C).length()
    if d <= R: return Color(0, 0, 0)
    
    sin_theta_max = R / d
    cos_theta_max = math.sqrt(1.0 - sin_theta_max * sin_theta_max)
    L_r_accum = Color(0, 0, 0)
    
    for _ in range(N):
        if sample_mode == 'Uniform_Solid_Angle':
            D_sample = get_sample_uniform_solid_angle(X, normal)
        elif sample_mode == 'Importance_Solid_Angle':
            D_sample = get_sample_importance_solid_angle(sphere, X, normal, sin_theta_max)
        elif sample_mode == 'Importance_Surface_Area':
            D_sample = get_sample_importance_solid_angle(sphere, X, normal, sin_theta_max)
        elif sample_mode == 'Uniform_Hemisphere_Solid_Angle':
            D_sample = get_sample_uniform_hemisphere(X, normal)
        else:
            D_sample = get_sample_importance_solid_angle(sphere, X, normal, sin_theta_max)
            
        ray_light = Ray(X, D_sample)
        t = sphere.intersect(ray_light.origin, ray_light.direction)
        
        if t < 1e-9: continue
            
        P_hit = X + D_sample * t
        
        shadow_origin = X + normal * 1e-9
        ray_shadow = Ray(shadow_origin, D_sample)
        t_near = trace_intersection(ray_shadow.origin, ray_shadow.direction, scene_objects)
        
        in_shadow = (t_near < t)
        
        L_dir = D_sample
        cos_theta_I = max(0.0, L_dir.dot(normal))
        
        N_sample = (P_hit - C).norm()
        cos_theta_O = max(0.0, -N_sample.dot(L_dir))
        
        if material.type == 'DIFFUSE':
            brdf = 1.0 / math.pi
        elif material.type == 'SPECULAR':
            temp = outgoing.dot(D_sample)
            brdf = math.pow(-temp, material.exponent) * (material.exponent + 2.0) / (2.0 * math.pi)
        else:
            brdf = 0.0
            
        weight = 1.0 if not in_shadow else 0.0
        L_i_val = L_i
        
        if sample_mode == 'Importance_Solid_Angle':
            pdf = 2.0 * math.pi * (1.0 - cos_theta_max)
            L_r_accum += L_i_val * weight * brdf * cos_theta_I / pdf
        elif sample_mode == 'Importance_Surface_Area':
            Area = 2.0 * math.pi * (1.0 - sin_theta_max) * (R * R) / (d * d)
            L_r_accum += L_i_val * weight * cos_theta_I * cos_theta_O * Area * brdf
        elif sample_mode == 'Uniform_Solid_Angle':
            L_r_accum += L_i_val * weight * brdf * cos_theta_I * 4.0 * math.pi
        elif sample_mode == 'Uniform_Hemisphere_Solid_Angle':
            L_r_accum += L_i_val * weight * brdf * cos_theta_I * 2.0 * math.pi
        elif sample_mode == 'Importance_Phong':
            L_r_accum += L_i_val * weight * cos_theta_I
        elif sample_mode == 'Cosine_Weighted':
            L_r_accum += L_i_val * weight * brdf
            
    L_r = L_r_accum / N
    return L_r
```

## Subtopics

### [Importance Sampling for Sphere Surface Area](2223-importance-sampling-for-sphere-surface-area.md)
Estimates direct illumination by sampling points on the visible surface area of the sphere, with a PDF proportional to the projected area. Unlike [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md) which samples the solid angle, this method requires a geometric correction factor (the area term) in the estimator to account for the varying projected area relative to the viewing direction.

### [Sphere Light Shading with Importance Solid Angle Sampling](2236-sphere-light-shading-with-importance-solid-angle-sampling.md)
Estimates direct illumination using Monte Carlo integration over the solid angle subtended by the light. It samples directions uniformly within the cone defined by the light's extent at the shading point. It is a specific strategy within the broader [Sphere Light Sampling with Multiple Strategies](2207-sphere-light-sampling-with-multiple-strategies.md) framework [G].

### Uniform Solid Angle Sampling
Estimates direct illumination by sampling uniformly over the full $4\pi$ solid angle, ignoring the light's actual extent [S1, unofficial]. The PDF is constant $4\pi$.

### Uniform Hemisphere Solid Angle Sampling
Estimates direct illumination by sampling uniformly over the hemisphere above the surface [S1, unofficial]. The PDF is $1/2\pi$.

### Importance Phong Sampling
A specialized strategy that samples based on the Phong specular lobe [S1, unofficial]. It simplifies the estimator to $L_i \cdot (1 - inShadow) \cdot \cos\theta_I$ [S1, unofficial].

### Cosine Weighted Sampling
Samples directions according to the cosine of the angle with the normal [S1, unofficial]. The estimator simplifies to $L_i \cdot (1 - inShadow) \cdot brdf$ [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot K)$ where $N$ is the number of samples and $K$ is the cost of ray intersection tests (shadow ray + light ray) [G].
- **Memory Complexity:** $O(1)$ auxiliary memory per sample [G].

## Background
Originated in the context of volume single scattering ray tracers, specifically in the `VolumeSingleScattering` project by WangYue (2016) [S1, unofficial]. The code is part of a broader ray tracing system that includes motion blur and various object types (Sphere, Plane, etc.) [S1, unofficial]. The method is designed to provide flexible direct lighting estimation for spherical lights in participating media or surface shading contexts [S1, unofficial].

## Sources
[S1] wangyuehi/VolumeSingleScattering, https://github.com/wangyuehi/VolumeSingleScattering, fetched 2026-10-26 (unofficial)
