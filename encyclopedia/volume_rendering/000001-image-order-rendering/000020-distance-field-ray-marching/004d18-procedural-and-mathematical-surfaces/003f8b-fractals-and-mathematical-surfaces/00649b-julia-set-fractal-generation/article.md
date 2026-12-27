# Julia Set Fractal Generation

Also called: Fractal Raymarcher, Julia Set SDF, Julia Sets, Quaternion Julia Set, Quaternion Julia Set Raymarching, Quaternion Julia Z4, Quaternion Quartic Julia Set

## Overview
Julia Set Fractal Generation renders 3D fractal surfaces defined by the iteration of a polynomial function in higher-dimensional algebras (typically quaternions) using distance-estimated ray marching [S2, S3, unofficial]. Unlike the Mandelbrot set, which maps the parameter space, the Julia set fixes a constant parameter $c$ and iterates the variable $z$ from the ray origin, creating intricate, self-similar landscapes [S1, unofficial].

## How it works
The method computes a signed distance estimate (SDE) for a point $P$ in 3D space by interpreting $P$ as the initial value $z_0$ of a complex or quaternion iteration [S2, S3, unofficial]. The SDE is derived from the escape radius and the magnitude of the derivative of the iteration function, allowing the ray marcher to step efficiently through empty space [S2, S3, unofficial].

### Inputs and Outputs
*   **Inputs**: Ray origin $O$, ray direction $D$, maximum iterations $N$, bailout radius squared $B$, constant parameter $c$ (quaternion or vector), and epsilon $\epsilon$ for termination [S2, S3, unofficial].
*   **Outputs**: Hit distance, surface normal, and shading color [S2, unofficial].

### Data Structures
The implementation uses the following structures [S2, unofficial]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class JuliaSettings:
    aa_samples: int = 4
    max_iterations: int = 80
    epsilon: float = 1e-3
    julia_constant: tuple = (-0.04, 0.95, 0.4, -0.43)
    fov: float = 90.0

class Ray:
    origin: tuple
    dir: tuple
```

### Quaternion Arithmetic
The core iteration relies on quaternion multiplication [S2, unofficial]. For two quaternions $q_1 = (x_1, y_1, z_1, w_1)$ and $q_2 = (x_2, y_2, z_2, w_2)$, the product $q_1 q_2$ is computed as [S2, unofficial]:

$$
\begin{aligned}
x_{out} &= x_1 x_2 - (y_1 y_2 + z_1 z_2 + w_1 w_2) \\
\mathbf{v}_{out} &= x_1 \mathbf{v}_2 + x_2 \mathbf{v}_1 + \mathbf{v}_1 \times \mathbf{v}_2
\end{aligned}
$$

where $\mathbf{v} = (y, z, w)$ is the vector part [S2, unofficial]. The square of a quaternion $q^2$ is optimized as [S2, unofficial]:

$$
\begin{aligned}
x_{sq} &= x^2 - |\mathbf{v}|^2 \\
\mathbf{v}_{sq} &= 2 x \mathbf{v}
\end{aligned}
$$

### Distance Estimation Formula
For the quadratic iteration $z_{n+1} = z_n^2 + c$, the distance estimate $DE$ at an escaped point is [S2, unofficial]:

$$
DE = 0.5 |z| \frac{\ln |z|}{|z'|}
$$

where $|z|$ is the magnitude of the final quaternion and $|z'|$ is the magnitude of the accumulated derivative [S2, unofficial]. For the quartic iteration $z_{n+1} = z_n^4 + c$, the distance estimator is [S3, unofficial]:

$$
DE = \frac{1}{8} \frac{|z|^2}{|z'|}
$$

### Algorithm Steps

1.  **Initialize**: Convert ray origin $P$ to quaternion $z = (P_x, P_y, P_z, 0)$ and derivative $z' = (1, 0, 0, 0)$ [S2, unofficial].
2.  **Iterate**: Loop $i$ from $0$ to $N-1$:
    *   Update derivative: $z' = 2 z z'$ for quadratic, or $z' = 4 |z|^3 z'$ for quartic [S2, S3, unofficial].
    *   Update position: $z = z^2 + c$ (or $z^4 + c$) [S2, S3, unofficial].
    *   **Special Case**: If $c = (0.01, 0, 0, 0)$, add $(1, 0, 0, 0)$ to $z$ during iteration [S2, unofficial].
    *   **Bailout**: If $|z|^2 > 10^1$, break loop [S2, unofficial].
3.  **Estimate Distance**: Calculate $DE$. If $|z'| < 10^{-6}$, clamp $|z'|$ to $10^{-6}$ to prevent division by zero [S2, unofficial].
4.  **Ray March**: Advance ray origin: $O \leftarrow O + D \cdot DE$ [S2, unofficial].
5.  **Termination**: Stop if $DE < \epsilon$ (hit) or $|O|^2 > 2.0^2$ (miss) [S2, unofficial].
6.  **Normal Estimation**: If hit, compute normal $N$ using central finite differences with step $e=0.001$ [S2, unofficial]:
    $$
    N = \text{normalize}( (DE(P+(e,0,0)) - DE(P-(e,0,0))), (DE(P+(0,e,0)) - DE(P-(0,e,0))), (DE(P+(0,0,e)) - DE(P-(0,0,e))) )
    $$
7.  **Shading**: Apply Phong-like model with light $L=(0,0,5)$, diffuse color $(0.0, 1.0, 0.25)$, specular exponent 10, and specularity 0.45. Add $|N| \cdot 0.3$ to diffuse color [S2, unofficial].
8.  **Anti-Aliasing**: Repeat steps 1-7 for $AASAMPLES$ jittered rays and average results [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec_add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def vec_scale(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)

def vec_dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def quat_mult(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    x_out = x1*x2 - (y1*y2 + z1*z2 + w1*w2)
    y_out = x1*y2 + x2*y1 + z1*w2 - w1*z2
    z_out = x1*z2 + x2*z1 + w1*y2 - y1*w2
    w_out = x1*w2 + x2*w1 + y1*z2 - z1*y2
    return (x_out, y_out, z_out, w_out)

def quat_square(q):
    x, y, z, w = q
    x_out = x*x - (y*y + z*z + w*w)
    y_out = 2*x*y
    z_out = 2*x*z
    w_out = 2*x*w
    return (x_out, y_out, z_out, w_out)

def julia_de(p, c, max_iter, escape_thresh):
    z = (p[0], p[1], p[2], 0.0)
    zp = (1.0, 0.0, 0.0, 0.0)
    escaped = False
    for _ in range(max_iter):
        zp = quat_mult(quat_mult(z, zp), (2.0, 0.0, 0.0, 0.0))
        z_sq = quat_square(z)
        z = (z_sq[0]+c[0], z_sq[1]+c[1], z_sq[2]+c[2], z_sq[3]+c[3])
        if c == (0.01, 0.0, 0.0, 0.0):
            z = (z[0]+1.0, z[1], z[2], z[3])
        if vec_dot(z, z) > escape_thresh:
            escaped = True
            break
    if not escaped:
        return 1e10
    norm_z = math.sqrt(vec_dot(z, z))
    norm_zp = math.sqrt(vec_dot(zp, zp))
    if norm_zp < 1e-6:
        norm_zp = 1e-6
    if norm_z < 1e-20:
        return 0.0
    return 0.5 * norm_z * math.log(norm_z) / norm_zp

def raymarch(origin, direction, settings):
    ray_origin = origin
    ray_dir = direction
    max_dist = 100.0
    min_dist = settings.epsilon
    total_color = (0.0, 0.0, 0.0)
    
    for s in range(settings.aa_samples):
        jitter = (math.fmod(math.sin(vec_dot(origin, (12.9898, 78.233)) + s) * 43758.5453, 1.0),
                  math.fmod(math.sin(vec_dot(origin, (39.3461, 11.135)) + s) * 91173.1224, 1.0))
        jittered_origin = vec_add(origin, vec_scale((jitter[0]-0.5, jitter[1]-0.5, 0.0), 1.0))
        ray_origin = jittered_origin
        
        for _ in range(256):
            dist = julia_de(ray_origin, settings.julia_constant, settings.max_iterations, 10.0)
            if dist < min_dist:
                e = 0.001
                p = ray_origin
                dx = julia_de(vec_add(p, (e,0,0)), settings.julia_constant, settings.max_iterations, 10.0) - julia_de(vec_add(p, (-e,0,0)), settings.julia_constant, settings.max_iterations, 10.0)
                dy = julia_de(vec_add(p, (0,e,0)), settings.julia_constant, settings.max_iterations, 10.0) - julia_de(vec_add(p, (0,-e,0)), settings.julia_constant, settings.max_iterations, 10.0)
                dz = julia_de(vec_add(p, (0,0,e)), settings.julia_constant, settings.max_iterations, 10.0) - julia_de(vec_add(p, (0,0,-e)), settings.julia_constant, settings.max_iterations, 10.0)
                normal = (dx, dy, dz)
                n_len = math.sqrt(vec_dot(normal, normal))
                if n_len > 0:
                    normal = (normal[0]/n_len, normal[1]/n_len, normal[2]/n_len)
                diffuse = (0.0, 1.0, 0.25)
                diffuse = (diffuse[0]+abs(normal[0])*0.3, diffuse[1]+abs(normal[1])*0.3, diffuse[2]+abs(normal[2])*0.3)
                total_color = (total_color[0]+diffuse[0], total_color[1]+diffuse[1], total_color[2]+diffuse[2])
                break
            if dist > max_dist or vec_dot(ray_origin, ray_origin) > 4.0:
                break
            ray_origin = vec_add(ray_origin, vec_scale(ray_dir, dist))
            
    return (total_color[0]/settings.aa_samples, total_color[1]/settings.aa_samples, total_color[2]/settings.aa_samples)
```

## Subtopics

### [Octonion Julia Set](24851-octonion-julia-set.md)
Computes the distance estimator for the Octonion Julia set defined by the iteration $z_{n+1} = z_n^2 + c$ in the octonion algebra $\mathbb{O}$. It extends the quaternion Julia set method by operating in 8 dimensions, leveraging the Cayley-Dickson construction to represent octonions as pairs of quaternions. Unlike the quadratic Mandelbrot set, this method fixes the constant parameter $c$ and varies the ray origin $p$ across a 3D slice of the 8D space. See [Octonion Julia Set](24851-octonion-julia-set.md).

### Quaternion Cubic Julia Set
Computes the quaternion cubic Julia set using the iteration $z \to z^3 + c$ in the quaternion algebra $\mathbb{H}$ [S3, unofficial]. Initialize $z = \text{vec4}(p, 0.0)$, $c = c_{lo}$, $dz = 1.0$, $r2 = 0.0$, $trap = 10^{10}$ [S3, unofficial]. Loop $N$ times: $r2 = \text{dot}(z, z)$; if $r2 > \text{bail}$ break; $dz = 3.0 \cdot r2 \cdot dz$; $z = q\_mul(q\_mul(z, z), z) + c$; $trap = \min(trap, \text{dot}(z, z))$ [S3, unofficial]. The distance estimator is $DE = \frac{1}{6} \frac{r \ln r}{dz}$ where $r = \sqrt{\max(r2, 10^{-20})}$ [S3, unofficial]. Parameters: $N$ (params.z) is the maximum iteration count, and $\text{bail}$ (params.w) is the bailout radius squared [S3, unofficial]. Division by zero in $DE$ when $dz$ or $r$ is zero is handled by $\sqrt{\max(\dots, 10^{-20})}$ [S3, unofficial]. Complexity is $O(N)$ per pixel [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot S)$ per pixel, where $N$ is the maximum iteration count for the fractal and $S$ is the number of ray march steps [S3, unofficial]. Anti-aliasing averages $AASAMPLES$ rays rather than multiplying the cost [S2, unofficial].
*   **Memory Complexity**: $O(1)$ auxiliary memory per ray, as only the current quaternion state and derivative are stored [S2, unofficial].
*   **Performance**: On modern GPUs, 4K resolution at 60 fps is achievable with optimized early-exit logic and iteration counts between 128 and 512 [S1, unofficial].
*   **Strengths**: Produces highly detailed, organic fractal structures with smooth shading via SDEs [S2, unofficial].
*   **Limitations**: The special case for $c=(0.01,0,0,0)$ requires explicit handling [S2, unofficial].

## Background
Julia sets offer complementary dynamics to the Mandelbrot set, where varying the constant parameter $c$ across animation frames creates morphing fractal landscapes [S1, unofficial]. In 2024, the "Fractal Horizons" 4k intro by Still demonstrated a hybrid CPU-GPU pipeline combining distance-estimated 3D fractals with ray marching to achieve 60 fps at 4K [S1, unofficial]. The method is widely used in demoscene productions and creative coding for its aesthetic appeal and computational efficiency on GPUs [S1, S2, unofficial].

## Sources
[S1] Procedural Graphics: Noise, Fractals and Mathematical Art, https://www.mattcurrent.org/procedural-graphics-guide/, fetched 2026-10-27 (unofficial)
[S2] pinkhit/fractalRaymarcher, https://github.com/pinkhit/fractalRaymarcher, fetched 2026-11-02 (unofficial)
[S3] g8r-b8/octonion_fractals, https://github.com/g8r-b8/octonion_fractals, fetched 2026-11-06 (unofficial)
