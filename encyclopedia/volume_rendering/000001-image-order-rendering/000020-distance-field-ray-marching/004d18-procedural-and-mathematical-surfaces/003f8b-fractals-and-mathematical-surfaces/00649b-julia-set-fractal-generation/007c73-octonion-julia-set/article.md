# Octonion Julia Set
Also called: Octonion Cubic Julia Set, Octonion Julia z^2 + c, Octonion Julia z^2 + c in O, Octonion z^2 Julia, Octonion z^3 Julia
## Overview
Computes the distance estimator for the Octonion Julia set defined by the iteration $z_{n+1} = z_n^2 + c$ in the octonion algebra $\mathbb{O}$ [S1, unofficial]. It extends the quaternion Julia set method by operating in 8 dimensions, leveraging the Cayley-Dickson construction to represent octonions as pairs of quaternions [S1, unofficial]. Unlike the quadratic Mandelbrot set, this method fixes the constant parameter $c$ and varies the ray origin $p$ across a 3D slice of the 8D space [S1, unofficial].
## How it works
### Inputs and outputs
- **Input**: Ray origin $p$ (vec3), constant parameter $c$ split into octonion components $c_a$ and $c_b$ (vec4 each), maximum iterations $N$ (int), bailout threshold squared $B$ (float).
- **Output**: Distance estimate $DE$ (float), trap distance $trap$ (float, optional output for coloring).

### Data structures
The octonion $z$ is represented using the Cayley-Dickson construction as two 4D vectors (quaternions) $a$ and $b$:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Oct {
    vec4 a; // Scalar and first 3 imaginary components
    vec4 b; // Last 4 imaginary components
};
```
The constant $c$ is similarly split into $c_a$ and $c_b$ [S1, unofficial]. The initial state sets $z_b = 0$ and $z_a = (p.x, p.y, p.z, 0.0)$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def octonion_julia_de(p: vec3, c_a: vec4, c_b: vec4, N: int, B: float, trap: float) -> float:
    """
    Computes the distance estimator for the Octonion Julia set z -> z^2 + c.
    trap is passed by reference to return the minimum orbit distance.
    """
    za = vec4(p.x, p.y, p.z, 0.0)
    zb = vec4(0.0, 0.0, 0.0, 0.0)
    dz2 = 1.0
    r2 = 0.0
    trap = 1e10
    
    for i in range(N):
        r2 = dot(za, za) + dot(zb, zb)
        if r2 > B:
            break
        dz2 = 4.0 * r2 * dz2
        na = q_mul(za, za) - q_mul(q_conj(zb), zb)
        nb = q_mul(zb, za) + q_mul(zb, q_conj(za))
        za = na + c_a
        zb = nb + c_b
        trap = min(trap, dot(za, za) + dot(zb, zb))
        
    r = sqrt(max(r2, 1e-20))
    dr = sqrt(max(dz2, 1e-20))
    return 0.5 * log(r) * r / dr

def q_conj(q: vec4) -> vec4:
    return vec4(q.x, -q.y, -q.z, -q.w)

def q_mul(a: vec4, b: vec4) -> vec4:
    return vec4(
        a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,
        a.x*b.y + a.y*b.x + a.z*b.w - a.w*b.z,
        a.x*b.z - a.y*b.w + a.z*b.x + a.w*b.y,
        a.x*b.w + a.y*b.z - a.z*b.y + a.w*b.x)
```

### Formulas
- **Iteration**: $z_{n+1} = z_n^2 + c$ [S1, unofficial].
- **Derivative Recurrence**: $|z'_{n+1}| = 2|z_n||z'_n|$, implying the squared derivative tracker updates as $|z'|^2_{n+1} = 4|z_n|^2|z'|^2_n$ [S1, unofficial].
- **Distance Estimator**: $DE = \frac{1}{2} \log(\rho) \frac{\rho}{\rho'}$, where $\rho = \sqrt{r2}$ and $\rho' = \sqrt{dz2}$ [S1, unofficial].
- **Cayley-Dickson Multiplication**: $(a,b)^2 = (a^2 - \text{conj}(b)b, b a + b \text{conj}(a))$ [S1, unofficial].

### Parameters
- `N` (params.z): Maximum number of iterations [S1, unofficial].
- `B` (params.w): Bailout threshold squared [S1, unofficial].

### Edge cases and pitfalls
- **Precision**: Use `max(r2, 1e-20)` and `max(dz2, 1e-20)` before square roots to avoid division by zero or NaNs when the orbit is trapped at the origin [S1, unofficial].
- **Power-Associativity**: Octonions are not associative, but they are power-associative, ensuring $z^2$ is unambiguous as $(z \times z)$ [S1, unofficial].
- **Cayley-Dickson Structure**: Multiplication must strictly follow the $(a,b)(a,b) = (a^2 - \text{conj}(b)b, b a + b \text{conj}(a))$ structure to maintain the octonion norm property $|z_1 z_2| = |z_1||z_2|$ [S1, unofficial].

## Subtopics

### Octonion Julia Set (Quadratic)
Computes the octonion Julia set $z^2 + c$ restricted to a 3D slice spanned by basis vectors $e_3, e_4, e_5$ [S1, unofficial]. Initialization sets $z_a = (0,0,0,p.x)$ and $z_b = (p.y,p.z,0,0)$ [S1, unofficial]. Uses the same iteration loop, derivative tracker, and distance estimator as the full 8D method [S1, unofficial]. Choose when a lower-dimensional slice is desired for specific visual artifacts or performance [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ per pixel, where $N$ is the number of iterations [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary memory per ray [S1, unofficial].
- **Strengths**: Generates complex 8D fractal structures projected into 3D; the distance estimator allows for efficient ray marching without adaptive step sizing issues common in non-DE methods [S1, unofficial].
- **Limitations**: Higher computational cost than quaternion Julia sets due to 8D arithmetic; the fractal structure can be visually dense and difficult to navigate without careful camera placement [S1, unofficial].
- **When to use**: When exploring high-dimensional fractal projections or requiring the specific aesthetic of the octonion Julia set [S1, unofficial].
- **When not to use**: For real-time rendering on low-end hardware where quaternion Julia sets are preferred [S1, unofficial].

## Background
The method originates from the exploration of fractals in higher-dimensional algebras, specifically octonions [S1, unofficial]. Octonions are an 8-dimensional normed division algebra extending quaternions [S1, unofficial]. The specific iteration $z^2+c$ in octonions was implemented and popularized in shader-based fractal rendering communities [S1, unofficial]. The source provides a concrete implementation using the Cayley-Dickson construction for efficient quaternion-based octonion arithmetic [S1, unofficial].

## Sources
[S1] g8r-b8/octonion_fractals, https://github.com/g8r-b8/octonion_fractals, fetched 2026-11-06 (unofficial)
