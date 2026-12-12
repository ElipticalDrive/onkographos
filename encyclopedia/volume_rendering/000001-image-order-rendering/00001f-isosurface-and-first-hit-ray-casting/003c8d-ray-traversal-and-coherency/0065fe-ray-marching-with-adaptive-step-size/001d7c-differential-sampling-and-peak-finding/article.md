# Differential Sampling and Peak Finding

Also called: Adaptive Surface Detection, Peak Finding, Surface Ray Marching, Surface Raycasting with Adaptive Step Size

## Overview
Differential Sampling and Peak Finding is a raycasting algorithm that combines adaptive step sizing with explicit root solving to locate isosurface intersections along a ray segment [S1]. It solves the problem of rendering sharp, Dirac-like features in transfer functions that standard postclassification misses and preintegration shades incorrectly due to integration bias [S1]. Unlike its siblings, it queries a 2D lookup table for potential peak isovales rather than precomputed integrals, then uses a secant method to find the exact root, assuming the volume value at the root is the isovalue to avoid Moiré patterns [S1].

## How it works
**Inputs and Outputs:**
- Input: Ray origin $\mathbf{o}$, direction $\mathbf{d}$, volume data $V$, transfer function $\rho_\alpha$, isovalue $iso$, termination alpha $termination\_alpha$, and lookup table $peakTable$ [S1].
- Output: Final color and opacity for the pixel.

**Data Structures:**
- `ps0`, `ps1`: `vec4` storing position $(x,y,z)$ and parameter $t$ at segment entry and exit [S1].
- `fs0`, `fs1`: `float` storing volume filter values at `ps0` and `ps1` [S1].
- `dt`: `float` current step size [S1].
- `peakTable`: A 2D texture (e.g., 128x128 bins) where each entry stores an isovalue $\upsilon$ or set of isovales $\upsilon_i$ that possibly exist within the segment defined by entry/exit field values $[f_i, f_o]$ [S1]. Entries are sorted from first to last peak value [S1]. If no peak exists, the entry contains an `invalid_flag` outside the range of scalar values [S1].

**Numbered Steps:**
1. **Initialization:** Set `dt = b`, `ps1.w = 0`, `ps1.xyz = ray.origin`, and compute `fs1 = volume_filter(ps1.xyz)` [S1].
2. **Main Loop:**
   a. Copy `ps1` to `ps0` and `fs1` to `fs0` [S1].
   b. Advance `ps1` by `dt * ray.direction` [S1].
   c. If differential sampling is enabled, increment `dt` by `a` [S1].
   d. Compute `fs1 = volume_filter(ps1.xyz)` [S1].
   e. **Peak Lookup:** If not `DVR_ONLY`, sample `peakTable` using `float2(fs0, fs1)` to get `iso` [S1]. If `iso != invalid_flag`, call `peak_find()` [S1].
   f. **Volume Rendering Sample:** If not `PEAK_ONLY` (or if `PEAK_XOR_DVR` is set and `peak_find` was not called), call `dvr_sample(ps1, fs1, dt)` [S1].
   g. **Termination:** If `color.a > termination_alpha`, break loop [S1].

**Peak Finding Subroutine (`peak_find`):**
1. Compute $f_0 = fs_0 - iso$ and $f_1 = fs_1 - iso$ [S1].
2. If $f_0 \cdot f_1 < 0$ (sign change), set $p_0 = ps_0$ and $p_1 = ps_1$ [S1].
3. **Bisection/Secant Loop:** Iterate $k$ from 0 to 1 (2 iterations) [S1]:
   a. Compute intermediate point $p_{rt} = p_0 - (p_1 - p_0) \cdot \frac{f_0}{f_1 - f_0}$ [S1].
   b. Evaluate $f_{rt} = volume\_filter(p_{rt}.xyz) - iso$ [S1].
   c. Update bounds: If $f_{rt} \cdot f_0 < 0$, set $p_1 = p_{rt}$, $f_1 = f_{rt}$. Else, set $p_0 = p_{rt}$, $f_0 = f_{rt}$ [S1].
4. **Final Sample:** Recompute $p_{rt} = p_0 - (p_1 - p_0) \cdot \frac{f_0}{f_1 - f_0}$ [S1]. Set $f_{rt} = iso$ and `dt = 1.0` [S1]. Call `dvr_sample(p_{rt}, f_{rt}, dt)` [S1].

**Formulas:**
- Secant method root estimate: $t_1 = t_0 - f(t_0) \frac{t_1 - t_0}{f(t_1) - f(t_0)}$ [S1].
- Final color (Blinn-Phong): $colour = (I_a + I_d) \cdot material\_colour + I_s \cdot (1,1,1)$ where $I_a = 0.1$, $I_d = 1.0 \cdot \max(0, N \cdot L)$, $I_s = 8.0 \cdot \max(0, N \cdot H)^{600}$ [S2, unofficial].

**Parameters:**
- `termination_alpha`: Alpha threshold for ray termination [S1].
- `invalid_flag`: Value indicating no peak found [S1].
- `a`, `b`: Constants for differential sampling step increment and initial step size [S1].
- `iso`: The target isovalue for the peak [S1].

**Edge Cases and Pitfalls:**
- When a segment spans multiple peaks, the lookup table reverses sorting order to register all possible peaks within that segment [S1].
- The method assumes the volume value at the computed root is exactly the isovalue to avoid Moiré patterns, rather than evaluating the field at that position [S1].
- Opacity $\rho_\alpha$ is not scaled by segment distance $\Delta t$; instead, a constant $\Delta t = 1$ is used to assume sampling at the isovalue regardless of sampling rate [S1].
- Finding multiple peaks (up to four per segment) costs roughly 20% more performance but ensures correct ordering of close sharp features [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
termination_alpha = 0.99
invalid_flag = -1.0
a = 1.0
b = 0.1
DVR_ONLY = False
PEAK_ONLY = False
PEAK_XOR_DVR = False
color = [0.0, 0.0, 0.0, 0.0]

class Vec4:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=0.0):
        self.xyz = [x, y, z]
        self.w = w
    def __add__(self, other):
        return Vec4(self.xyz[0]+other.xyz[0], self.xyz[1]+other.xyz[1], self.xyz[2]+other.xyz[2], self.w + other.w)
    def __sub__(self, other):
        return Vec4(self.xyz[0]-other.xyz[0], self.xyz[1]-other.xyz[1], self.xyz[2]-other.xyz[2], self.w - other.w)
    def __mul__(self, scalar):
        return Vec4(self.xyz[0]*scalar, self.xyz[1]*scalar, self.xyz[2]*scalar, self.w * scalar)
    def copy(self):
        return Vec4(self.xyz[0], self.xyz[1], self.xyz[2], self.w)

def volume_filter(pos: Vec4) -> float:
    # Sample volume at pos.xyz, apply reconstruction filter
    return 0.0

def dvr_sample(pos: Vec4, val: float, step: float):
    # Accumulate color and opacity based on val and step
    pass

def lookup_peak(fs0: float, fs1: float) -> float:
    # Simulates texture2D(peakTable, float2(fs0, fs1))
    return invalid_flag

def peak_find():
    global fs0, fs1, ps0, ps1, iso, dt, color
    f0 = fs0 - iso
    f1 = fs1 - iso
    if f0 * f1 < 0:
        p0 = ps0.copy()
        p1 = ps1.copy()
        for _ in range(2):
            denom = f1 - f0
            if denom == 0: break
            prt = p0 - (p1 - p0) * (f0 / denom)
            frt = volume_filter(prt) - iso
            if frt * f0 < 0:
                p1 = prt
                f1 = frt
            else:
                p0 = prt
                f0 = frt
        denom = f1 - f0
        if denom != 0:
            prt = p0 - (p1 - p0) * (f0 / denom)
        frt = iso
        dt = 1.0
        dvr_sample(prt, frt, dt)

def raycast(ray_origin: Vec4, ray_direction: Vec4):
    global ps0, ps1, fs0, fs1, dt, color
    dt = b
    ps1 = Vec4(ray_origin.xyz[0], ray_origin.xyz[1], ray_origin.xyz[2], 0.0)
    fs1 = volume_filter(ps1)
    
    while True:
        ps0 = ps1.copy()
        fs0 = fs1
        ps1 = ps1 + ray_direction * dt
        dt += a  # Differential sampling increment
        
        fs1 = volume_filter(ps1)
        
        if not DVR_ONLY:
            iso = lookup_peak(fs0, fs1)
            if iso != invalid_flag:
                peak_find()
        
        if not PEAK_ONLY:
            if PEAK_XOR_DVR and iso != invalid_flag:
                pass # Skip DVR sample if peak was found
            else:
                dvr_sample(ps1, fs1, dt)
                
        if color[3] > termination_alpha:
            break
```

## Subtopics

### [Coarse-to-Fine Volume Maximum Search](4657-coarse-to-fine-volume-maximum-search.md)
A two-stage search algorithm to find the approximate location of the minimum value in a volume along a ray. The first stage performs a coarse linear scan, and the second stage refines the position using a divide-by-two approach. Note: despite the title, the source implementation searches for the minimum value.

### [Adaptive Ray Marching for GPIS Intersection](23403-adaptive-ray-marching-for-gpis-intersection.md)
Adaptive Ray Marching for GPIS Intersection is a geometric tracing algorithm that marches along a ray with adaptive step sizes to locate the first zero crossing of a Gaussian Process Implicit Surface (GPIS). It solves the problem of efficiently finding isosurface intersections in probabilistic implicit fields by drastically reducing the number of expensive GP samples compared to fixed discretization methods. Unlike fixed-step approaches, it dynamically adjusts the step size based on statistical bounds of the GP mean and covariance to ensure the probability of missing a root remains below a user-specified tolerance.

### Stochastic Isosurface Depth Extraction
A technique to find the distance to the nearest isosurface intersection along a viewing ray by iteratively sampling random points closer to the camera, requiring only one volume sample per iteration [S3]. For each pixel $p_{ij}$, a ray $r$ is cast from camera position $c$ [S3]. The near ($n$) and far ($f$) intersections with volume $V$ are computed [S3]. A random value $\xi$ is generated between 0 and the current depth buffer value $G_{i,j}$ [S3]. The sample point is $t = n + \xi(f - n)$ [S3]. If $V(t) \ge \rho$, $G_{i,j}$ is updated to $\xi$ [S3]. The goal is to solve $V(n + G_{i,j} \cdot (f - n)) - \rho = 0$ [S3].

## Operating characteristics
- **Time Complexity:** Building the lookup table proceeds in $O(N^2)$ time, similarly to preintegration [S1].
- **Performance:** In the Heptane fire scene (1024x900), peak finding renders at 7.1 fps, postclassification at 11.6 fps, and preintegration at 8.8 fps [S1]. In the Zebrafish optic tract scene (1600x512), peak finding renders at 2.1 fps, preintegration at 2.0 fps, and semi-transparent isosurfacing at 4.3 fps [S1].
- **Scaling:** Finding multiple peaks costs roughly 20% more performance but ensures correct ordering of close sharp features [S1].
- **Strengths:** Reproduces sharp features (Dirac-like peaks) with correct opacity and color, avoiding the Moiré patterns and integration bias of preintegration and the omission of features in postclassification [S1].
- **Limitations:** Assumes the integral can be approximated by discrete impulses, introducing bias [S1]. Requires a lookup table construction step [S1].

## Background
Originating from the work of Knoll et al., this method was introduced to enable interactive high-fidelity volume rendering with sharp transfer function features using fewer samples than conventional methods [S1]. It addresses the shortcomings of postclassification and preintegration when dealing with transfer functions containing sharp features approaching Dirac impulses [S1]. The technique borrows from ray differentials formulations of Igehy for its sampling strategy [S1].

## Sources
[S1] Volume Ray Casting with Peak Finding and Differential ..., https://www.sci.utah.edu/~knolla/avrc.pdf, fetched 2026-10-27
[S2] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
[S3] Combined volume and surface rendering with global illumination caching, https://doi.org/10.1007/s00371-023-02932-9, fetched 2026-10-26
