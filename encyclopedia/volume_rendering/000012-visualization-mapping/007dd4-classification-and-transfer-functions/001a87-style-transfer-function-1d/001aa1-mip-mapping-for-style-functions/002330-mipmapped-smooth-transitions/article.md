# Mipmapped Smooth Transitions
## Overview
Mipmapped Smooth Transitions introduces smooth transitions based on mipmapping to allow temporal coherence and anti-aliasing in volume rendering [S1, unofficial]. It addresses visual artifacts caused by abrupt changes in sampling rates or data resolution during camera or volume movement [S1, unofficial].
## How it works
The method integrates mipmapping into the rendering pipeline to smooth out variations in sampling quality over time [S1, unofficial].

**Inputs:** Volume data, camera parameters, streaming parameters $N$ and $M$.
**Outputs:** Rendered frame with accumulated color and alpha.
**Data Structures:** Precomputed mipmaps analyzed for constant density [S1, unofficial]. A streaming grid defined by parameters $N$ and $M$ [S1, unofficial].
**Steps:**
1. Precompute mipmaps for the volume, analyzing them for constant density [S1, unofficial].
2. Cast rays through the volume for each pixel [G].
3. Select the mipmap level based on spatial coverage or distance, smoothing the selection over time to avoid popping artifacts [G].
4. Sample volume data from the selected mipmap level, adjusting the sampling rate to maintain visual consistency [G].
5. Composite samples front-to-back using standard volume rendering accumulation [G].

**Parameters:** $N=2$ and $M=16$ in the documented example [S1, unofficial].
**Edge Cases:** Degenerate rays or zero direction components require careful bounding box intersection to avoid infinite loops or missed samples [G]. Precision limits at high mipmap levels may cause blending artifacts between styles [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_frame(volume, camera, N, M, max_level=9):
    # Precomputed mipmaps analyzed for constant density [S1, unofficial]
    mipmaps = [downsample_3d(volume, 2**i) for i in range(max_level + 1)]
    output = [[0.0, 0.0, 0.0, 0.0] for _ in range(camera.height)]
    prev_level = 0.0
    for y in range(camera.height):
        for x in range(camera.width):
            ray_o, ray_d = camera.get_ray(x, y)
            t_min, t_max = compute_ray_bbox_intersection(ray_o, ray_d, volume.bounds)
            if t_min > t_max:
                output[y][x] = [0.0, 0.0, 0.0, 0.0]
                continue
            t = t_min
            acc_color = [0.0, 0.0, 0.0, 0.0]
            acc_alpha = 0.0
            while t < t_max:
                pos = ray_o + ray_d * t
                # Select mipmap level based on coverage/distance, smoothed over time [G]
                target_level = max(0, min(max_level, int(t * 0.1)))
                level = prev_level + 0.5 * (target_level - prev_level)
                prev_level = level
                density = sample_mipmap_trilinear(mipmaps, level, pos)
                color, alpha = transfer_function(density)
                # Front-to-back accumulation
                contribution = alpha * (1.0 - acc_alpha)
                acc_color = [c + col * contribution for c, col in zip(acc_color, color)]
                acc_alpha += contribution
                if acc_alpha > 0.99:
                    break
                # Step size scales with mipmap level to match sampling rate to resolution
                step = camera.voxel_size * (2**level)
                t += step
            output[y][x] = acc_color
    return output

def downsample_3d(vol, factor):
    new_shape = [(s + factor - 1) // factor for s in vol.shape]
    new_vol = [[[0.0]*new_shape[2] for _ in range(new_shape[1])] for _ in range(new_shape[0])]
    for i in range(new_shape[0]):
        for j in range(new_shape[1]):
            for k in range(new_shape[2]):
                s, count = 0.0, 0
                for di in range(factor):
                    for dj in range(factor):
                        for dk in range(factor):
                            ni, nj, nk = i*factor+di, j*factor+dj, k*factor+dk
                            if ni < vol.shape[0] and nj < vol.shape[1] and nk < vol.shape[2]:
                                s += vol[ni][nj][nk]
                                count += 1
                new_vol[i][j][k] = s / count if count > 0 else 0.0
    return new_vol

def sample_mipmap_trilinear(mipmaps, level, pos):
    idx = int(level)
    frac = level - idx
    idx = max(0, min(idx, len(mipmaps)-1))
    next_idx = min(idx + 1, len(mipmaps)-1)
    v000 = trilinear(mipmaps[idx], pos)
    v100 = trilinear(mipmaps[next_idx], pos)
    return v000 * (1.0 - frac) + v100 * frac

def trilinear(vol, pos):
    x, y, z = pos
    ix, iy, iz = int(x), int(y), int(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    ix = max(0, min(ix, vol.shape[0]-1))
    iy = max(0, min(iy, vol.shape[1]-1))
    iz = max(0, min(iz, vol.shape[2]-1))
    def get_val(dx, dy, dz):
        nx, ny, nz = ix+dx, iy+dy, iz+dz
        if 0 <= nx < vol.shape[0] and 0 <= ny < vol.shape[1] and 0 <= nz < vol.shape[2]:
            return vol[nx][ny][nz]
        return 0.0
    c00 = get_val(0,0,0)*(1-fx) + get_val(1,0,0)*fx
    c01 = get_val(0,1,0)*(1-fx) + get_val(1,1,0)*fx
    c10 = get_val(0,0,1)*(1-fx) + get_val(1,0,1)*fx
    c11 = get_val(0,1,1)*(1-fx) + get_val(1,1,1)*fx
    return (c00*(1-fy) + c01*fy)*(1-fz) + (c10*(1-fy) + c11*fy)*fz

def transfer_function(density):
    return [density, density, density, density * 0.5]
```
## Subtopics

### [DVR-MIP Interpolation](5856-dvr-mip-interpolation.md)
A dynamic technique that interpolates between Direct Volume Rendering (DVR) and Maximum Intensity Projection (MIP) based on interaction semantics. It reveals inner data structures by leveraging DVR's transparency for context and MIP's high-contrast visibility for salient features. Choose it when static rendering modes fail to show occluded details like vascular structures during exploration.

## Operating characteristics
- **Performance:** Achieves 2040 Hz with smooth mipmapping on a simulated $8192^3$ volume ($1024^3$ copied 8 times per axis), compared to 60 fps without it [S1, unofficial].
- **Memory:** Minimizes GPU memory usage via a compact data structure [S1, unofficial].
- **Quality:** Provides temporal coherence and anti-aliasing [S1, unofficial].
## Background
Demonstrated on a detailed trabecular bone scan [S1, unofficial]. Showed real-time performance with high-quality volume rendering is possible, avoiding most CPU interaction and minimizing GPU memory usage [S1, unofficial]. Smooth transitions based on mipmapping were a key contribution to achieving temporal coherence [S1, unofficial].
## Sources
[S1] [PDF] Ray-Guided Streaming for Efficient and Detailed Voxel Rendering, https://www-sop.inria.fr/reves/Basilic/2009/CNLE09/CNLE09.pdf, fetched 2026-10-26 (unofficial)
