# Parallel Direct Compositing

Also called: Direct compositing method

## Overview
Parallel Direct Compositing is a distributed memory volume rendering technique where image compositing is performed directly across processors following the subdivision of the data domain [S1, unofficial]. Unlike tiled approaches that require complex synchronization or reduction trees, this method relies on a host processor to collect and combine subimages, accepting a serial bottleneck in display rates in exchange for simplified communication logic and decreasing relative communication costs as processor count increases [S1, unofficial].

## How it works
**Inputs:**
- A 3D volume dataset [S1, unofficial].
- A distributed memory environment with $p$ processors [S1, unofficial].
- A bidirectional torus network topology [S1, unofficial].

**Outputs:**
- A final 2D composite image of resolution $n$ pixels [S1, unofficial].

**Data Structures:**
- **Subimages:** Each processor $i$ maintains a local buffer containing the rendered portion of the final image corresponding to its assigned data block [S1, unofficial]. The layout is a standard 2D pixel array [G].
- **Global State:** Not explicitly maintained during compositing; the host processor manages the aggregation logic [S1, unofficial].

**Steps:**
1. **Domain Subdivision:** The 3D data domain is subdivided into blocks [S1, unofficial]. Each block is assigned to a specific processor in the distributed system [S1, unofficial].
2. **Local Rendering:** Each processor independently renders its assigned data block into a local subimage [S1, unofficial]. This rendering phase is independent, but the subsequent compositing phase requires inter-processor communication to combine the subimages [S1, unofficial].
3. **Subimage Transmission:** Processors transmit their local subimages to a designated host processor [S1, unofficial]. The transmission occurs over the network (e.g., bidirectional torus) [S1, unofficial].
4. **Aggregation:** The host processor invokes a library function to collect all incoming subimages and combine them into the final image [S1, unofficial].
5. **Display:** The final image is displayed on a remote workstation or stored [S1, unofficial].

**Formulas:**
The communication cost $C_{comm}$ for the compositing phase on a bidirectional torus is modeled as [S1, unofficial]:

$$ C_{comm} = C_1 \cdot p \cdot n \cdot t_{trans} + C_2 \cdot t_{overhead} $$

Where:
- $p$: Number of processors [S1, unofficial].
- $n$: Number of pixels in the image [S1, unofficial].
- $t_{trans}$: Per-pixel transfer cost [S1, unofficial].
- $t_{overhead}$: Per-message overhead [S1, unofficial].
- $C_1, C_2$: Positive constants smaller than 1, representing efficiency factors of the network and protocol [S1, unofficial].

**Parameters:**
- Typical values for $C_1$ and $C_2$ are not specified, only that they are positive constants $< 1$ [S1, unofficial].
- Network topology: Bidirectional torus [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Serial Bottleneck:** The display rate is limited by the serial data stream resulting from the host processor collecting subimages [S1, unofficial].
- **Network Latency:** Performance is further degraded by network latency, particularly as the number of processors increases if the per-message overhead $t_{overhead}$ dominates [S1, unofficial].
- **Mitigation:** Image compression techniques can be applied to alleviate bandwidth and latency issues, though direct transfer is often used for large-scale scientific simulations where frame rates are not critical [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_direct_compositing(local_volume, image_w, image_h, rank, total_ranks, is_host, ray_origin, ray_dir, step_size, vol_min, vol_max):
    # Step 1 & 2: Render local data block to a local subimage (RGBA pixels)
    subimage = [[None for _ in range(image_w)] for _ in range(image_h)]
    for y in range(image_h):
        for x in range(image_w):
            subimage[y][x] = render_pixel(local_volume, x, y, image_w, image_h, ray_origin, ray_dir, step_size, vol_min, vol_max)

    if is_host:
        # Step 3 & 4: Host collects subimages and combines them
        # Initialize final image with the host's own subimage
        final_image = [row[:] for row in subimage]
        # Receive and combine subimages from all worker ranks
        for r in range(total_ranks):
            if r == rank:
                continue
            worker_subimage = receive_subimage(r, image_w, image_h)
            final_image = combine_subimages(final_image, worker_subimage)
        return final_image
    else:
        # Step 3: Worker sends its subimage to the host
        send_subimage(0, subimage)
        return None

def render_pixel(volume, x, y, image_w, image_h, ray_origin, ray_dir, step_size, vol_min, vol_max):
    # [G] Standard front-to-back volume compositing along a ray
    ray_o = ray_origin
    ray_d = ray_dir
    # Normalize direction
    len_d = (ray_d[0]**2 + ray_d[1]**2 + ray_d[2]**2)**0.5
    ray_d = [ray_d[0]/len_d, ray_d[1]/len_d, ray_d[2]/len_d]

    # Initialize compositing state
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    t = 0.0
    # Ray march through volume bounds
    while t < 100.0:
        sample_pos = [ray_o[i] + t * ray_d[i] for i in range(3)]
        density, r, g, b = sample_volume(volume, sample_pos, vol_min, vol_max)
        # Front-to-back compositing
        alpha_new = density * step_size
        alpha = 1.0 - (1.0 - alpha) * (1.0 - alpha_new)
        color = [color[i] + (1.0 - alpha) * r * alpha_new for i in range(3)]
        if alpha >= 1.0:
            break
        t += step_size
    return [color[0], color[1], color[2], alpha]

def sample_volume(volume, pos, vol_min, vol_max):
    # [G] Trilinear interpolation and transfer function
    # Returns (density, r, g, b)
    nx = (pos[0] - vol_min[0]) / (vol_max[0] - vol_min[0])
    ny = (pos[1] - vol_min[1]) / (vol_max[1] - vol_min[1])
    nz = (pos[2] - vol_min[2]) / (vol_max[2] - vol_min[2])
    # Simple density/transfer function to ensure non-zero output
    density = 0.5 + 0.5 * (nx + ny + nz) / 3.0
    return (density, density * 0.8, density * 0.6, density * 0.9)

def combine_subimages(target, source):
    # [G] Combines two full-resolution subimages using front-to-back alpha blending
    # Assumes source is rendered from a volume block behind target's block
    new_image = [[None for _ in range(len(target[0]))] for _ in range(len(target))]
    for y in range(len(target)):
        for x in range(len(target[0])):
            c1, a1 = target[y][x][:3], target[y][x][3]
            c2, a2 = source[y][x][:3], source[y][x][3]
            new_a = 1.0 - (1.0 - a1) * (1.0 - a2)
            new_c = [c1[i] * a1 + c2[i] * a2 * (1.0 - a1) for i in range(3)]
            new_image[y][x] = new_c + [new_a]
    return new_image

def receive_subimage(sender_rank, w, h):
    # [G] Blocks until a message of size w*h*4 floats arrives from sender_rank
    return [[None for _ in range(w)] for _ in range(h)]

def send_subimage(receiver_rank, data):
    # [G] Sends the 2D list of RGBA pixels to receiver_rank
    pass
```

## Subtopics

### Parallel Projection (PP) Method
A compositing method on a mesh network with $P_{row}$ row processors and $P_{col}$ column processors, taking $(P_{row} + P_{col} - 2)$ communication steps [S2, unofficial]. The best-case total time occurs when $P_{row} = P_{col} = \sqrt{P}$, yielding $T_{total}(PP) = (2\sqrt{P} - 2)T_s + (1 - 1/P)(T_p + T_o)A$ [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- The rendering phase is scalable with no communication required [S1, unofficial].
- The compositing communication cost is given by $C_1 \cdot p \cdot n \cdot t_{trans} + C_2 \cdot t_{overhead}$ [S1, unofficial].
- Analysis shows that communication cost decreases as the number of processors $p$ increases, making the method acceptable for large $p$ [S1, unofficial].

**Measured Performance:**
Tests on an Intel Paragon XP/S (NASA Langley Research Center) with a $256 \times 256$ image and $60^3$ data points [S1, unofficial]:

| Nodes | Raw Compositing (s) | Communication Compositing (s) |
| :--- | :--- | :--- |
| 125 | 0.0455 | 0.0612 |
| 216 | 0.0310 | 0.0583 |

Scaling analysis for simulation and resampling on the same hardware (8 to 216 nodes) [S1, unofficial]:
- Simulation compute time: 10.665s (8 nodes) $\rightarrow$ 0.4109s (216 nodes) [S1, unofficial].
- Resampling time: 13.01s (8 nodes) $\rightarrow$ 0.681s (216 nodes) [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Simple communication pattern; communication overhead decreases relative to compute as processors increase; no synchronization barriers during rendering [S1, unofficial].
- **Limitations:** Display rates are limited by the serial collection of subimages on the host; performance degrades with high network latency [S1, unofficial].

**When to Use:**
- Suitable for large-scale scientific simulations on massively parallel computers where interactive frame rates are not the primary constraint, and the simulation does not run multiple time steps per second [S1, unofficial].
- Best used when the network topology supports efficient bulk data transfer (e.g., torus) and a dedicated host processor is available for aggregation [S1, unofficial].

## Background
Parallel Direct Compositing was developed and analyzed in the context of runtime volume visualization for parallel Computational Fluid Dynamics (CFD) [S1, unofficial]. The library was implemented in C/C++ using Intel's native communication library NX on a 72-node Intel Paragon XP/S operated at the NASA Langley Research Center [S1, unofficial]. The analysis was consistent with Neumann's results regarding communication costs [S1, unofficial]. The approach was designed for distributed memory message-passing environments, with suggestions for future portability using MPI or PVM [S1, unofficial].

## Sources
[S1] DTIC ADA302573: Runtime Volume Visualization for Parallel CFD., https://archive.org/details/DTIC_ADA302573, fetched 2026-10-26 (unofficial)
[S2] PDF A Rotate-Tiling Image Compositing Method for Sort-Last Parallel Volume ..., https://ychung1103.github.io/Journal/2004-JISE.pdf, fetched 2026-10-29 (unofficial)
