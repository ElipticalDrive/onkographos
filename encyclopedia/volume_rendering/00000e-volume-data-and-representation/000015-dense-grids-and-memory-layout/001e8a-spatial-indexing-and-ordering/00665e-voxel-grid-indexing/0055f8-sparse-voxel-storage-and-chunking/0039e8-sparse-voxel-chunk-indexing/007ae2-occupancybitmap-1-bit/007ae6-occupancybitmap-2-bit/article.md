# OccupancyBitmap (2-bit)

Also called: 2-bit OccupancyBitmap, Demand-driven streaming bitmap

## Overview
An extension of the 1-bit OccupancyBitmap that uses 2 bits per voxel to store both occupancy status and a per-frame 'ray-touched' bit, enabling demand-driven sparse voxel streaming by logging which voxels contributed to a pixel [S1, unofficial]. Unlike frustum culling, which assumes a specific view direction and can mispredict during VR head rotation, this method is omnidirectional and VR-correct because it relies on actual ray intersection data rather than geometric assumptions [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Atlas dimensions (`atlas_w`, `atlas_h`), voxel coordinates (`ax`, `ay`), and a `chunk_size` parameter [S1, unofficial].
- Output: A set of chunk coordinates `{(cx, cy, cz)}` representing voxels that were touched by rays in the current frame, used to drive a streaming system [S1, unofficial].

**Data Structures:**
The bitmap stores 2 bits per voxel packed along the X-axis to maintain cache locality [S1, unofficial].
- **Bit 0 (Occupancy):** Indicates if the voxel is populated (baked offline) [S1, unofficial].
- **Bit 1 (Touched):** Indicates if the voxel was intersected by a ray in the current frame [S1, unofficial].
- **Size:** For a $4096^2$ atlas, storage doubles to 4 MB [S1, unofficial]. This remains significantly smaller (32×) than an RGBA8 summary atlas for the same resolution [S1, unofficial].

**Parameters:**
- `bits_per_voxel`: Set to 2 to enable this mode [S1, unofficial].
- `chunk_size`: Typically 16, used to reduce the touched voxel set to chunk keys [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:** Construct the bitmap with `bits_per_voxel=2` [S1, unofficial].
2. **Bake Occupancy:** Set occupancy bits for populated voxels offline [S1, unofficial].
3. **Per-Frame Reset:** Clear the touched bits at the start of the frame using a masked AND operation to preserve occupancy [S1, unofficial].
4. **Ray Marching (GPU):** During rendering, the raymarcher updates the touched bit for any voxel it terminates in or passes through via atomic operations [S1, unofficial].
5. **Reduction (CPU):** After rendering, reduce the touched voxel bits to chunk keys by OR-reducing the touched bits within each chunk [S1, unofficial].
6. **Streaming:** Pass the chunk keys to the streaming system for SSD fetch and eviction [S1, unofficial].
7. **Cleanup:** Clear touched bits for the next frame [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class OccupancyBitmap2Bit:
    def __init__(self, atlas_w, atlas_h, bits_per_voxel=2):
        self.atlas_w = atlas_w
        self.atlas_h = atlas_h
        self.bits_per_voxel = bits_per_voxel
        self.size_bytes = (atlas_w * atlas_h * bits_per_voxel) // 8
        self.data = bytearray(self.size_bytes)

    def set(self, ax, ay):
        idx = (ay * self.atlas_w + ax) * 2
        self.data[idx // 8] |= (1 << (idx % 8))

    def set_touched(self, ax, ay):
        idx = (ay * self.atlas_w + ax) * 2 + 1
        self.data[idx // 8] |= (1 << (idx % 8))

    def clear_touched(self):
        mask = bytearray(self.size_bytes)
        for i in range(self.size_bytes):
            mask[i] = 0x55
        for i in range(self.size_bytes):
            self.data[i] &= mask[i]

    def touched_chunks(self, chunk_size=16):
        chunks = set()
        for cy in range(0, self.atlas_h, chunk_size):
            for cx in range(0, self.atlas_w, chunk_size):
                touched = False
                for dy in range(cy, min(cy + chunk_size, self.atlas_h)):
                    for dx in range(cx, min(cx + chunk_size, self.atlas_w)):
                        idx = (dy * self.atlas_w + dx) * 2 + 1
                        if (self.data[idx // 8] >> (idx % 8)) & 1:
                            touched = True
                            break
                    if touched: break
                if touched:
                    chunks.add((cx // chunk_size, cy // chunk_size, 0))
        return chunks
```

**Edge Cases and Pitfalls:**
- **VR Correctness:** The method is omnidirectional and correctly handles per-eye VR frustums, equirectangular 360° spheres, and planar FPV because it logs actual ray hits [S1, unofficial]. Frustum culling would fail here due to head rotation [S1, unofficial].
- **Precision:** The touched bit is per-frame and must be cleared every frame to avoid accumulating stale data [S1, unofficial].
- **Occupancy Preservation:** `clear_touched()` must use a masked AND operation to preserve the occupancy bit (Bit 0) while clearing Bit 1 [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Clearing touched bits takes ~10 µs [S1, unofficial]. Reducing touched voxels to chunks takes ~0.5 ms for a 4 MB bitmap [S1, unofficial].
- **Memory Complexity:** 2 bits per voxel, resulting in 4 MB for a $4096^2$ atlas [S1, unofficial].
- **Strengths:** Omnidirectional correctness; no view-direction assumptions; precise demand-driven streaming; low memory overhead compared to full texture atlases [S1, unofficial].
- **Limitations:** Requires GPU atomic operations for the touched bit; CPU reduction step adds latency [S1, unofficial].
- **When to use:** When streaming sparse voxel data based on actual rendering activity, especially in VR or omnidirectional viewing contexts where frustum culling is unreliable [S1, unofficial].

## Background
This technique is an extension of the 1-bit OccupancyBitmap, adding a per-frame touch bit to enable demand-driven streaming [S1, unofficial]. It is conceptually similar to UE5 Nanite (triangle clusters) and id Tech 5 MegaTexture (2D textures), but applied to voxels with a UVW bijection [S1, unofficial]. The 2-bit mode was introduced on 2026-05-20 [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
