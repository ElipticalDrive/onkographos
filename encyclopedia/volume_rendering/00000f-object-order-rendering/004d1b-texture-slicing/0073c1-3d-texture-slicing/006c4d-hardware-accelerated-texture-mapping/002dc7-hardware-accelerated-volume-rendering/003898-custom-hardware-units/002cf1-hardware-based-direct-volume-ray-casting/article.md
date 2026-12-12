# Hardware-based Direct Volume Ray Casting

Also called: VIRIM, VIRIM DSP shading, VIRIM Ray-Casting Unit

## Overview
Hardware-based Direct Volume Ray Casting is a specialized object-order rendering architecture that utilizes programmable Digital Signal Processors (DSPs) to perform ray casting, shading, and compositing directly on volume data [S1, S2]. It solves the problem of achieving high-quality, flexible illumination (including shadows) and real-time performance in volume visualization by offloading the computationally intensive sample processing from the host CPU to dedicated hardware [S1]. Unlike general-purpose GPU ray casting, this method relies on a fixed set of DSPs coupled with a specific geometry resampling unit, prioritizing image quality and algorithmic flexibility over the massive parallelism of modern GPUs [S1, S2]. It builds on [Custom Hardware Units](8284-custom-hardware-units.md) by implementing the ray-casting phase in dedicated signal processing hardware rather than fixed-function pipelines or FPGAs [G].

## How it works
The architecture consists of a geometry unit that resamples the volume and a ray-casting unit composed of DSPs that interpret these samples [S2].

### Inputs and Outputs
*   **Input:** Rotated volume dataset containing density and gradient values (16-bit precision) [S2].
*   **Output:** Final rendered image composed of scanlines [S2].

### Data Structures
*   **Sample Data:** Density and gradient values for volume elements, stored in 16-bit format [S2].
*   **FIFO Buffer:** Asynchronous buffer between the geometry unit and DSPs to decouple processing speeds [S2].
*   **Local DSP Memory:** Stores computed scanlines for each DSP [S2].
*   **Voxel Combination Unit (VCU):** A hardware node in the Ray Projection Tree variant that combines two voxel values [S3].

### Steps
1.  **Geometry Resampling:** The geometry unit processes the rotated dataset and generates sample density and gradient values [S2].
2.  **Data Transmission:** Sample values are transmitted from the geometry unit to the ray-casting units over a global bus [S1, S2]. The bus has a peak transfer rate of 240 MBytes/sec at 40 MHz [S2]. A memory architecture using buffers and pre-fetching enhances bandwidth utilization, achieving a sample processing efficiency ($P_s$) of 0.2, though this increases the voxel re-fetch factor ($V$) [S1].
3.  **FIFO Reception:** Each DSP receives sample values from an asynchronous FIFO buffer [S2]. This mechanism decouples the faster geometry unit from the slower DSPs, as the geometry unit operates approximately 16 times faster than a DSP for the Heidelberg Raytracing algorithm [S2].
4.  **DSP Processing:** DSPs compute the interaction of light and material for each volume element [S2]. Computation takes 15 clock cycles per volume element [S2]. Any shading model can be implemented, provided all data for calculations remains in one sample plane [S2]. One or more scanlines of the resulting projection are calculated per DSP [S2].
5.  **Result Collection:** A local master CPU collects all scanlines from the DSP local memories and transfers the final image results to the host system [S2]. No inter-DSP communication is necessary for the current visualization model [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
BUS_PEAK_RATE = 240 * 1024 * 1024  # 240 MBytes/sec
DSP_CLOCK_CYCLES_PER_VOXEL = 15
DATA_PRECISION_BITS = 16

# Helper definitions
class GeometryResampler:
    def resample(self, volume_data, camera_params):
        # Simulates rotation and extraction of density/gradient values
        return [{"density": v, "gradient": [0.0, 0.0, 0.0]} for v in volume_data]

class FIFOBuffer:
    def __init__(self):
        self.queue = []
    def load_from_bus(self, stream):
        self.queue.extend(stream)
    def read_all(self):
        data = self.queue
        self.queue = []
        return data

class DSP:
    def process_samples(self, samples, precision_bits):
        # Simulates 15-cycle shading/compositing per voxel
        output_scanline = []
        for voxel in samples:
            density = voxel["density"]
            gradient = voxel["gradient"]
            # Placeholder for actual shading model [G]
            color = density * 0.5 + sum(gradient) * 0.1
            output_scanline.append(color)
        return output_scanline

class LocalMasterCPU:
    def collect_and_transfer(self, scanlines):
        # Collects scanlines and transfers to host
        result = []
        for line in scanlines:
            result.extend(line)
        return result

# Main Rendering Loop
def render_volume(volume_data, camera_params):
    # 1. Geometry Resampling
    sample_stream = GeometryResampler().resample(volume_data, camera_params)

    # 2. Data Transmission to DSPs
    num_dsp = 4
    fifo_buffers = [FIFOBuffer() for _ in range(num_dsp)]
    ray_casting_units = [DSP() for _ in range(num_dsp)]

    # Distribute samples to FIFO buffers
    chunk_size = len(sample_stream) // num_dsp
    for i in range(num_dsp):
        fifo_buffers[i].load_from_bus(sample_stream[i*chunk_size:(i+1)*chunk_size])

    # 3. DSP Processing
    scanlines = []
    for i, dsp in enumerate(ray_casting_units):
        scanline = dsp.process_samples(fifo_buffers[i].read_all(), precision_bits=DATA_PRECISION_BITS)
        scanlines.append(scanline)

    # 4. Result Collection
    final_image = LocalMasterCPU().collect_and_transfer(scanlines)
    return final_image
```

### Parameters
*   **Bus Clock:** 40 MHz [S2].
*   **Data Precision:** 16 bits for density and gradient values [S2].
*   **DSP Processing Time:** 15 clock cycles per volume element [S2].
*   **Geometry Speed Ratio:** Geometry unit is ~16x faster than a single DSP [S2].
*   **Sample Processing Efficiency ($P_s$):** 0.2 (with pre-fetch memory architecture) [S1].

### Edge Cases and Pitfalls
*   **Memory Bandwidth:** The global bus between the re-sampling hardware and rendering hardware limits sample processing efficiency [S1].
*   **Dataset Duplication:** In multi-module configurations, each engine must duplicate the entire dataset, increasing memory requirements [S1].
*   **Inter-DSP Communication:** The current model assumes no communication between DSPs is necessary; complex global illumination requiring inter-DSP data exchange is not supported in the base design [S2].

## Subtopics

### Ray Projection Tree
A hardware mechanism structured as a hierarchical binary tree of $n-1$ Voxel Combination Units (VCUs) that accepts $n$ voxels along a viewing ray at the leaves and produces the final pixel color at the root [S3]. It sets itself apart by supporting various projection schemes (first/last opaque, max/min voxel value, weighted summation, compositing) unlike the original beam projection mechanism [S3]. It is chosen when high-throughput, fixed-function projection is required for specific volume rendering techniques [S3].
*   **Definition:** A hierarchical pipeline where each VCU combines two input voxels into an output voxel value [S3].
*   **Steps:**
    1.  Feed $n$ input voxels comprising a ray into $n/2$ VCUs [S3].
    2.  Each VCU combines two input voxels into an output voxel value in 7 time units, producing $n/2$ results [S3].
    3.  Feed the $n/2$ results into the next stage of the tree (containing $n/4$ VCUs) while simultaneously feeding the next ray of $n$ voxels into the first stage [S3].
    4.  After an initialization time of $7 \log n$ time units, the tree processes $\log n$ rays simultaneously in a pipeline fashion, producing a new pixel color every 7 time units [S3].
*   **Parameters:** VCU Latency: 7 time units per combination [S3]. Initialization Time: $7 \log n$ time units [S3].
*   **Layout:** Hierarchical binary tree of $n-1$ VCUs [S3].
*   **Comparison:** Supports first/last opaque, max/min voxel value, weighted summation, and compositing, unlike the original beam projection mechanism which was limited [S3].

## Operating characteristics
*   **Time Complexity:** The Ray Projection Tree variant achieves a throughput of one pixel color every 7 time units after an initialization phase of $7 \log n$ time units [S3]. The DSP-based VIRIM architecture processes each volume element in 15 clock cycles [S2].
*   **Memory Complexity:** Requires duplication of the entire dataset per engine in multi-module configurations [S1]. Local memory is used in DSPs to store scanlines [S2].
*   **Measured Performance:** A VIRIM module consists of four boards (36x39 cm²), with four modules fitting into one crate [S2]. For a 256x256x128 dataset, the frame rate is 2.5 Hz [S2].
*   **Scaling:** Performance can be increased by using multiple engines, but each engine must duplicate the entire dataset [S1]. In large multi-module configurations, sample processing efficiency per module may decrease due to network overhead [S1].
*   **Strengths:** High image quality, flexible illumination model including shadows, support for various shading and interpolation algorithms via programmable DSPs [S1, S2]. No random memory accesses in the object-order algorithm [S1].
*   **Limitations:** Limited by global bus bandwidth between geometry and rendering hardware [S1]. Geometry unit speed mismatch with DSPs requires buffering [S2]. FPGA implementations of similar array-based architectures scale with $O(n^2)$ hardware requirements [S1].
*   **When to use:** When high-quality, flexible shading (shadows) is required and hardware resources allow for dedicated DSP-based rendering [S1, S2].
*   **When not to use:** When massive parallelism or dynamic scene updates requiring frequent dataset duplication are needed, or when inter-DSP communication is required [S1, S2].

## Background
The VIRIM architecture was developed as part of research into hardware-based volume rendering, focusing on image quality and flexible illumination [S1, S2]. The architecture was designed to address the limitations of earlier hardware approaches by using programmable DSPs to allow for complex shading models like shadows [S1]. The Ray Projection Tree variant was introduced as an extension for arbitrary parallel projection systems [S3].

## Sources
[S1] Ray Casting Architectures for Volume Visualization, https://vcg.seas.harvard.edu/publications/19990101-ray-casting-architetures-for-volume-visualization/paper, fetched 2026-10-27
[S2] Three Architectures for Volume Rendering, https://vcg.seas.harvard.edu/publications/19950801-three-architectures-for-volume-rendering/paper, fetched 2026-10-29
[S3] An Extended Volume Visualization System for Arbitrary Parallel Projection, https://doi.org/10.2312/eggh/eggh92/064-069, fetched 2026-10-29
