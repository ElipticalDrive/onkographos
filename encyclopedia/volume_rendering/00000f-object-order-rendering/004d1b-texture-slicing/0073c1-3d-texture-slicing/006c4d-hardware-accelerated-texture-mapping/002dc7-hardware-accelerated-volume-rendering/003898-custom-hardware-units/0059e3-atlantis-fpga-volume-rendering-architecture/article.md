# ATLANTIS FPGA Volume Rendering Architecture

Also called: ATLANTIS computing board, hybrid FPGA/RISC volume rendering

## Overview
The ATLANTIS architecture is a hardware-accelerated volume rendering system that utilizes Field-Programmable Gate Arrays (FPGAs) reconfigured dynamically to perform specific computational tasks, thereby minimizing hardware redundancy [S1]. It solves the problem of efficient volume visualization by reconfiguring FPGA logic for different phases of the rendering pipeline, allowing adaptation to specific computational requirements while maintaining throughput via parallel ray processing [S1]. Unlike static ASIC solutions, ATLANTIS reloads its configuration for different computing tasks that occur during rendering [S1].

## How it works
The system operates as a hybrid FPGA/RISC architecture mounted on a CompactPCI board [S1]. The method relies on a sequence of configuration modes and parallel processing of ray bunches [S1].

### Inputs and Outputs
*   **Input:** 3D volume dataset, ray parameters, and transfer function data [S1].
*   **Output:** 2D rendered image buffer [S1].

### Data Structures and Layout
The system processes rays in multithreaded bunches with a granularity of $8 \times 8$ rays (64 rays per bunch) [S1]. Ray parameter RAM layout (per ray) stores the following fields [S1]: Starting point (3 $\times$ 24 bit), minimal distance to next sampling point (3 $\times$ 16 bit), and maximal ray length (10 bit) [S1]. Total per ray: $72 + 48 + 10 = 130$ bits [S1].

### Configuration Modes
The FPGA fabric is reconfigured into one of four distinct modes [S1]. Each reconfiguration takes between 35 ms and 140 ms, depending on the number of FPGAs involved [S1]. Initialization and LUT/reflectance map adjusting modes are used only for loading data into registers and memory [S1]. Distance calculation and rendering configuration modes are used for setting internal parameters for the rendering process concerning the shading process and the assignment of voxel gray value to opacities [S1]. The four modes are: Initialization, LUT and reflectance map adjusting, Distance calculation, and Rendering configuration [S1].

### Algorithm Steps
1.  Host configures FPGA to **Initialization** mode and loads initial data into registers and memory [S1].
2.  Host configures FPGA to **LUT and reflectance map adjusting** mode and loads transfer function data into memory [S1].
3.  Host configures one FPGA to **Distance calculation** mode [S1]. The FPGA executes a two-pass non-linear digital filter to determine the extension of transparent regions within the data set using distance transforms [S1].
4.  Host configures FPGA to **Rendering configuration** mode [S1]. The FPGA executes three tasks in parallel: downloading of ray parameters, implementation of the rendering algorithm, and upload of rendering results [S1]. To overlap parameter downloading time with rendering time, additional local storage (FPGA) is used [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def atlantis_render(volume_data, transfer_function, image_width, image_height):
    # Constants from [S1]
    RAY_BUNCH_SIZE_X = 8
    RAY_BUNCH_SIZE_Y = 8
    RAY_BUNCH_SIZE = RAY_BUNCH_SIZE_X * RAY_BUNCH_SIZE_Y  # 64 rays
    CONFIG_TIME_MIN = 35  # ms
    CONFIG_TIME_MAX = 140 # ms

    # Step 1: Initialization
    # Reconfigure FPGA to Initialization mode (35-140ms)
    fpga_reconfigure("INITIALIZATION")
    # Load initial data into registers and memory
    fpga_load_data(volume_data)

    # Step 2: LUT and Reflectance Map Adjusting
    # Reconfigure FPGA to LUT Adjusting mode (35-140ms)
    fpga_reconfigure("LUT_ADJUSTING")
    # Load transfer function data into memory
    fpga_load_data(transfer_function)

    # Step 3: Distance Calculation
    # Reconfigure one FPGA to Distance Calculation mode (35-140ms)
    fpga_reconfigure("DISTANCE_CALCULATION")
    # Execute two-pass non-linear digital filter to compute distance transforms
    distance_map = compute_distance_transform(volume_data)

    # Step 4: Rendering Configuration
    # Reconfigure FPGA to Rendering mode (35-140ms)
    fpga_reconfigure("RENDERING")

    # Initialize output image buffer
    image = [[0.0, 0.0, 0.0, 0.0] for _ in range(image_height * image_width)]

    # Process rays in 8x8 bunches
    for y in range(0, image_height, RAY_BUNCH_SIZE_Y):
        for x in range(0, image_width, RAY_BUNCH_SIZE_X):
            bunch_y_end = min(y + RAY_BUNCH_SIZE_Y, image_height)
            bunch_x_end = min(x + RAY_BUNCH_SIZE_X, image_width)
            current_bunch_size = (bunch_y_end - y) * (bunch_x_end - x)

            # Prepare ray parameters for the current bunch
            ray_parameters = []
            for by in range(y, bunch_y_end):
                for bx in range(x, bunch_x_end):
                    # [G] Standard perspective projection logic assumed for ray generation
                    origin = calculate_ray_origin(bx, by, image_width, image_height)
                    direction = calculate_ray_direction(bx, by, image_width, image_height)
                    max_length = calculate_max_ray_length(origin, direction)
                    step_size = 1.0
                    dx, dy, dz = normalize(direction) * step_size

                    # Pack parameters as per [S1] layout:
                    # Starting Point: 3x24 bit
                    # Min Distance: 3x16 bit
                    # Max Length: 10 bit
                    param = {
                        "origin": origin,
                        "step": (dx, dy, dz),
                        "max_length": max_length
                    }
                    ray_parameters.append(param)

            # Upload parameters to FPGA local RAM
            # [S1] This overlaps with rendering time
            fpga_upload_parameters(ray_parameters)

            # Execute rendering algorithm on FPGA
            # [S1] Parallel execution of download, render, upload
            rendered_bunch = fpga_execute_rendering(ray_parameters, volume_data, distance_map, transfer_function)

            # Download results
            # [S1] Upload of rendering results
            update_image_region(image, rendered_bunch, x, y, bunch_x_end - x, bunch_y_end - y)

    return image

def fpga_reconfigure(mode_name):
    """Reconfigures the FPGA fabric. Time taken: 35ms to 140ms depending on number of FPGAs [S1]."""
    pass

def fpga_load_data(data):
    """Loads data into FPGA registers/memory. Used for Initialization and LUT modes [S1]."""
    pass

def compute_distance_transform(volume):
    """Two-pass non-linear digital filter [S1]. Returns distance map."""
    pass

def fpga_upload_parameters(params):
    """Uploads ray parameters to FPGA local RAM [S1]."""
    pass

def fpga_execute_rendering(params, volume, dist_map, luts):
    """Implements the rendering algorithm [S1]. Processes 64 rays in parallel."""
    results = []
    for param in params:
        ray_result = cast_ray(param, volume, dist_map, luts)
        results.append(ray_result)
    return results

def cast_ray(param, volume, dist_map, luts):
    """Standard ray casting with distance transform skipping."""
    origin = param["origin"]
    step = param["step"]
    max_len = param["max_length"]
    color = (0.0, 0.0, 0.0, 0.0)
    alpha = 0.0
    t = 0.0
    while t < max_len:
        current_voxel = sample_volume(origin + t * step, volume)
        if current_voxel is not None:
            rgba = luts[current_voxel]
            alpha_new = alpha + (1 - alpha) * rgba[3]
            color = (
                color[0] + (1 - alpha) * rgba[0] * rgba[3],
                color[1] + (1 - alpha) * rgba[1] * rgba[3],
                color[2] + (1 - alpha) * rgba[2] * rgba[3],
                alpha_new
            )
            alpha = alpha_new
            if alpha >= 1.0:
                break
        t += step[0]
    return color

def calculate_ray_origin(x, y, w, h):
    return (x / w, y / h, 0.0)

def calculate_ray_direction(x, y, w, h):
    return (x / w - 0.5, y / h - 0.5, 1.0)

def calculate_max_ray_length(origin, direction):
    return 100.0

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def sample_volume(point, volume):
    return 128

def update_image_region(image, bunch, x, y, w, h):
    pass
```

### Parameters and Typical Values
*   **Multithreading Granularity:** 64 rays per bunch ($8 \times 8$) [S1].
*   **Backplane Ports:** High-speed I/O of 1 GB/s @ 66 MHz, 2 $\times$ 64-bit channels [S1].
*   **Host Interface (PCI):** Two independent DMA channels, max throughput 125 MB/s [S1].
*   **M-Link:** FIFO-like point-to-point link, 80 MB/s LVDS implementation (similar to CERN S-Link) [S1].
*   **Configuration Time:** 35 ms to 140 ms per mode [S1].
*   **Performance:** 30 Hz for $256^3$ data sets [S1].

### Edge Cases and Pitfalls
*   **Reconfiguration Latency:** Switching between modes incurs a significant delay (35-140 ms) [S1]. The system must minimize mode switches or overlap them effectively [S1]. The design overlaps parameter downloading with rendering to mitigate this [S1].
*   **Memory Bottleneck:** The performance of the FPGA system is limited by memory speed (limited to 100 MHz for most devices) [S1]. Recent SDRAMs achieve 150 MHz operation frequency, and RDRAMs allow data read out rates of up to 500 MHz [S1]. This suggests that without faster memory, the FPGA's computational power is underutilized compared to potential ASIC performance [S1].
*   **Data Transfer Overhead:** The PCI interface (125 MB/s) is significantly slower than the backplane (1 GB/s) [S1]. Large volume datasets must be managed carefully to avoid stalling the pipeline [S1].

## Operating characteristics
*   **Time Complexity:** The rendering time is dominated by the ray-casting computation and memory access [S1]. The system achieves 30 Hz for $256^3$ volumes [S1]. The reconfiguration overhead is amortized over the rendering of many frames or large datasets [S1].
*   **Memory Complexity:** Requires local FPGA RAM for ray parameters (130 bits per ray) and volume data [S1]. The architecture supports a subboard for volume memory [S1].
*   **Strengths:**
    *   **Flexibility:** FPGA reconfiguration allows optimizing hardware for specific tasks (distance transform, shading, ray casting) [S1].
    *   **Parallelism:** Processes 64 rays in parallel per bunch [S1].
    *   **Optimization:** Uses distance transforms to determine the extension of transparent regions within the data set [S1].
*   **Limitations:**
    *   **Memory Speed:** Bottlenecked by 100 MHz memory interfaces, limiting potential performance compared to faster SDRAM/RDRAM solutions [S1].
    *   **Reconfiguration Time:** Switching modes takes tens of milliseconds, requiring careful pipeline management [S1].
    *   **PCI Bandwidth:** Host interface throughput (125 MB/s) is low compared to internal backplane speeds, potentially limiting data upload/download rates [S1].
*   **When to Use:** Suitable for applications requiring high-quality volume rendering where hardware flexibility is valued over absolute peak performance [S1].
*   **When Not to Use:** When memory bandwidth is the primary bottleneck and faster memory (RDRAM) is available, an ASIC solution might be more efficient [S1]. Also not suitable for real-time applications requiring sub-millisecond reconfiguration times [S1].

## Background
The ATLANTIS architecture was described in the paper "ATLANTIS: A hybrid approach combining the power of FPGA and RISC processor based on CompactPCI" by A. Kugel, H. Singpiel, J. Hesser, and R. Manner, presented at FPGA '99 in Monterey, CA, in 1999 [S1]. It was developed as a versatile hardware solution for volume rendering, integrating the full board complexity on a few FPGAs [S1]. The system allows for the integration of a special-purpose subboard containing volume memory [S1]. It is one of the few hardware systems built at the time that combined algorithmic optimizations (like distance transforms) with hardware acceleration, alongside the VIRIM system from 1995 [S1].

## Sources
[S1] Volume Rendering FPGA Hardware, https://doi.org/10.5753/sbac-pad.1999.19799, fetched 2026-10-24
