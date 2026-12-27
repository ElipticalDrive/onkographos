# ATLANTIS FPGA Volume Rendering Architecture

Also called: ATLANTIS computing board, hybrid FPGA/RISC volume rendering

## Overview
The ATLANTIS architecture is a hardware-accelerated volume rendering system that uses Field-Programmable Gate Arrays (FPGAs) reconfigured dynamically to define special-purpose processors for different operations, minimizing hardware redundancy [S1]. It solves the problem of efficient real-time volume visualization by offloading ray-casting, shading, and distance transform calculations from a host RISC processor to specialized FPGA logic [S1]. Unlike static ASIC solutions, ATLANTIS reuses the same physical hardware for different stages of the rendering pipeline (initialization, distance calculation, and rendering), trading configuration latency for flexibility and reduced silicon area [S1].

## How it works

### Inputs and Outputs
*   **Input:** 3D volume dataset (stored in external memory/subboard), ray parameters (origin, direction, length), transfer function (LUT), and reflectance map parameters [S1].
*   **Output:** 2D rendered image (framebuffer) [S1].

### Data Structures and Layout
The system maintains ray parameters in local FPGA RAM to overlap download times with rendering execution [S1]. For each ray, the following parameters are stored:
*   **Starting Point:** 3 components, 24 bits each (72 bits total) [S1].
*   **Minimal Distance to Next Sampling Point:** 3 components, 16 bits each (48 bits total) [S1].
*   **Maximal Ray Length:** 10 bits [S1].
Total storage per ray: 130 bits [S1].

### Configuration Modes
The FPGA is reconfigured into one of four modes. Each reconfiguration takes between 35 ms and 140 ms, depending on the number of FPGAs involved [S1].
1.  **Initialization:** Loads data into registers and memory. No computation occurs [S1].
2.  **LUT and Reflectance Map Adjusting:** Configures the Look-Up Table (LUT) for voxel gray value to opacity assignment and shading parameters. Used for loading data into registers and memory [S1].
3.  **Distance Calculation:** Reconfigures one FPGA with a two-pass non-linear digital filter to compute distance transforms. This determines the extension of transparent regions within the dataset, allowing the renderer to skip empty space [S1].
4.  **Rendering Configuration:** The active mode for image generation. It executes three tasks in parallel: downloading of ray parameters, implementation of the rendering algorithm, and upload of rendering results [S1].

### Algorithm Steps
The rendering process follows this sequence:
1.  **Initialization:** Host sends initialization commands. FPGA reconfigures to *Initialization* mode [S1].
2.  **Transfer Function Setup:** Host sends LUT and reflectance map data. FPGA reconfigures to *LUT and Reflectance Map Adjusting* mode to load these into internal memory [S1].
3.  **Distance Transform (Optional/Optimization):** If transparent region skipping is enabled, the FPGA reconfigures to *Distance Calculation* mode. It processes the volume data using a two-pass non-linear digital filter to determine transparent region extensions [S1].
4.  **Rendering Loop:**
    a.  FPGA reconfigures to *Rendering Configuration* mode [S1].
    b.  **Ray Parameter Download:** The host transfers ray parameters (origin, min distance, max length) for a bunch of rays to the FPGA's local parameter RAM. The system uses a multithreading granularity of an $8 \times 8$ bunch of rays (64 rays) [S1].
    c.  **Parallel Execution:** While ray parameters are being downloaded (or immediately after), the FPGA executes the rendering algorithm. The architecture is designed to overlap the parameter downloading time with the rendering time using the local FPGA storage [S1].
    d.  **Ray Casting & Compositing:** For each ray in the bunch, the FPGA samples the volume data. It uses the pre-computed distance information (if available) to skip transparent regions. It applies the transfer function (opacity/gray value mapping) and shading models defined in the LUT [S1].
    e.  **Result Upload:** The rendered image data is uploaded from the FPGA to the host memory via the PCI interface [S1].

### Pseudocode
The following pseudocode implements the host-side control flow [S1] and standard front-to-back compositing [G].

```python
def atlantis_render(volume_grid, tf_func, image_width, image_height, step_size=0.5):
    """
    Host-side driver and FPGA raycasting implementation for ATLANTIS.
    volume_grid: 3D array [Dx, Dy, Dz] of voxel intensities.
    tf_func: function(intensity) -> alpha in [0, 1].
    """
    # Constants from hardware specs
    RAYS_PER_BUNCH = 64  # 8x8 multithreading granularity [S1]
    RAY_ORIGIN_BITS = 24
    RAY_MIN_DIST_BITS = 16
    RAY_MAX_LEN_BITS = 10
    
    # 1. Initialization & 2. Transfer Function Setup
    # Host configures FPGA to INITIALIZATION mode, then LUT_ADJUSTING mode.
    # Bitstream loading and DMA transfers are handled by standard PCI/M-Link protocols.
    configure_fpga_mode("INITIALIZATION")
    configure_fpga_mode("LUT_ADJUSTING")
    upload_transfer_function(tf_func)
    
    # 3. Distance Calculation (Optional)
    # If transparent skipping is enabled, reconfigure to DISTANCE_CALCULATION mode.
    # The FPGA executes a two-pass non-linear digital filter on the volume grid.
    # configure_fpga_mode("DISTANCE_CALCULATION")
    # compute_distance_transform(volume_grid)
    
    # 4. Rendering Loop
    configure_fpga_mode("RENDERING")
    
    # Generate ray origins and directions for the image
    ray_bunches = generate_ray_bunches(image_width, image_height, RAYS_PER_BUNCH)
    
    for bunch in ray_bunches:
        # a. Download Ray Parameters
        # Each ray: origin (3x24 bit), min_dist (3x16 bit), max_len (10 bit)
        upload_ray_parameters(bunch)
        
        # b. Execute Rendering (FPGA internal logic)
        rendered_pixels = []
        for ray in bunch:
            # Initialize compositing accumulators [G]
            accum_color = 0.0
            accum_alpha = 0.0
            
            # Ray marching loop
            # t represents distance along the ray
            t = 0.0
            max_samples = int(ray.max_length / step_size) + 1
            
            for i in range(max_samples):
                # Skip if before minimal distance or beyond max length
                if t < ray.min_dist or t > ray.max_length:
                    t += step_size
                    continue
                
                # Calculate sample position
                pos_x = ray.origin_x + t * ray.dir_x
                pos_y = ray.origin_y + t * ray.dir_y
                pos_z = ray.origin_z + t * ray.dir_z
                
                # Sample volume (nearest-neighbor for simplicity, trilinear is standard [G])
                # Fixed indexing bug: use correct dimensions for each axis
                dx = len(volume_grid)
                dy = len(volume_grid[0])
                dz = len(volume_grid[0][0])
                voxel_idx = (int(pos_x) % dx, int(pos_y) % dy, int(pos_z) % dz)
                intensity = volume_grid[voxel_idx[0]][voxel_idx[1]][voxel_idx[2]]
                
                # Apply transfer function
                alpha = tf_func(intensity)
                
                # Front-to-back compositing [G]
                contrib = (1.0 - accum_alpha) * alpha
                accum_color += contrib * intensity
                accum_alpha += contrib
                
                # Early exit if fully opaque
                if accum_alpha >= 0.99:
                    break
                    
                t += step_size
            
            rendered_pixels.append(accum_color)
        
        # c. Upload Results
        download_rendering_results(rendered_pixels)

def configure_fpga_mode(mode: str):
    """Triggers FPGA reconfiguration. Time: 35ms to 140ms [S1]."""
    # Load bitstream to FPGA via CompactPCI backplane
    pass

def upload_transfer_function(tf_func):
    """Send LUT data via PCI/M-Link."""
    pass

def upload_ray_parameters(bunch):
    """Send 130 bits per ray to local FPGA RAM."""
    pass

def download_rendering_results(pixels):
    """Retrieve rendered pixel values via PCI DMA."""
    pass

def generate_ray_bunches(width, height, bunch_size):
    """Standard ray generation for image plane."""
    bunches = []
    current_bunch = []
    for y in range(height):
        for x in range(width):
            origin = (x * 0.1, y * 0.1, 0.0)
            direction = (0.0, 0.0, -1.0)
            current_bunch.append({
                'origin_x': origin[0], 'origin_y': origin[1], 'origin_z': origin[2],
                'dir_x': direction[0], 'dir_y': direction[1], 'dir_z': direction[2],
                'min_dist': 0.0, 'max_length': 100.0
            })
            if len(current_bunch) == bunch_size:
                bunches.append(current_bunch)
                current_bunch = []
    if current_bunch:
        bunches.append(current_bunch)
    return bunches
```

### Parameters and Typical Values
*   **Configuration Time:** 35 ms to 140 ms per mode [S1].
*   **Backplane Ports:** High-speed I/O of 1 GB/s @ 66 MHz, 2x 64-bit [S1].
*   **Host Interface:** PCI with two independent DMA channels, max throughput 125 MB/s [S1].
*   **M-Link:** FIFO-like point-to-point link, 80 MB/s LVDS implementation (similar to CERN S-Link) [S1].
*   **Multithreading Granularity:** 64 rays per bunch ($8 \times 8$) [S1].
*   **Performance:** 30 Hz for $256^3$ data sets [S1].

### Edge Cases and Pitfalls
*   **Configuration Latency:** The reconfiguration time (up to 140 ms) is significant compared to the rendering time [S1].
*   **Memory Bottleneck:** The performance of the FPGA system is limited by memory speed (limited to 100 MHz for most devices in the source context), whereas SDRAMs can reach 150 MHz and RDRAMs 500 MHz [S1].
*   **Transparent Region Skipping:** The effectiveness of the distance transform optimization depends on the amount of transparent space in the volume [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The FPGA requires local RAM for ray parameters (130 bits per ray) and internal buffers for the distance transform and rendering pipeline. Internal buffer sizes are Not given in the sources. [S1]
*   **Measured Performance:** 30 Hz for $256^3$ datasets [S1].
*   **Scaling:** The system scales with the number of FPGAs and the speed of the memory interface. However, the source notes that memory speed (100 MHz) is the bottleneck, limiting the potential performance gains from increased FPGA logic [S1].
*   **Strengths:** Flexibility via reconfigurable hardware allows adapting the pipeline for different algorithms (e.g., switching distance transform on/off) [S1]. Minimizes hardware by reusing FPGAs for different tasks [S1]. Provides hardware-level parallelism for ray casting and distance transforms [S1].
*   **Limitations:** Reconfiguration takes tens of milliseconds [S1]. Limited by the 100 MHz memory interface, which is slower than contemporary SDRAM/RDRAM [S1]. Requires careful management of DMA and data transfer between host and FPGA [S1].
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The ATLANTIS architecture was described in the paper "ATLANTIS: A hybrid approach combining the power of FPGA and RISC processor based on CompactPCI" by A. Kugel, H. Singpiel, J. Hesser, and R. Manner, presented at FPGA '99 in Monterey, CA, in 1999 [S1]. It was developed as a versatile hardware solution for volume rendering applications, integrating the full board complexity on a few FPGAs [S1]. The system uses a CompactPCI form factor and includes a subboard for volume memory storage [S1]. It is related to earlier systems like VIRIM (1995) but distinguishes itself by using FPGA reconfiguration for algorithmic optimization [S1]. The distance transform technique used for transparent region skipping is based on work by Levoy (1988) and others [S1].

## Sources
[S1] Volume Rendering FPGA Hardware, https://doi.org/10.5753/sbac-pad.1999.19799, fetched 2026-10-24
