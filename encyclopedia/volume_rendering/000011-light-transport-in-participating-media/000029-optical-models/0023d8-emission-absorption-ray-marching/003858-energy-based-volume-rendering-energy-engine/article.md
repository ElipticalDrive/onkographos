# Energy-based Volume Rendering (Energy Engine)

Also called: Energy Mode Rendering, VTK-m Energy Tracing

## Overview
Energy-based Volume Rendering is a deterministic ray-marching technique that separates absorption/scattering (primary field) and emission (secondary field) into distinct ray buffers, processed in `ENERGY_MODE` by a connectivity-based ray tracer [S1, unofficial]. It differs from standard emission-absorption ray marching by maintaining separate accumulation paths for primary optical depth and secondary emission energy [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured dataset containing scalar fields for absorption/scattering coefficients and optionally for emission coefficients [S1, unofficial].
*   **Output:** A rendered image where pixel values represent the accumulated energy, derived from the primary absorption buffer and the secondary emission buffer [S1, unofficial].

**Data Structures:**
The method relies on the `RenderSettings` struct to configure the tracer [S1, unofficial]. The struct contains the following fields:
*   `m_render_mode`: Enum (`RenderMode`). Controls the rendering pass type.
*   `m_scattering_type`: Enum (`ScatteringType`). Defines the scattering model.
*   `m_ray_scope`: Enum (`RayScope`). Defines the ray traversal scope.
*   `m_color_table`: String identifier for the transfer function/color map (e.g., `"cool2warm"`).
*   `m_primary_field`: String name of the dataset array containing absorption/scattering coefficients.
*   `m_secondary_field`: String name of the dataset array containing emission coefficients. An empty string disables emission.
*   `m_volume_settings`: Struct containing volume-specific settings.
*   `m_energy_settings`: Struct containing energy-specific settings.
*   `m_path_lengths`: Boolean flag (default `false`) [S1, unofficial].

**Parameters:**
*   `m_unit_scalar`: Float scaling factor for energy values during tracing. Default: `1.0` [S1, unofficial].
*   `m_render_mode`: Default: `volume` (supports `energy`) [S1, unofficial].
*   `m_scattering_type`: Default: `non_scattering` [S1, unofficial].
*   `m_ray_scope`: Default: `global_rays` [S1, unofficial].
*   `m_color_table`: Default: `"cool2warm"` [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Create a `ConnectivityProxy` from the input dataset and set its render mode to `ENERGY_MODE` [S1, unofficial].
2.  **Primary Field Assignment:** Assign the dataset array specified by `m_primary_field` to the tracer [S1, unofficial].
3.  **Secondary Field Assignment:** If `m_secondary_field` is not empty, assign the corresponding dataset array as the emission field [S1, unofficial].
4.  **Primary Ray Buffer Setup:** Initialize the primary ray buffer (index 0) with `num_bins` channels and set all values to `1.0` [S1, unofficial].
5.  **Emission Buffer Setup:** If emission is enabled, add an emission buffer with `num_bins` channels and initialize all values to `0.0` [S1, unofficial].
6.  **Ray Traversal:** Execute the ray traversal and accumulation by calling `PartialTrace` on the tracer [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def energy_based_volume_rendering(dataset, origin, direction, step_size, num_bins, 
                                  primary_field, secondary_field=None, m_unit_scalar=1.0):
    # 1. Initialize primary buffer (transmittance) to 1.0 for all bins
    primary_buffer = [1.0] * num_bins
    # 2. Initialize emission buffer to 0.0 if enabled
    secondary_enabled = secondary_field is not None and secondary_field != ""
    emission_buffer = [0.0] * num_bins if secondary_enabled else None
    
    # 3. Ray marching loop
    for i in range(num_bins):
        # Sample at mid-point of the current step for stability
        sample_pos = origin + direction * (i + 0.5) * step_size
        
        # Fetch coefficients from dataset
        sigma_a = dataset.sample(primary_field, sample_pos)
        sigma_e = dataset.sample(secondary_field, sample_pos) if secondary_enabled else 0.0
        
        # Apply unit scalar to optical depth and emission contribution
        optical_depth = sigma_a * step_size * m_unit_scalar
        transmittance = math.exp(-optical_depth)
        
        # Update primary buffer (remaining energy after absorption)
        primary_buffer[i] *= transmittance
        
        # Accumulate emission into secondary buffer
        if secondary_enabled:
            emission_buffer[i] += sigma_e * step_size * m_unit_scalar * primary_buffer[i]
            
    return primary_buffer, emission_buffer
```

**Edge Cases and Pitfalls:**
*   **Precision:** The implementation supports both single (`vtkm::Float32`) and double (`vtkm::Float64`) precision. Switching precision requires deleting and recreating the scheduler [S1, unofficial].
*   **MPI Parallelism:** If MPI is enabled, the communication handle must be set correctly using `set_mpi_comm_handle` [S1, unofficial].
*   **Empty Secondary Field:** If `m_secondary_field` is empty, the emission buffer is not allocated, and no emission accumulation occurs [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of rays and the number of steps per ray (determined by volume resolution and ray length) [G].
*   **Memory Complexity:** Proportional to the number of rays times the number of bins (`num_bins`) for the primary and emission buffers, plus the storage for the input dataset arrays [G].
*   **Strengths:** Separates absorption and emission logic, allowing for independent control and debugging of energy loss and gain [S1, unofficial]. Suitable for scenarios where emission needs to be attenuated by the medium's absorption properties in a physically plausible way [S1, unofficial].
*   **Limitations:** Requires managing two separate buffers. Performance may be impacted by the overhead of the connectivity proxy and buffer management compared to simpler single-buffer ray marchers [S1, unofficial].
*   **When to Use:** Use when you need to render volumes where emission is significant and must be correctly attenuated by absorption, or when you need to analyze the separate contributions of absorption and emission [S1, unofficial].
*   **When Not to Use:** Avoid for simple opacity-based rendering where emission is negligible or handled via standard compositing [G]. Avoid if memory bandwidth is a critical bottleneck and single-buffer accumulation suffices [G].

## Background
Energy-based Volume Rendering is implemented within the Rover framework, developed by Lawrence Livermore National Security, LLC [S1, unofficial]. The method leverages the `ConnectivityProxy` and `EnergyEngine` components to handle the specific requirements of energy mode rendering, separating the optical depth calculation from the emission accumulation [S1, unofficial].

## Sources
[S1] llnl/rover, https://github.com/llnl/rover, fetched 2026-10-26 (unofficial)
