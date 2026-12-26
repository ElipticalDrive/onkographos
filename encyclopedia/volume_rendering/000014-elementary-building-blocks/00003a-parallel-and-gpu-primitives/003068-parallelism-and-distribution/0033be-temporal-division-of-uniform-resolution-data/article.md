# Temporal Division of Uniform Resolution Data

Also called: Data streaming, Frame multiplexing, Temporal Decomposition, Time-step Parallelism

## Overview
Temporal division of uniform resolution data is a parallelism strategy for time-varying volume rendering where processors are assigned unique groups of time steps rather than spatial partitions of a single volume [S1, unofficial]. It solves the problem of rendering large time-varying datasets by distributing the temporal workload across multiple processors [S1, unofficial]. The method ensures that the frame generation rate matches the frame display rate to maintain smooth animation [S1, unofficial]. Unlike spatial decomposition methods, which require breaking up a single volume file among processors and complex compositing, temporal division allows each processor to render complete, independent time steps [S1, unofficial]. This significantly reduces preprocessing overhead and simplifies the assembly phase [S1, unofficial].

## How it works
**Inputs:** A sequence of $N$ time steps (volume datasets) and $P$ available processors [S1, unofficial].
**Outputs:** A continuous animation sequence of rendered frames [S1, unofficial].

**Data Structures:**
*   **Frame Pool:** A buffer storing completed frames from all processors, indexed by time step ID [S1, unofficial].
*   **Assignment Map:** A list mapping each processor ID to its ordered list of assigned time step indices [S1, unofficial].

**Parameters:**
*   $N$: Total number of time steps.
*   $P$: Number of processors.
*   Typical values: Not given in the sources.

**Steps:**
1.  **Assignment:** Distribute time steps among processors in a round-robin or interleaved fashion [S1, unofficial]. For $P$ processors and time steps $0 \dots N-1$, Processor $i$ (where $0 \le i < P$) is assigned time steps $t$ such that $t \equiv i \pmod P$ [S1, unofficial].
2.  **Rendering Loop:** Each processor $i$ executes the following loop [S1, unofficial]:
    *   Fetch the next assigned time step $t$ [S1, unofficial].
    *   Render the volume data for time step $t$ into a frame buffer [S1, unofficial].
    *   Send the completed frame to the Frame Pool [S1, unofficial].
    *   Repeat for the next assigned time step [S1, unofficial].
3.  **Sequencing and Display:** A display system (or compositor) manages the Frame Pool [S1, unofficial]:
    *   Maintain a variable tracking the next expected time step, initialized to the first time step [S1, unofficial].
    *   Wait until a frame for the expected time step is available in the Frame Pool [S1, unofficial].
    *   Display the frame [S1, unofficial].
    *   Increment the expected time step [S1, unofficial].
    *   Repeat until all $N$ frames are displayed [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def temporal_division_rendering(time_steps, num_processors, frame_pool):
    # Assignment: round-robin distribution [S1, unofficial]
    processor_assignments = [[] for _ in range(num_processors)]
    for t in range(len(time_steps)):
        processor_assignments[t % num_processors].append(t)

    # Rendering Loop [S1, unofficial]
    def render_worker(proc_id, assigned_steps):
        for t in assigned_steps:
            # Front-to-back volume compositing over rays [G]
            frame = empty_frame()
            for ray in generate_rays(time_steps[t]):
                accumulated_color = 0.0
                accumulated_alpha = 0.0
                for sample in ray.samples:
                    density = time_steps[t].get_density(sample)
                    accumulated_color += density * sample.step * (1.0 - accumulated_alpha)
                    accumulated_alpha += density * sample.step
                frame.put(ray.id, accumulated_color)
            frame_pool.add_frame(t, frame)

    # Sequencing and Display [S1, unofficial]
    next_expected_time = 0
    while next_expected_time < len(time_steps):
        frame = frame_pool.wait_for_frame(next_expected_time)
        # Direct buffer swap to display surface [G]
        display_surface.blit(frame)
        next_expected_time += 1
```

**Edge Cases and Pitfalls:**
*   **Startup Latency:** An initial time lag is required to generate the first frame, after which frames are ideally ready before they are needed [S1, unofficial].
*   **Load Imbalance:** If time steps have varying computational costs (e.g., adaptive resolution), simple round-robin assignment leads to idle processors [S1, unofficial].
*   **Late Frames:** If a processor slows down, frames arrive late, causing the animation to wait and resulting in fluctuating frame rates [S1, unofficial].

## Subtopics

### [1D Input Processors (1DIP)](10828-1d-input-processors-1dip.md)
1D Input Processors (1DIP) is a parallel I/O strategy that uses multiple input processors to fetch and preprocess a single complete time step of volume data, maximizing parallel file system bandwidth. It differs from its sibling [2D Input Processors (2DIP)](10833-2d-input-processors-2dip.md) by focusing on parallelizing the read of one time step rather than concurrently reading multiple time steps, making it suitable when sending time per time step is the bottleneck.

### [2D Input Processors (2DIP)](10833-2d-input-processors-2dip.md)
2D Input Processors (2DIP) is a parallel I/O strategy for rendering large time-varying volume data that addresses the bottleneck where the data sending time ($T_s$) exceeds the rendering time ($T_r$). Unlike [1D Input Processors (1DIP)](10828-1d-input-processors-1dip.md), which distributes a single time step across multiple input processors to reduce send time, 2DIP concurrently reads and distributes multiple time steps using a two-dimensional configuration of input processors. This ensures that rendering processors remain busy by overlapping I/O and preprocessing of future time steps with the rendering of the current one.

### Decoupled Display Phase
A technique to hide latency by decoupling the display phase from the rendering and I/O phases, showing only approximate images while no reliable image information is available [S2, unofficial]. It differs from standard display by warping approximate images based on 2.5D data during rendering delays [S2, unofficial]. Choose it for virtual reality applications requiring interactive frame rates of approximately 30 Hz [S2, unofficial].

### Temporal Distribution of Adaptive-Resolution Data
A load-balancing strategy for temporal division where time steps are assigned to processors based on their resolution (computational cost) rather than simple interleaving [S1, unofficial]. It differs from uniform assignment by calculating relative costs and assigning fewer high-resolution time steps to balance total workload [S1, unofficial]. Choose it when time steps vary significantly in resolution or computational cost [S1, unofficial].

### Temporal Sequencing
A post-processing step for temporal division where completed frames from a pool are displayed in increasing time order [S1, unofficial]. It differs from immediate display by decoupling rendering completion from presentation order, allowing out-of-order frame arrival [S1, unofficial]. Choose it when processor speeds vary or when rendering time exceeds display time, requiring a pool to mitigate late frames [S1, unofficial].

### Decoupled Data Acquisition
A design approach that decouples data acquisition from the multi-resolution hierarchy required for visualization, allowing the rendering system to never stall while waiting for new data [S3, unofficial]. It differs from coupled acquisition by operating independently of data download time and not stalling for missing data in GPU cache textures [S3, unofficial]. Choose it for petascale data streams where construction and download latency must be hidden, accepting initial latency until all visible data arrives [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** No need to break up single files, reducing preprocessing complexity [S1, unofficial]. Natural fit for time-varying data where each time step is independent [S1, unofficial]. Scalable with the number of time steps [S1, unofficial].
*   **Limitations:** Requires synchronization for display sequencing [S1, unofficial]. Sensitive to load imbalance if time steps have varying computational costs (e.g., adaptive resolution) [S1, unofficial]. An initial time lag is required to generate the first frame [S1, unofficial].
*   **When to use:** When rendering time-varying data where all time steps have uniform resolution and computational cost [S1, unofficial].
*   **When not to use:** When the dataset is a single static volume (use spatial decomposition) or when time steps vary significantly in computational cost without adaptive assignment [S1, unofficial].

## Background
Temporal division techniques, specifically "frame multiplexing" and "data streaming," were described by Bhaniramka et al. [S1, unofficial]. Frame multiplexing assigns unique time steps to each processor, while data streaming has all processors work jointly on each time step [S1, unofficial]. STARVolume uses frame multiplexing for temporal parallel rendering, leveraging the fact that each time step is needed by only one processor [S1, unofficial]. This approach is often combined with sort-last parallel rendering architectures [S1, unofficial].

## Sources
[S1] Volume visualization of time-varying data using parallel, multiresolution and adaptive-resolution techniques, https://scholars.unh.edu/cgi/viewcontent.cgi?article=1245&context=thesis, fetched 2026-10-27 (unofficial)
[S2] A SOFTWARE ARCHITECTURE FOR DISTRIBUTED VOLUME RENDERING ON ... - Actapress, https://actapress.com/Abstract.aspx?paperId=454770, fetched 2026-10-27 (unofficial)
[S3] Petascale Volume Visualization of Microscopy Data Streams, https://vcg.seas.harvard.edu/publications/20130101-exploring-the-connectome-petascale-volume-visualization-of-microscopy-data-streams/paper, fetched 2026-10-27 (unofficial)
