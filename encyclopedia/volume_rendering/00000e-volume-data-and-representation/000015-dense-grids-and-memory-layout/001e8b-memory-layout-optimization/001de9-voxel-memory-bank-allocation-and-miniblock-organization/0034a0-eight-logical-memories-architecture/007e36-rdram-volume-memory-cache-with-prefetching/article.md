# RDRAM Volume Memory Cache with Prefetching

Also called: RDRAM Volume Memory Cache, Rambus Volume Memory Architecture

## Overview
This method provides a parallel, distributed memory architecture using RDRAM (or DDR) to deliver high sustained bandwidth for random voxel accesses, serving as the key component to avoid the usual volume rendering bottleneck [S1]. It sets itself apart from its siblings by explicitly integrating a prefetching mechanism and a bypass path to handle trilinear interpolation latency, building on the bank organization of [Eight Logical Memories Architecture](7287-eight-logical-memories-architecture.md) [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray traversal coordinates requiring a trilinear neighborhood (8 voxels) and the RDRAM hardware interface [S1].
*   **Output:** Interpolated color and opacity values and the updated cache state [S1].

**Data Structures:**
*   **Volume Cache:** Consists of eight logical banks [S1]. Each bank holds a subset of the volume data [G].
*   **Tags:** Eight tags associated with the trilinear neighborhood are stored to check for cache hits and misses [S1].
*   **Miss Queue:** An infinite queue managed by a miss scheduler to handle cache misses [S1].
*   **Gradient LUTs:** Eight identical look-up tables, each caching an 11-bit gradient index [S1].

**Steps:**
1.  **Address Decoding:** Determine the coordinates of the trilinear neighborhood (8 voxels) [S1].
2.  **Tag Check:** Check the eight tags associated with the neighborhood against the volume cache [S1].
3.  **Miss Scheduling:** If a voxel is not in the cache, add the request to the miss queue [S1]. Up to eight misses can be queued for serial RDRAM access [S1].
4.  **RDRAM Access:** The Rambus ASIC cell (RAC) streams voxel read and write operations to and from the RDRAM based on the miss queue [S1].
5.  **Retrieval:** Retrieved voxels are received into a queue feeding the volume cache [S1]. The RDRAM operates at 800 MHz, supplying 18 bits (1/2 a voxel) every cycle, delivering up to four voxels per cycle [S1].
6.  **Cache Write:** As long as there are no bank contentions, all retrieved voxels are written to their respective banks during the cycle [S1]. Each of the eight banks can read or write one voxel per clock cycle [S1].
7.  **Bypass Routing:** To perform trilinear interpolation using newly retrieved voxels, they are routed around the cache through a bypass that writes them directly to the resampling unit [S1].
8.  **Stall Control:** A simple counter stalls each ray until the specified number of voxels have been retrieved into the cache, ensuring all voxels have reached the cache before interpolation [S1].
9.  **Gradient Decoding:** Before interpolation, the gradient index of each of the eight voxels is decoded into three components using the eight parallel gradient LUTs [S1].

**Parameters:**
*   **RDRAM Frequency:** 800 MHz [S1].
*   **Bandwidth:** 18 bits per cycle (1/2 a voxel) [S1].
*   **Pipeline Frequency:** ~100 MHz (conservative) [S1].
*   **Gradient Index Size:** 11 bits [S1].

**Pitfalls:**
*   **Bank Contention:** RDRAMs require a unique bank address in every four consecutive accesses [S1]. Sharing one RDRAM between every two processors increases cache miss latency but increases utilization and helps avoid internal bank contention [S1].
*   **Latency Hiding:** Failure to prefetch early enough will stall the pipeline due to RDRAM latency [S1].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** The RDRAM delivers four voxels to the pipeline per cycle at 800 MHz, while the pipeline runs at ~100 MHz [S1].
*   **Strengths:** High sustained bandwidth for random accesses and scalability via identical component addition [S1].
*   **Limitations:** Difficulty sharing data for dynamic load balancing and internal bank contention if RDRAMs are not shared appropriately [S1].
*   **When to use:** When random access bandwidth is the bottleneck and the scene allows for static data distribution [S1].
*   **When not:** When dynamic load balancing is required or when RDRAM hardware is unavailable [S1].

## Background
The GI-Cube architecture was developed by Dachille et al. [S1]. It utilizes RAMBUS memory (RDRAM) due to its high sustained bandwidth for random accesses, addressing the memory bottleneck common in volume rendering [S1]. The design relies on parallel, distributed memory to permit size and bandwidth scalability [S1].

## Sources
[S1] GI-Cube: An Architecture for Volumetric Global Illumination and Rendering, https://www3.cs.stonybrook.edu/~mueller/teaching/cse564/finalProjects/p119-dachille.pdf, fetched 2026-11-05
