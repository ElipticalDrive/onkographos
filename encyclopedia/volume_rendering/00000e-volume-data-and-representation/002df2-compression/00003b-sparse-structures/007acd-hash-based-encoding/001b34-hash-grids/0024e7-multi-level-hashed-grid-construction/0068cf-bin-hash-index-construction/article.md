# Bin-Hash Index Construction

Also called: Bin-Hash, Bin-Hash Index, GPU-based Query-Driven Visualization with Bin-Hash Index, GPU-based query indexing structure, Multi-resolution Bin-Hash Index

## Overview
The Bin-Hash Index Construction is a GPU-based indexing strategy designed to accelerate query processing and rendering for adaptive mesh refinement (AMR) data [S1]. It solves the problem of efficiently querying large, spatiotemporally dynamic datasets by utilizing multi-resolution information to reduce memory bandwidth and computational overhead during the query phase [S1]. Unlike previous query-driven visualization (QDV) methods that focused on regular uniform grids or relied on CPU-based indexing, this method extends QDV to AMR data and executes the entire pipeline—including index building, searching, and rendering—on the GPU [S1]. It sets itself apart by generating both an encoded low-resolution version and a spatially compacted full-resolution version of the data, enabling fast coarse filtering followed by precise full-resolution access only when necessary [S1].

## How it works
### Inputs and Outputs
*   **Input:** Full-resolution AMR data records for a selected timestep [S1].
*   **Output:** 
    1.  **Low-resolution data:** An array of 8-bit integers representing bin assignments [S1].
    2.  **Hash/Offset Table Pairs:** 256 pairs of tables (one pair per bin) containing the full-resolution data for records falling into that bin [S1].

### Data Structures
The index consists of the following components [S1]:
1.  **Low-Resolution Array:**
    *   **Layout:** A contiguous array where each element corresponds to a data record [S1].
    *   **Type:** 8-bit unsigned integer (`uint8_t`) [S1].
    *   **Values:** Integers in the range [0, 255], representing the bin index [S1].
2.  **Hash and Offset Tables (per bin $i$):**
    *   For each bin $i \in [0, 255]$, there is a pair of tables generated via perfect spatial hashing [S1].
    *   **Hash Table:** Stores the spatial hash keys for records in bin $i$ [S1].
    *   **Offset Table:** Stores the offsets or pointers to the actual full-resolution data values for records in bin $i$ [S1].
    *   **Note:** The exact internal layout of the hash and offset tables (e.g., open addressing vs. chaining, specific hash function) is not detailed in the source, but the method relies on "perfect spatial hashing" [S1].

### Algorithm Steps
1.  **Stage 1: Binning.** Examine data from each selected timestep's hierarchy independently [S1]. Define bin boundaries $(b_0, b_1, \dots, b_{256})$ for the variable $A$ being indexed [S1]. Each bin is defined as an interval $(b_k \le A < b_{k+1})$ [S1]. Bin-Hash binning always utilizes 256 bins, where each bin contains approximately the same number of records [S1]. Replace each 32-bit full-resolution data value with its associated 8-bit bin number (0-255) to create low-resolution data [S1].
2.  **Stage 2: Partitioning and Spatial Compaction.** Partition records according to their bin numbers [S1]. For each bin, apply perfect spatial hashing to the full-resolution data associated with that bin's records [S1]. Store the results as two small tables: a hash table and an offset table [S1]. This is performed for all 256 bins, resulting in 256 pairs of hash and offset tables [S1].

### Formulas
*   **Bin Assignment:** For a record with value $v$, the bin index $k$ satisfies $b_k \le v < b_{k+1}$ [S1].
*   **Boundary Bin Identification:** A bin containing a query boundary value is defined as a "boundary bin" [S1].
*   **Data Transfer Limit:** The maximum data transfer during full-resolution querying is at most $\frac{2}{256}$ of the original dataset size [S1].

### Parameters
*   **Number of Bins:** 256 [S1].
*   **Bin Encoding:** 8-bit (since $2^8 = 256$) [S1].
*   **Full-Resolution Data Type:** 32-bit (base data) [S1].
*   **Storage Overhead:** Approximately 1.5 to 2.0 times the size of the original AMR data [S1].

### Edge Cases and Pitfalls
*   **Empty Bins:** If a bin contains no records, the corresponding hash and offset tables will be empty [S1].
*   **Precision:** The low-resolution data uses 8-bit integers, which may lead to quantization errors if the bin boundaries are not chosen carefully [S1]. The source specifies that bins should contain approximately the same number of records to mitigate this [S1].
*   **Memory Overhead:** The total storage overhead is 1.5 to 2.0 times the original data size [S1].
*   **Time Complexity:** The construction time depends on the binning and hashing steps [S1]. The source does not provide explicit Big-O notation for construction [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bin_hash_index_construction(full_resolution_data, num_bins=256):
    """
    Constructs the Bin-Hash index for a single timestep of AMR data.
    
    Args:
        full_resolution_data: List of 32-bit data values for a synchronized timestep
        num_bins: Number of bins (fixed at 256 per source)
        
    Returns:
        low_res_array: Array of 8-bit bin indices
        hash_offset_tables: List of 256 tuples (hash_table, offset_table)
    """
    # Stage 1: Binning
    
    # 1. Determine bin boundaries to ensure approximately equal record counts
    # Note: The source does not specify the exact algorithm for boundary calculation
    # (e.g., histogram-based, quantile-based), only that bins contain approx. same records. [S1]
    values = sorted(full_resolution_data)
    n = len(values)
    bin_boundaries = [values[int(i * n / num_bins)] for i in range(1, num_bins)]
    bin_boundaries = [float('-inf')] + bin_boundaries + [float('inf')]
    
    # 2. Assign bin numbers and create low-resolution array
    low_res_array = []
    for value in full_resolution_data:
        # Find bin index k such that bin_boundaries[k] <= value < bin_boundaries[k+1]
        bin_index = 0
        for i in range(len(bin_boundaries) - 1):
            if bin_boundaries[i] <= value < bin_boundaries[i+1]:
                bin_index = i
                break
        low_res_array.append(bin_index)
        
    # Stage 2: Partitioning and Spatial Compaction
    
    # 1. Partition records by bin
    bins = [[] for _ in range(num_bins)]
    for i, value in enumerate(full_resolution_data):
        bins[low_res_array[i]].append(value)
        
    # 2. Apply perfect spatial hashing for each bin
    hash_offset_tables = []
    for i in range(num_bins):
        records_in_bin = bins[i]
        
        # Perfect spatial hashing algorithm is not provided in the sources [S1].
        # The source states it stores full-resolution data as two small tables:
        # a hash table and an offset table. [S1]
        hash_table = []
        offset_table = []
        
        hash_offset_tables.append((hash_table, offset_table))
        
    return low_res_array, hash_offset_tables
```

## Operating characteristics
*   **Time Complexity:** The construction time depends on the binning and hashing steps [S1]. The source does not provide explicit Big-O notation for construction [S1]. The search process is accelerated by the GPU-based index [S1].
*   **Memory Complexity:** Approximately 1.5 to 2.0 times the size of the original AMR data [S1].
*   **Performance:** The method accelerates query processing and rendering by utilizing multi-resolution information and executing the entire pipeline on the GPU [S1]. It is designed for interactive and resource-efficient exploration of large multidimensional data [S1].
*   **Strengths:**
    *   Accelerates query performance on AMR data [S1].
    *   Efficiently utilizes GPU memory [S1].
    *   Supports scalar, vector, and arbitrary timestep/variable queries [S1].
*   **Limitations:**
    *   Requires synchronization of timesteps to a common AMR template [S1].
    *   The specific details of the perfect spatial hashing algorithm are not provided in the source [S1].
*   **When to Use:** When visualizing time-varying AMR data on a GPU and requiring fast query-driven visualization [S1].
*   **When Not to Use:** When CPU-based processing is preferred or when data is not adaptively refined (regular uniform grids may use different QDV methods) [S1].

## Background
The Bin-Hash index was introduced in the context of Query-Driven Visualization (QDV) of time-varying Adaptive Mesh Refinement (AMR) data [S1]. Previous QDV work focused on regular uniform grids and often relied on CPU-based indexing [S1]. This method extends QDV to AMR data, which has spatially dynamic grid structures, and is the first GPU-based QDV approach that utilizes a GPU-based indexing strategy [S1]. It was implemented on NVIDIA CUDA for GPU-based query engines, with the CPU acting as a host to stream minimal data for full-resolution queries [S1]. The method builds on the concept of multi-resolution information to accelerate query processing [S1].

## Sources
[S1] Query-Driven Visualization of Time-Varying Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc897115/?q=amr volume rendering, fetched 2026-10-28
