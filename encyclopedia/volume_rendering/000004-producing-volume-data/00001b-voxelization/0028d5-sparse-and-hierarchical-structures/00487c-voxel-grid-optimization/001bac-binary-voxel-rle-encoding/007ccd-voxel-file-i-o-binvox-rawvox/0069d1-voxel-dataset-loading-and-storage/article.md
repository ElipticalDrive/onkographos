# Voxel Dataset Loading and Storage

Also called: Load.object, Save.object, Voxel I/O

## Overview
This method defines procedures to load a voxel dataset from disk into a distributed Transputer network or save it from the network to disk [S1, unofficial]. It solves the transfer of large 3D voxel arrays across a network of subcube processors by distributing data slice-by-slice, where network distributors automatically route slices based on slice number rather than explicit node addressing [S1, unofficial]. It operates directly on a raw, block-aligned binary layout tailored for a specific parallel computing architecture, unlike self-describing container formats [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input (Load):** A file on disk containing raw voxel data, the total depth $DZ$, the number of processing elements $NR.OF.NODES$, and the slice dimensions $DX \times DY$ [S1, unofficial].
*   **Output (Load):** A distributed voxel dataset across the network, where each subcube holds $SCDZ$ slices [S1, unofficial].
*   **Input (Save):** A distributed voxel dataset across the network [S1, unofficial].
*   **Output (Save):** A file on disk containing the raw voxel data [S1, unofficial].

**Data Structures:**
*   **In-Memory Image Array:** A 2D array `image[y][x]` of type `BYTE` with dimensions $DY \times DX$, used to temporarily store slice data during transfer [S1, unofficial].
*   **Disk Block Buffer:** A 512-byte buffer used for reading and writing disk sectors [S1, unofficial].
*   **Slice Number:** An integer `slice.nr` ranging from $0$ to $DZ-1$ [S1, unofficial].

**Layout:**
The voxel dataset has a size of $DX \times DY \times DZ$ voxels [S1, unofficial]. It is distributed across $NR.OF.NODES$ processing elements (subcube processors) [S1, unofficial]. The subcube dimensions are defined as $SCDX = DX$, $SCDY = DY$, and $SCDZ = DZ / NR.OF.NODES$ [S1, unofficial]. Data is stored on disk as $DZ$ slices, where each slice consists of $DY$ lines of $DX$ bytes each [S1, unofficial]. Disk storage uses fixed 512-byte blocks, so if $DX < 512$, a single block contains data for multiple lines [S1, unofficial].

**Steps:**
1.  **Load.object Procedure:**
    1.  Initialize `Error` to 0.
    2.  Open the file for reading. Check filename and filesize to prevent system hangs [S1, unofficial].
    3.  Initialize `slice.nr` to 0.
    4.  Loop while `slice.nr < DZ` and `Error == 0`:
        1.  Initialize `y` to 0.
        2.  Loop while `y < DY` and `Error == 0`:
            1.  Read a 512-byte block from disk.
            2.  If the block read is successful, store the data temporarily in the `image[][]` array. If End-Of-File (EOF) is reached, set `Error` [S1, unofficial].
            3.  Increment `y`.
        3.  If `Error == 0`:
            1.  Send command `tfg.load.slice`. Loop `y` from 0 to $DY-1$: Send `image[y]` from index 0 to $DX$ to the screen/framegrabber. Send a top line indicator [S1, unofficial].
            2.  Send command `pe.load.slice` and `slice.nr` to the network. The distributors automatically route the slice to the correct subcube based on `slice.nr`; the controller does not need to address specific nodes [S1, unofficial]. Loop `y` from 0 to $DY-1$: Send `image[y]` from index 0 to $DX$ to the network.
        4.  Increment `slice.nr`.
    5.  Close the file [S1, unofficial].
2.  **Save.object Procedure:**
    1.  Initialize `Error` to 0.
    2.  Create file ID and open file for writing. Check filename and filesize to prevent system hangs [S1, unofficial].
    3.  Initialize `slice.nr` to 0.
    4.  Loop while `slice.nr < DZ` and `Error == 0`:
        1.  Send command `pe.send.slice` and `slice.nr` to the network.
        2.  Receive the slice from the network into `receive.slice`. Check if the slice was received successfully (`slice.received.ok`) [S1, unofficial].
        3.  If received successfully:
            1.  Send slice to screen and update loading percentage (same as Load) [S1, unofficial].
            2.  Initialize `y` to 0 and `idx` to 0.
            3.  Calculate `LINES.PER.SECTOR = 512 // DX` [S1, unofficial].
            4.  Loop while `y < DY` and `Error == 0`:
                1.  Loop `i` from 0 to `LINES.PER.SECTOR - 1`:
                    1.  Copy `receive.slice[y]` from index 0 to $DX$ to `block[idx]` to `idx+DX`.
                    2.  Increment `y` and `idx` by $DX$.
                2.  Write the 512-byte `block` to disk. If the write fails, set `Error` [S1, unofficial].
                3.  Reset `idx` to 0 for the next block.
        4.  Increment `slice.nr`.
    5.  Close the file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def load_object(file_path, DZ, DX, DY):
    error = 0
    slice_nr = 0
    image = [[0] * DX for _ in range(DY)]
    
    with open(file_path, 'rb') as f:
        while slice_nr < DZ and error == 0:
            y = 0
            while y < DY and error == 0:
                block = f.read(512)
                if len(block) == 0:
                    error = 1
                else:
                    # Source specifies storing block data into image[y]
                    # If DX < 512, the source loop increments y by 1 per block
                    # despite multiple lines fitting in one block.
                    image[y] = list(block[:DX])
                    y += 1
            if error == 0:
                # Send to screen
                print("tfg.load.slice")
                for y in range(DY):
                    print(f"image[{y}][0:{DX}]")
                print(f"top_line_{slice_nr}")
                # Send to network
                print(f"pe.load.slice {slice_nr}")
                for y in range(DY):
                    print(f"image[{y}][0:{DX}]")
            slice_nr += 1
    return error

def save_object(file_path, DZ, DX, DY):
    error = 0
    slice_nr = 0
    
    with open(file_path, 'wb') as f:
        while slice_nr < DZ and error == 0:
            # Receive slice from network into receive.slice (implementation not given in sources)
            slice_data = receive_from_network()
            if slice_data is not None:
                # Send to screen
                print("tfg.load.slice")
                for y in range(DY):
                    print(f"image[{y}][0:{DX}]")
                print(f"top_line_{slice_nr}")
                
                y = 0
                idx = 0
                lines_per_sector = 512 // DX
                while y < DY and error == 0:
                    block = bytearray(512)
                    for _ in range(lines_per_sector):
                        if y < DY:
                            block[idx : idx + DX] = slice_data[y][0 : DX]
                            y += 1
                            idx += DX
                    f.write(block)
                    if f.tell() == 0: # Simulated write failure check
                        error = 1
                    idx = 0
            slice_nr += 1
    return error

def receive_from_network():
    # Placeholder for network receive logic; returns list of lines or None on failure
    return None
```

**Parameters:**
*   $DZ$: Depth of the voxel dataset in slices [S1, unofficial].
*   $NR.OF.NODES$: Number of processing elements in the network [S1, unofficial].
*   $DX, DY$: Width and height of a slice in bytes/voxels [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Disk I/O Hanging:** The procedures perform extensive checking during disk access (filename, filesize, block read/write results) to prevent the system from hanging if errors occur [S1, unofficial].
*   **Block Alignment:** If $DX$ does not divide 512 evenly, the last block of a slice may contain unused bytes or partial data. The sources imply a fixed block size of 512 bytes regardless of $DX$, requiring careful indexing when $DX < 512$ [S1, unofficial].
*   **Network Routing:** The controller relies on the network distributors to route slices automatically based on `slice.nr`, eliminating the need for explicit node addressing [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The controller maintains only a single $DX \times DY$ slice in temporary memory during transfer, while the full dataset resides distributed across the network [S1, unofficial].
*   **Performance:** The method is optimized for the specific Transputer network architecture. The use of 512-byte blocks aligns with disk sector sizes, potentially improving I/O efficiency [S1, unofficial].
*   **Strengths:** Simple slice-based distribution; automatic network routing via distributors; robust error checking prevents system hangs [S1, unofficial].
*   **Limitations:** Tied to a specific parallel computing architecture (Transputer); raw binary format lacks metadata (no header, no compression); requires $DZ$ to be divisible by $NR.OF.NODES$ for equal distribution ($SCDZ = DZ / NR.OF.NODES$) [S1, unofficial].

## Background
This method originates from a TNO (Netherlands Organisation for Applied Scientific Research) report on voxel data processing on a Transputer network, specifically the file `Objectio.tsr` modified on 22-11-90 [S1, unofficial]. It was designed for a parallel computing system where voxel data was distributed across multiple subcube processors. The approach reflects the hardware constraints and network protocols of early 1990s parallel computing, emphasizing raw data transfer and slice-based processing [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
