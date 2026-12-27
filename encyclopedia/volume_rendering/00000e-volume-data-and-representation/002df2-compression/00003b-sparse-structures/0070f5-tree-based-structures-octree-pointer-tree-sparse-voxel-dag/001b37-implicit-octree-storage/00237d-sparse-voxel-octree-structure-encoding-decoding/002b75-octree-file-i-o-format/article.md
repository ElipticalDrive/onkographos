# Octree File I/O Format

Also called: Octree File Format & Header, Octree Header Format, OctreeInfo

## Overview
This format stores octree metadata in a separate text header file containing compression type, grid size, node count, and data position [S2, unofficial]. It solves the problem of persistent storage for CPU-based ray casting by separating structural metadata from voxel data, allowing the renderer to map memory efficiently without parsing complex binary headers for every access [S1, unofficial]. It differs from file-system-based indexing methods by storing the entire octree structure in a single file rather than distributing nodes across a directory hierarchy [S3].

## How it works
### Inputs and Outputs
- **Input**: An in-memory octree structure containing node data and leaf voxel Morton codes [S1, unofficial].
- **Output**: An ASCII header file followed by binary data blocks [S1, unofficial].

### Data Structures
The format relies on the `OctreeInfo` metadata structure [S2, unofficial].

**OctreeInfo Layout**:
- `version`: `int` (Default: 1) [S2, unofficial].
- `base_filename`: `string` [S2, unofficial].
- `gridlength`: `size_t` (Default: 1024) [S2, unofficial].
- `n_nodes`: `size_t` (Count of internal octree nodes) [S2, unofficial].
- `n_data`: `size_t` (Count of leaf voxel data entries) [S2, unofficial].

### Steps

#### Writing
1. Open the header file for writing [S2, unofficial].
2. Write the compression string ("NONE", "SNAPPY", "MINIZ") followed by a newline [S2, unofficial].
3. Write the grid size (`size_t`) followed by a newline [S2, unofficial].
4. Write the node position (`size_t`) followed by a newline [S2, unofficial].
5. Write the data position (`size_t`) followed by a newline [S2, unofficial].
6. Write `#octreeheader 1` followed by a newline [S1, unofficial].
7. Write `gridlength <value>`, `n_nodes <value>`, and `n_data <value>` each followed by a newline [S1, unofficial].
8. Write `END` followed by a newline [S1, unofficial].
9. Write a binary block of size `VOXELDATA_SIZE` containing the `morton` code [S1, unofficial].
10. Write octree nodes as three `size_t` values representing `n.data` [S1, unofficial].

#### Reading
1. Open the header file for reading [S2, unofficial].
2. Read the file line by line [S2, unofficial].
3. Parse the compression string to an enum [S2, unofficial].
4. Parse lines 1–3 as `size_t` values into `m_GridSize`, `m_NodePosition`, and `m_DataPosition` [S2, unofficial].
5. Read the version from the first line (`#octreeheader 1`) [S1, unofficial].
6. Loop through subsequent lines reading key-value pairs [S1, unofficial].
7. If the keyword is `gridlength`, `n_nodes`, or `n_data`, read the corresponding integer [S1, unofficial].
8. If `END` is encountered, stop parsing [S1, unofficial].
9. Skip any unknown keywords [S1, unofficial].
10. Read a binary block of size `VOXELDATA_SIZE` to retrieve the `morton` code [S1, unofficial].
11. Read octree nodes as three `size_t` values representing `n.data` [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import struct

def write_octree_header(filepath, compression, grid_size, node_pos, data_pos, gridlength, n_nodes, n_data, voxel_mortons, node_data):
    """Writes the Octree File I/O Format to disk."""
    # size_t is architecture-dependent; sources do not specify exact byte width [G].
    # Using 64-bit unsigned long long as a standard modern default.
    SIZE_T_FMT = 'Q'
    
    with open(filepath, 'wb') as f:
        # Header lines per [S2, unofficial]
        f.write(f'{compression}\n'.encode('ascii'))
        f.write(f'{grid_size}\n'.encode('ascii'))
        f.write(f'{node_pos}\n'.encode('ascii'))
        f.write(f'{data_pos}\n'.encode('ascii'))
        # Header lines per [S1, unofficial]
        f.write(b'#octreeheader 1\n')
        f.write(f'gridlength {gridlength}\n'.encode('ascii'))
        f.write(f'n_nodes {n_nodes}\n'.encode('ascii'))
        f.write(f'n_data {n_data}\n'.encode('ascii'))
        f.write(b'END\n')
        
        # Binary payload per [S1, unofficial]
        for morton in voxel_mortons:
            f.write(struct.pack(SIZE_T_FMT, morton))
        for node in node_data:
            for val in node:
                f.write(struct.pack(SIZE_T_FMT, val))

def read_octree_header(filepath):
    """Reads the Octree File I/O Format from disk."""
    info = {'version': 1, 'gridlength': 1024, 'n_nodes': 0, 'n_data': 0, 'voxel_mortons': [], 'node_data': []}
    SIZE_T_FMT = 'Q'
    
    with open(filepath, 'rb') as f:
        raw = f.read()
        text_part, bin_part = raw.split(b'END\n', 1)
        lines = text_part.decode('ascii').splitlines()
        
        compression = lines[0]
        grid_size = int(lines[1])
        node_pos = int(lines[2])
        data_pos = int(lines[3])
        
        if lines[4].startswith('#octreeheader'):
            info['version'] = int(lines[4].split()[1])
            
        for line in lines[5:]:
            if line == 'END':
                break
            if not line:
                continue
            parts = line.split()
            key = parts[0]
            if key == 'gridlength':
                info['gridlength'] = int(parts[1])
            elif key == 'n_nodes':
                info['n_nodes'] = int(parts[1])
            elif key == 'n_data':
                info['n_data'] = int(parts[1])
            # Unknown keywords are skipped [S1, unofficial]
            
        morton_count = info['n_data']
        morton_bytes = bin_part[:morton_count * struct.calcsize(SIZE_T_FMT)]
        info['voxel_mortons'] = list(struct.unpack(f'{morton_count}{SIZE_T_FMT}', morton_bytes))
        
        node_count = info['n_nodes']
        node_bytes = bin_part[morton_count * struct.calcsize(SIZE_T_FMT):]
        values = list(struct.unpack(f'{node_count * 3}{SIZE_T_FMT}', node_bytes))
        info['node_data'] = [tuple(values[i:i+3]) for i in range(0, len(values), 3)]
        
    return info
```

### Parameters
- `gridlength`: Default 1024 [S2, unofficial].
- `version`: Default 1 [S2, unofficial].

### Edge Cases and Pitfalls
- **Header Format Discrepancy**: Sources disagree on the exact header line order: [S2, unofficial] specifies compression string on line 0 followed by grid/node/data positions on lines 1–3, while [S1, unofficial] specifies `#octreeheader 1` on the first line followed by key-value pairs. Implementers should handle both or follow the specific renderer's implementation.
- **Unknown Keywords**: The parser must skip any keyword not recognized as `gridlength`, `n_nodes`, `n_data`, or `END` to maintain forward compatibility [S1, unofficial].
- **Binary Endianness**: The source does not specify the endianness of the binary blocks (`VOXELDATA_SIZE` and node data) [G]. Implementers must assume a consistent endianness or document the choice, as mismatched endianness will corrupt Morton codes and node pointers.
- **Size Type**: `size_t` size varies by architecture (32-bit vs 64-bit) [G]. The file format must be consistent with the architecture that reads it, or the file must specify the pointer size.

## Subtopics

### Octree-based Space Subdivision with File System Indexing
A data structure and access method for large volumetric datasets that uses an octree for space subdivision and the Unix file system for storage, replacing traditional databases or slice formats to allow instant access to data blocks [S3]. At each level of the octree, the position of a voxel is determined using three binary decisions: left/right, front/back, and top/bottom [S3]. The octree traversal path is encoded in the file name, which consists of a sequence of numbers (0-7), where each number represents the index of the child node taken at that level of the tree [S3]. Empty areas are not stored in the octree structure, saving disk space and RAM, determined in a preprocessing step [S3]. Unlike the Octreemizer [38] which only uses octree subdivision without compression, this method incorporates wavelet compression to handle datasets exceeding RAM [S3]. Traditional slice formats are too slow because they require opening too many files to display a 3D volume from cross-sections [S3].

### Octree Node I/O
Serializes and deserializes individual octree nodes to/from a binary file stream [S2, unofficial]. Writing calls `fwrite` to output three `size_t` values starting from `m_Data` to the file; if compression is not `NONE`, it calls `WriteNodeCompress`, and if `m_Data.size() >= 1000`, it calls `CompressFileIncremental(false)` [S2, unofficial]. Reading calls `fread` to input three `size_t` values into `m_Data` [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Parsing the header is $O(1)$ relative to the data size, as it depends only on the number of metadata fields [G]. Reading the binary data is $O(N)$ where $N$ is the number of nodes and voxels [G].
- **Memory Complexity**: The format requires loading the entire binary payload into memory to reconstruct the octree, unless the reader implements streaming or memory mapping [G].
- **Strengths**: Simple ASCII header allows for easy debugging and manual inspection [S1, unofficial]. Binary payload is compact [S1, unofficial].
- **Limitations**: The entire file must be accessible [S1, unofficial]. The lack of specified endianness or exact binary layout for `VOXELDATA_SIZE` makes it fragile across platforms [G].

## Background
The format is described in the context of a CPU-based voxel raycaster implementation [S1, unofficial]. The file-system-based variant is described in the context of gigascale multiresolution volume rendering on distributed display clusters, aiming to overcome the slowness of traditional slice formats [S3]. The node I/O variant originates from a master thesis on sparse voxel octree structure encoding [S2, unofficial].

## Sources
[S1] Forceflow/cpu_voxel_raycaster, https://github.com/Forceflow/cpu_voxel_raycaster, fetched 2026-10-24 (unofficial)
[S2] GilesPenfold/MasterThesisSVO, https://github.com/GilesPenfold/MasterThesisSVO, fetched 2026-10-26 (unofficial)
[S3] Giga-Scale Multiresolution Volume Rendering on Distributed Display Clusters, https://doi.org/10.1007/978-3-642-19641-6_10, fetched 2026-10-26
