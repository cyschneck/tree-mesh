# tree-mesh

(WIP)

Generate tree meshs from point cloud data with species specific parameters

1. Load Raw Point Cloud Data
1. Mean Shift
1. 3D Delaunay Triangulation
1. Raw Minimum Spanning Tree from lowest vertex
1. Prune Raw MST
1. Smooth MST
1. Simplify MST via Single Child Collapse and merging
1. Construct cylinders along MST
1. Weld together cylinders into a single QSM mesh
1. Reintroduce smaller branches into the welded QSM mesh

### TODO
- Seperate point cloud fields for trunk, main branches, and smallest branches
- Account for input tree data (height, type, etc...) for calculations
- Class/config/etc file to input species specific values (i.e. alternate/symmetrical branching)
- (mst.py - prune_mst) determine optimal subtree length (min_subtree_length=0.2)
- (mst.py - smooth_mst) determine optimal merge length threhold (merge_length_threshold=0.55)
- (mst.py - collapse_single_child_vertices) determine optimal max_angle_degree (max_angle_deg = 20.0)
- (branch_cylinders.py - reconstruct_qsm_from_mst) expose max_trunk_radius (max_trunk_radius=0.85)
- (branch_cylinders.py - reconstruct_qsm_from_mst) determine da_vinci_exponent for species specific (da_vinci_exponent=1.8)
- (branch_cylinders.py - reconstruct_qsm_from_mst) determine optimal allometric_weight (allometric_weight=0.6)
- Expose input parameters in gui.py
- Add logic to adding in smallest branches
- 1. Prevent from growing on trunk (TODO: identify trunk)
- 2. Grow branches based on tree morphology (alternate vs symmetrical branching)
- Implement fix to ensure QSM is a closed mesh for exporting
- Export workflow for mesh to blender for coloring
- Research Cylinder vs. frustum advantages (keep both has options)
- Clean up remaining TODOs

Based on workflow from:

Du, S., Lindenbergh, R., Ledoux, H., Stoter, J., & Nan, L. (2019). _AdTree: Accurate, Detailed, and Automatic Modelling of Laser-Scanned Trees_. Remote Sensing, 11(18), 2074. https://doi.org/10.3390/rs11182074 

Example from: PinSyl_KA10_01 (Weiser et al. 2022) for _Pinus sylvestris_ ([Scots pine](https://en.wikipedia.org/wiki/Pinus_sylvestris))

| Mesh Generation  | Tree  | Canopy |
|----------|-------|--------|
| Raw Point Cloud   | ![alt text](readme_examples/1_point_cloud.png "raw point cloud")  | ![alt text](readme_examples/1a_point_cloud.png "raw point cloud")     |
| Mean Shift   | ![alt text](readme_examples/2_mean_shift.png "mean shift")  | ![alt text](readme_examples/2a_mean_shift.png "mean shift")     |
| 3D Delaunay Triangulation   | ![alt text](readme_examples/3_triangle_mesh.png "3D Delaunay Triangulation")  | ![alt text](readme_examples/3a_triangle_mesh.png "3D Delaunay Triangulation")     |
| Raw MST   | ![alt text](readme_examples/4_raw_mst.png "Raw MST")  | ![alt text](readme_examples/4a_raw_mst.png "Raw MST")     |
| Pruned MST   | ![alt text](readme_examples/5_pruned_mst.png "Pruned MST")  | ![alt text](readme_examples/5a_pruned_mst.png "Pruned MST")     |
| Smoothed MST   | ![alt text](readme_examples/6_smoothed_mst.png "Smoothed MST")  | ![alt text](readme_examples/6a_smoothed_mst.png "Smoothed MST")     |
| Simplified MST   | ![alt text](readme_examples/7_merged_mst.png "Simplified MST")  | ![alt text](readme_examples/7a_merged_mst.png "Simplified MST")     |
| Cylinders along MST   | ![alt text](readme_examples/8_cylinder_mst.png "Cylinders along MST ")  | ![alt text](readme_examples/8a_cylinder_mst.png "Cylinders along MST ")     |
| Single QSM   | ![alt text](readme_examples/9_single_qsm.png "Single QSM")  | ![alt text](readme_examples/9a_single_qsm.png "Single QSM")     |
| Branches QSM   | ![alt text](readme_examples/10_branches_qsm.png "Branches QSM")  | ![alt text](readme_examples/10a_branches_qsm.png "Branches QSM")     |

## Test Data

Paper:

Weiser, H., Schäfer, J., Winiwarter, L., Krašovec, N., Fassnacht, F. E., & Höfle, B. (2022). _Individual tree point clouds and tree measurements from multi-platform laser scanning in German forests_. Earth System Science Data, 14(7), 2989–3012. https://doi.org/10.5194/essd-14-2989-2022

Online download:

Weiser, Hannah; Schäfer, Jannika; Winiwarter, Lukas; Krašovec, Nina; Seitz, Christian; Schimka, Marian; Anders, Katharina; Baete, Daria; Braz, Andressa Soarez; Brand, Johannes; Debroize, Denis; Kuss, Paula; Martin, Lioba Lucia; Mayer, Angelo; Schrempp, Torben; Schwarz, Lisa-Maricia; Ulrich, Veit; Fassnacht, Fabian E; Höfle, Bernhard (2022): _Terrestrial, UAV-borne, and airborne laser scanning point clouds of central European forest plots, Germany, with extracted individual trees and manual forest inventory measurements_ [dataset]. PANGAEA, https://doi.org/10.1594/PANGAEA.942856

```
Files:	All files referred to in data matrix can be downloaded in one go as ZIP <https://download.pangaea.de/dataset/942856/allfiles.zip> or TAR <https://download.pangaea.de/dataset/942856/allfiles.tar> (PANGAEA user account required). To download single files, use the filename from data matrix appended to "https://download.pangaea.de/dataset/942856/files/".
*/
Event	Binary (Size) [Bytes]	Binary
BR01	14.9 GBytes	BR01.zip
BR02	18.4 GBytes	BR02.zip
BR03	12.6 GBytes	BR03.zip
BR04	5.2 GBytes	BR04.zip
BR05	16.1 GBytes	BR05.zip
BR06	8.7 GBytes	BR06.zip
BR07	9 GBytes	BR07.zip
BR08	12 GBytes	BR08.zip
KA09	8.5 GBytes	KA09.zip
KA10	7 GBytes	KA10.zip
KA11	8.1 GBytes	KA11.zip
SP02	9.8 GBytes	SP02.zip
```

## How to run script
Easiest method, running through repo's gui:

```python
python gui.py
```

<img width="1032" height="795" alt="image" src="https://github.com/user-attachments/assets/c4407bb4-1723-42b9-95f2-1b59bae094b6" />

### Errors running script

Window (WSL) issue running open3d viewer locally on windows, fixed via exports:

```
export XDG_SESSION_TYPE=x11
export GALLIUM_DRIVER=d3d12
export MESA_LOADER_DRIVER_OVERRIDE=d3d12
```

### Steps breakdown

TODO
