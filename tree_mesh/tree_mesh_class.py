from pathlib import Path

import tree_mesh

class TreeMesh:
	
	def __init__(self, filename=None):
		# file descriptors
		self.file_with_path = Path(filename).resolve()
		
		# 1. load into point cloud
		self.pcd = tree_mesh.load_data(self.file_with_path)
		
		# 2. mean-shift: determine the center points of the point cloud via mean
		self.pcd_mean_shifted = tree_mesh.mean_shift_medial_axis(points=self.pcd)

		# 3. 3d delaunay triangulation without downsampling, using mean shifted points
		self.delaunay_triangle_mesh = tree_mesh.delaunay_triangle_mesh(self.pcd_mean_shifted)
		exit()
		
		# 4. Compute raw Minimum Spanning Tree from lowest vertex
		self.mst_lines, self.mst_csr = tree_mesh.compute_raw_mst(self.del_mesh_triangle)
		
		# 5. Prune Raw MST
		self.pruned_mst_lines = tree_mesh.prune_mst(self.del_mesh_triangle,
													self.mst_lines,
													self.mst_csr)
		
		# 6. Smooth MST
		self.smoothed_mst_lines, self.new_root = tree_mesh.smooth_mst(self.pruned_mst_lines)
		
		# 7. Single Child Collapse
		self.collapsed_mst_lines, self.new_root = tree_mesh.collapse_single_child_vertices(self.smoothed_mst_lines, self.new_root)
		
		# 8. Cylinders along MST
		self.cylinders, self.qsm_mesh = tree_mesh.reconstruct_qsm_from_mst(
			pcd=self.pcd,
			mst_lineset=self.collapsed_mst_lines,
			max_trunk_radius=0.85,   # Upper search radius at the base of the trunk (meters) (scot's pine can reach 0.85 m)
			da_vinci_exponent=1.8,   # Pipe-model exponent (typically 1.8s to 2.5)
			allometric_weight=0.6    # Regularization strength against LiDAR noise/occlusion
		)
		
		# 9. Single QSM mesh
		self.unbroken_mesh = tree_mesh.build_unbroken_qsm_mesh(self.cylinders, resolution=20)
		
		# 10. Add in smaller branches from raw point cloud and unbroken QSM
		# Generate updated mesh with smaller branches grafted on
		self.updated_qsm = tree_mesh.enrich_welded_qsm_mesh(
			clean_qsm=self.unbroken_mesh,
			raw_pcd=self.pcd,
			search_radius=None,
			min_branch_total_length=None,
			twig_tip_radius=None,
		)
