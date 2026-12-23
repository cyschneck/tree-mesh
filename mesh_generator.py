import tree_mesh
import open3d as o3d

if __name__ == "__main__":
	save_image = False

	laz_data_file = "testing_data/PinSyl_KA10_01/PinSyl_KA10_01_2019-09-13_q2_ULS-on.laz"
	#laz_data_file = "testing_data/QueRub_KA10_01/QueRub_KA10_01_2019-09-13_q2_ULS-on.laz"
	tree_example = tree_mesh.TreeMesh(filename=laz_data_file)
	tree_mesh.compare_graphs(tree_example.pcd, tree_example.pcd_mean_shifted, window_name="1_point_cloud", save_png=save_image) # compare plots
	
	'''
	# 1. load into point cloud
	pcd_original = tree_mesh.load_data(laz_data_file)
	
	# 2. mean-shift: determine the skeleton/centerline of the point cloud
	pcd_mean_shifted = tree_mesh.mean_shift_medial_axis(points=pcd_original)
	#tree_mesh.compare_graphs(pcd_original, pcd_mean_shifted, window_name="1_point_cloud", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(pcd_original, pcd_mean_shifted, window_name="1a_point_cloud", save_png=save_image, canopy_zoom=True) # compare plots

	# 3. 3d delaunay triangulation without downsampling, using mean shifted points
	del_mesh_triangle = tree_mesh.triangle_mesh(pcd_mean_shifted)
	#tree_mesh.compare_graphs(pcd_mean_shifted, del_mesh_triangle, window_name="2_mean_shift", save_png=save_image, show_wireframe=True, show_back_face=save_image) # compare plots
	#tree_mesh.compare_graphs(pcd_mean_shifted, del_mesh_triangle, window_name="2a_mean_shift", canopy_zoom=True, save_png=save_image, show_wireframe=True, show_back_face=save_image) # compare plots

	# 4. Compute raw Minimum Spanning Tree from lowest vertex
	mst_lines, mst_csr = tree_mesh.compute_raw_mst(del_mesh_triangle)
	#tree_mesh.compare_graphs(del_mesh_triangle, mst_lines, window_name="3_triangle_mesh", save_png=save_image, show_wireframe=True, show_back_face=save_image) # compare plots
	#tree_mesh.compare_graphs(del_mesh_triangle, mst_lines, window_name="3a_triangle_mesh", canopy_zoom=True, save_png=save_image, show_wireframe=True, show_back_face=save_image) # compare plots

	# 5. Prune Raw MST
	pruned_mst_lines = tree_mesh.prune_mst(del_mesh_triangle, mst_lines, mst_csr)
	#tree_mesh.compare_graphs(mst_lines, pruned_mst_lines, window_name="4_raw_mst", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(mst_lines, pruned_mst_lines, window_name="4a_raw_mst", save_png=save_image, canopy_zoom=True) # compare plots

	# 6. Smooth MST
	smoothed_mst_lines, new_root = tree_mesh.smooth_mst(pruned_mst_lines)
	#tree_mesh.compare_graphs(pruned_mst_lines, smoothed_mst_lines, window_name="5_pruned_mst", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(pruned_mst_lines, smoothed_mst_lines, window_name="5a_pruned_mst", save_png=save_image, canopy_zoom=True) # compare plots

	# 7. Single Child Collapse
	collapsed_mst_lines, new_root = tree_mesh.collapse_single_child_vertices(smoothed_mst_lines, new_root)
	#tree_mesh.compare_graphs(smoothed_mst_lines, collapsed_mst_lines, window_name="6_smoothed_mst", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(smoothed_mst_lines, collapsed_mst_lines, window_name="6a_smoothed_mst", save_png=save_image, canopy_zoom=True) # compare plots

	# 8. Cylinders along MST
	cylinders, qsm_mesh = tree_mesh.reconstruct_qsm_from_mst(
		pcd=pcd_original,
		mst_lineset=collapsed_mst_lines,
		max_trunk_radius=0.85,   # Upper search radius at the base of the trunk (meters) (scot's pine can reach 0.85 m)
		da_vinci_exponent=1.8,   # Pipe-model exponent (typically 1.8s to 2.5)
		allometric_weight=0.6    # Regularization strength against LiDAR noise/occlusion
	)
	#tree_mesh.compare_graphs(collapsed_mst_lines, qsm_mesh, window_name="7_merged_mst", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(collapsed_mst_lines, qsm_mesh, window_name="7a_merged_mst", save_png=save_image, canopy_zoom=True) # compare plots

	#total_wood_volume = sum(c["volume"] for c in cylinders)
	#print(f"Total wood volumen = {total_wood_volume}")

	# 9. Single QSM mesh
	print("Single QSM mesh")
	unbroken_mesh = tree_mesh.build_unbroken_qsm_mesh(cylinders, resolution=20)
	#tree_mesh.compare_graphs(qsm_mesh, unbroken_mesh, window_name="8_cylinder_mst", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(qsm_mesh, unbroken_mesh, window_name="8a_cylinder_mst", save_png=save_image, canopy_zoom=True) # compare plots
	
	# 10. Add in smaller branches from raw point cloud and unbroken QSM
	# Generate updated mesh with smaller branches grafted on
	print("add back in smaller branches")
	updated_qsm = tree_mesh.enrich_welded_qsm_mesh(
		clean_qsm=unbroken_mesh,
		raw_pcd=pcd_original,
		search_radius=None,
		min_branch_total_length=None,
		twig_tip_radius=None,
	)
	tree_mesh.compare_graphs(unbroken_mesh, updated_qsm, window_name="9_single_qsm", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(unbroken_mesh, updated_qsm, window_name="9a_single_qsm", save_png=save_image, canopy_zoom=True) # compare plots
	#tree_mesh.compare_graphs(updated_qsm, unbroken_mesh, window_name="10_branches_qsm", save_png=save_image) # compare plots
	#tree_mesh.compare_graphs(updated_qsm, unbroken_mesh, window_name="10a_branches_qsm", save_png=save_image, canopy_zoom=True) # compare plots
	'''
	# 11. smoothed mesh
	'''
	poisson_depth = tree_mesh.estimate_poisson_depth(
		unbroken_mesh,
		min_twig_radius = 0.005,
		max_depth = 12,
	) 
	if poisson_depth > 12:
		poisson_depth = 12 # otherwise won't run on computer
	print(f"Smoothed mesh with poisson depth = {poisson_depth}")
	clean_qsm = tree_mesh.smooth_watertight_qsm(unbroken_mesh, poisson_depth=poisson_depth)

	print("Watertight:", clean_qsm.is_watertight())
	print("Edge manifold:", clean_qsm.is_edge_manifold(allow_boundary_edges=False))
	print("Vertex manifold:", clean_qsm.is_vertex_manifold())
	print("Boundary edges:", len(clean_qsm.get_non_manifold_edges(allow_boundary_edges=False)))
	#tree_mesh.compare_graphs(unbroken_mesh, clean_qsm, window_name="9_single_qsm", save_png=False) # compare plots'''
