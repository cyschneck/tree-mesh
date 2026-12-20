import tree_mesh

if __name__ == "__main__":
	laz_data_file = "testing_data/PinSyl_KA10_01/PinSyl_KA10_01_2019-09-13_q2_ULS-on.laz"
	
	# 1. load into point cloud
	pcd_original = tree_mesh.load_data(laz_data_file)
	
	# 2. mean-shift
	pcd_mean_shifted = tree_mesh.mean_shift_medial_axis(points=pcd_original)
	tree_mesh.compare_graphs(pcd_original, pcd_mean_shifted) # compare plots

	# 3. 3d delaunay triangulation without downsampling, using mean shifted points
	mesh_triangle = tree_mesh.triangle_mesh(pcd_mean_shifted)
	tree_mesh.compare_graphs(pcd_mean_shifted, mesh_triangle) # compare plots
