import tree_mesh

if __name__ == "__main__":
	laz_data_file = "testing_data/PinSyl_KA10_01/PinSyl_KA10_01_2019-09-13_q2_ULS-on.laz"
	
	# load into point cloud
	pcd_original = tree_mesh.load_data(laz_data_file)
	
	# mean-shift
	pcd_shifted = tree_mesh.mean_shift_medial_axis(points=pcd_original)

	# compare plots
	tree_mesh.compare_shifted_points(pcd_original, pcd_shifted)
