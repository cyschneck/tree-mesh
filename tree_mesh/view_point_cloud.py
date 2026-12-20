import laspy
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

def load_data(pc_data_file=None):
	# Read the .laz file
	las = laspy.read(pc_data_file)

	# Extract and stack xyz coordinates
	points = np.vstack((las.x, las.y, las.z)).T
	points -= points.mean(axis=0) # center at origin
	
	# compute the mean/centroid
	points -= np.mean(points, axis = 0) # points - centroid

	# Open3D PointCloud
	pcd = o3d.geometry.PointCloud()
	pcd.points = o3d.utility.Vector3dVector(points)
	
	# plot with color: native RGB if present or with green/brown elevation gradient
	#if {"red", "green", "blue"}.issubset(las.point_format.dimension_names):
	#	colors = np.vstack((las.red, las.green, las.blue)).T / 65535.0
	#else:
	#	colors = elevation_to_rgb(points[:, 2])
	#pcd.colors = o3d.utility.Vector3dVector(colors)
	
	return pcd
	
def mean_shift_medial_axis(points, k=40, max_iter=10, tolerance=1e-4, use_gaussian=True):
	"""Iteratively shifts points toward local density centroids (medial axes).

	Args:
		points: (N, 3) numpy array of 3D coordinates.
		k: Number of nearest neighbors to define the local adaptive neighborhood.
		max_iter: Number of contraction iterations.
		tol: Convergence threshold for average point movement.
		use_gaussian: If True, uses a Gaussian kernel; if False, uses a flat (uniform) kernel.
	"""
	points = np.asarray(points.points)
	shifted_points = np.copy(points)
	n_pts = len(shifted_points)
	
	k = min(k, n_pts) # minimumn number of nearest neighbors shouldn't be more than existing points

	for iteration in range(max_iter):
		tree = cKDTree(shifted_points)

		# Query k nearest neighbors for all points at once (parallelized across CPU cores)
		dists, indices = tree.query(shifted_points, k=k, workers=-1)

		# All neighbor coordinates = (N, k, 3)
		nbr_pts = shifted_points[indices]

		if use_gaussian:
			# Adaptive bandwidth h_i = distance to the k-th farthest neighbor for each point
			# Add epsilon to prevent division by zero if points collapse onto the exact same spot
			local_h = dists[:, -1][:, None] + 1e-8

			# Gaussian kernel weights: shape (N, k)
			weights = np.exp(-(dists**2) / (2 * (local_h**2)))

			# Weighted average across the k neighbors: shape (N, 3)
			new_points = np.sum(
				nbr_pts * weights[:, :, None], axis=1
			) / np.sum(weights, axis=1, keepdims=True)
		else:
			# Simple unweighted centroid of the k nearest neighbors
			new_points = np.mean(nbr_pts, axis=1)

		# Check convergence point
		shift_dist = np.mean(np.linalg.norm(new_points - shifted_points, axis=1))
		shifted_points = new_points
 
		print(f"Iteration {iteration + 1}: Mean shift = {shift_dist:.6f}")

		if shift_dist < tolerance:
			# break early if shift distance is less than the required tolerance
			break

	return shifted_points

def compare_shifted_points(pcd_original, pcd_shifted):
	medial_pcd = o3d.geometry.PointCloud()
	medial_pcd.points = o3d.utility.Vector3dVector(pcd_shifted)
	medial_pcd.paint_uniform_color([1.0, 0.0, 0.0])  # Color medial axis red

	# Color original points grey for contrast
	pcd_original.paint_uniform_color([0.7, 0.7, 0.7])
	
	vis = o3d.visualization.VisualizerWithKeyCallback()
	vis.create_window(window_name="Toggle geoemtry (T)", width=1280, height=720)
	vis.add_geometry(pcd_original)
	
	# toggle
	state = {"visible": True}
	def toggle_geometry(vis):
		if state["visible"]:
			vis.remove_geometry(pcd_original, reset_bounding_box=False)
			vis.add_geometry(medial_pcd, reset_bounding_box=False)
		else:
			vis.remove_geometry(medial_pcd, reset_bounding_box=False)
			vis.add_geometry(pcd_original, reset_bounding_box=False)
		state["visible"] = not state["visible"]
		return False
	
	vis.register_key_callback(ord("T"), toggle_geometry)
	
	render_opt = vis.get_render_option()
	render_opt.background_color = np.asarray([0.05, 0.05, 0.05])  # Dark, but not black
	render_opt.point_size = 2.0

	# Set Camera to Right-Side-Up Isometric ALS View (+Z Up)
	view_ctl = vis.get_view_control()
	view_ctl.set_lookat([0.0, 0.0, 0.0])         # Look at the centered cloud origin (X, Y, Z)
	view_ctl.set_up([0.0, 0.0, 1.0])             # Force +Z (elevation) to point straight UP, [ux, uy, uz] representing the camera's upward orientation
	view_ctl.set_front([0.0, -1.0, 0.0])         # View from the South looking North, [fx, fy, fz] indicating the position of the camera relative to the lookat point
	view_ctl.set_zoom(1.0)                       # Frame the full tile (1 fully out)

	vis.run()
	vis.destroy_window()
