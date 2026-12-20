import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d

# Shift high-density main-branch points towards the local mean (medial) axes

def mean_shift_medial_axis(points, k=40, max_iter=10, tolerance=1e-4, use_gaussian=True):
	"""Iteratively shifts points toward local density centroids (medial axes)

	Args:
		points: (N, 3) numpy array of 3D coordinates.
		k: Number of nearest neighbors to define the local adaptive neighborhood.
		max_iter: Number of contraction iterations.
		tolerance: Convergence threshold for average point movement.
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
			
	# convert to point cloud
	pcd_shifted = o3d.geometry.PointCloud()
	pcd_shifted.points = o3d.utility.Vector3dVector(shifted_points)
	
	return pcd_shifted
