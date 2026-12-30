import numpy as np
import scipy
import open3d as o3d

'''
	Shift high-density main-branch points towards the local mean (medial) axes
'''

def mean_shift_medial_axis(points, k=40, max_iter=10, tolerance=1e-4, use_gaussian=True):
	"""Iteratively shifts points toward local density centroids (medial axes)

	Input:
		points: (N, 3) open3d array of 3D coordinates of raw point cloud
		k: Number of nearest neighbors to define the local adaptive neighborhood
		max_iter: Number of contraction iterations
		tolerance: Convergence threshold for average point movement
		use_gaussian: If True, uses a Gaussian kernel; if False, uses a flat (uniform) kernel
	Output:
		points: (N, 3) open3d array of 3D coordinates of mean-shifted point cloud
	"""
	print(f"[Mean-Shift] Calculating Mean-Shift")
	points = np.asarray(points.points) # convert points from coordinates to numpy array
	shifted_points = np.copy(points)   # create a copy to modify
	n_pts = len(shifted_points)        # count total points in input data
	
	if k > n_pts:
		# recalculate k, since the minimumn number of nearest neighbors shouldn't be more than existing points
		print("[Mean-Shift] Recalculating k, as number of nearest neighbors is more than existing points")
		print(f"[Mean-Shift] old k = {k}")
		print(f"[Mean-Shift] new k = {n_pts}")
		k = min(k, n_pts)

	for iteration in range(max_iter): # iterate through (max_iter times), each time, contracting down
		
		tree = scipy.spatial.KDTree(shifted_points) # create a K-nearest neighbors tree based on input points (which are iterated on each for loop)

		# Query k nearest neighbors for all points at once (parallelized across CPU cores)
		dists, indices = tree.query(shifted_points, k=k, workers=-1) # workers = -1 (given all CPU threads are used)

		# All neighbor coordinates = (N, k, 3)
		nbr_pts = shifted_points[indices] # define the coordinates of all k nearest neighbors

		if use_gaussian:
			# Use guassian kernel by default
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
 
		# Check on convergence, if within tolerance, break out early
		shift_dist = np.mean(np.linalg.norm(new_points - shifted_points, axis=1))
		print(f"[Mean-Shift] Iteration {iteration + 1}: Shift distance = {shift_dist:.6f}")
		
		# update points
		shifted_points = new_points

		if shift_dist < tolerance:
			# break early if shift distance is less than the required tolerance
			break
			
	# convert numpy array back to Open3D point cloud
	pcd_mean_shifted = o3d.geometry.PointCloud()
	pcd_mean_shifted.points = o3d.utility.Vector3dVector(shifted_points)
	print(f"[Mean-Shift] Mean-shifted points = {len(pcd_mean_shifted.points)}")
	
	return pcd_mean_shifted
