from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import laspy

import tree_mesh

class PointCloudApp:

	def __init__(self, pcd=None, filename=None):
		self.pcd = pcd

		# Default parameters
		self.point_size = 2.0
		self.z_max = np.max(np.asarray(pcd.points)[:, 2])
		self.z_min = np.min(np.asarray(pcd.points)[:, 2])
		self.current_z_cutoff = self.z_max

		# Initialize GUI
		gui.Application.instance.initialize()
		self.window = gui.Application.instance.create_window(
			f"Open3D Point Cloud - {filename}", 1024, 768
		)
		self.window.set_on_layout(self._on_layout)

		# Create scene widget
		self.scene = gui.SceneWidget()
		self.scene.scene = rendering.Open3DScene(self.window.renderer)
		self.scene.scene.set_background([0.05, 0.05, 0.05, 1.0])  # dark, but not black

		# Sidebar control panel
		em = self.window.theme.font_size
		self.panel = gui.Vert(0, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))

		# select file option (with default)
		self.file_select_btn = gui.Button("Select Point Cloud Data")
		self.file_select_btn.set_on_clicked(self._on_change_file)
		self.panel.add_child(self.file_select_btn)
		self.panel.add_fixed(1.0 * em) # spacing on siderbar

		# point size slider
		self.panel.add_child(gui.Label("Point Size"))
		self.pt_slider = gui.Slider(gui.Slider.DOUBLE)
		self.pt_slider.set_limits(0.5, 10.0)
		self.pt_slider.double_value = self.point_size
		self.pt_slider.set_on_value_changed(self._on_point_size_changed)
		self.panel.add_child(self.pt_slider)
		self.panel.add_fixed(1.0 * em) # spacing on sidebar
		
		# run mesh generation
		self.run_mesh_btn = gui.Button("Run Mesh Generation")
		self.run_mesh_btn.set_on_clicked(self._on_run_mesh_generator)
		self.panel.add_child(self.run_mesh_btn)
		self.panel.add_fixed(1.0 * em) # spacing on sidebar
		
		# display layers generated
		self.panel.add_child(gui.Label("Mesh Layers"))
		self.mean_shift_btn = gui.Button("Mean Shift")
		self.mean_shift_btn.enabled = False
		self.panel.add_child(self.mean_shift_btn)

		self.delaunay_tri_btn = gui.Button("3D Delaunay Triangulation")
		self.delaunay_tri_btn.enabled = False
		self.panel.add_child(self.delaunay_tri_btn)

		self.raw_mst_btn = gui.Button("Raw MST")
		self.raw_mst_btn.enabled = False
		self.panel.add_child(self.raw_mst_btn)

		self.prune_mst_btn = gui.Button("Pruned MST")
		self.prune_mst_btn.enabled = False
		self.panel.add_child(self.prune_mst_btn)

		self.smoothed_mst_btn = gui.Button("Smoothed MST")
		self.smoothed_mst_btn.enabled = False
		self.panel.add_child(self.smoothed_mst_btn)

		self.simplified_mst_btn = gui.Button("Simplifed MST")
		self.simplified_mst_btn.enabled = False
		self.panel.add_child(self.simplified_mst_btn)

		self.cylinders_mst_btn = gui.Button("Cylinders along MST")
		self.cylinders_mst_btn.enabled = False
		self.panel.add_child(self.cylinders_mst_btn)

		self.single_qsm_btn = gui.Button("Single QSM")
		self.single_qsm_btn.enabled = False
		self.panel.add_child(self.single_qsm_btn)

		self.branches_qsm_btn = gui.Button("Brnaches along QSM")
		self.branches_qsm_btn.enabled = False
		self.panel.add_child(self.branches_qsm_btn)
		self.panel.add_fixed(1.0 * em) # spacing under buttons on sidebar

		# Z-Axis Height Filter
		'''
		self.panel.add_child(gui.Label("Max Z Height Cutoff"))
		self.z_slider = gui.Slider(gui.Slider.DOUBLE)
		self.z_slider.set_limits(self.z_min, self.z_max) # slider limits set to point cloud min/max
		self.z_slider.double_value = self.current_z_cutoff
		self.z_slider.set_on_value_changed(self._on_z_changed)
		self.panel.add_child(self.z_slider)
		self.panel.add_fixed(1.0 * em) # spacing on siderbar'''

		# reset to default
		reset_btn = gui.Button("Reset View & Filters")
		reset_btn.set_on_clicked(self._on_reset)
		self.panel.add_child(reset_btn)
		self.panel.add_fixed(1.0 * em) # spacing on sidebar

		# screenshot
		screenshot_btn = gui.Button("Save Screenshot")
		screenshot_btn.set_on_clicked(self._on_screenshot)
		self.panel.add_child(screenshot_btn)

		# add widgets to window
		self.window.add_child(self.scene)
		self.window.add_child(self.panel)

		# initalize geometry render and camera setup
		self._update_geometry(reset_camera=True)
				
	def _on_layout(self, layout_context):
		# set up layout of widget
		r = self.window.content_rect
		panel_width = 250 # size of panel sidebar
		btn_height = 30   # button height
		#self.btn.frame = gui.Rect(r.x, r.y, 150, btn_height) # fit button
		self.scene.frame = gui.Rect(r.x, r.y, r.width - panel_width, r.height)
		self.panel.frame = gui.Rect(
			r.get_right() - panel_width, r.y, panel_width, r.height
		)
		
	def _on_change_file(self):
		# select a file to display and run
		
		# open FileDialog
		file_dlg = gui.FileDialog(gui.FileDialog.OPEN, "Select Point Cloud File", self.window.theme)
		
		# attach a cancel and done option
		file_dlg.set_on_cancel(self._on_file_cancel)
		file_dlg.set_on_done(self._on_file_done)
		
		# display dialog option above window
		self.window.show_dialog(file_dlg)
	
	def _on_file_cancel(self):
		# close FileDialog
		self.window.close_dialog()
	
	def _on_file_done(self, path_to_file):
		# when file selected, close dialog window
		self.window.close_dialog()
		print(f"Selected file = {path_to_file}")
		file_name = path_to_file.split("/")[-1]
		
		# load selected file
		self.scene.scene.clear_geometry()
		pcd = tree_mesh.load_data(path_to_file)
		
		# update pcd and display
		def apply_new_pcd(): # defer scene update until after FileDialog finishes
			self.window.title = f"Open3D Point Cloud - {file_name}" # update window name with new file
			self._update_geometry(reset_camera=True, update_pcd=pcd)
		gui.Application.instance.post_to_main_thread(self.window, apply_new_pcd)

	def _on_run_mesh_generator(self):
		# run mesh generator and return files as layers
		pass
	
	def _on_screenshot(self):
		# save screenshot based on timestamp to local file
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		filename = f"pcd_{timestamp}.png"

		def on_image(image):
			o3d.io.write_image(filename, image, quality=9)
			print(f"Saved screenshot to {filename}")

		# Open3DScene wraps the low-level rendering.Scene at .scene
		self.scene.scene.scene.render_to_image(on_image)

	def _on_point_size_changed(self, value):
		# update point size based on slider
		self.point_size = value
		self._update_geometry()

	def _on_z_changed(self, value):
		# update z-axis max based on slider
		self.current_z_cutoff = value
		self._update_geometry()

	def _on_reset(self):
		# reset to defaults
		self.point_size = self.point_size
		self.current_z_cutoff = self.z_max

		# sync slider positions back to defaults
		self.pt_slider.double_value = self.point_size
		self.z_slider.double_value = self.current_z_cutoff

		self._update_geometry(reset_camera=True)

	def _set_default_camera(self, geometry, zoom=0.7):
		# set up dedfault camera
		bounds = geometry.get_axis_aligned_bounding_box()
		lookat = bounds.get_center()
		up = np.array([0.0, 0.0, 1.0]) # Force +Z (elevation) to point straight UP, [ux, uy, uz] representing the camera's upward orientation
		front = np.array([0.0, -1.0, 0.0]) # View from the South looking North, [fx, fy, fz] indicating the position of the camera relative to the lookat point

		max_extent = np.max(bounds.get_extent())
		fov = 60.0
		distance = (max_extent / (2.0 * np.tan(np.deg2rad(fov / 2.0)))) / zoom
		eye = lookat + front * distance

		self.scene.setup_camera(fov, bounds, lookat)
		self.scene.look_at(lookat, eye, up)

	def _update_geometry(self, reset_camera=False, update_pcd=None):
		# apply Z-axis height filter directly to original points
		
		if update_pcd is not None:
			# update point cloud data being displayed
			self.pcd = update_pcd
			points = np.asarray(update_pcd.points)
			self.z_max = np.max(np.asarray(points)[:, 2])
			self.z_min = np.min(np.asarray(points)[:, 2])
			self.current_z_cutoff = self.z_max
			#self.z_slider.set_limits(self.z_min, self.z_max)
			#self.z_slider.double_value = self.current_z_cutoff

		points = np.asarray(self.pcd.points)
		mask = points[:, 2] <= self.current_z_cutoff

		filtered_pcd = o3d.geometry.PointCloud()
		filtered_pcd.points = o3d.utility.Vector3dVector(points[mask])

		# configure material and point size
		mat = rendering.MaterialRecord()
		mat.shader = "defaultUnlit"
		mat.point_size = self.point_size

		# replace geometry in the scene before adding in new
		if self.scene.scene.has_geometry("point_cloud"):
			self.scene.scene.remove_geometry("point_cloud")
		self.scene.scene.add_geometry("point_cloud", filtered_pcd, mat)

		if reset_camera:
			self._set_default_camera(filtered_pcd)

		self.scene.force_redraw()

	def run(self):
		gui.Application.instance.run()


if __name__ == "__main__":
	laz_data_file = "testing_data/PinSyl_KA10_01/PinSyl_KA10_01_2019-09-13_q2_ULS-on.laz"
	#laz_data_file = "testing_data/QueRub_KA10_01/QueRub_KA10_01_2019-09-13_q2_ULS-on.laz"
	
	pcd_original = tree_mesh.load_data(laz_data_file)

	# Launch widget
	file_name = laz_data_file.split("/")[-1]
	app = PointCloudApp(filename=file_name, pcd=pcd_original)
	app.run()
