from datetime import datetime
from pathlib import Path
import threading
import time

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import laspy

import tree_mesh

class PointCloudApp:

	def __init__(self, pcd=None, input_file=None):
		self.app = gui.Application.instance
		self.app.initialize()

		self.pcd = pcd
		self.filename = laz_data_file.split("/")[-1]
		self.file_with_path = Path(input_file).resolve()
		self.tree_mesh = None # tree class (get when run mesh)

		# Default parameters
		self.point_size = 2.0
		self.z_max = np.max(np.asarray(pcd.points)[:, 2])
		self.z_min = np.min(np.asarray(pcd.points)[:, 2])
		self.current_z_cutoff = self.z_max

		# Initialize GUI
		gui.Application.instance.initialize()
		self.window = gui.Application.instance.create_window(
			f"Open3D Point Cloud - {self.filename}", 1024, 768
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
		self.pt_slider = gui.Slider(gui.Slider.INT)
		self.pt_slider.set_limits(1, 10)
		self.pt_slider.int_value = int(self.point_size)
		self.pt_slider.set_on_value_changed(self._on_point_size_changed)
		self.panel.add_child(self.pt_slider)
		self.panel.add_fixed(1.0 * em) # spacing on sidebar
		
		# tracking loading/progress bars (hidden when not in use)
		self.is_loading = False
		self.status_label = gui.Label("Run mesh for additional layers")
		self.progress_bar = gui.ProgressBar()
		self.progress_bar.visible = False
		self.panel.add_child(self.status_label)
		self.panel.add_child(self.progress_bar)		
		
		# run mesh generation
		self.run_mesh_btn = gui.Button("Run Mesh Generation")
		self.run_mesh_btn.set_on_clicked(self._on_run_mesh_generator)
		self.panel.add_child(self.run_mesh_btn)
		self.panel.add_fixed(1.0 * em) # spacing on sidebar
		
		# display layers generated
		self.panel.add_child(gui.Label("Mesh Layers"))
		self.raw_pcd_btn = gui.Button("Raw Point Cloud")
		self.raw_pcd_btn.enabled = False
		self.raw_pcd_btn.set_on_clicked(lambda: self._layer_clicked("raw_pcd"))
		self.panel.add_child(self.raw_pcd_btn)
		
		self.mean_shift_btn = gui.Button("Mean Shift")
		self.mean_shift_btn.enabled = False
		self.mean_shift_btn.set_on_clicked(lambda: self._layer_clicked("mean_shift"))
		self.panel.add_child(self.mean_shift_btn)

		self.delaunay_tri_btn = gui.Button("3D Delaunay Triangulation")
		self.delaunay_tri_btn.enabled = False
		self.delaunay_tri_btn.set_on_clicked(lambda: self._layer_clicked("delaunay_triangle"))
		self.panel.add_child(self.delaunay_tri_btn)

		self.raw_mst_btn = gui.Button("Raw MST")
		self.raw_mst_btn.enabled = False
		self.raw_mst_btn.set_on_clicked(lambda: self._layer_clicked("raw_mst"))
		self.panel.add_child(self.raw_mst_btn)

		self.prune_mst_btn = gui.Button("Pruned MST")
		self.prune_mst_btn.enabled = False
		self.prune_mst_btn.set_on_clicked(lambda: self._layer_clicked("pruned_mst"))
		self.panel.add_child(self.prune_mst_btn)

		self.smoothed_mst_btn = gui.Button("Smoothed MST")
		self.smoothed_mst_btn.enabled = False
		self.smoothed_mst_btn.set_on_clicked(lambda: self._layer_clicked("smoothed_mst"))
		self.panel.add_child(self.smoothed_mst_btn)

		self.simplified_mst_btn = gui.Button("Simplifed MST")
		self.simplified_mst_btn.enabled = False
		self.simplified_mst_btn.set_on_clicked(lambda: self._layer_clicked("simplified_mst"))
		self.panel.add_child(self.simplified_mst_btn)

		self.cylinders_mst_btn = gui.Button("Cylinders along MST")
		self.cylinders_mst_btn.enabled = False
		self.cylinders_mst_btn.set_on_clicked(lambda: self._layer_clicked("cylinders_mst"))
		self.panel.add_child(self.cylinders_mst_btn)

		self.single_qsm_btn = gui.Button("Single QSM")
		self.single_qsm_btn.enabled = False
		self.single_qsm_btn.set_on_clicked(lambda: self._layer_clicked("single_qsm"))
		self.panel.add_child(self.single_qsm_btn)

		self.branches_qsm_btn = gui.Button("Brnaches along QSM")
		self.branches_qsm_btn.enabled = False
		self.branches_qsm_btn.set_on_clicked(lambda: self._layer_clicked("branches_qsm"))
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
			self.file_with_path = path_to_file
			self._update_geometry(reset_camera=True, update_pcd=pcd)
		
		gui.Application.instance.post_to_main_thread(self.window, apply_new_pcd)

	def _on_run_mesh_generator(self):
		# run mesh generator and return files as layers
		if self.is_loading:
			return
		
		# update UI for loading state on main thread
		self.is_loading = True
		self.run_mesh_btn.enabled = False # prevent from clicking twice while in use
		self.progress_bar.value = 0.0
		self.progress_bar.visible = True
		self.window.set_needs_layout()
		
		# start spinning animatin
		threading.Thread(target=self._animate_spinner, daemon=True).start()
		self.app.run_in_thread(self._mesh_generator)
			
	def _mesh_generator(self):
		self.tree_mesh = tree_mesh.TreeMesh(filename=self.file_with_path)
				
		def on_complete():
			self.is_loading = False
			self.status_label.text = "Complete! Re-run?"
			self.progress_bar.visible = False
			self.run_mesh_btn.enabled = True
			
			# enable layers for mesh
			self.raw_pcd_btn.enabled = True
			self.mean_shift_btn.enabled = True
			self.delaunay_tri_btn.enabled = True
			self.raw_mst_btn.enabled = True
			self.prune_mst_btn.enabled = True
			self.smoothed_mst_btn.enabled = True
			self.simplified_mst_btn.enabled = True
			self.cylinders_mst_btn.enabled = True
			self.single_qsm_btn.enabled = True
			self.branches_qsm_btn.enabled = True
		
		self.app.post_to_main_thread(self.window, on_complete)

	def _animate_spinner(self):
		frames = ['|', '/', '--', '\\']

		idx = 0
		while self.is_loading:
			frame = frames[idx % len(frames)]
			idx += 1
				
			def update_label(f=frame):
				if self.is_loading:
					self.status_label.text = f"[{f}] Processing..."
					self.window.set_needs_layout()
					self.window.post_redraw()

			self.app.post_to_main_thread(self.window, update_label)
			time.sleep(0.1)

	def _layer_clicked(self, button_name):
		# replace with new layer
		layer_dict = {
					"raw_pcd": self.tree_mesh.pcd,
					"mean_shift": self.tree_mesh.pcd_mean_shifted,
					"delaunay_triangle": self.tree_mesh.delaunay_triangle_mesh,
					"raw_mst": self.tree_mesh.mst_lines,
					"pruned_mst": self.tree_mesh.pruned_mst_lines,
					"smoothed_mst": self.tree_mesh.smoothed_mst_lines,
					"simplified_mst": self.tree_mesh.collapsed_mst_lines,
					"cylinders_mst": self.tree_mesh.qsm_mesh,
					"single_qsm": self.tree_mesh.unbroken_mesh,
					"branches_qsm": self.tree_mesh.updated_qsm
					}
		
		# replace existing geometry
		self.scene.scene.clear_geometry()
		
		# configure to either point cloud or triangle mesh
		mat = rendering.MaterialRecord()
		if isinstance(layer_dict[button_name], o3d.geometry.TriangleMesh):
			mat.shader = "defaultUnlit"
			# Ensure normals exist so the mesh isn't pitch black under lighting
			if not layer_dict[button_name].has_vertex_normals():
				layer_dict[button_name].compute_vertex_normals()
		elif isinstance(layer_dict[button_name], o3d.geometry.LineSet):
			mat.shader = "unlitLine"
			mat.line_width = self.point_size
		else:  # PointCloud
			mat.shader = "defaultUnlit"
			mat.point_size = self.point_size
			
		# wireframe
		if button_name == "delaunay_triangle":
			# wireframe as LineSet
			wire_mat = rendering.MaterialRecord()
			wire_mat.shader = "unlitLine"
			wire_mat.line_width = 1.5  # Line thickness in pixels (adjust for HiDPI)
			wire_mat.base_color = [0.0, 0.0, 0.0, 1.0]  # Black RGBA
			wireframe = o3d.geometry.LineSet.create_from_triangle_mesh(layer_dict[button_name])
			self.scene.scene.add_geometry("mesh_wireframe", wireframe, wire_mat)
			

		self.scene.scene.add_geometry("active_geometry", layer_dict[button_name], mat)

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
		#self.z_slider.double_value = self.current_z_cutoff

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
		self.app.run()


if __name__ == "__main__":
	laz_data_file = "testing_data/PinSyl_KA10_01/PinSyl_KA10_01_2019-09-13_q2_ULS-on.laz"
	#laz_data_file = "testing_data/QueRub_KA10_01/QueRub_KA10_01_2019-09-13_q2_ULS-on.laz"
	
	pcd_original = tree_mesh.load_data(laz_data_file)

	# Launch widget
	file_name = laz_data_file.split("/")[-1]
	app = PointCloudApp(input_file=laz_data_file, pcd=pcd_original)
	app.run()
