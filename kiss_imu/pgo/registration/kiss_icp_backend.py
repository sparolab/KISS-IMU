"""KISS-ICP registration (point-to-point ICP on a voxel-hash map, robust kernel = threshold / 3, adaptive
correspondence threshold from the model deviation) as a KISS-IMU LO backend. Uses kiss_icp's pybind core only
(no pydantic config). KISS-ICP gives no Hessian: use it with lo.info.mode = fixed."""
import numpy as np

from .base import Registration, RegistrationResult, register


@register('kiss_icp')
class KissICP(Registration):
    def __init__(self, voxel=1.0, max_points_per_voxel=20, max_range=100.0, max_num_iterations=500,
                 convergence_criterion=1e-4, num_threads=0, initial_threshold=2.0, min_motion_th=0.1,
                 source_voxel=None, **_unused):        # leftover small_gicp keys from the merged base config
        from kiss_icp.pybind import kiss_icp_pybind as kp
        self.kp = kp
        self.voxel, self.max_pts, self.max_range = voxel, max_points_per_voxel, max_range
        self.source_voxel = source_voxel or 0.5 * voxel          # KISS-ICP: frame voxel = 0.5 x map voxel ...
        self.reg = kp._Registration(max_num_iterations=max_num_iterations,
                                    convergence_criterion=convergence_criterion, max_num_threads=num_threads)
        self.thr = kp._AdaptiveThreshold(initial_threshold=initial_threshold, min_motion_th=min_motion_th,
                                         max_range=max_range)

    def _down(self, points, voxel):
        return np.asarray(self.kp._voxel_down_sample(self.kp._Vector3dVector(np.asarray(points, np.float64)), voxel))

    def prepare_source(self, points):
        return self._down(self._down(points, self.source_voxel), 1.5 * self.voxel)   # ... registered on 1.5 x voxel

    def prepare_target(self, points):
        m = self.kp._VoxelHashMap(voxel_size=self.voxel, max_distance=self.max_range,
                                  max_points_per_voxel=self.max_pts)
        m._add_points(self.kp._Vector3dVector(np.asarray(points, np.float64)))
        return m

    def align(self, source, target, T_init):
        sigma = self.thr._compute_threshold()
        T = np.asarray(self.reg._align_points_to_map(points=self.kp._Vector3dVector(source), voxel_map=target,
                                                    initial_guess=np.asarray(T_init, np.float64),
                                                    max_correspondance_distance=3.0 * sigma, kernel=sigma / 3.0))
        self.thr._update_model_deviation(model_deviation=np.linalg.inv(T_init) @ T)
        n = len(source)
        return RegistrationResult(T=T, converged=True, H=None, num_inliers=n, num_source=n,
                                  error=float('nan'), iterations=0, extra=dict(threshold=float(sigma)))
