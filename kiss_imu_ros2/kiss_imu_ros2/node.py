"""ROS 2 node: online KISS-IMU (kiss_imu.online.OnlineKissImu) on a live IMU + LiDAR stream.
Same topics, parameters and behaviour as kiss_imu_ros1 (see its scripts/kiss_imu_node.py).

The kiss_imu package must be importable: `pip install -e <KISS-IMU repo>`, or set KISS_IMU_ROOT (or the
kiss_imu_root parameter) to the repository.
"""
import os
import sys
import threading
import time
from collections import deque

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
if os.environ.get('KISS_IMU_ROOT'):
    sys.path.insert(0, os.environ['KISS_IMU_ROOT'])

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped, TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry, Path  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, qos_profile_sensor_data  # noqa: E402
from rclpy.time import Time  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2, PointField  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402


def _import_kiss_imu(root):
    if root:
        sys.path.insert(0, root)
    from kiss_imu.config import load_config
    from kiss_imu.online import OnlineKissImu
    from kiss_imu.online import pointcloud
    return load_config, OnlineKissImu, pointcloud


class KissImuNode(Node):
    def __init__(self):
        super().__init__('kiss_imu')
        P = self.declare_parameter
        root = P('kiss_imu_root', os.environ.get('KISS_IMU_ROOT', '')).value
        load_config, OnlineKissImu, self.pc = _import_kiss_imu(root)
        import kiss_imu
        repo = os.path.dirname(os.path.dirname(os.path.abspath(kiss_imu.__file__)))
        cfg_path = P('config', '').value or os.path.join(repo, 'configs', 'sim', 'os1.yaml')
        overrides = [x for x in (P('overrides', ['']).value or []) if x]    # [''] default: a typed empty list
        cfg = load_config(cfg_path, overrides)
        mode = P('warmstart_mode', 'process').value
        if mode == 'off':
            cfg.pop('warmstart', None)
        elif cfg.get('warmstart'):
            cfg['warmstart']['mode'] = mode
        ext = cfg.get('extrinsics') or {}
        self.out_dir = P('out_dir', '').value or None
        dev = P('device', '').value or None
        log = self.get_logger().info
        self.odo = OnlineKissImu(cfg, cfg_path, out_dir=self.out_dir or os.path.join('/tmp', 'kiss_imu_' + self.get_name()),
                                 device=dev, R_I_L=ext.get('R_I_L'), t_I_L=ext.get('t_I_L'), log=log)
        self.offset = self.odo.scan_time_offset
        self.frame = P('frame', 'first').value
        self.odom_frame = P('odom_frame', 'camera_init').value
        self.body_frame = P('body_frame', 'body').value
        self.publish_path = P('publish_path', False).value
        self.publish_cloud = P('publish_cloud', False).value
        self.publish_tf = P('publish_tf', True).value
        rel = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub_odom = self.create_publisher(Odometry, P('odom_topic', 'odometry').value, rel)
        if self.publish_path:
            self.path = Path()
            self.path.header.frame_id = self.odom_frame
            self.pub_path = self.create_publisher(Path, P('path_topic', 'path').value, 2)
        if self.publish_cloud:
            self.pub_cloud = self.create_publisher(PointCloud2, P('cloud_topic', 'cloud_registered').value, 5)
        self.tfb = TransformBroadcaster(self) if self.publish_tf else None
        sensor_qos = qos_profile_sensor_data if P('sensor_qos', False).value else rel
        imu_qos = QoSProfile(depth=2000, reliability=sensor_qos.reliability, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Imu, P('imu_topic', 'imu').value, self.on_imu, imu_qos)
        self.create_subscription(PointCloud2, P('points_topic', 'points').value, self.on_points,
                                 QoSProfile(depth=20, reliability=sensor_qos.reliability, history=HistoryPolicy.KEEP_LAST))
        self.q = deque()
        self.cv = threading.Condition()
        self.ms = deque(maxlen=200)
        self.n_out = 0
        self.alive = True
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()
        self.create_timer(10.0, self.report)
        log(f'kiss_imu: config {cfg_path}, warm-start {mode if cfg.get("warmstart") else "off"}, frame {self.frame}')

    @staticmethod
    def _sec(stamp):
        return stamp.sec + 1e-9 * stamp.nanosec

    def on_imu(self, m):
        w, f = m.angular_velocity, m.linear_acceleration
        with self.cv:
            self.q.append(('i', self._sec(m.header.stamp), (w.x, w.y, w.z), (f.x, f.y, f.z)))
            self.cv.notify()

    def on_points(self, m):
        with self.cv:
            self.q.append(('p', self._sec(m.header.stamp), m, None))
            self.cv.notify()

    def run(self):
        while self.alive and rclpy.ok():
            with self.cv:
                while not self.q and self.alive:
                    self.cv.wait(0.5)
                items = list(self.q)
                self.q.clear()
            got_scan = False
            for kind, t, a, b in items:
                if kind == 'i':
                    self.odo.add_imu(t, a, b)
                else:
                    self.odo.add_scan(t, self.pc.cloud_to_xyz(a))
                    got_scan = True
            if got_scan or self.odo.pending:
                tic = time.perf_counter()
                res = self.odo.poll()
                if res:
                    dt = 1e3 * (time.perf_counter() - tic) / len(res)
                    for r in res:
                        self.ms.append(dt)
                        self.publish(r)

    def publish(self, r):
        T = r.T if self.frame == 'first' else r.T_world
        stamp = Time(nanoseconds=int(round((r.t - self.offset) * 1e9))).to_msg()
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, self.odom_frame, self.body_frame
        p = o.pose.pose.position
        p.x, p.y, p.z = (float(x) for x in T[:3, 3])
        oq = o.pose.pose.orientation
        oq.x, oq.y, oq.z, oq.w = (float(x) for x in q)
        v = r.T_world[:3, :3].T @ r.v_world
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = (float(x) for x in v)
        self.pub_odom.publish(o)
        self.n_out += 1
        if self.tfb is not None:
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, self.odom_frame, self.body_frame
            tr = tf.transform.translation
            tr.x, tr.y, tr.z = (float(x) for x in T[:3, 3])
            ro = tf.transform.rotation
            ro.x, ro.y, ro.z, ro.w = (float(x) for x in q)
            self.tfb.sendTransform(tf)
        if self.publish_path:
            ps = PoseStamped()
            ps.header = o.header
            ps.pose = o.pose.pose
            self.path.poses.append(ps)
            self.path.header.stamp = stamp
            self.pub_path.publish(self.path)
        if self.publish_cloud and self.pub_cloud.get_subscription_count():
            pts = r.points @ T[:3, :3].T + T[:3, 3]
            c = PointCloud2()
            c.header.stamp, c.header.frame_id = stamp, self.odom_frame
            c.height, c.width = 1, len(pts)
            c.fields, c.is_bigendian, c.point_step = self.pc.xyz_fields(PointField), False, 12
            c.row_step, c.is_dense, c.data = 12 * len(pts), True, self.pc.xyz_bytes(pts)
            self.pub_cloud.publish(c)

    def report(self):
        if self.ms:
            ms = np.array(self.ms)
            self.get_logger().info(f'kiss_imu: {self.n_out} poses, {ms.mean():.1f} ms/scan (p95 '
                                   f'{np.percentile(ms, 95):.1f}), backlog {len(self.odo.pending)} scans, '
                                   f'warm-start {self.odo.ws_state}')

    def close(self):
        self.alive = False
        with self.cv:
            self.cv.notify()
        self.worker.join(timeout=5.0)
        try:
            self.odo.finish(self.out_dir)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'kiss_imu: finish failed: {e!r}')


def main():
    rclpy.init()
    node = KissImuNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
