#!/usr/bin/env python3
"""ROS 1 node: online KISS-IMU (kiss_imu.online.OnlineKissImu) on a live IMU + LiDAR stream.

Subscribes   ~imu_topic     sensor_msgs/Imu
             ~points_topic  sensor_msgs/PointCloud2 (any layout with float x, y, z)
Publishes    ~odom_topic    nav_msgs/Odometry, odom_frame -> body_frame, stamped with the scan stamp: the IMU frame
                            relative to its pose at the first scan (as FAST-LIO's /Odometry in camera_init), or the
                            gravity-aligned PGO world with ~frame: world
             ~path_topic    nav_msgs/Path (if ~publish_path)
             ~cloud_topic   the scan in odom_frame at its estimated pose (if ~publish_cloud)
             TF odom_frame -> body_frame (if ~publish_tf)
Parameters   ~config        KISS-IMU config (default: <repo>/configs/sim/os1.yaml); ~overrides: ["key=value", ...]
             ~warmstart_mode  process (default: learn in a child process while the PGO runs) | sync | off
             ~out_dir       where the warm-start writes its model and, at shutdown, the trajectories (optional)
             ~device        torch device for the denoiser (default: cuda if available)

Callbacks only queue the messages; one worker thread feeds them to the estimator in arrival order, so the
estimate does not depend on callback timing. A scan is processed once the IMU stream has passed its stamp.
"""
import os
import sys
import threading
import time
from collections import deque

_HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.environ.get('KISS_IMU_ROOT') or os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, ROOT)
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402
import rospy  # noqa: E402
import tf2_ros  # noqa: E402
from geometry_msgs.msg import PoseStamped, TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry, Path  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2, PointField  # noqa: E402

from kiss_imu.config import load_config  # noqa: E402
from kiss_imu.online import OnlineKissImu  # noqa: E402
from kiss_imu.online.pointcloud import cloud_to_xyz, xyz_bytes, xyz_fields  # noqa: E402


class Node:
    def __init__(self):
        cfg_path = rospy.get_param('~config', os.path.join(ROOT, 'configs', 'sim', 'os1.yaml'))
        cfg = load_config(cfg_path, rospy.get_param('~overrides', []))
        mode = rospy.get_param('~warmstart_mode', 'process')
        if mode == 'off':
            cfg.pop('warmstart', None)
        elif cfg.get('warmstart'):
            cfg['warmstart']['mode'] = mode
        ext = cfg.get('extrinsics') or {}
        self.out_dir = rospy.get_param('~out_dir', '') or None
        dev = rospy.get_param('~device', '') or None
        self.odo = OnlineKissImu(cfg, cfg_path, out_dir=self.out_dir or os.path.join('/tmp', 'kiss_imu_' + rospy.get_name().strip('/').replace('/', '_')),
                                 device=dev, R_I_L=ext.get('R_I_L'), t_I_L=ext.get('t_I_L'), log=rospy.loginfo)
        self.offset = self.odo.scan_time_offset
        self.scan_stamps = {}
        self.frame = rospy.get_param('~frame', 'first')
        self.odom_frame = rospy.get_param('~odom_frame', 'camera_init')
        self.body_frame = rospy.get_param('~body_frame', 'body')
        self.pub_odom = rospy.Publisher(rospy.get_param('~odom_topic', 'odometry'), Odometry, queue_size=100)
        self.publish_path = rospy.get_param('~publish_path', False)
        self.publish_cloud = rospy.get_param('~publish_cloud', False)
        self.publish_tf = rospy.get_param('~publish_tf', True)
        if self.publish_path:
            self.path = Path()
            self.path.header.frame_id = self.odom_frame
            self.pub_path = rospy.Publisher(rospy.get_param('~path_topic', 'path'), Path, queue_size=2)
        if self.publish_cloud:
            self.pub_cloud = rospy.Publisher(rospy.get_param('~cloud_topic', 'cloud_registered'), PointCloud2, queue_size=5)
        self.tfb = tf2_ros.TransformBroadcaster() if self.publish_tf else None
        self.q = deque()
        self.cv = threading.Condition()
        self.ms = deque(maxlen=200)
        self.n_out = 0
        rospy.Subscriber(rospy.get_param('~imu_topic', 'imu'), Imu, self.on_imu, queue_size=2000, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~points_topic', 'points'), PointCloud2, self.on_points, queue_size=20,
                         tcp_nodelay=True)
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()
        rospy.Timer(rospy.Duration(10.0), self.report)
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo('kiss_imu: config %s, warm-start %s, frame %s', cfg_path, mode if cfg.get('warmstart') else 'off',
                      self.frame)

    # ------------------------------------------------------------------ input
    def on_imu(self, m):
        w, f = m.angular_velocity, m.linear_acceleration
        with self.cv:
            self.q.append(('i', m.header.stamp.to_sec(), (w.x, w.y, w.z), (f.x, f.y, f.z)))
            self.cv.notify()

    def on_points(self, m):
        with self.cv:
            self.q.append(('p', m.header.stamp.to_sec(), m, None))
            self.scan_stamps[m.header.stamp.to_sec()] = m.header.stamp   # exact header stamp, re-used on output
            self.cv.notify()

    def scan_stamp(self, t):
        """The scan's own header stamp (rospy.Time.from_sec(float) truncates, e.g. 1 ns early on a 1 ms grid)."""
        with self.cv:
            for k in [k for k in self.scan_stamps if k < t - 5.0]:
                del self.scan_stamps[k]
            if self.scan_stamps:
                k = min(self.scan_stamps, key=lambda k: abs(k - t))
                if abs(k - t) < 1e-3:
                    return self.scan_stamps[k]
        return rospy.Time.from_sec(t)

    # ------------------------------------------------------------------ worker
    def run(self):
        while not rospy.is_shutdown():
            with self.cv:
                while not self.q and not rospy.is_shutdown():
                    self.cv.wait(0.5)
                items = list(self.q)
                self.q.clear()
            got_scan = False
            for kind, t, a, b in items:
                if kind == 'i':
                    self.odo.add_imu(t, a, b)
                else:
                    self.odo.add_scan(t, cloud_to_xyz(a))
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
        stamp = self.scan_stamp(r.t - self.offset)
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = stamp, self.odom_frame, self.body_frame
        p = o.pose.pose.position
        p.x, p.y, p.z = T[:3, 3]
        oq = o.pose.pose.orientation
        oq.x, oq.y, oq.z, oq.w = q
        v = r.T_world[:3, :3].T @ r.v_world            # body-frame velocity
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = v
        self.pub_odom.publish(o)
        self.n_out += 1
        if self.tfb is not None:
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, self.odom_frame, self.body_frame
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = T[:3, 3]
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
            self.tfb.sendTransform(tf)
        if self.publish_path:
            ps = PoseStamped()
            ps.header = o.header
            ps.pose = o.pose.pose
            self.path.poses.append(ps)
            self.path.header.stamp = stamp
            self.pub_path.publish(self.path)
        if self.publish_cloud and self.pub_cloud.get_num_connections():
            pts = r.points @ T[:3, :3].T + T[:3, 3]
            c = PointCloud2()
            c.header.stamp, c.header.frame_id = stamp, self.odom_frame
            c.height, c.width = 1, len(pts)
            c.fields, c.is_bigendian, c.point_step = xyz_fields(PointField), False, 12
            c.row_step, c.is_dense, c.data = 12 * len(pts), True, xyz_bytes(pts)
            self.pub_cloud.publish(c)

    def report(self, _):
        if self.ms:
            ms = np.array(self.ms)
            rospy.loginfo('kiss_imu: %d poses, %.1f ms/scan (p95 %.1f), backlog %d scans, warm-start %s',
                          self.n_out, ms.mean(), np.percentile(ms, 95), len(self.odo.pending), self.odo.ws_state)

    def shutdown(self):
        try:
            self.odo.finish(self.out_dir)
        except Exception as e:  # noqa: BLE001
            rospy.logwarn('kiss_imu: finish failed: %r', e)


if __name__ == '__main__':
    rospy.init_node('kiss_imu')
    Node()
    rospy.spin()
