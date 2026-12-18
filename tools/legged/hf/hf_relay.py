#!/usr/bin/env python3
"""FAST-LIO odometry -> Holistic Fusion pose, re-expressed in FAST-LIO's own frame and stamps (SKiD lio_core seam).

For every FAST-LIO message (camera_init -> body, the level LiDAR/IMU frame, scan stamp) publish one message with the
same header, frames and stamp. Its pose is HF's IMU pose at that stamp (nearest sample of the IMU-rate HF estimate,
within max_dt), mapped into FAST-LIO's frame by the fixed transform taken at the first HF sample:
    T_out(t) = T_fl(t1) * T_hf(t1)^-1 * T_hf(t)
Before HF is initialized, or when no HF sample is close enough, the FAST-LIO pose is passed through unchanged
(counted in the 10 s report). The HF IMU frame must equal FAST-LIO's body frame (robot2 sim: both robot2/velodyne).
params: ~fastlio_topic, ~hf_topic (/holistic_fusion/est_odometry_world_imu), ~out_topic, ~max_dt (0.02 s)
"""
import bisect
import threading

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from scipy.spatial.transform import Rotation


def to_T(p):
    T = np.eye(4)
    q = p.orientation
    try:
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    except AttributeError:  # scipy < 1.4
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_dcm()
    T[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return T


def quat(R):
    try:
        return Rotation.from_matrix(R).as_quat()
    except AttributeError:
        return Rotation.from_dcm(R).as_quat()


class Relay:
    def __init__(self):
        self.max_dt = rospy.get_param('~max_dt', 0.02)
        self.lock = threading.Lock()
        self.ht, self.hT = [], []          # HF samples (sorted stamps, 4x4)
        self.C = None                      # T_fl(t1) * T_hf(t1)^-1
        self.n = {'hf': 0, 'pass': 0}
        self.pub = rospy.Publisher(rospy.get_param('~out_topic'), Odometry, queue_size=50)
        rospy.Subscriber(rospy.get_param('~hf_topic', '/holistic_fusion/est_odometry_world_imu'), Odometry,
                         self.on_hf, queue_size=2000, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~fastlio_topic'), Odometry, self.on_fl, queue_size=50, tcp_nodelay=True)
        rospy.Timer(rospy.Duration(10.0), self.report)

    def on_hf(self, m):
        with self.lock:
            t = m.header.stamp.to_sec()
            if self.ht and t <= self.ht[-1]:
                return
            self.ht.append(t); self.hT.append(to_T(m.pose.pose))
            if len(self.ht) > 4000:
                del self.ht[:1000]; del self.hT[:1000]

    def hf_at(self, t):
        i = bisect.bisect_left(self.ht, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(self.ht) and (best is None or abs(self.ht[j] - t) < abs(self.ht[best] - t)):
                best = j
        if best is None or abs(self.ht[best] - t) > self.max_dt:
            return None
        return self.hT[best]

    def on_fl(self, m):
        t = m.header.stamp.to_sec()
        with self.lock:
            H = self.hf_at(t)
            if H is not None and self.C is None:
                self.C = to_T(m.pose.pose) @ np.linalg.inv(H)
                rospy.loginfo('hf_relay: HF initialized at %.3f s, switching from FAST-LIO pass-through', t)
        o = Odometry()
        o.header = m.header                         # same stamp (exact ros::Time) and frames as FAST-LIO
        o.child_frame_id = m.child_frame_id
        o.twist = m.twist
        o.pose.covariance = m.pose.covariance
        if H is None or self.C is None:
            o.pose.pose = m.pose.pose
            self.n['pass'] += 1
        else:
            T = self.C @ H
            q = quat(T[:3, :3])
            p = o.pose.pose
            p.position.x, p.position.y, p.position.z = T[:3, 3]
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
            self.n['hf'] += 1
        self.pub.publish(o)

    def report(self, _):
        rospy.loginfo('hf_relay: %d from HF, %d FAST-LIO pass-through', self.n['hf'], self.n['pass'])


if __name__ == '__main__':
    rospy.init_node('hf_relay')
    Relay()
    rospy.spin()
