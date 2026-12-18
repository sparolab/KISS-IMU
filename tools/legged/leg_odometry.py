#!/usr/bin/env python3
"""Kinematic leg odometry for a quadruped (ANYmal C), numpy only (URDF parsed here, no KDL).

Base linear velocity in the base frame from the stance feet: a foot in contact does not move, so
    v_base = -( d/dt r_foot|joints + omega x r_foot ),   r_foot = FK(q) in the base frame,
averaged over the feet in contact (contact flags from tbai). d/dt r_foot|joints = J(q) qdot, by a forward difference
of the FK along qdot. omega = the IMU angular rate rotated into the base frame (IMU-base mount from the URDF).

ROS 1 node (default) publishes nav_msgs/Odometry (twist in the base frame + covariance) on ~odom_topic;
`python3 leg_odometry.py --bag BAG --out CSV` runs it offline on a recorded bag.
"""
import argparse
import xml.etree.ElementTree as ET

import numpy as np

LEGS = ('LF', 'RF', 'LH', 'RH')


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(a, q):
    a = np.asarray(a, float) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


class Kinematics:
    def __init__(self, urdf, base='base'):
        root = ET.parse(urdf).getroot()
        self.joints = {}
        for j in root.findall('joint'):
            o = j.find('origin')
            xyz = np.array([float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()])
            rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
            ax = j.find('axis')
            axis = [float(v) for v in ax.get('xyz').split()] if ax is not None else [1, 0, 0]
            self.joints[j.find('child').get('link')] = dict(name=j.get('name'), type=j.get('type'),
                                                            parent=j.find('parent').get('link'),
                                                            T=(rpy_to_R(*rpy), xyz), axis=axis)
        self.base = base
        self.chains = {leg: self._chain(f'{leg}_FOOT') for leg in LEGS}

    def _chain(self, link):
        out = []
        while link != self.base:
            j = self.joints[link]
            out.append(j)
            link = j['parent']
        return out[::-1]

    def frame(self, link, q=None):
        """Pose (R, p) of `link` in the base frame for joint angles q (dict name -> angle)."""
        R, p = np.eye(3), np.zeros(3)
        for j in self._chain(link):
            Rj, pj = j['T']
            p = p + R @ pj
            R = R @ Rj
            if j['type'] in ('revolute', 'continuous') and q is not None:
                R = R @ axis_angle(j['axis'], q.get(j['name'], 0.0))
        return R, p

    def foot(self, leg, q):
        R, p = np.eye(3), np.zeros(3)
        for j in self.chains[leg]:
            Rj, pj = j['T']
            p = p + R @ pj
            R = R @ Rj
            if j['type'] in ('revolute', 'continuous'):
                R = R @ axis_angle(j['axis'], q.get(j['name'], 0.0))
        return p


class LegOdometry:
    def __init__(self, urdf, imu_link='imu_link', base='base', eps=1e-3, point=(0.0, 0.0, 0.0)):
        self.kin = Kinematics(urdf, base)
        self.point = np.asarray(point, float)     # report the velocity of this base-frame point (e.g. the LiDAR/IMU)
        try:
            self.R_b_imu = self.kin.frame(imu_link)[0]
        except KeyError:
            self.R_b_imu = np.eye(3)
        self.eps = eps

    def velocity(self, q, qd, contacts, omega_imu):
        """q, qd: dict joint -> value; contacts: dict leg -> bool; omega_imu: IMU angular rate (IMU frame).
        Returns (v_base (3,), n_stance, spread) or (None, 0, None) without stance feet."""
        w = self.R_b_imu @ np.asarray(omega_imu, float)
        q2 = {k: q[k] + self.eps * qd.get(k, 0.0) for k in q}
        vs = []
        for leg in LEGS:
            if not contacts.get(leg):
                continue
            r = self.kin.foot(leg, q)
            v_rel = (self.kin.foot(leg, q2) - r) / self.eps
            vs.append(-(v_rel + np.cross(w, r)))
        if not vs:
            return None, 0, None
        V = np.array(vs)
        return V.mean(0) + np.cross(w, self.point), len(vs), float(np.linalg.norm(V - V.mean(0), axis=1).max())


def contacts_from_flags(flags, order=LEGS):
    return {leg: bool(f) for leg, f in zip(order, flags)}


def run_bag(args):
    import rosbag
    lo = LegOdometry(args.urdf, args.imu_link, point=[float(v) for v in args.point.split(',')])
    order = tuple(args.contact_order.split(','))
    q = qd = None; flags = None; omega = np.zeros(3); rows = []
    with rosbag.Bag(args.bag) as b:
        for topic, m, _ in b.read_messages(topics=[args.joints, args.contacts, args.imu]):
            if topic == args.imu:
                omega = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
            elif topic == args.contacts:
                flags = list(m.contact_flags)
            else:
                q = dict(zip(m.name, m.position)); qd = dict(zip(m.name, m.velocity))
                if flags is None:
                    continue
                v, n, spread = lo.velocity(q, qd, contacts_from_flags(flags, order), omega)
                t = m.header.stamp.to_sec()
                rows.append([t, *(v if v is not None else [np.nan] * 3), n, spread if spread is not None else np.nan])
    np.savetxt(args.out, np.array(rows), fmt='%.6f', header='t vx vy vz n_stance spread (base frame, m/s)')
    print(f'{len(rows)} samples -> {args.out}')


def run_node():
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState
    from tbai_ros_msgs.msg import RbdState
    rospy.init_node('leg_odometry')
    lo = LegOdometry(rospy.get_param('~urdf'), rospy.get_param('~imu_link', 'imu_link'))
    order = tuple(rospy.get_param('~contact_order', ','.join(LEGS)).split(','))
    sigma = rospy.get_param('~vel_sigma', 0.05)
    pub = rospy.Publisher(rospy.get_param('~odom_topic', 'leg_odometry'), Odometry, queue_size=50)
    st = dict(flags=None, omega=np.zeros(3))

    def on_imu(m):
        st['omega'] = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])

    def on_state(m):
        st['flags'] = list(m.contact_flags)

    def on_joints(m):
        if st['flags'] is None:
            return
        v, n, spread = lo.velocity(dict(zip(m.name, m.position)), dict(zip(m.name, m.velocity)),
                                   contacts_from_flags(st['flags'], order), st['omega'])
        if v is None:
            return
        o = Odometry()
        o.header.stamp = m.header.stamp
        o.header.frame_id = o.child_frame_id = rospy.get_param('~base_frame', 'base')
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = v
        c = (sigma + spread) ** 2
        o.twist.covariance = [c if i in (0, 7, 14) else (1e6 if i in (21, 28, 35) else 0.0) for i in range(36)]
        pub.publish(o)

    rospy.Subscriber(rospy.get_param('~imu_topic', 'imu'), Imu, on_imu, queue_size=200)
    rospy.Subscriber(rospy.get_param('~contacts_topic', 'tbai/state'), RbdState, on_state, queue_size=50)
    rospy.Subscriber(rospy.get_param('~joints_topic', 'joint_states'), JointState, on_joints, queue_size=50)
    rospy.spin()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag'); ap.add_argument('--out')
    ap.add_argument('--urdf'); ap.add_argument('--imu-link', default='imu_link')
    ap.add_argument('--contact-order', default=','.join(LEGS))
    ap.add_argument('--joints', default='/robot2/joint_states'); ap.add_argument('--contacts', default='/robot2/tbai/state')
    ap.add_argument('--imu', default='/robot2/imu/data')
    ap.add_argument('--point', default='0,0,0', help='base-frame point whose velocity is reported (ANYmal LiDAR: 0.25,0,0.45)')
    a, _ = ap.parse_known_args()
    run_bag(a) if a.bag else run_node()
