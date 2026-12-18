#!/usr/bin/env python3
"""Leg-odometry CSV (t vx vy vz n spread, base frame) -> bag of nav_msgs/Odometry on TOPIC (twist only).
usage: csv_to_odom_bag.py CSV OUT_BAG [--topic /leg/odometry] [--frame hf_base] [--sigma 0.1]"""
import argparse
import numpy as np, rosbag, rospy
from nav_msgs.msg import Odometry

ap = argparse.ArgumentParser()
ap.add_argument('csv'); ap.add_argument('out')
ap.add_argument('--topic', default='/leg/odometry'); ap.add_argument('--frame', default='hf_base')
ap.add_argument('--sigma', type=float, default=0.1)
a = ap.parse_args()
L = np.loadtxt(a.csv)
n = 0
with rosbag.Bag(a.out, 'w') as b:
    for t, vx, vy, vz, k, s in L:
        if not (k > 0 and np.isfinite(vx)):
            continue
        m = Odometry(); m.header.stamp = rospy.Time.from_sec(t); m.header.frame_id = a.frame; m.child_frame_id = a.frame
        m.pose.pose.orientation.w = 1.0
        m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = vx, vy, vz
        c = (a.sigma + s) ** 2
        m.twist.covariance = [c if i in (0, 7, 14) else 0.0 for i in range(36)]
        b.write(a.topic, m, m.header.stamp); n += 1
print(n, 'leg odometry messages ->', a.out)
