"""ros2 launch kiss_imu_ros2 kiss_imu.launch.py sensor:=os1 imu_topic:=/imu points_topic:=/points"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

ARGS = dict(sensor='os1', config='', imu_topic='/imu', points_topic='/points', odom_topic='/kiss_imu/odometry',
            odom_frame='camera_init', body_frame='body', frame='first', warmstart_mode='process', publish_tf='true',
            publish_path='true', publish_cloud='false', sensor_qos='false', out_dir='', device='',
            kiss_imu_root=os.environ.get('KISS_IMU_ROOT', ''))


def generate_launch_description():
    lc = {k: LaunchConfiguration(k) for k in ARGS}
    # config: explicit path, else <kiss_imu_root>/configs/sim/<sensor>.yaml, else the node's default
    config = PythonExpression(["'", lc['config'], "' or ('", lc['kiss_imu_root'], "' and '", lc['kiss_imu_root'],
                               "/configs/sim/", lc['sensor'], ".yaml') or ''"])
    params = {k: lc[k] for k in ARGS if k not in ('sensor', 'config')}
    for b in ('publish_tf', 'publish_path', 'publish_cloud', 'sensor_qos'):
        params[b] = PythonExpression(["'", lc[b], "'.lower() == 'true'"])
    node = Node(package='kiss_imu_ros2', executable='kiss_imu_node', name='kiss_imu', output='screen',
                parameters=[params, {'config': config}])
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] + [node])
