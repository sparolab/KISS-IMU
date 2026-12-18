import os
from glob import glob

from setuptools import setup

pkg = 'kiss_imu_ros2'
setup(
    name=pkg,
    version='0.1.0',
    packages=[pkg],
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + pkg]),
                ('share/' + pkg, ['package.xml']),
                (os.path.join('share', pkg, 'launch'), glob('launch/*.launch.py'))],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Jiwon Choi',
    maintainer_email='jiwon2@inha.edu',
    description='ROS 2 node for online KISS-IMU',
    license='BSD-3-Clause',
    entry_points={'console_scripts': ['kiss_imu_node = kiss_imu_ros2.node:main']},
)
