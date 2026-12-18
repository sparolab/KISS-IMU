"""sensor_msgs/PointCloud2 <-> numpy without ROS-specific helpers (works for ROS 1, ROS 2 and rosbags messages,
which all expose fields / point_step / data / width / height / is_bigendian)."""

import numpy as np

# sensor_msgs/PointField datatypes
_DT = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def cloud_to_xyz(msg):
    """(N, 3) float64 x, y, z of a PointCloud2 (finite points only)."""
    off = {f.name: (f.offset, _DT[f.datatype]) for f in msg.fields}
    if not all(k in off for k in 'xyz'):
        raise ValueError(f'PointCloud2 without x/y/z fields: {sorted(off)}')
    end = '>' if msg.is_bigendian else '<'
    dt = np.dtype({'names': list('xyz'), 'formats': [end + off[k][1] for k in 'xyz'],
                   'offsets': [off[k][0] for k in 'xyz'], 'itemsize': msg.point_step})
    n = msg.width * msg.height
    buf = msg.data if isinstance(msg.data, (bytes, bytearray, memoryview)) else bytes(msg.data)
    if msg.row_step and msg.height > 1 and msg.row_step != msg.width * msg.point_step:   # padded rows
        rows = [np.frombuffer(buf, dt, msg.width, r * msg.row_step) for r in range(msg.height)]
        a = np.concatenate(rows)
    else:
        a = np.frombuffer(buf, dt, n)
    xyz = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
    return xyz[np.isfinite(xyz).all(1)]


def xyz_fields(PointField):
    """PointField list for float32 x, y, z (PointField: the message class of the ROS version in use)."""
    return [PointField(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate('xyz')]


def xyz_bytes(points):
    return np.ascontiguousarray(points, dtype=np.float32).tobytes()
