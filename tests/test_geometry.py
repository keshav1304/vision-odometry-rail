import numpy as np

from railvo.calib.geometry import Camera, invert_T, make_T, quat_xyzw_to_rot, transform


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_quat_identity_and_yaw():
    assert np.allclose(quat_xyzw_to_rot([0, 0, 0, 1]), np.eye(3))
    s = np.sin(np.radians(45))  # 90 deg about z
    assert np.allclose(quat_xyzw_to_rot([0, 0, s, s]), _rot_z(90))


def test_invert_roundtrip():
    T = make_T(_rot_z(30), np.array([1.0, -2.0, 3.0]))
    p = np.random.default_rng(0).normal(size=(10, 3))
    assert np.allclose(transform(invert_T(T), transform(T, p)), p)


def _cam(T_base_cam=None) -> Camera:
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    T = T_base_cam if T_base_cam is not None else np.eye(4)
    return Camera("test", K, np.zeros(5), 1280, 720, T)


def test_point_ahead_projects_to_principal_point():
    # Camera at origin with vehicle axes: a point straight ahead (+X) hits the image center.
    uv, depth, idx = _cam().project(np.array([[10.0, 0.0, 0.0]]))
    assert np.allclose(uv, [[640, 360]]) and np.allclose(depth, [10.0]) and idx.tolist() == [0]


def test_left_and_up_map_to_image_left_and_top():
    uv, _, _ = _cam().project(np.array([[10.0, 1.0, 0.0], [10.0, 0.0, 1.0]]))
    assert uv[0, 0] < 640  # +Y (left) -> smaller u
    assert uv[1, 1] < 360  # +Z (up)   -> smaller v


def test_points_behind_or_outside_are_dropped():
    uv, _, idx = _cam().project(np.array([[-5.0, 0, 0], [10.0, 50.0, 0], [10.0, 0, 0]]))
    assert idx.tolist() == [2]


def test_camera_height_offset():
    # Camera 2 m above the rails: a rail-plane point 20 m ahead appears below the center.
    cam = _cam(make_T(np.eye(3), np.array([0.0, 0.0, 2.0])))
    uv, _, _ = cam.project(np.array([[20.0, 0.0, 0.0]]))
    assert np.isclose(uv[0, 1], 360 + 1000 * 2 / 20)
