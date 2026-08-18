from yoga_analyzer.analysis.geometry import angle_degrees, horizontal_tilt_degrees, vector_angle_from_vertical


def test_right_angle_at_joint() -> None:
    angle = angle_degrees((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert angle is not None
    assert abs(angle - 90.0) < 1e-6


def test_straight_joint() -> None:
    angle = angle_degrees((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    assert angle is not None
    assert abs(angle - 180.0) < 1e-6


def test_upright_torso() -> None:
    # Image y increases downward, so hip (0.5, 0.7) to shoulder (0.5, 0.3) is up.
    tilt = vector_angle_from_vertical((0.5, 0.7), (0.5, 0.3))
    assert tilt is not None
    assert abs(tilt) < 1e-6


def test_level_shoulders() -> None:
    tilt = horizontal_tilt_degrees((0.3, 0.4), (0.7, 0.4))
    assert tilt is not None
    assert abs(tilt) < 1e-6


def test_level_shoulders_reversed_x() -> None:
    tilt = horizontal_tilt_degrees((0.7, 0.4), (0.3, 0.4))
    assert tilt is not None
    assert abs(tilt) < 1e-6
