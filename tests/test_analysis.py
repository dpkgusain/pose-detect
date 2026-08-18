from tests.helpers import warrior_ii_frame
from yoga_analyzer.analysis.measurements import analyze_landmarks, measure_frame


def test_warrior_ii_measurements() -> None:
    frame = warrior_ii_frame()
    measured = measure_frame(frame)

    assert measured.joint_angles["left_knee"] is not None
    assert measured.joint_angles["right_knee"] is not None
    assert measured.joint_angles["left_knee"] < 130
    assert measured.joint_angles["right_knee"] > 150
    assert measured.relative_positions["front_leg_guess"] == "left"
    assert measured.torso["tilt_from_vertical_deg"] is not None
    assert abs(measured.torso["tilt_from_vertical_deg"]) < 15
    assert measured.symmetry["knee_angle_diff_deg"] is not None
    assert measured.symmetry["knee_angle_diff_deg"] > 20


def test_analyze_landmarks_aggregates() -> None:
    frames = [warrior_ii_frame(0), warrior_ii_frame(1)]
    report = analyze_landmarks("Warrior II", frames, frames_sampled=4)

    assert report.pose == "Warrior II"
    assert report.frames_with_person == 2
    assert report.frames_analyzed == 4
    angles = report.observations["joint_angles_median_deg"]
    assert angles["left_knee"] < 130
    assert angles["right_knee"] > 150
    assert report.observations["relative_positions"]["front_leg_guess"] == "left"
    assert report.observations["summary"]["front_leg_guess"] == "left"
    assert report.observations["summary"]["front_knee_angle_deg"] == angles["left_knee"]


def test_low_visibility_frames_are_skipped() -> None:
    frame = warrior_ii_frame()
    for point in frame.landmarks.values():
        object.__setattr__(point, "visibility", 0.1)
        object.__setattr__(point, "presence", 0.1)
    report = analyze_landmarks("Warrior II", [frame])
    assert report.observations == {}
    assert report.representative_frame_index is None
