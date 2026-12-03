"""Profile defaults match the installed description and planner packages."""

import pytest

from task_priority_kinematic_control_rqt.robot_profile import RobotProfile


SERVICES = (
    "set_task_enabled", "list_tasks", "set_task_gains", "set_task_disabled",
    "set_task_joint_activation", "set_solver_config", "reorder_tasks", "stop_task_priority",
)


def test_default_cirtesub_profile():
    robot = RobotProfile()

    assert robot.arms == {"left": "alpha_left", "right": "alpha_right"}
    assert robot.arm_frames() == {
        "alpha_left": "cirtesub/alpha_left/standard_jaws_tool",
        "alpha_right": "cirtesub/alpha_right/standard_jaws_tool",
    }
    assert robot.manager_namespace == "alpha/controller"
    assert robot.base_frame == "cirtesub/base_link"
    assert robot.controller_node == "/cirtesub/alpha/controller/task_priority_controller"
    assert robot.task_topic_prefix == "/cirtesub/alpha/controller/task_priority/tasks"
    assert robot.output_topic == "/cirtesub/alpha/controller/task_priority/output"
    assert robot.release_service == "/cirtesub/alpha/controller/task_priority/release_cartesian_trajectory"
    assert robot.manipulation("plan_joint_trajectory") == "/cirtesub/manipulation/plan_joint_trajectory"
    assert robot.marker_endpoint(False) == "/cirtesub/manipulation/planning_targets/cartesian"
    assert [robot.task_service(service) for service in SERVICES] == [
        f"/{service}" for service in SERVICES
    ]
    assert robot.canonical_arm("cirtesub/alpha_right") == "alpha_right"
    assert robot.joint_names("alpha_left") == ["axis_b", "axis_c", "axis_d", "axis_e"]
    assert robot.predefined_pose_names()["alpha_left"] == [
        "unfold", "grab_zip", "look_down", "extend", "fold", "home",
    ]


@pytest.mark.parametrize(("description_profile", "arms"), [
    ("", {"left": "bravo_left", "right": "bravo_right"}),
    ("single_bravo", {"left": "bravo"}),
])
def test_girona500_profiles(description_profile, arms):
    robot = RobotProfile("/girona500/", description_profile)
    manager = "/girona500/bravo/controller"
    task_namespace = f"{manager}/task_priority"

    assert robot.family == "bravo"
    assert robot.arms == arms
    assert robot.arm_frames() == {arm: f"girona500/{arm}/tool" for arm in arms.values()}
    assert robot.base_frame == "girona500/base_link"
    assert robot.controller_node == f"{manager}/task_priority_controller"
    assert robot.task_topic_prefix == f"{task_namespace}/tasks"
    assert robot.task("left_pose") == f"{task_namespace}/tasks/left_pose"
    assert robot.output_topic == f"{task_namespace}/output"
    assert robot.release_service == f"{task_namespace}/release_cartesian_trajectory"
    assert [robot.task_service(service) for service in SERVICES] == [
        f"{task_namespace}/{service}" for service in SERVICES
    ]
    assert robot.manipulation("plan_cartesian_trajectory") == "/girona500/manipulation/plan_cartesian_trajectory"
    assert robot.marker_namespace(True) == "/girona500/manipulation/bimanual_cartesian_goal_markers"
    assert robot.marker_endpoint(True) == "/girona500/manipulation/planning_targets/bimanual"
    assert robot.canonical_arm("left") == arms["left"]
    assert robot.canonical_arm(f"/girona500/{arms['left']}") == arms["left"]
    assert robot.predefined_pose_names() == {arm: ["home"] for arm in arms.values()}
    assert robot.joint_names(arms["left"]) == [f"joint{i}" for i in range(1, 7)]
