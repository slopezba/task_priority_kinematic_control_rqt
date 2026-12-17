"""Resolve the robot-specific defaults shared by RQT and the marker server."""

from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from sura_manipulation_launch import RobotSettings
import yaml


DEFAULT_ROBOT_NAMESPACE = "cirtesub"


class RobotProfile(RobotSettings):
    def __init__(self, robot_namespace=DEFAULT_ROBOT_NAMESPACE, description_profile=""):
        arguments = {
            "robot_namespace": robot_namespace,
            "description_profile": description_profile,
        }
        super().__init__(lambda name: arguments.get(name, ""))
        if self.namespace not in ("", DEFAULT_ROBOT_NAMESPACE) and not self.profile:
            raise ValueError(f"No bringup description found for {self.namespace}")

        description = self.profile.get("description", {})
        arms = description.get("arms")
        self.family = arms.get("family", "alpha") if isinstance(arms, dict) else "alpha"
        self.world_frame = "world" if self.description_package == "g1_bringup" else "world_ned"
        self.tool_link = "tool" if self.family == "bravo" else "standard_jaws_tool"
        self.base_frame = self.topic("base_link").lstrip("/")
        if self.description_package == "g1_bringup":
            self.family = "g1"
            self.tool_link = "grasping_frame"
            self.base_frame = self.world_frame
        # An empty manager namespace (G1) would otherwise yield "//task_priority".
        self.task_namespace = self.topic(f"{self.manager_namespace}/task_priority".lstrip("/"))
        self.task_topic_prefix = f"{self.task_namespace}/tasks"
        self.controller_node = f"{self.manager_topic}/task_priority_controller"
        self.output_topic = f"{self.task_namespace}/output"
        self.release_service = f"{self.task_namespace}/release_cartesian_trajectory"

        control = self.profile.get("ros2_control", {})
        self._controllers = {}
        if control.get("params"):
            package = control.get(
                "params_package", self.description_arguments["robot_description_package"])
            try:
                path = Path(get_package_share_directory(package)) / control["params"]
                self._controllers = self._read_yaml(path)
            except (PackageNotFoundError, FileNotFoundError):
                pass
        service_namespace = self._controller_parameters(self.controller_node).get(
            "services_namespace", "").strip("/")
        self.services_namespace = f"/{service_namespace}" if service_namespace else ""

    @staticmethod
    def _read_yaml(path):
        with open(path, encoding="utf-8") as stream:
            return yaml.safe_load(stream) or {}

    def _controller_parameters(self, name):
        return self._controllers.get(name, {}).get("ros__parameters", {})

    def task_service(self, name):
        return f"{self.services_namespace}/{name}"

    def manipulation(self, name):
        return self.topic(f"manipulation/{name}")

    def marker_namespace(self, bimanual):
        suffix = "bimanual_cartesian_goal_markers" if bimanual else "cartesian_goal_markers"
        return self.manipulation(suffix)

    def marker_endpoint(self, bimanual):
        mode = "bimanual" if bimanual else "cartesian"
        return self.manipulation(f"planning_targets/{mode}")

    def tool_frame(self, arm):
        if self.family == "g1":
            return f"{arm.removesuffix('_arm')}_{self.tool_link}"
        return self.topic(f"{arm}/{self.tool_link}").lstrip("/")

    def arm_frames(self):
        return {arm: self.tool_frame(arm) for arm in self.arm_names}

    def pose_offset_settings(self):
        """Use the Cartesian planner profile's offset topics and freshness limit."""
        try:
            config = self.planner_config(self.config_path("single_arm_cartesian_planner"))
        except FileNotFoundError:
            config = {}
        topics = {}
        for arm in self.arm_names:
            prefix = f"arms.{arm}"
            target = config.get(f"{prefix}.pose_target_topic", "")
            if target.endswith("/target"):
                task = target.removesuffix("/target")
                topics[arm] = (config.get(f"{prefix}.pose_offset_topic", f"{task}/offset"),
                               f"{task}/use_offset")
        return config.get("pose.offset_max_age", 0.5), topics

    def canonical_arm(self, arm):
        arm = arm.strip("/")
        prefix = f"{self.namespace}/" if self.namespace else ""
        arm = arm.removeprefix(prefix)
        return self.arms.get(arm, arm)

    def joint_names(self, arm):
        joints = self._controller_parameters(self.controller(arm)).get("joints")
        if joints:
            return [joint.rsplit("/", 1)[-1] for joint in joints]
        if self.family == "g1":
            side = self.canonical_arm(arm).removesuffix("_arm")
            return [f"{side}_{joint}_joint" for joint in (
                "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                "wrist_roll", "wrist_pitch", "wrist_yaw")]
        if self.family == "bravo":
            return [f"joint{i}" for i in range(1, 7)]
        return ["axis_b", "axis_c", "axis_d", "axis_e"]

    def predefined_pose_names(self):
        try:
            poses = self._read_yaml(self.config_path("predefined_poses")).get("predefined_poses", {})
        except FileNotFoundError:
            return {}
        return {arm: list(poses.get(arm, {})) for arm in self.arm_names}
