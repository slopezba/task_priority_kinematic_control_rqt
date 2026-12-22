"""Single-arm Cartesian goals with per-goal tool tracking controls."""
import math

from python_qt_binding.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)
from rclpy.time import Time
from sura_manipulation_actions.action import PlanCartesianTrajectory

from .bimanual_cartesian_tab import (
    BimanualCartesianTab, numeric_vector, TransformException,
)
from .planning_markers import PlanningMarkerEditor, pose_components, pose_from_components, transform_pose

from .robot_profile import RobotProfile

DEFAULT_SERVER = "/plan_cartesian_trajectory_lifecycle_action_server"
AXES = ("X", "Y", "Z", "Roll", "Pitch", "Yaw")


def transformed_pose(position, quaternion, transform):
    """Express a pose in the target frame of a TF transform."""
    return pose_components(transform_pose(pose_from_components(position, quaternion), transform))


class CartesianTab(BimanualCartesianTab):
    _action_type = PlanCartesianTrajectory

    def __init__(self, node, profile=None):
        QWidget.__init__(self)
        self._initialize_client(node)
        profile = profile or RobotProfile()
        layout = QVBoxLayout(self)
        self.form_scroll = QScrollArea()
        self.form_scroll.setWidgetResizable(True)
        self.form_scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        content = QWidget()
        form = QFormLayout(content)
        self.form_scroll.setWidget(content)
        layout.addWidget(self.form_scroll, 1)
        note = QLabel("Absolute tool target in any TF frame. Changing the reference frame preserves "
                      "the physical target. The tool targets are streamed to the configured task "
                      "hierarchy. Controller activation is manual.")
        note.setWordWrap(True)
        form.addRow(note)
        self.action_edit = QLineEdit(profile.manipulation("plan_cartesian_trajectory"))
        self.execute_service_edit = QLineEdit(DEFAULT_SERVER + "/execute_pending_trajectory")
        for edit in (self.action_edit, self.execute_service_edit):
            edit.setCursorPosition(0)
            edit.setToolTip(edit.text())
            edit.textChanged.connect(edit.setToolTip)
        self._arm_frames = profile.arm_frames()
        self.arm_combo = QComboBox()
        self.arm_combo.setEditable(True)
        self.arm_combo.addItems(list(self._arm_frames))
        self.tool_frame_edit = QLineEdit(self._arm_frames.get(self.arm_combo.currentText(), ""))
        self.arm_combo.currentTextChanged.connect(self._arm_changed)
        self.reference_frame_edit = QLineEdit(profile.world_frame)
        self._target_frame = profile.world_frame
        self.reference_frame_edit.setToolTip("Any TF frame; changing it transforms the current target")
        self.reference_frame_edit.editingFinished.connect(self._change_reference_frame)
        self.tool_frame_edit.setToolTip("Used for TF reading; must match the configured arm tip")
        self.xyz_edit = QLineEdit("0.0,0.0,0.0")
        self.xyz_edit.setToolTip("Absolute X,Y,Z in metres in the selected target frame")
        self.quaternion_edit = QLineEdit("0.0,0.0,0.0,1.0")
        self.quaternion_edit.setToolTip("Absolute tool orientation in target frame; quaternion XYZW")
        self.position_tolerances, position_row = self._vector_row(0.02, 100.0)
        self.orientation_tolerances, orientation_row = self._vector_row(0.2, math.pi)
        self.step_spin = self._spin(0.02, 1.0, 0.001)
        self.planning_time_spin = self._spin(10.0, 3600.0, 1.0)
        self.planning_time_spin.setDecimals(2)
        self.velocity_scaling_spin = self._spin(0.1, 1.0, 0.01)
        self.acceleration_scaling_spin = self._spin(0.5, 1.0, 0.01)
        for spin in (self.velocity_scaling_spin, self.acceleration_scaling_spin):
            spin.setDecimals(3)
            spin.setSpecialValueText("Server default")
            spin.setToolTip("Factor on the Cartesian limits: 0.1 = 10%; zero uses server default.")
        self.execute_checkbox = QCheckBox("Execute after planning")
        self.posture_checkbox = QCheckBox("Optimize initial posture (OSQP)")
        self.posture_checkbox.setToolTip(
            "Evaluate the full path for each starting configuration. Execute Pending applies the proposal.")
        self.posture_checkbox.toggled.connect(self._posture_changed)
        self.nominal_checkbox = QCheckBox("Optimize whole trajectory (robot_nominal)")
        self.nominal_checkbox.setToolTip(
            "Also plan a whole-body nominal (base pose and both arms) over the timed path, "
            "honouring the Task Priority hierarchy captured at planning time, and stream it to "
            "the low-priority robot_nominal task while executing. It optimizes the initial "
            "posture itself, so it excludes 'Optimize initial posture'. Requires STPIK.")
        self.nominal_checkbox.toggled.connect(self._nominal_changed)
        self.predictive_checkbox = QCheckBox("Use Predictive Local Planner")
        self.predictive_checkbox.setToolTip(
            "Use predictive recovery for this goal. Requires whole-trajectory optimization.")
        self.use_stpik_checkbox = QCheckBox("Use STPIK")
        self.use_stpik_checkbox.setChecked(True)
        self.use_stpik_checkbox.setToolTip(
            "Simulate Task Priority before sending references. "
            "Uses this goal's Tool Path/Goal Tracking Tolerances. "
            "Unchecked skips offline validation; execution still monitors tracking.")
        for label, widget in (
            ("Action", self.action_edit), ("Execute Pending Service", self.execute_service_edit),
            ("Arm", self.arm_combo),
            ("Reference Frame", self.reference_frame_edit), ("Tool Frame (TF)", self.tool_frame_edit),
            ("Target XYZ [m]", self.xyz_edit), ("Target Quaternion XYZW", self.quaternion_edit),
            ("Planning Position Tolerances [m]", position_row),
            ("Planning Orientation Tolerances [rad]", orientation_row),
            ("Cartesian Step [m]", self.step_spin), ("Planning Time [s]", self.planning_time_spin),
            ("Velocity Scaling [0..1]", self.velocity_scaling_spin),
            ("Acceleration Scaling [0..1]", self.acceleration_scaling_spin),
        ):
            form.addRow(label, widget)
        self.tip_path_spins, tip_path_row = self._six_axis_row([0.02] * 3 + [0.3] * 3)
        self.tip_goal_spins, tip_goal_row = self._six_axis_row([0.02] * 3 + [0.3] * 3)
        form.addRow("Tool Path Tracking Tolerance [m, rad]", tip_path_row)
        form.addRow("Tool Goal Tracking Tolerance [m, rad]", tip_goal_row)
        self.goal_time_spin = self._spin(0.5, 3600.0, 0.1)
        form.addRow("Goal Time Tolerance [s]", self.goal_time_spin)
        form.addRow(self.posture_checkbox)
        form.addRow(self.nominal_checkbox)
        form.addRow(self.predictive_checkbox)
        form.addRow(self.use_stpik_checkbox)
        form.addRow(self.execute_checkbox)
        self.read_pose_button = QPushButton("Read Current Pose (TF)")
        self.send_button = QPushButton("Send Goal")
        self.execute_button = QPushButton("Execute Pending")
        self.cancel_button = QPushButton("Cancel Goal")
        buttons = QHBoxLayout()
        for button, callback in ((self.read_pose_button, self._read_pose),
                                 (self.send_button, self._send_goal),
                                 (self.execute_button, self._execute_pending),
                                 (self.cancel_button, self._cancel_goal)):
            button.clicked.connect(callback)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        footer = QFormLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.feedback_label = QLabel("Read the tool pose before sending a goal")
        self.result_label, self.errors_label = QLabel(""), QLabel("")
        for label in (self.feedback_label, self.result_label, self.errors_label):
            label.setWordWrap(True)
        self.proposal_label = QLabel("")
        self.proposal_label.setWordWrap(True)
        footer.addRow("Proposed posture", self.proposal_label)
        footer.addRow("Progress", self.progress)
        footer.addRow("Feedback", self.feedback_label)
        footer.addRow("Tracking Errors", self.errors_label)
        footer.addRow("Result", self.result_label)
        self._configure_diagnostic_copy(footer)
        layout.addLayout(footer)
        self._inputs = [self.action_edit, self.execute_service_edit,
                        self.arm_combo, self.reference_frame_edit, self.tool_frame_edit,
                        self.xyz_edit, self.quaternion_edit, self.step_spin, self.planning_time_spin,
                        self.velocity_scaling_spin, self.acceleration_scaling_spin,
                        self.execute_checkbox, self.use_stpik_checkbox, self.posture_checkbox, self.nominal_checkbox,
                        self.predictive_checkbox,
                        self.read_pose_button, self.goal_time_spin,
                        *self.position_tolerances, *self.orientation_tolerances,
                        *self.tip_path_spins, *self.tip_goal_spins]
        self._markers = PlanningMarkerEditor(self, form, profile=profile)
        self._update_controls()

    def _six_axis_row(self, values):
        row, spins = QHBoxLayout(), []
        for axis, value in zip(AXES, values):
            row.addWidget(QLabel(axis))
            spin = self._spin(value, 1e6, 0.001)
            spins.append(spin)
            row.addWidget(spin)
        return spins, row

    def _arm_changed(self, arm):
        self.tool_frame_edit.setText(self._arm_frames.get(arm.strip(), ""))
        self._update_controls()

    def _change_reference_frame(self):
        frame = self.reference_frame_edit.text().strip()
        if frame == self._target_frame:
            return True
        try:
            if not frame:
                raise ValueError("Reference frame must not be empty")
            xyz = numeric_vector(self.xyz_edit.text(), 3, "Target XYZ")
            quaternion = numeric_vector(self.quaternion_edit.text(), 4, "Quaternion XYZW")
            tf = self._tf_buffer.lookup_transform(frame, self._target_frame, Time()).transform
            xyz, quaternion = transformed_pose(xyz, quaternion, tf)
            self.xyz_edit.setText(",".join(f"{value:.12g}" for value in xyz))
            self.quaternion_edit.setText(",".join(f"{value:.12g}" for value in quaternion))
            self._target_frame = frame
            self._markers.commit_fields()
            return True
        except (TransformException, ValueError) as error:
            self.reference_frame_edit.setText(self._target_frame)
            self._error(f"Reference frame change rejected: {error}")
            return False

    def _read_pose(self):
        if self._markers.read_pose():
            return
        if not self._change_reference_frame():
            return
        reference, tool = self._target_frame, self.tool_frame_edit.text().strip()
        if not tool or reference == tool:
            self._error("Enter distinct reference and tool frames")
            return
        try:
            pose = self._tf_buffer.lookup_transform(reference, tool, Time()).transform
            position = [getattr(pose.translation, axis) for axis in ("x", "y", "z")]
            quaternion = [getattr(pose.rotation, axis) for axis in ("x", "y", "z", "w")]
            norm = math.hypot(*quaternion)
            if not all(math.isfinite(value) for value in position) or not math.isfinite(norm) or norm < 1e-12:
                raise ValueError("TF must contain finite coordinates and a nonzero quaternion")
            quaternion = [value / norm for value in quaternion]
        except (TransformException, ValueError) as error:
            self._error(f"Tool TF is unavailable: {error}")
            return
        self.xyz_edit.setText(",".join(f"{value:.12g}" for value in position))
        self.quaternion_edit.setText(",".join(f"{value:.12g}" for value in quaternion))
        self._markers.set_poses([pose_from_components(position, quaternion)], reference)
        self.result_label.setText(f"Current tool pose read in {reference}; edit XYZ to set the target")

    def _posture_changed(self, checked):
        if checked:
            self.nominal_checkbox.setChecked(False)
            self.use_stpik_checkbox.setChecked(True)
        self._update_controls()

    def _nominal_changed(self, checked):
        if checked:
            self.posture_checkbox.setChecked(False)
            self.use_stpik_checkbox.setChecked(True)
        else:
            self.predictive_checkbox.setChecked(False)
        self._update_controls()

    def _goal_from_fields(self):
        arm = self.arm_combo.currentText().strip()
        if not arm:
            raise ValueError("Enter the arm name before sending a goal")
        if not self._change_reference_frame():
            raise ValueError("Target frame could not be transformed; the previous frame was restored")
        xyz = numeric_vector(self.xyz_edit.text(), 3, "Target XYZ")
        quaternion = numeric_vector(self.quaternion_edit.text(), 4, "Quaternion XYZW")
        norm = math.hypot(*quaternion)
        if norm < 1e-12 or not math.isfinite(norm):
            raise ValueError("Quaternion must have a finite, nonzero norm")
        goal = self._action_type.Goal()
        goal.arm = arm
        goal.target_pose.header.frame_id = self._target_frame
        goal.target_pose.header.stamp = Time().to_msg()
        for axis, value in zip(("x", "y", "z"), xyz):
            setattr(goal.target_pose.pose.position, axis, value)
        for axis, value in zip(("x", "y", "z", "w"), quaternion):
            setattr(goal.target_pose.pose.orientation, axis, value / norm)
        for vector, spins in ((goal.position_tolerance, self.position_tolerances),
                              (goal.orientation_tolerance, self.orientation_tolerances)):
            for axis, spin in zip(("x", "y", "z"), spins):
                setattr(vector, axis, spin.value())
        tracking = goal.tracking_tolerances
        tracking.tip_path = [spin.value() for spin in self.tip_path_spins]
        tracking.tip_goal = [spin.value() for spin in self.tip_goal_spins]
        duration_ns = round(self.goal_time_spin.value() * 1e9)
        tracking.goal_time_tolerance.sec = duration_ns // 1000000000
        tracking.goal_time_tolerance.nanosec = duration_ns % 1000000000
        goal.cartesian_step, goal.planning_time = self.step_spin.value(), self.planning_time_spin.value()
        goal.velocity_scaling = self.velocity_scaling_spin.value()
        goal.acceleration_scaling = self.acceleration_scaling_spin.value()
        goal.execute = self.execute_checkbox.isChecked()
        self.proposal_label.clear()
        goal.optimize_trajectory_nominal = self.nominal_checkbox.isChecked()
        goal.optimize_initial_posture = (self.posture_checkbox.isChecked()
                                         and not goal.optimize_trajectory_nominal)
        goal.use_predictive_local_planner = (goal.optimize_trajectory_nominal
                                             and self.predictive_checkbox.isChecked())
        goal.use_stpik = self.use_stpik_checkbox.isChecked()
        return goal

    def _update_controls(self):
        super()._update_controls()
        if self._closed:
            return
        editable = not self._busy and self._execute_future is None
        self.predictive_checkbox.setEnabled(editable and self.nominal_checkbox.isChecked())
        optimizing = self.posture_checkbox.isChecked() or self.nominal_checkbox.isChecked()
        self.use_stpik_checkbox.setEnabled(editable and not optimizing)
        self.send_button.setEnabled(editable and bool(self.arm_combo.currentText().strip()))
        self._markers.set_editable(editable)

    def _feedback(self, message, generation):
        super()._feedback(message, generation)
        if self._closed or generation != self._generation or not self._busy:
            return
        feedback = message.feedback
        def values(items):
            return ", ".join(f"{float(value):.4g}" for value in items)
        proposal = getattr(feedback, "proposal", None)
        if proposal and proposal.preparation_id:
            config = proposal.configuration
            p, q = config.base.pose.position, config.base.pose.orientation
            joints = ", ".join(f"{name}={angle:.3f}" for name, angle in zip(config.joint_names, config.positions))
            if not proposal.baseline_feasible:
                baseline = "infeasible"
            elif math.isnan(proposal.baseline_cost):
                baseline = "n/a"
            else:
                baseline = f"{proposal.baseline_cost:.4g}"
            self.proposal_label.setText(
                f"Base ({config.base.header.frame_id}) XYZ [m] [{values((p.x, p.y, p.z))}], "
                f"XYZW [{values((q.x, q.y, q.z, q.w))}] | Joints [rad] {joints}\n"
                f"Cost {baseline} → {proposal.cost:.4g} | Peak tilt {math.degrees(proposal.peak_tilt):.2f}° | "
                f"Joint margin {proposal.minimum_joint_margin:.3f} rad | Clearance {proposal.minimum_clearance:.3f} m")
        self.errors_label.setText(f"Tool XYZ/rotation: [{values(feedback.tip_error)}]")

    def _result(self, future, generation):
        super()._result(future, generation)
        if self._closed or generation != self._generation:
            return
        try:
            result = future.result().result
            self.result_label.setText(self.result_label.text().split(" | ", 1)[0] +
                                      f" | tool poses: {len(result.desired_path.poses)}")
        except Exception:
            pass  # The common result handler already reports transport errors.
