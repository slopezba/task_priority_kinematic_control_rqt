"""Cartesian UI behavior with isolated actions, metadata and TF endpoints."""
import math
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import PoseStamped, TransformStamped, Vector3
from python_qt_binding.QtWidgets import QApplication
from python_qt_binding.QtCore import Qt
from python_qt_binding.QtTest import QTest

from task_priority_kinematic_control_rqt import cartesian_tab as module
from task_priority_kinematic_control_rqt import bimanual_cartesian_tab as common
from test_bimanual_cartesian_tab import FakeHandle


def ui_goal():
    """Mock the new wire fields so UI tests do not require interface regeneration."""
    return SimpleNamespace(
        arm="", target_pose=PoseStamped(), position_tolerance=Vector3(), orientation_tolerance=Vector3(),
        tracking_tolerances=SimpleNamespace(tip_path=[], tip_goal=[], goal_time_tolerance=Duration()),
        cartesian_step=0.0, planning_time=0.0, velocity_scaling=0.0, acceleration_scaling=0.0,
        use_stpik=True, execute=False)


class CartesianTabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.node, self.client, self.buffer, self.service = (MagicMock() for _ in range(4))
        self.node.get_clock.return_value.now.return_value.to_msg.return_value = Time(sec=42)
        current_tf = TransformStamped()
        current_tf.header.stamp.sec = 40
        current_tf.transform.rotation.w = 1.0
        self.buffer.lookup_transform.return_value = current_tf
        self.client.server_is_ready.return_value = True
        self.acceptance, self.service_response = Future(), Future()
        self.client.send_goal_async.return_value = self.acceptance
        self.service.service_is_ready.return_value = True
        self.service.call_async.return_value = self.service_response
        self.node.create_client.return_value = self.service
        self.action_type = SimpleNamespace(Goal=ui_goal)
        for target, name, replacement in (
            (common, "Buffer", MagicMock(return_value=self.buffer)),
            (common, "TransformListener", MagicMock()),
            (common, "ActionClient", MagicMock(return_value=self.client)),
            (module.CartesianTab, "_action_type", self.action_type),
        ):
            patcher = patch.object(target, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch('task_priority_kinematic_control_rqt.planning_markers.target_interfaces',
                        side_effect=ImportError('isolated manual UI test'))
        patcher.start()
        self.addCleanup(patcher.stop)
        profile = module.RobotProfile()
        profile.arm_frames = lambda: {"arm_a": "tool_a", "arm_b": "tool_b"}
        self.tab = module.CartesianTab(self.node, profile)
        self.tab._markers.show.setChecked(False)

    @staticmethod
    def feedback(stage="waiting_for_execute"):
        return SimpleNamespace(feedback=SimpleNamespace(current_stage=stage, progress=0.8, message="ready",
                              tip_error=[0.01] * 6))

    def tearDown(self):
        self.tab.request_shutdown()
        self.tab.destroy_clients()
        self.tab.deleteLater()

    def test_diagnostics_support_selection_keyboard_copy_and_copy_all(self):
        self.tab.progress.setValue(80)
        self.tab.proposal_label.setText("Base XYZ [1, 2, 3]")
        self.tab.feedback_label.setText("waiting_for_execute: ready")
        self.tab.errors_label.setText("Tool [0, 0, 0]")
        self.tab.result_label.setText("result details")
        for label in (self.tab.proposal_label, self.tab.feedback_label,
                      self.tab.errors_label, self.tab.result_label):
            self.assertTrue(label.textInteractionFlags() & Qt.TextSelectableByMouse)
            self.assertTrue(label.textInteractionFlags() & Qt.TextSelectableByKeyboard)
        self.tab.show()
        self.tab.result_label.setFocus()
        self.tab.result_label.setSelection(0, len(self.tab.result_label.text()))
        QTest.keyClick(self.tab.result_label, Qt.Key_C, Qt.ControlModifier)
        self.assertEqual(QApplication.clipboard().text(), "result details")
        self.tab.copy_diagnostics_button.click()
        copied = QApplication.clipboard().text()
        for text in ("80%", "Base XYZ [1, 2, 3]", "waiting_for_execute: ready",
                     "Tool [0, 0, 0]", "result details"):
            self.assertIn(text, copied)
        self.tab.copy_progress_action.trigger()
        self.assertEqual(QApplication.clipboard().text(), "80%")

    def test_goal_uses_the_fields_and_the_world_frame(self):
        self.tab.xyz_edit.setText("0.4,-0.2,0.1")
        self.tab.quaternion_edit.setText("0,0,0,2")
        self.tab.velocity_scaling_spin.setValue(0.05)
        self.tab.acceleration_scaling_spin.setValue(0.2)
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.arm, "arm_a")
        self.assertEqual(goal.target_pose.header.frame_id, "world_ned")
        self.assertEqual(goal.target_pose.header.stamp.sec, 0)
        self.assertEqual(goal.target_pose.header.stamp.nanosec, 0)
        self.assertEqual(goal.target_pose.pose.position.x, 0.4)
        self.assertEqual(goal.target_pose.pose.orientation.w, 1.0)
        self.assertEqual(goal.velocity_scaling, 0.05)
        self.assertEqual(goal.acceleration_scaling, 0.2)
        self.assertFalse(goal.execute)
        self.assertTrue(goal.use_stpik)

    def test_pose_goal_exposes_stpik_toggle_and_freezes_it_while_pending(self):
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.velocity_scaling, 0.1)
        self.assertEqual(goal.acceleration_scaling, 0.5)
        self.assertTrue(self.tab.use_stpik_checkbox.isEnabled())
        self.assertTrue(self.tab._goal_from_fields().use_stpik)
        self.tab.use_stpik_checkbox.setChecked(False)
        self.tab.tip_path_spins[2].setValue(0.21)
        self.tab.tip_goal_spins[2].setValue(0.22)
        self.tab.send_button.click()
        goal = self.client.send_goal_async.call_args.args[0]
        self.assertFalse(goal.use_stpik)
        self.assertEqual(goal.tracking_tolerances.tip_path[2], 0.21)
        self.assertEqual(goal.tracking_tolerances.tip_goal[2], 0.22)
        self.acceptance.set_result(FakeHandle())
        self.tab._feedback(self.feedback(), self.tab._generation)
        self.assertFalse(self.tab.use_stpik_checkbox.isEnabled())

    def test_posture_preview_requires_stpik(self):
        self.assertFalse(self.tab._goal_from_fields().optimize_initial_posture)
        self.tab.use_stpik_checkbox.setChecked(False)
        self.tab.posture_checkbox.setChecked(True)
        goal = self.tab._goal_from_fields()
        self.assertTrue(goal.optimize_initial_posture)
        self.assertTrue(goal.use_stpik)
        self.assertFalse(goal.execute)
        self.assertFalse(self.tab.use_stpik_checkbox.isEnabled())

    def test_whole_trajectory_nominal_excludes_posture_and_requires_stpik(self):
        self.assertFalse(self.tab._goal_from_fields().optimize_trajectory_nominal)
        self.tab.use_stpik_checkbox.setChecked(False)
        self.tab.posture_checkbox.setChecked(True)
        self.tab.nominal_checkbox.setChecked(True)
        self.assertFalse(self.tab.posture_checkbox.isChecked())
        goal = self.tab._goal_from_fields()
        self.assertTrue(goal.optimize_trajectory_nominal)
        self.assertFalse(goal.optimize_initial_posture)
        self.assertTrue(goal.use_stpik)
        self.assertFalse(self.tab.use_stpik_checkbox.isEnabled())
        self.tab.posture_checkbox.setChecked(True)
        self.assertFalse(self.tab.nominal_checkbox.isChecked())
        goal = self.tab._goal_from_fields()
        self.assertTrue(goal.optimize_initial_posture)
        self.assertFalse(goal.optimize_trajectory_nominal)

    def test_predictive_planner_is_selected_per_goal(self):
        self.assertFalse(self.tab.predictive_checkbox.isEnabled())
        self.tab.nominal_checkbox.setChecked(True)
        self.assertTrue(self.tab.predictive_checkbox.isEnabled())
        self.assertFalse(self.tab._goal_from_fields().use_predictive_local_planner)
        self.tab.predictive_checkbox.setChecked(True)
        self.assertTrue(self.tab._goal_from_fields().use_predictive_local_planner)
        self.tab.posture_checkbox.setChecked(True)
        self.assertFalse(self.tab.predictive_checkbox.isChecked())
        self.assertFalse(self.tab._goal_from_fields().use_predictive_local_planner)

    def test_stalled_feedback_shows_group_and_simulated_tracking_error(self):
        self.tab.send_button.click()
        self.acceptance.set_result(FakeHandle())
        message = self.feedback("stpik_failed")
        message.feedback.message = "STPIK STALLED; stalled=position; orientation_stalled=false"
        message.feedback.tip_error = [0, 0, 0.00124, 0, 0, 0]
        self.tab._feedback(message, self.tab._generation)
        self.assertIn("stalled=position", self.tab.feedback_label.text())
        self.assertIn("orientation_stalled=false", self.tab.feedback_label.text())
        self.assertIn("0.00124", self.tab.errors_label.text())

    def test_pose_pending_execution_feedback_and_path_result(self):
        self.tab.send_button.click()
        handle = FakeHandle()
        self.acceptance.set_result(handle)
        self.tab._feedback(self.feedback(), self.tab._generation)
        self.assertTrue(self.tab.execute_button.isEnabled())
        self.assertTrue(all(not widget.isEnabled() for widget in self.tab._inputs))
        self.assertTrue(self.tab.errors_label.text().startswith("Tool XYZ/rotation:"))
        self.tab.execute_button.click()
        self.service_response.set_result(SimpleNamespace(success=True, message="executing"))
        result = SimpleNamespace(success=True, message="completed",
                                 joint_trajectory=SimpleNamespace(joint_names=[], points=[]),
                                 base_trajectory=SimpleNamespace(points=[]),
                                 desired_path=SimpleNamespace(poses=[PoseStamped(), PoseStamped()]))
        handle.result.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED, result=result))
        self.assertIn("tool poses: 2", self.tab.result_label.text())
        self.assertNotIn("0 joints", self.tab.result_label.text())
        self.assertTrue(self.tab.send_button.isEnabled())

    def test_tracking_tolerances_are_independent_of_planning(self):
        self.tab.tip_goal_spins[3].setValue(0.04)
        self.tab.goal_time_spin.setValue(1.25)
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.tracking_tolerances.tip_goal[3], 0.04)
        self.assertEqual(goal.tracking_tolerances.goal_time_tolerance.sec, 1)
        self.assertEqual(goal.tracking_tolerances.goal_time_tolerance.nanosec, 250000000)
        self.assertEqual(goal.orientation_tolerance.x, 0.2)

    def test_read_tf_uses_selected_tool_and_reference(self):
        tf = TransformStamped()
        tf.transform.translation.x = 0.42
        tf.transform.rotation.w = 2.0
        self.buffer.lookup_transform.return_value = tf
        self.tab.arm_combo.setCurrentText("arm_b")
        self.tab.read_pose_button.click()
        self.assertEqual(self.tab.tool_frame_edit.text(), "tool_b")
        self.assertEqual(self.buffer.lookup_transform.call_args.args[:2], ("world_ned", "tool_b"))
        self.assertEqual(self.tab.xyz_edit.text(), "0.42,0,0")
        self.assertEqual(self.tab.quaternion_edit.text(), "0,0,0,1")
        common.ActionClient.assert_not_called()

    def test_changing_frame_transforms_position_and_orientation(self):
        tf = TransformStamped()
        tf.transform.translation.x = 10.0
        tf.transform.rotation.z = math.sqrt(0.5)
        tf.transform.rotation.w = math.sqrt(0.5)
        self.buffer.lookup_transform.return_value = tf
        self.tab.xyz_edit.setText("1,2,3")
        self.tab.reference_frame_edit.setText("base_link")
        self.assertTrue(self.tab._change_reference_frame())
        self.assertEqual(self.buffer.lookup_transform.call_args.args[:2], ("base_link", "world_ned"))
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.target_pose.header.frame_id, "base_link")
        self.assertAlmostEqual(goal.target_pose.pose.position.x, 8.0)
        self.assertAlmostEqual(goal.target_pose.pose.position.y, 1.0)
        self.assertAlmostEqual(goal.target_pose.pose.position.z, 3.0)
        self.assertAlmostEqual(goal.target_pose.pose.orientation.z, math.sqrt(0.5))

    def test_unavailable_frame_restores_previous_target(self):
        self.buffer.lookup_transform.side_effect = module.TransformException("missing frame")
        self.tab.xyz_edit.setText("1,2,3")
        self.tab.reference_frame_edit.setText("missing")
        self.assertFalse(self.tab._change_reference_frame())
        self.assertEqual(self.tab.reference_frame_edit.text(), "world_ned")
        self.assertEqual(self.tab.xyz_edit.text(), "1,2,3")
        self.assertIn("missing frame", self.tab.result_label.text())

    def test_goal_waits_for_manual_execute_and_locks_all_controls(self):
        self.tab.arm_combo.setCurrentText("arm_b")
        self.tab.send_button.click()
        common.ActionClient.assert_called_once_with(self.node, self.action_type, "/cirtesub/manipulation/plan_cartesian_trajectory")
        goal = self.client.send_goal_async.call_args.args[0]
        self.assertEqual(goal.arm, "arm_b")
        self.acceptance.set_result(FakeHandle())
        self.tab._feedback(self.feedback(), self.tab._generation)
        self.assertTrue(all(not widget.isEnabled() for widget in self.tab._inputs))
        self.assertTrue(self.tab.execute_button.isEnabled())
        self.assertIn("0.01", self.tab.errors_label.text())
        self.assertFalse(any(call.args[1].endswith("execute_pending_trajectory")
                             for call in self.node.create_client.call_args_list))
        self.tab.execute_button.click()
        self.assertEqual(self.node.create_client.call_args.args[1], module.DEFAULT_SERVER + "/execute_pending_trajectory")

    def test_strict_zero_constraints(self):
        for spin in self.tab.position_tolerances + self.tab.orientation_tolerances:
            spin.setValue(0.0)
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.position_tolerance.x, 0.0)
        self.assertEqual(goal.orientation_tolerance.z, 0.0)

    def test_invalid_pose_never_dispatches(self):
        self.tab.xyz_edit.setText("nan,0,0")
        self.tab.send_button.click()
        common.ActionClient.assert_not_called()
        self.assertIn("Error:", self.tab.result_label.text())

    def test_cancel_before_acceptance_cancels_single_goal(self):
        self.tab.send_button.click()
        self.tab.cancel_button.click()
        handle = FakeHandle()
        self.acceptance.set_result(handle)
        self.assertEqual(handle.cancel_calls, 1)

if __name__ == "__main__":
    unittest.main()
