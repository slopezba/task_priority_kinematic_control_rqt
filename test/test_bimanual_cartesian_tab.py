"""Exercise Qt and ROS messages with fake action/services; never dispatch to a robot."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from concurrent.futures import Future
import math
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from python_qt_binding.QtWidgets import QApplication
from python_qt_binding.QtCore import QObject
from std_srvs.srv import Trigger
from sura_manipulation_actions.action import PlanBimanualCartesianTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

from task_priority_kinematic_control_rqt import bimanual_cartesian_tab as module


class FakeHandle:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.result = Future()
        self.cancellation = Future()
        self.cancel_calls = 0

    def get_result_async(self):
        return self.result

    def cancel_goal_async(self):
        self.cancel_calls += 1
        return self.cancellation


class CartesianTabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.node = MagicMock()
        self.node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
        self.client = MagicMock()
        self.client.server_is_ready.return_value = True
        self.client.wait_for_server.return_value = False
        self.acceptance = Future()
        self.client.send_goal_async.return_value = self.acceptance
        self.service = MagicMock()
        self.service.service_is_ready.return_value = True
        self.service.wait_for_service.return_value = False
        self.service_reply = Future()
        self.service.call_async.return_value = self.service_reply
        self.node.create_client.return_value = self.service
        self.buffer = MagicMock()
        for name, replacement in (
            ("Buffer", MagicMock(return_value=self.buffer)),
            ("TransformListener", MagicMock()),
            ("ActionClient", MagicMock(return_value=self.client)),
        ):
            patcher = patch.object(module, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch('task_priority_kinematic_control_rqt.planning_markers.target_interfaces',
                        side_effect=ImportError('isolated manual UI test'))
        patcher.start()
        self.addCleanup(patcher.stop)
        profile = module.RobotProfile()
        profile.arm_frames = lambda: {"arm_a": "tool_a", "arm_b": "tool_b"}
        profile.base_frame = "robot_base"
        self.tab = module.BimanualCartesianTab(self.node, profile)
        self.tab._markers.show.setChecked(False)

    def tearDown(self):
        self.tab.request_shutdown()
        self.tab.destroy_clients()
        self.tab.deleteLater()

    def send_and_accept(self):
        self.tab.send_button.click()
        handle = FakeHandle()
        self.acceptance.set_result(handle)
        return handle

    def feedback(self, stage="waiting_for_execute", generation=None):
        feedback = PlanBimanualCartesianTrajectory.Feedback()
        feedback.current_stage = stage
        feedback.message = "plan ready"
        feedback.progress = 0.8
        self.tab._feedback(SimpleNamespace(feedback=feedback),
                           self.tab._generation if generation is None else generation)

    @staticmethod
    def complete(handle, success=True, status=GoalStatus.STATUS_SUCCEEDED):
        result = PlanBimanualCartesianTrajectory.Result()
        result.success = success
        result.message = "completed" if success else "canceled by operator"
        result.joint_trajectory.joint_names = ["joint_a", "joint_b", "joint_c"]
        point = JointTrajectoryPoint()
        point.time_from_start.sec = 2
        result.joint_trajectory.points = [point]
        handle.result.set_result(SimpleNamespace(status=status, result=result))

    def test_initial_posture_feedback_keeps_the_proposal_visible(self):
        self.tab._busy = True
        generation = self.tab._generation
        summary = "Measured cost 10, proposed cost 1, minimum clearance 0.05"
        self.tab._feedback(SimpleNamespace(feedback=SimpleNamespace(
            current_stage="initial_posture_proposed", progress=0.75, message=summary)), generation)
        self.tab._feedback(SimpleNamespace(feedback=SimpleNamespace(
            current_stage="waiting_for_execute", progress=0.8, message="Proposal published")), generation)
        self.assertEqual(self.tab.proposal_label.text(), summary)

    def test_goal_preserves_zero_constraints_and_sends_the_facing_target(self):
        self.tab.left_axis_combo.setCurrentText("-z")
        self.tab.right_axis_combo.setCurrentText("+y")
        self.tab.distance_spin.setValue(0.42)
        for spin in (self.tab.pointing_tolerance_spin, self.tab.roll_tolerance_spin,
                     self.tab.distance_tolerance_spin):
            spin.setValue(0.0)
        goal = self.tab._goal_from_fields()
        self.assertEqual((goal.left_pointing_axis.z, goal.right_pointing_axis.y), (-1.0, 1.0))
        self.assertAlmostEqual(goal.roll_angle, math.pi)
        self.tab.roll_edit.setText("")
        self.assertTrue(math.isnan(self.tab._goal_from_fields().roll_angle))
        self.assertEqual(goal.distance, 0.42)
        self.assertEqual((goal.pointing_tolerance, goal.roll_tolerance, goal.distance_tolerance),
                         (0.0, 0.0, 0.0))
        self.assertEqual(goal.cartesian_step, 0.01)
        self.assertEqual(goal.planning_time, 30.0)
        self.assertEqual(goal.velocity_scaling, 0.1)
        self.assertEqual(goal.acceleration_scaling, 0.05)
        self.assertEqual(goal.facing_orientation_fraction, 0.4)
        self.assertEqual(goal.execution_backend, "facing")
        self.assertFalse(goal.execute)
        self.tab.roll_edit.setText("0.5")
        self.assertEqual(self.tab._goal_from_fields().roll_angle, 0.5)

    def test_speed_factors_are_sent_and_locked_with_pending_plan(self):
        self.tab.velocity_scaling_spin.setValue(0.05)
        self.tab.acceleration_scaling_spin.setValue(0.2)
        handle = self.send_and_accept()
        sent = self.client.send_goal_async.call_args.args[0]
        self.assertEqual(sent.velocity_scaling, 0.05)
        self.assertEqual(sent.acceleration_scaling, 0.2)
        self.feedback()
        self.assertFalse(self.tab.velocity_scaling_spin.isEnabled())
        self.assertFalse(self.tab.acceleration_scaling_spin.isEnabled())
        self.complete(handle)
        self.assertTrue(self.tab.velocity_scaling_spin.isEnabled())
        self.assertTrue(self.tab.acceleration_scaling_spin.isEnabled())

    def test_each_speed_factor_can_independently_use_server_default(self):
        self.assertEqual(self.tab.velocity_scaling_spin.minimum(), 0.0)
        self.assertEqual(self.tab.velocity_scaling_spin.maximum(), 1.0)
        self.assertEqual(self.tab.acceleration_scaling_spin.maximum(), 1.0)
        self.tab.velocity_scaling_spin.setValue(0.0)
        self.assertEqual(self.tab.velocity_scaling_spin.text(), "Server default")
        self.tab.acceleration_scaling_spin.setValue(0.0)
        self.tab.velocity_scaling_spin.setValue(1.0)
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.velocity_scaling, 1.0)
        self.assertEqual(goal.acceleration_scaling, 0.0)
        self.tab.velocity_scaling_spin.setValue(0.0)
        self.tab.acceleration_scaling_spin.setValue(0.05)
        goal = self.tab._goal_from_fields()
        self.assertEqual(goal.velocity_scaling, 0.0)
        self.assertEqual(goal.acceleration_scaling, 0.05)

    def test_custom_action_endpoint_and_facing_backend_are_used(self):
        self.tab.action_edit.setText("/other_robot/cartesian_plan")
        self.tab.execute_checkbox.setChecked(True)
        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData("facing"))
        self.tab.send_button.click()
        module.ActionClient.assert_called_once_with(
            self.node, PlanBimanualCartesianTrajectory, "/other_robot/cartesian_plan")
        goal = self.client.send_goal_async.call_args.args[0]
        self.assertEqual(goal.execution_backend, "facing")
        self.assertTrue(goal.execute)
        self.node.create_client.assert_not_called()

    def test_whole_trajectory_optimization_requires_the_facing_backend(self):
        self.tab.optimize_checkbox.setChecked(True)
        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData("controller"))
        with self.assertRaises(ValueError):
            self.tab._goal_from_fields()
        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData("facing"))
        self.assertTrue(self.tab._goal_from_fields().optimize_trajectory_nominal)

    def test_whole_trajectory_optimization_forces_and_locks_stpik(self):
        self.tab.stpik_checkbox.setChecked(False)
        self.tab.optimize_checkbox.setChecked(True)
        self.assertFalse(self.tab.stpik_checkbox.isEnabled())
        self.assertTrue(self.tab._goal_from_fields().use_stpik)
        self.tab.optimize_checkbox.setChecked(False)
        self.assertTrue(self.tab.stpik_checkbox.isEnabled())

    def test_predictive_planner_is_sent_with_stpik_and_locked_during_planning(self):
        self.assertFalse(self.tab.predictive_checkbox.isChecked())
        self.assertFalse(self.tab.predictive_checkbox.isEnabled())
        self.assertFalse(self.tab._goal_from_fields().use_predictive_local_planner)
        self.tab.optimize_checkbox.click()
        self.assertTrue(self.tab.predictive_checkbox.isEnabled())
        self.assertFalse(self.tab._goal_from_fields().use_predictive_local_planner)
        self.tab.predictive_checkbox.click()
        self.tab.stpik_checkbox.setChecked(False)

        handle = self.send_and_accept()
        goal = self.client.send_goal_async.call_args.args[0]
        self.assertTrue(goal.use_predictive_local_planner)
        self.assertTrue(goal.use_stpik)
        self.assertFalse(self.tab.predictive_checkbox.isEnabled())
        self.complete(handle)
        self.assertTrue(self.tab.predictive_checkbox.isEnabled())
        self.assertTrue(self.tab.predictive_checkbox.isChecked())

    def test_predictive_planner_is_cleared_when_optimization_is_turned_off(self):
        self.tab.optimize_checkbox.click()
        self.tab.predictive_checkbox.click()
        self.tab.optimize_checkbox.click()
        self.assertFalse(self.tab.predictive_checkbox.isEnabled())
        self.assertFalse(self.tab.predictive_checkbox.isChecked())
        self.assertFalse(self.tab._goal_from_fields().use_predictive_local_planner)

    def test_predictive_planner_accepts_server_default_and_is_cleared_by_other_backends(self):
        self.tab.optimize_checkbox.click()
        self.tab.predictive_checkbox.click()
        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData(""))
        self.assertTrue(self.tab.predictive_checkbox.isEnabled())
        self.assertTrue(self.tab._goal_from_fields().use_predictive_local_planner)
        for backend in ("controller", "task"):
            with self.subTest(backend=backend):
                self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData(backend))
                self.assertFalse(self.tab.predictive_checkbox.isEnabled())
                self.assertFalse(self.tab.predictive_checkbox.isChecked())
                self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData("facing"))
                self.assertTrue(self.tab.predictive_checkbox.isEnabled())
                self.assertFalse(self.tab._goal_from_fields().use_predictive_local_planner)
                self.tab.predictive_checkbox.click()

    def test_initial_posture_requires_facing_and_forces_stpik(self):
        self.assertFalse(self.tab._goal_from_fields().optimize_initial_posture)
        self.tab.stpik_checkbox.setChecked(False)
        self.tab.posture_checkbox.click()
        goal = self.tab._goal_from_fields()
        self.assertTrue(goal.optimize_initial_posture)
        self.assertTrue(goal.use_stpik)
        self.assertFalse(self.tab.stpik_checkbox.isEnabled())

        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData("task"))
        self.assertFalse(self.tab.posture_checkbox.isEnabled())
        self.assertFalse(self.tab._goal_from_fields().optimize_initial_posture)
        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData(""))
        self.assertFalse(self.tab.posture_checkbox.isEnabled())
        self.tab.backend_combo.setCurrentIndex(self.tab.backend_combo.findData("facing"))
        self.assertTrue(self.tab.posture_checkbox.isEnabled())
        self.assertTrue(self.tab.stpik_checkbox.isEnabled())

    def test_initial_posture_and_whole_trajectory_are_exclusive(self):
        self.tab.optimize_checkbox.click()
        self.tab.posture_checkbox.click()
        goal = self.tab._goal_from_fields()
        self.assertTrue(goal.optimize_initial_posture)
        self.assertFalse(goal.optimize_trajectory_nominal)
        self.tab.optimize_checkbox.click()
        goal = self.tab._goal_from_fields()
        self.assertFalse(goal.optimize_initial_posture)
        self.assertTrue(goal.optimize_trajectory_nominal)
        self.assertTrue(goal.use_stpik)
        self.assertFalse(self.tab.stpik_checkbox.isEnabled())

    def test_default_pointing_axes(self):
        goal = self.tab._goal_from_fields()
        self.assertEqual((goal.left_pointing_axis.z, goal.right_pointing_axis.z), (-1.0, 1.0))

    def test_orientation_fraction_can_be_edited_or_left_to_the_server(self):
        spin = self.tab.orientation_fraction_spin
        self.assertEqual(spin.value(), 0.4)
        spin.setValue(spin.minimum())
        self.assertEqual(spin.text(), "Server default")
        self.assertEqual(self.tab._goal_from_fields().facing_orientation_fraction, -1.0)
        for value in (0.0, 0.7):
            spin.setValue(value)
            self.assertAlmostEqual(self.tab._goal_from_fields().facing_orientation_fraction, value)
        spin.setValue(1.0)
        self.assertEqual(spin.value(), 0.99)
        handle = self.send_and_accept()
        self.assertFalse(spin.isEnabled())
        self.complete(handle)
        self.assertTrue(spin.isEnabled())

    def test_orientation_phase_distance_default_and_current_entry(self):
        spin = self.tab.phase_distance_spin
        self.assertAlmostEqual(self.tab._goal_from_fields().orientation_phase_distance, 0.25)
        spin.setValue(spin.minimum())
        self.assertEqual(spin.text(), "Current distance")
        self.assertEqual(self.tab._goal_from_fields().orientation_phase_distance, -1.0)
        spin.setValue(0.2)
        self.assertAlmostEqual(self.tab._goal_from_fields().orientation_phase_distance, 0.2)
        spin.setValue(0.0)
        with self.assertRaises(ValueError):
            self.tab._goal_from_fields()

    def test_tolerance_ramp_default_and_bounds(self):
        spin = self.tab.tolerance_ramp_spin
        self.assertEqual(self.tab._goal_from_fields().tolerance_ramp, 0.5)
        spin.setValue(0.0)
        self.assertEqual(self.tab._goal_from_fields().tolerance_ramp, 0.0)
        spin.setValue(3.0)
        self.assertEqual(spin.value(), 1.0)

    def test_invalid_input_never_creates_action_client(self):
        for text in ("inf", "not a number"):
            self.tab.roll_edit.setText(text)
            self.tab.send_button.click()
            self.assertIn("Error:", self.tab.result_label.text())
        self.tab.roll_edit.setText("")
        self.tab.distance_spin.setValue(0.0)
        self.tab.send_button.click()
        self.assertIn("Error:", self.tab.result_label.text())
        module.ActionClient.assert_not_called()
        self.assertTrue(self.tab.send_button.isEnabled())

    def test_current_facing_reads_distance_and_roll_at_the_same_time(self):
        left = TransformStamped()
        left.header.stamp.sec = 42
        left.transform.translation.x = 0.2
        left.transform.rotation.w = 1.0
        right = TransformStamped()
        right.transform.translation.x = 0.62
        # Half turn about z: its +x points back at the left tool.
        right.transform.rotation.z = 1.0
        right.transform.rotation.w = 0.0
        self.tab.left_axis_combo.setCurrentText("+x")
        self.tab.right_axis_combo.setCurrentText("+x")
        self.buffer.lookup_transform.side_effect = [left, right]
        self.tab.read_pose_button.click()
        calls = self.buffer.lookup_transform.call_args_list
        self.assertEqual(calls[0].args[:2], ("robot_base", "tool_a"))
        self.assertEqual(calls[1].args[:2], ("robot_base", "tool_b"))
        self.assertEqual(calls[1].args[2].nanoseconds, 42_000_000_000)
        self.assertAlmostEqual(self.tab.distance_spin.value(), 0.42)
        # Reference axes are +y on both tools, which are opposite.
        self.assertAlmostEqual(abs(float(self.tab.roll_edit.text())), math.pi)
        module.ActionClient.assert_not_called()

    def test_tf_failure_does_not_change_target_or_send_goal(self):
        self.tab.distance_spin.setValue(0.7)
        self.buffer.lookup_transform.side_effect = module.TransformException("missing TF")
        self.tab.read_pose_button.click()
        self.assertEqual(self.tab.distance_spin.value(), 0.7)
        self.assertIn("TF is unavailable", self.tab.result_label.text())
        module.ActionClient.assert_not_called()

    def test_pending_goal_waits_for_explicit_execute_and_rejection_is_retryable(self):
        handle = self.send_and_accept()
        self.tab._send_goal()
        self.client.send_goal_async.assert_called_once()
        self.feedback()
        self.assertEqual(self.tab.progress.value(), 80)
        self.assertTrue(self.tab.execute_button.isEnabled())
        self.node.create_client.assert_not_called()
        self.tab.execute_button.click()
        self.node.create_client.assert_called_once_with(
            Trigger, module.DEFAULT_SERVER + "/execute_pending_trajectory")
        self.assertFalse(self.tab.execute_button.isEnabled())
        response = Trigger.Response(success=False, message="backend inactive")
        self.service_reply.set_result(response)
        self.assertTrue(self.tab.execute_button.isEnabled())
        self.assertIn("backend inactive", self.tab.result_label.text())
        self.assertIs(self.tab._goal_handle, handle)
        self.node.destroy_client.assert_called_once_with(self.service)

    def test_cancel_before_acceptance_cancels_late_accepted_goal(self):
        self.tab.send_button.click()
        self.tab.cancel_button.click()
        handle = FakeHandle()
        self.acceptance.set_result(handle)
        self.assertEqual(handle.cancel_calls, 1)
        handle.cancellation.set_result(SimpleNamespace(goals_canceling=[object()]))
        self.complete(handle, False, GoalStatus.STATUS_CANCELED)
        self.assertTrue(self.tab._markers.editable)
        self.assertTrue(self.tab.send_button.isEnabled())
        self.assertFalse(self.tab.execute_button.isEnabled())
        self.assertIn("canceled:", self.tab.result_label.text())

    def test_goal_rejection_restores_editing(self):
        self.tab.send_button.click()
        self.acceptance.set_result(FakeHandle(accepted=False))
        self.assertTrue(self.tab.send_button.isEnabled())
        self.assertTrue(self.tab.action_edit.isEnabled())
        self.assertIn("rejected", self.tab.result_label.text())

    def test_terminal_result_is_not_overwritten_by_late_execute_reply(self):
        handle = self.send_and_accept()
        self.feedback()
        self.tab.execute_button.click()
        self.complete(handle)
        summary = self.tab.result_label.text()
        self.assertIn("3 joints, 1 points, 2.000 s", summary)
        self.assertFalse(self.tab.send_button.isEnabled())
        self.service_reply.set_result(Trigger.Response(success=True, message="requested"))
        self.assertEqual(self.tab.result_label.text(), summary)
        self.assertTrue(self.tab.send_button.isEnabled())

    def test_stale_feedback_and_cancel_reply_do_not_change_new_goal(self):
        handle = self.send_and_accept()
        first_generation = self.tab._generation
        self.tab.cancel_button.click()
        self.complete(handle)
        self.client.send_goal_async.return_value = Future()
        self.tab.send_button.click()
        self.feedback(generation=first_generation)
        handle.cancellation.set_result(SimpleNamespace(goals_canceling=[]))
        self.assertFalse(self.tab._cancel_requested)
        self.assertFalse(self.tab._waiting)
        self.assertEqual(self.tab.feedback_label.text(), "Sending Cartesian goal...")

    def test_closing_panel_cancels_even_if_acceptance_is_pending(self):
        self.tab.send_button.click()
        self.tab.request_shutdown()
        self.assertFalse(self.tab.shutdown_complete())
        handle = FakeHandle()
        self.acceptance.set_result(handle)
        self.assertEqual(handle.cancel_calls, 1)
        handle.cancellation.set_result(SimpleNamespace(goals_canceling=[object()]))
        self.assertTrue(self.tab.shutdown_complete())

    def test_unavailable_server_does_not_send(self):
        self.client.server_is_ready.return_value = False
        self.tab.send_button.click()
        self.client.send_goal_async.assert_not_called()
        self.assertTrue(self.tab.send_button.isEnabled())
        self.assertIn("Cartesian lifecycle server", self.tab.result_label.text())

    def test_initial_action_and_service_discovery_can_complete_before_dispatch(self):
        self.client.server_is_ready.return_value = False
        self.client.wait_for_server.return_value = True
        self.send_and_accept()
        self.client.wait_for_server.assert_called_once_with(timeout_sec=0.5)
        self.feedback()
        self.service.service_is_ready.return_value = False
        self.service.wait_for_service.return_value = True
        self.tab.execute_button.click()
        self.service.wait_for_service.assert_called_once_with(timeout_sec=0.5)
        self.service.call_async.assert_called_once()



class PanelIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_existing_tabs_and_shared_ros_node_are_preserved(self):
        from task_priority_kinematic_control_rqt import task_priority_panel as panel

        class Context(QObject):
            def add_widget(self, widget):
                self.widget = widget

        context = Context()
        node = MagicMock()
        with patch.dict(panel.os.environ, {
                "TASK_PRIORITY_RQT_ROBOT_NAMESPACE": "cirtesub",
                "TASK_PRIORITY_RQT_DESCRIPTION_PROFILE": ""}), \
                patch.object(panel, "Node", return_value=node), \
                patch.object(panel, "ActionClient"), \
                patch.object(panel.rclpy, "get_default_context") as ros_context, \
                patch.object(panel.TaskPriorityPanel, "_refresh_tasks"), \
                patch.object(panel.TaskPriorityPanel, "_read_solver_parameters"), \
                patch.object(panel.TaskPriorityPanel, "_read_gain_parameters"), \
                patch('task_priority_kinematic_control_rqt.planning_markers.MarkerTransport'), \
                patch.object(module, "Buffer"), patch.object(module, "TransformListener"):
            ros_context.return_value.ok.return_value = True
            plugin = panel.TaskPriorityPanel(context)
            plugin._spin_timer.stop()
            names = [plugin._tabs.tabText(i) for i in range(plugin._tabs.count())]
            self.assertEqual(names, ["Solver", "Gains", "Pose Goal", "Errors",
                                     "Predefined Poses", "Cartesian", "Bimanual Cartesian"])
            self.assertIs(plugin._cartesian_tab._node, node)
            self.assertIs(plugin._bimanual_cartesian_tab._node, node)
            self.assertEqual(module.TransformListener.call_count, 2)
            module.TransformListener.assert_any_call(
                plugin._bimanual_cartesian_tab._tf_buffer, node, spin_thread=False)
            cart = plugin._cartesian_tab
            pair = plugin._bimanual_cartesian_tab
            self.assertFalse(hasattr(cart._markers, 'server'))
            self.assertFalse(hasattr(pair._markers, 'server'))
            plugin.shutdown_plugin()
            self.assertTrue(cart._markers.closed)
            self.assertTrue(pair._markers.closed)
            node.destroy_node.assert_called_once()
            context.widget.close()

            with patch.dict(panel.os.environ, {
                    "TASK_PRIORITY_RQT_ROBOT_NAMESPACE": "girona500",
                    "TASK_PRIORITY_RQT_DESCRIPTION_PROFILE": "single_bravo"}):
                single = panel.TaskPriorityPanel(context)
            self.assertIsNone(single._bimanual_cartesian_tab)
            self.assertEqual(single._cartesian_tab.arm_combo.currentText(), "bravo")
            self.assertEqual(single._cartesian_tab.tool_frame_edit.text(), "girona500/bravo/tool")
            self.assertEqual(single._plan_joint_arm_combo.count(), 1)
            self.assertEqual(single._plan_joint_arm_combo.currentData(), "left")
            self.assertEqual(single._predefined_pose_combo.currentText(), "home")
            self.assertEqual(len(single._plan_joint_positions_edit.text().split(",")), 6)
            self.assertIn("/girona500/bravo/controller/task_priority/list_tasks",
                          [call.args[1] for call in node.create_client.call_args_list])
            single.shutdown_plugin()
            context.widget.close()


if __name__ == "__main__":
    unittest.main()
