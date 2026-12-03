"""Facing targets can be sent to each active facing task."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from types import SimpleNamespace
from python_qt_binding.QtWidgets import QApplication, QCheckBox

from task_priority_kinematic_control_rqt import task_priority_panel as module

# Module level so the QApplication outlives the widgets.
APP = QApplication.instance() or QApplication([])


def _panel(send_all):
    checkbox = QCheckBox()
    checkbox.setChecked(send_all)
    return SimpleNamespace(
        _facing_send_all_checkbox=checkbox,
        _targetable_tasks={
            "facing_late": SimpleNamespace(target_type="facing", priority=25.0),
            "pose": SimpleNamespace(target_type="pose", priority=1.0),
            "facing_early": SimpleNamespace(target_type="facing", priority=23.0),
        },
    )


def test_send_all_returns_facing_tasks_sorted_by_priority():
    panel = _panel(True)
    assert module.TaskPriorityPanel._facing_target_task_ids(panel, "facing_early") == [
        "facing_early", "facing_late"
    ]


def test_unchecked_sends_only_selected_task():
    panel = _panel(False)
    assert module.TaskPriorityPanel._facing_target_task_ids(panel, "facing_late") == [
        "facing_late"
    ]


def test_non_facing_tasks_are_never_included():
    panel = _panel(True)
    assert "pose" not in module.TaskPriorityPanel._facing_target_task_ids(
        panel, "facing_early"
    )
