"""Standalone marker authority; RQT and robot controllers are optional clients."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from task_priority_kinematic_control_rqt.robot_profile import DEFAULT_ROBOT_NAMESPACE


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_namespace', default_value=DEFAULT_ROBOT_NAMESPACE),
        DeclareLaunchArgument('description_profile', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(package='task_priority_kinematic_control_rqt', executable='planning_marker_server',
             name='planning_marker_server', output='screen', parameters=[{
                 'robot_namespace': ParameterValue(LaunchConfiguration('robot_namespace'), value_type=str),
                 'description_profile': ParameterValue(
                     LaunchConfiguration('description_profile'), value_type=str),
                 'use_sim_time': LaunchConfiguration('use_sim_time'),
             }]),
    ])
