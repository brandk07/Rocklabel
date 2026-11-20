"""Replay a Lance recording through cardinal-perception with a map model running.

``run.sh`` is the entry point (``rocklabel lance-replay`` execs it). The two
Python files are scripts, not modules of this package: ``model_node.py`` needs
the ROS Python (rclpy) and ``model_worker.py`` the venv (torch), so nothing here
is imported by rocklabel itself.
"""
