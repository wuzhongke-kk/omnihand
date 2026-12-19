"""OmniHand adapters. Imports never initialize ROS or enable hardware output."""

from .action_adapter import (
    ActionAdapter, A3Layout, ActionMappingUnavailable, StrengthReference,
    map_34_to_a3, map_named_actq_to_a3, map_actuator_vector_to_a3, order_actuators,
)
from .action_processor import ResidualActionProcessor
from .cube_tracker import CubeState, CubeTracker
from .observation import ObservationBuilder, ObservationInputs, rotation_error_vector, rotation_matrix_to_rotvec
from .policy import PPOPolicy
from .robot_state import RobotState
from .safety import SafetyError, SafetyPolicy
from .task_fsm import TaskFSM
from .executor import Feedback, SingleStepExecutor, StepResult
from .a3_state import A3Feedback, A3StateAdapter, A3TaskFrame
from .a3_step import A3SingleStepExecutor, A3StepResult
from .a3_connection import A3Settings, open_a3_session
from .a3_loop import A3ControlLoop, A3Site, ExitSample, RuleCommand
from .a3_preflight import prepare_bridges
from .tactile import TactileSample, o10_message_to_sample, o10_training_sample
from .reference_package import (
    DEFAULT_REFERENCE_ROOT,
    ReferencePackageError,
    ReferencePackagePaths,
    ReferencePackageReport,
    controller_actuator_contract,
    controller_actuator_names,
    controller_target_to_named_values,
    inspect_reference_package,
    require_reference_registration,
)
from .real_machine_deploy_reference import (
    BaselineAdapter,
    DeployConfig,
    EntryGate,
    GateConfig,
    JointMapper,
    PhaseTarget,
    ResidualRuntime,
    ResidualState,
    TailExecutor,
    filter_action,
)

__all__ = [
    "A3Feedback", "A3StateAdapter", "A3TaskFrame",
    "A3SingleStepExecutor", "A3StepResult", "A3Settings", "open_a3_session",
    "A3ControlLoop", "A3Site", "ExitSample", "RuleCommand", "prepare_bridges",
    "ActionAdapter",
    "A3Layout",
    "ActionMappingUnavailable",
    "StrengthReference",
    "order_actuators",
    "map_34_to_a3",
    "map_named_actq_to_a3",
    "map_actuator_vector_to_a3",
    "CubeState",
    "CubeTracker",
    "ObservationBuilder",
    "ObservationInputs",
    "rotation_error_vector",
    "rotation_matrix_to_rotvec",
    "PPOPolicy",
    "ResidualActionProcessor",
    "RobotState",
    "SafetyError",
    "SafetyPolicy",
    "TaskFSM",
    "Feedback",
    "SingleStepExecutor",
    "StepResult",
    "TactileSample",
    "o10_message_to_sample",
    "o10_training_sample",
    "DEFAULT_REFERENCE_ROOT",
    "ReferencePackageError",
    "ReferencePackagePaths",
    "ReferencePackageReport",
    "controller_actuator_contract",
    "controller_actuator_names",
    "controller_target_to_named_values",
    "inspect_reference_package",
    "require_reference_registration",
    "BaselineAdapter",
    "DeployConfig",
    "EntryGate",
    "GateConfig",
    "JointMapper",
    "PhaseTarget",
    "ResidualRuntime",
    "ResidualState",
    "TailExecutor",
    "filter_action",
]
