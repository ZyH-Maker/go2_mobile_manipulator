"""Standard-PiPER policy ABI. No Isaac/ROS imports; shared by training and sim2sim."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SCHEMA = "go2-standard-piper-legacy7999-timing-com-height-v5"
LEGS = tuple(f"{leg}_{joint}_joint" for joint in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR"))
ARMS = tuple(f"joint{i}" for i in range(1, 7))
HOME_LEGS = (0.,)*4 + (0.9,)*4 + (-1.8,)*4
HOME_ARM = (0., 1.0, -1.2, 0., 0.2, 0.)
# Observation origin is independent of the collision-screened home pose.
ARM_OBSERVATION_REFERENCE = (0.,) * 6
COMMAND_LOW = (-0.5, -0.25, -0.5, -0.3, -0.08)
COMMAND_HIGH = (0.5, 0.25, 0.5, 0.3, 0.05)
COMMAND_RATE = (0.5, 0.5, 0.8, 0.3, 0.04)
DT = 0.005
DECIMATION = 4
CONTROL_DT = DT * DECIMATION
HISTORY = 5
FRAME_SIZE = 60
ACTION_SCALE = 0.5
ACTION_CLIP = 6.
ACTION_ALPHA = 0.8
LEG_KP, LEG_KD = 20., 1.5
ARM_KP, ARM_KD = 200., 10.
ARM_SPEED = 25. * 3.141592653589793 / 180.
ARM_ACCEL = 50. * 3.141592653589793 / 180.
BASE_HEIGHT = 0.30
LEGACY_COMMAND_SCHEDULE = json.loads((ROOT/'config/legacy7999_training.json').read_text())['command_schedule']
MODEL = ROOT / "sim2sim/assets/go2_piper_standard.xml"
_PRE_RELOCATION_MODEL_HASH = "c435bc3e942355b01112f5c2edd2317e6bf5b21375aca376386fc85b500a503c"
_RELOCATED_MODEL_HASH = "b631bfb5e0d0478900dc28f99485dfb329dcd2e47326b2800cae5ca16acf3c5f"


def manifest():
    return dict(schema=SCHEMA, robot="Go2+standard-PiPER", vision=False,
                input_size=FRAME_SIZE*HISTORY, frame_size=FRAME_SIZE, history=HISTORY,
                output_size=12, observation_order=["linear_velocity_b:3", "angular_velocity_b:3",
                "projected_gravity_b:3", "vx_vy_wz:3", "pitch_height_offset:2",
                "leg_position_error:12", "leg_velocity:12", "previous_raw_action:12",
                "gait_phase:4", "arm_position_error:6"],
                history_order="oldest_to_newest", leg_names=LEGS, arm_names=ARMS,
                default_leg_position=HOME_LEGS, default_arm_position=HOME_ARM,
                arm_observation_reference=ARM_OBSERVATION_REFERENCE,
                command_low=COMMAND_LOW, command_high=COMMAND_HIGH,
                command_rate=COMMAND_RATE, dt=DT, decimation=DECIMATION,
                command_schedule=LEGACY_COMMAND_SCHEDULE,
                policy_input_timing="commands_and_phase_advance_after_reward_before_next_observation",
                linear_velocity_reference="root_rigid_body_com_in_base_link_axes",
                action_scale=ACTION_SCALE, action_clip=ACTION_CLIP, action_alpha=ACTION_ALPHA,
                leg_pd=[LEG_KP, LEG_KD], arm_pd=[ARM_KP, ARM_KD],
                arm_speed=ARM_SPEED, arm_acceleration=ARM_ACCEL,
                base_height=BASE_HEIGHT, pitch_reference="terrain_pitch_plus_command",
                critic_size=333, actor_hidden_dims=[128,128,128], critic_hidden_dims=[128,128,128],
                training_leg_actuator="PaceDCMotor", calf_velocity_limit=15.7,
                training_design_sha256=hashlib.sha256((ROOT/'config/legacy7999_training.json').read_bytes()).hexdigest(),
                height_reference="mean_local_ground_plus_offset", gripper="fixed_open_0.04m",
                model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest())


def write_manifest(directory):
    path = Path(directory)/"policy_contract.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest(), indent=2)+"\n")
    return path


def _model_hash_matches(actual, expected):
    # These two MJCF revisions differ only in the PiPER mesh paths.
    return actual == expected or (actual, expected) == (_PRE_RELOCATION_MODEL_HASH, _RELOCATED_MODEL_HASH)


def validate_manifest(path):
    actual = json.loads(Path(path).read_text())
    expected = json.loads(json.dumps(manifest()))
    for key, value in expected.items():
        if key == 'model_sha256' and _model_hash_matches(actual.get(key), value):
            continue
        if actual.get(key) != value:
            raise ValueError(f"Policy contract mismatch: {key}; export with this source/model revision")
    return actual


def validate_resume_manifest(path, *, height_from_v4=False):
    """Explicit training-only migration; deployment keeps strict validation."""
    if not height_from_v4:
        return validate_manifest(path)
    actual = json.loads(Path(path).read_text())
    expected = json.loads(json.dumps(manifest()))
    expected['schema'] = 'go2-standard-piper-legacy7999-timing-com-v4'
    expected['command_high'][4] = 0.
    expected['command_schedule']['random_height'] = False
    expected['command_schedule'].pop('height_resample_seconds')
    expected['training_design_sha256'] = '548f3cb68e733e21ccf8d2c39ab2cdb7da60422180b5e2a30318b12bfe77bb40'
    model_hash = actual.get('model_sha256')
    if not _model_hash_matches(model_hash, expected['model_sha256']) or actual != dict(expected, model_sha256=model_hash):
        raise ValueError('Height migration requires the exact v4 contract; other differences are forbidden')
    return actual
