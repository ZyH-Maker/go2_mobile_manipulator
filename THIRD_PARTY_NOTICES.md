# Third-party components

This repository combines locally maintained Go2/PiPER integration code with the components below. The project MIT license covers original integration work; third-party code, models and SDK retain their own notices and license terms. Copyright notices in source files are retained. Original READMEs and Git histories were removed during consolidation; required license files remain.

| Component / source | Local location | License / notice |
|---|---|---|
| [LocoPilot](https://github.com/iit-DLSLab/LocoPilot) | Camera references and base deployment design | `third_party/licenses/LocoPilot.LICENSE` (MIT) |
| [Gamepad_PiPER](https://github.com/kehuanjack/Gamepad_PiPER) | Adapted arm recovery, keyboard/IK code; Piper model assets | `third_party/licenses/Gamepad_PiPER.LICENSE` (MIT) |
| [locomanipulation-teleop-isaaclab](https://github.com/Giovadess/locomanipulation-teleop-isaaclab) | `third_party/locomotion_policy`, `models/policies` | `third_party/locomotion_policy/LICENSE` (BSD 3-Clause) |
| [MUSE](https://github.com/Giovadess/muse) | `third_party/state_estimator` | `third_party/state_estimator/LICENSE` (BSD 3-Clause) |
| [unitree-ros2-dls](https://github.com/Giovadess/unitree-ros2-dls) | `third_party/go2_driver` | Package license declarations and retained message licenses |
| [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2) | `third_party/go2_driver/unitree_ros2` | Its retained `LICENSE` (BSD 3-Clause) |
| [AgileX arm URDF](https://github.com/agilexrobotics/agx_arm_urdf) | `models/piper_limits.urdf` | `third_party/licenses/AgileX_URDF.LICENSE` (MIT) |
| [PiPER SDK](https://github.com/agilexrobotics/piper_sdk), 0.6.2 | `third_party/piper_sdk_runtime` | `piper_sdk-0.6.2.dist-info/licenses/LICENSE` |

Locked upstream archive revisions are recorded in `third_party/source_versions.json` and `third_party/completed_dependencies.json`. Local changes include Foxy compatibility, managed HAL handover, independent arm executor, ROS target interface, Chinese terminal UI and the consolidated layout. Both the arm feedback limits and the active locomotion policy use the standard PiPER model. The camera launch files are retained as reference and have not been validated in the current Foxy runtime.

The deployment runtime subset in `third_party/locomotion_policy/` and the trained `go2_piper_hip095` standard-PiPER policy bundle (`models/policies/go2_piper_hip095`) are synced from `WM4N-Group/go2-piper-RL-Sim2Sim2Real` (`zyh`, commit `58614567b2467559aaddd147713a99074e065c5f`). Only hardware-deployment essentials (`policy_contract.py`, `config/legacy7999_training.json`, `sim2sim/mujoco_state.py`, `sim2sim/standard_runtime.py`, and the standard Go2+PiPER MuJoCo assets) are retained here; Isaac Lab training sources/USD, sim2sim videos/scripts, and legacy Piper L policy weights (`arm_moving_clock`, `arm_fixed`) have been removed.
