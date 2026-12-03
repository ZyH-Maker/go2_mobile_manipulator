"""Offline dependency checks: no ROS nodes, CAN connections, or commands."""
import importlib
import json
import os
from pathlib import Path
import sys
import subprocess

root = Path(__file__).resolve().parents[1]
result = {"python": sys.version, "checks": {}, "hardware_commands_sent": 0}


def check(name, fn):
    try:
        result["checks"][name] = {"ok": True, "detail": fn()}
    except Exception as exc:
        result["checks"][name] = {"ok": False, "error": repr(exc)}


# Match base_controller's import order on aarch64: load ONNX Runtime/OpenMP
# before ROS/MuJoCo consume static TLS slots. PyTorch is not required at runtime.
for module in [
    "onnxruntime",
    "rclpy", "unitree_go.msg", "unitree_api.msg", "dls2_interface.msg",
    "mujoco",
]:
    check(module, lambda module=module: str(importlib.import_module(module).__file__))


def model_check():
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(
        root / "third_party/locomotion_policy/sim2sim/assets/scene_flat.xml"
    ))
    assert model.nq == 25 and model.nv == 24 and model.nu == 18, (model.nq, model.nv, model.nu)
    return {"nq": model.nq, "nv": model.nv, "nu": model.nu,
            "mujoco_version": mujoco.__version__}


def inference_check():
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(0, str(root / "third_party/locomotion_policy"))
    import policy_contract as spec
    policy_dir = root / "models/policies/go2_piper_hip095"
    manifest = spec.validate_manifest(policy_dir / "policy_contract.json")
    policy = policy_dir / "policy.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(policy), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    output = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 300), dtype=np.float32)})[0]
    assert output.shape == (1, 12) and np.isfinite(output).all()
    return {"schema": manifest["schema"], "input": session.get_inputs()[0].shape, "output": list(output.shape)}


def wrapper_check():
    import numpy as np
    loco_dir = root / "locomotion"
    if str(loco_dir) not in sys.path:
        sys.path.insert(0, str(loco_dir))
    from policy_adapter import StandardBasePolicy
    wrapper = StandardBasePolicy(root / "models/policies/go2_piper_hip095")
    for _ in range(5):
        output = wrapper.step(
            linear_b=np.zeros(3),
            angular_b=np.zeros(3),
            gravity_b=np.array([0., 0., -1.]),
            target_cmd_5d=np.zeros(5),
            legs_dls2=wrapper.default_joint_pos_leg.copy(),
            leg_vel_dls2=np.zeros(12),
            arm_pos=wrapper.default_arm_pose.copy(),
        )
        assert output.shape == (12,) and np.isfinite(output).all()
    return {"policy": wrapper.policy_name, "schema": wrapper.schema,
            "policy_hz": wrapper.rl_freq, "history": list(wrapper.history.shape),
            "target_shape": list(output.shape)}


check("mujoco_model", model_check)
check("onnx_inference", inference_check)
check("standard_policy_adapter", wrapper_check)


def climb_skill_onnx_check():
    import numpy as np
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from skills import ClimbSkillAdapter, HOME_ARM, HOME_LEGS_DLS2, RobotObservation
    adapter = ClimbSkillAdapter(root / "models/policies/go2_piper_climb", prewarm=True)
    obs = RobotObservation(
        timestamp=0.0,
        base_pos_w=np.zeros(3),
        base_rotation=np.eye(3),
        base_lin_vel_b=np.zeros(3),
        base_ang_vel_b=np.zeros(3),
        leg_pos_dls2=HOME_LEGS_DLS2.astype(float),
        leg_vel_dls2=np.zeros(12),
        arm_pos=HOME_ARM.astype(float),
        arm_vel=np.zeros(6),
        foot_contact=np.ones(4, dtype=bool),
        depth_58x87=np.zeros((58, 87), dtype=np.float32),
        depth_stamp=0.0,
    )
    out = adapter.step(obs)
    assert out.leg_target_dls2.shape == (12,) and np.isfinite(out.leg_target_dls2).all()
    assert out.arm_target_rad.shape == (6,) and np.allclose(out.arm_target_rad, HOME_ARM)
    return {"policy": adapter.policy_name, "schema": adapter.schema, "depth_shape": [58, 87]}


check("climb_skill_onnx_adapter", climb_skill_onnx_check)


def binary_check(relative_path):
    path = root / relative_path
    assert path.is_file() and os.access(str(path), os.X_OK), str(path)
    linked = subprocess.run(["ldd", str(path)], capture_output=True, text=True, check=True)
    missing = [line for line in linked.stdout.splitlines() if "not found" in line]
    assert not missing, missing
    return {"path": str(path), "missing_libraries": missing, "executed": False}


check("managed_go2_hal_binary", lambda: binary_check("runtime/go2_install/go2_hal/bin/managed_go2_hal"))
check("muse_binary", lambda: binary_check("runtime/estimator_install/state_estimator/lib/state_estimator/state_estimator_node"))


def octomap_alias_check():
    directory = root/'runtime/venv/lib/python3.8/site-packages/cmeel.prefix/lib'
    details = {}
    for name in ['liboctomap', 'liboctomath']:
        paths = sorted(directory.glob(name+'.so*'))
        assert paths, 'Missing '+name
        identities = {(p.stat().st_dev, p.stat().st_ino) for p in paths}
        assert len(identities)==1, 'Duplicate ELF copies can cause double-free: '+str(paths)
        details[name] = str(paths[0].resolve())
    return details


check("octomap_library_aliases", octomap_alias_check)
result["all_passed"] = all(v["ok"] for v in result["checks"].values())
result["limitation"] = "Dependency/import/inference checks only; no closed-loop or hardware validation."
output_path = root / "runtime/reports/runtime_check.json"
output_path.parent.mkdir(parents=True,exist_ok=True)
output_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
sys.exit(0 if result["all_passed"] else 1)
