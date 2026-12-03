"""Go2 + PiPER 单技能启动入口：托管 HAL、MUSE 与单技能腿臂控制器。

标准真机启动顺序（零 CAN 切换、零 ros2 service call）：
  1. 终端 1：python arm/run_executor.py --can can0（唯一 CAN 拥有者）
  2. 终端 2（跑 climb 时）：python camera/depth_camera_node.py --source realsense
  3. 终端 3（起飞前体检）：python tools/preflight.py（Enter 接管 / R 5°内越界恢复）
  4. 终端 3（运行单技能）：python skills/run_skill.py --skill nav|climb --interface eth1
"""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LOCOMOTION_DIR = ROOT / "locomotion"
if str(LOCOMOTION_DIR) not in sys.path:
    sys.path.insert(0, str(LOCOMOTION_DIR))

from base_core import RESTORE_SPORT_EXIT_CODE, validate_policy_pd  # noqa: E402
from skills.climb_skill import CLIMB_CMD_VX_MAX, CLIMB_CMD_VX_MIN, CLIMB_DEFAULT_CMD_VX  # noqa: E402


def _stop_process(proc, timeout=4.0, use_group=False, sig=signal.SIGTERM):
    if proc is None or proc.poll() is not None:
        return
    try:
        if use_group:
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if use_group:
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            return
        proc.wait()


def _stop_children(children, logs):
    for child in reversed(children):
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    for child in children:
        if child.poll() is None:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
    for log in logs:
        log.close()
    children.clear()
    logs.clear()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", choices=["nav", "climb"], required=True, help="本次运行的单个技能（nav 或 climb）")
    parser.add_argument("--interface", required=True, help="Go2 DDS 网卡，例如 eth1")
    parser.add_argument("--nav-policy", type=Path, default=ROOT / "models/policies/go2_piper_hip095")
    parser.add_argument("--climb-policy", type=Path, default=ROOT / "models/policies/go2_piper_climb")
    parser.add_argument(
        "--climb-speed",
        type=float,
        default=CLIMB_DEFAULT_CMD_VX,
        help="climb 模式固定前爬速度 [0.30, 0.60] m/s（完全忽略摇杆）",
    )
    parser.add_argument("--policy-kp", type=float, default=20.0)
    parser.add_argument("--policy-kd", type=float, default=1.5)
    parser.add_argument("--depth-topic", default="/forward_depth_image")
    parser.add_argument("--foot-contact-source", choices=["auto", "lowstate", "stance_status"], default="auto")
    parser.add_argument("--foot-force-threshold", type=float, default=20.0)
    parser.add_argument("--depth-timeout-s", type=float, default=0.5)
    parser.add_argument("--arm-home-tol-rad", type=float, default=0.15)
    parser.add_argument("--no-arm-publish", action="store_true")
    parser.add_argument("--no-stow-arm-on-ready", action="store_true")
    parser.add_argument("--no-require-arm-home", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_policy_pd(args.policy_kp, args.policy_kd)
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.climb_speed) or not (CLIMB_CMD_VX_MIN <= args.climb_speed <= CLIMB_CMD_VX_MAX):
        parser.error("--climb-speed 必须在 [%.2f, %.2f] m/s 范围内" % (CLIMB_CMD_VX_MIN, CLIMB_CMD_VX_MAX))

    if args.skill == "nav":
        if not (args.nav_policy / "policy.onnx").is_file() or not (args.nav_policy / "policy_contract.json").is_file():
            parser.error("nav 策略目录缺少 policy.onnx 或 policy_contract.json：" + str(args.nav_policy))
    else:
        for fname in ("policy.onnx", "depth_latest.onnx", "climb_contract.json"):
            if not (args.climb_policy / fname).is_file():
                parser.error("climb 策略目录缺少 %s：%s" % (fname, args.climb_policy))

    if not Path("/sys/class/net", args.interface).exists():
        parser.error("网卡不存在：" + args.interface)

    from ament_index_python.packages import get_package_prefix, get_package_share_directory

    lock = open("/tmp/go2_piper_s2r_live.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("另一个 Go2/Piper 真机程序占用控制锁")

    os.environ["ROS_LOCALHOST_ONLY"] = "0"
    os.environ["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
    os.environ["CYCLONEDDS_URI"] = (
        '<CycloneDDS><Domain><General><Interfaces>'
        '<NetworkInterface name="%s"/></Interfaces></General></Domain></CycloneDDS>' % args.interface
    )

    muse = Path(get_package_share_directory("state_estimator"))
    out = ROOT / "runtime/logs/base" / ("%s_%s" % (args.skill, time.strftime("%Y%m%d_%H%M%S")))
    out.mkdir(parents=True, exist_ok=False)

    commands = [
        [str(Path(get_package_prefix("go2_hal")) / "bin/managed_go2_hal")],
        [
            "ros2",
            "run",
            "state_estimator",
            "state_estimator_node",
            "--ros-args",
            "-p",
            "config_dir:=" + str(muse / "config"),
            "-p",
            "launch_dir:=" + str(muse / "launch"),
        ],
    ]

    children, logs = [], []
    coordinator = None
    active_restore = None
    stopping = [False]

    def stop(signum, frame):
        stopping[0] = True
        if coordinator is not None and coordinator.poll() is None:
            coordinator.send_signal(signal.SIGTERM)
        if active_restore is not None and active_restore.poll() is None:
            active_restore.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    try:
        for i, command in enumerate(commands):
            log = (out / ("%d.log" % i)).open("w", buffering=1)
            logs.append(log)
            children.append(
                subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            )

        ctrl_cmd = [
            sys.executable,
            str(ROOT / "skills/skill_controller.py"),
            "--skill",
            args.skill,
            "--nav-policy",
            str(args.nav_policy),
            "--climb-policy",
            str(args.climb_policy),
            "--climb-speed",
            str(args.climb_speed),
            "--policy-kp",
            str(args.policy_kp),
            "--policy-kd",
            str(args.policy_kd),
            "--depth-topic",
            args.depth_topic,
            "--foot-contact-source",
            args.foot_contact_source,
            "--foot-force-threshold",
            str(args.foot_force_threshold),
            "--depth-timeout-s",
            str(args.depth_timeout_s),
            "--arm-home-tol-rad",
            str(args.arm_home_tol_rad),
            "--lock-fd",
            str(lock.fileno()),
            "--output",
            str(out / "control.jsonl"),
        ]
        if args.no_arm_publish:
            ctrl_cmd.append("--no-arm-publish")
        if args.no_stow_arm_on_ready:
            ctrl_cmd.append("--no-stow-arm-on-ready")
        if args.no_require_arm_home:
            ctrl_cmd.append("--no-require-arm-home")
        for child in children:
            ctrl_cmd += ["--peer-pid", str(child.pid)]

        print("日志目录：", out, flush=True)
        print("当前技能：", args.skill, flush=True)
        if args.skill == "nav":
            print("策略目录：", args.nav_policy, flush=True)
        else:
            print("策略目录：", args.climb_policy, "（固定速度 %.2f m/s）" % args.climb_speed, flush=True)
        print("请确保已启动 arm/run_executor.py 并通过 tools/preflight.py 完成体检与机械臂接管。", flush=True)

        coordinator = subprocess.Popen(ctrl_cmd, pass_fds=(lock.fileno(),), start_new_session=True)
        while coordinator.poll() is None:
            if any(child.poll() is not None for child in children):
                print("必要进程（HAL/MUSE）已退出，正在停止技能控制器，请检查日志。", flush=True)
                coordinator.send_signal(signal.SIGTERM)
            time.sleep(0.1)
        rc = coordinator.returncode
        coordinator = None
        if rc == RESTORE_SPORT_EXIT_CODE and not stopping[0]:
            print("收到遥控恢复原生 Sport 请求：正在停止 HAL/MUSE...", flush=True)
            _stop_children(children, logs)
            if stopping[0]:
                return 0
            restore_cmd = [
                sys.executable,
                str(ROOT / "locomotion/restore_sport.py"),
                "--yes",
                "--lock-fd",
                str(lock.fileno()),
            ]
            active_restore = subprocess.Popen(
                restore_cmd, pass_fds=(lock.fileno(),), start_new_session=True
            )
            restore_rc = active_restore.wait()
            active_restore = None
            if stopping[0]:
                return 0
            if restore_rc != 0:
                print("恢复 Go2 原生 Sport 失败（退出码=%d）" % restore_rc, file=sys.stderr, flush=True)
                return restore_rc
            print("原生 Sport（normal）模式已恢复，run_skill.py 自动退出。", flush=True)
            return 0
        if rc and not stopping[0]:
            return rc
    finally:
        _stop_process(coordinator, timeout=4.0, use_group=False, sig=signal.SIGTERM)
        _stop_process(active_restore, timeout=4.0, use_group=False, sig=signal.SIGTERM)
        _stop_children(children, logs)
        lock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
