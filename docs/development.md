# 开发说明

仓库根目录：`/home/unitree/go2_piper/go2_mobile_manipulator`。所有运行路径以根 README 为准，旧 LocoPilot/Gamepad_PiPER 目录已经移除。

## 本地验证

```bash
source /workspace/go2_mobile_manipulator/env.sh
cd /workspace/go2_mobile_manipulator
python tools/check_runtime.py
bash tools/test.sh
```

`arm/tests/` 检查反馈解析、接管/恢复、轨迹、中文界面和模拟 CAN/ROS 流程；`locomotion/tests/` 检查 PD/遥控/状态机和真实 ONNX 的回环流程。两个回环测试固定不同 domain，仅使用 lo。

## 代码分工

- `arm/arm_config.py`：机械臂恢复、限位、键盘参数。
- `arm/core/state_machine.py`：CAN 状态解析和位置接管/恢复。
- `arm/arm_backend.py`：固定 SDK 与执行状态机适配。
- `arm/run_executor.py`：轨迹插值调度、服务和真实反馈。
- `arm/keyboard_node.py`：两个键盘共用的 ROS 目标节点。
- `locomotion/run_base.py`：Go2 HAL、MUSE 与策略协调器进程托管入口（支持急停后停 HAL → 恢复原生 Sport → 自动退出）。
- `locomotion/restore_sport.py`：独立的 Go2 原生 Sport（`normal`）安全恢复工具（校验控制锁与零 `/lowcmd` 发布者后调用 `SelectMode`/`CheckMode`，不发站立指令）。
- `locomotion/base_controller.py`：Go2 准备、站立、策略协调与故障态遥控长按 `Start` 恢复触发（纯 ONNX 运行时，不依赖 PyTorch）。
- `locomotion/policy_adapter.py`：标准 PiPER 策略契约校验、关节序重排、步态时钟与五维指令限速。
- `locomotion/base_core.py`：遥控、反馈契约、状态机、5 项 Sport 恢复安全门禁、关节重排与 PD 限幅。
- `camera/depth_pipeline.py`：纯 NumPy 前向深度图预处理（无 PyTorch/OpenCV/ros2_numpy；对齐 `climb_skill` 58×87、`max=3.5 m`、`[-0.5, 0.5]` 与抗锯齿双三次缩放）。
- `camera/depth_camera_node.py`：ROS 2 Foxy 深度发布节点（支持直连 `pyrealsense2` 滤波链与订阅 `realsense2_camera` 图像话题双模式）。
- `skills/skill_base.py` / `nav_skill.py` / `climb_skill.py`：统一技能接口、`nav_skill`（ONNX）与 `climb_skill`（纯 ONNX `policy.onnx` + 显式 GRU `depth_latest.onnx`）适配器。
- `skills/arm_bridge.py`：零 CAN 的机械臂 `JointTrajectory` 限速/限位平滑桥接器（兼容静态 `HOME_ARM` 与未来动态臂技能）。
- `skills/skill_runner.py` / `skill_controller.py` / `run_skill.py`：单技能腿臂协调器、同时发腿+臂话题的 ROS 2 控制器与托管启动入口（无运行中切技能、无 `B` 键暂停，`climb` 深度超时安全停机）。
- `tools/preflight.py`：统一中文交互式起飞前体检程序（不分技能，同时检查 Go2 底盘、PiPER 机械臂与前向深度相机，支持 `Enter` 接管、`R` 5° 内越界恢复、`S` 保存深度预览图；零 CAN 访问、零机械臂轨迹发布）。
- `Dockerfile`：全新 Go2 / Jetson（ARM64 与 x86_64）的 ROS 2 Foxy 容器环境构建配方。
- `third_party/`：保留的第三方实现，修改后需同步记录来源与变化。

许可证和来源信息属于发布内容。顶层 LICENSE 适用于本项目原创整合代码，第三方代码和模型保留各自许可证。
