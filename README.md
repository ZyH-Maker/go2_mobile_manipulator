# Go2 Mobile Manipulator

Go2 四足底盘 + PiPER 机械臂的 ROS 2 控制项目。底盘运行已有强化学习策略，机械臂通过独立执行节点接收关节轨迹；键盘、后续 VLA 或强化学习控制器可共用这个位置接口。

当前运行环境：Jetson / Ubuntu、ROS 2 Foxy、Python 3.8、CycloneDDS；使用现有 `go2_piper` 容器。机械臂 SDK 固定为 0.6.2，底盘默认策略已切换为标准版 PiPER 的 `go2_piper_hip095`（可用 `--policy` 指定其他符合契约的策略目录）。

## 目录

```text
go2_mobile_manipulator/
├── arm/                  # 机械臂执行节点、两种键盘、配置与测试
├── locomotion/           # Go2 接管、站立、策略与测试
├── camera/reference/    # 后续相机接入参考，当前不启动
├── models/               # 标准 Piper 限位、URDF/STL、已有底盘策略
├── third_party/          # 推理封装、HAL/MUSE 源码、SDK 及许可证
├── tools/                # 环境准备、编译、依赖检查、离线验证
├── docs/                 # 通用机械臂接口、开发和训练说明
├── Dockerfile            # 全新 Go2 / Jetson 一键构建 ROS 2 Foxy 部署环境
├── env.sh                # 所有终端共用的环境（支持 GMM_INTERFACE 指定网卡）
└── runtime/              # 本机虚拟环境、编译产物、日志；不包含在源码包中
```

## 运行

宿主机目录：`/home/unitree/go2_piper/go2_mobile_manipulator`。容器目录：`/workspace/go2_mobile_manipulator`。每个终端先运行 `docker exec -it go2_piper bash` 进入容器。

CAN 已 UP、1 Mbps 时跳过配置。否则在**宿主机**执行：

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
```

终端 1，机械臂执行节点：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/arm/run_executor.py --can can0
```

终端 2，末端键盘：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/arm/keyboard_cartesian.py
```

也可把第二个程序替换为单关节键盘，二选一：

```bash
python /workspace/go2_mobile_manipulator/arm/keyboard_joint.py
```

只控制机械臂时运行以上两个程序即可。执行节点启动后只读，Enter 接管当前位置，R 明确申请复位/使能和轻微越界恢复。等中文界面显示“位置保持”后再运动。R 会实际运动，最多每轴恢复 5°；超过范围会拒绝。真正控制故障锁定在执行节点中，重启键盘不能解除，需要重启执行节点。

| 操作 | 末端键盘 | 单关节键盘 |
|---|---|---|
| 接管 / 继续 | Enter | Enter / E |
| 越界恢复 | R | R |
| 转底座 | A / D | 选中 J1 后 J / L |
| 前后 / 上下 | Q / E，W / S | — |
| J5 / J6 | J / L，U / O | 选关节后 J / L |
| 选择关节 / 步长 | — | 1～6；[ 0.2° / ] 0.5° |
| 六轴 Home | B | — |
| 取消并保持 | P | P |
| 快速停止并锁定 | 空格 | 空格 |
| 请求保持并退出 | X / Ctrl+C | X / Ctrl+C |

终端 3，可选的 Go2 强化学习策略：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/locomotion/run_base.py --interface eth1
```

先完成机械臂接管/恢复，再按遥控 L1 准备 Go2；五秒插值站立并到 READY 后，Y 启动策略。B 速度命令归零、策略继续，摇杆回中后 Y 恢复；L2/R2 停止底盘并锁定。准备 PD 60/5；默认策略 PD 20/1.5，可用 `--policy-kp` / `--policy-kd` / `--policy` 指定。除遥控器三轴速度外，也支持通过 `/locopilot/cmd_5d`（`std_msgs/Float64MultiArray`，`[vx, vy, wz, pitch, height_offset]`，带 `0.25 s` 超时保护）下发五维外部指令，遥控器摇杆与 B/L2/R2 始终拥有最高优先级。

机械臂与底盘的停止独立。底盘程序只读真实机械臂角度，不切换机械臂模式、不发送机械臂目标。底盘接管后拒绝机械臂重新复位/使能，普通轨迹继续可用。底盘停止进入阻尼锁定（`kp=0, kd=2`），**不会自动恢复 Sport**。

### 急停/故障后安全恢复原生 Sport（免重启机器狗）

- **方式 A（遥控器一键恢复并退出）**：在 `FAULT` 阻尼锁定时，先人工确认机械臂安全并将机器狗四腿放平静止，随后**摇杆回中 + 长按宇树遥控器 `Start` 键 1.5 秒**。程序会同时校验 5 项安全门禁（处于 `FAULT`、摇杆回中且未按 `L2/R2`、机身倾角 `|roll| < 30°` 且 `|pitch| < 30°`、腿部静止 `max|dq| < 0.5 rad/s`、连续按住满 1.5 秒）；通过后 `run_base.py` 自动停止 `managed_go2_hal`（确保 `/lowcmd` 归零）、调用 `restore_sport.py` 恢复原生 Sport（`normal`，**不自动发站立指令**），随后**自动干净退出**。退出后整台狗完全交还宇树原装遥控器（可用 `L2+A` 站起/趴下及所有原生控制，不会在后台误触 `L1`）；需要再次跑 RL 策略时重新启动 `run_base.py` 即可（只读 `WAIT` 阶段也不拦截 `L2`，启动前或等待时均可先用 `L2+A` 站起）。
- **方式 B（命令行手动恢复）**：若 `run_base.py` 已退出，确认无任何 `/lowcmd` 发布者、机器狗放平且机械臂无干涉后执行：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/locomotion/restore_sport.py --interface eth1
```

## 控制器和相机扩展

底盘策略的上游关系、论文来源、重新训练、台阶训练、更换机器人模型和部署适配，见 [底盘策略训练与部署说明](docs/policy_training.md)。

底盘策略训练与 MuJoCo/Isaac Lab sim2sim 维护在独立训练仓库 [WM4N-Group/go2-piper-RL-Sim2Sim2Real (`zyh`)](https://github.com/WM4N-Group/go2-piper-RL-Sim2Sim2Real/tree/zyh)；本部署仓库的 `third_party/locomotion_policy/` 已瘦身，仅保留真机推理与契约校验必需的 `policy_contract.py`、`config/legacy7999_training.json`、`sim2sim/mujoco_state.py` 及标准 PiPER MuJoCo 模型资产。当前默认真机策略为 `models/policies/go2_piper_hip095`（平地 10/10 MuJoCo sim2sim 通过；复杂地形 sim2sim 仍有小腿接触未通过，真机仍需在平地低速逐步验收）。

机械臂目标输入为 `/follower/arm_controller/joint_trajectory`，类型 `trajectory_msgs/msg/JointTrajectory`。反馈为 `/follower/feedback/joint_states`。只运行一个目标发布者，未来模型控制器替换键盘即可；详见 [机械臂接口](docs/arm_interface.md)。

`camera/reference/` 保留双 RealSense 相机与机械臂轨迹控制器的参考 launch。它们来自 Jazzy 方案，当前作为参考，不是 Foxy 下已验证的相机入口。后续相机节点可与现有机械臂执行节点并行，给模型控制器提供图像。

## 在全新 Go2 上从零部署与准备环境

若沿用旧机器的 `go2_piper` 容器，可直接进入容器跳过第 1 步。在全新 Go2（Go2 EDU + 任意 Ubuntu 20.04/22.04 宿主机，已安装 Docker）上，运行推理仅使用 ONNX Runtime，**不再需要安装 PyTorch**。

### 1. 构建并启动 `go2_piper` 容器（在宿主机执行）

假设源码放在 `/home/unitree/go2_piper/go2_mobile_manipulator`，用 `ip -br a` 查清连着 Go2 的实际网卡名（例如 `eth0` 或 `eth1`）：

```bash
cd /home/unitree/go2_piper/go2_mobile_manipulator
docker build -t go2_piper .
docker run -it --name go2_piper --network=host --privileged \
  -e GMM_INTERFACE=eth1 \
  -v /home/unitree/go2_piper/go2_mobile_manipulator:/workspace/go2_mobile_manipulator \
  go2_piper bash
```

> 后续新开终端使用 `docker exec -it go2_piper bash` 进入同一个容器；若网卡不是 `eth1`，将上方 `-e GMM_INTERFACE=eth1` 改为实际网卡名，并在运行 `run_base.py` / `check_estimator.py` 时传入相同的 `--interface`。

### 2. 安装 Python 依赖、编译驱动并离线验证（在容器内执行）

```bash
cd /workspace/go2_mobile_manipulator
bash tools/bootstrap.sh
bash tools/build.sh
source env.sh
python tools/check_runtime.py
bash tools/test.sh
```

`bootstrap.sh` 创建共享 Python 3.8 虚拟环境并安装 [requirements.txt](requirements.txt)（含 `onnxruntime`、`mujoco`、`pin`、`python-can` 等），`build.sh` 依次编译 Unitree 消息、Go2 HAL 与 MUSE。测试使用 lo 和独立 ROS domain、模拟 CAN，不驱动真机。

### 3. 只读硬件连通性检查（可选，仍不动电机）

接好 Go2 网线并开启电源后，可在容器内先确认真实反馈正常再上机运行：

```bash
source /workspace/go2_mobile_manipulator/env.sh
ros2 topic hz /lowstate
python tools/check_estimator.py --live --interface "${GMM_INTERFACE:-eth1}"
```

## 日志与模型

- `runtime/logs/arm/`：机械臂事件/轨迹日志。
- `runtime/logs/base/`：HAL、MUSE 和底盘协调器记录。
- `runtime/reports/`：依赖和离线测试报告。
- `models/policies/go2_piper_hip095/`：当前真机默认使用的标准 PiPER 策略（`policy.onnx`、`policy.pt`、`policy_contract.json`，单帧 60 维、历史 5 帧、12 维腿动作、五维指令、0.095 m 腿距）。

源码包包含源码、配置、必要模型和第三方许可证；不包含 `runtime/`、录制数据、缓存和本机环境。环境重建与验证步骤见 [开发说明](docs/development.md)。第三方组件归属和修改说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
