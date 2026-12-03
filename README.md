# Go2 Mobile Manipulator

Go2 四足底盘 + PiPER 机械臂的 ROS 2 控制项目。底盘运行已有强化学习策略，机械臂通过独立执行节点接收关节轨迹；键盘、后续 VLA 或强化学习控制器可共用这个位置接口。

当前运行环境：Jetson / Ubuntu、ROS 2 Foxy、Python 3.8、CycloneDDS；使用现有 `go2_piper` 容器。机械臂 SDK 固定为 0.6.2，底盘默认策略已切换为标准版 PiPER 的 `go2_piper_hip095`（可用 `--policy` 指定其他符合契约的策略目录）。

## 目录

```text
go2_mobile_manipulator/
├── arm/                  # 机械臂执行节点（唯一 CAN 拥有者）、两种键盘、配置与测试
├── camera/               # 前向深度相机纯 NumPy 预处理 + ROS 2 Foxy 节点、参考 launch 与测试
├── skills/               # nav_skill / climb_skill / 未来动态臂技能统一控制器（同时发腿+臂话题）与测试
├── locomotion/           # Go2 接管、站立、底盘策略与测试
├── models/               # 标准 Piper 限位、URDF/STL、nav（go2_piper_hip095）与 climb（go2_piper_climb）ONNX 策略
├── third_party/          # 推理封装、HAL/MUSE 源码、SDK 及许可证
├── tools/                # 环境准备、编译、依赖检查、离线验证
├── docs/                 # 通用机械臂接口、开发和训练说明
├── Dockerfile            # 全新 Go2 / Jetson 一键构建 ROS 2 Foxy 部署环境
├── env.sh                # 所有终端共用的环境（支持 GMM_INTERFACE 指定网卡）
└── runtime/              # 本机虚拟环境、编译产物、日志；不包含在源码包中
```

## 运行（推荐：单技能统一腿臂模式）

宿主机目录：`/home/unitree/go2_piper/go2_mobile_manipulator`。容器目录：`/workspace/go2_mobile_manipulator`。每个终端先运行 `docker exec -it go2_piper bash` 进入容器。

CAN 已 UP、1 Mbps 时跳过配置。否则在**宿主机**执行：

```bash
sudo ip link set can0 down
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
```

`arm/run_executor.py` 始终是 `can0` 的唯一拥有者。每次启动只运行单个技能（`nav` 或 `climb`；二者共用同一套同时发布腿部和机械臂话题的控制器，未来动态臂技能实现 `skills.BaseSkill` 即可直接接入）。运行技能时**不要**同时开键盘节点，以免 `/follower/arm_controller/joint_trajectory` 发布者冲突。

### 标准四步启动流程（零 CAN 切换、零 `ros2 service call`）

```bash
# 步骤 1（终端 1）：机械臂唯一 CAN 执行节点（开机常驻，永不切 CAN）
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/arm/run_executor.py --can can0

# 步骤 2（终端 2，跑 climb 等视觉技能时启动）：前向 D435i 深度相机节点（发布 /forward_depth_image 58x87）
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/camera/depth_camera_node.py --source realsense --width 480 --height 270 --fps 30
# 若已通过 realsense2_camera 发布 ROS 深度话题，可改用：
# python /workspace/go2_mobile_manipulator/camera/depth_camera_node.py --source ros_image --image-topic /forward_camera/depth/image_rect_raw

# 步骤 3（终端 3）：一键中文交互式起飞前体检（不分技能；只读零 CAN，不发机械臂轨迹）
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/tools/preflight.py
# 界面同时检查 Go2 底盘、PiPER 机械臂与前向深度相机：
#   - 机械臂未接管按 Enter 接管；轻微越界（<=5°）按 R 低速恢复；
#   - 按 S 可保存当前深度预览图至 runtime/reports/preflight/depth_preview_<时间>.pgm（及 .npy），
#     可用 --preview-dir 自定义目录，保存后界面底部也会直接打印完整文件路径；
#   - 未检测到相机时也会明确提示“可运行 nav，暂不可运行 climb”；确认完成后按 Q 退出。

# 步骤 4（终端 3）：启动对应单技能控制器（同时发腿和臂话题）
# 平地导航（摇杆或 /locopilot/cmd_5d / /skills/nav_goal 控制，松摇杆即停稳）：
python /workspace/go2_mobile_manipulator/skills/run_skill.py --skill nav --interface eth1
# 视觉爬楼梯（严格固定 --climb-speed 匀速前爬，完全忽略摇杆；深度超时立即安全停机）：
python /workspace/go2_mobile_manipulator/skills/run_skill.py --skill climb --interface eth1 --climb-speed 0.45
```

### 宇树手柄操作对照表（`skills/run_skill.py`）

| 手柄按键 / 摇杆 | `nav`（平地导航） | `climb`（视觉爬楼梯） | 触发前提与说明 |
| --- | --- | --- | --- |
| **`L1`** | 接管 Go2 并站立 + 自动收臂到 `HOME_ARM` → 进入 `READY` | 同左 | 需在 `WAIT` 阶段、摇杆回中，且机械臂已接管（`ready=true`） |
| **`Y`** | 正式启动平地导航（进入 `POLICY`） | 正式启动视觉爬楼梯（进入 `POLICY`） | 需在 `READY` 阶段、摇杆回中、机械臂已到 `HOME_ARM`（`< 0.15 rad`）；`climb` 还强制要求前向深度图鲜活（`< 0.5 s`） |
| **左摇杆前后 (`ly`)** | 前进 / 后退（最大 `±0.20 m/s`） | **忽略**（固定按 `--climb-speed` 匀速前爬） | `nav` 松开摇杆即原地稳停 |
| **左摇杆左右 (`lx`)** | 左右横移（最大 `±0.15 m/s`） | **忽略** | — |
| **右摇杆左右 (`rx`)** | 原地左右转向（最大 `±0.30 rad/s`） | **忽略** | — |
| **`L2` 或 `R2`** | **立即急停锁定（`FAULT`）** | **立即急停锁定（`FAULT`）** | HAL 切软阻尼（`kp=0, kd=2`），同时自动调用 `/follower/arm_controller/hold` 原地锁死机械臂 |
| **长按 `Start` 1.5 秒** | 故障后安全恢复 Go2 原生 Sport 并自动退出 | 同左 | 需在 `FAULT` 阶段，机身放平（倾角 `< 30°`）、四腿静止、摇杆回中且未按 `L2/R2` |

其他安全与外部控制话题：
- **技能收臂位 `HOME_ARM`**：`(0.0, 1.0, -1.2, 0.0, 0.2, 0.0)`（角度 `J1=0°, J2=+57.3°, J3=-68.8°, J4=0°, J5=+11.5°, J6=0°`），按 `L1` 后由控制器按 ≤ 25°/s 限速自动平滑收拢。
- **深度超时保护**：`climb` 运行中若前向深度图超过 `0.5 s` 未更新，立即触发 **`FAULT` 安全停机**（底盘软阻尼 + 机械臂原地锁死）。
- **调机身俯仰倾角与高度（仅 `nav` 及旧版 `run_base.py`）**：真机手柄摇杆仅映射三轴速度 `(vx, vy, wz)`；俯仰倾角与机身高度通过 `/locopilot/cmd_5d`（`std_msgs/Float64MultiArray`，格式 `[vx, vy, wz, pitch, height_offset]`，需 > 4 Hz 持续刷新，`0.25 s` 超时自动归零）下发，安全范围：`vx ∈ [-0.5, 0.5] m/s`、`vy ∈ [-0.25, 0.25] m/s`、`wz ∈ [-0.5, 0.5] rad/s`、`pitch ∈ [-0.30, +0.30] rad`（约 `±17°`）、`height_offset ∈ [-0.08, +0.05] m`（基准 `0.30 m`，即 `0.22 ~ 0.35 m`）。摇杆一推立即优先接管。
- **状态与位置导航话题**：`/skills/status`（JSON 实时状态）；`nav` 模式额外支持 `/skills/nav_goal`（`std_msgs/Float64MultiArray`，`[x, y[, yaw[, frame_code]]]`，`0=world, 1=robot`）。

### 急停/故障后安全恢复原生 Sport（免重启机器狗）

- **方式 A（遥控器一键恢复并退出）**：在 `FAULT` 阻尼锁定时，先人工确认机械臂安全并将机器狗四腿放平静止，随后**摇杆回中 + 长按宇树遥控器 `Start` 键 1.5 秒**。程序会同时校验 5 项安全门禁（处于 `FAULT`、摇杆回中且未按 `L2/R2`、机身倾角 `|roll| < 30°` 且 `|pitch| < 30°`、腿部静止 `max|dq| < 0.5 rad/s`、连续按住满 1.5 秒）；通过后自动停止 `managed_go2_hal`（确保 `/lowcmd` 归零）、调用 `restore_sport.py` 恢复原生 Sport（`normal`，**不自动发站立指令**），随后**自动干净退出**。退出后整台狗完全交还宇树原装遥控器（可用 `L2+A` 站起/趴下及所有原生控制）；需要再次跑策略时重新启动即可。
- **方式 B（命令行手动恢复）**：若控制器已退出，确认无任何 `/lowcmd` 发布者、机器狗放平且机械臂无干涉后执行：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/locomotion/restore_sport.py --interface eth1
```

---

## 备用模式：纯手动键盘控臂 / 旧版底盘分离模式

本仓库完整保留了原版 `go2_mobile_manipulator` 的纯手动机械臂键盘与旧版分离底盘脚本，用于单独调试机械臂、或“手动键盘挥臂 + 底盘盲走”抗扰动对照测试（**不要与 `skills/run_skill.py` 同时运行**）：

- **只手动控制机械臂**：先在终端 1 运行 `arm/run_executor.py --can can0`，再在终端 2 运行末端键盘或单关节键盘（二选一）：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/arm/keyboard_cartesian.py
# 或单关节键盘：
# python /workspace/go2_mobile_manipulator/arm/keyboard_joint.py
```

执行节点启动后只读，Enter 接管当前位置，R 明确申请复位/使能和轻微越界恢复（最多每轴 5°）。等中文界面显示“位置保持”后再运动。真正控制故障锁定在执行节点中，重启键盘不能解除，需要重启执行节点。

| 操作 | 末端键盘 | 单关节键盘 |
|---|---|---|
| 接管 / 继续 | Enter | Enter / E |
| 越界恢复 | R | R |
| 转底座 | A / D | 选中 J1 后 J / L |
| 前后 / 上下 | Q / E，W / S | — |
| J5 / J6 | J / L，U / O | 选关节后 J / L |
| 选择关节 / 步长 | — | 1～6；[ 0.2° / ] 0.5° |
| 六轴全零 Home | B | — |
| 取消并保持 | P | P |
| 快速停止并锁定 | 空格 | 空格 |
| 请求保持并退出 | X / Ctrl+C | X / Ctrl+C |

- **旧版底盘分离模式（只控狗腿，不发机械臂轨迹，可配合上方键盘同时挥臂）**：

```bash
source /workspace/go2_mobile_manipulator/env.sh
python /workspace/go2_mobile_manipulator/locomotion/run_base.py --interface eth1
```

旧版底盘手柄操作：先完成机械臂接管/恢复，再按 **`L1`** 准备（5 秒站立到 `READY`，准备 PD 60/5），摇杆回中按 **`Y`** 启动（默认策略 PD 20/1.5）；左摇杆前后 (`ly`, `±0.20 m/s`) / 左右 (`lx`, `±0.15 m/s`)、右摇杆左右 (`rx`, `±0.30 rad/s`) 控制速度；**`B`** 速度归零暂停（摇杆回中再按 `Y` 恢复）；**`L2/R2`** 软阻尼急停锁定；也支持通过 `/locopilot/cmd_5d` 下发 `[vx, vy, wz, pitch, height_offset]`（倾角与高度调节）。

## 文档与上游关系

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
