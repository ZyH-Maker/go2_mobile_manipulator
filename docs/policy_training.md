# 底盘策略训练与部署

当前标准 PiPER 训练与完整 sim2sim 操作说明位于独立训练仓库 [WM4N-Group/go2-piper-RL-Sim2Sim2Real (`zyh`)](https://github.com/WM4N-Group/go2-piper-RL-Sim2Sim2Real/tree/zyh)（包含机器人资产生成、碰撞与臂轨迹、Flat/Rough 训练、验证、导出和 MuJoCo/Isaac Lab sim2sim）。本仓库的 `third_party/locomotion_policy/` 仅保留真机部署所需的契约校验与 MuJoCo 运动学模型文件。

本次重构已替换旧训练环境，旧 `Locomomanipulation-Go2-*` 任务名不再注册。新任务为：

- `Go2-Piper-Standard-Flat-v0`
- `Go2-Piper-Standard-Rough-v0`

两者均为无视觉的 12 维腿部策略，跟踪 `vx、vy、wz、pitch、高度偏移`，在标准 PiPER 运动和负载扰动下训练。新策略需要重新训练；模型、默认姿态和 pitch 语义发生变化，不能把旧权重直接视作新任务策略。

## 与当前真机入口的关系

当前默认真机入口（`locomotion/run_base.py` 与 `locomotion/base_controller.py`）已通过 `locomotion/policy_adapter.py` 切换至标准 PiPER 策略 `models/policies/go2_piper_hip095`（同步自 `WM4N-Group/go2-piper-RL-Sim2Sim2Real` 的 `zyh` 分支 commit `58614567b2467559aaddd147713a99074e065c5f`）：

- 策略契约：`go2-standard-piper-legacy7999-timing-com-height-v5`（严格按 `policy_contract.json` 校验模型哈希与观测/动作 ABI）。
- 运动学与观测适配：使用 `third_party/locomotion_policy/sim2sim/assets/scene_flat.xml` 与 `refresh_base_state()` 计算基座刚体质心系线速度（`root_rigid_body_com_in_base_link_axes`），自动完成 DLS2 分腿序与策略分关节序的双向重排、按执行器名映射力矩上限、以及五维指令限速（`[vx, vy, wz, pitch, height_offset]`）。
- 验证边界：ONNX/JIT 导出最大误差 `4.29e-6`，MuJoCo 平地 10 项测试全部通过（10/10）；MuJoCo Rough 地形测试在第 13.2 s 存在 `FR_calf` 接触；真机尚未完成实车验收，建议首次真机测试在平地低速逐步验证。

旧版 Piper L 权重目录（`arm_moving_clock` / `arm_fixed`）已从 `models/policies/` 移除。

## 上游来源

- [locomanipulation-teleop-isaaclab](https://github.com/Giovadess/locomanipulation-teleop-isaaclab)：本地训练代码基础；锁定来源版本 `4f735d06848d3230055832f260d73e9f90133186`。
- [LocoPilot](https://github.com/iit-DLSLab/LocoPilot)：遥操作、相机和部署集成参考；锁定版本 `93c48fc3ff12de4ee5b96b7d64644454ea7b0d48`。
- [trash-collection-isaaclab](https://github.com/iit-DLSLab/trash-collection-isaaclab)：后续冻结腿部策略、训练操作高层的结构参考，使用 Aliengo＋Z1，未直接移植其任务或权重。

来源清单见 [source_versions.json](../third_party/source_versions.json)，许可证和本地改动见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。
