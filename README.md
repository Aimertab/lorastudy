# NaVILA 重置重写 LoRA 实验

单卡 A6000 上的小规模 R2R-CE 实验。比较原版 NaVILA、原始数据 LoRA、重置重写 LoRA，以及让模型自主判断子目标完成并生成新指令的联合 LoRA。另设两组使用相同上帝视角触发规则的对照。

[实验思路与实际操作](docs/experiment-process.txt) · [固定训练与验证名单](cohorts.json) · [数据质检汇总](results/data-coverage.json) · [显存实测](results/memory-probe.json) · [评测快照](results/evaluation-snapshot.json)

## 运行入口

1. `prepare.py` 固定抽样并回放 GT，`rewrite.py` 使用本地视觉模型改写剩余任务，`route_audit.py` 核对动作和路线条件。
2. `export.py` 导出保持相同决策时刻及动作标签的原始和重写样本，`joint.py` 追加完成事件，并为规划、执行和重写分别构造 Prompt。
3. `run_joint_review.sh` 生成 20 对抽检样本并做显存小测。正式流程用已审核数据的指纹校验开训确认。
4. `formal_run.py` 调用 `run_study.sh` 串行运行各阶段，跳过已有结果并从保存的训练检查点续跑。完成后 `compare.py` 汇总完整的配对结果。
5. `evaluate.py` 运行 Habitat 闭环评测。联合组的 GT 诊断在回合结束后计算。触发偏差使用句子与 GT 回放对齐的代理节点。

## 复现依赖

这是实际服务器代码快照。脚本中的绝对路径反映实验运行环境，迁移时需要对齐路径和依赖。仓库包含代码、固定抽样名单及汇总结果。模型权重、Matterport 场景、RGB 帧、原始数据和逐轨迹运行文件在实验服务器上。

| 依赖 | 本次版本或用途 |
| --- | --- |
| NaVILA | `76b98f233dd0fff05dfcd69435eec6740febff9d`；服务器差异见 [兼容性补丁](patches/navila-local-compat.patch) |
| VLN-CE | `729d141b2ee10628061ada74dd3a5b9f70faeba5`；使用 R2R_VLNCE_v1-3_preprocessed 和 Habitat 0.3.3 |
| Aimertab/experiment-workspace | `d327b165b8967831f360d3f622bb350e71d0dee4`；提供 Habitat 适配、NaVILA 基线策略及 Qwen 教师服务。访问依赖该仓库的权限 |
| FG-R2R | 用支持仓库的 `scripts/build_subgoal_truth.py` 生成 `train_truth/truth.jsonl` |
| 检查点 | NaVILA-Llama3-8B-8f；另用本地 Qwen3.5-9B 进行离线重写与复核 |

作业在服务器上通过共享 GPU 锁串行执行。正式结果以六组完整配对文件为准，评测快照中未满 150 回合的组仍为进行中。Qwen4B 文件是保留的独立原型，正式对照只使用 NaVILA。
