# 实验室随机起点与无编号语言实验

在 czy 主机上从头训练。原 drone_lab.yaml 和已有权重不参与新训练。

```bash
conda activate grad_nav
cd ~/Bin_SR/uav_paper
bash tools/lab_random.sh train --seed 0
```

默认使用 12 个并行环境训练 1000 轮。新配置为 examples/cfg/gradnav_vla_moe/drone_lab_random.yaml。日志及权重保存在 examples/logs/gradnav_lab_random/uav_scene_01/ 下的时间戳目录。

## 评测

```bash
conda activate grad_nav
cd ~/Bin_SR/uav_paper
bash tools/lab_random.sh test all --seed 42
bash tools/lab_random.sh test 2 --seed 42 --lab-fixed-start --lab-split train
```

默认加载新日志目录下修改时间最新的 best_policy.pt，若不存在会退出。可通过 CKPT 指定来自自己训练的可信完整模型。脚本为兼容完整模型反序列化，仅在测试子进程设置 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1。请勿加载不可信权重。

- all 依次运行三个独立进程。0、1、2 分别为左、中、右。相同 seed 共用起点和句式索引。默认 seed 为 0，重复测试请主动更换 seed。
- 默认随机起点、heldout 保留句式。--lab-fixed-start 切换至 (-3,0,1) 和 0 度。--lab-split train 使用训练句式。测试实际姿态和指令请查看 task_overview.txt。控制台末尾可能显示自动重置后的下个起点。
- 新视频在 examples/outputs/drone_lab_random/TaskAwareMoEActor/uav_scene_01/NLP/。训练结束时自动评估仍沿用训练分布，请另用 test 评测保留指令。
- 手动选取已完成两轮启动检查的权重可用下方命令。该文件仅供流程验证。

```bash
CKPT=examples/logs/lab_random_smoke/uav_scene_01/12-25-2026-11-31-41/final_policy.pt bash tools/lab_random.sh test 2 --seed 42
```

## 实验设计

- 位置和偏航由独立随机数流生成，范围见 LAB_EPISODES。使用米制点云验证三条候选路线，将采样位置连接到指定入口、出口和悬停点，插值为 20 个参考点。每次重置刷新文本及历史观测。stochastic_env 保持 false，避免再叠加原环境的随机扰动。
- 每条路线 8 条训练句式、3 条保留句式，见 envs/lab_episodes.py。路线编号只供内部索引、统计和选择测试任务。送入 CLIP 的文本无任务编号。保留集检验同一任务的新表达，不检验陌生目标或新场景。
- 默认关闭速度、偏航和横向纠偏辅助。0.80 m/s 只用于训练超速惩罚。模拟器仍用场景坐标产生奖励和判定成功。与原版本比较时，固定种子、辅助开关和权重选择标准。若要分离变量影响，须另做单变量消融，不能把新版与旧版差异全部归因于语言。
- 运行 python tools/check_lab_episodes.py 和 python tools/check_lab_tasks.py 检查重置、指令及成功判定逻辑。修改木箱布局或目标后应重新标定参考路径并检查净距。
