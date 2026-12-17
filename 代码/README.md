# GA-FDQN：Mega-LEO 星座频谱-波束联合选择的图注意力势博弈方法

> Graph-Attention Factorised DQN (GA-FDQN) — 基于势博弈的联合频谱 × 波束跳变分布式决策算法，面向 Mega-LEO 卫星星座场景。

## 一句话描述

本仓库实现了一个基于 **图注意力网络 (GAT) + 分解 Q 头 + 势函数奖励塑形** 的多智能体深度强化学习算法，将 LIMGM/GDQN (Li et al., TWC 2026) 从"仅选频"扩展为 **频谱 × 波束联合动作空间** 的马尔可夫势博弈，并通过利他系数 β 的分析刻画多稳态与振荡边界。

---

## 目录结构

```
code/
├── constellation.py        # Walker-delta 星座生成 & 轨道传播
├── interference_graph.py   # 干扰图构建（距离阈值 + 耦合系数）
├── env.py                  # Gym-like 多智能体环境（时隙同步）
├── gnn_dqn.py              # GA-FDQN 网络：GAT + Encoder + 分解 Q 头
├── run.py                  # 主训练/评估脚本（E1–E12 全部实验入口）
├── plot.py                 # CVPR 风格绘图工具
├── config.yaml             # 全局超参数配置
├── requirements.txt        # Python 依赖
└── README.md               # 本文件

stage_outputs/              # 实验结果输出目录（JSON + CSV + PNG）
figures/                    # 绘图输出目录
```

---

## 安装

```bash
# 建议使用 Python 3.10+ 的虚拟环境
pip install -r requirements.txt
```

依赖清单：
- `numpy>=1.24`
- `torch>=2.0`
- `matplotlib>=3.7`
- `seaborn>=0.12`
- `pyyaml>=6.0`

> **注意**：GAT 为自实现（见 `gnn_dqn.py`），不依赖 PyG。

---

## 一键复现

### 运行单个实验

```bash
# 主结果：3×3 星座累积满意度收敛曲线
python run.py --exp E1 --seed 0 --config config.yaml

# 主结果：5×5 星座
python run.py --exp E2 --seed 42 --config config.yaml

# β 敏感性曲线（扫描 β ∈ [0, 1.5]）
python run.py --exp E6 --seed 0 --config config.yaml

# 消融实验：无 GAT
python run.py --exp E8 --seed 0 --config config.yaml

# 多种子统计
python run.py --exp E12 --config config.yaml
```

### 运行全部实验 (E1–E12)

```bash
for exp in E1 E2 E3 E4 E5 E6 E7 E8 E9 E10 E11 E12; do
  python run.py --exp $exp --seed 0 --config config.yaml
done
```

### 生成论文图表

```bash
python plot.py --results stage_outputs --output figures
```

---

## 随机种子说明

所有实验使用 **5 个随机种子** 以保证统计显著性：

| 种子编号 | 值  |
|---------|-----|
| seed 0  | 0   |
| seed 1  | 1   |
| seed 2  | 2   |
| seed 3  | 3   |
| seed 4  | 4   |

通过 `--seed` 参数覆盖默认种子。种子同时控制 Python `random`、NumPy、PyTorch 的 RNG。

---

## 结果输出位置

所有实验结果保存在 `stage_outputs/` 目录：

| 文件 | 说明 |
|------|------|
| `E1_results.json` | 实验 E1 的完整结果（各方法的满意度序列、最终值等） |
| `E1_convergence.csv` | E1 各方法的逐步满意度曲线（可用绘图工具直接读取） |
| `E6_results.json` | β 扫描结果 |
| `E12_results.json` | 多种子统计（均值 ± 标准差） |
| `stage5_results.md` | 汇总表 |

论文图表 PNG 输出在 `figures/` 目录。

---

## 实验矩阵

| 编号 | 实验名称 | 星座 | 核心指标 |
|------|---------|------|---------|
| E1 | 主结果：收敛曲线 | 3×3 | 累积 U_mean |
| E2 | 主结果：收敛曲线 | 5×5 | 累积 U_mean |
| E3 | 收敛迭代数对比 | 3×3/5×5 | T_conv |
| E4 | 与最优差距 % | 3×3 | Δ_opt |
| E5 | 通信开销统计 | 3×3/5×5 | KB/sat/slot |
| E6 | β 敏感性 | 3×3 | U_mean(β) |
| E7 | β 敏感性 | 5×5 | U_mean(β) |
| E8–E11 | 消融实验 | 3×3 | 各组件增益 |
| E12 | 多种子箱线图 | 3×3/5×5 | 均值±95% CI |

---

## 论文链接

> *（投稿后填写 arXiv / DOI 链接）*

---

## 引用

如本仓库对您的研究有所帮助，请引用我们的论文：

```bibtex
@inproceedings{TODO2026gafdqn,
  title     = {Graph-Attention Factorised DQN for Joint Spectrum-Beam Selection
               in Mega-LEO Constellations: A Potential Game Approach},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2026},
}
```

---

## 许可

本项目为课程作业，代码仅供学术复现与参考。
