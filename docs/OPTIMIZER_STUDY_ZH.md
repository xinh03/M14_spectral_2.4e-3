# M14 优化器研究：Muon / Block-Normalized Adam / Spectral / RMS

日期：2026-12-07  
任务：M12 `sequence_cluster_cold` cold-start benchmark

## 1. 依据论文

| 论文 | arXiv | 用到的内容 |
|---|---|---|
| Manolache & Niepert, *Equivariance Breaks the Learning Rate* | 2609.08381 | 4.1 节 block normalization；Appendix A Schatten-16 谱范数估计；Appendix B Algorithm 1 |
| Stupariu & Manolache, *How the Optimizer Shapes Learned Solutions in Equivariant Neural Networks* | 2605.27662 | Muon vs Adam 的结论与 Muon 设定（momentum 0.95、5 次 Newton-Schulz） |

PDF 保存在 `/tmp/papers_optimizers/`。

## 2. 更新规则

记 Adam 的偏差修正矩为 `m_hat, v_hat`，提议更新为

```
U = m_hat / (sqrt(v_hat) + eps)
```

论文的 block normalization 为

```
ΔW_block = -lr * U_block / ||U_block||_*
```

其中 `||·||_*` 可取：

- **Spectral**：最大奇异值。M14 没有 irrep block，按论文 Appendix A 用
  `B = U Uᵀ`（或 `UᵀU` 取更小者）的 Schatten-16 估计
  `σ_hat = ||B^4||_F^(1/8)`，两次矩阵乘法，不用 SVD。
- **RMS**：`||U||_F / sqrt(mn)`，令块内元素 RMS 等于学习率。

**Muon**：2-D 权重用动量缓冲 + 5 次 Newton-Schulz 极分解

```
M ← β M + (1-β) g
ΔW = -lr * NS5(M) * sqrt(max(1, rows/cols))
```

非 2-D 参数（bias、norm、scale）仍用 AdamW。

## 3. 在 M14 上的适配

M14 不是 e3nn 等变网络，没有 irrep block。实现把每个 2-D 权重按输出维切成
`block_rows=64` 的行块，逐块归一化，保持论文规则“每个非零块更新的范数等于
学习率”；`--block-rows 0` 表示整层作为一个块。

代码：`m13-m14-reproduction/bioisostere-m14/src/bioisostere_pipeline/optimizers.py`  
入口：`train_m8_bidirectional_fragment.py --optimizer {adamw,muon,block_adam_spectral,block_adam_rms}`  
runner：`scripts/coldstart/run_ot_m14.sh`（`OPTIMIZER`、`OPTIMIZER_LR_SCALE`、`LR`）

### 学习率缩放

三种更新都按“每元素更新 RMS ≈ AdamW”对齐，便于同一 `--lr 3e-4` 比较：

| optimizer | 默认 `optimizer_lr_scale` | 实际 lr |
|---|---:|---:|
| adamw | 1 | 3e-4 |
| muon | 30 | 9e-3 |
| block_adam_spectral | 8 (`sqrt(64)`) | 2.4e-3 |
| block_adam_rms | 1 | 3e-4 |

可用 `OPTIMIZER_LR_SCALE` 覆盖。这是首轮设定，不是逐优化器调参后的最优值。

## 4. 实验矩阵（seeds 42 / 1234）

| task | 说明 | optimizer |
|---|---|---|
| hybrid | M14-hop+LigUnity+Contact-MDN | muon / block_adam_spectral / block_adam_rms |
| baseline | 纯 M14-B5 对照 | muon / block_adam_spectral / block_adam_rms |

AdamW 对照使用仓库中已有的 M14 训练结果，不重复跑。

- 每 GPU 顺序跑 6 个 run，两张卡并行
- batch ladder：4096 → 3072 → 2048（b4096 在此模型上峰值 reserved ≈ 78.2 GiB）
- 80 epochs，validation 选 best，最后 `evaluate_ot_m14.py` 在 cold 上评估
- 结果：`repro-m14/train/m14-b5-{hybrid,baseline}-seed{42,1234}-e80-{optimizer}[-hopmorgan-ligunity-contactmdn]-b{batch}/eval_test/{full116,cold73,strict}`
- 日志：`experiments/contact_mdn/logs/opt_study_20261207/`

## 5. 备注

- 启动前重建了 Contact-MDN 缓存：train 来自 `/tmp/pbc_work/train`（269 个 target 有缓存），
  cold 来自 `/tmp/pbc_work_tb/cold_test`（60 个 target 有缓存）。
- 为腾出两张卡，LigUnity S1c/S1d resume-to-31k 队列已暂停；checkpoint 保存在
  `repro-m14/train/ligunity_s1*_seed*/ckpt/checkpoint_last.pt`，可随时用
  `repro-m14/scripts/queue_ligunity_resume_31k.sh` 继续。
