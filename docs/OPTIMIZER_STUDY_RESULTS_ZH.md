# M14 优化器研究：cold 结果（第一阶段）

日期：2026-12-09  
评估：M12 `sequence_cluster_cold`，cold-116 子集（12,508 行），`best.pt`  
指标：R² / MAE / Spearman / anchor NDCG@3 / NDCG lift / 5-class macro-AUROC

## 1. M14-hop+LigUnity+Contact-MDN（hybrid）

| optimizer | seed | R² | MAE | Spearman | NDCG@3 | lift | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW（已有对照） | 42 | −0.0126 | 0.5129 | 0.2586 | 0.6220 | +0.0559 | 0.6146 |
| AdamW（已有对照） | 1234 | −0.0164 | 0.5153 | 0.2717 | 0.6479 | +0.0831 | 0.6214 |
| Muon, lr 9e-3（best ep9–10） | 42 | **+0.0637** | 0.4939 | 0.2342 | 0.6425 | +0.0774 | 0.6250 |
| Muon, lr 9e-3（best ep9–10） | 1234 | **+0.1284** | 0.4737 | 0.3299 | 0.6804 | **+0.1166** | **0.6505** |
| Spectral, lr 2.4e-3（80 ep） | 42 | +0.0150 | 0.5045 | 0.3420 | 0.6280 | +0.0626 | 0.6398 |
| Spectral, lr 2.4e-3（80 ep） | 1234 | +0.0474 | 0.4949 | 0.3144 | 0.6637 | +0.0949 | 0.6343 |
| RMS, lr 3e-4（发散） | 42/1234 | ≈0 | 0.4894 | NaN | 0.567 | ≈0 | 0.500 |

## 2. 纯 M14-B5（baseline 对照）

| optimizer | seed | R² | MAE | Spearman | NDCG@3 | lift | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muon, lr 9e-3（best ep8–9） | 42 | −0.1894 | 0.5459 | 0.1362 | 0.5785 | +0.0114 | 0.5506 |
| Muon, lr 9e-3（best ep8–9） | 1234 | −0.1365 | 0.5318 | 0.1237 | 0.5722 | +0.0057 | 0.5547 |
| Spectral, lr 2.4e-3（80 ep） | 42 | −0.1812 | 0.5470 | 0.1531 | 0.5918 | +0.0276 | 0.5665 |
| Spectral, lr 2.4e-3（80 ep） | 1234 | −0.1121 | 0.5294 | 0.1742 | 0.6080 | +0.0404 | 0.5774 |
| RMS, lr 3e-4（发散） | 42/1234 | ≈0 | 0.4894 | NaN | 0.565 | ≈0 | 0.500 |

## 3. 观察

1. **Spectral 稳定**：80 epoch 全程收敛，验证 R² 0.83–0.86；cold R² 从 AdamW 的 −0.01 提升到 +0.015/+0.047，AUROC 0.634–0.640，Spearman 最高（0.31–0.34）。
2. **Muon 学得最快但 lr 偏高**：前 10 epoch 验证 R² 达 0.60，之后 loss 爆炸、模型坍缩为常数。即使只取发散前最好的 checkpoint，cold R²（+0.064/+0.128）、lift（+0.077/+0.117）、AUROC（0.625/0.651）已全面超过 AdamW 和 80-epoch Spectral。
3. **RMS 归一化最激进**：把每个 64 行 block 的元素 RMS 强制设为 lr，对低秩 block 的放大倍数远大于 Spectral；lr 3e-4 在第 1 个 epoch 就发散。需要更低学习率。
4. **纯 M14 对照**：三种优化器 cold lift 都很小（+0.006～+0.040），说明收益主要来自 hop+LigUnity+Contact-MDN 特征与优化器的组合，而非优化器单独作用。

## 4. 第二阶段（进行中）

| optimizer | lr scale | 实际 lr | 目的 |
|---|---:|---:|---|
| Muon | 10 | 3e-3 | 稳定跑满 80 epoch |
| RMS | 0.1 | 3e-5 | 避免 block 放大导致发散 |

任务/seed：hybrid 与 baseline × seed 42/1234，共 8 个 run，两卡并行，全部完成 80/80 epoch。  
输出：`repro-m14/train/m14-b5-{hybrid,baseline}-seed{42,1234}-e80-{muon-lr10,block_adam_rms-lr01}[-hopmorgan-ligunity-contactmdn]-b4096`  
日志：`experiments/contact_mdn/logs/opt_study2_20261209/`

### 第二阶段 cold 结果（cold-116，mean±sd）

| task | optimizer | R² | MAE | Spearman | NDCG@3 | lift | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| hybrid | Muon 3e-3 | +0.0065 ± 0.0157 | 0.5066 | 0.2437 | 0.6367 | +0.0682 | 0.6126 |
| hybrid | RMS 3e-5 | −0.0985 ± 0.0329 | 0.5369 | 0.2018 | 0.6221 | +0.0552 | 0.5961 |
| baseline | Muon 3e-3 | −0.1382 ± 0.0510 | 0.5411 | 0.1433 | 0.6038 | +0.0381 | 0.5607 |
| baseline | RMS 3e-5 | −0.2300 ± 0.0050 | 0.5540 | 0.1686 | 0.6183 | +0.0518 | 0.5683 |

### 关键结论

1. **Muon 9e-3 的高 cold 指标是 early-checkpoint 假象**：稳定训练到 80 epoch 后（lr 3e-3），hybrid cold lift 从 +0.097 回落到 +0.068，与 AdamW 的 +0.070 基本持平。晚 period 的 validation R² 达 0.90+，但 cold 迁移反而下降。
2. **Spectral 仍是最稳的 cold 优化器**：hybrid lift +0.079、AUROC 0.637、Spearman 0.328，各项均为稳定训练下的最优。
3. **低学习率 RMS 可用但偏弱**：hybrid 全面低于 AdamW/Spectral；baseline 上 lift +0.052 反而是四种里最高，但 R² −0.23。
4. baseline 任务上 Muon 3e-3 的 lift（+0.038）高于 AdamW（+0.025），说明 Muon 在弱特征模型上仍有一点排序增益。

完整 16 项指标见 `OPTIMIZER_STUDY_FULL_METRICS_ZH.md`。
