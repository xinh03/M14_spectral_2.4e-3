# M14 Spectral 2.4e-3（block_adam_spectral）

- 模型：`M14 + OT_HYBRID + hop/MORGAN + Uni-Mol branch（LigUnity 特征）+ contactMDN`
- 说明：代码中的 `ligunity_*` 变量和 `USE_LIGUNITY` 开关为兼容已有 checkpoint/config 保留；模型结构中的该分支统一称为 Uni-Mol branch。
- optimizer：`block_adam_spectral`，`LR=3e-4`，默认 `optimizer_lr_scale=8` → effective 2.4e-3
- 入口：`train_m13_probabilistic.py` / `train_m8_bidirectional_fragment.py`
- optimizer：`src/bioisostere_pipeline/optimizers.py` (`block_adam_spectral`)
- 参考 recipe：`run_config.txt`（seed 42, b4096, 80 epoch）

## 训练示例

```bash
cd <bundle-root>
BATCH_SIZE=4096 OPTIMIZER=block_adam_spectral LR=3e-4 USE_HOP_MORGAN=1 USE_LIGUNITY=1 USE_CONTACT_MDN=1 CONTACT_AUX_WEIGHT=0.05 CONTACT_CACHE=/path/to/contact_cache/train bash scripts/coldstart/run_ot_m14.sh hybrid 42
```

默认 `optimizer_lr_scale=8` 来自 `optimizers.py`；如需覆盖，设置
`OPTIMIZER_LR_SCALE=...`。本包不包含权重、数据和 contact cache。
