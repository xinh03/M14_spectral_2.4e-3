# `coldstart.ot` — 最优传输交互模块

纯 PyTorch（无 POT/geomloss 依赖）的 log-domain Sinkhorn 与两个
drop-in 交叉注意力块。方法调研与设计见
`docs/ot_cross_attention_survey_zh.md`。

## 文件

| 文件 | 内容 |
|---|---|
| `sinkhorn.py` | `sinkhorn_log(cost, epsilon, iterations, query_mask, key_mask, unbalanced, rho, normalize_rows)`：masked 平衡/非平衡熵正则 OT |
| `attention.py` | `TransportAttention`、`OTTransportAttentionBlock`（替换）、`HybridOTCrossAttentionBlock`（零初始化门控并联）、`make_cross_block` |

接口与项目原有 `PreLNCrossAttentionBlock` 一致：

```python
block(query[B, Tq, D], context[B, Tc, D], context_mask[B, Tc],
      query_mask[B, Tq] | None) -> [B, Tq, D]
```

## 接入

- V5：`models/cross_attention_v3.py` 的 `MoleculeCrossEncoder`；
  config key `model.interaction_module ∈ {attention, ot_replace, ot_hybrid}`。
- M14-B5：`modeling/bidirectional_fragment_model.py` 的
  `BidirectionalMoleculeProteinLayer`；训练 CLI
  `--interaction-module {attention, ot_replace, ot_hybrid}`。
  M14 通过 `modeling/ot_cross_attention.py` 用 importlib 加载本包
  （避免两个 `bioisostere_pipeline` 包命名冲突）。

## 关键默认

- `epsilon=0.1`、`iterations=20`、cosine cost、`temperature=1.0`；
- 输出计划做行归一，保持与 softmax 注意力同量级；
- cost 与 Sinkhorn 强制 fp32，可在 bf16 autocast 下使用；
- padding 侧显式置零；空侧返回全零，不产生 NaN；
- `ot_hybrid` 的 `transport_gate` 初始为 0，初始化时严格等于基线。

## 运行

```bash
# 单测
PYTHONPATH=src .venv-model/bin/python -m pytest -q tests/coldstart/test_ot_*.py

# V5 smoke（只验证前后向/反称/零初始化）
PYTHONPATH=src .venv-model/bin/python -m bioisostere_pipeline.coldstart.experiments.cli \
  smoke --config configs/coldstart/transmmp_v5_ot_m12.json --rows 128 --steps 5 \
  --override '{"training.device":"cpu"}'

# 队列（训练 + validation；不读 test）
setsid nohup bash scripts/coldstart/queue_ot_cross.sh \
  >> coldstart-m12/runs/ot_cross/queue.log 2>&1 < /dev/null &

# 预注册的 cold-test 一次性读取
AUTHORIZE_FINAL=1 bash scripts/coldstart/final_eval_ot.sh
```

状态：`coldstart-m12/runs/ot_cross/QUEUE_STATUS.md`；
汇总：`scripts/coldstart/summarize_ot_cross.py`。
