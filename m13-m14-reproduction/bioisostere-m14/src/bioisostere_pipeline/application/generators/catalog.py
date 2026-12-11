from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from ..settings import PROJECT_ROOT


RESEARCH_ROOT = PROJECT_ROOT / "research/m12-baseline-mmp-benchmark"
CODE_ROOT = RESEARCH_ROOT / "03_code"
DATA_ROOT = RESEARCH_ROOT / "04_data/generation_smoke"


@dataclass(frozen=True)
class GeneratorSpec:
    id: str
    name: str
    family_zh: str
    summary_zh: str
    strengths_zh: tuple[str, ...]
    limitations_zh: tuple[str, ...]
    compute_zh: str
    scope: str
    assets: tuple[Path, ...]
    default_selected: bool = False
    requires_site: bool = False
    timeout_seconds: int = 180

    def status(self) -> dict:
        missing = [str(path) for path in self.assets if not path.exists()]
        payload = asdict(self)
        payload["strengths_zh"] = list(self.strengths_zh)
        payload["limitations_zh"] = list(self.limitations_zh)
        payload["assets"] = [str(path) for path in self.assets]
        payload["available"] = not missing
        payload["missing_assets"] = missing
        payload["status"] = "ready" if not missing else "missing_assets"
        return payload


GENERATOR_CATALOG: tuple[GeneratorSpec, ...] = (
    GeneratorSpec(
        id="mmpdb", name="mmpdb", family_zh="经验 MMP 变换",
        summary_zh="在 M12 训练子集构建的 matched-pair 数据库中检索可作用于当前结构的实证变换。",
        strengths_zh=("结果可追溯到训练集变换", "CPU 推理快", "天然适合单点 MMP 与 M12"),
        limitations_zh=("受本地训练子集覆盖限制", "高频变换不等于当前靶点有效"),
        compute_zh="CPU · 本地 221 MB MMP 数据库", scope="general_molecule",
        assets=(CODE_ROOT / "vendor/mmpdb", DATA_ROOT / "train_molecules.mmpdb"),
        default_selected=True, timeout_seconds=45,
    ),
    GeneratorSpec(
        id="crem", name="CReM", family_zh="上下文感知片段枚举",
        summary_zh="从训练分子提取的片段环境数据库中，在相似局部上下文内进行受控突变。",
        strengths_zh=("保留局部化学环境", "可控制片段尺寸变化", "CPU 响应快"),
        limitations_zh=("依赖训练片段库覆盖", "枚举分数不是活性预测"),
        compute_zh="CPU · 1,065,290 个 radius-3 片段环境", scope="general_molecule",
        assets=(CODE_ROOT / "vendor/crem", DATA_ROOT / "train_molecules.crem.db"),
        default_selected=True, timeout_seconds=45,
    ),
    GeneratorSpec(
        id="deepbioisostere", name="DeepBioisostere", family_zh="性质条件深度生成",
        summary_zh="学习离去片段和插入片段分布，并按分子量与 logP 条件采样电子等排替换。",
        strengths_zh=("可探索训练规则之外的组合", "明确输出离去/插入片段", "支持性质条件"),
        limitations_zh=("不是靶点活性条件模型", "首次加载较慢并优先需要 GPU", "预训练重叠尚未独立审计"),
        compute_zh="GPU 优先 / CPU 回退 · 官方 logP+MW 权重", scope="general_molecule",
        assets=(CODE_ROOT / "vendor/deepbioisostere/model_save/DeepBioisostere_logp_mw.pt", CODE_ROOT / "vendor/deepbioisostere/fragment_library/frag_features.pkl", CODE_ROOT / "vendor/deepbioisostere/fragment_library/fragment_library.csv"),
        timeout_seconds=300,
    ),
    GeneratorSpec(
        id="mmpt_m2m", name="MMPT MMP-M2M", family_zh="Transformer 类似物设计",
        summary_zh="使用 Merck MMPT 的 MMP-M2M checkpoint，由源分子直接生成 matched-pair 风格类似物。",
        strengths_zh=("整分子到整分子生成", "beam 分数可用于模型内排序", "适合快速 analog ideation"),
        limitations_zh=("生成分数不是活性或成功率", "约 0.9 GB 权重，首次加载较慢", "预训练重叠尚未独立审计"),
        compute_zh="GPU 优先 / CPU 回退 · 本地官方 checkpoint", scope="general_molecule",
        assets=(CODE_ROOT / "vendor_models/mmpt/MMP_M2M/model.safetensors",), timeout_seconds=300,
    ),
    GeneratorSpec(
        id="nebula", name="NeBULA（开放子集）", family_zh="人工整理 SMIRKS",
        summary_zh="应用 NeBULA 官方开放的 Fsp3-rich 生物电子等排反应子集生成结构。",
        strengths_zh=("规则透明", "偏向提高三维度与 Fsp3", "无需模型权重"),
        limitations_zh=("只是开放子集，不是完整 NeBULA Web 数据库", "部分反应会产生非单点 MMP，平台会过滤"),
        compute_zh="CPU · 18,736 条开放 SMIRKS", scope="general_molecule",
        assets=(CODE_ROOT / "vendor/nebula/Reaction_Fsp3-rich.csv",), timeout_seconds=90,
    ),
    GeneratorSpec(
        id="sensaas", name="SENSAAS-Bioisostere", family_zh="3D 形状/药效团 scaffold hopping",
        summary_zh="对用户选定片段进行 3D 片段库筛选、重建和形状/药效团对齐，用于 scaffold hopping。",
        strengths_zh=("显式利用三维形状和药效团颜色", "适合核心骨架跃迁", "输出 SENSAAS 相似度"),
        limitations_zh=("必须先选择替换位点", "完整库约每 500 片段一小时，网页按候选上限截取官方 test 库", "不等同于全 M12 基准生成器"),
        compute_zh="CPU · Open3D · 官方 test fragment library 交互子集", scope="selected_site_3d", requires_site=True,
        assets=(CODE_ROOT / "vendor/sensaas_bioisostere/sensaas-bioisostere.pl", CODE_ROOT / "vendor/sensaas_bioisostere/db/test.sdf", CODE_ROOT / "envs/sensaas_open3d/open3d"),
        timeout_seconds=300,
    ),
)


def generator_catalog() -> list[dict]:
    return [spec.status() for spec in GENERATOR_CATALOG]


def get_generator_spec(model_id: str) -> GeneratorSpec:
    for spec in GENERATOR_CATALOG:
        if spec.id == model_id:
            return spec
    raise KeyError(model_id)
