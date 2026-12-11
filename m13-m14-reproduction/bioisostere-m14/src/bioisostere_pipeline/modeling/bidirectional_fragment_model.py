"""M8：逐层双向分子—蛋白交互、graph→atom 广播与 fragment 原子预测。"""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .contact_mdn import ContactMDNBranch
from .context_anp import ContextANPBranch
from .cross_attention_model import (
    MaskedAttentionPool,
    PreLNCrossAttentionBlock,
    ProteinPerceiver,
    _require_nonempty_mask,
    make_cross_block,
)
from .endpoint_tasks import EndpointAwareGaussianHead, EndpointAwareOrdinalResidualHead
from .models import DirectionalAntisymmetricHead, MultitaskOutput
from .pocket_contact import PocketContactEncoder


class PSICHICSideAdapter(nn.Module):
    """Ligand-conditioned PSICHIC protein feature -> per-side atom bias.

    The final projection is zero-initialised, so adding this branch starts as
    an exact no-op and can only be learned into the model.
    """

    def __init__(self, input_dim: int = 200, dimension: int = 384, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, dimension),
        )
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.encoder(inputs)


class LigUnitySideAdapter(nn.Module):
    """LigUnity ESM2+UniMol protein/ligand embeddings -> per-side bias.

    Inputs are the released ``protein_ranking`` branch's L2-normalized 128-d
    protein and ligand embeddings.  The elementwise product and cosine are
    included so the adapter can represent the same protein-ligand interaction
    that LigUnity scores, not just two independent additive terms.  The final
    projection is zero-initialised, so adding this branch starts as an exact
    no-op.
    """

    def __init__(
        self,
        input_dim: int = 128,
        hidden: int = 64,
        dimension: int = 384,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim * 3 + 1),
            nn.Linear(input_dim * 3 + 1, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
        )
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, protein: Tensor, ligand: Tensor) -> Tensor:
        product = protein * ligand
        cosine = product.sum(dim=-1, keepdim=True)
        return self.encoder(torch.cat([protein, ligand, product, cosine], dim=-1))


class PocketPhysEncoder(nn.Module):
    """12-d pocket physical statistics -> 8-d bottleneck -> model dimension.

    The final projection is zero-initialised so adding this branch cannot
    change the M14-B5 baseline at initialisation.
    """

    def __init__(
        self,
        input_dim: int = 12,
        bottleneck: int = 8,
        dimension: int = 384,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, dimension),
        )
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, values: Tensor) -> Tensor:
        return self.encoder(values)


class BondAwareAtomMPNN(nn.Module):
    """在 padded atom token 上执行按键类型调制的均值消息传递。"""

    def __init__(self, dimension: int = 384, dropout: float = 0.1):
        super().__init__()
        self.atom_norm = nn.LayerNorm(dimension)
        self.bond_type_embedding = nn.Embedding(4, dimension)
        self.bond_direction_embedding = nn.Embedding(3, dimension)
        self.message = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, dimension),
        )
        self.update_norm = nn.LayerNorm(dimension * 2)
        self.update = nn.Sequential(
            nn.Linear(dimension * 2, dimension * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension * 2, dimension),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        atoms: Tensor,
        atom_mask: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
    ) -> Tensor:
        if atoms.ndim != 3 or atom_mask.shape != atoms.shape[:2]:
            raise ValueError("atoms/atom_mask 形状不一致")
        if edge_index.shape[0] != 2 or edge_attr.shape != (edge_index.shape[1], 2):
            raise ValueError("edge_index/edge_attr 形状不一致")
        batch, length, dimension = atoms.shape
        normalized = self.atom_norm(atoms).reshape(batch * length, dimension)
        aggregated = torch.zeros_like(normalized)
        degree = torch.zeros((batch * length, 1), device=atoms.device, dtype=atoms.dtype)
        if edge_index.shape[1]:
            source, destination = edge_index[0].long(), edge_index[1].long()
            if int(edge_index.max()) >= batch * length or int(edge_index.min()) < 0:
                raise ValueError("edge_index 超过 padded atom 范围")
            edge_hidden = (
                self.bond_type_embedding(edge_attr[:, 0].long())
                + self.bond_direction_embedding(edge_attr[:, 1].long())
            ).to(dtype=atoms.dtype)
            # autocast 下 Linear 可输出 bf16，而 LayerNorm/zeros_like 的累加缓冲
            # 保持 fp32；index_add_ 要求二者 dtype 完全一致。
            messages = self.message(normalized[source] + edge_hidden).to(
                dtype=aggregated.dtype
            )
            aggregated.index_add_(0, destination, messages)
            degree.index_add_(0, destination, torch.ones((len(destination), 1), device=atoms.device, dtype=atoms.dtype))
        aggregated = aggregated / degree.clamp_min(1.0)
        update = self.update(self.update_norm(torch.cat([normalized, aggregated], dim=-1)))
        result = atoms + update.reshape(batch, length, dimension)
        return result.masked_fill(~atom_mask.unsqueeze(-1), 0.0)


class GraphToAtomBroadcast(nn.Module):
    def __init__(self, dimension: int = 384, dropout: float = 0.1):
        super().__init__()
        self.graph_projection = nn.Linear(dimension, dimension)
        self.gate = nn.Sequential(nn.Linear(dimension * 2, dimension), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)

    def forward(self, atoms: Tensor, atom_mask: Tensor, graph: Tensor) -> Tensor:
        expanded = graph.unsqueeze(1).expand(-1, atoms.shape[1], -1)
        gate = self.gate(torch.cat([atoms, expanded], dim=-1))
        result = atoms + self.dropout(gate * self.graph_projection(expanded))
        return result.masked_fill(~atom_mask.unsqueeze(-1), 0.0)


class BidirectionalMoleculeProteinLayer(nn.Module):
    """同层同步执行 ligand graph→protein 与 protein→ligand graph 更新。"""

    def __init__(
        self,
        dimension: int = 384,
        heads: int = 8,
        dropout: float = 0.1,
        *,
        interaction_module: str = "attention",
        ot_options: dict | None = None,
    ):
        super().__init__()
        self.graph_pool = MaskedAttentionPool(dimension)
        options = dict(ot_options or {})

        def block():
            return make_cross_block(
                dimension,
                heads,
                dropout,
                dimension * 4,
                interaction_module=interaction_module,
                **options,
            )

        self.molecule_reads_protein = block()
        self.protein_reads_molecule = block()
        # 同步双向更新后再把 updated protein 反馈给 molecule graph，保证包括
        # 最后一层在内的 protein←molecule 分支都会影响最终 fragment 预测。
        self.molecule_reads_updated_protein = block()
        self.broadcast = GraphToAtomBroadcast(dimension, dropout)
        self.atom_mpnn = BondAwareAtomMPNN(dimension, dropout)

    def forward(
        self,
        source_atoms: Tensor,
        source_mask: Tensor,
        source_edge_index: Tensor,
        source_edge_attr: Tensor,
        destination_atoms: Tensor,
        destination_mask: Tensor,
        destination_edge_index: Tensor,
        destination_edge_attr: Tensor,
        protein_latents: Tensor,
        protein_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        source_graph = self.graph_pool(source_atoms, source_mask)
        destination_graph = self.graph_pool(destination_atoms, destination_mask)
        molecule_graphs = torch.stack([source_graph, destination_graph], dim=1)
        if protein_mask is None:
            protein_mask = torch.ones(
                protein_latents.shape[:2], dtype=torch.bool, device=protein_latents.device
            )
        else:
            protein_mask = protein_mask.bool()
        molecule_mask = torch.ones(
            molecule_graphs.shape[:2], dtype=torch.bool, device=molecule_graphs.device
        )

        # 两个方向均从同一旧状态计算，避免 A/B 处理先后产生顺序依赖。
        updated_graphs = self.molecule_reads_protein(
            molecule_graphs, protein_latents, protein_mask
        )
        updated_protein = self.protein_reads_molecule(
            protein_latents, molecule_graphs, molecule_mask
        )
        updated_graphs = self.molecule_reads_updated_protein(
            updated_graphs, updated_protein, protein_mask
        )

        source_atoms = self.broadcast(source_atoms, source_mask, updated_graphs[:, 0])
        destination_atoms = self.broadcast(
            destination_atoms, destination_mask, updated_graphs[:, 1]
        )
        source_atoms = self.atom_mpnn(
            source_atoms, source_mask, source_edge_index, source_edge_attr
        )
        destination_atoms = self.atom_mpnn(
            destination_atoms,
            destination_mask,
            destination_edge_index,
            destination_edge_attr,
        )
        return source_atoms, destination_atoms, updated_protein


def pack_fragment_atoms(atoms: Tensor, fragment_mask: Tensor) -> tuple[Tensor, Tensor]:
    if atoms.ndim != 3 or fragment_mask.shape != atoms.shape[:2]:
        raise ValueError("atoms/fragment_mask 形状不一致")
    _require_nonempty_mask(fragment_mask, "fragment_mask")
    counts = fragment_mask.sum(dim=1)
    maximum = int(counts.max().item())
    packed = atoms.new_zeros((atoms.shape[0], maximum, atoms.shape[2]))
    # ``nonzero`` follows row-major order.  The cumulative count therefore gives
    # every selected atom its packed position without launching one indexing
    # kernel per sample (the old implementation did that twice for every large
    # M13 batch).
    batch_index, atom_index = fragment_mask.nonzero(as_tuple=True)
    packed_index = (fragment_mask.to(dtype=torch.int64).cumsum(dim=1) - 1)[
        batch_index, atom_index
    ]
    packed[batch_index, packed_index] = atoms[batch_index, atom_index]
    mask = torch.arange(maximum, device=atoms.device).unsqueeze(0) < counts.unsqueeze(1)
    return packed, mask


def fragment_neighborhood_mask(
    fragment_mask: Tensor,
    atom_mask: Tensor,
    edge_index: Tensor,
    *,
    hops: int = 2,
) -> Tensor:
    """返回 fragment 外侧最多 ``hops`` 跳的原子；空壳层回退到 fragment。"""
    if hops < 1:
        raise ValueError("hops 必须至少为 1")
    if fragment_mask.shape != atom_mask.shape:
        raise ValueError("fragment_mask/atom_mask 形状不一致")
    batch, length = atom_mask.shape
    reached = fragment_mask.clone()
    frontier = fragment_mask.reshape(-1)
    for _ in range(hops):
        neighbor_count = torch.zeros(
            batch * length,
            dtype=torch.int32,
            device=fragment_mask.device,
        )
        if edge_index.shape[1]:
            source, destination = edge_index[0].long(), edge_index[1].long()
            neighbor_count.index_add_(
                0, destination, frontier[source].to(dtype=torch.int32)
            )
        frontier = (neighbor_count > 0) & ~reached.reshape(-1)
        reached |= frontier.reshape(batch, length)
    shell = reached & ~fragment_mask & atom_mask
    # 完整分子恰好就是 fragment 时不存在外侧原子。为了保持批内张量有效，
    # 此时回退到 fragment；审计中单独记录这一语义，不把 padding 当作环境。
    empty = ~shell.any(dim=1)
    return torch.where(empty.unsqueeze(1), fragment_mask, shell)


class MultiScaleLigandReadout(nn.Module):
    """融合替换片段、边界壳层、全分子和靶蛋白四个尺度。"""

    def __init__(self, dimension: int = 384, dropout: float = 0.1):
        super().__init__()
        self.fragment_pool = MaskedAttentionPool(dimension)
        self.shell_pool = MaskedAttentionPool(dimension)
        self.global_pool = MaskedAttentionPool(dimension)
        self.protein_pool = MaskedAttentionPool(dimension)
        self.proposal = nn.Sequential(
            nn.LayerNorm(dimension * 4),
            nn.Linear(dimension * 4, dimension * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension * 2, dimension),
        )
        self.gate = nn.Sequential(nn.Linear(dimension * 4, dimension), nn.Sigmoid())
        self.dropout = nn.Dropout(dropout)
        # M9 通常由已收敛的 M8 warm-start。若在残差相加后再做新的
        # LayerNorm，初始化时会立刻改变 M8 的 fragment 表征，使主干先
        # “忘掉再学习”。将残差末层置零可令 M9 在初始化时严格退化为
        # M8 的 fragment-only 读出，之后再逐步学会使用 shell/global/protein。
        nn.init.zeros_(self.proposal[-1].weight)
        nn.init.zeros_(self.proposal[-1].bias)

    def forward(
        self,
        atoms: Tensor,
        atom_mask: Tensor,
        fragment_tokens: Tensor,
        fragment_valid: Tensor,
        shell_mask: Tensor,
        protein_latents: Tensor,
        protein_mask: Tensor | None = None,
    ) -> Tensor:
        fragment = self.fragment_pool(fragment_tokens, fragment_valid)
        shell = self.shell_pool(atoms, shell_mask)
        whole = self.global_pool(atoms, atom_mask)
        if protein_mask is None:
            protein_mask = torch.ones(
                protein_latents.shape[:2],
                dtype=torch.bool,
                device=protein_latents.device,
            )
        else:
            protein_mask = protein_mask.bool()
        protein = self.protein_pool(protein_latents, protein_mask)
        multi_scale = torch.cat([fragment, shell, whole, protein], dim=-1)
        return fragment + self.dropout(
            self.gate(multi_scale) * self.proposal(multi_scale)
        )


class M8BidirectionalMoleculeFragmentDelta(nn.Module):
    """M8 正式双头实例；最终预测只池化 A/B fragment 原子。"""

    def __init__(
        self,
        *,
        atom_input_dim: int = 300,
        protein_input_dim: int = 480,
        dimension: int = 384,
        heads: int = 8,
        interaction_layers: int = 3,
        protein_latent_count: int = 16,
        protein_layers: int = 2,
        fragment_cross_layers: int = 1,
        endpoint_count: int = 2,
        endpoint_dim: int = 16,
        class_count: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if interaction_layers < 1 or fragment_cross_layers < 1:
            raise ValueError("interaction_layers/fragment_cross_layers 必须至少为 1")
        self.atom_projection = nn.Linear(atom_input_dim, dimension)
        self.protein_encoder = ProteinPerceiver(
            protein_input_dim,
            dimension,
            latent_count=protein_latent_count,
            layers=protein_layers,
        )
        self.interaction_layers = nn.ModuleList(
            [
                BidirectionalMoleculeProteinLayer(dimension, heads, dropout)
                for _ in range(interaction_layers)
            ]
        )
        self.fragment_cross_blocks = nn.ModuleList(
            [
                PreLNCrossAttentionBlock(dimension, heads, dropout, dimension * 4)
                for _ in range(fragment_cross_layers)
            ]
        )
        self.fragment_pool = MaskedAttentionPool(dimension)
        self.endpoint_embedding = nn.Embedding(endpoint_count, endpoint_dim)
        self.head = DirectionalAntisymmetricHead(
            dimension * 5 + endpoint_dim,
            dimension,
            dropout,
            class_count=class_count,
            class_swap_permutation=(3, 2, 1, 0) if class_count == 4 else None,
        )

    @staticmethod
    def _ordered(source: Tensor, destination: Tensor, endpoint: Tensor) -> Tensor:
        difference = destination - source
        return torch.cat(
            [
                source,
                destination,
                difference,
                difference.abs(),
                source * destination,
                endpoint,
            ],
            dim=-1,
        )

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source_mask = batch["source_mask"].bool()
        destination_mask = batch["destination_mask"].bool()
        source_fragment_mask = batch["source_fragment_mask"].bool()
        destination_fragment_mask = batch["destination_fragment_mask"].bool()
        _require_nonempty_mask(source_mask, "source_mask")
        _require_nonempty_mask(destination_mask, "destination_mask")
        if torch.any(source_fragment_mask & ~source_mask) or torch.any(
            destination_fragment_mask & ~destination_mask
        ):
            raise ValueError("fragment mask 不能覆盖 padding 原子")

        source_atoms = self.atom_projection(batch["source_tokens"])
        destination_atoms = self.atom_projection(batch["destination_tokens"])
        source_atoms = source_atoms.masked_fill(~source_mask.unsqueeze(-1), 0.0)
        destination_atoms = destination_atoms.masked_fill(
            ~destination_mask.unsqueeze(-1), 0.0
        )
        protein_latents = self.protein_encoder(
            batch["protein_tokens"], batch["protein_mask"].bool()
        )

        for layer in self.interaction_layers:
            source_atoms, destination_atoms, protein_latents = layer(
                source_atoms,
                source_mask,
                batch["source_edge_index"],
                batch["source_edge_attr"],
                destination_atoms,
                destination_mask,
                batch["destination_edge_index"],
                batch["destination_edge_attr"],
                protein_latents,
            )

        source_fragment, source_fragment_valid = pack_fragment_atoms(
            source_atoms, source_fragment_mask
        )
        destination_fragment, destination_fragment_valid = pack_fragment_atoms(
            destination_atoms, destination_fragment_mask
        )
        for block in self.fragment_cross_blocks:
            previous_source, previous_destination = source_fragment, destination_fragment
            source_fragment = block(
                previous_source, previous_destination, destination_fragment_valid
            )
            destination_fragment = block(
                previous_destination, previous_source, source_fragment_valid
            )

        source = self.fragment_pool(source_fragment, source_fragment_valid)
        destination = self.fragment_pool(
            destination_fragment, destination_fragment_valid
        )
        endpoint = self.endpoint_embedding(batch["endpoint"].long())
        return self.head(
            self._ordered(source, destination, endpoint),
            self._ordered(destination, source, endpoint),
            endpoint_index=batch["endpoint"].long(),
        )


class M9MultiScaleBidirectionalDelta(nn.Module):
    """M9：保留 M8 双向主干，并解除 fragment-only 最终读出的信息瓶颈。"""

    def __init__(
        self,
        *,
        atom_input_dim: int = 300,
        protein_input_dim: int = 480,
        dimension: int = 384,
        heads: int = 8,
        interaction_layers: int = 3,
        protein_latent_count: int = 16,
        protein_layers: int = 2,
        fragment_cross_layers: int = 1,
        shell_hops: int = 2,
        endpoint_count: int = 2,
        endpoint_dim: int = 16,
        class_count: int = 4,
        dropout: float = 0.1,
        use_pocket_contact: bool = False,
        pocket_input_dim: int = 480,
        pocket_layers: int = 2,
        pocket_graph_layers: int = 2,
        pocket_contact_bins: int = 6,
        protein_gate_mode: str = "none",
        protein_gate_init: float = 0.05,
        protein_null_prob: float = 0.0,
        use_pocket_phys: bool = False,
        pocket_phys_dim: int = 12,
        pocket_phys_bottleneck: int = 8,
        pocket_phys_dropout: float = 0.5,
        pocket_phys_scale_init: float = 1.0,
        use_psichic_side_adapter: bool = False,
        psichic_pair_dim: int = 200,
        interaction_module: str = "attention",
        ot_epsilon: float = 0.1,
        ot_iterations: int = 20,
        ot_unbalanced: bool = False,
        ot_rho: float = 1.0,
        ot_temperature: float = 1.0,
        ot_hybrid_init: float = 0.0,
        ot_checkpoint: bool = False,
        use_hop_morgan: bool = False,
        hop_morgan_hidden: int = 64,
        use_ligunity: bool = False,
        ligunity_hidden: int = 64,
        ligunity_input_dim: int = 128,
        use_contact_mdn: bool = False,
        contact_mdn_hidden: int = 128,
        contact_topk: int = 8,
        use_context_anp: bool = False,
        context_anp_hidden: int = 128,
        context_topk: int = 16,
    ):
        super().__init__()
        if interaction_layers < 1 or fragment_cross_layers < 1:
            raise ValueError("interaction_layers/fragment_cross_layers 必须至少为 1")
        if shell_hops < 0:
            raise ValueError("shell_hops 不能为负")
        if protein_gate_mode not in {"none", "scalar"}:
            raise ValueError("protein_gate_mode 只能为 none/scalar")
        if not 0.0 < protein_gate_init < 1.0:
            raise ValueError("protein_gate_init 必须在 (0, 1) 内")
        if not 0.0 <= protein_null_prob <= 1.0:
            raise ValueError("protein_null_prob 必须在 [0, 1] 内")
        self.shell_hops = shell_hops
        self.psichic_side_adapter = (
            PSICHICSideAdapter(psichic_pair_dim, dimension, dropout)
            if use_psichic_side_adapter
            else None
        )
        self.protein_gate_mode = protein_gate_mode
        self.protein_null_prob = protein_null_prob
        if protein_gate_mode == "scalar":
            gate_logit = math.log(protein_gate_init / (1.0 - protein_gate_init))
            self.protein_gate_logit = nn.Parameter(
                torch.tensor(gate_logit, dtype=torch.float32)
            )
        else:
            self.register_parameter("protein_gate_logit", None)
        if protein_null_prob > 0.0:
            self.protein_null_latent = nn.Parameter(torch.zeros(1, dimension))
        else:
            self.register_parameter("protein_null_latent", None)
        self.atom_projection = nn.Linear(atom_input_dim, dimension)
        self.protein_encoder = ProteinPerceiver(
            protein_input_dim,
            dimension,
            latent_count=protein_latent_count,
            layers=protein_layers,
        )
        self.pocket_encoder = (
            PocketContactEncoder(
                input_dim=pocket_input_dim,
                dimension=dimension,
                heads=heads,
                dropout=dropout,
                layers=pocket_layers,
                graph_layers=pocket_graph_layers,
                contact_bins=pocket_contact_bins,
            )
            if use_pocket_contact
            else None
        )
        # Optional V5-style side branch: hop-shell (16) + Morgan (256) per
        # molecule.  The last layer is zero-initialised, so the model starts
        # exactly at the baseline.
        self.use_hop_morgan = bool(use_hop_morgan)
        if self.use_hop_morgan:
            self.hop_morgan_adapter = nn.Sequential(
                nn.Linear(16 + 256 + 256, hop_morgan_hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hop_morgan_hidden, dimension),
            )
            nn.init.zeros_(self.hop_morgan_adapter[-1].weight)
            nn.init.zeros_(self.hop_morgan_adapter[-1].bias)
        else:
            self.hop_morgan_adapter = None
        # Optional LigUnity (ESM2 protein + UniMol ligand) side branch.
        self.use_ligunity = bool(use_ligunity)
        if self.use_ligunity:
            self.ligunity_adapter = LigUnitySideAdapter(
                input_dim=ligunity_input_dim,
                hidden=ligunity_hidden,
                dimension=dimension,
                dropout=dropout,
            )
        else:
            self.ligunity_adapter = None
        self.use_contact_mdn = bool(use_contact_mdn)
        self.contact_mdn = (
            ContactMDNBranch(
                dimension=dimension,
                hidden=contact_mdn_hidden,
                dropout=dropout,
                topk=contact_topk,
            )
            if use_contact_mdn
            else None
        )
        self.context_anp = (
            ContextANPBranch(
                dimension=dimension,
                hidden=context_anp_hidden,
                dropout=dropout,
                topk=context_topk,
            )
            if use_context_anp
            else None
        )
        module = str(interaction_module or "attention").lower()
        self.interaction_module = module
        if module in {"attention", "softmax", "baseline"}:
            ot_options: dict = {}
        else:
            ot_options = {
                "ot_epsilon": float(ot_epsilon),
                "ot_iterations": int(ot_iterations),
                "ot_unbalanced": bool(ot_unbalanced),
                "ot_rho": float(ot_rho),
                "ot_temperature": float(ot_temperature),
                "ot_hybrid_init": float(ot_hybrid_init),
                "ot_checkpoint": bool(ot_checkpoint),
            }
        self.interaction_layers = nn.ModuleList(
            [
                BidirectionalMoleculeProteinLayer(
                    dimension,
                    heads,
                    dropout,
                    interaction_module=module,
                    ot_options=ot_options,
                )
                for _ in range(interaction_layers)
            ]
        )
        self.fragment_cross_blocks = nn.ModuleList(
            [
                PreLNCrossAttentionBlock(dimension, heads, dropout, dimension * 4)
                for _ in range(fragment_cross_layers)
            ]
        )
        self.readout = MultiScaleLigandReadout(dimension, dropout)
        self.endpoint_embedding = nn.Embedding(endpoint_count, endpoint_dim)
        self.head = DirectionalAntisymmetricHead(
            dimension * 5 + endpoint_dim,
            dimension,
            dropout,
            class_count=class_count,
            class_swap_permutation=(3, 2, 1, 0) if class_count == 4 else None,
        )
        # Optional V3 pocket-physics branch.  Create it after every shared M9
        # module and fork the RNG so the M13 head (constructed by the subclass
        # after super().__init__) keeps the exact baseline initialization.
        with torch.random.fork_rng(devices=[]):
            self.pocket_phys_encoder = (
                PocketPhysEncoder(
                    input_dim=pocket_phys_dim,
                    bottleneck=pocket_phys_bottleneck,
                    dimension=dimension,
                    dropout=pocket_phys_dropout,
                )
                if use_pocket_phys
                else None
            )
        self.pocket_phys_scale = (
            nn.Parameter(torch.tensor(float(pocket_phys_scale_init)))
            if use_pocket_phys
            else None
        )

    @staticmethod
    def _ordered(source: Tensor, destination: Tensor, endpoint: Tensor) -> Tensor:
        difference = destination - source
        return torch.cat(
            [
                source,
                destination,
                difference,
                difference.abs(),
                source * destination,
                endpoint,
            ],
            dim=-1,
        )

    def _protein_inputs(
        self, batch: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Protein tokens, mask, and an optional auxiliary loss.

        The base implementation preserves the existing pooled/residue/pocket
        path. ``M13ThreeDiBridgeDelta`` overrides this hook.
        """
        return batch["protein_tokens"], batch["protein_mask"].bool(), None

    def forward(self, batch: Mapping[str, Tensor]) -> MultitaskOutput:
        source_mask = batch["source_mask"].bool()
        destination_mask = batch["destination_mask"].bool()
        source_fragment_mask = batch["source_fragment_mask"].bool()
        destination_fragment_mask = batch["destination_fragment_mask"].bool()
        _require_nonempty_mask(source_mask, "source_mask")
        _require_nonempty_mask(destination_mask, "destination_mask")
        if torch.any(source_fragment_mask & ~source_mask) or torch.any(
            destination_fragment_mask & ~destination_mask
        ):
            raise ValueError("fragment mask 不能覆盖 padding 原子")

        source_atoms = self.atom_projection(batch["source_tokens"])
        destination_atoms = self.atom_projection(batch["destination_tokens"])
        source_atoms = source_atoms.masked_fill(~source_mask.unsqueeze(-1), 0.0)
        destination_atoms = destination_atoms.masked_fill(
            ~destination_mask.unsqueeze(-1), 0.0
        )
        if self.psichic_side_adapter is not None:
            if "psichic_prot_a" not in batch or "psichic_prot_b" not in batch:
                raise ValueError(
                    "use_psichic_side_adapter=True 但 batch 缺少 psichic_prot_a/b"
                )
            source_bias = self.psichic_side_adapter(batch["psichic_prot_a"].float())
            destination_bias = self.psichic_side_adapter(
                batch["psichic_prot_b"].float()
            )
            if "psichic_available_a" in batch:
                source_bias = source_bias * batch["psichic_available_a"].float().unsqueeze(-1)
                destination_bias = destination_bias * batch[
                    "psichic_available_b"
                ].float().unsqueeze(-1)
            source_atoms = source_atoms + source_bias.unsqueeze(1)
            destination_atoms = destination_atoms + destination_bias.unsqueeze(1)
        protein_tokens, protein_tokens_mask, aux_loss = self._protein_inputs(batch)
        protein_latents = self.protein_encoder(protein_tokens, protein_tokens_mask)
        if self.pocket_phys_encoder is not None:
            if "pocket_phys" not in batch:
                raise ValueError("use_pocket_phys=True 但 batch 缺少 pocket_phys")
            pocket_phys = batch["pocket_phys"].float()
            pocket_latent = self.pocket_phys_encoder(pocket_phys)
            scale = self.pocket_phys_scale.to(dtype=protein_latents.dtype)
            protein_latents = protein_latents + scale * pocket_latent[:, None, :]
        protein_mask = torch.ones(
            protein_latents.shape[:2],
            dtype=torch.bool,
            device=protein_latents.device,
        )
        pocket_encoder = getattr(self, "pocket_encoder", None)
        if pocket_encoder is not None:
            if not {"pocket_tokens", "pocket_mask", "pocket_contact"} <= set(batch):
                raise ValueError(
                    "pocket_contact 模型缺少 pocket_tokens/pocket_mask/pocket_contact"
                )
            pocket_latents = pocket_encoder(
                batch["pocket_tokens"],
                batch["pocket_mask"].bool(),
                batch["pocket_contact"].long(),
            )
            protein_latents = torch.cat([protein_latents, pocket_latents], dim=1)
            protein_mask = torch.cat(
                [protein_mask, batch["pocket_mask"].bool()], dim=1
            )
            # The pretrained protein latents can be large (~1e2); after adding
            # pocket tokens, bf16 autocast loses the AB/BA directional signal
            # and the antisymmetric head collapses to zero. Normalize per token
            # to keep the head input in a numerically safe range.
            protein_latents = F.layer_norm(
                protein_latents, (protein_latents.shape[-1],)
            )
        if self.training and self.protein_null_prob > 0.0:
            selected = (
                torch.rand(protein_latents.shape[0], device=protein_latents.device)
                < self.protein_null_prob
            )
            if bool(selected.any()):
                null_latents = self.protein_null_latent.to(
                    dtype=protein_latents.dtype
                ).expand(protein_latents.shape[0], -1, -1)
                protein_latents = torch.where(
                    selected[:, None, None], null_latents, protein_latents
                )
        if self.protein_gate_mode == "scalar":
            gate = torch.sigmoid(self.protein_gate_logit).to(
                dtype=protein_latents.dtype
            )
            protein_latents = protein_latents * gate
        for layer in self.interaction_layers:
            source_atoms, destination_atoms, protein_latents = layer(
                source_atoms,
                source_mask,
                batch["source_edge_index"],
                batch["source_edge_attr"],
                destination_atoms,
                destination_mask,
                batch["destination_edge_index"],
                batch["destination_edge_attr"],
                protein_latents,
                protein_mask=protein_mask,
            )

        source_fragment, source_fragment_valid = pack_fragment_atoms(
            source_atoms, source_fragment_mask
        )
        destination_fragment, destination_fragment_valid = pack_fragment_atoms(
            destination_atoms, destination_fragment_mask
        )
        for block in self.fragment_cross_blocks:
            previous_source, previous_destination = source_fragment, destination_fragment
            source_fragment = block(
                previous_source, previous_destination, destination_fragment_valid
            )
            destination_fragment = block(
                previous_destination, previous_source, source_fragment_valid
            )

        source_shell = batch.get("source_shell_mask")
        destination_shell = batch.get("destination_shell_mask")
        if self.shell_hops == 0:
            source_shell = source_fragment_mask
            destination_shell = destination_fragment_mask
        elif source_shell is None:
            source_shell = fragment_neighborhood_mask(
                source_fragment_mask,
                source_mask,
                batch["source_edge_index"],
                hops=self.shell_hops,
            )
        if self.shell_hops > 0 and destination_shell is None:
            destination_shell = fragment_neighborhood_mask(
                destination_fragment_mask,
                destination_mask,
                batch["destination_edge_index"],
                hops=self.shell_hops,
            )
        source = self.readout(
            source_atoms,
            source_mask,
            source_fragment,
            source_fragment_valid,
            source_shell,
            protein_latents,
            protein_mask=protein_mask,
        )
        destination = self.readout(
            destination_atoms,
            destination_mask,
            destination_fragment,
            destination_fragment_valid,
            destination_shell,
            protein_latents,
            protein_mask=protein_mask,
        )
        if self.hop_morgan_adapter is not None:
            required = {"hop_a", "hop_b", "morgan_context", "morgan_a", "morgan_b"}
            if not required <= set(batch):
                raise ValueError(f"hop/morgan 模型缺少输入：{sorted(required - set(batch))}")
            context = batch["morgan_context"].float()
            side_a = self.hop_morgan_adapter(
                torch.cat(
                    [batch["hop_a"].float(), batch["morgan_a"].float(), context], dim=-1
                )
            )
            side_b = self.hop_morgan_adapter(
                torch.cat(
                    [batch["hop_b"].float(), batch["morgan_b"].float(), context], dim=-1
                )
            )
            source = source + side_a
            destination = destination + side_b
        if self.ligunity_adapter is not None:
            required = {"ligunity_prot", "ligunity_a", "ligunity_b"}
            if not required <= set(batch):
                raise ValueError(
                    f"LigUnity 模型缺少输入：{sorted(required - set(batch))}"
                )
            protein = batch["ligunity_prot"].float()
            source = source + self.ligunity_adapter(
                protein, batch["ligunity_a"].float()
            )
            destination = destination + self.ligunity_adapter(
                protein, batch["ligunity_b"].float()
            )
        if self.pocket_encoder is not None:
            # Keep the directional signal well above bf16 resolution before the
            # antisymmetric head. Without this the pocket-context readout can
            # reach O(1e2) and AB/BA differences collapse to zero.
            source = F.layer_norm(source, (source.shape[-1],))
            destination = F.layer_norm(destination, (destination.shape[-1],))
        if self.contact_mdn is not None:
            contact_a, contact_b, contact_aux = self.contact_mdn(batch)
            source = source + contact_a
            destination = destination + contact_b
            if contact_aux is not None:
                aux_loss = contact_aux if aux_loss is None else aux_loss + contact_aux
        if self.context_anp is not None:
            context_bias = self.context_anp(source, destination, batch)
            source = source + context_bias
            destination = destination - context_bias
        endpoint = self.endpoint_embedding(batch["endpoint"].long())
        output = self.head(
            self._ordered(source, destination, endpoint),
            self._ordered(destination, source, endpoint),
            endpoint_index=batch["endpoint"].long(),
        )
        if aux_loss is not None:
            output.aux_loss = aux_loss
        return output


class M12EndpointAwareMultiTaskDelta(M9MultiScaleBidirectionalDelta):
    """M12：M9 多尺度骨干 + 端点感知五级分类/残差回归任务头。"""

    def __init__(
        self,
        *,
        atom_input_dim: int = 300,
        protein_input_dim: int = 480,
        dimension: int = 384,
        heads: int = 8,
        interaction_layers: int = 3,
        protein_latent_count: int = 16,
        protein_layers: int = 2,
        fragment_cross_layers: int = 1,
        shell_hops: int = 2,
        endpoint_count: int = 2,
        endpoint_dim: int = 16,
        dropout: float = 0.1,
        predict_log_variance: bool = False,
        protein_gate_mode: str = "none",
        protein_gate_init: float = 0.05,
        protein_null_prob: float = 0.0,
        interaction_module: str = "attention",
        ot_epsilon: float = 0.1,
        ot_iterations: int = 20,
        ot_unbalanced: bool = False,
        ot_rho: float = 1.0,
        ot_temperature: float = 1.0,
        ot_hybrid_init: float = 0.0,
        ot_checkpoint: bool = False,
        use_hop_morgan: bool = False,
        hop_morgan_hidden: int = 64,
        use_ligunity: bool = False,
        ligunity_hidden: int = 64,
        ligunity_input_dim: int = 128,
        use_contact_mdn: bool = False,
        contact_mdn_hidden: int = 128,
        contact_topk: int = 8,
        use_context_anp: bool = False,
        context_anp_hidden: int = 128,
        context_topk: int = 16,
    ) -> None:
        super().__init__(
            atom_input_dim=atom_input_dim,
            protein_input_dim=protein_input_dim,
            dimension=dimension,
            heads=heads,
            interaction_layers=interaction_layers,
            protein_latent_count=protein_latent_count,
            protein_layers=protein_layers,
            fragment_cross_layers=fragment_cross_layers,
            shell_hops=shell_hops,
            endpoint_count=endpoint_count,
            endpoint_dim=endpoint_dim,
            class_count=5,
            dropout=dropout,
            protein_gate_mode=protein_gate_mode,
            protein_gate_init=protein_gate_init,
            protein_null_prob=protein_null_prob,
            interaction_module=interaction_module,
            ot_epsilon=ot_epsilon,
            ot_iterations=ot_iterations,
            ot_unbalanced=ot_unbalanced,
            ot_rho=ot_rho,
            ot_temperature=ot_temperature,
            ot_hybrid_init=ot_hybrid_init,
            ot_checkpoint=ot_checkpoint,
            use_hop_morgan=use_hop_morgan,
            hop_morgan_hidden=hop_morgan_hidden,
            use_ligunity=use_ligunity,
            ligunity_hidden=ligunity_hidden,
            ligunity_input_dim=ligunity_input_dim,
        )
        self.head = EndpointAwareOrdinalResidualHead(
            dimension * 5 + endpoint_dim,
            dimension,
            dropout,
            endpoint_count=endpoint_count,
            class_count=5,
            predict_log_variance=predict_log_variance,
        )


class M13ProbabilisticEndpointDelta(M9MultiScaleBidirectionalDelta):
    """M13：M9 多尺度骨干 + 单一端点条件高斯预测分布。"""

    def __init__(
        self,
        *,
        atom_input_dim: int = 300,
        protein_input_dim: int = 480,
        dimension: int = 384,
        heads: int = 8,
        interaction_layers: int = 3,
        protein_latent_count: int = 16,
        protein_layers: int = 2,
        fragment_cross_layers: int = 1,
        shell_hops: int = 2,
        endpoint_count: int = 2,
        endpoint_dim: int = 16,
        dropout: float = 0.1,
        sigma_floor: float = 0.05,
        initial_sigma: float = 0.40,
        scale_mode: str = "heteroscedastic",
        detach_scale_features: bool = False,
        kd_residual_adapter_dim: int = 0,
        use_pocket_contact: bool = False,
        pocket_input_dim: int = 480,
        pocket_layers: int = 2,
        pocket_graph_layers: int = 2,
        pocket_contact_bins: int = 6,
        protein_gate_mode: str = "none",
        protein_gate_init: float = 0.05,
        protein_null_prob: float = 0.0,
        use_pocket_phys: bool = False,
        pocket_phys_dim: int = 12,
        pocket_phys_bottleneck: int = 8,
        pocket_phys_dropout: float = 0.5,
        pocket_phys_scale_init: float = 1.0,
        use_psichic_side_adapter: bool = False,
        psichic_pair_dim: int = 200,
        interaction_module: str = "attention",
        ot_epsilon: float = 0.1,
        ot_iterations: int = 20,
        ot_unbalanced: bool = False,
        ot_rho: float = 1.0,
        ot_temperature: float = 1.0,
        ot_hybrid_init: float = 0.0,
        ot_checkpoint: bool = False,
        use_hop_morgan: bool = False,
        hop_morgan_hidden: int = 64,
        use_ligunity: bool = False,
        ligunity_hidden: int = 64,
        ligunity_input_dim: int = 128,
        use_contact_mdn: bool = False,
        contact_mdn_hidden: int = 128,
        contact_topk: int = 8,
        use_context_anp: bool = False,
        context_anp_hidden: int = 128,
        context_topk: int = 16,
    ) -> None:
        super().__init__(
            atom_input_dim=atom_input_dim,
            protein_input_dim=protein_input_dim,
            dimension=dimension,
            heads=heads,
            interaction_layers=interaction_layers,
            protein_latent_count=protein_latent_count,
            protein_layers=protein_layers,
            fragment_cross_layers=fragment_cross_layers,
            shell_hops=shell_hops,
            endpoint_count=endpoint_count,
            endpoint_dim=endpoint_dim,
            class_count=5,
            dropout=dropout,
            use_pocket_contact=use_pocket_contact,
            pocket_input_dim=pocket_input_dim,
            pocket_layers=pocket_layers,
            pocket_graph_layers=pocket_graph_layers,
            pocket_contact_bins=pocket_contact_bins,
            protein_gate_mode=protein_gate_mode,
            protein_gate_init=protein_gate_init,
            protein_null_prob=protein_null_prob,
            interaction_module=interaction_module,
            ot_epsilon=ot_epsilon,
            ot_iterations=ot_iterations,
            ot_unbalanced=ot_unbalanced,
            ot_rho=ot_rho,
            ot_temperature=ot_temperature,
            ot_hybrid_init=ot_hybrid_init,
            ot_checkpoint=ot_checkpoint,
            use_hop_morgan=use_hop_morgan,
            hop_morgan_hidden=hop_morgan_hidden,
            use_ligunity=use_ligunity,
            ligunity_hidden=ligunity_hidden,
            ligunity_input_dim=ligunity_input_dim,
            use_contact_mdn=use_contact_mdn,
            contact_mdn_hidden=contact_mdn_hidden,
            contact_topk=contact_topk,
            use_context_anp=use_context_anp,
            context_anp_hidden=context_anp_hidden,
            context_topk=context_topk,
            use_pocket_phys=use_pocket_phys,
            pocket_phys_dim=pocket_phys_dim,
            pocket_phys_bottleneck=pocket_phys_bottleneck,
            pocket_phys_dropout=pocket_phys_dropout,
            pocket_phys_scale_init=pocket_phys_scale_init,
            use_psichic_side_adapter=use_psichic_side_adapter,
            psichic_pair_dim=psichic_pair_dim,
        )
        self.head = EndpointAwareGaussianHead(
            dimension * 5 + endpoint_dim,
            dimension,
            dropout,
            endpoint_count=endpoint_count,
            sigma_floor=sigma_floor,
            initial_sigma=initial_sigma,
            scale_mode=scale_mode,
            detach_scale_features=detach_scale_features,
            kd_residual_adapter_dim=kd_residual_adapter_dim,
        )


def initialize_m13_from_m13(
    model: M13ProbabilisticEndpointDelta,
    source_state: Mapping[str, Tensor],
) -> dict[str, list[str]]:
    """Warm-start an M13-family model from another M13-family checkpoint.

    Copies every parameter whose name and shape match.  New pocket-contact
    modules (and any other architecture additions) remain randomly initialized.
    This is used for M14-B5 -> M13 pocket-screen warm starts.
    """
    target = model.state_dict()
    copied: list[str] = []
    for name, value in source_state.items():
        if name in target and target[name].shape == value.shape:
            target[name] = value.detach().clone()
            copied.append(name)
    model.load_state_dict(target, strict=True)
    return {
        "copied": copied,
        "random_initialized": sorted(set(target) - set(copied)),
    }


def initialize_m13_from_m12(
    model: M13ProbabilisticEndpointDelta,
    m12_state: Mapping[str, Tensor],
) -> dict[str, list[str]]:
    """迁移 M12 骨干、共享 trunk 与均值分支；尺度分支保持 M13 初始化。"""
    target = model.state_dict()
    copied: list[str] = []
    allowed_head_prefixes = (
        "head.trunk.",
        "head.shared_regression_head.",
        "head.endpoint_residual_head.",
    )
    for name, value in m12_state.items():
        if name.startswith("head.") and not name.startswith(allowed_head_prefixes):
            continue
        if name in target and target[name].shape == value.shape:
            target[name] = value.detach().clone()
            copied.append(name)
    model.load_state_dict(target, strict=True)
    return {
        "copied": copied,
        "random_initialized": sorted(set(target) - set(copied)),
    }


def initialize_m12_from_m9(
    model: M12EndpointAwareMultiTaskDelta,
    m9_state: Mapping[str, Tensor],
) -> dict[str, list[str]]:
    """迁移 M9 兼容骨干；旧四分类层不进入 M12 五级任务头。"""
    target = model.state_dict()
    copied: list[str] = []
    for name, value in m9_state.items():
        if name.startswith("head."):
            continue
        if name in target and target[name].shape == value.shape:
            target[name] = value.detach().clone()
            copied.append(name)
    old_shared_weight = m9_state.get("head.regression_head.weight")
    old_shared_bias = m9_state.get("head.regression_head.bias")
    if old_shared_weight is not None and old_shared_weight.shape == target[
        "head.shared_regression_head.weight"
    ].shape:
        target["head.shared_regression_head.weight"] = old_shared_weight.detach().clone()
        copied.append("head.shared_regression_head.weight")
    if old_shared_bias is not None and old_shared_bias.shape == target[
        "head.shared_regression_head.bias"
    ].shape:
        target["head.shared_regression_head.bias"] = old_shared_bias.detach().clone()
        copied.append("head.shared_regression_head.bias")
    model.load_state_dict(target, strict=True)
    return {
        "copied": copied,
        "random_initialized": sorted(set(target) - set(copied)),
    }


def initialize_m8_from_m7(
    model: M8BidirectionalMoleculeFragmentDelta,
    m7_state: Mapping[str, Tensor],
) -> dict[str, list[str]]:
    """只迁移形状与语义兼容的 M7 权重，其余保持 M8 随机初始化。"""
    target = model.state_dict()
    copied: list[str] = []

    def copy_prefix(source_prefix: str, target_prefix: str) -> None:
        for source_name, value in m7_state.items():
            if not source_name.startswith(source_prefix):
                continue
            target_name = target_prefix + source_name[len(source_prefix) :]
            if target_name in target and target[target_name].shape == value.shape:
                target[target_name] = value.detach().clone()
                copied.append(target_name)

    copy_prefix("molecule_projection.", "atom_projection.")
    copy_prefix("protein_encoder.", "protein_encoder.")
    copy_prefix("pool.", "fragment_pool.")
    copy_prefix("endpoint_embedding.", "endpoint_embedding.")
    copy_prefix("head.", "head.")
    for index in range(len(model.interaction_layers)):
        copy_prefix(
            "cross_blocks.0.",
            f"interaction_layers.{index}.molecule_reads_protein.",
        )
        copy_prefix(
            "cross_blocks.0.",
            f"interaction_layers.{index}.protein_reads_molecule.",
        )
        copy_prefix(
            "cross_blocks.0.",
            f"interaction_layers.{index}.molecule_reads_updated_protein.",
        )
    for index in range(len(model.fragment_cross_blocks)):
        copy_prefix("cross_blocks.0.", f"fragment_cross_blocks.{index}.")
    model.load_state_dict(target, strict=True)
    return {
        "copied": sorted(copied),
        "random_initialized": sorted(set(target) - set(copied)),
    }


def initialize_m9_from_m8(
    model: M9MultiScaleBidirectionalDelta,
    m8_state: Mapping[str, Tensor],
) -> dict[str, list[str]]:
    """迁移同形状 M8 主干/双头；新增读出以恒等残差方式初始化。"""
    target = model.state_dict()
    copied: list[str] = []
    prefixes = (
        "atom_projection.",
        "protein_encoder.",
        "interaction_layers.",
        "fragment_cross_blocks.",
        "endpoint_embedding.",
        "head.",
    )
    for name, value in m8_state.items():
        if name.startswith(prefixes) and name in target and target[name].shape == value.shape:
            target[name] = value.detach().clone()
            copied.append(name)
    for name, value in m8_state.items():
        if not name.startswith("fragment_pool."):
            continue
        target_name = "readout.fragment_pool." + name[len("fragment_pool.") :]
        if target_name in target and target[target_name].shape == value.shape:
            target[target_name] = value.detach().clone()
            copied.append(target_name)
    model.load_state_dict(target, strict=True)
    return {
        "copied": sorted(copied),
        "random_initialized": sorted(set(target) - set(copied)),
    }
