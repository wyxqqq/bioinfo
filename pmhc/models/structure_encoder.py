import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianRBF(nn.Module):
    """Encode C-alpha distance using Gausian RBF."""
    def __init__(self, cutoff=10, n_rbf=16):
        super().__init__()
        centers = torch.linspace(0, cutoff, n_rbf)
        spacing = cutoff / (n_rbf - 1)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(0.5 / (spacing ** 2)))

    def forward(self, distance):
        return torch.exp(-self.gamma * (distance.unsqueeze(-1) - self.centers).square())


class ResidueEmbedding(nn.Module):
    """Shared amino acid embedding.
    
    Peptide:
        Amino Acid Embedding
        + N-terminal Position Embedding
        + C-terminal Position Embedding
        + Chain Embedding

    HLA:
        Shared Amino Acid Embedding
        + Original HLA Position Embedding
        + Binding Site Embedding
        + Chain Embedding
    """
    def __init__(self, d_model=128, max_peptide_length=13, hla_length=182):
        super().__init__()
        self.aa_embedding = nn.Embedding(22, d_model, padding_idx=0)
        self.chain_embedding = nn.Embedding(2, d_model)
        self.peptide_pos_n = nn.Embedding(max_peptide_length + 1, d_model, padding_idx=0)
        self.peptide_pos_c = nn.Embedding(max_peptide_length + 1, d_model, padding_idx=0)
        self.hla_pos = nn.Embedding(hla_length + 1, d_model, padding_idx=0)
        self.hla_site_embedding = nn.Embedding(2, d_model)
        self.peptide_norm = nn.LayerNorm(d_model)
        self.hla_norm = nn.LayerNorm(d_model)

    def forward(self, graph, graph_batch, peptide_lengths):
        aa_id = graph.aa_id
        chain_id = graph.chain_id
        seq_pos = graph.seq_pos
        hla34_pos = graph.hla34_pos

        aa = self.aa_embedding(aa_id)

        peptide_idx = torch.where(chain_id == 0)[0]
        hla_idx = torch.where(chain_id == 1)[0]
        x = torch.zeros_like(aa)

        peptide_batch = graph_batch[peptide_idx]
        peptide_pos = seq_pos[peptide_idx]
        pos_n = peptide_pos + 1
        pos_c = peptide_lengths[peptide_batch] - peptide_pos
        p = aa[peptide_idx] + self.chain_embedding(torch.zeros_like(peptide_idx)) + self.peptide_pos_n(pos_n) + self.peptide_pos_c(pos_c)
        p = self.peptide_norm(p)
        x = x.index_copy(0, peptide_idx, p)

        hla_pos = seq_pos[hla_idx] + 1
        site_ids = (hla34_pos[hla_idx] >= 0).long()
        h = aa[hla_idx] + self.chain_embedding(torch.ones_like(hla_idx)) + self.hla_pos(hla_pos) + self.hla_site_embedding(site_ids)
        h = self.hla_norm(h)
        x = x.index_copy(0, hla_idx, h)

        return x


class EdgeStateInitializer(nn.Module):
    """Initialize edge hidden states.

    Input:
        edge_rbf: [E, n_rbf]
        edge_type: [E]

    Output:
        edge_state: [E, edge_dim]
    """
    def __init__(self, n_rbf=16, edge_type_dim=8, d_model=128, edge_dim=64):
        super().__init__()
        self.edge_type_embedding = nn.Embedding(2, edge_type_dim)
        self.mlp = nn.Sequential(
            nn.Linear(n_rbf + edge_type_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, edge_dim)
        )
        self.norm = nn.LayerNorm(edge_dim)

    def forward(self, edge_rbf, edge_type):
        type_feature = self.edge_type_embedding(edge_type)
        edge_state = self.mlp(torch.cat([edge_rbf, type_feature], dim=-1))

        return self.norm(edge_state)


def aggregate(message, dst, edge_type, num_nodes):
    """Degree-normalized sum aggregation.
    
    Returns:
        intra_message: [N, D]
        inter_message: [N, D]
    """
    dim = message.size(-1)
    index = dst * 2 + edge_type
    aggregated = message.new_zeros(num_nodes * 2, dim)
    degree = message.new_zeros(num_nodes * 2, 1)

    aggregated.index_add_(0, index, message)
    degree.index_add_(0, index, message.new_ones(index.numel(), 1))
    aggregated = aggregated / degree.clamp_min(1)
    aggregated = aggregated.view(num_nodes, 2, dim)

    return aggregated[:, 0], aggregated[:, 1]


class MPNNLayer(nn.Module):
    """Message Passing Neural Network."""
    def __init__(self, d_model=128, edge_dim=64, d_ffd=256, dropout=0.1):
        super().__init__()
        self.node_msg_norm = nn.LayerNorm(d_model)
        self.node_ffn_norm = nn.LayerNorm(d_model)
        self.node_edge_norm = nn.LayerNorm(d_model)
        self.edge_msg_norm = nn.LayerNorm(edge_dim)
        self.edge_update_norm = nn.LayerNorm(edge_dim)

        self.message_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + edge_dim, d_ffd),
            nn.SiLU(),
            nn.Linear(d_ffd, d_model),
            nn.SiLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_ffd),
            nn.SiLU(),
            nn.Linear(d_ffd, d_model)
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + edge_dim, d_ffd),
            nn.SiLU(),
            nn.Linear(d_ffd, edge_dim)
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffd),
            nn.GELU(),
            nn.Linear(d_ffd, d_model)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, edge_state):
        num_nodes = x.size(0)
        src, dst = edge_index

        x_norm = self.node_msg_norm(x)
        edge_norm = self.edge_msg_norm(edge_state)
        message = self.message_mlp(torch.cat([x_norm[dst], x_norm[src], edge_norm], dim=-1))
        intra, inter = aggregate(message, dst, edge_type, num_nodes)
        node_update = self.node_mlp(torch.cat([x_norm, intra, inter], dim=-1))
        x = x + self.dropout(node_update)
        x = x + self.dropout(self.ffn(self.node_ffn_norm(x)))

        x_edge = self.node_edge_norm(x)
        edge_norm_update = self.edge_update_norm(edge_state)
        edge_update = self.edge_mlp(torch.cat([x_edge[dst], x_edge[src], edge_norm_update], dim=-1))
        edge_state = edge_state + self.dropout(edge_update)

        return x, edge_state


class EGNNLayer(nn.Module):
    """ E(n) Equivariant Graph Neural Network Layer. """
    def __init__(self, d_model=128, edge_dim=64, n_rbf=16, cutoff=10, d_ffd=256, dropout=0.1):
        super().__init__()
        self.rbf = GaussianRBF(cutoff, n_rbf)

        self.node_msg_norm = nn.LayerNorm(d_model)
        self.node_ffn_norm = nn.LayerNorm(d_model)
        self.node_edge_norm = nn.LayerNorm(d_model)
        self.edge_msg_norm = nn.LayerNorm(edge_dim)
        self.edge_update_norm = nn.LayerNorm(edge_dim)

        self.message_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + edge_dim + n_rbf, d_ffd),
            nn.SiLU(),
            nn.Linear(d_ffd, d_model),
            nn.SiLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_ffd),
            nn.SiLU(),
            nn.Linear(d_ffd, d_model),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1)
        )
        nn.init.zeros_(self.coord_mlp[-1].weight)
        nn.init.zeros_(self.coord_mlp[-1].bias)
        self.edge_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + edge_dim + n_rbf, d_ffd),
            nn.SiLU(),
            nn.Linear(d_ffd, edge_dim)
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffd),
            nn.GELU(),
            nn.Linear(d_ffd, d_model)
        )
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pos, edge_index, edge_rbf, edge_type, edge_state):
        num_nodes = x.size(0)
        src, dst = edge_index

        x_norm = self.node_msg_norm(x)
        edge_norm = self.edge_msg_norm(edge_state)
        message = self.message_mlp(torch.cat([x_norm[dst], x_norm[src], edge_norm, edge_rbf], dim=-1))
        intra, inter = aggregate(message, dst, edge_type, num_nodes)
        node_update = self.node_mlp(torch.cat([x_norm, intra, inter], dim=-1))
        x = x + self.dropout(node_update)
        x = x + self.dropout(self.ffn(self.node_ffn_norm(x)))

        relative_pos = pos[dst] - pos[src]
        coord_scale = torch.tanh(self.coord_mlp(message))
        coord_update = relative_pos * coord_scale

        delta_pos = pos.new_zeros(num_nodes, 3)
        degree = pos.new_zeros(num_nodes, 1)
        delta_pos.index_add_(0, dst, coord_update)
        degree.index_add_(0, dst, pos.new_ones(dst.numel(), 1))
        delta_pos = delta_pos / degree.clamp_min(1)
        pos = pos + delta_pos

        relative_pos = pos[dst] - pos[src]
        distance = torch.linalg.vector_norm(relative_pos, dim=-1)
        edge_rbf = self.rbf(distance)
        x_edge = self.node_edge_norm(x)
        edge_norm_update = self.edge_update_norm(edge_state)
        edge_update = self.edge_mlp(torch.cat([x_edge[dst], x_edge[src], edge_norm_update, edge_rbf], dim=-1))
        edge_state = edge_state + self.dropout(edge_update)

        return x, pos, edge_state, edge_rbf


class PairwiseDistanceBias(nn.Module):
    """Convert pairwise C-alpha distances into multi-head attenton biases.
    
    Input:
        distance: [B, Lp, Lm]

    Output:
        bias: [B, H, Lp, Lm]
    """
    def __init__(self, n_heads=4, n_rbf=32, max_distance=30, hidden_dim=64):
        super().__init__()
        self.max_distance = max_distance
        self.rbf = GaussianRBF(max_distance, n_rbf)
        self.mlp = nn.Sequential(
            nn.Linear(n_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_heads)
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, distance):
        distance = distance.clamp(min=0, max=self.max_distance)
        rbf = self.rbf(distance)
        bias = self.mlp(rbf)

        # [B, H, Lp, Lm]
        return bias.permute(0, 3, 1, 2)


class DistanceBiasedCrossAttention(nn.Module):
    """Bidirectional Peptide-HLA Cross-Attention with 3D distance bias.
    
    Input:
        query: [B, Lq, D]
        key: [B, Lk, D]
        value: [B, Lk, D]
        distance: [B, Lq, Lk]
        query_mask: [B, Lq]
        key_mask: [B, Lk]

    Output:
        out: [B, Lq, D]
    """
    def __init__(self, d_model=128, n_heads=4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, query, key, value, query_mask, key_mask, distance_bias=None):
        B, Lq, _ = query.shape
        Lk = key.size(1)
        q = self.q_proj(query).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        if distance_bias is None:
            attn_mask = key_mask[:, None, None, :]
        else:
            attn_mask = distance_bias.to(dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p=0)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.out_proj(out)

        return out.masked_fill(~query_mask.unsqueeze(-1), 0)


class DistanceBiasedCrossAttentionBlock(nn.Module):
    """Bidirectional Peptide-HLA Cross-Attention"""
    def __init__(self, d_model=128, n_heads=4, d_ffd=256, n_rbf=32, max_distance=30, dropout=0.1, use_distance_bias=True):
        super().__init__()
        self.use_distance_bias = use_distance_bias
        if use_distance_bias:
            self.distance_bias = PairwiseDistanceBias(n_heads, n_rbf, max_distance)
        else:
            self.distance_bias = None
        self.p_to_h = DistanceBiasedCrossAttention(d_model, n_heads)
        self.h_to_p = DistanceBiasedCrossAttention(d_model, n_heads)
        self.p_attn_norm = nn.LayerNorm(d_model)
        self.h_attn_norm = nn.LayerNorm(d_model)
        self.p_ffn_norm = nn.LayerNorm(d_model)
        self.h_ffn_norm = nn.LayerNorm(d_model)
        self.p_ffn = nn.Sequential(
            nn.Linear(d_model, d_ffd),
            nn.GELU(),
            nn.Linear(d_ffd, d_model)
        )
        self.h_ffn = nn.Sequential(
            nn.Linear(d_model, d_ffd),
            nn.GELU(),
            nn.Linear(d_ffd, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, peptide, hla, peptide_mask, hla_mask, pairwise_distance=None):
        if self.distance_bias is not None:
            bias_ph = self.distance_bias(pairwise_distance)
            bias_hp = bias_ph.transpose(-2, -1)
        else:
            bias_ph = None
            bias_hp = None
        p_norm = self.p_attn_norm(peptide)
        h_norm = self.h_attn_norm(hla)
        p_update = self.p_to_h(
            query=p_norm,
            key=h_norm,
            value=h_norm,
            query_mask=peptide_mask,
            key_mask=hla_mask,
            distance_bias=bias_ph
        )
        h_update = self.h_to_p(
            query=h_norm,
            key=p_norm,
            value=p_norm,
            query_mask=hla_mask,
            key_mask=peptide_mask,
            distance_bias=bias_hp
        )
        peptide = peptide + self.dropout(p_update)
        hla = hla + self.dropout(h_update)
        peptide = peptide + self.dropout(self.p_ffn(self.p_ffn_norm(peptide)))
        hla = hla + self.dropout(self.h_ffn(self.h_ffn_norm(hla)))
        peptide = peptide.masked_fill(~peptide_mask.unsqueeze(-1), 0.0)
        hla = hla.masked_fill(~hla_mask.unsqueeze(-1), 0.0)

        return peptide, hla


class AttentionPooling(nn.Module):
    """Attention pooling for dense sequence features.
    
    Input:
        x: [B, L, D]
        mask: [B, L]

    Output:
        pooled: [B, D]
    """
    def __init__(self, d_model=128):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False)
        )

    def forward(self, x, mask):
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)

        return torch.sum(x * weights.unsqueeze(-1), dim=1)


class StructureEncoder(nn.Module):
    """pMHC Structure Encoder
    
    Input:
        graph: PyG Batch
        peptide_mask: [B, Lp]
        hla_mask: [B, Lm]
    
    Output:
        peptide_feature: [B, Lp, D]
        hla_sequence_feature: [B, 182, D]
        global_feature: [B, D]
    """
    def __init__(self, d_model=128, edge_dim=64, d_ffd=256, n_graph_layers=4, n_cross_layers=1, n_heads=4,
                 n_rbf=16, edge_type_dim=8, cutoff=10, dropout=0.1, graph_encoder="mpnn", distance_bias=True):
        super().__init__()
        self.hla_length = 182
        self.hla34_length = 34
        self.max_peptide_length = 13
        self.graph_encoder = graph_encoder
        self.distance_bias = distance_bias

        self.node_embedding = ResidueEmbedding(d_model, self.max_peptide_length, self.hla_length)
        self.rbf = GaussianRBF(cutoff, n_rbf)
        self.edge_state_initializer = EdgeStateInitializer(n_rbf, edge_type_dim, d_model, edge_dim)
        if graph_encoder == "mpnn":
            self.graph_layers = nn.ModuleList([
                MPNNLayer(
                    d_model=d_model,
                    edge_dim=edge_dim,
                    d_ffd=d_ffd,
                    dropout=dropout
                )
                for _ in range(n_graph_layers)
            ])
        else:
            self.graph_layers = nn.ModuleList([
                EGNNLayer(
                    d_model=d_model,
                    edge_dim=edge_dim,
                    n_rbf=n_rbf,
                    cutoff=cutoff,
                    d_ffd=d_ffd,
                    dropout=dropout
                )
                for _ in range(n_graph_layers)
            ])

        self.output_norm = nn.LayerNorm(d_model)

        self.cross_blocks = nn.ModuleList([
            DistanceBiasedCrossAttentionBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ffd=d_ffd,
                n_rbf=32,
                max_distance=30,
                dropout=dropout,
                use_distance_bias=distance_bias
            )
            for _ in range(n_cross_layers)
        ])
        self.peptide_norm = nn.LayerNorm(d_model)
        self.hla_norm = nn.LayerNorm(d_model)
        self.peptide_pool = AttentionPooling(d_model)
        self.hla_pool = AttentionPooling(d_model)
        self.global_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_ffd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffd, d_model),
            nn.LayerNorm(d_model),
        )


    @staticmethod
    def scatter_to_dense(x, graph_batch, seq_pos, valid_mask, batch_size, sequence_length):
        """Convert graph node features into: [B, L, D]
        
        Input:
            x: [N, D]
            graph_batch: [N]
            seq_pos: [N]
            valid_mask: [N]

        Output:
            dense: [B, L, D]
        """
        hidden_dim = x.size(-1)
        dense = x.new_zeros(batch_size * sequence_length, hidden_dim)
        ids = torch.where(valid_mask)[0]
        flat_ids = graph_batch[ids] * sequence_length + seq_pos[ids]
        dense.index_copy_(0, flat_ids, x[ids])

        return dense.view(batch_size, sequence_length, hidden_dim)

    def forward(self, graph, peptide_mask, hla_mask):
        batch_size, peptide_length = peptide_mask.size()
        graph_batch = graph.batch
        chain_id = graph.chain_id
        seq_pos = graph.seq_pos
        edge_index = graph.edge_index
        edge_type = graph.edge_type.long()
        node_pos = graph.pos

        x = self.node_embedding(graph, graph_batch, peptide_mask.sum(dim=1))
        edge_rbf = self.rbf(graph.edge_dist)
        edege_state = self.edge_state_initializer(edge_rbf, edge_type)

        if self.graph_encoder == "mpnn":
            for layer in self.graph_layers:
                x, edege_state = layer(x, edge_index, edge_type, edege_state)
        else:
            for layer in self.graph_layers:
                x, node_pos, edege_state, edge_rbf = layer(x, node_pos, edge_index, edge_rbf, edge_type, edege_state)

        x = self.output_norm(x)

        peptide_valid = chain_id == 0
        hla_valid = chain_id == 1
        peptide_feature = self.scatter_to_dense(x, graph_batch, seq_pos, peptide_valid, batch_size, peptide_length)
        hla_feature = self.scatter_to_dense(x, graph_batch, seq_pos, hla_valid, batch_size, self.hla_length)

        # [B, Lp, Lm]
        if self.distance_bias:
            peptide_pos = self.scatter_to_dense(node_pos, graph_batch, seq_pos, peptide_valid, batch_size, peptide_length)
            hla_pos = self.scatter_to_dense(node_pos, graph_batch, seq_pos, hla_valid, batch_size, self.hla_length)
            pairwise_distance = torch.cdist(peptide_pos, hla_pos, p=2)
        else:
            pairwise_distance = None

        for block in self.cross_blocks:
            peptide_feature, hla_feature = block(peptide_feature, hla_feature, peptide_mask, hla_mask, pairwise_distance)
        
        peptide_feature = self.peptide_norm(peptide_feature)
        hla_feature = self.hla_norm(hla_feature)
        peptide_feature = peptide_feature.masked_fill(~peptide_mask.unsqueeze(-1), 0.0)
        hla_feature = hla_feature.masked_fill(~hla_mask.unsqueeze(-1), 0.0)
        
        peptide_pooled = self.peptide_pool(peptide_feature, peptide_mask)
        hla_pooled = self.hla_pool(hla_feature, hla_mask)
        global_feature = self.global_fusion(torch.cat([peptide_pooled, hla_pooled], dim=-1))

        return {
            "peptide_feature": peptide_feature,
            "hla_feature": hla_feature,
            "peptide_pooled": peptide_pooled,
            "hla_pooled": hla_pooled,
            "global_feature": global_feature
        }