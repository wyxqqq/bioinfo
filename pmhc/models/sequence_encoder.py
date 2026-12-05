import torch
import torch.nn as nn


HLA34_POSITIONS = [
    7, 9, 24, 45, 59, 62, 63, 66, 67, 69,
    70, 73, 74, 76, 77, 80, 81, 84, 95, 97,
    99, 114, 116, 118, 143, 147, 150, 152,
    156, 158, 159, 163, 167, 171
    ]


class SequenceEmbedding(nn.Module):
    """
    Peptide:
        Amino Acid Embedding
        + N-terminal Position Embedding
        + C-terminal Position Embedding
    HLA:
        Amino Acid Embedding
        + Original Position Embedding
        + Binding Site Embedding (HLA182)
    """
    def __init__(self, d_model=128, hla_type="hla_sequence", max_peptide_length=13, dropout=0.1):
        super().__init__()
        self.hla_type = hla_type
        self.aa_embedding = nn.Embedding(22, d_model, padding_idx=0)
        self.peptide_pos_n = nn.Embedding(max_peptide_length + 1, d_model, padding_idx=0)
        self.peptide_pos_c = nn.Embedding(max_peptide_length + 1, d_model, padding_idx=0)
        self.hla_pos = nn.Embedding(183, d_model, padding_idx=0)
        if hla_type == "hla34":
            positions = torch.tensor(HLA34_POSITIONS, dtype=torch.long)
        else:
            positions = torch.arange(1, 183)
            site_ids = torch.zeros(182, dtype=torch.long)
            site_ids[torch.tensor(HLA34_POSITIONS) - 1] = 1
            self.site_embedding = nn.Embedding(2, d_model)
            self.register_buffer("hla_site_ids", site_ids, persistent=False)
        self.register_buffer("hla_positions", positions, persistent=False)
        self.peptide_norm = nn.LayerNorm(d_model)
        self.hla_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, peptide, hla, peptide_mask, hla_mask):
        """
        peptide: [B, Lp]
        hla: [B, Lm]
        peptide_mask: [B, Lp]
        hla_mask: [B, Lm]
        
        Returns:
            peptide_embedding: [B, Lp, D]
            hla_embedding: [B, Lm, D]
        """
        batch_size, lp = peptide.shape
        lengths = peptide_mask.sum(dim=1, keepdim=True)
        pos_n = torch.arange(1, lp+1, device=peptide.device).unsqueeze(0).expand(batch_size, -1)
        pos_c = lengths - pos_n + 1
        pos_n = pos_n.masked_fill(~peptide_mask, 0)
        pos_c = pos_c.masked_fill(~peptide_mask, 0)
        p = self.aa_embedding(peptide) + self.peptide_pos_n(pos_n) + self.peptide_pos_c(pos_c)
        p = self.dropout(self.peptide_norm(p))

        hla_positions = self.hla_positions.unsqueeze(0)
        hla_positions = hla_positions.expand(batch_size, -1)
        hla_positions = hla_positions.masked_fill(~hla_mask, 0)
        m = self.aa_embedding(hla) + self.hla_pos(hla_positions)
        if self.hla_type == "hla_sequence":
            m = m + self.site_embedding(self.hla_site_ids).unsqueeze(0)
        m = self.dropout(self.hla_norm(m))

        p = p.masked_fill(~peptide_mask.unsqueeze(-1), 0.0)
        m = m.masked_fill(~hla_mask.unsqueeze(-1), 0.0)
        return p, m


class CrossAttentionBlock(nn.Module):
    """Bidirectional Cross-Attention"""
    def __init__(self, d_model=128, n_heads=4, d_ffd=256, dropout=0.1):
        super().__init__()
        self.norm_p = nn.LayerNorm(d_model)
        self.norm_m = nn.LayerNorm(d_model)
        self.p_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.m_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout, batch_first=True)
        self.p_ffn_norm = nn.LayerNorm(d_model)
        self.m_ffn_norm = nn.LayerNorm(d_model)
        self.p_ffn = self.build_ffn(d_model, d_ffd, dropout)
        self.m_ffn = self.build_ffn(d_model, d_ffd, dropout)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def build_ffn(d_model, d_ffd, dropout):
        return nn.Sequential(
            nn.Linear(d_model, d_ffd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffd, d_model)
        )

    def forward(self, p, m, peptide_mask, hla_mask):
        """
        p: [B, Lp, D]
        m: [B, Lp, D]
        """
        pn = self.norm_p(p)
        mn = self.norm_m(m)
        p_update, _ = self.p_cross_attn(
            query=pn, key=mn, value=mn,
            key_padding_mask=~hla_mask,
            need_weights=False
        )
        m_update, _ = self.m_cross_attn(
            query=mn, key=pn, value=pn,
            key_padding_mask=~peptide_mask,
            need_weights=False
        )
        p = p + self.dropout(p_update)
        m = m + self.dropout(m_update)
        p = p + self.dropout(self.p_ffn(self.p_ffn_norm(p)))
        m = m + self.dropout(self.m_ffn(self.m_ffn_norm(m)))
        p = p.masked_fill(~peptide_mask.unsqueeze(-1), 0.0)
        m = m.masked_fill(~hla_mask.unsqueeze(-1), 0.0)
        return p, m


class AttentionPooling(nn.Module):
    """[B, L, D] -> [B, D]"""
    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False)
        )

    def forward(self, x, mask):
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return pooled


class SequenceEncoder(nn.Module):
    """Dual-stream Peptide-HLA Interaction Transformer."""
    def __init__(self, hla_type="hla34", d_model=128, n_heads=4, d_ffd=256,
                 n_encoder_layers=2, n_cross_layers=2, d_output=128, max_peptide_length=13, dropout=0.1):
        super().__init__()
        self.d_output = d_output
        self.embedding = SequenceEmbedding(d_model, hla_type, max_peptide_length, dropout)
        self.peptide_encoder = self.build_encoder(d_model, n_heads, d_ffd, n_encoder_layers, dropout)
        self.hla_encoder = self.build_encoder(d_model, n_heads, d_ffd, n_encoder_layers, dropout)
        self.cross_blocks = nn.ModuleList([
            CrossAttentionBlock(d_model, n_heads, d_ffd, dropout)
            for _ in range(n_cross_layers)
        ])
        self.peptide_norm = nn.LayerNorm(d_model)
        self.hla_norm = nn.LayerNorm(d_model)
        self.peptide_pool = AttentionPooling(d_model)
        self.hla_pool = AttentionPooling(d_model)
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_ffd),
            nn.LayerNorm(d_ffd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffd, d_output),
            nn.LayerNorm(d_output),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    @staticmethod
    def build_encoder(d_model, n_heads, d_ffd, n_layers, dropout):
        return nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model,
                n_heads,
                d_ffd,
                dropout,
                "gelu",
                batch_first=True,
                norm_first=True
            )
            for _ in range(n_layers)
        ])

    def forward(self, peptide, hla, peptide_mask, hla_mask, return_features=False):
        """
        peptide: [B, Lp]
        hla: [B, Lm]

        return_features:
            False: 返回全局聚合特征
            True: 同时返回残基级特征, 用于知识蒸馏
        """
        p, m = self.embedding(peptide, hla, peptide_mask, hla_mask)
        for layer in self.peptide_encoder:
            p = layer(p, src_key_padding_mask=~peptide_mask)
        for layer in self.hla_encoder:
            m = layer(m, src_key_padding_mask=~hla_mask)
        p = p.masked_fill(~peptide_mask.unsqueeze(-1), 0.0)
        m = m.masked_fill(~hla_mask.unsqueeze(-1), 0.0)
        for block in self.cross_blocks:
            p, m = block(p, m, peptide_mask, hla_mask)
        p = self.peptide_norm(p)
        m = self.hla_norm(m)
        p = p.masked_fill(~peptide_mask.unsqueeze(-1), 0.0)
        m = m.masked_fill(~hla_mask.unsqueeze(-1), 0.0)
        zp = self.peptide_pool(p, peptide_mask)
        zm = self.hla_pool(m, hla_mask)
        z = torch.cat([zp, zm, zp * zm], dim=-1)
        h = self.fusion(z)

        if return_features:
            return {
                "global_feature": h,
                "peptide_feature": p,
                "hla_feature": m,
                "peptide_pooled": zp,
                "hla_pooled": zm,
                "peptide_mask": peptide_mask,
                "hla_mask": hla_mask
            }
        return h