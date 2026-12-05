import torch
import torch.nn as nn

from models.sequence_encoder import SequenceEncoder
from models.structure_encoder import StructureEncoder
from models.binding_head import BindingHead
from models.affinity_head import AffinityHead


class MultimodalFusion(nn.Module):
    """Gated multimodal fusion.
    
    Inputs:
        sequence_feature: [B, sequence_dim]
        structure_feature: [B, structure_dim]

    Outputs:
        global_feature: [B, d_output]
    """
    def __init__(self, sequence_dim=128, structure_dim=128, d_model=128, d_ffd=128, d_output=128, dropout=0.1):
        super().__init__()
        self.sequence_norm = nn.LayerNorm(sequence_dim)
        self.structure_norm = nn.LayerNorm(structure_dim)

        self.sequence_proj = nn.Linear(sequence_dim, d_model)
        self.structure_proj = nn.Linear(structure_dim, d_model)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_ffd),
            nn.LayerNorm(d_ffd),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffd, d_output),
            nn.LayerNorm(d_output),
            nn.GELU()
        )

    def forward(self, sequence_feature, structure_feature):
        seq = self.sequence_proj(sequence_feature)
        struct = self.structure_proj(structure_feature)
        gate = self.gate(torch.cat([seq, struct], dim=-1))
        seq_gated = gate * seq
        struct_gated = (1 - gate) * struct
        interaction = seq * struct
        difference = torch.abs(seq - struct)

        return self.fusion(torch.cat([seq_gated, struct_gated, interaction, difference], dim=-1))


class TeacherModel(nn.Module):
    def __init__(self, sequence_pretrained_path, hla_type="hla_sequence", d_model=128, n_heads=4, d_ffd=256,
                 d_output=128, n_encoder_layers=2, n_sequence_cross_layers=2, n_graph_layers=4, n_structure_cross_layers=1,
                 edge_dim=64, n_rbf=16, edge_type_dim=8, cutoff=10, dropout=0.1, graph_encoder="mpnn", distance_bias=True):
        super().__init__()
        self.sequence_encoder = SequenceEncoder(
            hla_type=hla_type,
            d_model=d_model,
            n_heads=n_heads,
            d_ffd=d_ffd,
            n_encoder_layers=n_encoder_layers,
            n_cross_layers=n_sequence_cross_layers,
            d_output=d_output,
            dropout=dropout
        )
        checkpoint = torch.load(sequence_pretrained_path, map_location="cpu", weights_only=False)
        pretrained_state = checkpoint.get("model_state_dict")
        matched = {key[len("encoder."):]: value for key, value in pretrained_state.items() if key.startswith("encoder.")}
        self.sequence_encoder.load_state_dict(matched, strict=True)

        self.structure_encoder = StructureEncoder(
            d_model=d_model,
            edge_dim=edge_dim,
            d_ffd=d_ffd,
            n_graph_layers=n_graph_layers,
            n_cross_layers=n_structure_cross_layers,
            n_heads=n_heads,
            n_rbf=n_rbf,
            edge_type_dim=edge_type_dim,
            cutoff=cutoff,
            dropout=dropout,
            graph_encoder=graph_encoder,
            distance_bias=distance_bias
        )
        self.multimodal_fusion = MultimodalFusion(
            sequence_dim=d_output,
            structure_dim=d_model,
            d_model=d_model,
            d_ffd=d_ffd,
            d_output=d_output,
            dropout=dropout
        )
        self.binding_head = BindingHead(d_input=d_output)
        self.affinity_head = AffinityHead(d_input=d_output)

    def forward(self, batch, return_features=False):
        peptide = batch["peptide"]
        hla = batch["hla"]
        peptide_mask = batch["peptide_mask"]
        hla_mask = batch["hla_mask"]

        sequence_features = self.sequence_encoder(
            peptide=peptide,
            hla=hla,
            peptide_mask=peptide_mask,
            hla_mask=hla_mask,
            return_features=True
        )
        structure_features = self.structure_encoder(
            graph=batch["graph"],
            peptide_mask=peptide_mask,
            hla_mask=hla_mask
        )
        fusion_feature = self.multimodal_fusion(sequence_features["global_feature"], structure_features["global_feature"])
        binding_logits = self.binding_head(fusion_feature)
        positive_logits, negative_logits = self.affinity_head(fusion_feature)
        output = {
            "binding_logits": binding_logits,
            "positive_logits": positive_logits,
            "negative_logits": negative_logits
        }
        if return_features:
            output.update({
                "global_feature": fusion_feature,
                "sequence_global_feature": sequence_features["global_feature"],
                "structure_global_feature": structure_features["global_feature"],

                "sequence_peptide_feature": sequence_features["peptide_feature"],
                "sequence_hla_feature": sequence_features["hla_feature"],
                "sequence_peptide_pooled": sequence_features["peptide_pooled"],
                "sequence_hla_pooled": sequence_features["hla_pooled"],

                # Structural features use the same names as
                # StudentModel for convenient feature distillation.
                "peptide_feature": structure_features["peptide_feature"],
                "hla_feature": structure_features["hla_feature"],
                "peptide_pooled": structure_features["peptide_pooled"],
                "hla_pooled": structure_features["hla_pooled"],

                "peptide_mask": peptide_mask,
                "hla_mask": hla_mask
            })
        return output

    @torch.no_grad()
    def predict(self, batch, method="regacc"):
        output = self.forward(batch)
        binding_logits = output["binding_logits"]
        positive_logits = output["positive_logits"]
        negative_logits = output["negative_logits"]
        binding_score = self.binding_head.probability(binding_logits)
        affinity_bin = self.affinity_head.predict(binding_logits, positive_logits, negative_logits, method=method)

        return {
            "binding_score": binding_score,
            "affinity_bin": affinity_bin
        }