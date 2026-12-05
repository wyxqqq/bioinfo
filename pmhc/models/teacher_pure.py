import torch
import torch.nn as nn

from models.structure_encoder import StructureEncoder
from models.binding_head import BindingHead
from models.affinity_head import AffinityHead


class TeacherModel(nn.Module):
    def __init__(self, d_model=128, n_heads=4, d_ffd=256, d_output=128, n_graph_layers=4, n_structure_cross_layers=1,
                 edge_dim=64, n_rbf=16, edge_type_dim=8, cutoff=10, dropout=0.1, graph_encoder="mpnn", distance_bias=True):
        super().__init__()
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
        self.binding_head = BindingHead(d_input=d_output)
        self.affinity_head = AffinityHead(d_input=d_output)

    def forward(self, batch, return_features=False):
        peptide_mask = batch["peptide_mask"]
        hla_mask = batch["hla_mask"]

        structure_features = self.structure_encoder(
            graph=batch["graph"],
            peptide_mask=peptide_mask,
            hla_mask=hla_mask
        )
        binding_logits = self.binding_head(structure_features["global_feature"])
        positive_logits, negative_logits = self.affinity_head(structure_features["global_feature"])
        output = {
            "binding_logits": binding_logits,
            "positive_logits": positive_logits,
            "negative_logits": negative_logits
        }
        if return_features:
            output.update({
                "global_feature": structure_features["global_feature"],
                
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