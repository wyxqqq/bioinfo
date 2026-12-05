import torch
import torch.nn as nn
from models.sequence_encoder import SequenceEncoder
from models.binding_head import BindingHead
from models.affinity_head import AffinityHead


class StudentModel(nn.Module):
    def __init__(self, hla_type="hla_sequence", d_model=128, n_heads=4, d_ffd=256,
                 n_encoder_layers=2, n_cross_layers=2, d_output=128, dropout=0.1):
        super().__init__()
        self.hla_type = hla_type
        self.encoder = SequenceEncoder(
            hla_type=hla_type,
            d_model=d_model,
            n_heads=n_heads,
            d_ffd=d_ffd,
            n_encoder_layers=n_encoder_layers,
            n_cross_layers=n_cross_layers,
            d_output=d_output,
            dropout=dropout
        )
        self.binding_head = BindingHead(d_input=d_output)
        self.affinity_head = AffinityHead(d_input=d_output)

    def forward(self, batch, return_features=False):
        features = self.encoder(
            peptide=batch["peptide"],
            hla=batch["hla"],
            peptide_mask=batch["peptide_mask"],
            hla_mask=batch["hla_mask"],
            return_features=return_features
        )
        if return_features:
            h = features["global_feature"]
        else:
            h = features
        binding_logits = self.binding_head(h)
        positive_logits, negative_logits = self.affinity_head(h)
        output = {
            "binding_logits": binding_logits,
            "positive_logits": positive_logits,
            "negative_logits": negative_logits
        }
        if return_features:
            output.update(features)
        return output

    @torch.no_grad()
    def predict(self, peptide, hla, peptide_mask, hla_mask, method="regacc", scale=0.5):
        features = self.encoder(peptide, hla, peptide_mask, hla_mask,)
        binding_logits = self.binding_head(features)
        positive_logits, negative_logits = self.affinity_head(features)
        binding_score = self.binding_head.probability(binding_logits)
        affinity_bin = self.affinity_head.predict(binding_logits, positive_logits, negative_logits, method=method)
        return {
            "binding_score": (binding_score / scale * 0.5).clamp_(0, 1),
            "affinity_bin": affinity_bin
        }