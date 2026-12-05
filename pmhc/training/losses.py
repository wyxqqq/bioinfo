import torch
import torch.nn as nn
import torch.nn.functional as F
from models.affinity_head import AffinityHead


class MultiTaskLoss(nn.Module):
    def __init__(self, lambda_affinity=1, lambda_ordinal=1):
        super().__init__()
        self.lambda_affinity = lambda_affinity
        self.lambda_ordinal = lambda_ordinal

    def forward(self, output, batch):
        binding_logits = output["binding_logits"].float()
        positive_logits = output["positive_logits"].float()
        negative_logits = output["negative_logits"].float()
        label = batch["label"]
        affinity_bin = batch["affinity_bin"]
        affinity_mask = batch["affinity_mask"]
        binding_loss = F.binary_cross_entropy_with_logits(binding_logits, label)
        
        positive_mask = affinity_mask & (label == 1)
        negative_mask = affinity_mask & (label == 0)
        positive_target = torch.where(positive_mask, affinity_bin, -1)
        negative_target = torch.where(negative_mask, affinity_bin - 10, -1)
        positive_loss = F.cross_entropy(positive_logits, positive_target, ignore_index=-1, reduction="sum")
        negative_loss = F.cross_entropy(negative_logits, negative_target, ignore_index=-1, reduction="sum")
        num_valid = affinity_mask.sum().clamp_min(1)
        affinity_loss = (positive_loss + negative_loss) / num_valid

        ordinal_loss = binding_logits.new_zeros(())
        if self.lambda_ordinal > 0:
            probs = AffinityHead.probabilities(binding_logits, positive_logits, negative_logits)
            pred_cdf = probs.cumsum(dim=-1)[:, :-1]
            threshold = torch.arange(15, device=affinity_bin.device)
            target_cdf = (affinity_bin.unsqueeze(-1) <= threshold).float()
            sample_loss = (pred_cdf - target_cdf).square().mean(dim=-1)
            ordinal_loss = (sample_loss * affinity_mask.float()).sum() / num_valid

        loss = binding_loss + self.lambda_affinity * affinity_loss + self.lambda_ordinal * ordinal_loss
        return {
            "loss": loss,
            "binding_loss": binding_loss,
            "affinity_loss": affinity_loss,
            "ordinal_loss": ordinal_loss
        }


class DistillationLoss(nn.Module):
    def __init__(self, temperature=2, lambda_kd_binding=1, lambda_kd_affinity=0.5, lambda_kd_feature=0.5, lambda_kd_global=0.1):
        super().__init__()
        self.temperature = temperature
        self.lambda_kd_binding = lambda_kd_binding
        self.lambda_kd_affinity = lambda_kd_affinity
        self.lambda_kd_feature = lambda_kd_feature
        self.lambda_kd_global = lambda_kd_global

    @staticmethod
    def masked_cosine_loss(student, teacher, mask):
        student = student.float()
        teacher = teacher.detach().float()
        cosine = F.cosine_similarity(student, teacher, dim=-1)
        loss = (1 - cosine) * mask
        return loss.sum() / mask.sum()

    def forward(self, student_output, teacher_output, batch, supervised_loss):
        T = self.temperature
        zero = student_output["binding_logits"].new_zeros(())

        student_binding = student_output["binding_logits"].float()
        teacher_binding = teacher_output["binding_logits"].detach().float()
        teacher_binding_prob = torch.sigmoid(teacher_binding / T)
        kd_binding = F.binary_cross_entropy_with_logits(student_binding / T, teacher_binding_prob) * (T ** 2)

        affinity_mask = batch["affinity_mask"]
        if affinity_mask.any():
            student_prob = AffinityHead.probabilities(student_output["binding_logits"], student_output["positive_logits"], student_output["negative_logits"]).float()
            with torch.no_grad():
                teacher_prob = AffinityHead.probabilities(teacher_output["binding_logits"], teacher_output["positive_logits"], teacher_output["negative_logits"]).float()
            student_prob = student_prob[affinity_mask]
            teacher_prob = teacher_prob[affinity_mask]
            eps = 1e-8
            student_log_prob = F.log_softmax(torch.log(student_prob.clamp_min(eps)) / T, dim=-1)
            teacher_soft_prob = F.softmax(torch.log(teacher_prob.clamp_min(eps)) / T, dim=-1)
            kd_affinity = F.kl_div(student_log_prob, teacher_soft_prob, reduction="batchmean") * (T ** 2)
        else:
            kd_affinity = zero

        peptide_mask = batch["peptide_mask"]
        hla_mask = batch["hla_mask"]
        kd_peptide = self.masked_cosine_loss(student_output["peptide_feature"], teacher_output["peptide_feature"], peptide_mask)
        kd_hla = self.masked_cosine_loss(student_output["hla_feature"], teacher_output["hla_feature"], hla_mask)
        kd_feature = 0.5 * (kd_peptide + kd_hla)

        student_global = student_output["global_feature"].float()
        teacher_global = teacher_output["global_feature"].detach().float()
        kd_global = (1 - F.cosine_similarity(student_global, teacher_global, dim=-1)).mean()

        kd_total = self.lambda_kd_binding * kd_binding + self.lambda_kd_affinity * kd_affinity + self.lambda_kd_feature * kd_feature + self.lambda_kd_global * kd_global
        total_loss = supervised_loss["loss"] + kd_total

        return {
            "loss": total_loss,
            "supervised_loss": supervised_loss["loss"],
            "binding_loss": supervised_loss["binding_loss"],
            "affinity_loss": supervised_loss["affinity_loss"],
            "ordinal_loss": supervised_loss["ordinal_loss"],
            "kd_binding_loss": kd_binding,
            "kd_affinity_loss": kd_affinity,
            "kd_peptide_loss": kd_peptide,
            "kd_hla_loss": kd_hla,
            "kd_feature_loss": kd_feature,
            "kd_global_loss": kd_global,
            "kd_total": kd_total
        }