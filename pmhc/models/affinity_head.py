import torch
import torch.nn as nn
import torch.nn.functional as F


class AffinityHead(nn.Module):
    """
    Hierarchical Affinity Prediction Head.
    Positive bins: 0~9
    Negative bins: 10~15
    """
    def __init__(self, d_input=128):
        super().__init__()
        self.positive_head = nn.Linear(d_input, 10)
        self.negative_head = nn.Linear(d_input, 6)
        bins = torch.arange(16)
        distance = (bins[:, None] - bins[None, :]).abs()
        reward = torch.stack([
            (distance <= threshold).float()
            for threshold in range(1, 5)
        ]).mean(dim=0)
        self.register_buffer("reward_matrix", reward, persistent=False)
        self.register_buffer("bins", bins, persistent=False)

    def forward(self, x):
        """
        Args:
            x: [B, d_input]
        
        Returns:
            positive_logits: [B, 10]
            negative_logits: [B, 6]
        """
        return self.positive_head(x), self.negative_head(x)

    @staticmethod
    def log_probabilities(binding_logitis, postive_logits, negative_logits):
        """构造完整16档亲和力对数概率分布。
        Returns:
            log_probs: [B, 16]
        """
        log_p = F.logsigmoid(binding_logitis).unsqueeze(-1)
        log_one_minus_p = F.logsigmoid(-binding_logitis).unsqueeze(-1)
        log_q_postive = F.log_softmax(postive_logits, dim=-1)
        log_q_negative = F.log_softmax(negative_logits, dim=-1)
        log_probs = torch.cat([
            log_p + log_q_postive,
            log_one_minus_p + log_q_negative
        ], dim=-1)
        return log_probs

    @staticmethod
    def probabilities(binding_logits, positive_logits, negative_logits):
        """构造完整16档亲和力概率分布。

        Returns:
            probs: [B, 16]
        """
        return AffinityHead.log_probabilities(
            binding_logits.float(),
            positive_logits.float(),
            negative_logits.float()
        ).exp()

    def predict(self, binding_logits, positive_logits,
                negative_logits, method="regacc"):
        """
        Args:
            method:
                "argmax": 最大概率档位
                "expectation": 期望档位四舍五入
                "regacc": 最大化期望regAcc
        
        Returns:
            affinity_bin: [B]
        """
        probs = self.probabilities(
            binding_logits.float(),
            positive_logits.float(),
            negative_logits.float()
        )
        if method == "argmax":
            return probs.argmax(dim=-1)
        elif method == "expectation":
            expected_bin = torch.sum(probs * self.bins, dim=-1)
            return expected_bin.round().clamp(0, 15).long()
        elif method == "regacc":
            expected_reward = probs @ self.reward_matrix.float()
            return expected_reward.argmax(dim=-1)
        else:
            raise ValueError(
                f"Unsupported prediction method: {method}"
            )