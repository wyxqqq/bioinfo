
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.structure_dataset import StructureDataset, structure_collate_fn
from models.teacher import TeacherModel


def move_to_device(batch, device):
    result = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.to(device, non_blocking=True)
        elif key == "graph":
            result[key] = value.to(device, non_blocking=True)
        else:
            result[key] = value

    return result


def build_teacher(checkpoint, graph_encoder, device):
    model = TeacherModel(
        sequence_pretrained_path="checkpoints/pmit_seq/best.pt",
        hla_type="hla_sequence",
        d_model=128,
        n_heads=4,
        d_ffd=256,
        d_output=128,
        n_encoder_layers=2,
        n_sequence_cross_layers=2,
        n_graph_layers=4,
        n_structure_cross_layers=1,
        edge_dim=64,
        n_rbf=16,
        edge_type_dim=8,
        cutoff=10,
        dropout=0.1,
        graph_encoder=graph_encoder,
        distance_bias=True
    )
    state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    return model


def build_dataloader(data_path, batch_size=64, edge_cutoff=10):
    '''edge_cutoff限制图中的最长边
    mpnn: 10
    egnn: 8'''
    dataset = StructureDataset(data_path, "hla_sequence", edge_cutoff=edge_cutoff)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=structure_collate_fn,
        drop_last=False
    )

    return loader


def calculate_regacc(targets, predictions):
    targets = torch.as_tensor(targets).float()
    predictions = torch.as_tensor(predictions).float()
    distance = (targets - predictions).abs()
    scores = torch.stack([(distance <= threshold).float().mean() for threshold in range(1, 5)])

    return scores.mean().item()


def calculate_balacc(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int64)
    tp = np.sum((labels == 1) & (predictions == 1))
    tn = np.sum((labels == 0) & (predictions == 0))
    fp = np.sum((labels == 0) & (predictions == 1))
    fn = np.sum((labels == 1) & (predictions == 0))
    tpr = tp / (tp + fn)
    tnr = tn / (tn + fp)
    balacc = (tpr + tnr) / 2

    return balacc


@torch.inference_mode()
def evaluate(model, dataloader, device, binding_threshold=0.5, affinity_decision="regacc"):
    model.eval()

    all_labels = []
    all_probabilities = []
    all_affinity_targets = []
    all_affinity_predictions = []

    for batch in dataloader:
        batch = move_to_device(batch, device)
        output = model(batch)

        binding_logits = output["binding_logits"]
        binding_probabilities = torch.sigmoid(binding_logits)
        labels = batch["label"]
        all_labels.extend(labels.tolist())
        all_probabilities.extend(binding_probabilities.tolist())
        affinity_mask = batch["affinity_mask"].bool().reshape(-1)
        affinity_targets = batch["affinity_bin"].reshape(-1)

        if affinity_mask.any():
            affinity_predictions = model.affinity_head.predict(
                output["binding_logits"],
                output["positive_logits"],
                output["negative_logits"],
                affinity_decision
            )
            all_affinity_targets.extend(affinity_targets[affinity_mask].tolist())
            all_affinity_predictions.extend(affinity_predictions[affinity_mask].tolist())

    balacc = calculate_balacc(all_labels, all_probabilities, binding_threshold)
    regacc = calculate_regacc(all_affinity_targets, all_affinity_predictions)

    return balacc, regacc


def main():
    device = torch.device("cuda:9")
    checkpoint = torch.load("checkpoints/teacher_egnn/best.pt", map_location="cpu", weights_only=False)
    graph_encoder = "egnn"
    model = build_teacher(checkpoint, graph_encoder, device)
    eval_datasets = {"test": "data/test.csv", "novel_public": "data/novel_public.csv"}
    for dataset_name, data_path in eval_datasets.items():
        dataloader = build_dataloader(data_path=data_path, batch_size=128, edge_cutoff=8)
        balacc, regacc = evaluate(model=model, dataloader=dataloader, device=device, binding_threshold=0.5, affinity_decision="regacc")
        print(graph_encoder, dataset_name)
        print(f"regACC: {regacc:.6f}")
        print(f"balACC: {balacc:.6f}")


if __name__ == "__main__":
    main()
