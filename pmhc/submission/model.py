from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from models.student import StudentModel


CONFIG = {
    "hla_type": "hla_sequence",
    "d_model": 128,
    "n_heads": 4,
    "d_ffd": 256,
    "n_encoder_layers": 2,
    "n_cross_layers": 2,
    "d_output": 128,
    "dropout": 0.1,
}

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_ID = 0
UNK_ID = 21
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}

scale = 0.7


def load_model(model_dir, device):
    model = StudentModel(**CONFIG)
    model_dir = Path(model_dir)
    model_path = model_dir / "best.pt"
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict"), strict=True)
    model = model.to(device)
    model.eval()

    return model


def select_hla(row, hla_type):
    if hla_type == "hla34":
        return row.get("hla34")
    else:
        return row.get("hla_sequence")


def encode_sequence(sequence):
    return torch.tensor([AA_TO_ID.get(aa, UNK_ID) for aa in sequence], dtype=torch.long)


def predict_batch(model, batch, device):
    device = torch.device(device)
    peptides = [encode_sequence(row["peptide"]) for row in batch]
    hlas = [encode_sequence(select_hla(row, model.hla_type)) for row in batch]
    peptides = pad_sequence(peptides, batch_first=True, padding_value=PAD_ID)
    hlas = pad_sequence(hlas, batch_first=True, padding_value=PAD_ID)
    peptides = peptides.to(device)
    hlas = hlas.to(device)
    peptide_mask = peptides != PAD_ID
    hla_mask = hlas != PAD_ID
    output = model.predict(peptides, hlas, peptide_mask, hla_mask, scale=scale)

    return output
