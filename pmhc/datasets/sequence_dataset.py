import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_ID = 0
UNK_ID = 21
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}


def encode_sequence(sequence):
    return torch.tensor([AA_TO_ID.get(aa, UNK_ID) for aa in sequence], dtype=torch.long)


class SequenceDataset(Dataset):
    def __init__(self, data_path, hla_type="hla_sequence"):
        super().__init__()
        required_columns = ["sample_id", "peptide", hla_type, "label", "affinity_bin"]
        df = pd.read_csv(data_path, usecols=required_columns)
        self.peptides = [encode_sequence(seq) for seq in df["peptide"].tolist()]
        self.hlas = [encode_sequence(seq) for seq in df[hla_type]]
        self.sample_ids = df["sample_id"].tolist()
        self.labels = torch.tensor(df["label"].to_numpy(dtype=np.int64),
                                   dtype=torch.float32)
        affinity_bin = df["affinity_bin"].fillna(-1)
        self.affinity_bins = torch.tensor(affinity_bin.to_numpy(dtype=np.int64),
                                          dtype=torch.long)
        self.affinity_mask = self.affinity_bins != -1
        
    def __getitem__(self, index):
        return {
            "sample_id": self.sample_ids[index],
            "peptide": self.peptides[index],
            "hla": self.hlas[index],
            "label": self.labels[index],
            "affinity_bin": self.affinity_bins[index],
            "affinity_mask": self.affinity_mask[index]
        }

    def __len__(self):
        return len(self.labels)


def sequence_collate_fn(batch):
    peptide = [item["peptide"] for item in batch]
    hla = [item["hla"] for item in batch]
    peptide = pad_sequence(peptide, batch_first=True, padding_value=PAD_ID)
    hla = pad_sequence(hla, batch_first=True, padding_value=PAD_ID)
    peptide_mask = peptide != PAD_ID
    hla_mask = hla != PAD_ID
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "peptide": peptide,
        "hla": hla,
        "peptide_mask": peptide_mask,
        "hla_mask": hla_mask,
        "label": torch.stack([item["label"] for item in batch]),
        "affinity_bin": torch.stack([item["affinity_bin"] for item in batch]),
        "affinity_mask": torch.stack([item["affinity_mask"] for item in batch])
    }


def sequence_dataloader(data_path, hla_type="hla34", batch_size=32, shuffle=True, num_workers=0, drop_last=False):
    dataset = SequenceDataset(data_path, hla_type)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=drop_last, collate_fn=sequence_collate_fn)