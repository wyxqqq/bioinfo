from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from Bio.PDB import PDBParser
from torch_geometric.data import Data, Batch


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_ID = 0
UNK_ID = 21
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
HLA34_POSITIONS = [
    7, 9, 24, 45, 59, 62, 63, 66, 67, 69,
    70, 73, 74, 76, 77, 80, 81, 84, 95, 97,
    99, 114, 116, 118, 143, 147, 150, 152,
    156, 158, 159, 163, 167, 171
]
HLA34_LOOKUP = {pos - 1: i for i, pos in enumerate(HLA34_POSITIONS)}


def encode_sequence(sequence):
    return torch.tensor([AA_TO_ID.get(aa, UNK_ID) for aa in sequence], dtype=torch.long)


def extract_chain(chain):
    """Extract amino acid sequence and C-alpha coordinates.

    Returns:
        coordinates: np.ndarray [L, 3]
    """
    coordinates = []
    for residue in chain:
        coordinates.append(residue["CA"].get_coord().astype(np.float32))

    return np.asarray(coordinates, dtype=np.float32)


def read_pmhc_pdb(pdb_path):
    """
    PDB chain M: HLA
    PDB chain P: Peptide
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("pmhc", str(pdb_path))
    model = structure[0]
    hla_chain = model["M"]
    peptide_chain = model["P"]
    hla_coords = extract_chain(hla_chain)
    peptide_coords = extract_chain(peptide_chain)

    return peptide_coords, hla_coords


def build_edge_index(pos, chain_id, cutoff=10, max_intra_neighbors=20, max_inter_neighbors=12):
    """Construct bidirectional spatial edges with degree limits.

    Edge types:
        0: intra-chain
        1: inter-chain

    Returns:
        edge_index: [2, E]
        edge_dist: [E]
        edge_type: [E]
    """
    num_nodes = len(pos)
    pairs = cKDTree(pos).query_pairs(r=cutoff, output_type="ndarray").reshape(-1, 2)
    distance = np.linalg.norm(pos[pairs[:, 0]] - pos[pairs[:, 1]], axis=-1)
    inter_mask = chain_id[pairs[:, 0]] != chain_id[pairs[:, 1]]
    selected_indices = []
    for edge_type, max_neighbors in ((0, max_intra_neighbors), (1, max_inter_neighbors)):
        candidate_indices = np.flatnonzero(inter_mask == bool(edge_type))
        order = candidate_indices[np.argsort(distance[candidate_indices], kind="stable")]
        degree = np.zeros(num_nodes, dtype=np.int32)
        for idx in order:
            src, dst = pairs[idx]
            if degree[src] < max_neighbors and degree[dst] < max_neighbors:
                selected_indices.append(idx)
                degree[src] += 1
                degree[dst] += 1
    selected_indices = np.asarray(selected_indices, dtype=np.int64)
    selected_pairs = pairs[selected_indices]
    selected_dist = distance[selected_indices]
    selected_type = chain_id[selected_pairs[:, 0]] != chain_id[selected_pairs[:, 1]]
    edge_index = np.concatenate([selected_pairs.T, selected_pairs[:, ::-1].T], axis=1)
    edge_dist = np.concatenate([selected_dist, selected_dist])
    edge_type = np.concatenate([selected_type, selected_type])

    return (
        torch.tensor(edge_index, dtype=torch.long),
        torch.tensor(edge_dist, dtype=torch.float32),
        torch.tensor(edge_type, dtype=torch.long)
    )


def build_pmhc_graph(peptide, hla_sequence, peptide_coords, hla_coords, edge_cutoff=10, max_intra_neighbors=20, max_inter_neighbors=12):
    """Build one pMHC residue graph.

    Node order:
        [Peptide residues, HLA residues]
    """
    peptide_len = len(peptide)
    hla_len = len(hla_sequence)
    aa_id = encode_sequence(peptide + hla_sequence)
    chain_id = torch.cat([torch.zeros(peptide_len, dtype=torch.long), torch.ones(hla_len, dtype=torch.long)])
    seq_pos = torch.cat([torch.arange(peptide_len), torch.arange(hla_len)]).long()
    hla34_pos = torch.tensor([-1] * peptide_len + [HLA34_LOOKUP.get(i, -1) for i in range(hla_len)], dtype=torch.long)
    pos = np.concatenate([peptide_coords, hla_coords], axis=0).astype(np.float32)
    edge_index, edge_dist, edge_type = build_edge_index(pos, chain_id.numpy(), edge_cutoff, max_intra_neighbors, max_inter_neighbors)
    graph = Data(
        aa_id=aa_id,
        chain_id=chain_id,
        seq_pos=seq_pos,
        hla34_pos=hla34_pos,
        pos=torch.tensor(pos, dtype=torch.float32),
        edge_index=edge_index,
        edge_dist=edge_dist,
        edge_type=edge_type
    )

    return graph


class StructureDataset(Dataset):
    def __init__(self, data_path, hla_col="hla_sequence", edge_cutoff=10, max_intra_neighbors=20, max_inter_neighbors=12):
        super().__init__()
        self.data_path = Path(data_path)
        self.hla_col = hla_col
        self.edge_cutoff = edge_cutoff
        self.max_intra_neighbors=max_intra_neighbors
        self.max_inter_neighbors=max_inter_neighbors
        required_cols = ["peptide", "hla_sequence", "hla34", "structure", "label", "affinity_bin"]
        self.df = pd.read_csv(self.data_path, usecols=required_cols)

    def __len__(self):
        return len(self.df)

    def load_graph(self, row):
        peptide = row["peptide"]
        hla_sequence = row["hla_sequence"]
        pdb_path = Path(row["structure"])
        peptide_coords, hla_coords = read_pmhc_pdb(pdb_path)
        graph = build_pmhc_graph(peptide, hla_sequence, peptide_coords, hla_coords, self.edge_cutoff, self.max_intra_neighbors, self.max_inter_neighbors)

        return graph

    def __getitem__(self, index):
        row = self.df.iloc[index]
        peptide = row["peptide"]
        hla = row[self.hla_col]
        graph = self.load_graph(row)
        label = float(row["label"])
        affinity_bin = (-1 if pd.isna(row["affinity_bin"]) else int(row["affinity_bin"]))

        return {
            "peptide": encode_sequence(peptide),
            "hla": encode_sequence(hla),
            "graph": graph,
            "label": torch.tensor(label, dtype=torch.float32),
            "affinity_bin": torch.tensor(affinity_bin, dtype=torch.long)
        }


def structure_collate_fn(batch):
    peptide = pad_sequence([item["peptide"] for item in batch], batch_first=True, padding_value=PAD_ID)
    hla = pad_sequence([item["hla"] for item in batch], batch_first=True, padding_value=PAD_ID)
    graphs = Batch.from_data_list([item["graph"] for item in batch])
    affinity_bin = torch.stack([item["affinity_bin"] for item in batch])

    return {
        "peptide": peptide,
        "hla": hla,
        "peptide_mask": peptide != PAD_ID,
        "hla_mask": hla != PAD_ID,
        "graph": graphs,
        "label": torch.stack([item["label"] for item in batch]),
        "affinity_bin": affinity_bin,
        "affinity_mask": affinity_bin != -1
    }


def structure_dataloader(data_path, hla_col="hla_sequence", batch_size=32, shuffle=True,
                         num_workers=4, drop_last=True, edge_cutoff=10.0,):
    dataset = StructureDataset(data_path, hla_col, edge_cutoff)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        collate_fn=structure_collate_fn,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    return loader