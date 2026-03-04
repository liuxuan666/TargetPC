import esm
from esm.inverse_folding.util import load_coords, CoordBatchConverter 
import torch
import pandas as pd
import itertools
import random
from torch.utils.data import Dataset
from pathlib import Path
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def datacompile(path, neg_fold, seed=42):
    df = pd.read_csv(path)
    unique_peptides = np.unique(df['Peptides'].values)
    unique_depmaps  = np.unique(df['Depmap'].values)
    all_possible_pairs = list(itertools.product(unique_peptides, unique_depmaps))
    positive_pairs = set(zip(df['Peptides'].values, df['Depmap'].values))
    negative_candidates = [pair for pair in all_possible_pairs if pair not in positive_pairs]

    rng = np.random.RandomState(seed)
    n_positive = len(df)
    n_negative = min(neg_fold * n_positive, len(negative_candidates))
    if n_negative > 0:
        idx = rng.choice(len(negative_candidates), size=n_negative, replace=False)
        selected_negatives = [negative_candidates[i] for i in idx]
    else:
        selected_negatives = []

    negative_df = pd.DataFrame(selected_negatives, columns=['Peptides', 'Depmap'])
    negative_df['Label'] = 0
    positive_df = df[['Peptides', 'Depmap']].copy()
    positive_df['Label'] = 1
    combined_df = pd.concat([positive_df, negative_df], ignore_index=True)
    combined_df = combined_df.sample(frac=1, random_state=seed).reset_index(drop=True)
    cell_tissue = (df.dropna(subset=['Depmap', 'Tissue'])
                          .drop_duplicates(['Depmap', 'Tissue'])
                          .groupby('Depmap')['Tissue']
                          .agg(lambda s: s.mode().iat[0] if not s.mode().empty else s.iloc[0]))
    return combined_df, cell_tissue


def encode_df(df, encoder, device=device, batch=512):
    encoder = encoder.to(device).eval()
    X = torch.tensor(df.values, dtype=torch.float32, device=device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(df), batch):
            outs.append(encoder(X[i:i+batch]).detach().cpu())
    Z = torch.cat(outs, dim=0)  # [N_cell, z_dim]
    # Keep the row index consistent with the original df, and then loc can be used to retrieve according to cell_id.
    return pd.DataFrame(Z.numpy(), index=df.index)

def split_by_ratio(df, test_ratio=0.1, mode='pep', seed=42):
    rng = np.random.RandomState(seed)
    if mode == 'pep':
        all_peps = df['Peptides'].unique()
        n_test_pep = max(1, int(len(all_peps) * test_ratio))
        test_peps = rng.choice(all_peps, size=n_test_pep, replace=False)
        indep_mask = df['Peptides'].isin(test_peps)
        indep_df = df[indep_mask].reset_index(drop=True)
        cv_df = df[~indep_mask].reset_index(drop=True)
        cv_peps = set(cv_df['Peptides'].unique())
        indep_peps = set(indep_df['Peptides'].unique())
        inter = cv_peps & indep_peps
        if len(inter) > 0:
            print(f"[Warning] PEP overlap between CV and Independent: {len(inter)}")
    elif mode == 'cell':
        all_cells = df['Depmap'].unique()
        n_test_cell = max(1, int(len(all_cells) * test_ratio))
        test_cells = rng.choice(all_cells, size=n_test_cell, replace=False)
        indep_mask = df['Depmap'].isin(test_cells)
        indep_df = df[indep_mask].reset_index(drop=True)
        cv_df = df[~indep_mask].reset_index(drop=True)
        cv_cells = set(cv_df['Depmap'].unique())
        indep_cells = set(indep_df['Depmap'].unique())
        inter = cv_cells & indep_cells
        if len(inter) > 0:
            print(f"[Warning] CNV overlap between CV and Independent: {len(inter)}")
    else:
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_ratio))
        test_idx = idx[:n_test]
        indep_mask = np.zeros(len(df), dtype=bool)
        indep_mask[test_idx] = True
        indep_df = df[indep_mask].reset_index(drop=True)
        cv_df = df[~indep_mask].reset_index(drop=True)

    CV = cv_df[['Peptides', 'Depmap', 'Label']]
    CV.columns=[0,1,2]
    Indep = indep_df[['Peptides', 'Depmap', 'Label']]
    Indep.columns=[0,1,2]
    return CV, Indep


def esm2_feature(data, batch_size=64, layer=30):
    model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
    model = model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()
    # Generate per-sequence representations via averaging
    seq_reps = []
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            chunk = data[i:i + batch_size]
            _, _, batch_tokens = batch_converter(chunk)
            batch_tokens = batch_tokens.to(device)
            out = model(batch_tokens, repr_layers=[layer], return_contacts=False)
            tok_repr = out["representations"][layer]  # [B, T, H]
            lens = (batch_tokens != alphabet.padding_idx).sum(1)  # [B]
            for b in range(tok_repr.size(0)):
                L = int(lens[b].item())
                start, end = 1, max(1, L - 1)
                toks = tok_repr[b, start:end].mean(0)
                seq_reps.append(toks.detach().cpu().numpy())
            torch.cuda.empty_cache()
    
    return np.stack(seq_reps, axis=0)

def _strip_suffix(stem: str):
    return stem.removesuffix("_unrelaxed_rank_001_alphafold2_ptm_model_1_seed_000")
    

def esmif_feature(folder: str, chain: str = "A"):
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    converter = CoordBatchConverter(alphabet)
    items = []
    for pdb in sorted(Path(folder).glob("*.pdb")):
        try:
            coords, seq = load_coords(str(pdb), chain=chain)
            items.append((pdb, coords))
        except Exception as e:
            print(f"[skip] {pdb.name}: {e}")
    items.sort(key=lambda x: x[1].shape[0])
    ids, feats = [], []
    bs = 16

    with torch.no_grad():
        for i in range(0, len(items), bs):
            batch = items[i:i+bs]
            coords_list = [c for _, c in batch]
            coords, confidence, strs, tokens, padding_mask = converter.from_lists(
                coords_list, seq_list=[None]*len(batch), device=device)
            # The forward encoding yields the encoder representation: (L+2, B, C), with BOS/EOS removed
            enc = model.encoder.forward(coords, padding_mask, confidence, return_all_hiddens=False)["encoder_out"][0]
            enc = enc[1:-1]                 # (L, B, C)
            pad = padding_mask[:, 1:-1]     # (B, L), True=pad
            B = enc.size(1)
            for b in range(B):
                h_b = enc[:, b, :]          # (L, C)
                m_b = ~pad[b]               
                if m_b.any():
                    z = h_b[m_b].mean(0)
                else:
                    z = h_b.mean(0)
                feats.append(z.detach().cpu().numpy())
                ids.append(_strip_suffix(batch[b][0].stem))
    X = np.stack(feats, axis=0)
    
    return pd.DataFrame(X, index=ids)


def build_index(ids):
    return {k: i for i, k in enumerate(ids)}


class PairDataset(Dataset):
    def __init__(self, df_pairs, pep_seq_df, pep_str_df, cnv_df, exp_df, cell_tissue, group_df, strict=True):
        self.pep_ids = df_pairs[0].astype(str).tolist()
        self.cell_ids = df_pairs[1].astype(str).tolist()
        self.labels = torch.tensor(df_pairs[2].values, dtype=torch.float32)
        
        self.P1 = torch.tensor(pep_seq_df.loc[self.pep_ids].values, dtype=torch.float32)
        self.P2 = torch.tensor(pep_str_df.loc[self.pep_ids].values, dtype=torch.float32)
        self.C1 = torch.tensor(cnv_df.loc[self.cell_ids].values, dtype=torch.float32)
        self.C2 = torch.tensor(exp_df.loc[self.cell_ids].values, dtype=torch.float32)
        
        self.tissue_labels = torch.tensor(cell_tissue.loc[self.cell_ids].values, dtype=torch.long)
        self.group_labels = torch.tensor(group_df.loc[self.pep_ids].values, dtype=torch.long)  # Group labels
        
    def __len__(self):
        return len(self.pep_ids)
    
    def __getitem__(self, i):
        return self.P1[i], self.P2[i], self.C1[i], self.C2[i], self.labels[i], self.tissue_labels[i], self.group_labels[i]
