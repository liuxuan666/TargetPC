#!/usr/bin/env python3
import os, pickle
import numpy as np
import pandas as pd
import torch
from CellPretrain import train_dae
from Utils import datacompile, esm2_feature, esmif_feature, split_by_ratio, PairDataset, encode_df
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from Process import train_supervised, evaluate_clf
from Model import MultiModalFusionClassifier
import random
from sklearn.preprocessing import LabelEncoder

def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
seed_everything(42)

rd = 42 # random seed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
need_aug = False
#Original data file
pairs, cell_tissue = datacompile("../data/PepCell_Pairs.csv", neg_fold=5, seed=rd)
PEP = pd.read_csv('../data/PEP.csv', index_col=0)
PDB = "../data/3D_structure"
CNV = pd.read_csv('../data/CNV.csv', index_col=0)
EXP = pd.read_csv('../data/EXP.csv', index_col=0)
#Divide into CV/Independent set with three mode='rd','pep','cell'

CV, Independent = split_by_ratio(pairs, test_ratio=0.2, mode='rd', seed=rd)
# with open('../data/splits_rd.pkl', 'wb') as f:
#     pickle.dump((CV, Independent), f)
# with open('../data/splits_cell.pkl', 'rb') as f:
#     CV, Independent = pickle.load(f)

#%% Feature extraction of anti-cancer peptides and cell lines
# Pretraining the encoder of peptide feature
le = LabelEncoder()
pepid = list(PEP.index)
PEP_seq = esm2_feature(list(zip(PEP.index, PEP['Sequence'])))
PEP_seq = pd.DataFrame(PEP_seq, index=pepid)
PEP_str = esmif_feature(PDB)

PEP['Group'] = le.fit_transform(PEP['Group'])

# Pretraining the encoder of cell line feature
CNV = pd.DataFrame(CNV, index=CNV.index, columns=CNV.columns).astype('float32')
EXP = pd.DataFrame(EXP, index=EXP.index, columns=EXP.columns).astype('float32')
enc_exp = train_dae(EXP, name="EXP",
                    z_dim=256, hidden=(512,256),
                    epochs=500, lr=1e-3, batch=128,
                    sigma=0.15, mask_p=0.15, save_dir="Results")

enc_cnv = train_dae(CNV, name="CNV",
                    z_dim=256, hidden=(512,256),
                    epochs=500, lr=1e-3, batch=128,
                    sigma=0.15, mask_p=0.15, save_dir="Results")
EXP = encode_df(EXP, enc_exp)
CNV = encode_df(CNV, enc_cnv)

cell_tissue_encoded = le.fit_transform(cell_tissue.values)
cell_tissue = pd.Series(cell_tissue_encoded, index=cell_tissue.index, name='Tissue')
    
#%%Model training and testing
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rd)
X_df = CV[[0,1]].values; Y_df = CV[2].values
ind_set = PairDataset(Independent, PEP_seq, PEP_str, CNV, EXP, cell_tissue, PEP['Group'])
ind_loader = DataLoader(ind_set, batch_size=256, shuffle=False)
fold_metrics=[]
best_auroc = -1.0
best_weights = None
w_aux = 0.3
w_distil = 0.1

for k, (tr_idx, va_idx) in enumerate(kf.split(X_df, Y_df), start=1):
    print(f"\n===== Fold {k}/5 =====")
    tr_df = CV.iloc[tr_idx].reset_index(drop=True)
    va_df = CV.iloc[va_idx].reset_index(drop=True)

    train_set = PairDataset(tr_df, PEP_seq, PEP_str, CNV, EXP, cell_tissue, PEP['Group'])
    val_set   = PairDataset(va_df, PEP_seq, PEP_str, CNV, EXP, cell_tissue, PEP['Group'])
    tr_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    va_loader = DataLoader(val_set, batch_size=128, shuffle=False)
    
    model = MultiModalFusionClassifier(PEP_seq.shape[1], PEP_str.shape[1], CNV.shape[1], EXP.shape[1],
                                       hidden=(256,128,64), p_drop=0.2, fusion='concat')
    teacher_save = os.path.join('Results', f'fold{k}_model.pt')
    model = train_supervised(model, tr_loader, va_loader, epochs=200, lr=1e-4, 
                             patience=15, save_path=teacher_save,
                             w_aux=w_aux, w_distil=w_distil)
    
    m = model.to(device)
    val_metrics = evaluate_clf(m, ind_loader)
    print('================indepent testing=================')
    print({k: f"{float(val_metrics[k]):.4f}" for k in ['auroc','auprc','acc','f1']})
    fold_metrics.append(val_metrics)

mean = {k: float(np.mean([d[k] for d in fold_metrics])) for k in ['auroc','auprc','acc','f1']}
print(mean)  
    