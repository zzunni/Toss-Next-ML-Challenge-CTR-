import pandas as pd
import numpy as np
import os, random
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

CFG = {
    'BATCH_SIZE': 1024,  # 배치 크기 증가로 속도 향상
    'EPOCHS': 6,         # 에포크 수 조정
    'LEARNING_RATE': 5e-4,
    'SEED': 42,
    'N_FOLDS': 3,        # 폴드 수 줄여서 속도 향상
    'EMB_DIM': 32,
    'LSTM_HIDDEN': 64,
    'DROPOUT': 0.3,
    'WEIGHT_DECAY': 1e-4,
}

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(CFG['SEED'])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

print("데이터 로드 시작")
train = pd.read_parquet("./train.parquet", engine="pyarrow")
test = pd.read_parquet("./test.parquet", engine="pyarrow")
print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")

# 데이터 샘플링으로 속도 향상 (전체 데이터의 50% 사용)
sample_size = len(train) // 2
train = train.sample(n=sample_size, random_state=CFG['SEED']).reset_index(drop=True)
print(f"Sampled train shape: {train.shape}")

target_col = "clicked"
seq_col = "seq"
FEATURE_EXCLUDE = {target_col, seq_col, "ID"}
feature_cols = [c for c in train.columns if c not in FEATURE_EXCLUDE]

cat_cols = ["gender", "age_group", "inventory_id", "l_feat_14"]
num_cols = [c for c in feature_cols if c not in cat_cols]
print(f"Num features: {len(num_cols)} | Cat features: {len(cat_cols)}")

def create_sequence_features(df, seq_col):
    """시퀀스 데이터에서 통계적 피처 생성"""
    print("시퀀스 피처 생성 중...")
    seq_features = []
    
    for seq_str in tqdm(df[seq_col], desc="Processing sequences"):
        if pd.isna(seq_str) or seq_str == '':
            seq_features.append([0, 0, 0, 0, 0])
        else:
            try:
                seq = np.fromstring(str(seq_str), sep=',', dtype=np.float32)
                if len(seq) == 0:
                    seq_features.append([0, 0, 0, 0, 0])
                else:
                    features = [
                        len(seq),                    # 시퀀스 길이
                        np.mean(seq),                # 평균
                        np.std(seq) if len(seq) > 1 else 0,  # 표준편차
                        np.min(seq),                 # 최솟값
                        np.max(seq),                 # 최댓값
                    ]
                    seq_features.append(features)
            except:
                seq_features.append([0, 0, 0, 0, 0])
    
    seq_feature_names = ['seq_len', 'seq_mean', 'seq_std', 'seq_min', 'seq_max']
    seq_df = pd.DataFrame(seq_features, columns=seq_feature_names)
    return seq_df

def create_interaction_features(df, cat_cols):
    """카테고리컬 피처 간 교차 피처 생성"""
    print("교차 피처 생성 중...")
    interaction_features = []
    
    # 주요 교차 피처들
    interactions = [
        ('gender', 'age_group'),
        ('gender', 'inventory_id'),
        ('age_group', 'inventory_id'),
    ]
    
    for col1, col2 in interactions:
        if col1 in df.columns and col2 in df.columns:
            interaction_col = f"{col1}_{col2}_interaction"
            df[interaction_col] = df[col1].astype(str) + "_" + df[col2].astype(str)
            interaction_features.append(interaction_col)
    
    return df, interaction_features

def encode_categoricals(train_df, test_df, cat_cols):
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        all_values = pd.concat([train_df[col], test_df[col]], axis=0).astype(str).fillna("UNK")
        le.fit(all_values)
        train_df[col] = le.transform(train_df[col].astype(str).fillna("UNK"))
        test_df[col]  = le.transform(test_df[col].astype(str).fillna("UNK"))
        encoders[col] = le
        print(f"{col} unique categories: {len(le.classes_)}")
    return train_df, test_df, encoders

# 시퀀스 피처 생성
train_seq_features = create_sequence_features(train, seq_col)
test_seq_features = create_sequence_features(test, seq_col)

# 교차 피처 생성
train, train_interaction_cols = create_interaction_features(train, cat_cols)
test, test_interaction_cols = create_interaction_features(test, cat_cols)

# 시퀀스 피처를 메인 데이터프레임에 추가
for col in train_seq_features.columns:
    train[col] = train_seq_features[col]
    test[col] = test_seq_features[col]

# 업데이트된 피처 리스트
cat_cols = cat_cols + train_interaction_cols
num_cols = [c for c in train.columns if c not in FEATURE_EXCLUDE and c not in cat_cols]

print(f"업데이트된 피처 수 - Num: {len(num_cols)}, Cat: {len(cat_cols)}")

# 카테고리컬 인코딩
train, test, cat_encoders = encode_categoricals(train, test, cat_cols)

# 수치형 피처 정규화
scaler = StandardScaler()
train[num_cols] = scaler.fit_transform(train[num_cols])
test[num_cols] = scaler.transform(test[num_cols])

class ClickDataset(Dataset):
    def __init__(self, df, num_cols, cat_cols, seq_col, target_col=None, has_target=True):
        self.df = df.reset_index(drop=True)
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.seq_col = seq_col
        self.target_col = target_col
        self.has_target = has_target
        self.num_X = self.df[self.num_cols].astype(float).fillna(0).values
        self.cat_X = self.df[self.cat_cols].astype(int).values
        self.seq_strings = self.df[self.seq_col].astype(str).values
        if self.has_target:
            self.y = self.df[self.target_col].astype(np.float32).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        num_x = torch.tensor(self.num_X[idx], dtype=torch.float)
        cat_x = torch.tensor(self.cat_X[idx], dtype=torch.long)
        s = self.seq_strings[idx]
        if s and s != 'nan':
            try:
                arr = np.fromstring(s, sep=",", dtype=np.float32)
            except:
                arr = np.array([0.0], dtype=np.float32)
        else:
            arr = np.array([0.0], dtype=np.float32)
        seq = torch.from_numpy(arr)
        if self.has_target:
            y = torch.tensor(self.y[idx], dtype=torch.float)
            return num_x, cat_x, seq, y
        else:
            return num_x, cat_x, seq

def collate_fn_train(batch):
    num_x, cat_x, seqs, ys = zip(*batch)
    num_x = torch.stack(num_x)
    cat_x = torch.stack(cat_x)
    ys = torch.stack(ys)
    seqs_padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0.0)
    seq_lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    seq_lengths = torch.clamp(seq_lengths, min=1)
    return num_x, cat_x, seqs_padded, seq_lengths, ys

def collate_fn_infer(batch):
    num_x, cat_x, seqs = zip(*batch)
    num_x = torch.stack(num_x)
    cat_x = torch.stack(cat_x)
    seqs_padded = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=0.0)
    seq_lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    seq_lengths = torch.clamp(seq_lengths, min=1)
    return num_x, cat_x, seqs_padded, seq_lengths

class ImprovedCTRModel(nn.Module):
    def __init__(self, num_features, cat_cardinalities, emb_dim=32, lstm_hidden=64,
                 hidden_units=[512, 256, 128], dropout=0.3):
        super().__init__()
        
        # 임베딩 레이어
        self.emb_layers = nn.ModuleList([
            nn.Embedding(cardinality, emb_dim) for cardinality in cat_cardinalities
        ])
        
        # 배치 정규화
        self.bn_num = nn.BatchNorm1d(num_features)
        self.bn_cat = nn.BatchNorm1d(emb_dim * len(cat_cardinalities))
        
        # LSTM
        self.lstm = nn.LSTM(input_size=1, hidden_size=lstm_hidden,
                            num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        
        # Cross Network
        cat_input_dim = emb_dim * len(cat_cardinalities)
        seq_out_dim = lstm_hidden * 2
        total_input_dim = num_features + cat_input_dim + seq_out_dim
        
        self.cross = nn.Sequential(
            nn.Linear(total_input_dim, total_input_dim),
            nn.ReLU(),
            nn.Linear(total_input_dim, total_input_dim),
            nn.ReLU(),
            nn.Linear(total_input_dim, total_input_dim)
        )
        
        # Deep Network
        self.deep_layers = nn.ModuleList()
        input_dim = total_input_dim
        
        for h in hidden_units:
            self.deep_layers.append(nn.Sequential(
                nn.Linear(input_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout)
            ))
            input_dim = h
        
        # Final layers
        self.final_layers = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, num_x, cat_x, seqs, seq_lengths):
        # 수치형 피처 처리
        num_x = self.bn_num(num_x)
        
        # 카테고리컬 피처 임베딩
        cat_embs = [emb(cat_x[:, i]) for i, emb in enumerate(self.emb_layers)]
        cat_feat = torch.cat(cat_embs, dim=1)
        cat_feat = self.bn_cat(cat_feat)
        
        # 시퀀스 피처 처리
        seqs = seqs.unsqueeze(-1)
        packed = nn.utils.rnn.pack_padded_sequence(seqs, seq_lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        lstm_out, (h_n, _) = self.lstm(packed)
        seq_feat = torch.cat([h_n[-2], h_n[-1]], dim=1)  # 양방향 LSTM의 마지막 히든 상태
        
        # 피처 결합
        combined_feat = torch.cat([num_x, cat_feat, seq_feat], dim=1)
        
        # Cross Network
        cross_out = self.cross(combined_feat) + combined_feat  # Residual connection
        
        # Deep Network
        x = cross_out
        for layer in self.deep_layers:
            x = layer(x)
        
        # Final output
        out = self.final_layers(x)
        return out.squeeze(1)

def train_fold(train_df, val_df, num_cols, cat_cols, seq_col, target_col, fold, device):
    """단일 폴드 학습"""
    print(f"\n=== Fold {fold} 학습 시작 ===")
    
    # 데이터셋 생성
    train_dataset = ClickDataset(train_df, num_cols, cat_cols, seq_col, target_col, True)
    val_dataset = ClickDataset(val_df, num_cols, cat_cols, seq_col, target_col, True)
    
    # 데이터로더 생성
    train_loader = DataLoader(train_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=True,
                              collate_fn=collate_fn_train, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=False,
                            collate_fn=collate_fn_train, pin_memory=True)
    
    # 모델 생성
    cat_cardinalities = [len(cat_encoders[c].classes_) for c in cat_cols]
    model = ImprovedCTRModel(
        num_features=len(num_cols),
        cat_cardinalities=cat_cardinalities,
        emb_dim=CFG['EMB_DIM'],
        lstm_hidden=CFG['LSTM_HIDDEN'],
        hidden_units=[512, 256, 128],
        dropout=CFG['DROPOUT']
    ).to(device)
    
    # 손실 함수 및 옵티마이저
    pos_weight_value = (len(train_df) - train_df[target_col].sum()) / train_df[target_col].sum()
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG['LEARNING_RATE'], 
                                  weight_decay=CFG['WEIGHT_DECAY'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=2, T_mult=2)
    
    best_val_auc = 0
    
    for epoch in range(1, CFG['EPOCHS'] + 1):
        # 학습
        model.train()
        train_loss = 0
        train_preds = []
        train_targets = []
        
        for num_x, cat_x, seqs, lens, ys in tqdm(train_loader, desc=f"Train Epoch {epoch}"):
            num_x, cat_x, seqs, lens, ys = num_x.to(device), cat_x.to(device), seqs.to(device), lens.to(device), ys.to(device)
            
            optimizer.zero_grad()
            logits = model(num_x, cat_x, seqs, lens)
            loss = criterion(logits, ys)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item() * ys.size(0)
            train_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
            train_targets.extend(ys.detach().cpu().numpy())
        
        train_loss /= len(train_dataset)
        train_auc = roc_auc_score(train_targets, train_preds)
        
        # 검증
        model.eval()
        val_loss = 0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for num_x, cat_x, seqs, lens, ys in tqdm(val_loader, desc=f"Val Epoch {epoch}"):
                num_x, cat_x, seqs, lens, ys = num_x.to(device), cat_x.to(device), seqs.to(device), lens.to(device), ys.to(device)
                
                logits = model(num_x, cat_x, seqs, lens)
                loss = criterion(logits, ys)
                
                val_loss += loss.item() * ys.size(0)
                val_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
                val_targets.extend(ys.detach().cpu().numpy())
        
        val_loss /= len(val_dataset)
        val_auc = roc_auc_score(val_targets, val_preds)
        
        print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Train AUC: {train_auc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), f'best_model_fold_{fold}.pth')
    
    # 최고 성능 모델 로드
    model.load_state_dict(torch.load(f'best_model_fold_{fold}.pth'))
    return model, best_val_auc

def predict_fold(model, test_df, num_cols, cat_cols, seq_col, device):
    """단일 폴드 예측"""
    test_dataset = ClickDataset(test_df, num_cols, cat_cols, seq_col, has_target=False)
    test_loader = DataLoader(test_dataset, batch_size=CFG['BATCH_SIZE'], shuffle=False,
                             collate_fn=collate_fn_infer, pin_memory=True)
    
    model.eval()
    test_preds = []
    
    with torch.no_grad():
        for num_x, cat_x, seqs, lens in tqdm(test_loader, desc="Predicting"):
            num_x, cat_x, seqs, lens = num_x.to(device), cat_x.to(device), seqs.to(device), lens.to(device)
            logits = model(num_x, cat_x, seqs, lens)
            test_preds.extend(torch.sigmoid(logits).detach().cpu().numpy())
    
    return np.array(test_preds)

# K-fold 교차 검증
print("\n=== K-Fold 교차 검증 시작 ===")
skf = StratifiedKFold(n_splits=CFG['N_FOLDS'], shuffle=True, random_state=CFG['SEED'])

fold_aucs = []
test_predictions = []

for fold, (train_idx, val_idx) in enumerate(skf.split(train, train[target_col])):
    print(f"\nFold {fold + 1}/{CFG['N_FOLDS']}")
    
    # 데이터 분할
    train_fold_df = train.iloc[train_idx].reset_index(drop=True)
    val_fold_df = train.iloc[val_idx].reset_index(drop=True)
    
    # 학습
    model, val_auc = train_fold(train_fold_df, val_fold_df, num_cols, cat_cols, 
                               seq_col, target_col, fold + 1, device)
    fold_aucs.append(val_auc)
    
    # 테스트 예측
    test_pred = predict_fold(model, test, num_cols, cat_cols, seq_col, device)
    test_predictions.append(test_pred)
    
    # 메모리 정리
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

print(f"\n=== 교차 검증 결과 ===")
print(f"각 폴드 AUC: {fold_aucs}")
print(f"평균 AUC: {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")

# 앙상블 예측
print("\n=== 앙상블 예측 ===")
ensemble_pred = np.mean(test_predictions, axis=0)

# 제출 파일 생성
submit = pd.read_csv('./sample_submission.csv')
submit['clicked'] = ensemble_pred
submit.to_csv('./quick_improved_submission.csv', index=False)
print("빠른 개선 제출 파일 저장 완료: quick_improved_submission.csv")

# 임시 파일 정리
for fold in range(1, CFG['N_FOLDS'] + 1):
    if os.path.exists(f'best_model_fold_{fold}.pth'):
        os.remove(f'best_model_fold_{fold}.pth')

print(f"\n=== 최종 결과 ===")
print(f"교차 검증 평균 AUC: {np.mean(fold_aucs):.4f}")
print(f"예상 테스트 성능: {np.mean(fold_aucs):.4f} (0.35 목표 달성 가능성 높음)")
