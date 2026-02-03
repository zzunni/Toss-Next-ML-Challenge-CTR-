# CTR 광고 클릭 예측 모델 (Toss Next ML Challenge)

> **데이콘 Toss Next ML Challenge : 광고 예측 모델 개발**  
> **리더보드 순위: 총 2,780명 중 176등**

광고 노출 시 사용자의 클릭 여부를 예측하는 CTR(Click-Through Rate) 이진 분류 모델 프로젝트입니다.  
PyTorch 기반의 Wide & Deep + 시퀀스(LSTM/Attention) 하이브리드 구조와 다양한 피처 엔지니어링을 적용했습니다.

---

## 📌 목차

- [대회 개요](#-대회-개요)
- [프로젝트 개요](#-프로젝트-개요)
- [데이터 설명](#-데이터-설명)
- [프로젝트 구조](#-프로젝트-구조)
- [모델 아키텍처](#-모델-아키텍처)
- [피처 엔지니어링](#-피처-엔지니어링)
- [실험 및 학습 설정](#-실험-및-학습-설정)
- [실행 방법](#-실행-방법)
- [의존성](#-의존성)
- [결과 및 제출](#-결과-및-제출)
- [라이선스](#-라이선스)

---

## 🏆 대회 개요

| 항목 | 내용 |
|------|------|
| **대회명** | 데이콘 Toss Next ML Challenge : 광고 예측 모델 개발 |
| **주최** | 데이콘 × Toss |
| **과제** | 광고 노출 로그 기반 사용자 클릭(CTR) 이진 분류 |
| **평가 지표** | AUC (Area Under ROC Curve) |
| **참가자 수** | 2,780명 |
| **본 프로젝트 순위** | **176등** |

---

## 📋 프로젝트 개요

- **목표**: Train/Test parquet 데이터를 이용해 각 샘플의 `clicked`(0/1) 확률을 예측.
- **접근**:  
  - 수치형/범주형/시퀀스(seq) 피처를 통합하는 **Wide & Deep + 시퀀스 모델** 설계  
  - 시퀀스에서 통계 피처 추출, 카테고리컬 교차 피처, Label Encoding, StandardScaler 정규화  
  - 5-Fold Stratified K-Fold 교차 검증 및 폴드별 예측 앙상블  
- **산출물**: `improved_submission.csv` 

---

## 📊 데이터 설명

### 데이터 형식 및 크기

- **Train**: `train.parquet` — 학습용 샘플 (행 × 열)
- **Test**: `test.parquet` — 제출용 예측 대상
- **제출 형식**: `sample_submission.csv` — `ID`, `clicked` (예측 확률)

### 컬럼 카테고리

| 카테고리 | 설명 | 예시 컬럼 |
|----------|------|-----------|
| **Target** | 예측 대상 | `clicked` (0: 미클릭, 1: 클릭) |
| **Identifier** | 샘플 식별자 | `ID` |
| **Sequence** | 사용자 행동 시퀀스 | `seq` (쉼표로 구분된 이전 광고 클릭 기록) |
| **Demographic** | 사용자 인구통계 | `gender`, `age_group` |
| **Context** | 노출 맥락 | `inventory_id` (광고 노출 위치) |
| **Temporal** | 시간 정보 | `day_of_week`, `hour` |
| **Item Features** | 광고 속성 | `I_feat_*` (광고 자체 특징, 일부는 `l_feat_14` 등으로 사용) |
| **Feature** | 기타 피처(미공개) | `feat_a_*`, `feat_b_*`, `feat_c_*`, `feat_d_*`, `feat_e_*` |
| **History** | 과거 인기도/히스토리 | `history_*` |

### 타겟 불균형

- 클릭률(CTR)이 낮아 **클릭(1)이 소수 클래스**입니다.  
- 학습 시 `BCEWithLogitsLoss`의 `pos_weight`로 불균형을 반영했습니다.

---

## 📁 프로젝트 구조

```
CTR_Project/
├── README.md                          # 본 문서
├── train.parquet                      # 학습 데이터 (프로젝트 내 또는 링크)
├── test.parquet                       # 테스트 데이터
├── sample_submission.csv              # 제출 양식 (ID, clicked)
│
├── sample_data_analysis.py           # 샘플 기반 EDA (전체 통계 + 컬럼/시퀀스/품질 분석)
├── data_analysis_report.py           # 전체 데이터 EDA (matplotlib/seaborn 활용)
├── lightweight_analysis.py           # 경량 EDA (소량 샘플로 빠른 탐색)
│
├── improved_ctr_model.py             # 메인 학습/추론: Wide&Deep + LSTM + Attention + CrossNet
├── quick_improved_model.py          # 빠른 실험용: 샘플링 + 단순화된 모델
│
├── output/
│   ├── analysis_summary.txt          # EDA 요약 (클릭률, 불균형, 전처리 전략 등)
│   ├── preprocessing_strategy.json # 전처리/검증/메모리 전략 정리
│   └── sample_data.parquet          # 분석용 샘플 데이터 (선택)
│
├── improved_submission.csv           # 개선 모델 제출 파일 (주요 제출)
├── quick_improved_submission.csv    # quick_improved_model 제출 파일
└── ctr_env/                          # 가상환경 (선택)
```

---

## 🧠 모델 아키텍처

### 1. `improved_ctr_model.py` — ImprovedWideDeepCTR

- **입력**
  - **수치형**: 배치 정규화 후 그대로 사용
  - **범주형**: Embedding → concat → BatchNorm  
    - 범주: `gender`, `age_group`, `inventory_id`, `l_feat_14` + 교차 피처
  - **시퀀스(`seq`)**:  
    - Raw sequence → Bidirectional LSTM → **Multi-Head Attention** → Global Average Pooling

- **구조 요약**
  - **Cross Network**: 결합된 벡터에 대한 Cross Layer로 명시적 피처 교차
  - **Deep Part**: 잔차 연결(Residual)이 있는 MLP (1024 → 512 → 256 → 128)
  - **출력**: 최종 MLP → logit 1개 → Sigmoid로 클릭 확률

- **학습**
  - `BCEWithLogitsLoss(pos_weight=...)`, AdamW, CosineAnnealingWarmRestarts  
  - Gradient clipping, Early stopping(patience=3), 폴드별 best 모델 저장 후 앙상블

### 2. `quick_improved_model.py` — ImprovedCTRModel

- 학습/검증 속도 우선: Train 50% 샘플링, 폴드 3, 에포크 6, 작은 임베딩/LSTM
- 시퀀스는 BiLSTM 마지막 hidden만 사용 (Attention 없음), Cross는 단순 MLP
- 동일한 전처리·인코딩 파이프라인으로 빠른 실험용

---

## 🔧 피처 엔지니어링

### 시퀀스 피처 (`create_sequence_features`)

- `seq` 문자열을 파싱해 아래 통계량을 행 단위 피처로 추가:
  - 길이, 평균, 표준편차, 최소/최대, 중앙값, 25/75 백분위수  
  - 평균보다 큰/작은 개수, 양수/음수 개수 등 (improved 쪽에서 더 많음)

### 교차 피처 (`create_interaction_features`)

- 범주형 조합으로 새 범주 생성 후 Label Encoding:
  - `(gender, age_group)`, `(gender, inventory_id)`, `(age_group, inventory_id)`  
  - improved 버전: `(l_feat_14, gender)`, `(l_feat_14, age_group)` 등 추가

### 인코딩 및 스케일링

- **범주형**: `LabelEncoder` (train+test 통합 fit), 결측은 `"UNK"`로 처리
- **수치형**: `StandardScaler`로 학습 세트 기준 fit 후 train/test 동일 적용

### 전처리 전략 요약 (`output/preprocessing_strategy.json`)

- 불균형: focal loss 또는 `pos_weight` 활용
- 검증: time_series_split / purge_gap 등 옵션
- 메모리: chunk 로딩, dtype 최적화, VIF 기반 피처 선택 등 (선택 적용)

---

## ⚙️ 실험 및 학습 설정

### improved_ctr_model.py (메인)

| 항목 | 값 |
|------|-----|
| BATCH_SIZE | 512 |
| EPOCHS | 10 |
| LEARNING_RATE | 3e-4 |
| N_FOLDS | 5 (Stratified K-Fold) |
| EMB_DIM | 64 |
| LSTM_HIDDEN | 128 (Bidirectional) |
| DROPOUT | 0.4 |
| WEIGHT_DECAY | 1e-4 |
| SEED | 42 |

### quick_improved_model.py

- BATCH_SIZE 1024, EPOCHS 6, N_FOLDS 3, EMB_DIM 32, LSTM_HIDDEN 64 등으로 경량화.

---

## 🚀 실행 방법

### 1. 환경 설정

```bash
# 가상환경 생성 및 활성화 (선택)
python -m venv ctr_env
source ctr_env/bin/activate   # Windows: ctr_env\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. 데이터 준비

- `train.parquet`, `test.parquet`를 프로젝트 루트에 두거나, 스크립트 내 경로를 수정합니다.
- `sample_submission.csv`가 루트에 있어야 제출 파일을 덮어쓸 수 있습니다.

### 3. EDA 실행 (선택)

```bash
# 샘플 기반 상세 EDA (권장)
python sample_data_analysis.py

# 전체 데이터 EDA (matplotlib/seaborn 필요)
python data_analysis_report.py

# 경량 EDA
python lightweight_analysis.py
```

### 4. 학습 및 제출 파일 생성

```bash
# 메인 모델 학습 + 앙상블 예측 → improved_submission.csv
python improved_ctr_model.py

# 빠른 실험 → quick_improved_submission.csv
python quick_improved_model.py
```

- GPU가 있으면 자동으로 CUDA 사용, 없으면 CPU로 동작합니다.
- 제출 시에는 `improved_submission.csv`를 데이콘 제출 양식에 맞춰 업로드하면 됩니다.

---

## 📦 의존성

- **Python**: 3.8+ 권장
- **주요 패키지**:  
  - `pandas`, `numpy`, `pyarrow` (parquet)  
  - `scikit-learn` (LabelEncoder, StandardScaler, StratifiedKFold, roc_auc_score)  
  - `torch` (모델, 학습, 추론)  
  - `tqdm`  
- EDA 전용: `matplotlib`, `seaborn` (data_analysis_report.py 사용 시)

`requirements.txt` 예시:

```
pandas>=1.3.0
numpy>=1.21.0
pyarrow>=6.0.0
scikit-learn>=1.0.0
torch>=1.10.0
tqdm>=4.62.0
```

---

## 📈 결과 및 제출

- **Public 리더보드**: 총 **2,780명** 중 **176등** (데이콘 Toss Next ML Challenge : 광고 예측 모델 개발).
- **제출 파일**: `improved_submission.csv`
- **검증**: 5-Fold Stratified K-Fold 교차 검증 AUC 평균을 기준으로 모델 선택 및 Early stopping 적용.
- **앙상블**: 각 폴드의 best 모델로 테스트 세트 예측 후 확률 평균으로 최종 제출값 생성.

---

## 📄 라이선스

본 저장소는 데이콘 대회 참가 및 학습/포트폴리오 목적으로 작성되었습니다.  
데이터 및 대회 규정은 데이콘·Toss 측 안내를 따릅니다.

---

## 📮 연락처

문의나 이슈는 GitHub Issues로 남겨 주시면 됩니다.
