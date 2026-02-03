import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

def analyze_dataset():
    """데이터셋 상세 분석"""
    print("=== CTR 데이터셋 상세 분석 보고서 ===\n")
    
    # 데이터 로드
    print("1. 데이터 로딩 중...")
    train = pd.read_parquet('./train.parquet', engine='pyarrow')
    test = pd.read_parquet('./test.parquet', engine='pyarrow')
    
    print(f"✅ Train 데이터: {train.shape[0]:,}행 × {train.shape[1]}열")
    print(f"✅ Test 데이터: {test.shape[0]:,}행 × {test.shape[1]}열")
    print(f"✅ 전체 컬럼 수: {len(train.columns)}개\n")
    
    # 기본 정보
    print("2. 데이터셋 기본 정보")
    print(f"📊 메모리 사용량: {train.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    print(f"📊 타겟 변수 클릭률: {train['clicked'].mean():.4f} ({train['clicked'].sum():,}개 클릭)")
    print(f"📊 클릭하지 않은 수: {(train['clicked'] == 0).sum():,}개")
    print(f"📊 클릭한 수: {train['clicked'].sum():,}개")
    print(f"📊 클릭률: {train['clicked'].mean()*100:.2f}%\n")
    
    # 컬럼 분석
    print("3. 컬럼별 상세 분석")
    columns_info = []
    
    for col in train.columns:
        col_info = {
            'name': col,
            'dtype': str(train[col].dtype),
            'unique_count': train[col].nunique(),
            'missing_count': train[col].isnull().sum(),
            'missing_pct': train[col].isnull().sum() / len(train) * 100
        }
        
        if col == 'clicked':
            col_info['description'] = '타겟 변수: 광고 클릭 여부 (0: 미클릭, 1: 클릭)'
            col_info['category'] = 'Target'
        elif col == 'seq':
            col_info['description'] = '사용자 행동 시퀀스: 이전 광고 클릭 기록'
            col_info['category'] = 'Sequence'
        elif col == 'ID':
            col_info['description'] = '샘플 고유 식별자'
            col_info['category'] = 'Identifier'
        elif col in ['gender', 'age_group']:
            col_info['description'] = f'사용자 인구통계학적 정보: {col}'
            col_info['category'] = 'Demographic'
        elif col == 'inventory_id':
            col_info['description'] = '광고 노출 위치 식별자'
            col_info['category'] = 'Context'
        elif col in ['day_of_week', 'hour']:
            col_info['description'] = f'시간 정보: {col}'
            col_info['category'] = 'Temporal'
        elif col.startswith('I_feat_'):
            col_info['description'] = f'광고 속성 정보: {col} (광고 자체의 특징)'
            col_info['category'] = 'Item Features'
        elif col.startswith('feat_'):
            col_info['description'] = f'피처 정보: {col} (구체적 의미 미공개)'
            col_info['category'] = 'Feature'
        elif col.startswith('history_'):
            col_info['description'] = f'과거 인기도 정보: {col} (히스토리 기반 피처)'
            col_info['category'] = 'History'
        else:
            col_info['description'] = f'기타 정보: {col}'
            col_info['category'] = 'Other'
        
        columns_info.append(col_info)
    
    # 카테고리별 그룹핑
    categories = {}
    for info in columns_info:
        cat = info['category']
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(info)
    
    print("📋 컬럼 카테고리별 분류:")
    for cat, infos in categories.items():
        print(f"\n🔸 {cat} ({len(infos)}개):")
        for info in infos:
            print(f"   • {info['name']}: {info['description']}")
            print(f"     - 타입: {info['dtype']}, 고유값: {info['unique_count']:,}개")
            if info['missing_count'] > 0:
                print(f"     - 결측치: {info['missing_count']:,}개 ({info['missing_pct']:.2f}%)")
    
    # 결측치 분석
    print("\n4. 결측치 분석")
    missing_cols = [info for info in columns_info if info['missing_count'] > 0]
    if missing_cols:
        print("⚠️ 결측치가 있는 컬럼들:")
        for info in missing_cols:
            print(f"   • {info['name']}: {info['missing_count']:,}개 ({info['missing_pct']:.2f}%)")
    else:
        print("✅ 결측치가 있는 컬럼이 없습니다.")
    
    # 데이터 타입 분석
    print("\n5. 데이터 타입 분석")
    dtype_counts = Counter([info['dtype'] for info in columns_info])
    for dtype, count in dtype_counts.items():
        print(f"   • {dtype}: {count}개")
    
    # 특별한 컬럼들 상세 분석
    print("\n6. 특별한 컬럼들 상세 분석")
    
    # 시퀀스 컬럼 분석
    print("\n🔍 시퀀스 컬럼 (seq) 분석:")
    seq_lengths = train['seq'].astype(str).str.split(',').str.len()
    print(f"   • 평균 시퀀스 길이: {seq_lengths.mean():.2f}")
    print(f"   • 최대 시퀀스 길이: {seq_lengths.max()}")
    print(f"   • 최소 시퀀스 길이: {seq_lengths.min()}")
    print(f"   • 빈 시퀀스 비율: {(seq_lengths == 0).mean()*100:.2f}%")
    
    # 카테고리컬 컬럼 분석
    print("\n🔍 카테고리컬 컬럼 분석:")
    cat_cols = ['gender', 'age_group', 'inventory_id']
    for col in cat_cols:
        if col in train.columns:
            print(f"\n   • {col}:")
            value_counts = train[col].value_counts()
            print(f"     - 고유값 수: {len(value_counts)}")
            print(f"     - 상위 5개 값: {dict(value_counts.head())}")
    
    # 시간 정보 분석
    print("\n🔍 시간 정보 분석:")
    if 'day_of_week' in train.columns:
        print(f"   • day_of_week 분포:")
        print(f"     {dict(train['day_of_week'].value_counts().sort_index())}")
    
    if 'hour' in train.columns:
        print(f"   • hour 분포:")
        hour_dist = train['hour'].value_counts().sort_index()
        print(f"     {dict(hour_dist)}")
    
    # 피처 그룹 분석
    print("\n7. 피처 그룹별 분석")
    
    # I_feat_ 그룹
    i_feat_cols = [col for col in train.columns if col.startswith('I_feat_')]
    if i_feat_cols:
        print(f"\n🔸 I_feat_ 그룹 ({len(i_feat_cols)}개):")
        print(f"   • 광고 자체의 속성 정보")
        print(f"   • I_feat_14는 광고 세트와 관련된 정보로 알려짐")
        for col in i_feat_cols[:5]:  # 처음 5개만 표시
            print(f"   • {col}: 고유값 {train[col].nunique()}개")
    
    # feat_ 그룹들
    feat_groups = ['feat_a_', 'feat_b_', 'feat_c_', 'feat_d_', 'feat_e_']
    for group in feat_groups:
        group_cols = [col for col in train.columns if col.startswith(group)]
        if group_cols:
            print(f"\n🔸 {group} 그룹 ({len(group_cols)}개):")
            print(f"   • 정보영역 {group[-2]} 관련 피처")
            print(f"   • 구체적 의미는 미공개 (보안상 이유)")
            print(f"   • 예시: {group_cols[:3]}")
    
    # history_ 그룹
    history_cols = [col for col in train.columns if col.startswith('history_')]
    if history_cols:
        print(f"\n🔸 history_ 그룹 ({len(history_cols)}개):")
        print(f"   • 과거 인기도 및 히스토리 기반 피처")
        print(f"   • 광고나 사용자의 과거 행동 패턴 반영")
        print(f"   • 예시: {history_cols[:3]}")
    
    # 데이터 품질 검사
    print("\n8. 데이터 품질 검사")
    
    # 중복 행 확인
    duplicates = train.duplicated().sum()
    print(f"   • 중복 행: {duplicates:,}개 ({duplicates/len(train)*100:.2f}%)")
    
    # 이상값 확인 (수치형 컬럼)
    numeric_cols = train.select_dtypes(include=[np.number]).columns
    print(f"   • 수치형 컬럼: {len(numeric_cols)}개")
    
    # 타겟 변수 분포
    print(f"\n9. 타겟 변수 분포")
    target_dist = train['clicked'].value_counts()
    print(f"   • 클릭 안함 (0): {target_dist[0]:,}개 ({target_dist[0]/len(train)*100:.2f}%)")
    print(f"   • 클릭함 (1): {target_dist[1]:,}개 ({target_dist[1]/len(train)*100:.2f}%)")
    print(f"   • 클릭률: {train['clicked'].mean()*100:.2f}%")
    
    # Train vs Test 비교
    print(f"\n10. Train vs Test 데이터 비교")
    print(f"   • Train 크기: {train.shape[0]:,}행")
    print(f"   • Test 크기: {test.shape[0]:,}행")
    print(f"   • 비율: Train {train.shape[0]/(train.shape[0]+test.shape[0])*100:.1f}% vs Test {test.shape[0]/(train.shape[0]+test.shape[0])*100:.1f}%")
    
    # 컬럼 일치 확인
    train_cols = set(train.columns)
    test_cols = set(test.columns)
    common_cols = train_cols & test_cols
    train_only = train_cols - test_cols
    test_only = test_cols - train_cols
    
    print(f"   • 공통 컬럼: {len(common_cols)}개")
    if train_only:
        print(f"   • Train에만 있는 컬럼: {list(train_only)}")
    if test_only:
        print(f"   • Test에만 있는 컬럼: {list(test_only)}")
    
    return train, test, columns_info

if __name__ == "__main__":
    train, test, columns_info = analyze_dataset()
    
    print("\n" + "="*50)
    print("📝 분석 완료!")
    print("="*50)
