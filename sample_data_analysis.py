import pandas as pd
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

def analyze_dataset_sample():
    """샘플 데이터로 데이터셋 분석"""
    print("=== CTR 데이터셋 상세 분석 보고서 (샘플 기반) ===\n")
    
    # 데이터 로드 (샘플만)
    print("1. 데이터 로딩 중...")
    train_full = pd.read_parquet('./train.parquet', engine='pyarrow')
    test_full = pd.read_parquet('./test.parquet', engine='pyarrow')
    
    # 샘플 생성
    train_sample = train_full.sample(n=min(100000, len(train_full)), random_state=42)
    test_sample = test_full.sample(n=min(10000, len(test_full)), random_state=42)
    
    print(f"✅ Train 샘플: {train_sample.shape[0]:,}행 × {train_sample.shape[1]}열")
    print(f"✅ Test 샘플: {test_sample.shape[0]:,}행 × {test_sample.shape[1]}열")
    print(f"✅ 전체 컬럼 수: {len(train_sample.columns)}개\n")
    
    # 전체 데이터 크기 확인
    print("전체 데이터 크기 확인 중...")
    
    print(f"📊 전체 Train 데이터: {train_full.shape[0]:,}행 × {train_full.shape[1]}열")
    print(f"📊 전체 Test 데이터: {test_full.shape[0]:,}행 × {test_full.shape[1]}열")
    print(f"📊 전체 데이터 크기: {(train_full.shape[0] + test_full.shape[0]):,}행")
    print(f"📊 메모리 사용량: {train_full.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # 타겟 변수 분석
    print(f"\n📊 타겟 변수 클릭률: {train_full['clicked'].mean():.4f}")
    print(f"📊 클릭 수: {train_full['clicked'].sum():,}개")
    print(f"📊 클릭하지 않은 수: {(train_full['clicked'] == 0).sum():,}개")
    print(f"📊 클릭률: {train_full['clicked'].mean()*100:.2f}%\n")
    
    # 컬럼 분석
    print("2. 컬럼별 상세 분석")
    columns_info = []
    
    for col in train_sample.columns:
        col_info = {
            'name': col,
            'dtype': str(train_sample[col].dtype),
            'unique_count_sample': train_sample[col].nunique(),
            'missing_count_sample': train_sample[col].isnull().sum(),
            'missing_pct_sample': train_sample[col].isnull().sum() / len(train_sample) * 100
        }
        
        # 전체 데이터에서도 확인
        col_info['unique_count_full'] = train_full[col].nunique()
        col_info['missing_count_full'] = train_full[col].isnull().sum()
        col_info['missing_pct_full'] = train_full[col].isnull().sum() / len(train_full) * 100
        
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
            print(f"     - 타입: {info['dtype']}")
            print(f"     - 고유값 (샘플): {info['unique_count_sample']:,}개")
            print(f"     - 고유값 (전체): {info['unique_count_full']:,}개")
            if info['missing_count_full'] > 0:
                print(f"     - 결측치: {info['missing_count_full']:,}개 ({info['missing_pct_full']:.2f}%)")
    
    # 결측치 분석
    print("\n3. 결측치 분석")
    missing_cols = [info for info in columns_info if info['missing_count_full'] > 0]
    if missing_cols:
        print("⚠️ 결측치가 있는 컬럼들:")
        for info in missing_cols:
            print(f"   • {info['name']}: {info['missing_count_full']:,}개 ({info['missing_pct_full']:.2f}%)")
    else:
        print("✅ 결측치가 있는 컬럼이 없습니다.")
    
    # 데이터 타입 분석
    print("\n4. 데이터 타입 분석")
    dtype_counts = Counter([info['dtype'] for info in columns_info])
    for dtype, count in dtype_counts.items():
        print(f"   • {dtype}: {count}개")
    
    # 특별한 컬럼들 상세 분석
    print("\n5. 특별한 컬럼들 상세 분석")
    
    # 시퀀스 컬럼 분석
    print("\n🔍 시퀀스 컬럼 (seq) 분석:")
    seq_lengths = train_sample['seq'].astype(str).str.split(',').str.len()
    print(f"   • 평균 시퀀스 길이 (샘플): {seq_lengths.mean():.2f}")
    print(f"   • 최대 시퀀스 길이 (샘플): {seq_lengths.max()}")
    print(f"   • 최소 시퀀스 길이 (샘플): {seq_lengths.min()}")
    print(f"   • 빈 시퀀스 비율 (샘플): {(seq_lengths == 0).mean()*100:.2f}%")
    
    # 카테고리컬 컬럼 분석
    print("\n🔍 카테고리컬 컬럼 분석:")
    cat_cols = ['gender', 'age_group', 'inventory_id']
    for col in cat_cols:
        if col in train_sample.columns:
            print(f"\n   • {col}:")
            value_counts = train_sample[col].value_counts()
            print(f"     - 고유값 수 (샘플): {len(value_counts)}")
            print(f"     - 고유값 수 (전체): {train_full[col].nunique()}")
            print(f"     - 상위 5개 값: {dict(value_counts.head())}")
    
    # 시간 정보 분석
    print("\n🔍 시간 정보 분석:")
    if 'day_of_week' in train_sample.columns:
        print(f"   • day_of_week 분포 (샘플):")
        print(f"     {dict(train_sample['day_of_week'].value_counts().sort_index())}")
    
    if 'hour' in train_sample.columns:
        print(f"   • hour 분포 (샘플):")
        hour_dist = train_sample['hour'].value_counts().sort_index()
        print(f"     {dict(hour_dist)}")
    
    # 피처 그룹 분석
    print("\n6. 피처 그룹별 분석")
    
    # I_feat_ 그룹
    i_feat_cols = [col for col in train_sample.columns if col.startswith('I_feat_')]
    if i_feat_cols:
        print(f"\n🔸 I_feat_ 그룹 ({len(i_feat_cols)}개):")
        print(f"   • 광고 자체의 속성 정보")
        print(f"   • I_feat_14는 광고 세트와 관련된 정보로 알려짐")
        for col in i_feat_cols[:5]:  # 처음 5개만 표시
            print(f"   • {col}: 고유값 {train_sample[col].nunique()}개 (전체: {train_full[col].nunique()}개)")
    
    # feat_ 그룹들
    feat_groups = ['feat_a_', 'feat_b_', 'feat_c_', 'feat_d_', 'feat_e_']
    for group in feat_groups:
        group_cols = [col for col in train_sample.columns if col.startswith(group)]
        if group_cols:
            print(f"\n🔸 {group} 그룹 ({len(group_cols)}개):")
            print(f"   • 정보영역 {group[-2]} 관련 피처")
            print(f"   • 구체적 의미는 미공개 (보안상 이유)")
            print(f"   • 예시: {group_cols[:3]}")
            # 첫 번째 컬럼의 고유값 수 표시
            if group_cols:
                first_col = group_cols[0]
                print(f"   • {first_col}: 고유값 {train_sample[first_col].nunique()}개 (전체: {train_full[first_col].nunique()}개)")
    
    # history_ 그룹
    history_cols = [col for col in train_sample.columns if col.startswith('history_')]
    if history_cols:
        print(f"\n🔸 history_ 그룹 ({len(history_cols)}개):")
        print(f"   • 과거 인기도 및 히스토리 기반 피처")
        print(f"   • 광고나 사용자의 과거 행동 패턴 반영")
        print(f"   • 예시: {history_cols[:3]}")
        if history_cols:
            first_col = history_cols[0]
            print(f"   • {first_col}: 고유값 {train_sample[first_col].nunique()}개 (전체: {train_full[first_col].nunique()}개)")
    
    # 데이터 품질 검사
    print("\n7. 데이터 품질 검사")
    
    # 중복 행 확인
    duplicates = train_full.duplicated().sum()
    print(f"   • 중복 행: {duplicates:,}개 ({duplicates/len(train_full)*100:.2f}%)")
    
    # 수치형 컬럼
    numeric_cols = train_sample.select_dtypes(include=[np.number]).columns
    print(f"   • 수치형 컬럼: {len(numeric_cols)}개")
    
    # 타겟 변수 분포
    print(f"\n8. 타겟 변수 분포")
    target_dist = train_full['clicked'].value_counts()
    print(f"   • 클릭 안함 (0): {target_dist[0]:,}개 ({target_dist[0]/len(train_full)*100:.2f}%)")
    print(f"   • 클릭함 (1): {target_dist[1]:,}개 ({target_dist[1]/len(train_full)*100:.2f}%)")
    print(f"   • 클릭률: {train_full['clicked'].mean()*100:.2f}%")
    
    # Train vs Test 비교
    print(f"\n9. Train vs Test 데이터 비교")
    print(f"   • Train 크기: {train_full.shape[0]:,}행")
    print(f"   • Test 크기: {test_full.shape[0]:,}행")
    print(f"   • 비율: Train {train_full.shape[0]/(train_full.shape[0]+test_full.shape[0])*100:.1f}% vs Test {test_full.shape[0]/(train_full.shape[0]+test_full.shape[0])*100:.1f}%")
    
    # 컬럼 일치 확인
    train_cols = set(train_full.columns)
    test_cols = set(test_full.columns)
    common_cols = train_cols & test_cols
    train_only = train_cols - test_cols
    test_only = test_cols - train_cols
    
    print(f"   • 공통 컬럼: {len(common_cols)}개")
    if train_only:
        print(f"   • Train에만 있는 컬럼: {list(train_only)}")
    if test_only:
        print(f"   • Test에만 있는 컬럼: {list(test_only)}")
    
    # 추가 분석
    print("\n10. 추가 분석")
    
    # 시퀀스 길이 분포
    print("\n🔍 시퀀스 길이 분포:")
    seq_lengths_full = train_full['seq'].astype(str).str.split(',').str.len()
    print(f"   • 평균: {seq_lengths_full.mean():.2f}")
    print(f"   • 중앙값: {seq_lengths_full.median():.2f}")
    print(f"   • 표준편차: {seq_lengths_full.std():.2f}")
    print(f"   • 최대값: {seq_lengths_full.max()}")
    print(f"   • 최소값: {seq_lengths_full.min()}")
    
    # 클릭률과 시퀀스 길이의 관계
    print("\n🔍 클릭률과 시퀀스 길이의 관계:")
    seq_lengths_full = train_full['seq'].astype(str).str.split(',').str.len()
    click_by_seq_length = train_full.groupby(seq_lengths_full)['clicked'].mean()
    print(f"   • 시퀀스 길이별 클릭률:")
    for length in sorted(click_by_seq_length.index)[:10]:  # 처음 10개만
        print(f"     - 길이 {length}: {click_by_seq_length[length]:.4f}")
    
    return train_full, test_full, columns_info

if __name__ == "__main__":
    train, test, columns_info = analyze_dataset_sample()
    
    print("\n" + "="*50)
    print("📝 분석 완료!")
    print("="*50)
