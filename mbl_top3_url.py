"""
MBL_NO별 상세페이지 방문 Top3 상품 + 상품 URL

입력 df 컬럼:
    disp_nm, prd_id, prd_nm, prd_lcls_id, prd_mcls_id, prd_cls_nm,
    std_date, MEM_ID, MBL_NO, CST_ID, EMP_YN, PCODE_YN, MEM_NM, AGMT_YN

출력 컬럼:
    MBL_NO, MEM_ID, EMP_YN, PCODE_YN, AGMT_YN,
    TOP_PRD_ID1, TOP_PRD_NM1, URL1,
    TOP_PRD_ID2, TOP_PRD_NM2, URL2,
    TOP_PRD_ID3, TOP_PRD_NM3, URL3
"""

import pandas as pd

BASE_URL = 'https://m.fredit.co.kr/product/detail?prdId='
TOP_N = 3


def build_mbl_top3(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # ── 1. 전처리 ────────────────────────────────
    d['std_date'] = pd.to_datetime(d['std_date'].astype(str), errors='coerce')
    d['MBL_NO'] = d['MBL_NO'].astype('string').str.strip()
    d['prd_id'] = (d['prd_id'].astype('string').str.strip()
                     .str.replace(r'\.0$', '', regex=True))   # 12345.0 → 12345
    d = d.dropna(subset=['MBL_NO', 'prd_id', 'std_date'])
    d = d[d['MBL_NO'] != '']

    # (선택) 발송 대상만 남기기
    # d = d[(d['EMP_YN'] != 'Y') & (d['AGMT_YN'] == 'Y')]

    # ── 2. 번호 x 상품 방문 집계 → 순위 ─────────────
    cnt = (
        d.groupby(['MBL_NO', 'prd_id'], as_index=False)
         .agg(prd_nm=('prd_nm', 'last'),
              visit_days=('std_date', 'nunique'),   # 방문일수
              visit_cnt=('std_date', 'size'),       # 방문횟수
              last_visit=('std_date', 'max'))       # 최근방문일
         .sort_values(['MBL_NO', 'visit_days', 'visit_cnt', 'last_visit'],
                      ascending=[True, False, False, False])
    )
    cnt['rank'] = cnt.groupby('MBL_NO').cumcount() + 1
    top = cnt[cnt['rank'] <= TOP_N]

    # ── 3. 가로로 펼치기 ─────────────────────────
    wide = top.pivot(index='MBL_NO', columns='rank', values=['prd_id', 'prd_nm'])
    wide.columns = [f"TOP_PRD_{'ID' if c == 'prd_id' else 'NM'}{r}" for c, r in wide.columns]
    wide = wide.reset_index()

    # ── 4. 고객 정보 (번호별 가장 최근 row 기준) ────
    cust = (d.sort_values('std_date')
              .groupby('MBL_NO', as_index=False)
              [['MEM_ID', 'EMP_YN', 'PCODE_YN', 'AGMT_YN']].last())
    out = cust.merge(wide, on='MBL_NO', how='inner')

    # ── 5. URL 생성 ──────────────────────────────
    for i in range(1, TOP_N + 1):
        if f'TOP_PRD_ID{i}' not in out:          # 전체 고객이 i개 미만일 때 대비
            out[f'TOP_PRD_ID{i}'] = pd.NA
            out[f'TOP_PRD_NM{i}'] = pd.NA
        out[f'URL{i}'] = (BASE_URL + out[f'TOP_PRD_ID{i}'].astype('string')).fillna('')

    # ── 6. 컬럼 정리 ─────────────────────────────
    cols = ['MBL_NO', 'MEM_ID', 'EMP_YN', 'PCODE_YN', 'AGMT_YN']
    for i in range(1, TOP_N + 1):
        cols += [f'TOP_PRD_ID{i}', f'TOP_PRD_NM{i}', f'URL{i}']
    return out[cols].fillna('')


if __name__ == '__main__':
    # df = pd.read_csv('visit_log.csv', dtype={'MBL_NO': str, 'prd_id': str})
    # result = build_mbl_top3(df)
    # result.to_excel('mbl_top3_url.xlsx', index=False)
    pass
