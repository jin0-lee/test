"""
개인별 상품 상세페이지 방문 Top3 기반 정기구독 유도 타겟/메시지 생성

입력 DF 컬럼
    disp_nm, prd_id, prd_nm, prd_lcls_id, prd_mcls_id, prd_cls_nm,
    std_date, MEM_ID, MBL_NO, CST_ID, EMP_YN, PCODE_YN, MEM_NM, AGMT_YN

Top3 선정 기준 (우선순위 순)
    1. 방문일수   : 서로 다른 날짜에 몇 번 들어왔나  (하루 10번 새로고침 < 3일 연속 방문)
    2. 방문횟수   : 기간 내 전체 방문 row 수
    3. 최근방문일 : 동점이면 최근에 본 상품 우선
    + 최근 방문일수록 가중치를 주는 시간감쇠 점수(score)를 함께 계산 → USE_DECAY=True 면 score 기준 정렬
"""

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────
# 설정값
# ──────────────────────────────────────────────
BASE_DATE = None          # 기준일 (None이면 데이터 최대일자)
LOOKBACK_DAYS = 30        # 최근 N일 방문만 사용
MIN_VISIT_DAYS = 1        # 상품별 최소 방문일수 (2로 올리면 '여러 날 다시 본 상품'만)
TOP_N = 3
USE_DECAY = False         # True: 최근성 가중 점수로 랭킹
HALF_LIFE_DAYS = 7        # 시간감쇠 반감기

# 발송 대상 필터
EXCLUDE_EMP = True        # 임직원 제외 (EMP_YN == 'Y')
REQUIRE_AGMT = True       # 마케팅 수신동의 고객만 (AGMT_YN == 'Y')
PCODE_FILTER = None       # PCODE_YN 필터 값 ('Y' / 'N' / None=미적용)  ← 의미에 맞게 설정

# 정기구독 불가 상품 / 이미 구독중인 (고객,상품) 이 있으면 여기 넣기
NON_SUB_PRD_IDS: set = set()
ALREADY_SUBSCRIBED: pd.DataFrame | None = None   # columns: MEM_ID, prd_id


# ──────────────────────────────────────────────
# 1. 전처리
# ──────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    d["std_date"] = pd.to_datetime(d["std_date"].astype(str), errors="coerce")
    for c in ["EMP_YN", "AGMT_YN", "PCODE_YN"]:
        d[c] = d[c].astype(str).str.strip().str.upper()
    d["prd_id"] = d["prd_id"].astype(str).str.strip()
    d["prd_nm"] = d["prd_nm"].astype(str).str.strip()

    d = d.dropna(subset=["MEM_ID", "prd_id", "std_date"])

    # 기간 필터
    base = pd.to_datetime(BASE_DATE) if BASE_DATE else d["std_date"].max()
    d = d[(d["std_date"] > base - pd.Timedelta(days=LOOKBACK_DAYS)) & (d["std_date"] <= base)]

    # 대상 필터
    if EXCLUDE_EMP:
        d = d[d["EMP_YN"] != "Y"]
    if REQUIRE_AGMT:
        d = d[d["AGMT_YN"] == "Y"]
    if PCODE_FILTER is not None:
        d = d[d["PCODE_YN"] == PCODE_FILTER]
    d = d[d["MBL_NO"].notna() & (d["MBL_NO"].astype(str).str.strip() != "")]

    # 정기구독 불가 상품 제외
    if NON_SUB_PRD_IDS:
        d = d[~d["prd_id"].isin(NON_SUB_PRD_IDS)]

    # 이미 구독 중인 상품 제외
    if ALREADY_SUBSCRIBED is not None and len(ALREADY_SUBSCRIBED):
        sub = ALREADY_SUBSCRIBED[["MEM_ID", "prd_id"]].astype({"prd_id": str}).drop_duplicates()
        sub["_sub"] = 1
        d = d.merge(sub, on=["MEM_ID", "prd_id"], how="left")
        d = d[d["_sub"].isna()].drop(columns="_sub")

    d.attrs["base_date"] = base
    return d


# ──────────────────────────────────────────────
# 2. 개인 x 상품 집계 및 Top N
# ──────────────────────────────────────────────
def build_top_products(d: pd.DataFrame) -> pd.DataFrame:
    base = d.attrs["base_date"]
    d = d.assign(_decay=np.power(0.5, (base - d["std_date"]).dt.days / HALF_LIFE_DAYS))

    agg = (
        d.groupby(["MEM_ID", "prd_id"], as_index=False)
        .agg(
            prd_nm=("prd_nm", "last"),
            prd_lcls_id=("prd_lcls_id", "last"),
            prd_mcls_id=("prd_mcls_id", "last"),
            prd_cls_nm=("prd_cls_nm", "last"),
            visit_days=("std_date", "nunique"),
            visit_cnt=("std_date", "size"),
            last_visit=("std_date", "max"),
            score=("_decay", "sum"),
        )
    )
    agg = agg[agg["visit_days"] >= MIN_VISIT_DAYS]

    sort_cols = ["MEM_ID", "score", "visit_days", "visit_cnt", "last_visit"] if USE_DECAY \
        else ["MEM_ID", "visit_days", "visit_cnt", "last_visit"]
    agg = agg.sort_values(sort_cols, ascending=[True] + [False] * (len(sort_cols) - 1))
    agg["rank"] = agg.groupby("MEM_ID").cumcount() + 1
    return agg[agg["rank"] <= TOP_N].reset_index(drop=True)


# ──────────────────────────────────────────────
# 3. 고객 1명 = 1행 (발송용 wide 포맷)
# ──────────────────────────────────────────────
def to_wide(top: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    wide = top.pivot(index="MEM_ID", columns="rank",
                     values=["prd_id", "prd_nm", "prd_cls_nm", "visit_days"])
    wide.columns = [f"TOP{r}_{c.upper()}" for c, r in wide.columns]
    wide = wide.reset_index()

    # 고객 정보 (가장 최근 row 기준)
    cust = (d.sort_values("std_date")
              .groupby("MEM_ID", as_index=False)
              .agg(MEM_NM=("MEM_NM", "last"), MBL_NO=("MBL_NO", "last"), CST_ID=("CST_ID", "last")))

    # 가장 많이 본 중분류 (카테고리 단위 구독 제안용)
    fav_cls = (d.groupby(["MEM_ID", "prd_mcls_id", "prd_cls_nm"]).size()
                 .reset_index(name="n")
                 .sort_values(["MEM_ID", "n"], ascending=[True, False])
                 .drop_duplicates("MEM_ID")
                 [["MEM_ID", "prd_mcls_id", "prd_cls_nm"]]
                 .rename(columns={"prd_mcls_id": "FAV_MCLS_ID", "prd_cls_nm": "FAV_CLS_NM"}))

    out = cust.merge(wide, on="MEM_ID").merge(fav_cls, on="MEM_ID", how="left")
    out["TOP_CNT"] = out.filter(regex=r"^TOP\d_PRD_ID$").notna().sum(axis=1)
    return out


# ──────────────────────────────────────────────
# 4. 개인화 메시지
# ──────────────────────────────────────────────
def _short(name, n=18):
    if not isinstance(name, str) or not name:
        return None
    return name if len(name) <= n else name[: n - 1] + "…"


def make_message(r: pd.Series) -> str:
    nm = r["MEM_NM"] if isinstance(r["MEM_NM"], str) and r["MEM_NM"] else "고객"
    prds = [_short(r.get(f"TOP{i}_PRD_NM")) for i in range(1, TOP_N + 1)]
    prds = [p for p in prds if p]

    if len(prds) >= 3:
        body = (f"{nm}님이 자주 보신 상품이에요 👀\n"
                f"① {prds[0]}\n② {prds[1]}\n③ {prds[2]}\n\n"
                f"매번 찾지 말고 정기구독으로 받아보세요!\n정기구독 시 추가 할인 + 무료배송 혜택")
    elif len(prds) == 2:
        body = (f"{nm}님, 최근 {prds[0]}, {prds[1]} 다시 보고 계셨죠?\n"
                f"정기구독으로 떨어질 걱정 없이 받아보세요! 추가 할인 혜택까지")
    else:
        body = (f"{nm}님, 관심 있게 보신 {prds[0]}!\n"
                f"정기구독하면 원하는 주기에 자동으로, 더 저렴하게 받아보실 수 있어요")
    return "(광고) " + body + "\n\n수신거부: 080-XXX-XXXX"


# ──────────────────────────────────────────────
# 실행
# ──────────────────────────────────────────────
def run(df: pd.DataFrame):
    d = preprocess(df)
    top = build_top_products(d)          # long: 고객 x 상품 Top3 (분석/검증용)
    target = to_wide(top, d)             # wide: 고객 1행 (발송용)
    target["MSG"] = target.apply(make_message, axis=1)
    target["BASE_DATE"] = d.attrs["base_date"].strftime("%Y-%m-%d")
    return top, target


if __name__ == "__main__":
    # df = pd.read_csv("visit_log.csv")  또는  df = spark.sql("...").toPandas()
    # top_long, send_list = run(df)
    # send_list.to_csv("subscription_push_target.csv", index=False, encoding="utf-8-sig")
    pass
