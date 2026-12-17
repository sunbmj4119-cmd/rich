"""
배당 모음 — 분배금·배당이 나오는 ETF 와 주식을 한곳에 (2026-12-17)

  대상
    ETF  : 네이버 ETF 목록 중 시가총액 500억 원 이상 + 대시보드 ETF 18개 → 그중 지난 1년 분배가 있었던 것
    주식 : 대시보드가 다루는 대형주(data/sectors.csv, 212개) → 그중 지난 1년 배당이 있었던 것
  모으는 것 (한 종목당 네이버 1번 + Yahoo 1번)
    배당 : 지난 1년 1주당 배당·분배금 합, 그 전 1년 합(늘었나 줄었나), 날짜별 기록(최근 2년), 주기·지급 달, 특별배당 표시
    비용 : ETF 총보수(연 %, 기준가에서 매일 빠짐) · 주식은 보수 없음 대신 팔 때 증권거래세 0.20%(대시보드 다른 계산과 같은 값)
    특성 : 분류(국내 배당주·해외 배당주·커버드콜·리츠·채권…) · 국내/해외 · 환헤지 · 시가총액 · 하루 거래대금
           지난 1년 가격 변화 · 변동성(연) · 최대 낙폭 · 가격+배당 총수익 · (주식) PER·PBR·배당성향 · (ETF) 운용사·기초지수·상장일
  자료원 (로그인·키 없음)
    네이버  finance.naver.com/api/sise/etfItemList.nhn (ETF 목록·시총·거래대금)
            m.stock.naver.com/api/stock/{code}/etfAnalysis (ETF 1년 분배금·분배율·총보수·운용사)
            m.stock.naver.com/api/stock/{code}/integration (주식 주당배당금·배당수익률·PER·PBR·EPS·시총)
    Yahoo   query1.finance.yahoo.com/v8/finance/chart/{code}.KS (2년 종가 + 배당·분배 날짜와 금액)
    1년 합은 Yahoo 기록을 쓰고(ETF·주식 같은 기준), 네이버 값과 1원 넘게 다르면 둘 다 적는다.
    2026-12-17: ETF 18개 모두 두 자료원이 같았음. 삼성전자 9월 4,601원처럼 큰 1회 배당은 '특별배당 포함'으로 표시.
  실패한 종목은 지난번 값을 그대로 두고(stale) 계속한다. 전부 실패해도 오류로 끝내지 않는다.

  python src/div_hub.py            → data/div_hub.json · docs/div_hub.json
  python src/div_hub.py --selftest → 접속·형식만 점검
  python src/div_hub.py --quick    → 대시보드 ETF 18개 + 주식 20개만 (점검용)
"""
import argparse
import datetime as dt
import json
import math
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "data/div_hub.json"
DOCS = "docs/div_hub.json"
KST = dt.timezone(dt.timedelta(hours=9))
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Referer": "https://m.stock.naver.com/"}
ETF_LIST = "https://finance.naver.com/api/sise/etfItemList.nhn"
ETF_INFO = "https://m.stock.naver.com/api/stock/{code}/etfAnalysis"
STOCK_INFO = "https://m.stock.naver.com/api/stock/{code}/integration"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS"
MIN_AUM = 500          # ETF 시가총액 하한 (억 원) — 작은 ETF 는 거래가 적어 사고팔 때 손해
SELL_TAX = 0.002       # 주식 매도 증권거래세 (score_lab·chart_lab 과 같은 값) · ETF 는 0
WORKERS = 3
# 계좌별 배당·분배금 세금 — income_goal.py 와 같은 값
TAX = {"일반": 0.154, "ISA": 0.099, "연금": 0.055}
TAX_NOTE = {"일반": "일반 계좌 — 배당·분배금마다 15.4% 를 떼고 들어옴",
            "ISA": "ISA — 순이익 200만 원(서민형 400만 원)까지 세금 없음, 넘는 몫 9.9% (여기서는 전부 9.9% 로 보수적으로 셈)",
            "연금": "연금저축·IRP — 받을 때는 안 떼고 계좌 안에 쌓였다가, 55~69세에 연금으로 꺼낼 때 5.5% (개별 주식은 연금계좌에서 못 삼)"}
OVERSEAS = r"미국|글로벌|일본|중국|차이나|유럽|선진|신흥|인도|베트남|대만|독일|영국|캐나다|호주|S&P|나스닥|다우|MSCI World|월드|홍콩|항셍|멕시코|브라질"


# ── 받기 ──────────────────────────────────────────────────────────────
def _get(url, params=None, tries=3, raw=False):
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=20)
            if r.status_code == 200:
                return r.content if raw else r.json()
            err = f"HTTP {r.status_code}"
            if r.status_code == 404:
                break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url.split('?')[0]}: {err}")


def _num(s):
    if s is None:
        return None
    m = re.search(r"-?[\d,]*\.?\d+", str(s))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _won_text(s):
    """'48조 4,858억' · '2조 653억' · '9,876억' → 억 원 (float)"""
    if not s:
        return None
    s = str(s).replace(",", "")
    jo = re.search(r"([\d.]+)\s*조", s)
    eok = re.search(r"([\d.]+)\s*억", s)
    if not (jo or eok):
        return _num(s)
    return (float(jo.group(1)) * 10_000 if jo else 0) + (float(eok.group(1)) if eok else 0)


def etf_list():
    js = json.loads(_get(ETF_LIST, raw=True).decode("euc-kr", errors="replace"))
    return js["result"]["etfItemList"]


def etf_info(code):
    a = _get(ETF_INFO.format(code=code))
    d = a.get("dividend") or {}
    listed = str(a.get("listedDate") or "")
    return {"name": a.get("itemName"), "fee": _num(a.get("totalFee")),
            "dpsN": _num(d.get("dividendPerShareTtm")), "yN": _num(d.get("dividendYieldTtm")),
            "iss": a.get("issuerName"), "idx": a.get("etfBaseIndex"),
            "lst": f"{listed[:4]}-{listed[4:6]}-{listed[6:]}" if len(listed) == 8 else None,
            "taxcode": a.get("taxationTypeCode")}


def stock_info(code):
    a = _get(STOCK_INFO.format(code=code))
    ti = {t.get("code"): t.get("value") for t in a.get("totalInfos") or []}
    return {"name": a.get("stockName"), "dpsN": _num(ti.get("dividend")), "yN": _num(ti.get("dividendYieldRatio")),
            "per": _num(ti.get("per")), "pbr": _num(ti.get("pbr")), "eps": _num(ti.get("eps")),
            "aum": _won_text(ti.get("marketValue")), "tv": _won_text(ti.get("accumulatedTradingValue"))}


def yahoo(code):
    """2년 종가 [(날짜, 종가)] 와 배당 [(배당락일, 1주당 원)]"""
    js = _get(YAHOO.format(code=code), {"range": "2y", "interval": "1d", "events": "div"})
    res = (js.get("chart") or {}).get("result") or []
    if not res:
        raise RuntimeError("yahoo: 결과 없음")
    r = res[0]
    day = lambda ts: dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).astimezone(KST).date().isoformat()
    closes = []
    q = ((r.get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    for ts, c in zip(r.get("timestamp") or [], q):
        if c is not None and c > 0:
            closes.append((day(ts), float(c)))
    divs = []
    for ts, v in ((r.get("events") or {}).get("dividends") or {}).items():
        a = _num(v.get("amount"))
        if a and a > 0:
            divs.append((day(ts), round(a, 2)))
    return sorted(closes), sorted(divs)


# ── 분류·특성 ─────────────────────────────────────────────────────────
def etf_category(name, tab):
    n = name or ""
    if re.search(r"커버드콜|프리미엄|인컴|위클리|타겟\s?\d", n):
        return "커버드콜·인컴"
    if re.search(r"TDF|TRF", n):
        return "자산배분(TDF)"
    if re.search(r"리츠|부동산|인프라", n):
        return "리츠·인프라"
    if re.search(r"혼합", n):
        return "주식+채권 혼합"
    if tab == 6 or re.search(r"채권|국채|국고채|회사채|단기채|금리|CD|KOFR|SOFR|머니마켓|통안|크레딧|은행채|금융채|하이일드", n):
        return "채권·금리"
    if re.search(r"배당", n):
        return "해외 배당주" if (tab == 4 or re.search(OVERSEAS, n)) else "국내 배당주"
    if tab == 5 or re.search(r"금현물|골드|은선물|원유|구리|원자재", n):
        return "원자재"
    if re.search(r"달러|엔화|위안|유로화|통화", n):
        return "통화(달러 등)"
    if tab == 3 or re.search(r"레버리지|인버스|2X", n):
        return "레버리지·인버스"
    if re.search(r"금융|은행|보험|증권|지주", n) and tab != 4:
        return "국내 금융·지주"
    if tab == 4 or re.search(OVERSEAS, n):
        return "해외 주식"
    if tab == 1:
        return "국내 지수"
    return "국내 업종·테마"


def region(name, tab, kind):
    if kind == "주식":
        return "국내"
    if tab == 5:
        return "원자재"
    return "해외" if (tab == 4 or re.search(OVERSEAS, name or "")) else "국내"


def freq_label(n):
    if n >= 10:
        return "매달"
    if 3 <= n <= 5:
        return "분기"
    return {0: "없음", 1: "1년 1번", 2: "반년"}.get(n, f"1년 {n}번")


def price_stats(closes, today):
    """종가 목록 → 마지막 종가·날짜, 1년 가격 변화, 변동성(연), 1년 최대 낙폭"""
    if not closes:
        return {}
    last_d, last_p = closes[-1]
    y1 = (dt.date.fromisoformat(last_d) - dt.timedelta(days=365)).isoformat()
    past = [c for d, c in closes if d <= y1]
    win = [c for d, c in closes if d > y1]
    out = {"p": round(last_p, 2), "pd": last_d}
    if past:
        out["r1y"] = round(last_p / past[-1] - 1, 4)
        out["p1y"] = round(past[-1], 2)
    if len(win) >= 60:
        rets = [math.log(b / a) for a, b in zip(win[:-1], win[1:]) if a > 0 and b > 0]
        if len(rets) > 20:
            out["vol"] = round(statistics.pstdev(rets) * math.sqrt(252), 4)
        peak, mdd = win[0], 0.0
        for c in win:
            peak = max(peak, c)
            mdd = min(mdd, c / peak - 1)
        out["mdd"] = round(mdd, 4)
    return out


def div_stats(divs, today, kind="ETF"):
    """'지난 1년' = 마지막 배당이 나온 달까지 12개월 (달 단위).
    날짜 365일로 자르면 지급 기준일을 월말→월 중순으로 옮긴 ETF(2026)가 13번·연 2번으로 두 번 세어져서 달 단위로 센다.
    마지막 배당이 400일보다 오래됐으면 배당을 멈춘 것으로 보고 0."""
    out = {"dps": 0.0, "n12": 0, "prev": 0.0, "nprev": 0, "pays": [], "freq": "없음", "mon": []}
    if not divs:
        return out
    last_d = divs[-1][0]
    if (today - dt.date.fromisoformat(last_d)).days > 400:
        out["stopped"] = last_d
        return out
    mi = lambda d: int(d[:4]) * 12 + int(d[5:7]) - 1
    key = mi(last_d)
    last = [(d, a) for d, a in divs if key - 12 < mi(d) <= key]
    prev = [(d, a) for d, a in divs if key - 24 < mi(d) <= key - 12]
    first_m = key - 11
    out.update({"dps": round(sum(a for _, a in last), 2), "n12": len(last), "prev": round(sum(a for _, a in prev), 2),
                "nprev": len(prev), "pays": [[d, a] for d, a in divs if key - 24 < mi(d) <= key],
                "win": [f"{first_m // 12}-{first_m % 12 + 1:02d}", last_d[:7]]})
    out["freq"] = freq_label(len(last))
    out["mon"] = sorted({int(d[5:7]) for d, _ in last})
    if out["prev"] > 0 and out["dps"] > 0:
        out["g"] = round(out["dps"] / out["prev"] - 1, 4)
    amts = [a for _, a in last]
    if kind == "주식" and len(amts) >= 2:
        # 평소(나머지의 가운데 값)의 5배가 넘는 1회 배당 → 특별배당일 가능성. 연말 배당이 분기 배당의 3~4배인 금융지주는 걸리지 않게 5배.
        # ETF 는 4월(연말 배당이 들어오는 달) 분배금이 원래 크므로 보지 않는다.
        big = max(amts)
        med = statistics.median(sorted(amts)[:-1])
        if med > 0 and big > 5 * med:
            out["spec"] = round(big, 2)
    return out


# ── 한 종목 ───────────────────────────────────────────────────────────
def one(item, today):
    code, kind = item["c"], item["k"]
    e = dict(item)
    errs = []
    try:
        info = etf_info(code) if kind == "ETF" else stock_info(code)
        for k, v in info.items():
            if v not in (None, ""):
                e[k if k != "name" else "n"] = v
    except Exception as ex:
        errs.append(f"네이버 {ex}")
    try:
        closes, divs = yahoo(code)
        e.update(price_stats(closes, today))
        e.update(div_stats(divs, today, kind))
    except Exception as ex:
        errs.append(f"Yahoo {ex}")
    if e.get("dps") is None and e.get("dpsN"):          # Yahoo 가 없으면 네이버 1년 합
        e["dps"], e["src"] = e["dpsN"], "네이버"
    elif e.get("dps") is not None:
        e["src"] = "Yahoo"
        if e.get("dpsN") is not None and abs(e["dpsN"] - e["dps"]) >= 1:
            e["gap"] = round(e["dpsN"] - e["dps"], 2)
    if e.get("dps") and e.get("p"):
        e["y"] = round(e["dps"] / e["p"], 5)
        if e.get("p1y"):
            e["tr"] = round(e.get("r1y", 0) + e["dps"] / e["p1y"], 4)
    if kind == "ETF" and e.get("lst") and e["lst"] > (today - dt.timedelta(days=365)).isoformat():
        e["young"] = True                                  # 상장 1년 미만 — 1년치 분배가 아님
    if kind == "주식" and e.get("dps") and e.get("eps") and e["eps"] > 0:
        e["payout"] = round(e["dps"] / e["eps"], 3)
    if errs:
        e["err"] = errs
    time.sleep(0.25)
    return e


def candidates(quick=False):
    import collect_etf as CE
    dash = {c: (name, grp) for c, (name, _t, grp) in list(getattr(CE, "ISA_EXTRA", {}).items()) + list(CE.ASSETS.items())}
    items = {}
    try:
        lst = etf_list()
    except Exception as ex:
        print("ETF 목록 실패:", ex)
        lst = []
    for r in lst:
        code = str(r.get("itemcode", "")).zfill(6)
        if (r.get("marketSum") or 0) >= MIN_AUM or code in dash:
            items[code] = {"c": code, "n": r.get("itemname"), "k": "ETF", "tab": r.get("etfTabCode"),
                           "aum": r.get("marketSum"), "tv": round((r.get("amonut") or 0) / 100, 1)}   # 거래대금 백만 원 → 억 원
    for code, (name, grp) in dash.items():
        items.setdefault(code, {"c": code, "n": name, "k": "ETF", "tab": None})
        items[code]["dash"] = grp
    import pandas as pd
    sec = pd.read_csv("data/sectors.csv", dtype={"종목코드": str})
    for _, r in sec.iterrows():
        code = str(r["종목코드"]).zfill(6)
        items[code] = {"c": code, "n": r["종목명"], "k": "주식", "sec": r.get("섹터") or r.get("업종")}
    if quick:
        keep = [c for c, v in items.items() if v["k"] == "ETF" and v.get("dash")] + [c for c, v in items.items() if v["k"] == "주식"][:20]
        items = {c: items[c] for c in keep}
    return list(items.values())


def build(quick=False):
    today = dt.datetime.now(KST).date()
    old = {}
    if os.path.exists(OUT):
        try:
            old = {e["c"]: e for e in json.load(open(OUT, encoding="utf-8")).get("items", [])}
        except Exception:
            old = {}
    cands = candidates(quick)
    with ThreadPoolExecutor(WORKERS) as ex:
        got = list(ex.map(lambda it: one(it, today), cands))
    items, fails = [], []
    for e in got:
        e["cat"] = etf_category(e.get("n"), e.get("tab")) if e["k"] == "ETF" else "주식"
        e["reg"] = region(e.get("n"), e.get("tab"), e["k"])
        e["hedge"] = bool(re.search(r"\(H\)", e.get("n") or ""))
        if e.get("dps") is None and e["c"] in old:               # 이번에 못 받음 → 지난번 값
            keep = dict(old[e["c"]])
            keep["stale"] = keep.get("stale") or keep.get("asof")
            e = keep
            fails.append(e["c"])
        elif e.get("err"):
            fails.append(e["c"])
        if not e.get("dps") or not e.get("p"):
            continue                                              # 지난 1년 배당이 없거나 가격이 없으면 뺀다
        e.setdefault("asof", today.isoformat())
        e.pop("tab", None)
        e.pop("taxcode", None)
        items.append(e)
    items.sort(key=lambda e: -(e.get("y") or 0))
    return {
        "what": "배당·분배금이 나오는 ETF 와 주식 — 1년 배당·분배율·비용·특성",
        "generated": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
        "window": {"from": (today - dt.timedelta(days=365)).isoformat(), "to": today.isoformat()},
        "scope": {"etf": f"시가총액 {MIN_AUM}억 원 이상 ETF + 대시보드 ETF 중 지난 1년 분배가 있었던 것",
                  "stock": "대시보드가 다루는 대형주(sectors.csv) 중 지난 1년 배당이 있었던 것",
                  "checked": len(cands)},
        "tax": TAX, "tax_note": TAX_NOTE, "sell_tax": {"ETF": 0.0, "주식": SELL_TAX},
        "failed": fails,
        "items": items,
    }


def selftest():
    a = etf_info("161510")
    s = stock_info("105560")
    c, d = yahoo("105560")
    assert a.get("fee") is not None and a.get("dpsN"), a
    assert s.get("dpsN") and s.get("per"), s
    assert len(c) > 200 and d, (len(c), d[:2])
    print("ok", a["name"], a["fee"], a["dpsN"], "|", s["name"], s["dpsN"], s["per"], "| yahoo", len(c), "종가", d[-2:])
    print(etf_category("TIGER 미국배당+7%프리미엄다우존스", 4), etf_category("PLUS 고배당주", 2), etf_category("TIGER 리츠부동산인프라", 2),
          etf_category("KODEX 미국배당다우존스", 4), etf_category("KODEX 국고채3년", 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    t0 = time.time()
    out = build(a.quick)
    txt = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    for p in (OUT, DOCS):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt)
    it = out["items"]
    print(f"배당 모음: ETF {sum(e['k'] == 'ETF' for e in it)} · 주식 {sum(e['k'] == '주식' for e in it)} "
          f"(살펴본 {out['scope']['checked']}개 · 실패 {len(out['failed'])}) · {time.time() - t0:.0f}초 · {len(txt) // 1024}KB")


if __name__ == "__main__":
    main()
