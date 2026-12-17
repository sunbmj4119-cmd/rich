"""
ETF 분배금 — 1년에 얼마 받나 (2026-12-17)

  대시보드에 나오는 ETF 18개(ISA 안내 6 + 전천후·회전 12)마다
    · 1주당 최근 1년 분배금과 분배율(= 1년 분배금 ÷ 오늘 가격)
    · 총보수(연 %)
    · 날짜별 분배 기록(최근 2년) — 1년 합이 어떻게 나왔는지 보이게
    · 지난 1년 가격 변화 — 분배금이 나가는 날 가격이 그만큼 내려가므로 둘을 함께 본다
  를 모은다. 금액·계좌별 세금 계산은 화면(docs/etf_div.html)이 한다.

  자료원 (둘 다 로그인·키 없음)
    네이버 ETF 분석  m.stock.naver.com/api/stock/{code}/etfAnalysis
                     dividend.dividendPerShareTtm(최근 1년 1주당 분배금) · dividendYieldTtm · totalFee(총보수) · 운용사 · 기초지수 · 상장일
    Yahoo 차트       query1.finance.yahoo.com/v8/finance/chart/{code}.KS?events=div — 분배 날짜(배당락일)와 1주당 금액
    두 곳의 최근 1년 합이 다르면 네이버 값을 쓰고 차이를 기록한다 (2026-12-17 18개 모두 같았음).
  가격: data/etf_ohlcv.csv 의 마지막 종가(대시보드의 다른 화면과 같은 값) — 없으면 네이버 현재가.
  한 ETF 가 실패하면 지난번 값을 그대로 두고 'stale' 에 그 날짜를 적는다. 전부 실패해도 오류로 끝내지 않는다.

  python src/etf_div.py            → data/etf_div.json · docs/etf_div.json
  python src/etf_div.py --selftest → 접속·형식만 점검 (161510 하나)
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "data/etf_div.json"
DOCS = "docs/etf_div.json"
OHLCV = "data/etf_ohlcv.csv"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Referer": "https://m.stock.naver.com/"}
NAVER = "https://m.stock.naver.com/api/stock/{code}/etfAnalysis"
NAVER_BASIC = "https://m.stock.naver.com/api/stock/{code}/basic"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS"
# 계좌별 분배금 세금 — income_goal.py 와 같은 값 (ISA 는 비과세 한도를 넘는 몫 9.9% 로 보수적, 연금은 꺼낼 때 55~69세 5.5%)
TAX = {"일반": 0.154, "ISA": 0.099, "연금": 0.055}
TAX_NOTE = {"일반": "일반 계좌 — 분배금마다 15.4% 를 떼고 들어옴",
            "ISA": "ISA — 순이익 200만 원(서민형 400만 원)까지 세금 없음, 넘는 몫 9.9% (여기서는 전부 9.9% 로 보수적으로 셈)",
            "연금": "연금저축·IRP — 받을 때는 안 떼고 계좌 안에 쌓였다가, 55~69세에 연금으로 꺼낼 때 5.5%"}


def etf_list():
    """대시보드에 나오는 순서: ISA 안내 ETF → 전천후·회전 ETF. (code, 이름, 자산군, 세금 구분)"""
    import collect_etf as CE
    out = []
    for code, (name, tax, grp) in list(getattr(CE, "ISA_EXTRA", {}).items()) + list(CE.ASSETS.items()):
        if code not in [c for c, *_ in out]:
            out.append((code, name, grp, tax))
    return out


def _get_json(url, params=None, tries=3):
    err = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=20)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}"
        except Exception as e:                       # 네트워크·형식 오류는 잠깐 쉬고 다시
            err = f"{type(e).__name__}: {str(e)[:80]}"
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"{url}: {err}")


def _num(s):
    try:
        return float(str(s).replace(",", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def naver(code):
    a = _get_json(NAVER.format(code=code))
    d = a.get("dividend") or {}
    listed = str(a.get("listedDate") or "")
    return {
        "name": a.get("itemName"),
        "fee": _num(a.get("totalFee")),                       # 연 % (예: 0.23)
        "dps_naver": _num(d.get("dividendPerShareTtm")),      # 최근 1년 1주당 분배금 (원)
        "yield_naver": _num(d.get("dividendYieldTtm")),       # 네이버가 계산한 분배율 (%)
        "months_naver": d.get("dividendMonthThisYear") or "",
        "issuer": a.get("issuerName"),
        "base_index": a.get("etfBaseIndex"),
        "listed": f"{listed[:4]}-{listed[4:6]}-{listed[6:]}" if len(listed) == 8 else None,
        "aum": a.get("marketValue"),
    }


def naver_price(code):
    b = _get_json(NAVER_BASIC.format(code=code))
    return _num(b.get("closePrice")), (b.get("localTradedAt") or "")[:10]


def yahoo(code):
    """최근 2년 분배 기록 [(배당락일, 1주당 원)] — 오래된 것부터"""
    js = _get_json(YAHOO.format(code=code), {"range": "2y", "interval": "1d", "events": "div"})
    res = (js.get("chart") or {}).get("result") or []
    if not res:
        raise RuntimeError("yahoo: 결과 없음")
    ev = (res[0].get("events") or {}).get("dividends") or {}
    rows = []
    for ts, v in ev.items():
        day = dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).astimezone(dt.timezone(dt.timedelta(hours=9))).date()
        amt = _num(v.get("amount"))
        if amt is not None and amt > 0:
            rows.append((day.isoformat(), round(amt, 2)))
    return sorted(rows)


def freq_label(n):
    return {0: "없음", 1: "1년에 한 번", 2: "반년마다", 4: "3달마다(분기)", 12: "매달"}.get(n, f"1년 {n}번")


def prices_from_csv():
    """data/etf_ohlcv.csv → {code: (마지막 날짜, 종가, 약 1년 전 종가)}"""
    if not os.path.exists(OHLCV):
        return {}
    import pandas as pd
    df = pd.read_csv(OHLCV, dtype={"종목코드": str}, usecols=["날짜", "종목코드", "종가"])
    df["종목코드"] = df["종목코드"].str.zfill(6)
    out = {}
    for code, g in df.dropna(subset=["종가"]).sort_values("날짜").groupby("종목코드"):
        last_d, last_p = g["날짜"].iloc[-1], float(g["종가"].iloc[-1])
        year_ago = (dt.date.fromisoformat(last_d) - dt.timedelta(days=365)).isoformat()
        prev = g[g["날짜"] <= year_ago]
        out[code] = (last_d, last_p, float(prev["종가"].iloc[-1]) if len(prev) else None)
    return out


def build(today=None):
    today = today or dt.date.today()
    cut1 = (today - dt.timedelta(days=365)).isoformat()
    cut2 = (today - dt.timedelta(days=730)).isoformat()
    old = {}
    if os.path.exists(OUT):
        try:
            old = {e["code"]: e for e in json.load(open(OUT, encoding="utf-8")).get("etfs", [])}
        except Exception:
            old = {}
    px = prices_from_csv()
    etfs, fails = [], []
    for code, name, grp, taxcls in etf_list():
        e = {"code": code, "name": name, "group": grp, "tax_class": taxcls}
        errs = []
        try:
            e.update({k: v for k, v in naver(code).items() if v not in (None, "")})
        except Exception as ex:
            errs.append(f"네이버 {ex}")
        try:
            pays = yahoo(code)
            e["payouts"] = [{"d": d, "a": a} for d, a in pays if d > cut2]
            last12 = [a for d, a in pays if d > cut1]
            prev12 = [a for d, a in pays if cut2 < d <= cut1]
            e["dps_yahoo"] = round(sum(last12), 2)
            e["n12"] = len(last12)
            e["dps_prev"] = round(sum(prev12), 2) if prev12 else 0.0
            e["n_prev"] = len(prev12)
        except Exception as ex:
            errs.append(f"Yahoo {ex}")
        # 가격
        if code in px:
            e["price_date"], e["price"], p1y = px[code]
            if p1y:
                e["r12m_price"] = round(e["price"] / p1y - 1, 4)
        else:
            try:
                e["price"], e["price_date"] = naver_price(code)
            except Exception as ex:
                errs.append(f"가격 {ex}")
        # 1주당 1년 분배금: 네이버 → 없으면 Yahoo 합
        if e.get("dps_naver") is not None:
            e["dps"], e["dps_src"] = e["dps_naver"], "네이버"
            if e.get("dps_yahoo") is not None and abs(e["dps_yahoo"] - e["dps_naver"]) >= 1:
                e["dps_gap"] = round(e["dps_yahoo"] - e["dps_naver"], 2)
        elif e.get("dps_yahoo") is not None:
            e["dps"], e["dps_src"] = e["dps_yahoo"], "Yahoo"
        if e.get("n12") is not None:
            e["freq"] = freq_label(e["n12"])
        if e.get("dps") is not None and e.get("price"):
            e["yield"] = round(e["dps"] / e["price"], 5)
        # 아무것도 못 받았으면 지난번 값을 그대로 (가격만 새로)
        if e.get("dps") is None and code in old:
            keep = dict(old[code])
            keep["stale"] = old[code].get("stale") or old[code].get("asof")
            for k in ("price", "price_date", "r12m_price"):
                if k in e:
                    keep[k] = e[k]
            if keep.get("dps") is not None and keep.get("price"):
                keep["yield"] = round(keep["dps"] / keep["price"], 5)
            e = keep
        e["asof"] = today.isoformat() if not e.get("stale") else e.get("asof")
        if errs:
            e["errors"] = errs
            fails.append(code)
        etfs.append(e)
        time.sleep(0.4)
    return {
        "what": "ETF 1주당 최근 1년 분배금 · 분배율 · 총보수 · 날짜별 분배 기록 — 금액·세금 계산은 화면에서",
        "generated": dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"),
        "window": {"from": cut1, "to": today.isoformat()},
        "tax": TAX, "tax_note": TAX_NOTE,
        "sources": {"naver": "m.stock.naver.com ETF 분석 (최근 1년 분배금·분배율·총보수)",
                    "yahoo": "Yahoo Finance 분배 기록 (배당락일·1주당 금액)",
                    "price": "data/etf_ohlcv.csv 마지막 종가 (없으면 네이버 현재가)"},
        "failed": fails,
        "etfs": etfs,
    }


def selftest():
    n = naver("161510")
    y = yahoo("161510")
    assert n.get("fee") is not None and n.get("dps_naver") is not None, n
    assert y and all(len(r) == 2 for r in y), y[:3]
    print("ok", n["name"], "보수", n["fee"], "1년 분배금", n["dps_naver"], "기록", len(y), "건 · 최근", y[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    out = build()
    txt = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    for p in (OUT, DOCS):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(txt)
    ok = [e for e in out["etfs"] if e.get("dps") is not None]
    print(f"ETF 분배금 {len(ok)}/{len(out['etfs'])}개 · 실패 {out['failed'] or '없음'}")
    for e in sorted(ok, key=lambda e: -(e.get("yield") or 0))[:6]:
        print(f"  {e['code']} {e.get('name','')}: 1년 {e['dps']:,.0f}원/주 · 분배율 {100 * (e.get('yield') or 0):.2f}% · 보수 {e.get('fee')}%")


if __name__ == "__main__":
    main()
