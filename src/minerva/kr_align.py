"""국장 역배→정배 감시(🌱 성장 후보 탭의 국장 칸). 주문 없음, 매수 추천 아님.

사용자 2026-11-28: 장기 역배열에서 정배열을 시도하는 국장 종목을 성장 후보에 넣고
"역배에서 정배로 바뀌면 알려줘".

- 종목: `~/.minerva/growth/kr_watch.json`(저장소에 두지 않는다) `{"stocks": [{"code", "name"}]}`.
  야후 `<code>.KS`를 먼저, 없으면 `.KQ`.
- 이평선: 일봉 종가 단순이평 5·20·50·120(원전 차트의 검정·보라·빨강·주황 선).
  정배 = 5 > 20 > 50 > 120, 역배 = 5 < 20 < 50 < 120, 나머지는 혼합.
- 알림: 마지막 확정 봉이 정배이고, 지난 `LOOKBACK`봉 안에 역배였던 날이 있고,
  알림 상태(`kr_alert.json`)의 직전 상태가 정배가 아니면 텔레그램 한 번.
  정배가 풀리면 상태를 되돌려 다음 전환 때 다시 알린다.
- 참고 칸(지표 분석 참고, 미검증):
  - 주의: 최근 3봉 고가가 볼린저(20,2) 상단 이상이고
    스토캐(5)가 최근 3봉 안에 80 아래로 꺾임
    → "볼밴 상단 + SCR 과매수 이탈" 자리. 접근하면 물릴 수 있다.
  - 매수각: 종가가 20일선 위(단기 지지 유지)이고 최근 3봉 안에 스토캐가 20 위로 돌파.
- 장 마감 뒤(평일 16:20 KST) 타이머로 돈다. 장중에 돌리면 오늘 봉은 미확정이라 빼고 판단한다.

실행: `python -m minerva.kr_align [--dry] [--notify]`
결과: `~/.minerva/growth/kr.json` → `/api/growth`의 `kr` → 화면 🌱 성장 후보 탭.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from minerva.strategy.indicators import Bar, resample, sma, stoch_fast_k, tm_states

KST = timezone(timedelta(hours=9))
MAS = (5, 20, 50, 120)
LOOKBACK = 250
BB_N, BB_K = 20, 2.0
RECENT = 3
SLOPE_BARS = 5  # 이평선 기울기: 5봉 전보다 높으면 오름
CLOSE_HHMM = (16, 0)  # 이 시각(KST) 전에는 오늘 봉을 미확정으로 본다(15:30 마감 + 야후 지연)
MAX_AGE_DAYS = 7  # 마지막 봉이 이보다 오래되면 거래 정지·상장폐지로 보고 뺀다
SLEEP = 0.3
MA_BARS = 1260  # 이평 배열·역배 이력은 최근 약 5년 일봉으로 본다(예전 범위 그대로)
FRAMES = (("D", "일봉"), ("W", "주봉"), ("M", "월봉"), ("Y", "연봉"))
NOTE = (
    "관심 목록이지 매수 추천이 아닙니다."
    " 정배 전환 알림과 참고 칸은 지표 분석 참고이고 미검증입니다."
)


def growth_dir() -> Path:
    from minerva import growth

    return growth.growth_dir()


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


def align(vals: list) -> str | None:
    """이평 값(짧은 것부터) → 정배·역배·혼합. 하나라도 없으면 None."""
    if any(v is None for v in vals):
        return None
    if all(a > b for a, b in zip(vals, vals[1:])):
        return "정배"
    if all(a < b for a, b in zip(vals, vals[1:])):
        return "역배"
    return "혼합"


def confirmed(bars: list[Bar], now: datetime) -> list[Bar]:
    """장 마감 전이면 오늘 봉을 뺀다(미확정)."""
    now = now.astimezone(KST)
    if bars and bars[-1].day == now.date() and (now.hour, now.minute) < CLOSE_HHMM:
        return bars[:-1]
    return bars


def analyze(bars: list[Bar]) -> dict:
    closes = [b.close for b in bars]
    ma = {n: sma(closes, n) for n in MAS}
    states = [align([ma[n][i] for n in MAS]) for i in range(len(bars))]
    k = stoch_fast_k(bars, 5)
    mid = sma(closes, BB_N)
    i = len(bars) - 1
    win = closes[i - BB_N + 1 : i + 1]
    upper = None
    if mid[i] is not None and len(win) == BB_N:
        sd = (sum((x - mid[i]) ** 2 for x in win) / BB_N) ** 0.5
        upper = mid[i] + BB_K * sd
    lo = max(0, i - LOOKBACK + 1)
    rev = [j for j in range(lo, i + 1) if states[j] == "역배"]
    since = None  # 지금 상태가 몇 봉째인지
    j = i
    if states[i] is not None:
        j = i
        while j > 0 and states[j - 1] == states[i]:
            j -= 1
        since = bars[j].day.isoformat()
    recent = range(max(1, i - RECENT + 1), i + 1)
    crosses = [
        j for j in recent if k[j - 1] is not None and k[j] is not None and k[j - 1] <= 20 < k[j]
    ]
    k_cross_up = bool(crosses)
    k_drop = any(
        k[j - 1] is not None and k[j] is not None and k[j - 1] >= 80 > k[j] for j in recent
    )
    bb_top = (
        upper is not None and max(b.high for b in bars[max(0, i - RECENT + 1) : i + 1]) >= upper
    )
    above20 = ma[20][i] is not None and closes[i] > ma[20][i]

    # 가장 최근 장기 역배 구간 = 50일선 < 120일선이 이어진 구간(혼합 날이 끼어도 끊기지 않게)
    def low(j: int) -> bool:
        return ma[50][j] is not None and ma[120][j] is not None and ma[50][j] < ma[120][j]

    run_end = next((j for j in range(i, -1, -1) if low(j)), None)
    run_start = run_end
    while run_start is not None and run_start > 0 and low(run_start - 1):
        run_start -= 1
    full_rev = (
        sum(1 for j in range(run_start, run_end + 1) if states[j] == "역배")
        if run_end is not None
        else 0
    )
    n_rev = sum(1 for j in range(lo, i + 1) if states[j] == "역배")

    def slope(n: int) -> bool | None:
        a, b = ma[n][i], ma[n][i - SLOPE_BARS] if i >= SLOPE_BARS else None
        return None if a is None or b is None else a > b

    def gap(a, b) -> float | None:
        return None if a is None or b is None or b == 0 else round((a / b - 1) * 100, 1)

    return {
        "date": bars[i].day.isoformat(),
        "close": closes[i],
        "state": states[i],
        "state_since": since,
        "prev_state": states[i - 1] if i > 0 else None,
        "last_reverse": bars[rev[-1]].day.isoformat() if rev else None,
        "ma": {str(n): (round(ma[n][i], 2) if ma[n][i] is not None else None) for n in MAS},
        "pairs_up": sum(
            1
            for a, b in zip(MAS, MAS[1:])
            if ma[a][i] is not None and ma[b][i] is not None and ma[a][i] > ma[b][i]
        ),
        "stoch": round(k[i], 1) if k[i] is not None else None,
        "bb_upper": round(upper, 2) if upper is not None else None,
        "rev_start": bars[run_start].day.isoformat() if run_start is not None else None,
        "rev_end": bars[run_end].day.isoformat() if run_end is not None else None,
        "rev_bars": (run_end - run_start + 1) if run_end is not None else 0,
        "rev_full": full_rev,
        "rev_ongoing": run_end == i,
        "rev_from_data_start": bool(
            run_start is not None and (run_start == 0 or ma[120][run_start - 1] is None)
        ),
        "cross_date": bars[crosses[-1]].day.isoformat() if crosses else None,
        "rev_low": (
            round(min(closes[run_start : run_end + 1]), 2) if run_end is not None else None
        ),
        "from_low": (
            round((closes[i] / min(closes[run_start : run_end + 1]) - 1) * 100, 1)
            if run_end is not None
            else None
        ),
        "rev_share": round(n_rev / (i - lo + 1) * 100),
        "pairs": [
            bool(ma[a][i] is not None and ma[b][i] is not None and ma[a][i] > ma[b][i])
            for a, b in zip(MAS, MAS[1:])
        ],
        "rising": {str(n): slope(n) for n in (20, 50, 120)},
        "gap_close_120": gap(closes[i], ma[120][i]),
        "gap_50_120": gap(ma[50][i], ma[120][i]),
        "bars_in_state": (i - j + 1) if states[i] is not None else 0,
        "caution": bool(bb_top and k_drop),
        "buy_zone": bool(above20 and k_cross_up),
    }


def fetch(code: str, fetch_bars: Callable | None = None) -> tuple[str, list[Bar]]:
    from minerva.strategy.report import fetch_yahoo

    fetch_bars = fetch_bars or (lambda t: fetch_yahoo(t, "max", ttl=0))  # 연봉 SCR용 전체
    last: Exception | None = None
    for suf in (".KS", ".KQ"):
        try:
            bars = fetch_bars(code + suf)
        except Exception as e:  # noqa: BLE001 — 시장 접미사가 틀리면 야후가 404
            last = e
            continue
        if bars and (datetime.now(KST).date() - bars[-1].day).days > MAX_AGE_DAYS:
            last = RuntimeError(f"마지막 봉 {bars[-1].day} (오래됨)")
            continue
        if len(bars) >= max(MAS) + 2:
            return code + suf, bars
    raise RuntimeError(f"자료 없음({type(last).__name__ if last else '봉 부족'})")


def run(
    now: datetime | None = None, fetch_bars: Callable | None = None, sleep: Callable = time.sleep
) -> dict:
    now = now or datetime.now(KST)
    watch = read_json(growth_dir() / "kr_watch.json")
    if not isinstance(watch, dict):
        watch = {"stocks": []}
    rows, errors = [], []
    for s in watch.get("stocks", []):
        try:
            ticker, bars = fetch(s["code"], fetch_bars)
            bars = confirmed(bars, now)
            r = analyze(bars[-MA_BARS:])
            r["stage"], r["history"] = stage(r), history(r)
            r["scr"] = scr_frames(bars, now.astimezone(KST).date())
            rows.append(
                {
                    "code": s["code"],
                    "name": s.get("name", ""),
                    "ticker": ticker,
                    "added": s.get("added"),
                    **r,
                }
            )
        except Exception as e:  # noqa: BLE001 — 한 종목 실패가 목록 전체를 막지 않게
            errors.append({"code": s.get("code"), "name": s.get("name", ""), "error": str(e)[:80]})
        sleep(SLEEP)
    order = {"정배": 0, "혼합": 1, "역배": 2, None: 3}
    rows.sort(key=lambda r: (order.get(r["state"], 3), -r["pairs_up"]))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": NOTE,
        "mas": list(MAS),
        "rows": rows,
        "errors": errors,
    }


def frame_bars(daily: list[Bar], frame: str, today) -> tuple[list[Bar], Bar | None]:
    """(확정 봉들, 진행 중 봉). 주봉은 금요일 마감 또는 다음 주, 월·연봉은 그 달·해 마지막
    평일 마감 또는 다음 달·해가 되면 확정. 휴장으로 금요일·말일이 비면 다음 기간에 확정된다."""
    if frame == "D" or not daily:
        return list(daily), None
    if frame == "Y":
        out, group = [], []
        for b in daily:
            if group and b.day.year != group[0].day.year:
                out.append(_merge_all(group))
                group = []
            group.append(b)
        if group:
            out.append(_merge_all(group))
    else:
        out = resample(daily, frame)
    last = daily[-1].day
    nxt = last + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    if frame == "W":
        done = last.weekday() == 4 or today.isocalendar()[:2] > last.isocalendar()[:2]
    elif frame == "M":
        done = nxt.month != last.month or (today.year, today.month) > (last.year, last.month)
    else:
        done = nxt.year != last.year or today.year > last.year
    return (out, None) if done else (out[:-1], out[-1])


def _merge_all(group: list[Bar]) -> Bar:
    return Bar(
        day=group[-1].day,
        open=group[0].open,
        high=max(b.high for b in group),
        low=min(b.low for b in group),
        close=group[-1].close,
        volume=sum(b.volume for b in group),
    )


def _r1(v):
    return None if v is None else round(v, 1)


def _scr_one(bars: list[Bar]) -> dict:
    """마지막 봉의 SCR 값·단계와 최근 3단 돌파·이탈 날짜(3봉 창, momentum-tm과 같은 계산)."""
    if len(bars) < 2:
        return {"bars": len(bars)}
    s = tm_states(bars)
    cur = s[-1]
    cci_v, rsi_v = cur.cci, cur.rsi
    if cci_v is None or rsi_v is None:
        way = None
    elif cci_v > 0 and rsi_v > 50:
        way = "상방"
    elif cci_v < 0 and rsi_v < 50:
        way = "하방"
    else:
        way = "혼조"

    def last_at(key: str):
        for j in range(len(s) - 1, -1, -1):
            if getattr(s[j], key) == 3:
                return s[j].day.isoformat(), len(s) - 1 - j
        return None, None

    up_d, up_ago = last_at("long_level")
    dn_d, dn_ago = last_at("short_level")
    return {
        "bars": len(bars),
        "date": cur.day.isoformat(),
        "stoch": _r1(cur.stoch),
        "cci": _r1(cci_v),
        "rsi": _r1(rsi_v),
        "way": way,
        "long": cur.long_level,
        "short": cur.short_level,
        "up3": up_d,
        "up3_ago": up_ago,
        "down3": dn_d,
        "down3_ago": dn_ago,
    }


def scr_frames(daily: list[Bar], today) -> dict:
    """일·주·월·연봉 SCR(스토캐 5·CCI 20·RSI 14, 원문 설정). 확정 봉 기준 + 진행 중 봉 참고."""
    out = {}
    for f, _ in FRAMES:
        done, live = frame_bars(daily, f, today)
        r = _scr_one(done)
        if live is not None:
            p = _scr_one(done + [live])
            r["live"] = {
                k: p.get(k) for k in ("date", "stoch", "cci", "rsi", "way", "long", "short")
            }
        out[f] = r
    return out


def scr_text(f: str, r: dict) -> str:
    """한 시간축 한 줄(텔레그램·시험용)."""
    name = dict(FRAMES)[f]
    if not r or r.get("stoch") is None:
        return f"{name}: 자료 부족({r.get('bars', 0)}봉)"

    def n0(v) -> str:
        return "-" if v is None else f"{v:.0f}"

    vals = f"스토캐 {n0(r['stoch'])} · CCI {n0(r['cci'])} · RSI {n0(r['rsi'])}"
    now = []
    if r.get("long"):
        now.append(f"{r['long']}단 돌파")
    if r.get("short"):
        now.append(f"{r['short']}단 이탈")
    tail = f" · 마지막 3단 돌파 {r['up3']}" if r.get("up3") else " · 3단 돌파 기록 없음"
    way = r.get("way") or "판단 불가"
    return f"{name}: {way} · {vals} · 지금 {', '.join(now) or '신호 없음'}{tail}"


def scr_short(r: dict) -> str:
    """알림용 한 줄: 시간축마다 방향·지금 단계(확정 봉)."""
    parts = []
    for f, name in FRAMES:
        x = (r.get("scr") or {}).get(f) or {}
        if x.get("stoch") is None:
            parts.append(f"{name[0]} 자료 부족")
            continue
        sig = []
        if x.get("long"):
            sig.append(f"{x['long']}단 돌파")
        if x.get("short"):
            sig.append(f"{x['short']}단 이탈")
        parts.append(f"{name[0]} {x.get('way') or '-'}{'·' + '·'.join(sig) if sig else ''}")
    return "SCR " + " / ".join(parts)


def stage(r: dict) -> str:
    """지금 단계 한 줄: 정배 며칠째 / 정배 직전 / 고개 드는 중 / 바닥 다지는 중 / 역배 진행 중."""
    names = ("5>20", "20>50", "50>120")
    pairs = r.get("pairs") or [False] * 3
    up = r.get("rising") or {}
    if r["state"] == "정배":
        return f"정배 {r['bars_in_state']}일째"
    if r["state"] == "역배":
        return f"역배 진행 중({r['bars_in_state']}일째)"
    miss = ", ".join(n for n, ok in zip(names, pairs) if not ok)
    if pairs[2] and sum(pairs) < 3:
        return f"정배 중 단기 눌림(장기선 50>120 유지, 남은 것 {miss})"
    if sum(pairs) == 2:
        extra = ""
        if not pairs[2] and r.get("gap_50_120") is not None:
            extra = f", 50일선이 120일선 {r['gap_50_120']:+.1f}%"
        return f"정배 직전(남은 것 {miss}{extra})"
    lifting = (r.get("gap_close_120") or -1) > 0 and up.get("20") and up.get("50")
    if lifting:
        return f"고개 드는 중(20·50일선 오름, 120일선 위, 남은 것 {miss})"
    return f"바닥 다지는 중(남은 것 {miss})"


def history(r: dict) -> str:
    """장기 역배 이력 한 줄."""
    if not r.get("rev_start"):
        return "최근 약 5년 안에 장기 역배(50<120일선) 없음"
    months = r["rev_bars"] / 21
    cut = "(자료 시작부터, 실제로는 더 김)" if r.get("rev_from_data_start") else ""
    tail = " · 아직 진행 중" if r.get("rev_ongoing") else " → 그 뒤 50일선이 120일선 위로"
    return (
        f"장기 역배(50<120일선) {r['rev_start']}{cut}~{r['rev_end']} 약 {months:.1f}개월"
        f"(완전 역배 {r['rev_full']}일){tail} · 그 구간 최저 {r['rev_low']:,.0f}원 대비"
        f" {r['from_low']:+.0f}% · 최근 1년 중 완전 역배 {r['rev_share']}%"
    )


def buys(data: dict, state: dict) -> list[dict]:
    """눌림 매수각 새로 뜸: 정배이거나 정배 직전(쌍 2개 이상), 볼밴 상단 과매수 이탈 아님,
    직전 실행에는 매수각이 아니었음. 처음 보는 종목은 기억만."""
    out = []
    for r in data.get("rows", []):
        st = state.get(r["code"])
        if st is None or "buy_cross" not in st or not r.get("buy_zone") or r.get("caution"):
            continue  # 처음 보거나 옛 상태 파일이면 기억만
        if (r["state"] == "정배" or r["pairs_up"] >= 2) and r.get("cross_date") != st["buy_cross"]:
            out.append(r)
    return out


def buy_text(rows: list[dict]) -> str:
    lines = ["🛒 국장 눌림 매수각(20일선 위 유지 + 스토캐 20 상향 돌파, 확정 봉)"]
    for r in rows:
        lines.append(
            f"- {r['name']}({r['code']}) {r['close']:,.0f}원 · {stage(r)}"
            f" · 20일선 {r['ma']['20']:,.0f}원(깨지면 진입 X)"
        )
        if r.get("scr"):
            lines.append(f"  {scr_short(r)}")
    lines.append(
        "지표 분석 참고·미검증. 한 번에 사지 말고 분할로. 관심 목록이지 매수 추천이 아닙니다."
    )
    return "\n".join(lines)


def flips(data: dict, state: dict) -> list[dict]:
    """알림 대상: 지금 정배, 지난 LOOKBACK봉 안에 역배 있었음, 직전 상태가 정배 아님,
    그 역배가 지난번 알린 역배보다 뒤(정배↔혼합 흔들림으로 같은 전환을 다시 알리지 않게).
    처음 보는 종목(상태에 없음)은 기억만 한다(오래전 전환을 한꺼번에 보내지 않게)."""
    out = []
    for r in data.get("rows", []):
        st = state.get(r["code"])
        if st is None or r["state"] != "정배" or not r.get("last_reverse"):
            continue
        if st.get("state") != "정배" and r["last_reverse"] > (st.get("alerted_rev") or ""):
            out.append(r)
    return out


def _pct(v) -> str:
    return "-" if v is None else f"{v:+.1f}%"


def alert_text(rows: list[dict]) -> str:
    lines = ["🌱 국장 역배→정배 전환(일봉 5>20>50>120, 확정 봉)"]
    for r in rows:
        tag = (
            " · ⚠️볼밴 상단 과매수 이탈"
            if r["caution"]
            else " · 매수각(20일선 위+스토캐 돌파)"
            if r["buy_zone"]
            else ""
        )
        lines.append(
            f"- {r['name']}({r['code']}) {r['close']:,.0f}원, {r['state_since']}부터 정배"
            f"\n  이력: {history(r)}\n  지금: 120일선 대비 {_pct(r.get('gap_close_120'))},"
            f" 스토캐 {r['stoch']}{tag}"
        )
        if r.get("scr"):
            lines.append(f"  {scr_short(r)}")
    lines.append(
        "지표 분석 참고·미검증. 볼밴 상단+과매수 이탈 자리는 피하고,"
        " 눌림 뒤 지지선 위 스토캐 돌파에서 분할로."
    )
    lines.append("관심 목록이지 매수 추천이 아닙니다.")
    return "\n".join(lines)


def notify(data: dict, state_path: Path, send: Callable | None = None) -> list[dict]:
    """전환이 있으면 한 번 보내고, 보내기에 성공해야 상태를 남긴다(실패면 다음 실행에 다시)."""
    state = read_json(state_path) or {}
    todo = flips(data, state)
    todo_buy = buys(data, state)
    want_buy = {r["code"] for r in todo_buy}
    if send is None and (todo or todo_buy):
        from minerva import notify as nt

        send = nt.send
    if todo and not send(alert_text(todo)):
        return []
    if todo_buy and not send(buy_text(todo_buy)):
        todo_buy = []  # 다음 실행에 다시(buy_zone을 기억하지 않음)
    bought = {r["code"] for r in todo_buy}
    # 지금 상태를 남긴다. 역배 이력 없이 정배인 종목도 정배로 남겨
    # 같은 정배 구간에 다시 알리지 않는다
    sent = {r["code"] for r in todo}
    for r in data.get("rows", []):
        if r["state"] is None:
            continue
        old = state.get(r["code"]) or {}
        rev = r.get("last_reverse") if r["code"] in sent else old.get("alerted_rev")
        # 같은 스토캐 돌파(날짜)는 한 번만. 보내지 못한 매수각은 기억하지 않아 다음 실행에 다시
        cross = old.get("buy_cross")
        if r["code"] in bought or (r["code"] not in want_buy and r.get("buy_zone")):
            cross = r.get("cross_date")
        state[r["code"]] = {
            "state": r["state"],
            "date": r["date"],
            "alerted_rev": rev,
            "buy_cross": cross,
        }
    write_json(state_path, state)
    return todo + todo_buy


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry", action="store_true", help="파일·알림 없이 요약만")
    ap.add_argument("--notify", action="store_true", help="역배→정배 전환이면 텔레그램")
    a = ap.parse_args(argv)
    data = run()
    for r in data["rows"]:
        print(
            f"{r['code']} {r['name']:10} {r['state'] or '-':3} since {r['state_since']} "
            f"rev {r['last_reverse']} pairs {r['pairs_up']}/3 k {r['stoch']} "
            f"{'caution ' if r['caution'] else ''}{'buy_zone' if r['buy_zone'] else ''}"
        )
    for e in data["errors"]:
        print(f"ERR {e}", file=sys.stderr)
    if a.dry:
        return 0
    if not data["rows"] and data["errors"]:
        return 1  # 전부 실패면 지난 파일을 그대로 둔다
    write_json(growth_dir() / "kr.json", data)
    if a.notify:
        sent = notify(data, growth_dir() / "kr_alert.json")
        if sent:
            print(f"알림 보냄: {', '.join(r['name'] for r in sent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
