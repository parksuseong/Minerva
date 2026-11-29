from datetime import date, datetime, timedelta

from minerva import kr_align as K
from minerva.strategy.indicators import Bar


def bars_from(closes, start=date(2025, 1, 1)):
    return [Bar(start + timedelta(days=i), c, c * 1.01, c * 0.99, c) for i, c in enumerate(closes)]


def test_align():
    assert K.align([4, 3, 2, 1]) == "정배"
    assert K.align([1, 2, 3, 4]) == "역배"
    assert K.align([2, 3, 1, 4]) == "혼합"
    assert K.align([None, 1, 2, 3]) is None


def test_analyze_down_then_up_turns_forward():
    closes = [200 - i for i in range(150)] + [50 + 3 * i for i in range(120)]
    r = K.analyze(bars_from(closes))
    assert r["state"] == "정배"
    assert r["last_reverse"] is not None
    assert r["pairs_up"] == 3


def test_confirmed_drops_today_before_close():
    b = bars_from([1.0] * 3, start=date(2026, 11, 26))
    now = datetime(2026, 11, 28, 10, 0, tzinfo=K.KST)
    assert len(K.confirmed(b, now)) == 2
    assert len(K.confirmed(b, now.replace(hour=16))) == 3


def test_flips_and_notify_once(tmp_path):
    row = {
        "code": "000001",
        "name": "가",
        "state": "정배",
        "last_reverse": "2026-08-01",
        "date": "2026-11-27",
        "close": 1000.0,
        "state_since": "2026-11-27",
        "stoch": 70.0,
        "caution": False,
        "buy_zone": False,
    }
    plain = dict(row, code="000002", last_reverse=None)
    data = {"rows": [row, plain]}
    sent = []
    st = tmp_path / "a.json"
    # 첫 실행은 기억만
    assert K.notify(data, st, send=lambda t: sent.append(t) or True) == [] and not sent
    K.notify({"rows": [dict(row, state="혼합"), plain]}, st, send=lambda t: True)
    out = K.notify(data, st, send=lambda t: sent.append(t) or True)
    assert [r["code"] for r in out] == ["000001"] and len(sent) == 1
    assert K.notify(data, st, send=lambda t: sent.append(t) or True) == []
    # 같은 역배 뒤 정배↔혼합 흔들림은 다시 알리지 않는다
    K.notify({"rows": [dict(row, state="혼합")]}, st, send=lambda t: True)
    assert K.notify(data, st, send=lambda t: sent.append(t) or True) == []
    # 새 역배를 거친 뒤 정배면 다시 알린다
    K.notify(
        {"rows": [dict(row, state="역배", last_reverse="2026-11-28")]}, st, send=lambda t: True
    )
    again = dict(row, last_reverse="2026-11-28")
    assert len(K.notify({"rows": [again]}, st, send=lambda t: sent.append(t) or True)) == 1


def test_notify_send_fail_keeps_state(tmp_path):
    row = {
        "code": "1",
        "name": "가",
        "state": "정배",
        "last_reverse": "x",
        "date": "d",
        "close": 1.0,
        "state_since": "d",
        "stoch": 1.0,
        "caution": False,
        "buy_zone": False,
    }
    st = tmp_path / "a.json"
    K.write_json(st, {"1": {"state": "혼합", "date": "c"}})
    assert K.notify({"rows": [row]}, st, send=lambda t: False) == []
    assert K.read_json(st)["1"]["state"] == "혼합"


def test_fetch_falls_back_to_kq():
    def fb(t):
        if t.endswith(".KS"):
            raise OSError("404")
        return bars_from([1.0] * 130, start=date.today() - timedelta(days=129))

    t, b = K.fetch("123456", fb)
    assert t == "123456.KQ" and len(b) == 130


def test_fetch_rejects_stale():
    import pytest

    with pytest.raises(RuntimeError):
        K.fetch("1", lambda t: bars_from([1.0] * 130, start=date(2020, 1, 1)))


def _row(**kw):
    r = {
        "code": "1",
        "name": "가",
        "state": "혼합",
        "last_reverse": "2026-08-01",
        "date": "d",
        "close": 1000.0,
        "state_since": "d",
        "stoch": 30.0,
        "caution": False,
        "buy_zone": False,
        "pairs": [True, True, False],
        "pairs_up": 2,
        "rising": {"20": True, "50": True},
        "gap_close_120": 5.0,
        "gap_50_120": -3.0,
        "bars_in_state": 4,
        "ma": {"20": 950.0},
        "rev_start": "2026-01-02",
        "rev_end": "2026-11-27",
        "rev_bars": 210,
        "rev_full": 80,
        "rev_ongoing": True,
        "cross_date": "2026-11-27",
        "rev_low": 700.0,
        "from_low": 42.9,
        "rev_share": 40,
    }
    r.update(kw)
    return r


def test_stage_and_history_text():
    assert K.stage(_row()).startswith("정배 직전(남은 것 50>120")
    assert K.stage(_row(pairs=[False, True, True])).startswith("정배 중 단기 눌림")
    assert K.stage(_row(state="정배", bars_in_state=9)) == "정배 9일째"
    assert K.stage(_row(pairs=[True, False, False], pairs_up=1)).startswith("고개 드는 중")
    assert K.stage(_row(pairs=[False, False, False], pairs_up=0, gap_close_120=-2)).startswith(
        "바닥 다지는 중"
    )
    h = K.history(_row())
    assert "10.0개월" in h and "진행 중" in h and "+43%" in h
    assert "없음" in K.history(_row(rev_start=None))


def test_pullback_buy_alert_once(tmp_path):
    st = tmp_path / "a.json"
    sent = []
    send = lambda t: sent.append(t) or True  # noqa: E731
    K.notify({"rows": [_row(cross_date=None)]}, st, send=send)  # 첫 실행: 기억만
    out = K.notify({"rows": [_row(buy_zone=True)]}, st, send=send)
    assert len(out) == 1 and "눌림 매수각" in sent[-1]
    assert K.notify({"rows": [_row(buy_zone=True)]}, st, send=send) == []
    # 20일선 아래로 잠깐 빠졌다 돌아와도 같은 돌파 날짜면 다시 알리지 않음
    K.notify({"rows": [_row()]}, st, send=send)
    assert K.notify({"rows": [_row(buy_zone=True)]}, st, send=send) == []
    # 새 돌파 날짜면 알림
    out = K.notify({"rows": [_row(buy_zone=True, cross_date="2026-12-01")]}, st, send=send)
    assert len(out) == 1
    # 볼밴 상단 과매수 이탈이면 매수각 알림 없음
    row = _row(buy_zone=True, caution=True, cross_date="x1")
    assert K.notify({"rows": [row]}, st, send=send) == []
    # 쌍이 1개뿐(정배 직전 아님)이면 알리지 않음
    row = _row(buy_zone=True, pairs_up=1, cross_date="x2")
    assert K.notify({"rows": [row]}, st, send=send) == []


def test_buy_send_fail_retries(tmp_path):
    st = tmp_path / "a.json"
    K.notify({"rows": [_row(cross_date=None)]}, st, send=lambda t: True)
    assert K.notify({"rows": [_row(buy_zone=True)]}, st, send=lambda t: False) == []
    assert len(K.notify({"rows": [_row(buy_zone=True)]}, st, send=lambda t: True)) == 1


def test_old_state_without_buy_key_only_records(tmp_path):
    st = tmp_path / "a.json"
    K.write_json(st, {"1": {"state": "혼합", "date": "d", "alerted_rev": None}})
    assert K.notify({"rows": [_row(buy_zone=True)]}, st, send=lambda t: True) == []
    assert K.read_json(st)["1"]["buy_cross"] == "2026-11-27"


def test_analyze_reverse_runs():
    r = K.analyze(bars_from([100 + i for i in range(300)]))
    assert r["rev_start"] is None and r["rev_bars"] == 0
    r = K.analyze(bars_from([400 - i for i in range(300)]))
    assert r["rev_ongoing"] and r["rev_from_data_start"] and r["state"] == "역배"
    r = K.analyze(bars_from([400 - i for i in range(200)] + [200 + 3 * i for i in range(150)]))
    assert not r["rev_ongoing"] and r["rev_from_data_start"] and r["rev_bars"] > 50
    assert "자료 시작부터" in K.history(r)


def _daily(start, end, f=lambda i: 100 + (i % 30)):
    out, d, i = [], start, 0
    while d <= end:
        if d.weekday() < 5:
            c = float(f(i))
            out.append(Bar(d, c, c * 1.01, c * 0.99, c))
            i += 1
        d += timedelta(days=1)
    return out


def test_frame_bars_confirmation():
    b = _daily(date(2024, 1, 1), date(2026, 11, 27))  # 11/27 금
    w, live = K.frame_bars(b, "W", date(2026, 11, 29))
    assert live is None and w[-1].day == date(2026, 11, 27)
    m, live = K.frame_bars(b, "M", date(2026, 11, 29))  # 11/30 월이 남음
    assert live is not None and live.day.month == 11 and m[-1].day.month == 10
    m, live = K.frame_bars(b, "M", date(2026, 12, 1))  # 달이 바뀌면 확정
    assert live is None and m[-1].day.month == 11
    y, live = K.frame_bars(b, "Y", date(2026, 11, 29))
    assert [x.day.year for x in y] == [2024, 2025] and live.day.year == 2026
    y, live = K.frame_bars(b, "Y", date(2027, 1, 4))  # 해가 바뀌면 2026도 확정
    assert live is None and y[-1].day.year == 2026


def test_scr_frames_and_text():
    b = _daily(date(2000, 1, 3), date(2026, 11, 27))
    r = K.scr_frames(b, date(2026, 11, 29))
    assert set(r) == {"D", "W", "M", "Y"}
    assert r["D"]["stoch"] is not None and "live" not in r["D"]
    assert r["Y"]["bars"] == 26 and r["Y"]["cci"] is not None
    assert r["M"]["live"]["date"] == "2026-11-27"
    short = K.scr_frames(b[-300:], date(2026, 11, 29))
    assert K.scr_text("Y", short["Y"]).startswith("연봉: 자료 부족")
    line = K.scr_short({"scr": r})
    assert line.startswith("SCR 일 ") and " / 연 " in line


def test_long_three_detected_on_frame():
    closes = [100 - i for i in range(60)] + [40 + 4 * i for i in range(10)]
    b = bars_from(closes)
    r = K._scr_one(b)
    assert r["up3"] is not None
