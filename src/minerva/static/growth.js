// "🌱 성장 후보" 탭. /api/growth (minerva.growth가 쓴 ~/.minerva/growth/latest.json)를 그린다.
// 관심 목록일 뿐 매수 추천이 아니다. 주문과 아무 연결이 없다.
(() => {
  const $ = (id) => document.getElementById(id);
  const UI = window.MinervaUI;
  const { esc } = UI;
  const cls = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");
  const pct = (v) => (v == null ? "-" : `<span class="${cls(v)}">${v > 0 ? "+" : ""}${UI.num(v * 100, 0)}%</span>`);
  const cap = (v) => (v == null ? "-" : v >= 10e9 ? `$${UI.num(v / 1e9, 0)}B` : `$${UI.num(v / 1e9, 1)}B`);
  const price = (v) => (v == null ? "-" : `$${UI.num(v, v >= 100 ? 0 : 2)}`);

  function table(b) {
    if (!b.rows || !b.rows.length) return `<p class="placeholder">조건에 맞는 종목이 없어요</p>`;
    const rows = b.rows.map((r, i) => `<tr>
      <td>${i + 1}</td>
      <td><b>${esc(r.symbol)}</b><br><span class="mini">${esc(r.name)}</span></td>
      <td class="mini">${esc(r.sector || "-")}</td>
      <td>${cap(r.cap)}</td>
      <td>${pct(r.growth)}<br><span class="mini">분기 ${pct(r.q_growth)}</span></td>
      <td>${r.profit === "흑자" ? `<span class="up">흑자</span>` : esc(r.profit || "-")}</td>
      <td>${pct(r.drawdown)}</td>
      <td>${price(r.price)}</td></tr>`).join("");
    return `<div class="scroll"><table class="acct"><thead><tr><th>#</th><th>종목</th><th>업종</th><th>시총</th>
      <th>매출 성장<br><span class="mini">연간</span></th><th>이익</th><th>52주 고점 대비</th><th>가격</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
  }

  // 읽는 법(원문 규칙, 미검증). 계산은 minerva.kr_align과 같은 조건이다.
  const KR_GUIDE = `<details class="mini"><summary>📘 읽는 법 · 언제 사나</summary>
    <p><b>배열</b>: 일봉 5·20·50·120일선을 짝 셋으로 본다. ① 5&gt;20 ② 20&gt;50 ③ 50&gt;120.
      셋 다 맞으면 <span class="up">정배</span>(단기부터 장기까지 상승 순서), 셋 다 반대면 <span class="down">역배</span>, 일부만 맞으면 혼합.
      「정배 쌍」 칸은 맞는 짝 수다.</p>
    <p><b>혼합은 빠진 짝에 따라 뜻이 다르다</b></p>
    <ul>
      <li><b>정배 직전</b>(①② 맞음, ③만 남음): 단기·중기는 올라섰고 50일선이 120일선 아래. 바닥에서 올라와 정배 전환이 가깝다. 괄호 % = 50일선이 120일선까지 남은 거리(작을수록 가깝다). 50일선이 120일선을 넘으면 정배 전환 알림.</li>
      <li><b>정배 중 단기 눌림</b>(③ 50&gt;120은 맞고 ①이나 ②가 빠짐): 장기 순서는 살아 있고, 조정으로 단기선(대개 20일선이 50일선 아래)이 잠깐 내려옴. 상승 추세 안의 쉬어가기.</li>
      <li><b>고개 드는 중</b>(③이 아직 아니고 짝 1개 이하): 아직 역배 쪽이지만 20·50일선이 5봉 전보다 오르고 가격이 120일선 위. 초기 반등이라 이르다(매수 알림 대상 아님).</li>
      <li><b>바닥 다지는 중 / 역배 진행 중</b>: 아직 내려가는 쪽. 기다린다.</li>
    </ul>
    <p><b>역배 이력</b>: 가장 최근 50일선&lt;120일선 구간(시작~끝, 개월), 그 안에 완전 역배였던 날 수, 그 구간 최저가에서 지금까지 오른 폭.</p>
    <p><b>🛒 눌림 매수각</b>(텔레그램 알림): 정배이거나 짝 2개 이상(정배 직전·단기 눌림)인 종목이 모두 만족할 때 —
      ⓐ 스토캐(5)가 20 아래로 눌렸다가 최근 3봉 안에 20 위로 올라옴, ⓑ 그날 종가가 20일선 위, ⓒ ⚠️ 표시 없음.
      크게 오른 날 따라 사지 말고, 며칠 쉬다 20일선 근처에서 버티고 다시 고개 들 때 분할로. 같은 돌파는 한 번만 알린다.
      <b>무효선은 20일선</b>: 종가가 20일선 아래로 빠지면 매수 이유가 사라진다. 20일선 값은 매일 바뀐다.</p>
    <p><b>⚠️ 볼밴 상단 과매수 이탈</b>: 최근 3봉 고가가 볼린저밴드(20일 평균 + 표준편차 2배) 상단에 닿았고, 스토캐(5)가 80 이상에서 80 아래로 꺾였다.
      스토캐(5)는 최근 5일 고저 범위에서 종가 위치(0~100)이고 80 이상은 고점 근처 마감(과매수)이다.
      과열 뒤 첫 꺾임이라 단기 조정이 올 수 있는 자리 → 지금 따라 사지 말라는 표시이고 매도 신호는 아니다(정배가 깨졌다는 뜻 아님).
      3봉 안의 일이라 오늘 스토캐는 다시 올라와 있을 수 있고, 강한 종목은 상단에 붙어 더 오르기도 한다.</p>
    <p><b>SCR 일·주·월·연</b>: 스토캐(5)·CCI(20)·RSI(14)를 일봉·주봉·월봉·연봉(일봉을 묶음)으로 계산. 숫자는 스토캐/CCI/RSI.
      방향 = CCI&gt;0·RSI&gt;50이면 상방, CCI&lt;0·RSI&lt;50이면 하방, 섞이면 혼조.
      <b>N단 돌파</b> = 최근 3봉 안에 스토캐 20 → CCI −100 → RSI 30을 차례로 위로 넘은 개수(스토캐부터 이어져야 셈, 3단이면 셋 다).
      <b>N단 이탈</b> = 같은 식으로 80·+100·70을 아래로 깬 개수(과열 꺾임).
      「3단 돌파 날짜」는 그 시간축에서 마지막으로 셋 다 돌파한 봉. 값은 확정 봉(주봉은 금요일 마감, 월·연봉은 그 달·해 마지막 거래일 마감) 기준이고,
      아직 안 끝난 이번 주·달·해는 「진행 중」으로 따로 보인다(바뀔 수 있음). 시간축이 길수록 늦지만 큰 흐름이다. 연봉은 상장이 짧으면 자료 부족이고, 오래된 종목은 상장 초기 야후 자료(합병·우회상장·액면 변경)가 이상해 값이 왜곡될 수 있다.
      일·주·월이 같은 방향이면 강한 추세. 3단 돌파 때 스토캐가 바로 80 이상이면 한 박자 쉬고 다시 돌파할 때가 타점(원문 규칙).</p>
    <p>장 마감 전에는 오늘 봉을 쓰지 않는다(평일 16:20 확인). 원문 규칙이고 승률을 검증하지 않았다. 매수 추천이 아니고 주문과 연결되지 않는다.</p>
  </details>`;

  const FR = [["D", "일"], ["W", "주"], ["M", "월"], ["Y", "연"]];
  const n0 = (v) => (v == null ? "-" : UI.num(v, 0));
  const wayTag = (w) => (w === "상방" ? `<span class="up">상방</span>` : w === "하방" ? `<span class="down">하방</span>` : esc(w || "-"));
  function scrCell(scr) {
    if (!scr) return "-";
    return FR.map(([f, lab]) => {
      const x = scr[f] || {};
      if (x.stoch == null) return `<div><b>${lab}</b> 자료 부족(${n0(x.bars)}봉)</div>`;
      const sig = [];
      if (x.long) sig.push(`<span class="up">${x.long}단 돌파</span>`);
      if (x.short) sig.push(`<span class="down">${x.short}단 이탈</span>`);
      const up3 = x.up3 ? `3단 돌파 ${esc(x.up3)}${x.up3_ago ? `(${x.up3_ago}봉 전)` : "(이번 봉)"}` : "3단 돌파 없음";
      const lv = x.live && x.live.stoch != null
        ? `<br><span class="mini">진행 중: ${wayTag(x.live.way)} ${n0(x.live.stoch)}/${n0(x.live.cci)}/${n0(x.live.rsi)}${x.live.long ? ` · ${x.live.long}단 돌파` : ""}${x.live.short ? ` · ${x.live.short}단 이탈` : ""}</span>`
        : "";
      return `<div><b>${lab}</b> ${wayTag(x.way)} ${n0(x.stoch)}/${n0(x.cci)}/${n0(x.rsi)}${sig.length ? " · " + sig.join(" ") : ""}<br><span class="mini">${up3}</span>${lv}</div>`;
    }).join("");
  }

  function krTable(k) {
    if (!k || k.status !== "ok") return "";
    const tag = (s) => (s === "정배" ? `<span class="up">정배</span>` : s === "역배" ? `<span class="down">역배</span>` : esc(s || "-"));
    const rows = (k.rows || []).map((r) => `<tr>
      <td><b>${esc(r.name)}</b><br><span class="mini">${esc(r.code)}</span></td>
      <td>${tag(r.state)}<br><span class="mini">${esc(r.stage || "")}</span></td>
      <td class="mini">${esc(r.history || r.last_reverse || "-")}</td>
      <td>${UI.num(r.pairs_up, 0)}/3<br><span class="mini">${(r.pairs || []).map((ok, i) => `${["5>20", "20>50", "50>120"][i]} ${ok ? "✓" : "✗"}`).join(" ")}</span><br><span class="mini">${[5, 20, 50, 120].map((n) => `${n}일 ${r.ma && r.ma[n] != null ? UI.num(r.ma[n], 0) : "-"}`).join(" · ")}</span><br><span class="mini">120일선 ${r.gap_close_120 == null ? "-" : `${r.gap_close_120 > 0 ? "+" : ""}${UI.num(r.gap_close_120, 1)}%`}</span></td>
      <td>${r.stoch == null ? "-" : UI.num(r.stoch, 0)}</td>
      <td class="mini" style="min-width:15em">${scrCell(r.scr)}</td>
      <td>${r.ma && r.ma["20"] != null ? `${UI.num(r.ma["20"], 0)}원` : "-"}</td>
      <td class="mini">${r.caution ? "⚠️ 볼밴 상단 과매수 이탈" : r.buy_zone ? "🛒 눌림 매수각(20일선 위·스토캐 돌파, 분할)" : "-"}</td>
      <td>${UI.num(r.close, 0)}원</td></tr>`).join("");
    const errs = (Array.isArray(k.errors) ? k.errors : []).map((e) => `${esc(e.name || e.code)}: ${esc(e.error)}`).join(" · ");
    return `<section class="card"><h2>🇰🇷 국장 역배→정배 감시 <span class="mini">일봉 5·20·50·120일선 · ${esc(k.generated_at || "")}</span></h2>
      <p class="mini">${esc(k.note || "")}</p>
      <div class="scroll"><table class="acct"><thead><tr><th>종목</th><th>배열·단계</th><th>역배 이력</th><th>정배 쌍<br><span class="mini">이평선 배열</span></th>
      <th>스토캐</th><th>SCR 일·주·월·연<br><span class="mini">스토캐/CCI/RSI</span></th><th>20일선<br><span class="mini">눌림 기준</span></th><th>참고</th><th>종가</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${KR_GUIDE}
      ${errs ? `<p class="mini">받기 실패: ${errs}</p>` : ""}</section>`;
  }

  function draw(d) {
    try {
      $("growth-kr").innerHTML = krTable(d.kr);
    } catch (e) {
      $("growth-kr").innerHTML = "";  // 국장 칸이 깨져도 미국 칸은 그린다
    }
    if (d.status !== "ok") {
      $("growth-status").textContent = d.message || "아직 목록이 없어요";
      return;
    }
    const stale = d.stale
      ? `<p class="chip warn">⚠️ 최신이 아니에요: ${esc(d.stale_reason || "갱신 실패")} (${esc(d.stale_at || d.generated_at)})</p>`
      : "";
    const warns = (d.warnings || []).map((w) => `<li>${esc(w)}</li>`).join("");
    $("growth-status").innerHTML = `${stale}<p class="mini">${esc(d.generated_at)} 갱신 · ${esc(d.method || "")}</p>
      ${warns ? `<ul class="mini">${warns}</ul>` : ""}`;
    $("growth-buckets").innerHTML = (d.buckets || []).map((b) => `<section class="card">
      <h2>${b.key === "x10" ? "🌳" : "🌱"} ${esc(b.label)} <span class="mini">시총 ${cap(b.lo)}~${cap(b.hi)} · 대상 ${UI.num(b.universe, 0)}종목 중 매출 성장 상위 ${(b.rows || []).length}</span></h2>
      ${table(b)}</section>`).join("");
  }

  function load() {
    fetch("/api/growth")
      .then((r) => r.json())
      .then(draw)
      .catch(() => { $("growth-status").textContent = "성장 후보를 불러오지 못했어요"; });
  }

  if ($("tab-growth")) {
    load();
    setInterval(load, 30 * 60 * 1000);
  }
})();
