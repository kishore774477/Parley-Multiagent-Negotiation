const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const COLORS = { buyer: "#5fd0a0", seller: "#e0a95f" };

async function api(path, body) {
  const opts = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function svgEl(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

const pct = (x) => (x === null || x === undefined ? "-" : (100 * x).toFixed(1) + "%");
const num = (x) => (x === null || x === undefined ? "-" : x);

const loaded = {};
document.querySelectorAll("nav button").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach((x) => x.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    $("tab-" + b.dataset.tab).classList.add("active");
    const t = b.dataset.tab;
    if (loaded[t]) return;
    loaded[t] = true;
    if (t === "tour") loadTournament();
    if (t === "tune") loadTune();
    if (t === "theory") loadTheory();
  });
});

// ------------------------------------------------------------------ negotiate
async function loadMeta() {
  const m = await api("/api/meta");
  for (const id of ["buyer", "seller"]) {
    $(id).innerHTML = m.agents.map((a) => `<option value="${a}">${a}${m.strategies[a] ? ` (e=${m.strategies[a]})` : ""}</option>`).join("");
    $(id).value = "linear";
  }
}

const OUTCOME_TEXT = {
  agreement: "Agreement", deadlock: "Deadlock detected", stalemate: "Stalemate (protocol guard)", deadline: "Deadline reached",
};

async function negotiate() {
  const body = {
    scenario: $("scenario").value, seed: Number($("seed").value) || 0,
    buyer: $("buyer").value, seller: $("seller").value,
    use_model: $("use-model").checked, detect_deadlock: $("detect").checked,
    max_rounds: Number($("max-rounds").value) || 60,
  };
  $("outcome-metrics").innerHTML = `<div class="status">Negotiating…</div>`;
  try {
    const r = await api("/api/negotiate", body);
    renderOutcome(r);
    renderSpace(r);
    renderTranscript(r);
  } catch (e) {
    $("outcome-metrics").innerHTML = `<div class="bad">${esc(e.message)}</div>`;
  }
}

function renderOutcome(r) {
  const res = r.result;
  const cls = res.outcome === "agreement" ? "accent" : (r.truth.zopa_size ? "danger" : "accent2");
  const correct = (res.outcome === "agreement") === (r.truth.zopa_size > 0);
  const terms = res.terms ? Object.entries(res.terms).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", ") : "";
  const mc = r.model_correlation;
  $("outcome-metrics").innerHTML = `
    <div class="metric"><div class="label">Outcome</div><div class="value ${cls}">${OUTCOME_TEXT[res.outcome]}</div></div>
    <div class="metric"><div class="label">Rounds</div><div class="value">${res.rounds}</div></div>
    <div class="metric"><div class="label">Did a deal exist?</div><div class="value">${r.truth.zopa_size ? "yes, " + r.truth.zopa_size + " of " + r.truth.n_outcomes : "no (0 of " + r.truth.n_outcomes + ")"}</div></div>
    <div class="metric"><div class="label">Right call?</div><div class="value ${correct ? "accent" : "danger"}">${correct ? "yes" : "no"}</div></div>
    ${res.outcome === "agreement" ? `<div class="metric"><div class="label">Utility buyer / seller</div><div class="value">${res.u_buyer} / ${res.u_seller}</div></div>` : ""}
    ${r.truth.nash ? `<div class="metric"><div class="label">Nash solution buyer / seller</div><div class="value">${r.truth.nash.u_buyer} / ${r.truth.nash.u_seller}</div></div>` : ""}
    <div class="metric"><div class="label">Opponent model vs truth (r)</div><div class="value">${mc.buyer_models_seller === null ? "-" : mc.buyer_models_seller.toFixed(2)} / ${mc.seller_models_buyer === null ? "-" : mc.seller_models_buyer.toFixed(2)}</div></div>`;
  $("transcript-line").textContent = res.outcome === "agreement" ? `Deal: ${terms}` : res.reason;
}

function renderSpace(r) {
  const svg = $("space");
  svg.innerHTML = "";
  const sx = (u) => 70 + u * 780, sy = (u) => 440 - u * 400;
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    svg.appendChild(svgEl("line", { x1: sx(0), x2: sx(1), y1: sy(v), y2: sy(v), stroke: "#253040" }));
    svg.appendChild(svgEl("text", { x: 36, y: sy(v) + 4, fill: "#8b98a5", "font-size": 11 }, v.toFixed(2)));
    svg.appendChild(svgEl("text", { x: sx(v) - 10, y: 462, fill: "#8b98a5", "font-size": 11 }, v.toFixed(2)));
  }
  svg.appendChild(svgEl("text", { x: 400, y: 478, fill: "#8b98a5", "font-size": 12 }, "utility to the buyer →"));
  svg.appendChild(svgEl("text", { x: 4, y: 24, fill: "#8b98a5", "font-size": 12 }, "↑ utility to the seller"));
  // reservation lines
  svg.appendChild(svgEl("line", { x1: sx(r.buyer.reservation), x2: sx(r.buyer.reservation), y1: sy(0), y2: sy(1), stroke: COLORS.buyer, "stroke-dasharray": "4 4", opacity: 0.6 }));
  svg.appendChild(svgEl("line", { x1: sx(0), x2: sx(1), y1: sy(r.seller.reservation), y2: sy(r.seller.reservation), stroke: COLORS.seller, "stroke-dasharray": "4 4", opacity: 0.6 }));
  for (const p of r.points) {
    svg.appendChild(svgEl("circle", { cx: sx(p.u_buyer), cy: sy(p.u_seller), r: p.pareto ? 4.5 : 2.5,
      fill: p.zopa ? "#3f8f6e" : "#3a4654", stroke: p.pareto ? "#e6edf3" : "none", "stroke-width": 1 }));
  }
  for (const side of ["buyer", "seller"]) {
    const offers = r.transcript.filter((t) => t.from === side && t.action === "offer");
    if (!offers.length) continue;
    svg.appendChild(svgEl("polyline", { points: offers.map((t) => `${sx(t.u_buyer)},${sy(t.u_seller)}`).join(" "),
      fill: "none", stroke: COLORS[side], "stroke-width": 1.5, opacity: 0.85 }));
    const last = offers[offers.length - 1];
    svg.appendChild(svgEl("circle", { cx: sx(last.u_buyer), cy: sy(last.u_seller), r: 5, fill: COLORS[side] }));
  }
  if (r.truth.nash) {
    svg.appendChild(svgEl("text", { x: sx(r.truth.nash.u_buyer) - 7, y: sy(r.truth.nash.u_seller) + 6, fill: "#f5d76e", "font-size": 18 }, "★"));
  }
  if (r.result.outcome === "agreement") {
    svg.appendChild(svgEl("circle", { cx: sx(r.result.u_buyer), cy: sy(r.result.u_seller), r: 10, fill: "none", stroke: "#f5d76e", "stroke-width": 2 }));
  }
  svg.appendChild(svgEl("text", { x: 700, y: 24, fill: COLORS.buyer, "font-size": 12 }, "buyer's offers"));
  svg.appendChild(svgEl("text", { x: 700, y: 40, fill: COLORS.seller, "font-size": 12 }, "seller's offers"));
  svg.appendChild(svgEl("text", { x: 700, y: 56, fill: "#f5d76e", "font-size": 12 }, "★ Nash · ◯ final deal"));
}

function renderTranscript(r) {
  const rows = r.transcript.map((t) => {
    const terms = t.terms ? Object.values(t.terms).join(" · ") : "";
    const act = t.action === "offer" ? "offers" : t.action === "accept" ? "<b class='ok'>accepts</b>" : "<b class='bad'>ends</b>";
    return `<tr><td>${t.round}</td><td style="color:${COLORS[t.from]}">${t.from}</td><td>${act}</td>
      <td class="mono">${esc(terms)}</td><td>${t.u_buyer ?? ""}</td><td>${t.u_seller ?? ""}</td><td class="legend">${esc(t.reason || "")}</td></tr>`;
  }).join("");
  const head = r.issues.map((i) => i.name.replace("_", " ")).join(" · ");
  $("transcript").innerHTML = `<table><tr><th>Round</th><th>From</th><th>Action</th><th>${esc(head)}</th><th>U buyer</th><th>U seller</th><th>Note</th></tr>${rows}</table>`;
}

$("run-btn").addEventListener("click", negotiate);
document.querySelectorAll(".preset").forEach((a) => a.addEventListener("click", (e) => {
  e.preventDefault();
  $("scenario").value = a.dataset.s; $("buyer").value = a.dataset.b; $("seller").value = a.dataset.l;
  $("detect").checked = a.dataset.d !== "0";
  negotiate();
}));

// ------------------------------------------------------------------ tournament
function summaryRows(label, s) {
  return `<tr><td>${label}</td><td>${pct(s.agreement_rate)}</td><td>${pct(s.false_deadlock_rate)}</td>
    <td>${pct(s.deadline_with_zopa_rate)}</td><td>${num(s.mean_rounds_to_agreement)}</td><td>${pct(s.pareto_optimal_rate)}</td>
    <td>${num(s.mean_nash_ratio)}</td><td>${s.no_zopa_agreements}</td><td>${pct(s.no_zopa_detected_early_rate)}</td>
    <td>${num(s.no_zopa_mean_rounds_to_detection)}</td><td>${num(s.mean_model_correlation)}</td></tr>`;
}

const SUMMARY_HEAD = `<tr><th></th><th>Deal reached (ZOPA exists)</th><th>False deadlock</th><th>Ran out of time with a deal available</th>
  <th>Rounds to deal</th><th>Pareto-optimal deals</th><th>Nash product / best</th><th>Deals with no ZOPA</th>
  <th>No-ZOPA runs ended early</th><th>Round ended</th><th>Opponent model r</th></tr>`;

async function loadTournament() {
  $("tour-overall").innerHTML = `<div class="status">Loading…</div>`;
  const t = await api("/api/tournament");
  const w = t.with_detector, wo = t.without_detector;
  $("tour-line").textContent = `${w.n_scenarios} deals (${w.scenarios_with_zopa} with a ZOPA) · ${w.max_rounds} rounds · 9 pairings × 2 = ${w.configs.length} configurations, ${w.overall.with_model.runs * 2} runs`;
  $("tour-overall").innerHTML = `<table>${SUMMARY_HEAD}
    ${summaryRows("Detector on, opponent model", w.overall.with_model)}
    ${summaryRows("Detector on, no model", w.overall.without_model)}
    ${summaryRows("Detector off, opponent model", wo.overall.with_model)}
    ${summaryRows("Detector off, no model", wo.overall.without_model)}</table>`;
  $("tour-configs").innerHTML = `<table><tr><th>Buyer</th><th>Seller</th><th>Model</th><th>Deal reached</th><th>False deadlock</th>
    <th>Rounds to deal</th><th>Pareto-optimal</th><th>Nash ratio</th><th>No-ZOPA ended early</th><th>Model r</th></tr>
    ${w.configs.map((c) => `<tr><td>${c.buyer}</td><td>${c.seller}</td><td>${c.model ? "yes" : "no"}</td>
      <td>${pct(c.agreement_rate)}</td><td>${pct(c.false_deadlock_rate)}</td><td>${num(c.mean_rounds_to_agreement)}</td>
      <td>${pct(c.pareto_optimal_rate)}</td><td>${num(c.mean_nash_ratio)}</td><td>${pct(c.no_zopa_detected_early_rate)}</td>
      <td>${num(c.mean_model_correlation)}</td></tr>`).join("")}</table>`;
}

// ------------------------------------------------------------------ tuning
async function loadTune() {
  const t = await api("/api/tune");
  $("tune-table").innerHTML = `<table><tr><th>min_t</th><th>stall</th><th>Deal reached</th><th>False deadlock</th><th>False stalemate</th>
    <th>No-ZOPA ended early</th><th>Round ended</th></tr>
    ${t.rows.map((r) => {
      const chosen = r.min_t === 0.85 && r.stall_turns === 80;
      return `<tr${chosen ? ' style="background:rgba(95,208,160,0.12)"' : ""}><td>${r.min_t}</td><td>${r.stall_turns === 10000 ? "off" : r.stall_turns}</td>
        <td>${pct(r.agreement_rate)}</td><td>${pct(r.false_deadlock_rate)}</td><td>${pct(r.false_stalemate_rate)}</td>
        <td>${pct(r.no_zopa_detected_early_rate)}</td><td>${num(r.no_zopa_mean_rounds_to_detection)}</td></tr>`;
    }).join("")}</table><div class="legend" style="margin-top:8px">Highlighted: the defaults. With opponent modelling, all 9 strategy pairings.</div>`;
}

// ------------------------------------------------------------------ theory
async function loadTheory() {
  const d1 = Number($("d1").value), d2 = Number($("d2").value);
  try {
    const r = await api(`/api/theory?d1=${d1}&d2=${d2}&max_horizon=40`);
    $("theory-line").textContent = `Limit: the first proposer keeps ${r.limit.toFixed(4)} of the pie. ` +
      `After ${r.table.length} offers the gap is ${r.table[r.table.length - 1].gap_to_limit}.`;
    const svg = $("theory-chart");
    svg.innerHTML = "";
    const n = r.table.length;
    const sx = (i) => 60 + (i / (n - 1)) * 800, sy = (v) => 250 - v * 220;
    for (const v of [0, 0.5, 1]) {
      svg.appendChild(svgEl("line", { x1: 60, x2: 860, y1: sy(v), y2: sy(v), stroke: "#253040" }));
      svg.appendChild(svgEl("text", { x: 24, y: sy(v) + 4, fill: "#8b98a5", "font-size": 11 }, v.toFixed(1)));
    }
    svg.appendChild(svgEl("line", { x1: 60, x2: 860, y1: sy(r.limit), y2: sy(r.limit), stroke: "#e0a95f", "stroke-dasharray": "5 4" }));
    svg.appendChild(svgEl("polyline", { points: r.table.map((row, i) => `${sx(i)},${sy(row.share)}`).join(" "), fill: "none", stroke: "#5fd0a0", "stroke-width": 2 }));
    r.table.forEach((row, i) => { if (i % 5 === 0 || i === n - 1) svg.appendChild(svgEl("text", { x: sx(i) - 4, y: 272, fill: "#8b98a5", "font-size": 11 }, row.horizon)); });
    svg.appendChild(svgEl("text", { x: 620, y: 20, fill: "#5fd0a0", "font-size": 12 }, "first proposer's share, by number of offers"));
    svg.appendChild(svgEl("text", { x: 620, y: 36, fill: "#e0a95f", "font-size": 12 }, "infinite-horizon limit"));
  } catch (e) {
    $("theory-line").textContent = e.message;
  }
}
$("theory-btn").addEventListener("click", loadTheory);

loadMeta().then(negotiate).catch((e) => { $("outcome-metrics").innerHTML = `<div class="bad">Failed to load: ${esc(e.message)}</div>`; });
