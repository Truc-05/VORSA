const byId = (id) => document.getElementById(id);
const names = ["Careful", "Skeptic", "Big Picture"];
const roundLabels = ["Vòng độc lập", "Trao đổi lần 1", "Trao đổi lần 2"];
const state = { caseIndex: 0, round: 0, timer: null };
const currentDebate = () => debates[state.caseIndex];

function button(label, action) {
  const element = document.createElement("button");
  element.type = "button";
  element.textContent = label;
  element.addEventListener("click", action);
  return element;
}

const caseButtons = debates.map((debate, index) => button(debate.title, () => selectCase(index)));
byId("cases").append(...caseButtons);

const stepButtons = roundLabels.map((label, index) => {
  const step = button("Vòng " + index, () => {
    pause();
    showRound(index);
  });
  step.title = label;
  return step;
});
byId("steps").append(...stepButtons);

function selectCase(index) {
  pause();
  state.caseIndex = index;
  const debate = currentDebate();
  caseButtons.forEach((item, i) => item.setAttribute("aria-pressed", i === index));
  byId("question").textContent = debate.question;
  const choices = Object.entries(debate.choices).map(([key, value]) => {
    const choice = document.createElement("span");
    choice.textContent = key + ". " + value;
    return choice;
  });
  byId("choices").replaceChildren(...choices);
  byId("source").textContent = debate.id + " · " + debate.source;
  showRound(0);
}

function pause() {
  clearInterval(state.timer);
  state.timer = null;
  updateControls();
}

function updateControls() {
  const atEnd = state.round === roundLabels.length - 1;
  byId("play").textContent = state.timer !== null ? "Tạm dừng" : atEnd ? "Phát lại từ đầu" : "Phát lại";
  byId("back").disabled = state.round === 0;
  byId("forward").disabled = atEnd;
  stepButtons.forEach((step, index) => {
    if (index === state.round) step.setAttribute("aria-current", "step");
    else step.removeAttribute("aria-current");
  });
}

function move(offset) {
  pause();
  showRound(state.round + offset);
}

byId("back").addEventListener("click", () => move(-1));
byId("forward").addEventListener("click", () => move(1));
byId("play").addEventListener("click", () => {
  if (state.timer !== null) {
    pause();
    return;
  }
  if (state.round === roundLabels.length - 1) showRound(0);
  state.timer = setInterval(() => {
    showRound(state.round + 1);
    if (state.round === roundLabels.length - 1) pause();
  }, 1550);
  updateControls();
});

function openResponse(round, agent) {
  pause();
  const response = currentDebate().rounds[round][agent];
  byId("response-round").textContent = "Vòng " + round + " · " + roundLabels[round];
  byId("response-title").textContent = names[agent];
  byId("response-answer").textContent = "Đáp án gốc: " + response.answer;
  byId("response-reason").textContent = response.reasoning || "Phiên này không có lời giải đi kèm.";
  byId("response").showModal();
}

function showRound(round) {
  state.round = round;
  const debate = currentDebate();
  const table = byId("timeline");
  table.replaceChildren();
  const header = table.createTHead().insertRow();
  ["Tác tử", ...roundLabels.map((_, i) => "Vòng " + i)].forEach((label, index) => {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = label;
    if (index === round + 1) cell.className = "active";
    header.append(cell);
  });

  const body = table.createTBody();
  names.forEach((name, agent) => {
    const row = body.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = name;
    row.append(label);
    debate.rounds.forEach((replies, index) => {
      const cell = row.insertCell();
      if (index > round) {
        cell.textContent = "—";
        return;
      }
      const vote = replies[agent].vote;
      const changed = index > 0 && vote !== debate.rounds[index - 1][agent].vote;
      const reply = button(vote + (changed ? " ↺" : ""), () => openResponse(index, agent));
      reply.className = changed ? "vote changed" : "vote";
      reply.setAttribute("aria-label", name + ", vòng " + index + ", đáp án " + vote +
        (changed ? ", đã đổi đáp án" : "") + ". Mở lời giải.");
      cell.append(reply);
    });
  });

  byId("round-note").textContent = roundLabels[round] + " · Bấm vào đáp án để xem lời giải.";
  updateControls();
  showResults(debate, round);
}

function summarize(rounds) {
  const candidates = new Map();
  rounds.forEach((replies, round) => {
    replies.forEach(({ vote }) => {
      if (!candidates.has(vote)) {
        candidates.set(vote, { vote, initial: 0, total: 0, seen: new Set(), first: round, latest: 0 });
      }
      const item = candidates.get(vote);
      item.total++;
      item.seen.add(round);
      if (round === 0) item.initial++;
      if (round === rounds.length - 1) item.latest++;
    });
  });
  return [...candidates.values()];
}

function historyRanking(candidates) {
  const features = [(c) => c.initial, (c) => c.seen.size, (c) => c.total, (c) => -c.first];
  const scores = new Map(candidates.map((c) => [c.vote, 0]));
  for (const feature of features) {
    const values = candidates.map(feature);
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const scale = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length) || 1;
    candidates.forEach((c, i) => scores.set(c.vote, scores.get(c.vote) + (values[i] - mean) / scale));
  }
  return candidates.slice().sort((a, b) => scores.get(b.vote) - scores.get(a.vote) || b.total - a.total);
}

function showResults(debate, round) {
  const candidates = summarize(debate.rounds.slice(0, round + 1));
  const highest = Math.max(...candidates.map((c) => c.latest));
  const leaders = candidates.filter((c) => c.latest === highest);
  const leader = leaders.length === 1 ? leaders[0] : null;
  const finished = round === debate.rounds.length - 1;
  const rows = candidates.map((c) =>
    "<tr><th scope='row'>" + c.vote + "</th><td>" + c.initial + "</td><td>" + c.total +
    "</td><td>" + c.seen.size + "</td><td>" + c.first + "</td></tr>"
  ).join("");
  const independent = leader ? leader.initial + "/" + names.length : "—";
  let decision = "";
  if (finished) {
    const ranked = historyRanking(candidates);
    const history = ranked[0].vote;
    const label = (vote) => debate.choices[vote] ? vote + " · " + debate.choices[vote] : vote;
    const method = (title, vote) => {
      const style = vote === null ? "" : vote === debate.correct ? "good" : "bad";
      return '<div class="method"><span>' + title + '</span><span class="answer ' + style + '">' +
        (vote === null ? "Đồng hạng" : label(vote)) + "</span></div>";
    };
    const missing = candidates.some((c) => c.vote === debate.correct && c.latest === 0);
    decision = (missing ? '<p class="notice">Đáp án đúng từng xuất hiện nhưng đã biến mất ở vòng cuối.</p>' : "") +
      "<h3>Kết quả</h3><div class='methods'>" + method("Đa số cuối", leader?.vote ?? null) +
      method("Theo lịch sử hỗ trợ", history) + method("Đáp án chuẩn", debate.correct) + "</div>";
  }
  byId("results").innerHTML =
    '<div class="stats"><div class="stat"><strong>' + highest + "/" + names.length +
    '</strong>Ủng hộ cao nhất vòng ' + round + '</div><div class="stat"><strong>' + independent +
    "</strong>Ủng hộ đáp án dẫn đầu từ vòng 0</div></div>" + decision +
    "<h3>Hỗ trợ qua các vòng đã xem</h3><div class='timeline-wrap'><table><thead><tr><th>Đáp án</th>" +
    "<th>Vòng 0</th><th>Tổng lượt</th><th>Số vòng</th><th>Vòng đầu</th></tr></thead><tbody>" + rows +
    "</tbody></table></div>" +
    (finished ? '<p class="quiet">Cách chọn theo lịch sử dùng điểm minh họa từ bốn cột hỗ trợ.</p>' :
      '<p class="quiet">Kết quả so sánh xuất hiện ở vòng cuối.</p>');
}

selectCase(0);
