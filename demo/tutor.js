const tutorInput = byId("chat-input");
const messages = byId("messages");
const numberFormat = new Intl.NumberFormat("vi-VN");
const number = (value) => numberFormat.format(value);
const money = (value) => number(value) + " đ";
const amountPattern = "(?:[0-9]{1,3}(?:[. ][0-9]{3})+|[0-9]+)";
const discountPattern = new RegExp(
  "(?:^|[\\s:])(" + amountPattern + ")(?:\\s*(đồng|vnđ|vnd|đ|nghìn|ngàn|k))?" +
  "\\s*[,;.]?\\s*(?:(?:được|đang|giảm giá)\\s+)?giảm(?:\\s+giá)?\\s+([0-9]{1,3}(?:[.,][0-9]{1,2})?)\\s*%",
  "u"
);
const sharePatterns = [
  /^chia(?:\s+đều)?\s+(\d+)\s+.*?\s+(?:cho|thành)\s+(\d+)(?=\s|[.,!?]|$)/u,
  /^(?:.*?\s)?có\s+(\d+)\s+.*?\s+chia(?:\s+đều)?\s+(?:cho|thành)\s+(\d+)(?=\s|[.,!?]|$)/u
];
const help = "Bạn muốn tính gì? Mình có thể tính giá sau giảm hoặc chia đều và tìm số dư.";
let exercise = null;

function appendMessage(who, text) {
  const message = document.createElement("div");
  message.className = "message " + who;
  const label = document.createElement("p");
  label.className = "message-label";
  label.textContent = who === "user" ? "Bạn" : "Trợ lý";
  const bubble = document.createElement("p");
  bubble.className = "bubble";
  bubble.textContent = text;
  message.append(label, bubble);
  messages.append(message);
  message.scrollIntoView({ block: "nearest" });
}

function wholeAmount(raw) {
  return Number(raw.replace(/[. ]/g, ""));
}

function discountExercise(match) {
  const unit = match[2];
  const multiplier = ["nghìn", "ngàn", "k"].includes(unit) ? 1000 : 1;
  const price = wholeAmount(match[1]) * multiplier;
  const percent = Number(match[3].replace(",", "."));
  if (price > 1_000_000_000 || percent > 100) {
    return "Nhập giá từ 0 đến 1 tỷ đồng và mức giảm từ 0% đến 100%.";
  }
  // Integer hundredths of a percent keep the calculation exact until rounding to đồng.
  const rate = Math.round(percent * 100);
  const finalNumerator = price * (10000 - rate);
  const total = Math.round(finalNumerator / 10000);
  const saved = price - total;
  const rounding = finalNumerator % 10000 ? " Giá sau giảm được làm tròn đến đồng gần nhất." : "";
  return {
    savings: "Bạn được giảm " + money(saved) + ". Giá cần trả là " + money(total) + "." + rounding,
    solution: "Bạn cần trả " + money(total) + ".\n" +
      "Giảm " + number(percent) + "% nghĩa là bạn trả " + number(100 - percent) + "% giá gốc. " +
      "Lấy " + money(price) + " × " + number(100 - percent) + "%." + rounding,
    check: "Cách khác: tính tiền được giảm trước, rồi trừ khỏi giá gốc. " +
      money(price) + " − " + money(saved) + " = " + money(total) + "." +
      (rounding ? " Tiền giảm ở đây là chênh lệch sau khi làm tròn giá cuối." : "")
  };
}

function shareExercise(match) {
  const items = Number(match[1]);
  const groups = Number(match[2]);
  if (items > 1_000_000_000 || groups < 1 || groups > 1_000_000_000) {
    return "Nhập số lượng tối đa 1 tỷ và số phần từ 1 đến 1 tỷ.";
  }
  const total = Math.floor(items / groups);
  const remainder = items % groups;
  const outcome = "Mỗi phần nhận " + number(total) + ", còn dư " + number(remainder) + ".";
  return {
    solution: outcome + "\nChia " + number(items) + " cho " + number(groups) + " và lấy phần nguyên.",
    check: "Kiểm tra bằng phép nhân: " + number(groups) + " × " + number(total) + " + " +
      number(remainder) + " = " + number(items) + ". Số dư " + number(remainder) +
      " nhỏ hơn số phần " + number(groups) + "."
  };
}

function answer(input) {
  const question = input.normalize("NFC").toLowerCase().trim().replace(/[.!?]+$/, "");
  if (/^(?:giải bằng cách khác|giải thích(?: thêm)?|vì sao|kiểm tra lại|tính thế nào)(?: vậy)?$/.test(question)) {
    return exercise?.check || "Bạn gửi câu hỏi trước nhé.";
  }
  const savingsQuestion = /(?:tiết kiệm|(?:được|bớt|giảm)\s+(?:bớt\s+)?bao nhiêu|giảm được bao nhiêu)/u.test(question);
  const discount = discountPattern.exec(question);
  const share = sharePatterns.map((pattern) => pattern.exec(question)).find(Boolean);
  if (!discount && !share) {
    if (savingsQuestion && !/\d/.test(question) && exercise?.savings) return exercise.savings;
    return help;
  }
  const next = discount ? discountExercise(discount) : shareExercise(share);
  if (typeof next === "string") return next;
  exercise = next;
  byId("chat-actions").hidden = false;
  return savingsQuestion && exercise.savings ? exercise.savings : exercise.solution;
}

function send(text) {
  appendMessage("user", text);
  appendMessage("assistant", answer(text));
}

byId("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = tutorInput.value.trim();
  if (!text) return;
  send(text);
  tutorInput.value = "";
  tutorInput.focus();
});

byId("another-way").addEventListener("click", () => send("Giải bằng cách khác"));
document.querySelectorAll("[data-example]").forEach((example) => {
  example.addEventListener("click", () => {
    tutorInput.value = example.querySelector("span").textContent.trim();
    tutorInput.focus();
  });
});

function resetChat() {
  exercise = null;
  tutorInput.value = "";
  messages.replaceChildren();
  byId("chat-actions").hidden = true;
  appendMessage("assistant", help);
}

byId("clear-chat").addEventListener("click", () => {
  resetChat();
  tutorInput.focus();
});

function showTutor(active) {
  if (active) pause();
  byId("tutor").hidden = !active;
  byId("replay").hidden = active;
  byId("tutor-view").setAttribute("aria-pressed", active);
  byId("replay-view").setAttribute("aria-pressed", !active);
}

byId("tutor-view").addEventListener("click", () => showTutor(true));
byId("replay-view").addEventListener("click", () => showTutor(false));
resetChat();
