// stdin: one JSON per line {"t": text, "i": [positions]}.
// stdout, per line: {"r": [reading at each position or null], "w": [[word start, word length] at each position]}.
// Citation tones, no sandhi (as the app asks). Usage: node pinyin_pro_positions.js <folder with node_modules> [dictionary]
const path = require("path");
const readline = require("readline");
const load = (m) => require(require.resolve(m, { paths: [path.resolve(process.argv[2])] }));
const P = load("pinyin-pro");
if (process.argv[3]) {
  const d = load("@pinyin-pro/data/" + process.argv[3]);
  P.addDict(d.default || d);
}
const TONES = { "\u0304": 1, "\u0301": 2, "\u030c": 3, "\u0300": 4 };
function numbered(p) {
  let tone = 5, out = "";
  for (const c of p.normalize("NFD")) {
    if (TONES[c]) tone = TONES[c];
    else out += c;
  }
  return out.normalize("NFC").replace("ü", "v") + tone;
}
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
const out = [];
rl.on("line", (line) => {
  if (!line) return;
  const { t, i } = JSON.parse(line);
  const v = Array(t.length).fill(null), ws = Array(t.length).fill(null);
  let at = 0;
  for (const e of P.pinyin(t, { type: "all", toneSandhi: false, nonZh: "consecutive" })) {
    const k = t.indexOf(e.origin, at);
    if (k < 0) continue;
    if (e.isZh && e.origin.length === 1) v[k] = numbered(e.pinyin);
    at = k + e.origin.length;
  }
  at = 0;
  for (const piece of P.segment(t, { format: P.OutputFormat.ZhArray })) {
    const word = Array.isArray(piece) ? piece.join("") : piece; // ZhArray gives each word as a list of characters
    const k = t.indexOf(word, at);
    if (k < 0) continue;
    for (let j = 0; j < word.length; j++) ws[k + j] = [k, word.length];
    at = k + word.length;
  }
  out.push(JSON.stringify({ r: i.map((k) => v[k]), w: i.map((k) => ws[k] || [k, 1]) }));
  if (out.length >= 2000) process.stdout.write(out.splice(0).join("\n") + "\n");
});
rl.on("close", () => {
  if (out.length) process.stdout.write(out.join("\n") + "\n");
});
