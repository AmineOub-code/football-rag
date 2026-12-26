// 40 questions written by a reader who had not seen the rules (data/eval/questions_libres.json), asked to the
// browser demo. Usage: node scripts/questions_libres.js [--detail] [folder of another version of the demo]
// "attendu": fragments that must all be in the answer ("a|b": either one); null: the system must refuse.
const fs = require("node:fs"), path = require("node:path");
const args = process.argv.slice(2), detail = args.includes("--detail");
const demo = path.resolve(args.find((a) => a !== "--detail") || path.join(__dirname, "../demo"));
globalThis.window = {};
require(path.join(demo, "football-rag-data.js"));
const { Engine, Smart, fold } = require(path.join(demo, "football-rag.js"));
const smart = new Smart(new Engine(globalThis.window.FRAG_DATA), globalThis.window.FRAG_DATA);
const questions = JSON.parse(fs.readFileSync(path.join(__dirname, "../data/eval/questions_libres.json"), "utf8"));
const n = { juste: 0, fausse: 0, "refus à tort": 0, "bon refus": 0, "hors corpus, répond à côté": 0 };
for (const { q, attendu } of questions) {
  const r = smart.ask(q), refused = r.status === "refused", answer = fold(r.answer);
  const ok = attendu && attendu.every((f) => f.split("|").some((v) => answer.includes(fold(v))));
  const verdict = !attendu ? (refused ? "bon refus" : "hors corpus, répond à côté")
    : refused ? "refus à tort" : ok ? "juste" : "fausse";
  n[verdict]++;
  if (detail) console.log(`${verdict} | ${q} | ${r.answer}`);
}
console.log(Object.entries(n).map(([k, v]) => `${k} : ${v}`).join(", "));
