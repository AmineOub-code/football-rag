// JS port vs Python pipeline: same passages, same ranking, same answers on the evaluation set.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

globalThis.window = {};
require(path.join(__dirname, "../../demo/football-rag-data.js"));
const { Engine, tokenize, fold, sentences } = require(path.join(__dirname, "../../demo/football-rag.js"));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, "../fixtures/python_reference.json"), "utf8"));
const engine = new Engine(globalThis.window.FRAG_DATA);

function agreement() {
  let top1 = 0, top1Ties = 0, status = 0, answer = 0;
  const diffs = [];
  for (const r of ref) {
    const res = engine.ask(r.question);
    const jsTop = res.hits.map((h) => h.chunk.n);
    const sameTop1 = (jsTop[0] ?? null) === (r.top[0] ?? null);
    top1 += sameTop1;
    // numpy's argsort is not stable: when several passages have exactly the same BM25 score, Python may list
    // them in any order. A different top-1 with the same score is a tie, not a disagreement.
    const scores = engine.scores(r.question);
    const tie = !sameTop1 && r.top.length > 0 && Math.abs(scores[r.top[0]] - scores[jsTop[0]]) < 1e-9;
    top1Ties += sameTop1 || tie;
    status += res.status === r.status;
    const sameAnswer = res.status === r.status && (res.status !== "grounded" || res.answer === r.answer);
    answer += sameAnswer;
    if (!sameTop1 || !sameAnswer) diffs.push({ id: r.id, q: r.question, py: r.top.slice(0, 3), js: jsTop.slice(0, 3), pyAns: r.answer, jsAns: res.answer });
  }
  const n = ref.length;
  return { n, top1: top1 / n, top1Ties: top1Ties / n, status: status / n, answer: answer / n, diffs };
}

test("tokenizer folds accents, drops stopwords, stems lightly", () => {
  assert.strictEqual(fold("Kylian Mbappé"), "kylian mbappe");
  assert.deepStrictEqual(tokenize("Qui a marqué pour la France ?"), ["marque", "france"]);
  assert.deepStrictEqual(tokenize("Coupe du monde 2022"), ["coupe", "monde", "2022"]);
  assert.deepStrictEqual(sentences("Score final : 3 - 3. Arbitre : Szymon Marciniak.\nCourt."),
    ["Score final : 3 - 3.", "Arbitre : Szymon Marciniak."]);
});

test("same top-1 passage, status and answer as the Python pipeline", () => {
  const a = agreement();
  console.log(`JS/Python agreement on ${a.n} questions: top-1 ${(100 * a.top1).toFixed(1)} % ` +
    `(${(100 * a.top1Ties).toFixed(1)} % counting exact score ties), ` +
    `status ${(100 * a.status).toFixed(1)} %, answer ${(100 * a.answer).toFixed(1)} %`);
  assert.strictEqual(a.top1Ties, 1, "a top-1 passage differs with a different score");
  assert.strictEqual(a.answer, 1, "an answer differs");
  assert.strictEqual(a.status, 1, "a question is refused in one implementation and answered in the other");
});

test("out-of-scope question is refused, known fact is answered with its source", () => {
  const no = engine.ask("Quel est le salaire de Kylian Mbappé ?");
  assert.strictEqual(no.status, "refused");
  const yes = engine.ask("Qui a remporté la Coupe du monde 2022 ?");
  assert.strictEqual(yes.status, "grounded");
  assert.match(yes.answer, /Argentine/);
  assert.ok(yes.citations.every((c) => c.chunk.text.includes(c.quote)), "quotes are copied verbatim");
});
