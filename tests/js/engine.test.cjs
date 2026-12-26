// JS port vs Python pipeline: same passages, same ranking, same answers on the evaluation set.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

globalThis.window = {};
require(path.join(__dirname, "../../demo/football-rag-data.js"));
const { Engine, Smart, filtersOf, tokenize, fold, sentences } = require(path.join(__dirname, "../../demo/football-rag.js"));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, "../fixtures/python_reference.json"), "utf8"));
const engine = new Engine(globalThis.window.FRAG_DATA);
const smart = new Smart(engine, globalThis.window.FRAG_DATA);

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
    // with exactly tied passages, numpy may list them in another order: the answer then has the same sentences
    // in another order (the extractive answer breaks ties on the passage rank)
    const tiedOrder = r.top.length === jsTop.length && r.top.every((i) => jsTop.includes(i)) &&
      r.top.every((i, n) => Math.abs(scores[i] - scores[jsTop[n]]) < 1e-9);
    const sortedSentences = (t) => sentences(t).sort().join("|");
    const sameAnswer = res.status === r.status && (res.status !== "grounded" || res.answer === r.answer ||
      (tiedOrder && sortedSentences(res.answer) === sortedSentences(r.answer)));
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

test("phrase dictionary: the decoded passages are the Python passages", () => {
  // the Python reference stores passage indices; spot-check that decoding produced real text, no codes left
  assert.ok(engine.chunks.every((c) => !c.text.includes("§")));
  assert.ok(engine.chunks.some((c) => c.text.includes("Kylian Mbappé a marqué 8 buts en Coupe du monde 2022")));
});

test("analyzer: same rewrite, filters and comparison as Python on every question", () => {
  const diffs = [];
  for (const r of ref) {
    const a = smart.analyze(r.question);
    const js = { canonical: a.canonical, filters: filtersOf(a), comparison: a.comparison };
    try {
      assert.deepStrictEqual(js, r.analysis);
    } catch (e) {
      diffs.push({ q: r.question, py: r.analysis, js });
    }
  }
  console.log(`analyzer parity: ${ref.length - diffs.length}/${ref.length} questions`);
  assert.deepStrictEqual(diffs.slice(0, 3), []);
});

test("domain layer: same top passage, status and answer as Python on every question", () => {
  let top = 0, status = 0, answer = 0;
  const diffs = [];
  for (const r of ref) {
    const hits = smart.retrieve(r.question).map((h) => h.chunk.n);
    const res = smart.ask(r.question);
    const same = (hits[0] ?? null) === (r.smart_top[0] ?? null);
    let tie = false;
    if (!same && hits.length && r.smart_top.length) {
      const sc = engine.scores(smart.analyze(r.question).canonical);
      tie = Math.abs(sc[hits[0]] - sc[r.smart_top[0]]) < 1e-9;
    }
    top += same || tie;
    status += res.status === r.smart_status;
    const sameAnswer = res.status === r.smart_status && (res.status !== "grounded" || res.answer === r.smart_answer);
    answer += sameAnswer;
    if (!(same || tie) || !sameAnswer) diffs.push({ q: r.question, py: r.smart_answer, js: res.answer });
  }
  const n = ref.length;
  console.log(`domain layer parity on ${n} questions: top-1 ${(100 * top / n).toFixed(1)} %, ` +
    `status ${(100 * status / n).toFixed(1)} %, answer ${(100 * answer / n).toFixed(1)} %`);
  assert.deepStrictEqual(diffs.slice(0, 3), []);
});

test("paraphrases, comparisons and out-of-scope questions in the browser", () => {
  const slang = smart.ask("Combien de pions a planté Mbappé au Mondial ?");
  assert.strictEqual(slang.status, "grounded");
  assert.match(slang.answer, /Kylian Mbappé a marqué 8 buts/);
  const cmp = smart.ask("Qui a marqué le plus de buts entre Mbappé et Messi au Mondial ?");
  assert.match(cmp.answer, /Kylian Mbappé a marqué 8 buts/);
  assert.match(cmp.answer, /Lionel Messi a marqué 7 buts/);
  assert.ok(cmp.citations.every((c) => c.chunk.text.includes(c.quote)), "quotes are copied verbatim");
  const oos = smart.ask("Combien de buts Mbappé a-t-il marqués en Ligue 1 2023/2024 ?");
  assert.strictEqual(oos.status, "refused");
  assert.match(oos.answer, /2023\/2024/);
});

test("top scorer: every player tied for first place, or a refusal when the corpus has no such ranking", () => {
  const euro = smart.ask("Qui est le meilleur buteur de l'Euro 2024 ?");
  assert.strictEqual(euro.status, "grounded");
  assert.strictEqual(euro.citations.length, 6);
  assert.ok(euro.citations.every((c) => / : 3 buts /.test(c.quote) && c.chunk.text.includes(c.quote)));
  assert.match(smart.ask("Qui a marqué le plus de buts au Mondial ?").answer, /^1\. Kylian Mbappé \(France\) : 8 buts/);
  for (const q of ["Qui est le meilleur buteur ?", "Qui est le meilleur buteur de Ligue 1 2021/2022 ?",
    "Quelle équipe a marqué le plus de buts au Mondial ?"]) assert.strictEqual(smart.ask(q).status, "refused", q);
  assert.match(smart.ask("Contre qui la France a perdu en demi-finale de l'Euro ?").answer, /Espagne 2 - 1 France/);
});
