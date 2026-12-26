/* Football RAG — in-browser demo.
 * JavaScript port of the offline pipeline of grounded-rag (https://github.com/AmineOub-code/grounded-rag):
 * same tokeniser (accent folding, stopwords, light stemming), same BM25 Okapi, same extractive answer
 * (sentences copied verbatim from the retrieved passages, refusal when the question is not covered).
 * Passages come from window.FRAG_DATA (football-rag-data.js), produced by the Python chunker.
 * On top of the engine, a port of football_rag/analyzer.py + smart.py: aliases (Mbappe, PSG, les Bleus, Mondial),
 * slang rewritten into the corpus vocabulary, metadata filters (competition, season, teams, players, date, stage),
 * comparisons decomposed into one sub-question per entity, out-of-scope detection. The rules come from the data
 * file (exported by Python), so both implementations apply exactly the same ones.
 * No network, no eval, no dependency: compatible with a strict Content-Security-Policy.
 */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------------------------------ text
  var STOPWORDS = new Set((
    "a au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me meme mes moi mon ne nos " +
    "notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l m n s t y " +
    "est sont etre ete fait faut peut doit cette cet celui celle comme plus ou si quel quelle quels quelles quand comment " +
    "the of and to in is are be for on with as by at or an it this that from which what when how does do can should was " +
    "combien comment pourquoi quoi faire veut dire signifie lequel laquelle partir avant apres tout seul " +
    "much many long whose who where why get there").split(/\s+/));
  var WORD = /[a-z0-9]+(?:[._-][a-z0-9]+)*/g;
  var SUFFIXES = ["ements", "ement", "ations", "ation", "ions", "ies", "es", "s", "x"];

  function fold(text) {
    return text.toLowerCase().normalize("NFKD").replace(/\p{M}/gu, "");
  }

  function stem(token) {
    for (var i = 0; i < SUFFIXES.length; i++) {
      var s = SUFFIXES[i];
      if (token.length > s.length + 3 && token.slice(-s.length) === s) return token.slice(0, -s.length);
    }
    return token;
  }

  function tokenize(text, doStem) {
    if (doStem === undefined) doStem = true;
    var out = [];
    var raws = fold(text).match(WORD) || [];
    for (var i = 0; i < raws.length; i++) {
      var raw = raws[i];
      var parts = raw.split(/[._-]/);
      if (parts.length > 1 && (/[0-9]/.test(raw) || raw.indexOf("_") >= 0 || raw.indexOf(".") >= 0)) out.push(raw);
      for (var j = 0; j < parts.length; j++) out.push(parts[j]);
    }
    var tokens = [];
    for (var k = 0; k < out.length; k++) {
      var t = out[k];
      if (t && !STOPWORDS.has(t) && t.length > 1) tokens.push(doStem && /^[a-z]+$/.test(t) ? stem(t) : t);
    }
    return tokens;
  }

  function stripChars(s, chars) {
    var a = 0, b = s.length;
    while (a < b && chars.indexOf(s[a]) >= 0) a++;
    while (b > a && chars.indexOf(s[b - 1]) >= 0) b--;
    return s.slice(a, b);
  }

  function sentences(text) {
    var parts = text.split(/(?<=[.!?])\s+|\n+/);
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var p = stripChars(parts[i], " -*|\t");
      if (p.length > 15) out.push(p);
    }
    return out;
  }

  // ------------------------------------------------------------------------------------------ BM25
  // Frequent phrases are shipped as "§" + 2-character code (see football_rag/export.py): expand them once.
  var CODE_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  function decoder(dict) {
    if (!dict || !dict.length) return function (s) { return s; };
    var n = CODE_CHARS.length;
    return function (s) {
      return s.replace(/§(..)/g, function (_, c) { return dict[CODE_CHARS.indexOf(c[0]) * n + CODE_CHARS.indexOf(c[1])]; });
    };
  }

  function metaOf(data, row) {
    if (!row) return {};
    return { type: row[0], competition: row[1] >= 0 ? data.comps[row[1]] : undefined, date: row[2] || undefined,
      stage: row[3] || undefined, teams: row[4].map(function (i) { return data.teams[i]; }),
      players: row[5].map(function (i) { return data.names[i]; }) };
  }

  function Engine(data) {
    var p = data.params;
    this.params = p;
    var dec = decoder(data.dict);
    var titles = data.titles.map(dec);
    var metas = (data.meta || []).map(function (row) { return metaOf(data, row); });
    this.chunks = data.chunks.map(function (c, n) {
      var title = titles[c[0]];
      var tail = dec(c[1]);
      var section = title + (tail ? " > " + tail : "");
      return { n: n, doc: data.docs[c[0]], section: section, text: section + "\n" + dec(c[2]), meta: metas[c[0]] || {} };
    });
    var t0 = now();
    var df = new Map();
    var tf = [], len = [];
    for (var i = 0; i < this.chunks.length; i++) {
      var toks = tokenize(this.chunks[i].text);
      var counts = new Map();
      for (var j = 0; j < toks.length; j++) counts.set(toks[j], (counts.get(toks[j]) || 0) + 1);
      tf.push(counts);
      len.push(toks.length);
      counts.forEach(function (_, term) { df.set(term, (df.get(term) || 0) + 1); });
    }
    var n = this.chunks.length;
    this.idf = new Map();
    var top = 0, self = this;
    df.forEach(function (d, term) {
      var v = Math.log(1 + (n - d + 0.5) / (d + 0.5));
      self.idf.set(term, v);
      if (v > top) top = v;
    });
    this.maxIdf = top;
    this.tf = tf;
    this.len = len;
    var sum = 0;
    for (var m = 0; m < len.length; m++) sum += len[m];
    this.avg = sum / n || 1;
    this.indexMs = now() - t0;
  }

  Engine.prototype.scores = function (query) {
    var p = this.params, out = new Float64Array(this.chunks.length);
    var terms = Array.from(new Set(tokenize(query)));
    for (var t = 0; t < terms.length; t++) {
      var idf = this.idf.get(terms[t]);
      if (idf === undefined) continue;
      for (var i = 0; i < out.length; i++) {
        var f = this.tf[i].get(terms[t]) || 0;
        if (!f) continue;
        var denom = f + p.k1 * (1 - p.b + p.b * this.len[i] / this.avg);
        out[i] += idf * f * (p.k1 + 1) / denom;
      }
    }
    return out;
  };

  Engine.prototype.search = function (query, k) {
    k = k || this.params.top_k;
    var s = this.scores(query), idx = [];
    for (var i = 0; i < s.length; i++) if (s[i] > 0) idx.push(i);
    idx.sort(function (a, b) { return s[b] - s[a] || a - b; });
    var chunks = this.chunks;
    return idx.slice(0, k).map(function (i) { return { chunk: chunks[i], score: s[i] }; });
  };

  // ------------------------------------------------------------------------------------------ answer
  // Mirrors grounded_rag.llm.ExtractiveLLM: a sentence is read with its section heading; question terms are
  // weighted by corpus IDF (a term unknown to the corpus gets the maximum weight, so the system abstains).
  Engine.prototype.answer = function (question, hits) {
    var p = this.params;
    var refusal = { status: "refused", answer: "", citations: [], scored: [] };
    if (!hits.length) return refusal;
    var q = Array.from(new Set(tokenize(question)));
    if (!q.length) return refusal;
    var w = new Map(), total = 0, self = this;
    q.forEach(function (t) {
      var v = self.idf.has(t) ? self.idf.get(t) : self.maxIdf;
      w.set(t, v);
      total += v;
    });
    var scored = [];
    hits.forEach(function (h, idx) {
      var text = h.chunk.text, cut = text.indexOf("\n");
      var head = cut < 0 ? text : text.slice(0, cut), body = cut < 0 ? "" : text.slice(cut + 1);
      var ctx = new Set(tokenize(head));
      sentences(body || head).forEach(function (s) {
        var toks = new Set(tokenize(s));
        ctx.forEach(function (t) { toks.add(t); });
        var cov = 0, matched = [];
        q.forEach(function (t) { if (toks.has(t)) { cov += w.get(t); matched.push(t); } });
        scored.push({ cov: cov / total, i: idx + 1, s: s, matched: matched });
      });
    });
    // Python: sort tuples (cov, -len(s), i, s) in reverse order
    scored.sort(function (a, b) {
      if (a.cov !== b.cov) return b.cov - a.cov;
      if (a.s.length !== b.s.length) return a.s.length - b.s.length;
      if (a.i !== b.i) return b.i - a.i;
      return a.s < b.s ? 1 : a.s > b.s ? -1 : 0;
    });
    refusal.scored = scored;
    if (!scored.length || scored[0].cov < p.min_coverage) return refusal;
    var best = scored.slice(0, p.max_sentences).filter(function (x) { return x.cov >= p.min_coverage; });
    return {
      status: "grounded",
      answer: best.map(function (x) { return x.s; }).join(" "),
      citations: best.map(function (x) { return { source: x.i, quote: x.s, chunk: hits[x.i - 1].chunk, cov: x.cov }; }),
      scored: scored,
    };
  };

  Engine.prototype.ask = function (question) {
    var t0 = now();
    var hits = this.search(question);
    var ans = this.answer(question, hits);
    ans.hits = hits;
    ans.ms = now() - t0;
    ans.terms = Array.from(new Set(tokenize(question)));
    return ans;
  };

  function now() {
    return typeof performance !== "undefined" ? performance.now() : Date.now();
  }

  // ------------------------------------------------------------------------------------------ analyzer
  // Port of football_rag/analyzer.py. Matching on accent-folded text, word boundaries, longest match first.
  var ALNUM = /[\p{L}\p{N}]/u;

  function foldChar(ch) { return fold(ch).replace(/’/g, "'"); }

  // folded text + for each folded unit, the [start, end) of the original character it comes from
  function foldWithMap(text) {
    var out = "", start = [], end = [], pos = 0;
    for (var ch of text) {
      var f = foldChar(ch);
      out += f;
      for (var k = 0; k < f.length; k++) { start.push(pos); end.push(pos + ch.length); }
      pos += ch.length;
    }
    return { folded: out, start: start, end: end };
  }

  function findAll(pattern, text) {
    var out = [], from = 0;
    for (;;) {
      var i = text.indexOf(pattern, from);
      if (i < 0) return out;
      var j = i + pattern.length;
      var before = i > 0 ? text[i - 1] : " ", after = j < text.length ? text[j] : " ";
      if (!(ALNUM.test(before) || ALNUM.test(after))) out.push([i, j]);
      from = i + 1;
    }
  }

  function pad2(n) { return (n < 10 ? "0" : "") + n; }

  function Analyzer(data) {
    var cfg = data.analyzer;
    this.cfg = cfg;
    this.rules = cfg.rules.map(function (r) {
      if (r.length === 2) {  // player rule: [pattern or "", name index]
        var name = data.names[r[1]];
        return { pattern: r[0] || foldChar(name).trim(), kind: "player", value: name };
      }
      return { pattern: r[0], kind: r[1], value: r[2] };
    });
    var rx = cfg.regex;
    this.re = { dateLong: new RegExp(rx.date_long, "g"), dateNum: new RegExp(rx.date_num, "g"),
      dateIso: new RegExp(rx.date_iso, "g"), season: new RegExp(rx.season, "g"), year: new RegExp(rx.year, "g") };
  }

  Analyzer.prototype.dateFr = function (iso) {
    var p = iso.split("-").map(function (x) { return parseInt(x, 10); });
    var mi = p[1] - 1;
    if (mi < 0) mi += 12;  // same as Python's negative index
    if (mi < 0 || mi >= 12 || isNaN(p[0]) || isNaN(p[2])) return null;
    return (p[2] === 1 ? "1er" : String(p[2])) + " " + this.cfg.months_fr[mi] + " " + p[0];
  };

  Analyzer.prototype.regexSpans = function (folded) {
    var spans = [], m, cfg = this.cfg, re = this.re;
    re.dateLong.lastIndex = 0;
    while ((m = re.dateLong.exec(folded))) {
      var d = m[1] === "1er" ? 1 : parseInt(m[1], 10);
      spans.push([m.index, m.index + m[0].length, "date", m[3] + "-" + pad2(cfg.months.indexOf(m[2]) + 1) + "-" + pad2(d)]);
    }
    re.dateNum.lastIndex = 0;
    while ((m = re.dateNum.exec(folded))) {
      var y = m[3].length === 4 ? m[3] : "20" + m[3];
      spans.push([m.index, m.index + m[0].length, "date", y + "-" + pad2(parseInt(m[2], 10)) + "-" + pad2(parseInt(m[1], 10))]);
    }
    re.dateIso.lastIndex = 0;
    while ((m = re.dateIso.exec(folded))) spans.push([m.index, m.index + m[0].length, "date", m[0]]);
    re.season.lastIndex = 0;
    while ((m = re.season.exec(folded))) {
      var a = parseInt(m[1], 10), b = parseInt(m[2], 10);
      if (b === a + 1) spans.push([m.index, m.index + m[0].length, "season", "20" + pad2(a) + "/20" + pad2(b)]);
    }
    re.year.lastIndex = 0;
    while ((m = re.year.exec(folded))) spans.push([m.index, m.index + m[0].length, "year", m[1]]);
    return spans;
  };

  function cmp(a, b) { return a < b ? -1 : a > b ? 1 : 0; }
  function pushUnique(list, v) { if (list.indexOf(v) < 0) list.push(v); }

  Analyzer.prototype.analyze = function (question) {
    var cfg = this.cfg, fm = foldWithMap(question), folded = fm.folded;
    var cands = [];
    this.rules.forEach(function (r, order) {
      findAll(r.pattern, folded).forEach(function (ij) { cands.push([ij[0], ij[1], order, r.kind, r.value]); });
    });
    this.regexSpans(folded).forEach(function (s) { cands.push([s[0], s[1], -1, s[2], s[3]]); });
    cands.sort(function (x, y) { return (y[1] - y[0]) - (x[1] - x[0]) || x[0] - y[0] || x[2] - y[2]; });
    var taken = [];
    cands.forEach(function (c) {
      if (taken.every(function (t) { return c[1] <= t[0] || c[0] >= t[1]; })) taken.push([c[0], c[1], c[3], c[4]]);
    });
    taken.sort(function (x, y) { return x[0] - y[0] || x[1] - y[1] || cmp(x[2], y[2]) || cmp(x[3], y[3]); });

    var a = { question: question, canonical: question, competitions: [], teams: [], players: [], date: null,
      stage: null, doc_type: null, out_of_scope: null, focus_team: null, ranking: null, comparison: null };
    var hasL1 = taken.some(function (t) { return t[2] === "comp" && t[3] === "Ligue 1"; });
    var years = taken.filter(function (t) { return t[2] === "year"; }).map(function (t) { return t[3]; });
    var seasons = taken.filter(function (t) { return t[2] === "season"; });
    var repl = [], self = this;
    taken.forEach(function (t) {
      var i = t[0], j = t[1], kind = t[2], value = t[3], r = null;
      if (kind === "player") { pushUnique(a.players, value); r = value; }
      else if (kind === "team") { pushUnique(a.teams, value); r = value; }
      else if (kind === "comp") {
        if (value === "Ligue 1") {
          if (!seasons.length) cfg.competitions.slice(0, 2).forEach(function (c) { pushUnique(a.competitions, c); });
          r = "Ligue 1";
        } else {
          var nxt = taken.filter(function (u) { return u[2] === "year" && u[0] >= j && u[0] - j <= 1; });
          if (nxt.length && value.indexOf(nxt[0][3]) < 0) a.out_of_scope = value.slice(0, value.lastIndexOf(" ")) + " " + nxt[0][3];
          pushUnique(a.competitions, value);
          r = value;
        }
      } else if (kind === "season") {
        var comp = cfg.seasons[value];
        if (!comp) a.out_of_scope = "saison " + value;
        else { pushUnique(a.competitions, comp); r = hasL1 ? value : "Ligue 1 " + value; }
      } else if (kind === "date") { a.date = value; r = self.dateFr(value); }
      else if (kind === "stage") { a.stage = value; r = value; }
      else if (kind === "syn") { r = value; }
      else if (kind === "oos") { a.out_of_scope = value; }
      if (r !== null) repl.push([fm.start[i], fm.end[j - 1], r]);
    });
    var covered = cfg.covered_years;
    var bad = years.filter(function (y) { return covered.indexOf(y) < 0; });
    if (bad.length) a.out_of_scope = a.out_of_scope || "année " + bad[0];
    if (a.date && covered.indexOf(a.date.slice(0, 4)) < 0) a.out_of_scope = a.out_of_scope || "date " + a.date;

    var out = "", last = 0;
    repl.forEach(function (x) { out += question.slice(last, x[0]) + x[2]; last = x[1]; });
    out += question.slice(last);
    a.canonical = out.replace(/\s+/g, " ").trim();

    var has = function (list) { return list.some(function (c) { return findAll(c, folded).length > 0; }); };
    if (a.teams.length >= 2 && cfg.scorer_cues.some(function (c) { return folded.indexOf(c) >= 0; })) {
      for (var n = 0; n < taken.length; n++) {
        var t = taken[n], before = folded.slice(0, t[0]);
        if (t[2] === "team" && cfg.focus_before.some(function (f) { return before.slice(-f.length) === f; })) {
          a.focus_team = t[3];
          break;
        }
      }
    }
    var cue = has(cfg.comparison_cues);
    var matchQ = Boolean(a.date || a.stage) || has(cfg.match_cues);
    var metric = "buts";
    for (var q = 0; q < cfg.metrics.length; q++) if (folded.indexOf(cfg.metrics[q][0]) >= 0) { metric = cfg.metrics[q][1]; break; }
    if (cue && a.players.length >= 2) a.comparison = { kind: "player", entities: a.players.slice(), metric: metric };
    else if (cue && a.teams.length >= 2 && !matchQ && a.competitions.length) {
      a.comparison = { kind: "team", entities: a.teams.slice(), metric: metric };
    }
    var canon = fold(a.canonical).replace(/’/g, "'");
    var said = function (list) { return list.some(function (c) { return findAll(c, folded).length > 0 || findAll(c, canon).length > 0; }); };
    if (!a.comparison && a.players.length < 2 && a.teams.length < 2 && !a.out_of_scope) {
      if (findAll("match le plus prolifique", canon).length) { /* stated in the corpus for each competition */ }
      else if (said(cfg.ranking.scorers)) {
        if (a.date || a.stage || said(cfg.ranking.limits)) a.out_of_scope = "ce classement n'est pas dans le corpus";
        else if (a.competitions.length !== 1) a.out_of_scope = "précisez une compétition et une saison pour un classement des buteurs";
        else if (a.competitions[0].indexOf("Ligue 1") === 0 && a.teams[0] !== "Paris Saint-Germain") {
          a.out_of_scope = "classement des buteurs de Ligue 1, seuls les matchs du PSG sont couverts";
        } else a.ranking = "buteurs";
      } else if (said(cfg.ranking.others)) a.out_of_scope = "ce classement n'est pas dans le corpus";
    }
    if (a.teams.length === 1 && a.stage && a.stage !== "Phase de groupes" && !a.players.length && !a.out_of_scope &&
        said(cfg.opponent_cues)) {
      a.canonical = "Score final " + a.teams[0] + (a.competitions.length === 1 ? " en " + a.competitions[0] : "") + " " + a.stage;
    }
    if (a.date || a.stage || (a.teams.length >= 2 && !a.comparison)) a.doc_type = "match";
    else if (a.ranking) a.doc_type = a.teams.length ? "team" : "competition";
    else if (a.players.length && !a.comparison && !matchQ) a.doc_type = "player";
    else if (a.teams.length === 1 && !a.players.length && !matchQ) a.doc_type = "team";
    return a;
  };

  // same keys and order as Analysis.filters() in Python: only the non-empty ones
  function filtersOf(a) {
    var f = {};
    ["competitions", "teams", "players", "date", "stage", "doc_type", "out_of_scope", "focus_team", "ranking"].forEach(function (k) {
      var v = a[k];
      if (v && (!Array.isArray(v) || v.length)) f[k] = v;
    });
    return f;
  }

  // ------------------------------------------------------------------------------------------ domain layer
  // Port of football_rag/smart.py: BM25 on the rewrite, hard metadata filters, preferred document type,
  // comparisons decomposed, the other team's goals removed for "who scored FOR team X" questions.
  function compatible(meta, a) {
    if (!meta || !meta.type) return true;
    var t = meta.type;
    if (a.competitions.length && a.competitions.indexOf(meta.competition) < 0) return false;
    if (a.date && (t !== "match" || meta.date !== a.date)) return false;
    if (a.stage && t === "match" && meta.stage !== a.stage) return false;
    var teams = meta.teams || [];
    if (a.teams.length && !a.comparison) {
      if (t === "match" && !a.teams.slice(0, 2).every(function (x) { return teams.indexOf(x) >= 0; })) return false;
      if ((t === "team" || t === "player") && !teams.some(function (x) { return a.teams.indexOf(x) >= 0; })) return false;
    }
    if (a.players.length) {
      var names = meta.players || [];
      var any = names.some(function (x) { return a.players.indexOf(x) >= 0; });
      if ((t === "player" || t === "match") && !any) return false;
    }
    return true;
  }

  function isRanking(chunk, a) {
    return chunk.meta.type === a.doc_type && chunk.section.split(" > ").pop().indexOf("Meilleurs buteurs") === 0;
  }

  // "who is first": every player tied for first place; a team list is a single line, quoted whole
  function leaders(text) {
    var lines = text.split("\n").slice(1).filter(function (l) { return l.trim(); });
    var goals = lines.map(function (l) { var m = / : ([0-9]+) buts? /.exec(l); return m && m[1]; });
    if (!lines.length || goals.some(function (g) { return !g; })) return lines.slice(0, 1);
    return lines.filter(function (l, i) { return goals[i] === goals[0]; });
  }

  function hard(a) { return Boolean(a.date || a.competitions.length || a.teams.length >= 2 || a.players.length); }

  function Smart(engine, data) {
    this.engine = engine;
    this.analyzer = new Analyzer(data);
    this.subq = data.analyzer.subquestions;
  }

  Smart.prototype.analyze = function (q) { return this.analyzer.analyze(q); };

  Smart.prototype.rank = function (a, k) {
    var scores = this.engine.scores(a.canonical), chunks = this.engine.chunks, ranked = [];
    for (var i = 0; i < chunks.length; i++) {
      var s = scores[i];
      if (s <= 0 || !compatible(chunks[i].meta, a)) continue;
      if (a.ranking && !isRanking(chunks[i], a)) continue;
      ranked.push([a.doc_type && chunks[i].meta.type === a.doc_type ? 0 : 1, -s, i]);
    }
    if (!ranked.length && !hard(a)) {
      for (var j = 0; j < chunks.length; j++) if (scores[j] > 0) ranked.push([1, -scores[j], j]);
    }
    ranked.sort(function (x, y) { return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; });
    return ranked.slice(0, k).map(function (r) { return { chunk: chunks[r[2]], score: -r[1] }; });
  };

  Smart.prototype.focus = function (hits, a) {
    if (!a.focus_team) return hits;
    var others = a.teams.filter(function (t) { return t !== a.focus_team; }).map(function (t) { return fold("pour " + t); });
    return hits.map(function (h) {
      var cut = h.chunk.text.indexOf("\n"), head = h.chunk.text.slice(0, cut), lines = h.chunk.text.slice(cut + 1).split("\n");
      var kept = lines.filter(function (ln) { var f = fold(ln); return !others.some(function (o) { return f.indexOf(o) >= 0; }); });
      if (kept.length === lines.length) return h;
      var chunk = Object.assign({}, h.chunk, { text: head + "\n" + kept.join("\n") });
      return { chunk: chunk, score: h.score };
    });
  };

  Smart.prototype.subquestions = function (a) {
    var kind = a.comparison.kind, tpl = this.subq[kind + "|" + a.comparison.metric] || this.subq[kind + "|buts"];
    var comp = a.competitions.length === 1 ? " en " + a.competitions[0] : "";
    return a.comparison.entities.map(function (e) { return tpl.replace("{e}", e).replace("{c}", comp); });
  };

  Smart.prototype.retrieve = function (q, k) {
    var a = this.analyze(q), self = this;
    if (a.out_of_scope) return [];
    if (a.comparison) {
      var hits = [];
      this.subquestions(a).forEach(function (sub) { hits = hits.concat(self.rank(self.analyze(sub), 1)); });
      return hits;
    }
    return this.rank(a, k || this.engine.params.top_k);
  };

  Smart.prototype.ask = function (q) {
    var t0 = now(), a = this.analyze(q), self = this, res;
    if (a.out_of_scope) {
      res = { status: "refused", answer: "Hors du corpus : " + a.out_of_scope + ".", citations: [], scored: [], hits: [] };
    } else if (a.comparison) {
      var parts = this.subquestions(a).map(function (sub) { return self.ask(sub); });
      var ok = parts.every(function (p) { return p.status === "grounded"; });
      var hits = [], cites = [];
      parts.forEach(function (p) {
        p.citations.forEach(function (c) { cites.push(Object.assign({}, c, { source: hits.length + c.source })); });
        hits = hits.concat(p.hits);
      });
      res = ok ? { status: "grounded", answer: parts.map(function (p) { return p.answer; }).join(" "), citations: cites,
        scored: [], hits: hits, parts: parts }
        : { status: "refused", answer: "Une des comparaisons n'est pas couverte par le corpus.", citations: [], scored: [],
          hits: hits, parts: parts };
    } else if (a.ranking) {
      var top = this.rank(a, 1), quotes = top.length ? leaders(top[0].chunk.text) : [];
      res = { status: quotes.length ? "grounded" : "refused", answer: quotes.join(" "), scored: [], hits: top,
        citations: quotes.map(function (s) { return { source: 1, quote: s, chunk: top[0].chunk }; }) };
    } else {
      var h = this.focus(this.rank(a, this.engine.params.top_k), a);
      res = this.engine.answer(a.canonical, h);
      res.hits = h;
    }
    res.analysis = a;
    res.terms = Array.from(new Set(tokenize(a.canonical)));
    res.ms = now() - t0;
    return res;
  };

  // Passages to hand to an LLM: same analysis, filters and ranking as the offline answer.
  // Out-of-scope questions return no passage (the LLM is not called); comparisons get the best passages of each
  // sub-question; otherwise the focused top-k.
  Smart.prototype.passages = function (q, k) {
    var a = this.analyze(q), self = this, hits = [];
    k = k || this.engine.params.top_k;
    if (a.out_of_scope) return { analysis: a, hits: [] };
    if (a.comparison) {
      var subs = this.subquestions(a), per = Math.max(1, Math.floor(k / subs.length));
      subs.forEach(function (sub) {
        var sa = self.analyze(sub);
        hits = hits.concat(self.focus(self.rank(sa, per), sa));
      });
    } else {
      hits = this.focus(this.rank(a, k), a);
    }
    return { analysis: a, hits: hits };
  };

  var api = { fold: fold, tokenize: tokenize, sentences: sentences, stem: stem, Engine: Engine, Analyzer: Analyzer,
    Smart: Smart, filtersOf: filtersOf, decoder: decoder };

  // ------------------------------------------------------------------------------------------ UI
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  // Text with the words that match the question highlighted (built with DOM nodes, never innerHTML).
  function highlighted(text, terms) {
    var frag = document.createDocumentFragment(), set = new Set(terms), last = 0;
    var re = /[\p{L}\p{N}]+(?:[._'-][\p{L}\p{N}]+)*/gu, m;
    while ((m = re.exec(text))) {
      var toks = tokenize(m[0]);
      if (toks.some(function (t) { return set.has(t); })) {
        frag.appendChild(document.createTextNode(text.slice(last, m.index)));
        frag.appendChild(el("mark", null, m[0]));
        last = m.index + m[0].length;
      }
    }
    frag.appendChild(document.createTextNode(text.slice(last)));
    return frag;
  }

  function fmt(x, d) { return x.toFixed(d).replace(".", ","); }

  var FILTER_LABELS = { competitions: "compétition", teams: "équipes", players: "joueurs", date: "date", stage: "phase",
    doc_type: "type de document", focus_team: "équipe ciblée", ranking: "classement" };
  var DOC_TYPES = { match: "match", player: "joueur", team: "équipe", competition: "compétition" };

  function mount(app, data) {
    var engine = new Engine(data);
    var smart = data.analyzer ? new Smart(engine, data) : null;
    var form = app.querySelector("#frag-form"), input = app.querySelector("#frag-q");
    var samples = app.querySelector("#frag-samples"), out = app.querySelector("#frag-out");
    var stats = app.querySelector("#frag-stats");
    stats.textContent = engine.chunks.length + " passages de " + data.docs.length + " documents indexés en " +
      Math.max(1, Math.round(engine.indexMs)) + " ms dans votre navigateur" +
      (smart ? ", " + smart.analyzer.rules.length + " règles d'analyse (alias, argot, phases, hors corpus)." : ".");
    // toggle: football analyzer on (default) or the bare engine, to compare both on the same question
    var toggle = null;
    if (smart) {
      var lab = el("label", "lbl frag-toggle");
      toggle = el("input");
      toggle.type = "checkbox";
      toggle.checked = true;
      toggle.id = "frag-smart";
      lab.appendChild(toggle);
      lab.appendChild(document.createTextNode(" Analyseur football (alias, argot, filtres, comparaisons). Décochez pour voir le moteur seul."));
      form.parentNode.insertBefore(lab, form.nextSibling);
      toggle.addEventListener("change", function () { if (input.value.trim()) run(input.value.trim()); });
    }

    // ---- optional IA mode (LLM behind a same-origin endpoint, e.g. the portfolio's /api/rag).
    // Enabled only when the container declares data-llm-endpoint; the standalone demo stays 100 % offline.
    var endpoint = app.getAttribute("data-llm-endpoint");
    var llmName = "LLM"; // nom du fournisseur renvoyé par le serveur (Groq, Mistral…)
    var mode = "offline", llmOk = false, history = [], busy = false;
    var btnLlm = null, btnOff = null, notice = null, live = app.querySelector(".bench-head .live");
    var desc = app.querySelector("#frag-modedesc"), submit = form.querySelector("button[type=submit]");
    var DESC = {
      llm: function () { return "Mode IA : l'analyseur football et la recherche BM25 retrouvent les passages, un LLM (" + llmName + ") rédige la réponse à partir d'eux seuls, puis le serveur vérifie chaque citation (extrait copié mot pour mot) et chaque nombre. Sinon, le système s'abstient."; },
      offline: "Mode hors ligne : tout tourne dans votre navigateur, analyseur football, recherche BM25 et réponse extractive, sans LLM. Chaque phrase de la réponse est copiée d'un passage du corpus ; si la question n'est pas couverte, le système refuse.",
    };
    function setMode(m) {
      mode = m;
      if (btnLlm) {
        btnLlm.setAttribute("aria-pressed", String(m === "llm"));
        btnOff.setAttribute("aria-pressed", String(m === "offline"));
      }
      if (live && endpoint) live.textContent = m === "llm" ? "IA " + llmName + " · citations vérifiées" : "tout dans le navigateur";
      if (desc && endpoint) desc.textContent = typeof DESC[m] === "function" ? DESC[m]() : DESC[m];
    }
    function setLlmAvailable(ok, why) {
      llmOk = ok;
      if (!btnLlm) return;
      btnLlm.disabled = !ok;
      btnLlm.title = ok ? "" : "Mode IA indisponible" + (why ? " (" + why + ")" : "");
    }
    function showNotice(text) { if (notice) { notice.textContent = text; notice.hidden = !text; } }
    if (endpoint && typeof fetch === "function") {
      var controls = form.parentNode, modeBar = el("div", "frag-mode");
      notice = el("p", "frag-notice");
      modeBar.setAttribute("role", "group");
      modeBar.setAttribute("aria-label", "Mode de réponse");
      btnLlm = el("button", null, "IA (LLM)");
      btnOff = el("button", null, "Hors ligne (BM25 extractif)");
      [btnLlm, btnOff].forEach(function (b) { b.type = "button"; modeBar.appendChild(b); });
      notice.hidden = true;
      notice.setAttribute("role", "status");
      controls.insertBefore(notice, form);
      controls.insertBefore(modeBar, notice);
      btnLlm.addEventListener("click", function () { if (llmOk) { setMode("llm"); showNotice(""); } });
      btnOff.addEventListener("click", function () { setMode("offline"); showNotice(""); });
      setLlmAvailable(false, "vérification en cours");
      setMode("offline");
      fetch(endpoint, { method: "GET", headers: { Accept: "application/json" }, credentials: "same-origin" })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (j) {
          if (j && j.ok) {
            if (j.name) { llmName = String(j.name); btnLlm.textContent = "IA (" + llmName + ")"; }
            setLlmAvailable(true); setMode("llm");
          } else setLlmAvailable(false, "non configuré");
        })
        .catch(function () { setLlmAvailable(false, "pas de serveur"); });
    }
    (data.suggestions || []).forEach(function (q) {
      var b = el("button", null, q);
      b.type = "button";
      b.addEventListener("click", function () { input.value = q; run(q); });
      samples.appendChild(b);
    });
    form.addEventListener("submit", function (ev) { ev.preventDefault(); if (input.value.trim()) run(input.value.trim()); });

    function showSource(box, cit, terms, buttons, btn) {
      buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b === btn)); });
      box.replaceChildren();
      var c = cit.chunk, cut = c.text.indexOf("\n");
      box.appendChild(el("div", "frag-src-head mono", c.doc + " · " + c.section));
      var body = el("p", "frag-src-body");
      body.appendChild(highlighted(cut < 0 ? c.text : c.text.slice(cut + 1), terms));
      box.appendChild(body);
      box.hidden = false;
    }

    function analysisBox(a) {
      var box = el("div", "frag-analysis");
      var line = el("p", "frag-small");
      line.appendChild(el("span", "muted", "Question comprise comme : "));
      line.appendChild(el("span", "mono", a.canonical));
      box.appendChild(line);
      var f = filtersOf(a), chips = el("div", "chips");
      Object.keys(f).forEach(function (k) {
        if (k === "out_of_scope") return;
        var v = f[k];
        if (k === "doc_type") v = DOC_TYPES[v] || v;
        chips.appendChild(el("span", "chip", (FILTER_LABELS[k] || k) + " : " + (Array.isArray(v) ? v.join(", ") : v)));
      });
      if (a.comparison) chips.appendChild(el("span", "chip", "comparaison : une sous-question par " +
        (a.comparison.kind === "player" ? "joueur" : "équipe")));
      if (chips.childNodes.length) box.appendChild(chips);
      return box;
    }


    var REASONS = {
      no_key: "clé API du LLM non configurée", origin: "origine refusée", rate_limit: "trop de questions en une minute",
      ip_daily_limit: "quota quotidien atteint pour vous", daily_limit: "quota quotidien du site atteint",
      timeout: "le LLM n'a pas répondu à temps", llm_rate_limit: "le LLM est saturé", llm_error: "erreur du LLM",
      network: "serveur injoignable",
    };

    function run(q) {
      if (busy) return;
      if (endpoint && mode === "llm" && llmOk && (!toggle || toggle.checked)) runLlm(q);
      else runOffline(q);
    }

    function fallback(q, reason) {
      if (reason === "no_key" || reason === "origin" || reason === "daily_limit") { setLlmAvailable(false, REASONS[reason]); setMode("offline"); }
      showNotice("Mode IA indisponible (" + (REASONS[reason] || reason || "erreur") + ") : réponse en mode hors ligne.");
      runOffline(q);
    }

    function runLlm(q) {
      busy = true;
      submit.disabled = true;
      showNotice("");
      out.replaceChildren();
      var head = el("div", "frag-head");
      head.appendChild(el("span", "pill info", "IA en cours"));
      out.appendChild(head);
      out.appendChild(el("p", "frag-placeholder", "Analyse de la question, recherche des passages, puis rédaction et vérification de la réponse par " + llmName + "…"));
      var done = function () { busy = false; submit.disabled = false; };
      fetch(endpoint, {
        method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ question: q, history: history }),
      })
        .then(function (r) { return r.json().catch(function () { return { fallback: true, reason: "llm_error" }; }); })
        .then(function (j) {
          done();
          if (!j || j.fallback || j.mode !== "llm") return fallback(q, j && (j.reason || j.error));
          renderLlm(q, j);
        })
        .catch(function () { done(); fallback(q, "network"); });
    }

    function quoteMarked(text, quote, terms) {
      var i = quote ? text.toLowerCase().indexOf(quote.toLowerCase()) : -1;
      if (i < 0) return highlighted(text, terms);
      var frag = document.createDocumentFragment();
      frag.appendChild(document.createTextNode(text.slice(0, i)));
      frag.appendChild(el("mark", null, text.slice(i, i + quote.length)));
      frag.appendChild(document.createTextNode(text.slice(i + quote.length)));
      return frag;
    }

    function renderLlm(q, r) {
      var a = r.analysis || null;
      var terms = Array.from(new Set(tokenize(a ? a.canonical : q)));
      var byId = {};
      r.passages.forEach(function (p) { byId[p.id] = p; });
      out.replaceChildren();
      var head = el("div", "frag-head");
      var label = r.status === "grounded" ? ["ok", "réponse IA vérifiée"] : r.status === "abstained" ? ["bad", "abstention"] : ["warn", "refus"];
      head.appendChild(el("span", "pill " + label[0], label[1]));
      head.appendChild(el("span", "mono muted frag-ms", "analyseur + " + llmName + " · " + fmt((r.trace.totalMs || 0) / 1000, 1) + " s"));
      out.appendChild(head);
      if (a) out.appendChild(analysisBox(a));
      if (r.status === "grounded") {
        out.appendChild(el("p", "frag-answer", r.answer));
        var v = r.verification || {};
        out.appendChild(el("p", "frag-verif ok mono", "Citations vérifiées : " + v.checkedQuotes + "/" + r.citations.length +
          (v.checkedNumbers && v.checkedNumbers.length ? " · chiffres vérifiés : " + v.checkedNumbers.join(", ").replace(/\./g, ",") : "")));
        var cites = el("div", "chips frag-cites"), box = el("div", "frag-src"), buttons = [];
        box.hidden = true;
        var show = function (c, btn) {
          buttons.forEach(function (b) { b.setAttribute("aria-pressed", String(b === btn)); });
          var p = byId[c.id];
          box.replaceChildren();
          box.appendChild(el("div", "frag-src-head mono", p.doc + " · " + p.section));
          var body = el("p", "frag-src-body");
          body.appendChild(quoteMarked(p.text, c.quote, terms));
          box.appendChild(body);
          box.hidden = false;
        };
        r.citations.forEach(function (c) {
          var b = el("button", "chip frag-cite", "[" + c.id + "] " + c.doc.replace(/\.md$/, ""));
          b.type = "button";
          b.setAttribute("aria-pressed", "false");
          b.addEventListener("click", function () { show(c, b); });
          buttons.push(b);
          cites.appendChild(b);
        });
        out.appendChild(el("div", "lbl", "Sources (cliquez pour voir le passage, l'extrait cité est surligné) :"));
        out.appendChild(cites);
        out.appendChild(box);
        if (r.citations.length) show(r.citations[0], buttons[0]);
        history.push({ question: q, answer: r.answer });
        if (history.length > 2) history.shift();
      } else if (r.status === "abstained") {
        out.appendChild(el("p", "frag-answer", "La réponse du modèle n'a pas passé la vérification, même après une correction : je préfère ne rien affirmer."));
        out.appendChild(el("p", "frag-verif bad mono", "Vérification : " + ((r.verification && r.verification.problems) || []).join(" ; ")));
      } else if (a && a.out_of_scope) {
        out.appendChild(el("p", "frag-answer", "Hors du corpus (" + a.out_of_scope + ") : le corpus couvre le PSG en " +
          "Ligue 1 2021/2022 et 2022/2023, la Coupe du monde 2022 et l'Euro 2024. Le LLM n'a pas été appelé."));
      } else {
        out.appendChild(el("p", "frag-answer", "Les passages retrouvés ne permettent pas de répondre : le modèle s'abstient au lieu d'inventer."));
      }
      var why = el("details", "code frag-why");
      why.appendChild(el("summary", null, "Trace : analyse, recherche, appel au LLM, vérification"));
      var inner = el("div", "inner");
      var t = r.trace, lines = [
        "modèle        " + t.model,
        "recherche     analyseur + BM25, " + r.passages.length + " passages en " + t.retrievalMs + " ms",
        "appels LLM    " + t.attempts + (t.llmMs.length ? " (" + t.llmMs.map(function (x) { return x + " ms"; }).join(", ") + ")" : ""),
        "jetons        " + t.tokens.prompt + " en entrée, " + t.tokens.completion + " en sortie",
      ];
      (t.problems || []).forEach(function (p, i) { lines.push("tentative " + (i + 1) + "   rejetée : " + p.join(" ; ")); });
      lines.push("vérification  " + (r.status === "abstained" ? "échec, abstention" : r.status === "grounded" ? "OK (identifiants, extraits mot pour mot, nombres)" : "sans objet"));
      inner.appendChild(el("pre", "frag-trace", lines.join("\n")));
      if (r.passages.length) {
        var table = el("table"), thead = el("thead"), tr = el("tr");
        ["Id", "Passage", "BM25"].forEach(function (h, n) { tr.appendChild(el("th", n > 1 ? "num" : null, h)); });
        thead.appendChild(tr);
        table.appendChild(thead);
        var tbody = el("tbody");
        r.passages.forEach(function (p) {
          var cited = r.citations.some(function (c) { return c.id === p.id; });
          var row = el("tr", cited ? "best" : null);
          row.appendChild(el("td", "mono", p.id));
          var td = el("td");
          td.appendChild(el("div", "mono", p.doc));
          td.appendChild(el("div", "muted frag-small", p.section));
          row.appendChild(td);
          row.appendChild(el("td", "num", fmt(p.score, 2)));
          tbody.appendChild(row);
        });
        table.appendChild(tbody);
        inner.appendChild(table);
      }
      why.appendChild(inner);
      out.appendChild(why);
      var rect = out.getBoundingClientRect();
      if (rect.top > window.innerHeight * 0.8 && out.scrollIntoView) out.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    function runOffline(q) {
      var useSmart = smart && (!toggle || toggle.checked);
      var r = useSmart ? smart.ask(q) : engine.ask(q);
      out.replaceChildren();
      var head = el("div", "frag-head");
      var pill = el("span", "pill " + (r.status === "grounded" ? "ok" : "warn"),
        r.status === "grounded" ? "réponse sourcée" : "refus");
      head.appendChild(pill);
      head.appendChild(el("span", "mono muted frag-ms", (useSmart ? "analyseur + moteur · " : "moteur seul · ") + fmt(r.ms, 1) + " ms"));
      out.appendChild(head);
      if (useSmart) out.appendChild(analysisBox(r.analysis));
      if (r.status === "grounded") {
        out.appendChild(el("p", "frag-answer", r.answer));
        out.appendChild(el("p", "muted frag-small", "Phrases copiées du corpus. Sans LLM, rien ne vérifie qu'elles répondent exactement à la question."));
        var cites = el("div", "chips frag-cites"), box = el("div", "frag-src"), buttons = [];
        box.hidden = true;
        r.citations.forEach(function (c, n) {
          var b = el("button", "chip frag-cite", "[" + (n + 1) + "] " + c.chunk.doc.replace(/\.md$/, ""));
          b.type = "button";
          b.title = c.chunk.section;
          b.setAttribute("aria-pressed", "false");
          b.addEventListener("click", function () { showSource(box, c, r.terms, buttons, b); });
          buttons.push(b);
          cites.appendChild(b);
        });
        out.appendChild(el("div", "lbl", "Sources (cliquez pour voir le passage) :"));
        out.appendChild(cites);
        out.appendChild(box);
        showSource(box, r.citations[0], r.terms, buttons, buttons[0]);
      } else if (useSmart && r.analysis.out_of_scope) {
        out.appendChild(el("p", "frag-answer", "Hors du corpus (" + r.analysis.out_of_scope + ") : le corpus couvre le PSG en " +
          "Ligue 1 2021/2022 et 2022/2023, la Coupe du monde 2022 et l'Euro 2024. Je préfère ne rien affirmer plutôt qu'inventer."));
      } else {
        out.appendChild(el("p", "frag-answer",
          "Je ne trouve pas la réponse dans le corpus : je préfère ne rien affirmer plutôt qu'inventer."));
      }
      // "Pourquoi ?" panel: retrieved passages and the coverage of the best sentence of each
      var why = el("details", "code frag-why");
      why.appendChild(el("summary", null, "Pourquoi ? Passages trouvés et couverture de la question"));
      var inner = el("div", "inner");
      inner.appendChild(el("p", "note", "Lignes surlignées : passages cités dans la réponse. Termes de la question après normalisation : " + (r.terms.join(", ") || "(aucun)") +
        ". Seuil d'abstention : " + Math.round(engine.params.min_coverage * 100) + " % de la question couverte."));
      var table = el("table"), thead = el("thead"), tr = el("tr");
      ["#", "Passage", "BM25", "Couverture"].forEach(function (h, n) { tr.appendChild(el("th", n > 1 ? "num" : null, h)); });
      thead.appendChild(tr);
      table.appendChild(thead);
      var tbody = el("tbody");
      r.hits.forEach(function (h, n) {
        var best = r.scored.filter(function (s) { return s.i === n + 1; })[0];
        var cited = r.status === "grounded" && r.citations.some(function (c) { return c.source === n + 1; });
        var row = el("tr", cited ? "best" : null);
        row.appendChild(el("td", "num", String(n + 1)));
        var td = el("td");
        td.appendChild(el("div", "mono", h.chunk.doc));
        td.appendChild(el("div", "muted frag-small", h.chunk.section));
        row.appendChild(td);
        row.appendChild(el("td", "num", fmt(h.score, 2)));
        row.appendChild(el("td", "num", best ? Math.round(best.cov * 100) + " %" : "–"));
        tbody.appendChild(row);
      });
      if (!r.hits.length) {
        var empty = el("tr"), cell = el("td", null, "Aucun passage ne contient les mots de la question.");
        cell.colSpan = 4;
        empty.appendChild(cell);
        tbody.appendChild(empty);
      }
      table.appendChild(tbody);
      inner.appendChild(table);
      why.appendChild(inner);
      out.appendChild(why);
      // on a narrow screen the answer is below the examples: bring it into view
      var rect = out.getBoundingClientRect();
      if (rect.top > window.innerHeight * 0.8 && out.scrollIntoView) out.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.FootballRAG = api;
    var start = function () {
      var app = document.getElementById("frag-app");
      if (app && root.FRAG_DATA) mount(app, root.FRAG_DATA);
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : this);
