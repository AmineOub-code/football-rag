/* Football RAG — in-browser demo.
 * JavaScript port of the offline pipeline of grounded-rag (https://github.com/AmineOub-code/grounded-rag):
 * same tokeniser (accent folding, stopwords, light stemming), same BM25 Okapi, same extractive answer
 * (sentences copied verbatim from the retrieved passages, refusal when the question is not covered).
 * Passages come from window.FRAG_DATA (football-rag-data.js), produced by the Python chunker.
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
  function Engine(data) {
    var p = data.params;
    this.params = p;
    this.chunks = data.chunks.map(function (c, n) {
      var title = data.titles[c[0]];
      var section = title + (c[1] ? " > " + c[1] : "");
      return { n: n, doc: data.docs[c[0]], section: section, text: section + "\n" + c[2] };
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

  var api = { fold: fold, tokenize: tokenize, sentences: sentences, stem: stem, Engine: Engine };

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

  function mount(app, data) {
    var engine = new Engine(data);
    var form = app.querySelector("#frag-form"), input = app.querySelector("#frag-q");
    var samples = app.querySelector("#frag-samples"), out = app.querySelector("#frag-out");
    var stats = app.querySelector("#frag-stats");
    stats.textContent = engine.chunks.length + " passages de " + data.docs.length + " documents indexés en " +
      Math.max(1, Math.round(engine.indexMs)) + " ms dans votre navigateur.";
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

    function run(q) {
      var r = engine.ask(q);
      out.replaceChildren();
      var head = el("div", "frag-head");
      var pill = el("span", "pill " + (r.status === "grounded" ? "ok" : "warn"),
        r.status === "grounded" ? "réponse sourcée" : "refus");
      head.appendChild(pill);
      head.appendChild(el("span", "mono muted frag-ms", fmt(r.ms, 1) + " ms"));
      out.appendChild(head);
      if (r.status === "grounded") {
        out.appendChild(el("p", "frag-answer", r.answer));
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
