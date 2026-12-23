// Ask page: POST /api/ask and read the Server-Sent Events stream with fetch + ReadableStream.
// Events: node {node, duration_ms?}, token {text}, final {run, papers}, error {message, node}.
// Markup built here mirrors partials/_turn.html and partials/_citations.html.
(() => {
  "use strict";

  const form = document.getElementById("ask-form");
  if (!form) return;
  const textarea = form.querySelector("textarea");
  const submit = form.querySelector('button[type="submit"]');
  const thread = document.getElementById("thread");
  const threadEmpty = document.getElementById("thread-empty");
  const trace = document.getElementById("trace");
  const traceEmpty = document.getElementById("trace-empty");
  const traceTotal = document.getElementById("trace-total");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let threadId = form.dataset.threadId || null;

  // Same rules as radar.api.render.linkify_citations.
  const ARXIV_ID = String.raw`(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?\/\d{7})(?:v\d+)?`;
  const ID_RE = new RegExp(`^${ARXIV_ID}$`);
  const BRACKET_RE = /\[([^\[\]]{1,200})\]/g;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function fmtMs(ms) {
    if (typeof ms !== "number" || !Number.isFinite(ms)) return "n/a";
    return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
  }

  function arxivLink(id) {
    const a = el("a", "cite", id);
    a.href = `https://arxiv.org/abs/${id}`;
    a.target = "_blank";
    a.rel = "noopener";
    return a;
  }

  function renderAnswer(node, text) {
    node.replaceChildren();
    let pos = 0;
    for (const m of text.matchAll(BRACKET_RE)) {
      const ids = m[1].trim().split(/\s*[,;]\s*/);
      if (!ids.length || !ids.every((id) => ID_RE.test(id))) continue;
      node.append(text.slice(pos, m.index), "[");
      ids.forEach((id, i) => {
        if (i) node.append(", ");
        node.append(arxivLink(id));
      });
      node.append("]");
      pos = m.index + m[0].length;
    }
    node.append(text.slice(pos));
  }

  function renderCards(papers) {
    if (!papers || !papers.length) return null;
    const list = el("ul", "citations");
    list.setAttribute("aria-label", "Cited papers");
    for (const p of papers) {
      const li = el("li", "paper");
      const a = el("a", "paper__title", p.title || `arXiv ${p.id}`);
      a.href = p.url;
      a.target = "_blank";
      a.rel = "noopener";
      li.append(a);
      if (p.authors) li.append(el("p", "paper__authors", p.authors));
      const meta = el("p", "paper__meta");
      meta.append(el("span", null, p.id));
      if (p.published) meta.append(el("span", null, p.published));
      li.append(meta);
      list.append(li);
    }
    return list;
  }

  // ---- Trace ----
  let pending = null;

  function resetTrace() {
    trace.replaceChildren();
    traceEmpty.hidden = true;
    traceTotal.hidden = true;
    pending = el("li", "trace__pending", "Working");
    trace.append(pending);
  }

  function rescaleBars() {
    const steps = [...trace.querySelectorAll(".trace__step")];
    const max = Math.max(1, ...steps.map((s) => Number(s.dataset.ms) || 0));
    for (const s of steps) {
      const pct = ((Number(s.dataset.ms) || 0) / max) * 100;
      s.querySelector(".trace__bar").style.setProperty("--w", `${pct.toFixed(1)}%`);
    }
  }

  function addStep(name, ms) {
    const li = el("li", "trace__step is-done");
    li.dataset.ms = String(ms);
    li.append(
      el("span", "trace__name", String(name || "step").replaceAll("_", " ")),
      el("span", "trace__bar"),
      el("span", "trace__ms", fmtMs(ms)),
    );
    trace.insertBefore(li, pending);
    rescaleBars();
  }

  function endTrace(text, failedNode) {
    if (pending) pending.remove();
    pending = null;
    if (failedNode) {
      const li = el("li", "trace__step is-failed");
      li.dataset.ms = "0";
      li.append(
        el("span", "trace__name", String(failedNode).replaceAll("_", " ")),
        el("span", "trace__bar"),
        el("span", "trace__ms", "failed"),
      );
      trace.append(li);
      rescaleBars();
    }
    traceTotal.textContent = text;
    traceTotal.hidden = false;
  }

  // ---- Conversation ----
  function buildTurn(question) {
    const li = el("li", "turn");
    const q = el("div", "turn__q");
    q.append(el("span", "turn__who", "You"), el("p", null, question));
    const a = el("article", "turn__a");
    const answer = el("div", "answer is-streaming");
    a.append(el("span", "turn__who", "Radar"), answer);
    li.append(q, a);
    thread.append(li);
    threadEmpty.hidden = true;
    li.scrollIntoView({ block: "end", behavior: reduceMotion ? "auto" : "smooth" });
    return { li, article: a, answer };
  }

  function showError(turn, message) {
    turn.answer.classList.remove("is-streaming");
    if (!turn.answer.textContent) turn.answer.remove();
    const box = el("div", "notice notice--error");
    box.setAttribute("role", "alert");
    box.append(el("p", "notice__title", "No answer this time."), el("p", null, message));
    turn.article.append(box);
  }

  function finishTurn(turn, data) {
    const run = data.run || {};
    turn.answer.classList.remove("is-streaming");
    renderAnswer(turn.answer, run.answer || "");
    if (run.error) {
      const box = el("div", "notice notice--error");
      box.setAttribute("role", "alert");
      box.append(el("p", null, run.error));
      turn.article.append(box);
    }
    const cards = renderCards(data.papers);
    if (cards) turn.article.append(cards);
    if (run.flagged_citations && run.flagged_citations.length) {
      turn.article.append(
        el(
          "p",
          "turn__flagged",
          `Removed citations that weren't among the retrieved papers: ${run.flagged_citations.join(", ")}`,
        ),
      );
    }
    const meta = el("footer", "turn__meta");
    meta.append(
      el("span", null, fmtMs(run.total_ms)),
      el("span", null, run.model || ""),
      el("span", null, `${(run.tokens_in || 0) + (run.tokens_out || 0)} tokens`),
    );
    turn.article.append(meta);
  }

  // ---- SSE over fetch ----
  function parseBlock(block) {
    let event = "message";
    const data = [];
    for (const line of block.split("\n")) {
      if (line.startsWith(":")) continue; // comment / ping
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (!data.length) return null;
    try {
      return { event, data: JSON.parse(data.join("\n")) };
    } catch {
      return null;
    }
  }

  async function* sseEvents(response) {
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer = (buffer + value).replace(/\r\n/g, "\n");
      let cut;
      while ((cut = buffer.indexOf("\n\n")) !== -1) {
        const parsed = parseBlock(buffer.slice(0, cut));
        buffer = buffer.slice(cut + 2);
        if (parsed) yield parsed;
      }
    }
    const tail = parseBlock(buffer.trim());
    if (tail) yield tail;
  }

  async function errorText(response) {
    try {
      const body = await response.json();
      const detail = body.detail;
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) {
        return detail.map((d) => (typeof d === "string" ? d : d.msg)).join("; ");
      }
    } catch {
      /* fall through */
    }
    return `The server answered with status ${response.status}.`;
  }

  function setBusy(busy) {
    submit.disabled = busy;
    textarea.readOnly = busy;
    form.setAttribute("aria-busy", String(busy));
  }

  async function ask(question) {
    setBusy(true);
    const turn = buildTurn(question);
    resetTrace();
    const started = performance.now();
    let last = started;
    let streamed = "";
    let terminal = false;
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ question, thread_id: threadId }),
      });
      if (!response.ok) {
        terminal = true;
        showError(turn, await errorText(response));
        endTrace("Stopped before the first step.");
        return;
      }
      threadId = response.headers.get("X-Thread-Id") || threadId;
      for await (const ev of sseEvents(response)) {
        const now = performance.now();
        if (ev.event === "node") {
          const ms = typeof ev.data.duration_ms === "number" ? ev.data.duration_ms : now - last;
          addStep(ev.data.node, ms);
          last = now;
        } else if (ev.event === "token") {
          streamed += ev.data.text || "";
          turn.answer.textContent = streamed;
        } else if (ev.event === "final") {
          terminal = true;
          finishTurn(turn, ev.data);
          const total = ev.data.run && ev.data.run.total_ms;
          endTrace(`Total ${fmtMs(typeof total === "number" ? total : now - started)}`);
        } else if (ev.event === "error") {
          terminal = true;
          showError(turn, ev.data.message || "The run failed.");
          endTrace(`Failed after ${fmtMs(now - started)}`, ev.data.node);
        }
      }
      if (!terminal) {
        showError(turn, "The connection closed before the answer finished. Check the server log, then ask again.");
        endTrace(`Stopped after ${fmtMs(performance.now() - started)}`);
      }
    } catch (err) {
      showError(turn, `Couldn't reach the server: ${err && err.message ? err.message : err}`);
      endTrace(`Stopped after ${fmtMs(performance.now() - started)}`);
    } finally {
      setBusy(false);
      textarea.focus();
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = textarea.value.trim();
    if (!question || submit.disabled) return;
    textarea.value = "";
    ask(question);
  });

  textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
})();
