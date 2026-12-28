"use strict";
const $ = (id) => document.getElementById(id);
let indexId = null,
  busy = false,
  toastTimer;
function element(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
function notify(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 7000);
}
function status(text) {
  $("status").replaceChildren(
    element("span", "", "dot"),
    document.createTextNode(text),
  );
}
function setBusy(value) {
  busy = value;
  $("send").disabled = value || !indexId;
  $("question").disabled = !indexId;
  for (const id of ["demo", "repo", "dense", "importZip"])
    $(id).disabled = value;
  $("indexButton").disabled = value;
  $("clear").disabled = value;
}
async function api(path, data) {
  const response = await fetch(path, {
    method: "POST",
    headers:
      data instanceof FormData ? {} : { "Content-Type": "application/json" },
    body: data instanceof FormData ? data : JSON.stringify(data),
  });
  const json = await response.json();
  if (!response.ok)
    throw new Error(
      typeof json.detail === "string" ? json.detail : "Invalid request.",
    );
  return json;
}
function resetSources() {
  $("sourceCount").textContent = "0";
  const box = element("div", undefined, "empty");
  box.append(
    element("span", "{ }"),
    element("p", "File paths and line numbers will appear here."),
  );
  $("sources").replaceChildren(box);
}
const welcome = $("welcome").cloneNode(true);
function resetChat() {
  const intro = welcome.cloneNode(true);
  if (indexId) {
    intro.querySelector("h2").textContent = "Ask about your repository";
    intro.querySelector("p").textContent = $("repoMetric").textContent;
    if ($("repoMetric").textContent !== "sample/checkout-service") {
      const overview = element("button", "What is this repository about?");
      overview.dataset.query = overview.textContent;
      intro.querySelector(".suggestions").replaceChildren(overview);
    }
  }
  $("messages").replaceChildren(intro);
  resetSources();
}
function addMessage(text, role, meta) {
  $("messages").querySelector(".welcome")?.remove();
  const node = element("div", undefined, "message " + role);
  if (meta) node.append(element("div", meta, "message-meta"));
  node.append(element("div", text));
  $("messages").append(node);
  $("messages").scrollTop = $("messages").scrollHeight;
  return node;
}
function invalidateIndex() {
  indexId = null;
  resetChat();
  $("files").replaceChildren();
  $("repoResult").hidden = true;
  $("indexError").hidden = true;
  $("toast").hidden = true;
  $("repoMetric").textContent = $("modeMetric").textContent = "—";
  $("fileMetric").textContent = $("chunkMetric").textContent = "0";
  $("send").disabled = true;
  $("question").disabled = true;
  status("Ready to index");
}

$("repo").addEventListener("input", invalidateIndex);
$("dense").addEventListener("change", invalidateIndex);
$("importZip").onclick = () => $("archive").click();
$("archive").onchange = () => {
  const file = $("archive").files[0];
  if (file) index(false, file);
  $("archive").value = "";
};

async function index(demo, file = null) {
  if (busy) return;
  if (!file && !demo && !$("repo").value.trim()) {
    notify("Enter a public GitHub repository URL.");
    return;
  }
  invalidateIndex();
  if (demo || file) $("repo").value = "";
  setBusy(true);
  status("Indexing…");
  try {
    const dense = $("dense").checked;
    let data;
    if (file) {
      if (file.size > 25 * 1024 * 1024) throw new Error("ZIP exceeds 25 MiB.");
      const body = new FormData();
      body.append("archive", file);
      body.append("dense", String(dense));
      data = await api("/api/archive", body);
    } else {
      data = await api("/api/index", { repo: $("repo").value, demo, dense });
    }
    indexId = data.index_id;
    $("repoMetric").textContent = data.repo;
    $("fileMetric").textContent = data.files;
    $("chunkMetric").textContent = data.chunks;
    $("modeMetric").textContent = data.mode;
    $("repoResult").hidden = false;
    $("repoResult").textContent =
      "Indexed in " +
      data.elapsed_ms +
      " ms" +
      (data.commit ? " · " + data.commit.slice(0, 7) : "");
    $("files").replaceChildren(
      ...data.paths.map((p) => element("div", p, "file-item")),
    );
    resetChat();
    status("Index ready");
    $("question").disabled = false;
    $("question").focus();
  } catch (e) {
    $("indexError").textContent = e.message;
    $("indexError").hidden = false;
    status("Index failed");
  } finally {
    setBusy(false);
  }
}
function showSources(sources) {
  $("sourceCount").textContent = sources.length;
  $("sources").replaceChildren();
  if (!sources.length) {
    $("sources").append(element("p", "No matching evidence found.", "empty"));
    return;
  }
  sources.forEach((s, i) => {
    const detail = element("details", undefined, "source");
    detail.open = false;
    detail.append(
      element("summary", "[" + (i + 1) + "] " + s.path),
      element(
        "div",
        "Lines " + s.start + "–" + s.end + " · Score " + s.score.toFixed(3),
        "source-meta",
      ),
    );
    if (s.url && s.url.startsWith("https://github.com/")) {
      const a = element("a", "Open on GitHub ↗");
      a.href = s.url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      detail.append(a);
    }
    detail.append(
      element(
        "pre",
        s.text
          .split("\n")
          .map((line, j) => String(s.start + j).padStart(3, " ") + "  " + line)
          .join("\n"),
      ),
    );
    $("sources").append(detail);
  });
}
async function ask(q) {
  if (busy) return;
  if (!indexId) {
    notify("Index a repository or try the sample first.");
    return;
  }
  if (q.trim().length < 2) return;
  $("question").value = "";
  setBusy(true);
  addMessage(q, "user");
  const waiting = addMessage(
    "Preparing your explanation locally. The first answer may take a few minutes…",
    "assistant",
  );
  try {
    const data = await api("/api/ask", {
      index_id: indexId,
      question: q,
      top_k: Number($("topK").value),
    });
    waiting.remove();
    const message = addMessage(
      data.answer,
      "assistant",
      data.mode + " · " + data.elapsed_ms + " ms",
    );
    if (data.warning) message.append(element("div", data.warning, "warning"));
    showSources(data.sources);
  } catch (e) {
    waiting.remove();
    addMessage(e.message, "assistant", "Error");
  } finally {
    setBusy(false);
    $("question").focus();
  }
}
$("indexForm").addEventListener("submit", (e) => {
  e.preventDefault();
  index(false);
});
$("demo").addEventListener("click", () => index(true));
$("askForm").addEventListener("submit", (e) => {
  e.preventDefault();
  ask($("question").value);
});
$("topK").addEventListener("input", () => {
  $("kvalue").textContent = $("topK").value;
});
$("clear").addEventListener("click", resetChat);
$("messages").addEventListener("click", (e) => {
  const q = e.target.closest("[data-query]")?.dataset.query;
  if (q) {
    $("question").value = q;
    if (indexId) ask(q);
    else notify("Index the sample repository first.");
  }
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!busy) ask($("question").value);
  }
});

setBusy(false);
