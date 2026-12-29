"use strict";
const TOKEN = document.querySelector('meta[name="pm-token"]').content;
const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
let cid = null;
async function api(path, body) {
  const opts = { headers: { "X-PocketMind-Token": TOKEN } };
  if (body !== undefined) {
    opts.method = "POST";
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || "Request failed");
  return d;
}
function addMsg(role, text, source = "") {
  const d = document.createElement("div");
  d.className = "msg " + role;
  const b = document.createElement("div");
  b.className = "body";
  b.textContent = text;
  d.append(b);
  if (source) {
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = source;
    d.append(m);
  }
  $("#log").append(d);
  $("#log").scrollTop = $("#log").scrollHeight;
}
function showTab(name) {
  for (const s of $$(".tab")) s.hidden = s.id !== "tab-" + name;
  for (const b of $$(".tabs button")) b.toggleAttribute("aria-current", b.dataset.tab === name);
  if (name === "memory") loadMemory();
  if (name === "files") loadFiles();
}
for (const b of $$(".tabs button")) b.addEventListener("click", () => showTab(b.dataset.tab));
$("#composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#input").value.trim();
  if (!text) return;
  $("#input").value = "";
  addMsg("user", text);
  const res = await api("/api/chat", { text, conversation: cid });
  cid = res.conversation;
  addMsg("bot", res.text, res.source);
});
async function loadMemory() {
  const data = await api("/api/memory");
  for (const kind of ["facts", "notes", "tasks"]) {
    const ul = $("#mem-" + kind);
    ul.replaceChildren(...data[kind].map((it) => {
      const li = document.createElement("li");
      const sp = document.createElement("span");
      sp.className = "grow";
      sp.textContent = it.text;
      const btn = document.createElement("button");
      btn.className = "small";
      btn.textContent = "Delete";
      btn.onclick = async () => { await api("/api/memory/delete", { kind, id: it.id }); loadMemory(); };
      li.append(sp, btn);
      return li;
    }));
  }
}
for (const f of $$("form[data-add]")) {
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    await api("/api/memory/add", { kind: f.dataset.add, text: f.elements.text.value });
    f.reset();
    loadMemory();
  });
}
async function loadFiles() {
  const d = await api("/api/files");
  $("#files-list").replaceChildren(...d.files.map((f) => {
    const li = document.createElement("li");
    const sp = document.createElement("span");
    sp.className = "grow";
    sp.textContent = f.name;
    const btn = document.createElement("button");
    btn.className = "small";
    btn.textContent = "Delete";
    btn.onclick = async () => { await api("/api/files/delete", { name: f.name }); loadFiles(); };
    li.append(sp, btn);
    return li;
  }));
}
$("#upload").addEventListener("change", async (e) => {
  for (const file of e.target.files) {
    const buf = new Uint8Array(await file.arrayBuffer());
    let bin = "";
    for (let i = 0; i < buf.length; i += 1) bin += String.fromCharCode(buf[i]);
    await api("/api/files/upload", { name: file.name, data: btoa(bin) });
  }
  loadFiles();
});
$("#search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const r = await api("/api/files/search", { query: $("#search").value });
  $("#search-results").replaceChildren(...r.results.map((h) => {
    const p = document.createElement("p");
    p.textContent = h.file + ": " + h.text.slice(0, 260);
    return p;
  }));
});
addMsg("bot", "Hello! I am PocketMind 1 (offline Public User Edition). Ask a question, calculate math, remember facts, or upload files to search.");
