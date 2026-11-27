/* Grounded Shorts studio: upload -> live crew board -> download. No framework, no build step. */
(() => {
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const svg = (d) => `<svg viewBox="0 0 24 24" aria-hidden="true">${d}</svg>`;

  // ------------------------------------------------------------------ the crew
  const ICON = {
    reader: '<path d="M3 5.5C5.5 4.5 8.5 4.5 12 6.5c3.5-2 6.5-2 9-1v13c-2.5-1-5.5-1-9 1-3.5-2-6.5-2-9-1z"/><path d="M12 6.5v13"/>',
    indexer: '<rect x="4" y="4" width="16" height="5" rx="1.5"/><rect x="4" y="11" width="16" height="4" rx="1.5"/><rect x="4" y="17" width="10" height="3" rx="1.5"/>',
    planner: '<circle cx="12" cy="12" r="8.5"/><path d="M15.5 8.5l-2 5-5 2 2-5z"/>',
    researcher: '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
    writer: '<path d="M4 20l4-1 11-11-3-3L5 16z"/><path d="M14 7l3 3"/>',
    checker: '<path d="M12 3l7.5 3v5.5c0 4.5-3.2 8-7.5 9.5-4.3-1.5-7.5-5-7.5-9.5V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
    fixer: '<path d="M14.5 6.5a4 4 0 005 5L13 18a2.1 2.1 0 01-3-3l6.5-6.5a4 4 0 01-2-2z"/><path d="M4 20l5-5"/>',
    editor: '<path d="M5 5h14M5 10h14M5 15h8"/><path d="M15 18l2 2 4-4.5"/>',
    narrator: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0013 0M12 17.5V21"/>',
    director: '<rect x="3" y="8" width="18" height="12" rx="2"/><path d="M3 8l3-4h3l-3 4M9 8l3-4h3l-3 4M15 8l3-4h3l-3 4"/>',
  };
  const CREW = [
    ["reader", "Reader", "Pulls the text out of your file"],
    ["indexer", "Indexer", "Splits it into searchable passages"],
    ["planner", "Planner", "Decides what to research"],
    ["researcher", "Researcher", "Finds the passages that answer it"],
    ["writer", "Writer", "Turns evidence into claims, then a script"],
    ["checker", "Fact-checker", "Tests every claim against its quote"],
    ["fixer", "Fixer", "Repairs or drops claims that fail"],
    ["editor", "Editor", "Lets only verified facts reach the screen"],
    ["narrator", "Narrator", "Records the voice-over"],
    ["director", "Video editor", "Cuts the vertical video with captions"],
  ];
  const ROLE_AGENT = { planner: "planner", "writer.claims": "writer", "writer.script": "writer", "writer.posts": "writer",
    "writer.fix": "writer", verifier: "checker", reviser: "fixer", "surface.check": "editor" };
  const ROLE_WORD = { planner: "Planner", "writer.claims": "Writer: claims", "writer.script": "Writer: script",
    "writer.posts": "Writer: posts", "writer.fix": "Writer: fixes", verifier: "Fact-checker", reviser: "Fixer",
    "surface.check": "Editor" };
  const STAMP = { supported: "Supported", contradicted: "Contradicted", insufficient: "Not in source", dropped: "Dropped" };

  // ------------------------------------------------------------------ state
  let health = null, file = null, job = null, after = 0, pollT = null, clockT = null, t0 = 0;
  const queue = []; let draining = false;
  const claims = new Map();
  let calls = 0, tokens = 0;

  // ------------------------------------------------------------------ health
  async function loadHealth() {
    const st = $("#status"), tx = $("#statusText");
    try {
      health = await (await fetch("api/health")).json();
      $("#mockBanner").hidden = !health.mock;
      $("#pinField").hidden = !health.pin_required;
      if (!health.ok) { st.className = "status bad"; tx.textContent = "Ollama is not running on the GPU box"; }
      else if (health.busy) { st.className = "status busy"; tx.textContent = health.busy === 1 ? "One job in progress" : `${health.busy} jobs in the queue`; }
      else { st.className = "status ok"; tx.textContent = health.mock ? "Rehearsal mode" : (health.gpu ? `Ready on ${health.gpu}` : "Ready"); }
      const gemmaOk = health.models.gemma !== false;
      $("#gemmaWarn").hidden = gemmaOk;
      $("#gemmaChoice").classList.toggle("disabled", !gemmaOk);
      $("#gemmaChoice input").disabled = !gemmaOk;
    } catch {
      st.className = "status bad"; tx.textContent = "Cannot reach the server";
    }
  }

  // ------------------------------------------------------------------ setup form
  function setFile(f) {
    if (f && !/\.(pdf|html?)$/i.test(f.name)) { showErr("That file type is not supported. Use a .pdf, .html or .htm file."); return; }
    file = f || null;
    $("#dropEmpty").hidden = !!file; $("#dropFile").hidden = !file;
    if (file) {
      $("#fname").textContent = file.name;
      $("#fsize").textContent = file.size > 1e6 ? `${(file.size / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(file.size / 1e3))} KB`;
      $("#ftype").textContent = /\.pdf$/i.test(file.name) ? "PDF" : "HTML";
      $("#url").value = ""; showErr("");
    } else { $("#file").value = ""; }
  }
  const drop = $("#drop");
  drop.addEventListener("click", (e) => { if (e.target.closest("#clearFile")) return; if (!file) $("#file").click(); });
  drop.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && !file) { e.preventDefault(); $("#file").click(); } });
  $("#file").addEventListener("change", (e) => setFile(e.target.files[0]));
  $("#clearFile").addEventListener("click", (e) => { e.preventDefault(); e.stopPropagation(); setFile(null); });
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });
  $("#url").addEventListener("input", () => { if ($("#url").value.trim() && file) setFile(null); });

  const outputVal = () => document.querySelector("input[name=output]:checked").value;
  const modelVal = () => document.querySelector("input[name=model]:checked").value;
  function syncButton() {
    const v = outputVal() === "video";
    $("#goText").textContent = v ? "Make the video" : "Write the post";
    buildCrew(v);
  }
  document.querySelectorAll("input[name=output]").forEach((r) => r.addEventListener("change", () => { if (!job) syncButton(); }));

  function showErr(msg) { const e = $("#formErr"); e.textContent = msg; e.hidden = !msg; }

  $("#form").addEventListener("submit", async (e) => {
    e.preventDefault(); showErr("");
    const url = $("#url").value.trim();
    if (!file && !url) { showErr("Add a PDF or HTML file, or paste a link."); return; }
    if (health && !health.ok && !health.mock) { showErr("The model server is not running. On the GPU box run: ollama serve"); return; }
    const fd = new FormData();
    fd.append("model", modelVal()); fd.append("output", outputVal());
    if (file) fd.append("file", file); else fd.append("url", url);
    fd.append("source_link", $("#sourceLink").value.trim());
    fd.append("pin", $("#pin").value);
    fd.append("skill", $("#skill").checked ? "scriptwriting" : "");
    $("#goBtn").disabled = true; $("#goText").textContent = file ? "Uploading" : "Starting";
    try {
      const r = await fetch("api/jobs", { method: "POST", body: fd });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || `Server said ${r.status}`);
      startJob(d.id);
    } catch (err) {
      showErr(err.message); $("#goBtn").disabled = false; syncButton();
    }
  });

  // ------------------------------------------------------------------ crew board
  function buildCrew(video) {
    $("#crew").innerHTML = CREW.filter(([id]) => video || !["narrator", "director"].includes(id)).map(([id, name, line]) => `
      <li class="agent idle" id="ag-${id}">
        <span class="av">${svg(ICON[id])}</span>
        <span><span class="a-name">${name}<span class="a-badge"></span></span><span class="a-text">${line}</span></span>
      </li>`).join("");
  }
  function setAgent(id, state, text) {
    const el = $(`#ag-${id}`); if (!el) return;
    if (state === "working") document.querySelectorAll(".agent.working").forEach((a) => { if (a !== el) { a.classList.remove("working"); a.classList.add("done"); } });
    el.className = `agent ${state}`;
    el.querySelector(".a-text").innerHTML = esc(text) + (state === "working" ? ' <span class="dots"><i></i><i></i><i></i></span>' : "");
  }
  function badge(id, txt) { const b = $(`#ag-${id} .a-badge`); if (b) b.innerHTML = txt ? `<span class="badge">${esc(txt)}</span>` : ""; }

  function claimCard(c) {
    const el = document.createElement("article");
    el.className = "claim checking"; el.id = `cl-${c.id}`;
    el.innerHTML = `<div class="c-top"><span class="cid">${esc(c.id)}</span><span class="ckind">${esc(c.kind || "")}</span></div>
      <span class="stamp pending">Waiting for check</span>
      <p class="c-text">${esc(c.text)}</p><p class="c-old" hidden></p><span class="c-fix" hidden></span>
      <p class="c-quote"><span>“${esc(trim(c.quote, 190))}”</span></p><p class="c-why" hidden></p>`;
    return el;
  }
  const trim = (s, n) => (s && s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s || "");
  function stampCard(id, label, why) {
    const el = $(`#cl-${id}`); if (!el) return;
    el.classList.remove("checking", "s-supported", "s-contradicted", "s-insufficient");
    el.classList.add(`s-${label}`);
    const st = el.querySelector(".stamp");
    st.className = `stamp ${label} hit`; st.textContent = STAMP[label] || label;
    const w = el.querySelector(".c-why");
    if (label !== "supported" && why) { w.hidden = false; w.textContent = trim(why, 200); } else w.hidden = true;
  }

  // ------------------------------------------------------------------ events
  function handle(ev) {
    switch (ev.type) {
      case "start":
        $("#docMeta").textContent = `${ev.model}, making a ${ev.output === "video" ? "short video" : "LinkedIn post"}`;
        break;
      case "doc":
        $("#docTitle").textContent = ev.title;
        $("#docMeta").textContent = `${$("#docMeta").textContent.split(" (")[0]} (${ev.kind.toUpperCase()}, ${ev.paragraphs} paragraphs)`;
        break;
      case "agent":
        setAgent(ev.agent, ev.state, ev.text);
        break;
      case "plan":
        $("#questions").hidden = false;
        $("#qList").innerHTML = ev.questions.map((q) => `<li>${esc(q)}</li>`).join("");
        break;
      case "claims": {
        const box = $("#claims"); $("#claimsEmpty")?.remove();
        ev.claims.forEach((c) => { claims.set(c.id, c); box.appendChild(claimCard(c)); });
        break;
      }
      case "verdicts":
        Object.entries(ev.labels).forEach(([id, v]) => stampCard(id, v.label, v.problem));
        if (ev.round) badge("checker", `round ${ev.round + 1}`);
        break;
      case "revise":
        badge("fixer", `round ${ev.round}`);
        ev.actions.forEach((a) => {
          const el = $(`#cl-${a.claim}`); if (!el) return;
          const st = el.querySelector(".stamp");
          if (a.drop || !a.after.trim()) {
            el.classList.add("out"); st.className = "stamp dropped hit"; st.textContent = "Dropped"; return;
          }
          if (a.after !== a.before) {
            el.querySelector(".c-old").hidden = false; el.querySelector(".c-old").textContent = a.before;
            el.querySelector(".c-text").textContent = a.after;
          }
          const fx = el.querySelector(".c-fix"); fx.hidden = false;
          fx.textContent = { recite: "Re-cited to a better passage", retrieve: "Fetched more evidence", narrow: "Narrowed to what the source says" }[a.action] || a.action;
          el.className = "claim checking"; st.className = "stamp pending"; st.textContent = "Re-checking";
          el.querySelector(".c-why").hidden = true;
        });
        break;
      case "settle":
        ev.flagged.forEach((id) => {
          const el = $(`#cl-${id}`); if (!el || el.classList.contains("out")) return;
          el.classList.add("out"); const st = el.querySelector(".stamp"); st.className = "stamp aside hit"; st.textContent = "Set aside";
        });
        break;
      case "llm": {
        calls += ev.retry ? 0 : 1; tokens += ev.tokens || 0;
        $("#tkCalls").textContent = calls.toLocaleString(); $("#tkTokens").textContent = tokens.toLocaleString();
        $("#tkLast").innerHTML = ev.retry
          ? `<span class="role retry">${esc(ROLE_WORD[ev.role] || ev.role)}</span> retrying with a new seed`
          : `Last call <span class="role">${esc(ROLE_WORD[ev.role] || ev.role)}</span> ${Number(ev.seconds || 0).toFixed(1)} s`;
        break;
      }
    }
  }
  const SLOW = new Set(["agent", "claims", "verdicts", "revise", "settle"]);
  function drain() {
    if (!queue.length) { draining = false; return; }
    draining = true;
    const ev = queue.shift();
    handle(ev);
    setTimeout(drain, SLOW.has(ev.type) ? 260 : 0);
  }

  // ------------------------------------------------------------------ job lifecycle
  function resetStage() {
    clearInterval(ttlT);
    claims.clear(); calls = 0; tokens = 0; after = 0;
    $("#claims").innerHTML = '<p class="empty" id="claimsEmpty">The writer\'s claims land here, and the fact-checker stamps each one.</p>';
    $("#questions").hidden = true; $("#result").hidden = true; $("#result").innerHTML = ""; $("#board").hidden = false;
    $("#tkCalls").textContent = "0"; $("#tkTokens").textContent = "0"; $("#tkLast").textContent = "Starting";
    buildCrew(outputVal() === "video");
  }
  function startJob(id) {
    job = id; resetStage();
    document.body.classList.add("running");
    $("#docTitle").textContent = "Starting"; $("#docMeta").textContent = "";
    $("#goText").textContent = "Working";
    t0 = Date.now(); clearInterval(clockT);
    clockT = setInterval(() => { const s = Math.floor((Date.now() - t0) / 1000); $("#clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }, 250);
    poll();
    if (window.matchMedia("(max-width: 1100px)").matches) $(".stage").scrollIntoView({ behavior: "smooth" });
  }
  async function poll() {
    clearTimeout(pollT);
    let d;
    try {
      d = await (await fetch(`api/jobs/${job}?after=${after}`)).json();
    } catch { pollT = setTimeout(poll, 2000); return; }
    if (d.error && !d.status) { finishError(d.error); return; }
    if (d.status === "queued") {
      $("#docTitle").textContent = "Waiting for the GPU";
      $("#docMeta").textContent = d.queue > 1 ? `${d.queue - 1} job(s) ahead of yours` : "Starting next";
      t0 = Date.now();
    }
    after = d.next;
    queue.push(...d.events);
    if (!draining) drain();
    if (d.status === "done" || d.status === "error") {
      const wait = () => (draining || queue.length ? setTimeout(wait, 200) : (d.status === "done" ? finishDone(d.result) : finishError(d.error)));
      wait(); return;
    }
    pollT = setTimeout(poll, 800);
  }
  function stopClock() { clearInterval(clockT); document.body.classList.remove("running"); }
  function unlock() { job = null; $("#goBtn").disabled = false; syncButton(); loadHealth(); }

  function finishError(msg) {
    stopClock();
    document.querySelectorAll(".agent.working").forEach((a) => { a.className = "agent warn"; });
    const r = $("#result"); r.hidden = false;
    r.innerHTML = `<div class="fail"><h3>The run stopped</h3><p>${esc(msg)}</p>
      <p class="sub">Nothing was published. Check the file, try the other model, or start again.</p></div>`;
    $("#tkLast").textContent = "Stopped";
    unlock();
  }

  const DL = svg('<path d="M12 4v11m0 0l-4.5-4.5M12 15l4.5-4.5M5 19.5h14"/>');
  const COPY = svg('<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 00-1-1H5a1 1 0 00-1 1v10a1 1 0 001 1h3"/>');
  const CHECK = '<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M8 17l5.5 5.5L24 10"/></svg>';

  let ttlT = null;
  function countdown(secs, mins) {
    clearInterval(ttlT);
    const end = Date.now() + secs * 1000, el = $("#ttl");
    const tick = () => {
      const left = Math.max(0, Math.round((end - Date.now()) / 1000));
      if (!el.isConnected) { clearInterval(ttlT); return; }
      if (left > 0) {
        el.innerHTML = `This video is deleted from the server in <b>${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}</b>. Download it before then.`;
        el.classList.toggle("soon", left <= 60);
        return;
      }
      clearInterval(ttlT);
      el.classList.add("gone-note");
      el.textContent = `Deleted from the server, ${mins} minutes after it was made. Make it again for a new copy.`;
      const v = $(".player");
      if (v) { v.pause(); v.outerHTML = `<div class="player gone"><span>Video deleted after ${mins} minutes</span></div>`; }
      const b = $("#mp4Btn");
      if (b) { b.removeAttribute("href"); b.classList.add("disabled"); b.setAttribute("aria-disabled", "true"); }
    };
    tick(); ttlT = setInterval(tick, 500);
  }

  function finishDone(res) {
    stopClock();
    document.querySelectorAll(".agent.working").forEach((a) => { a.className = "agent done"; });
    $("#board").hidden = true;
    const s = res.stats, base = `api/jobs/${job}/file`;
    const facts = `<div class="facts-row">
      <div class="fact"><b>${res.claims.length}</b><span>verified facts</span></div>
      <div class="fact"><b>${res.flagged.length}</b><span>set aside</span></div>
      <div class="fact"><b>${s.llm_calls}</b><span>model calls</span></div>
      <div class="fact"><b>${s.seconds.toFixed(0)} s</b><span>start to finish</span></div>
      ${s.duration_s ? `<div class="fact"><b>${s.duration_s.toFixed(0)} s</b><span>video length</span></div>` : ""}</div>`;
    const list = `<div class="verified"><h4>What the content says, and where the source says it</h4><ol>${res.claims.map((c) => `
      <li><div class="v-text">${esc(c.text)}</div>
      <p class="c-quote"><span>“${esc(trim(c.quote, 220))}”</span></p>
      <div class="v-loc">${esc(c.loc || "")}${c.revised ? ", repaired by the fixer" : ""}</div></li>`).join("")}</ol>
      ${res.flagged.length ? `<details class="set-aside"><summary>${res.flagged.length} claim(s) set aside during fact-checking</summary><ul>${res.flagged.map((f) => `<li>${esc(f.text)} <i>(${esc(f.reason)})</i></li>`).join("")}</ul></details>` : ""}</div>`;
    const seal = (h, p) => `<div class="seal"><span class="seal-ring">${CHECK}</span><div><h3>${h}</h3><p>${p}</p></div></div>`;
    const again = `<button class="btn again" id="againBtn" type="button">Make another</button>`;
    let html;
    if (res.output === "video") {
      html = `<div class="res-grid"><video class="player" src="${base}/mp4?inline=1#t=0.3" controls playsinline preload="metadata"></video>
        <div>${seal("Your short is ready", esc(res.title || ""))}
        <p class="ttl" id="ttl" role="status"></p>${facts}
        <div class="actions"><a class="btn primary" id="mp4Btn" href="${base}/mp4" download>${DL}Download MP4</a>
        ${res.files.srt ? `<a class="btn" href="${base}/srt" download>${DL}Captions .srt</a>` : ""}
        <a class="btn" href="${base}/posts" download>${DL}Post texts .txt</a></div>${list}${again}</div></div>`;
    } else {
      html = `<div class="res-grid text"><div>${seal("Your post is ready", esc(res.title || ""))}
        <div class="post"><div class="post-who"><span class="pic">You</span><div><b>Your name</b><span>Draft written from verified claims only</span></div></div>${esc(res.linkedin)}</div>
        <div class="actions" style="margin-top:14px"><a class="btn primary" href="${base}/txt" download>${DL}Download .txt</a>
        <button class="btn" id="copyBtn" type="button">${COPY}<span>Copy text</span></button></div></div>
        <div>${facts}${list}${again}</div></div>`;
    }
    const r = $("#result"); r.innerHTML = html; r.hidden = false;
    if (res.output === "video" && res.expires_in != null) countdown(res.expires_in, res.ttl_min);
    $("#tkLast").textContent = `Finished in ${s.seconds.toFixed(0)} s`;
    $("#copyBtn")?.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(res.linkedin); $("#copyBtn span").textContent = "Copied"; }
      catch { $("#copyBtn span").textContent = "Select the text to copy"; }
    });
    $("#againBtn").addEventListener("click", () => { resetStage(); $("#docTitle").textContent = "The crew is ready"; $("#docMeta").textContent = "Add an article on the left and they start in order."; $("#clock").textContent = "0:00"; $("#tkLast").textContent = "Idle"; window.scrollTo({ top: 0, behavior: "smooth" }); });
    unlock();
  }

  // ------------------------------------------------------------------ boot
  syncButton(); loadHealth(); setInterval(() => { if (!job) loadHealth(); }, 15000);
})();
