/*
 * TSU assistant chat widget: a floating button at the bottom right that opens a chat panel.
 *
 * Embed on any page:
 *   <script src="https://<agent-host>/widget.js" data-student-id="123" defer></script>
 *
 * Attributes (all optional):
 *   data-student-id  student id sent with every message (temporary until auth exists)
 *   data-api         base URL of the agent server; defaults to the origin this script was loaded from
 *   data-title       panel title
 *
 * Tutor mode: when a reply comes from the tutor or exercises agent, the widget opens the tutor page
 * (/tutor) as a full-page overlay that continues the same conversation. The tutor page posts
 * "tsu-tutor-exit" (conversation moved to another agent) or "tsu-tutor-close" (student pressed back)
 * and the widget closes the overlay again.
 */
(() => {
  if (window.__tsuWidgetLoaded) return;
  window.__tsuWidgetLoaded = true;

  const script = document.currentScript;
  const attr = (name) => (script && script.getAttribute(name)) || "";
  const apiBase = (attr("data-api") || (script && script.src ? new URL(script.src).origin : "")).replace(/\/$/, "");
  const title = attr("data-title") || "TSU ასისტენტი";

  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} },
  };
  let threadId = store.get("tsu_widget_thread");
  let studentId = attr("data-student-id") || store.get("tsu_widget_student") || "";
  let busy = false;
  const TUTOR_AGENTS = ["tutor", "exercises"];

  const css = `
  .tsuw, .tsuw * { box-sizing:border-box; font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }
  .tsuw { --g1:#5f9a2f; --g2:#2f7d4f; --g3:#1f5f8b; --bg:#fff; --text:#1d2433; --muted:#6b7385;
          --bot:#f1f4ef; --border:#e1e6dc; --shadow:0 18px 50px rgba(20,40,20,.25); }
  @media (prefers-color-scheme: dark) {
    .tsuw { --bg:#1b1f1c; --text:#e7ebe5; --muted:#9aa39a; --bot:#262c27; --border:#323a33; --shadow:0 18px 50px rgba(0,0,0,.5); }
  }
  .tsuw-fab { position:fixed; right:24px; bottom:24px; width:64px; height:64px; border-radius:50%; border:0; cursor:pointer;
    background:conic-gradient(from 200deg, var(--g1), var(--g2), var(--g3), var(--g1)); color:#fff; z-index:2147483000;
    box-shadow:0 10px 30px rgba(47,125,79,.45); display:grid; place-items:center; transition:transform .25s ease; }
  .tsuw-fab:hover { transform:scale(1.07) rotate(-4deg); }
  .tsuw-fab::before { content:""; position:absolute; inset:-6px; border-radius:50%; border:2px solid rgba(95,154,47,.55);
    animation:tsuw-pulse 2.4s ease-out infinite; }
  .tsuw-fab::after { content:""; position:absolute; inset:4px; border-radius:50%; background:radial-gradient(circle at 30% 25%, rgba(255,255,255,.45), transparent 55%); }
  .tsuw.open .tsuw-fab::before { animation:none; opacity:0; }
  .tsuw-fab svg { width:30px; height:30px; position:relative; z-index:1; transition:transform .3s ease, opacity .2s; }
  .tsuw-fab .tsuw-ic-close { position:absolute; opacity:0; transform:rotate(-90deg); }
  .tsuw.open .tsuw-fab .tsuw-ic-chat { opacity:0; transform:rotate(90deg); }
  .tsuw.open .tsuw-fab .tsuw-ic-close { opacity:1; transform:none; }
  .tsuw-badge { position:absolute; top:-2px; right:-2px; z-index:2; background:#ff5a4f; color:#fff; font-size:11px; font-weight:700;
    min-width:20px; height:20px; border-radius:10px; display:grid; place-items:center; border:2px solid #fff; }
  .tsuw.open .tsuw-badge, .tsuw.seen .tsuw-badge { display:none; }
  .tsuw-hint { position:fixed; right:100px; bottom:38px; background:var(--bg); color:var(--text); padding:10px 14px; border-radius:14px 14px 4px 14px;
    box-shadow:var(--shadow); font-size:14px; z-index:2147483000; animation:tsuw-in .4s ease both .8s; max-width:240px; }
  .tsuw.open .tsuw-hint, .tsuw.seen .tsuw-hint { display:none; }
  @keyframes tsuw-pulse { 0% { transform:scale(.9); opacity:.9; } 100% { transform:scale(1.35); opacity:0; } }
  @keyframes tsuw-in { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }

  .tsuw-panel { position:fixed; right:24px; bottom:100px; width:380px; height:min(600px, calc(100vh - 130px)); z-index:2147483000;
    background:var(--bg); color:var(--text); border-radius:20px; box-shadow:var(--shadow); display:flex; flex-direction:column; overflow:hidden;
    transform-origin:bottom right; transform:scale(.6) translateY(20px); opacity:0; pointer-events:none; transition:transform .25s ease, opacity .2s ease; }
  .tsuw.open .tsuw-panel { transform:none; opacity:1; pointer-events:auto; }
  .tsuw-head { background:linear-gradient(135deg, var(--g1), var(--g2) 60%, var(--g3)); color:#fff; padding:16px 16px 18px; position:relative; overflow:hidden; }
  .tsuw-head::after { content:""; position:absolute; width:180px; height:180px; right:-60px; top:-90px; border-radius:50%; background:rgba(255,255,255,.12); }
  .tsuw-head-row { display:flex; align-items:center; gap:12px; position:relative; z-index:1; }
  .tsuw-avatar { width:42px; height:42px; border-radius:50%; background:rgba(255,255,255,.2); display:grid; place-items:center; flex:none; }
  .tsuw-avatar svg { width:24px; height:24px; }
  .tsuw-title { font-weight:700; font-size:16px; }
  .tsuw-status { font-size:12px; opacity:.9; display:flex; align-items:center; gap:6px; }
  .tsuw-status::before { content:""; width:8px; height:8px; border-radius:50%; background:#9cff8f; box-shadow:0 0 0 3px rgba(156,255,143,.25); }
  .tsuw-actions { margin-left:auto; display:flex; gap:4px; }
  .tsuw-icon-btn { background:rgba(255,255,255,.15); border:0; color:#fff; width:32px; height:32px; border-radius:50%; cursor:pointer; display:grid; place-items:center; }
  .tsuw-icon-btn:hover { background:rgba(255,255,255,.28); }
  .tsuw-icon-btn svg { width:16px; height:16px; }
  .tsuw-settings { display:none; position:relative; z-index:1; margin-top:12px; gap:8px; align-items:center; font-size:13px; }
  .tsuw-settings.show { display:flex; }
  .tsuw-settings input { flex:1; border:0; border-radius:8px; padding:6px 10px; font-size:13px; }

  .tsuw-msgs { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:10px; scroll-behavior:smooth; }
  .tsuw-msg { max-width:85%; padding:10px 14px; border-radius:16px; font-size:14px; line-height:1.5; word-wrap:break-word; animation:tsuw-in .25s ease both; }
  .tsuw-msg p { margin:0 0 6px; } .tsuw-msg p:last-child { margin:0; }
  .tsuw-msg ul { margin:4px 0; padding-left:18px; }
  .tsuw-msg code { background:rgba(0,0,0,.07); padding:1px 5px; border-radius:4px; font-size:13px; }
  .tsuw-user { align-self:flex-end; background:linear-gradient(135deg, var(--g1), var(--g2)); color:#fff; border-bottom-right-radius:4px; white-space:pre-wrap; }
  .tsuw-bot { align-self:flex-start; background:var(--bot); border-bottom-left-radius:4px; }
  .tsuw-err { align-self:center; color:#d33; font-size:13px; text-align:center; }
  .tsuw-typing { display:flex; gap:4px; padding:14px; }
  .tsuw-typing span { width:7px; height:7px; border-radius:50%; background:var(--muted); animation:tsuw-dot 1.2s infinite ease-in-out; }
  .tsuw-typing span:nth-child(2) { animation-delay:.15s; } .tsuw-typing span:nth-child(3) { animation-delay:.3s; }
  @keyframes tsuw-dot { 0%,80%,100% { transform:translateY(0); opacity:.4; } 40% { transform:translateY(-5px); opacity:1; } }
  .tsuw-chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:2px; }
  .tsuw-chip { border:1px solid var(--g1); color:var(--g2); background:transparent; border-radius:16px; padding:6px 12px; font-size:13px; cursor:pointer; text-align:left; }
  @media (prefers-color-scheme: dark) { .tsuw-chip { color:#9fd078; } }
  .tsuw-chip:hover { background:rgba(95,154,47,.12); }

  .tsuw-form { display:flex; gap:8px; padding:12px; border-top:1px solid var(--border); align-items:flex-end; }
  .tsuw-form textarea { flex:1; resize:none; border:1px solid var(--border); background:var(--bg); color:var(--text); border-radius:14px;
    padding:10px 12px; font-size:14px; max-height:120px; min-height:42px; height:42px; outline:none; }
  .tsuw-form textarea:focus { border-color:var(--g1); }
  .tsuw-send { width:42px; height:42px; border-radius:50%; border:0; cursor:pointer; color:#fff; flex:none; display:grid; place-items:center;
    background:linear-gradient(135deg, var(--g1), var(--g2)); }
  .tsuw-send:disabled { opacity:.5; cursor:default; }
  .tsuw-send svg { width:18px; height:18px; }
  .tsuw-foot { text-align:center; font-size:11px; color:var(--muted); padding:0 0 8px; }

  .tsuw-tutor-btn { align-self:flex-start; border:0; border-radius:12px; padding:8px 14px; font-size:13px; font-weight:600; cursor:pointer; color:#fff;
    background:linear-gradient(135deg, #4f46e5, #0f8a5f); box-shadow:0 6px 16px rgba(79,70,229,.3); }
  .tsuw-tutor { position:fixed; inset:0; z-index:2147483646; background:rgba(15,17,21,.45); display:flex; opacity:0; pointer-events:none;
    transition:opacity .3s ease; }
  .tsuw-tutor.show { opacity:1; pointer-events:auto; }
  .tsuw-tutor iframe { border:0; width:100%; height:100%; background:#f6f7f9; transform-origin:bottom right; transform:scale(.08); border-radius:40px;
    transition:transform .45s cubic-bezier(.2,.8,.2,1), border-radius .45s ease; }
  .tsuw-tutor.show iframe { transform:none; border-radius:0; }
  .tsuw-tutor-loading { position:absolute; inset:0; display:grid; place-items:center; color:#fff; font-size:15px; pointer-events:none; }
  html.tsuw-locked, html.tsuw-locked body { overflow:hidden !important; }

  @media (max-width:480px) {
    .tsuw-panel { right:0; bottom:0; width:100vw; height:100dvh; border-radius:0; }
    .tsuw.open .tsuw-fab { display:none; }
    .tsuw-hint { display:none; }
  }`;

  const icons = {
    chat: '<svg class="tsuw-ic-chat" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/><path d="M12 8.5l.9 2 2 .9-2 .9-.9 2-.9-2-2-.9 2-.9z" fill="currentColor"/></svg>',
    close: '<svg class="tsuw-ic-close" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg>',
    bot: '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 4.2L18 9l-4.2 1.8L12 15l-1.8-4.2L6 9l4.2-1.8z"/><path d="M18 15l.8 1.7 1.7.8-1.7.8L18 20l-.8-1.7-1.7-.8 1.7-.8z"/></svg>',
    gear: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></svg>',
    refresh: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 15.5-6.3L21 8M21 3v5h-5M21 12a9 9 0 0 1-15.5 6.3L3 16M3 21v-5h5"/></svg>',
    send: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 2L11 13M22 2l-7 20-4-9-9-4z"/></svg>',
  };

  const suggestions = [
    "რომელი საგნები ავირჩიო ამ სემესტრში?",
    "რა საგნები გავიარე უკვე?",
    "მომიყევი Python კურსის შესახებ",
  ];

  const style = document.createElement("style");
  style.textContent = css;
  document.head.appendChild(style);

  const root = document.createElement("div");
  root.className = "tsuw" + (store.get("tsu_widget_seen") ? " seen" : "");
  root.innerHTML = `
    <div class="tsuw-hint">გამარჯობა! 👋 დაგეხმარები საგნების არჩევაში.</div>
    <section class="tsuw-panel" role="dialog" aria-label="${title}">
      <div class="tsuw-head">
        <div class="tsuw-head-row">
          <div class="tsuw-avatar">${icons.bot}</div>
          <div><div class="tsuw-title"></div><div class="tsuw-status">ონლაინ · AI ასისტენტი</div></div>
          <div class="tsuw-actions">
            <button class="tsuw-icon-btn" data-act="settings" title="პარამეტრები" aria-label="Settings">${icons.gear}</button>
            <button class="tsuw-icon-btn" data-act="new" title="ახალი საუბარი" aria-label="New chat">${icons.refresh}</button>
          </div>
        </div>
        <label class="tsuw-settings">სტუდენტის ID <input class="tsuw-sid" placeholder="მაგ. 123"></label>
      </div>
      <div class="tsuw-msgs" aria-live="polite"></div>
      <form class="tsuw-form">
        <textarea rows="1" placeholder="დაწერე შეტყობინება..." aria-label="Message"></textarea>
        <button class="tsuw-send" type="submit" aria-label="Send">${icons.send}</button>
      </form>
      <div class="tsuw-foot">AI შეიძლება შეცდეს — გადაამოწმე მნიშვნელოვანი ინფორმაცია</div>
    </section>
    <button class="tsuw-fab" aria-label="Open assistant">${icons.chat}${icons.close}<span class="tsuw-badge">1</span></button>`;
  document.body.appendChild(root);

  const q = (s) => root.querySelector(s);
  const msgs = q(".tsuw-msgs"), input = q("textarea"), sendBtn = q(".tsuw-send"), sid = q(".tsuw-sid");
  q(".tsuw-title").textContent = title;
  sid.value = studentId;
  sid.addEventListener("change", () => { studentId = sid.value.trim(); store.set("tsu_widget_student", studentId || null); });

  const escape = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function renderMarkdown(text) {
    const inline = (s) => escape(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>");
    let html = "", list = false;
    for (const line of text.split("\n")) {
      const item = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)/);
      if (item) { if (!list) { html += "<ul>"; list = true; } html += `<li>${inline(item[1])}</li>`; continue; }
      if (list) { html += "</ul>"; list = false; }
      const h = line.match(/^#{1,6}\s+(.*)/);
      if (h) html += `<p><b>${inline(h[1])}</b></p>`;
      else if (line.trim()) html += `<p>${inline(line)}</p>`;
    }
    return html + (list ? "</ul>" : "");
  }

  function add(kind, text) {
    const el = document.createElement("div");
    el.className = "tsuw-msg tsuw-" + kind;
    if (kind === "bot") el.innerHTML = renderMarkdown(text); else el.textContent = text;
    msgs.appendChild(el);
    msgs.scrollTop = msgs.scrollHeight;
    return el;
  }

  function greet() {
    msgs.innerHTML = "";
    add("bot", "გამარჯობა! მე ვარ TSU-ს AI ასისტენტი. დაგეხმარები საგნების არჩევაში, კურსების შესახებ ინფორმაციაში და სხვა.");
    const chips = document.createElement("div");
    chips.className = "tsuw-chips";
    for (const s of suggestions) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "tsuw-chip"; b.textContent = s;
      b.onclick = () => { chips.remove(); send(s); };
      chips.appendChild(b);
    }
    msgs.appendChild(chips);
  }

  async function send(message) {
    if (busy || !message) return;
    busy = true; sendBtn.disabled = true;
    const chips = q(".tsuw-chips"); if (chips) chips.remove();
    add("user", message);
    const typing = document.createElement("div");
    typing.className = "tsuw-msg tsuw-bot tsuw-typing";
    typing.innerHTML = "<span></span><span></span><span></span>";
    msgs.appendChild(typing); msgs.scrollTop = msgs.scrollHeight;
    try {
      const res = await fetch(apiBase + "/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, thread_id: threadId, student_id: studentId || null }),
      });
      const data = await res.json().catch(() => ({}));
      typing.remove();
      if (!res.ok) { add("err", typeof data.detail === "string" ? data.detail : "რაღაც შეცდომა მოხდა. სცადე თავიდან."); return; }
      threadId = data.thread_id; store.set("tsu_widget_thread", threadId);
      if (TUTOR_AGENTS.includes(data.active_agent)) {
        add("bot", "🎓 გადაგიყვანე რეპეტიტორის რეჟიმში — იქ შეგიძლია ისწავლო თემები და იმუშაო სავარჯიშოებზე.");
        tutorButton();
        openTutor();
      } else {
        add("bot", data.reply);
      }
    } catch (err) {
      typing.remove(); add("err", "სერვერთან კავშირი ვერ მოხერხდა.");
    } finally {
      busy = false; sendBtn.disabled = false; input.focus();
    }
  }

  // ---------------------------------------------------------------- tutor mode (full-page overlay)
  let overlay = null;

  function tutorButton() {
    const b = document.createElement("button");
    b.type = "button"; b.className = "tsuw-tutor-btn"; b.textContent = "რეპეტიტორის გახსნა →";
    b.onclick = () => openTutor();
    msgs.appendChild(b); msgs.scrollTop = msgs.scrollHeight;
  }

  function openTutor() {
    if (overlay || !threadId) return;
    const url = new URL(apiBase + "/tutor");
    url.searchParams.set("embed", "1");
    url.searchParams.set("thread_id", threadId);
    if (studentId) url.searchParams.set("student_id", studentId);
    url.searchParams.set("origin", location.origin);
    overlay = document.createElement("div");
    overlay.className = "tsuw-tutor";
    overlay.innerHTML = '<div class="tsuw-tutor-loading">იტვირთება რეპეტიტორი…</div>';
    const frame = document.createElement("iframe");
    frame.title = "TSU კურსების რეპეტიტორი";
    frame.src = url.toString();
    frame.onload = () => { const l = overlay && overlay.querySelector(".tsuw-tutor-loading"); if (l) l.remove(); };
    overlay.appendChild(frame);
    document.body.appendChild(overlay);
    document.documentElement.classList.add("tsuw-locked");
    toggle(false);
    requestAnimationFrame(() => requestAnimationFrame(() => overlay && overlay.classList.add("show")));
  }

  function closeTutor() {
    if (!overlay) return;
    const el = overlay; overlay = null;
    el.classList.remove("show");
    document.documentElement.classList.remove("tsuw-locked");
    setTimeout(() => el.remove(), 450);
    toggle(true);
  }

  const apiOrigin = (() => { try { return new URL(apiBase || location.href).origin; } catch { return location.origin; } })();
  window.addEventListener("message", (e) => {
    if (e.origin !== apiOrigin || !e.data || !overlay) return;
    if (e.data.type === "tsu-tutor-exit") {
      closeTutor();
      if (e.data.reply) add("bot", e.data.reply);
    } else if (e.data.type === "tsu-tutor-close") {
      closeTutor();
      add("bot", "👋 დაბრუნდი ასისტენტთან. რით დაგეხმარო?");
    }
  });

  function toggle(open) {
    const isOpen = root.classList.toggle("open", open);
    if (isOpen) {
      root.classList.add("seen"); store.set("tsu_widget_seen", "1");
      if (!msgs.childElementCount) greet();
      setTimeout(() => input.focus(), 250);
    }
  }

  q(".tsuw-fab").onclick = () => toggle();
  q(".tsuw-hint").onclick = () => toggle(true);
  q('[data-act="settings"]').onclick = () => q(".tsuw-settings").classList.toggle("show");
  q('[data-act="new"]').onclick = () => { threadId = null; store.set("tsu_widget_thread", null); greet(); };
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && root.classList.contains("open")) toggle(false); });

  input.addEventListener("input", () => { input.style.height = "42px"; input.style.height = Math.min(input.scrollHeight, 120) + "px"; });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); q(".tsuw-form").requestSubmit(); } });
  q(".tsuw-form").onsubmit = (e) => {
    e.preventDefault();
    const m = input.value.trim(); input.value = ""; input.style.height = "42px";
    send(m);
  };
})();
