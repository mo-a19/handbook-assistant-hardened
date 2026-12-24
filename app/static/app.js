"use strict";
const $ = (id) => document.getElementById(id);
let password = sessionStorage.getItem("password") ?? ""; // Gone when the tab closes.
let history = [];

async function call(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { ...options.headers, Authorization: `Bearer ${encodeURI(password)}` },
  });
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (response.ok) return body;
  const text = typeof body.detail === "string" ? body.detail : "This could not be done.";
  throw Object.assign(new Error(text), { status: response.status });
}

const make = (tag, text, className) =>
  Object.assign(document.createElement(tag), { textContent: text ?? "", className: className ?? "" });

/** Runs work once at a time, and shows a problem in the given place. */
async function busy(button, place, work) {
  button.disabled = true;
  place.textContent = "";
  try {
    await work();
  } catch (error) {
    place.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function refresh() {
  const { role, documents } = await call("/api/status");
  const admin = role === "admin";
  $("upload").hidden = !admin;
  $("documents").replaceChildren(
    ...documents.map((item) => {
      const row = make("li");
      const label = make("span", item.name);
      label.append(make("br"), make("small", item.usable ? `${item.chunks} parts` : "Add again: made with another AI model"));
      row.append(label);
      if (admin) {
        const remove = make("button", "Remove", "plain");
        remove.setAttribute("aria-label", `Remove ${item.name}`);
        remove.onclick = () => {
          if (!confirm(`Remove ${item.name}?`)) return;
          busy(remove, $("documents-error"), async () => {
            await call(`/api/documents/${encodeURIComponent(item.name)}`, { method: "DELETE" });
            await refresh();
          });
        };
        row.append(remove);
      }
      return row;
    }),
  );
  if (!documents.length) $("documents").append(make("li", "No documents yet.", "note"));
  $("login").hidden = true;
  $("app").hidden = false;
}

function show(role, text, sources = []) {
  const box = make("div", text, `message ${role}`);
  if (sources.length) {
    const details = make("details");
    const list = make("ul");
    for (const source of sources) {
      const row = make("li", `${source.document}: ${source.heading}`);
      row.title = source.preview;
      list.append(row);
    }
    details.append(make("summary", `Looked at ${sources.length} parts`), list);
    box.append(details);
  }
  $("messages").append(box);
  box.scrollIntoView({ block: "nearest" });
  return box;
}

$("login").onsubmit = (event) => {
  event.preventDefault();
  password = $("password").value;
  busy(event.submitter, $("login-error"), async () => {
    await refresh();
    sessionStorage.setItem("password", password);
    $("password").value = "";
  });
};

$("sign-out").onclick = () => {
  sessionStorage.removeItem("password");
  location.reload();
};

$("upload").onsubmit = (event) => {
  event.preventDefault();
  busy(event.submitter, $("documents-error"), async () => {
    const body = new FormData();
    for (const file of $("files").files) body.append("files", file);
    await call("/api/documents", { method: "POST", body });
    event.target.reset();
    await refresh();
  });
};

$("ask").onsubmit = (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  show("user", question);
  $("question").value = "";
  const waiting = show("assistant", "Looking…");
  busy(event.submitter, make("p"), async () => {
    try {
      const reply = await call("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
      });
      waiting.remove();
      show("assistant", reply.answer, reply.sources);
      history = [...history, { role: "user", content: question }, { role: "assistant", content: reply.answer.slice(0, 8000) }].slice(-20);
    } catch (error) {
      waiting.textContent = error.message;
      waiting.classList.add("error");
      $("question").value = question;
    }
  });
};

if (password) refresh().catch(() => sessionStorage.removeItem("password"));
