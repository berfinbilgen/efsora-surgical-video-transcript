const form = document.getElementById("config-form");
const saveBtn = document.getElementById("save-btn");
const saveStatus = document.getElementById("save-status");
const runStatus = document.getElementById("run-status");
const logEl = document.getElementById("log");
const autoscroll = document.getElementById("autoscroll");
const stopBtn = document.getElementById("stop-btn");
const runButtons = [
  document.getElementById("run-stage0"),
  document.getElementById("run-stage1"),
  document.getElementById("run-stage2"),
  document.getElementById("run-full"),
];

function collectForm() {
  const out = {};
  form.querySelectorAll("input").forEach((el) => {
    if (el.dataset.kind === "bool") {
      out[el.name] = el.checked;
    } else {
      out[el.name] = el.value;
    }
  });
  return out;
}

saveBtn.addEventListener("click", async () => {
  saveStatus.textContent = "saving...";
  try {
    const resp = await fetch("/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectForm()),
    });
    const data = await resp.json();
    saveStatus.textContent = data.ok ? "saved" : "error: " + data.error;
    saveStatus.className = "status-text " + (data.ok ? "status-ok" : "status-error");
  } catch (err) {
    saveStatus.textContent = "save failed: " + err;
    saveStatus.className = "status-text status-error";
  }
  setTimeout(() => { saveStatus.textContent = ""; }, 4000);
});

function setRunning(isRunning, label) {
  runButtons.forEach((b) => (b.disabled = isRunning));
  stopBtn.disabled = !isRunning;
  if (isRunning) {
    runStatus.textContent = "running: " + label;
    runStatus.className = "status-text status-running";
  }
}

function appendLog(line) {
  logEl.textContent += line + "\n";
  if (autoscroll.checked) {
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function startStream() {
  const es = new EventSource("/stream");
  es.onmessage = (ev) => {
    appendLog(JSON.parse(ev.data));
  };
  es.addEventListener("done", (ev) => {
    const data = JSON.parse(ev.data);
    const ok = data.return_code === 0;
    runStatus.textContent = ok ? "finished (exit 0)" : "finished (exit " + data.return_code + ")";
    runStatus.className = "status-text " + (ok ? "status-ok" : "status-error");
    setRunning(false);
    es.close();
  });
  es.onerror = () => {
    es.close();
  };
}

async function startRun(mode, label) {
  logEl.textContent = "";
  const resp = await fetch("/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
  const data = await resp.json();
  if (!data.ok) {
    runStatus.textContent = data.error || "could not start";
    runStatus.className = "status-text status-error";
    return;
  }
  setRunning(true, label);
  startStream();
}

document.getElementById("run-stage0").addEventListener("click", () => startRun("stage0", "Stage 0"));
document.getElementById("run-stage1").addEventListener("click", () => startRun("stage1", "Stage 1"));
document.getElementById("run-stage2").addEventListener("click", () => startRun("stage2", "Stage 2"));
document.getElementById("run-full").addEventListener("click", () => startRun("full", "Full pipeline"));

stopBtn.addEventListener("click", async () => {
  await fetch("/stop", { method: "POST" });
  runStatus.textContent = "stopping...";
});

// On page load, either resume watching a run still in progress, or show the
// result of the last one -- without this a refresh after a run finished
// looks identical to never having run anything at all.
(async function checkOnLoad() {
  const resp = await fetch("/status");
  const data = await resp.json();
  if (data.running) {
    setRunning(true, data.mode || "pipeline");
    startStream();
    return;
  }
  if (data.has_run) {
    logEl.textContent = data.log.join("\n") + "\n";
    if (autoscroll.checked) logEl.scrollTop = logEl.scrollHeight;
    const ok = data.return_code === 0;
    runStatus.textContent = (ok ? "finished (exit 0)" : "finished (exit " + data.return_code + ")")
      + (data.mode ? " — " + data.mode : "");
    runStatus.className = "status-text " + (ok ? "status-ok" : "status-error");
  }
})();
