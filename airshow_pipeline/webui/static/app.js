let activeJobId = null;
let promptsCache = { cn: "", en: "", skills: [] };
let currentGalleryItem = null;
let viewMode = "ba";

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

async function refreshSystem() {
  try {
    const r = await fetch("/api/system");
    const d = await r.json();
    const g = d.gpu || {};
    const vendor = g.vendor ? `[${g.vendor}] ` : "";
    document.getElementById("gpuName").textContent = g.available ? `${vendor}${g.name}` : `CPU 模式 (${g.name || "SIMD"})`;
    document.getElementById("gpuVram").textContent = g.backend === "cuda" || g.backend === "rocm"
      ? `${g.used_mb} / ${g.total_mb} MB (上限 ${d.dynamic_vram_cap_mb} MB)`
      : (g.backend === "opencl" ? `OpenCL 共享显存 ${g.total_mb} MB` : "CPU 内存计算");
    document.getElementById("hostRam").textContent = `${d.ram_avail_gb} / ${d.ram_total_gb} GB 可用`;
    document.getElementById("iccInfo").textContent = d.icc_bytes === 3144 ? `sRGB 3144B · ${d.camera_profiles_count || 12}相机库` : `${d.icc_bytes}B`;
  } catch (e) {}
}

async function loadPrompts() {
  try {
    const r = await fetch("/api/prompts");
    promptsCache = await r.json();
    document.getElementById("promptBox").value = promptsCache.cn || "";
    const bar = document.getElementById("skillsBar");
    bar.innerHTML = (promptsCache.skills || []).map((s) => `<span class="skill-pill">${s}</span>`).join("");
  } catch (e) {}
}

function showPrompt(lang) {
  const txt = promptsCache[lang] || "";
  document.getElementById("promptBox").value = txt;
  if (navigator.clipboard && txt) {
    navigator.clipboard.writeText(txt).catch(() => {});
  }
}
document.getElementById("btnCopyCn").onclick = () => { showPrompt("cn"); alert("已复制中文完整 Prompt！"); };
document.getElementById("btnCopyEn").onclick = () => { showPrompt("en"); alert("Copied English Prompt!"); };

async function startJob(url, payload) {
  const r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const d = await r.json();
  if (!r.ok) {
    alert(d.detail || "启动失败");
    return;
  }
  activeJobId = d.id;
  pollJob();
}

async function pollJob() {
  if (!activeJobId) return;
  try {
    const r = await fetch(`/api/jobs/${activeJobId}`);
    const j = await r.json();
    const pct = j.total > 0 ? Math.min(100, Math.round((j.done / j.total) * 100)) : (j.status === "done" ? 100 : 8);
    document.getElementById("jobTitle").textContent = `${j.kind.toUpperCase()} — ${j.status}`;
    document.getElementById("jobPct").textContent = `${pct}% (${j.done}/${j.total})`;
    document.getElementById("jobFill").style.width = `${pct}%`;
    document.getElementById("jobMeta").textContent = j.message || "";
    const lines = (j.logs || []).slice(-120);
    if (j.result) lines.push("\n=== RESULT ===\n" + JSON.stringify(j.result, null, 2));
    const box = document.getElementById("logBox");
    box.textContent = lines.join("\n");
    box.scrollTop = box.scrollHeight;
    if (j.status === "running") {
      setTimeout(pollJob, 1000);
    } else {
      refreshSystem();
    }
  } catch (e) {
    setTimeout(pollJob, 2000);
  }
}

document.getElementById("btnScan").onclick = () => {
  const dirs = document.getElementById("inDirs").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  startJob("/api/scan", { input_dirs: dirs, work_dir: document.getElementById("workDir").value.trim(), make_sheets: true });
};

document.getElementById("btnAutoRoute").onclick = () => {
  const wd = document.getElementById("workDir").value.trim().replace(/[\\/]+$/, "");
  startJob("/api/auto-route", {
    scan_index: `${wd}/scan_index.json`,
    keep_ratio: 0.333,
    heroes_only: true,
    style_mode: document.getElementById("styleSel").value,
    out_recipes_json: document.getElementById("recipesPath").value.trim(),
  });
};

document.getElementById("btnRender").onclick = () => {
  const dirs = document.getElementById("inDirs").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  startJob("/api/render", {
    recipes_path: document.getElementById("recipesPath").value.trim(),
    output_dir: document.getElementById("outDir").value.trim(),
    raw_dirs: dirs,
    engine: document.getElementById("engineSel").value,
    style_mode: document.getElementById("styleSel").value,
    export_dng: document.getElementById("chkDng").checked,
    export_ba: document.getElementById("chkBa").checked,
    sequential_io: document.getElementById("chkHdd").checked,
  });
};

document.getElementById("btnAudit").onclick = () => {
  startJob("/api/audit", { output_dir: document.getElementById("outDir").value.trim() });
};

document.getElementById("btnSaveJson").onclick = async () => {
  const status = document.getElementById("jsonStatus");
  try {
    const obj = JSON.parse(document.getElementById("jsonPasteBox").value);
    const p = document.getElementById("jsonSavePath").value.trim();
    const r = await fetch("/api/save-json", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: p, content: obj }),
    });
    const d = await r.json();
    status.textContent = r.ok ? `已保存至 ${d.path}` : (d.detail || "保存失败");
  } catch (e) {
    status.textContent = "JSON 格式错误: " + e.message;
  }
};

document.getElementById("btnLoadGal").onclick = async () => {
  const dir = document.getElementById("galDir").value.trim();
  const r = await fetch(`/api/gallery?output_dir=${encodeURIComponent(dir)}`);
  const d = await r.json();
  document.getElementById("galCounts").textContent = `JPG: ${d.counts.jpg} | BA: ${d.counts.ba} | DNG: ${d.counts.dng}`;
  const list = document.getElementById("galList");
  list.innerHTML = "";
  (d.items || []).forEach((it) => {
    const div = document.createElement("div");
    div.className = "gal-item";
    const a = it.audit;
    const tag = a ? `RB:${a.rb_hp_p99} P:${a.purple_p99} TW:${a.true_white_pct}%` : (it.dng_path ? "DNG ✓" : "");
    div.innerHTML = `<div>${it.filename}</div><div class="tags">${tag}</div>`;
    div.onclick = () => {
      document.querySelectorAll(".gal-item").forEach((x) => x.classList.remove("active"));
      div.classList.add("active");
      currentGalleryItem = it;
      renderViewer();
    };
    list.appendChild(div);
  });
};

function renderViewer() {
  if (!currentGalleryItem) return;
  const img = document.getElementById("viewImg");
  const target = (viewMode === "ba" && currentGalleryItem.ba_path) ? currentGalleryItem.ba_path : currentGalleryItem.jpg_path;
  img.src = `/api/image?path=${encodeURIComponent(target)}&t=${Date.now()}`;
  document.getElementById("viewTitle").textContent = `${currentGalleryItem.filename} [${viewMode.toUpperCase()}]`;
  const a = currentGalleryItem.audit;
  document.getElementById("auditStrip").textContent = a
    ? `尺寸 ${a.width}x${a.height} (${a.jpg_mb}MB) | ICC ${a.icc_bytes}B | Exif sRGB:${a.exif_srgb} | TW:${a.true_white_pct}% | RB99:${a.rb_hp_p99} P99:${a.purple_p99} G99:${a.green_p99} | DNG:${currentGalleryItem.dng_path ? "✓" : "—"}`
    : `DNG: ${currentGalleryItem.dng_path ? "✓" : "—"}`;
}
document.getElementById("btnModeBa").onclick = () => { viewMode = "ba"; renderViewer(); };
document.getElementById("btnModeJpg").onclick = () => { viewMode = "jpg"; renderViewer(); };

const viewImg = document.getElementById("viewImg");
const loupe = document.getElementById("loupe");
let loupeOn = false;
viewImg.onclick = () => {
  loupeOn = !loupeOn;
  loupe.classList.toggle("hidden", !loupeOn);
};
viewImg.onmousemove = (e) => {
  if (!loupeOn || !viewImg.src) return;
  const rect = viewImg.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const zoom = 2.5;
  loupe.style.left = `${Math.min(rect.width - 220, Math.max(0, x + 16))}px`;
  loupe.style.top = `${Math.min(rect.height - 220, Math.max(0, y - 110))}px`;
  loupe.style.backgroundImage = `url("${viewImg.src}")`;
  loupe.style.backgroundSize = `${rect.width * zoom}px ${rect.height * zoom}px`;
  loupe.style.backgroundPosition = `${-(x * zoom - 110)}px ${-(y * zoom - 110)}px`;
};

refreshSystem();
loadPrompts();
setInterval(refreshSystem, 5000);
