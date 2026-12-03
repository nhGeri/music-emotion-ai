// Forgatható, nagyítható 3D pontfelhő – külső könyvtár nélkül (internet nélkül is működik).
// Bemenet: window.MAP = { points: [[x, y, z, cluster, title, artist]], song: [x, y, z],
//                         colors: {1: "#..."}, names: {1: "..."}, axes: ["x", "y", "z"], labels: {...} }
(function () {
  const M = window.MAP;
  const canvas = document.getElementById("c");
  const ctx = canvas.getContext("2d");
  const tip = document.getElementById("tip");
  const hidden = new Set();
  let yaw = -0.7, pitch = 0.35, zoom = 1, auto = true, t0 = performance.now();
  let drag = null, pinch = null, hover = null;

  function resize() {
    const r = canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    canvas.width = r.width * d; canvas.height = r.height * d;
    ctx.setTransform(d, 0, 0, d, 0, 0);
  }

  function project(p, w, h) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = p[0] * cy - p[2] * sy, z1 = p[0] * sy + p[2] * cy;
    const y2 = p[1] * cp - z1 * sp, z2 = p[1] * sp + z1 * cp;
    const scale = Math.min(w, h) * 0.34 * zoom, persp = 5 / (5 + z2);
    return { x: w / 2 + x1 * scale * persp, y: h / 2 - y2 * scale * persp, z: z2, s: persp };
  }

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (auto && !drag) yaw += 0.0025;
    ctx.clearRect(0, 0, w, h);

    // Doboz élei és tengelyfeliratok
    const c = [-1, 1], edges = [];
    for (const a of c) for (const b of c) {
      edges.push([[-1, a, b], [1, a, b]], [[a, -1, b], [a, 1, b]], [[a, b, -1], [a, b, 1]]);
    }
    ctx.strokeStyle = "rgba(239,238,232,0.08)"; ctx.lineWidth = 1;
    for (const [p, q] of edges) {
      const A = project(p, w, h), B = project(q, w, h);
      ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(239,238,232,0.22)";
    const ends = [[[-1, -1, -1], [1, -1, -1]], [[-1, -1, -1], [-1, 1, -1]], [[-1, -1, -1], [-1, -1, 1]]];
    ends.forEach(([p, q], i) => {
      const A = project(p, w, h), B = project(q, w, h);
      ctx.beginPath(); ctx.moveTo(A.x, A.y); ctx.lineTo(B.x, B.y); ctx.stroke();
      ctx.font = "600 10px JetBrains Mono, Consolas, monospace"; ctx.fillStyle = "#8d8c86";
      ctx.fillText(M.axes[i].toUpperCase(), B.x + 6, B.y + 4);
    });

    // Pontok mélység szerint rendezve (a hátsók rajzolódnak előbb)
    const items = [];
    for (const p of M.points) {
      if (hidden.has(p[3])) continue;
      const P = project(p, w, h);
      items.push([P, p]);
    }
    items.sort((a, b) => b[0].z - a[0].z);
    for (const [P, p] of items) {
      const r = Math.max(1.6, 3.1 * P.s * Math.sqrt(zoom));
      ctx.globalAlpha = Math.max(0.25, Math.min(0.95, 0.55 + (1 - P.z) * 0.25));
      ctx.fillStyle = M.colors[p[3]];
      ctx.beginPath(); ctx.arc(P.x, P.y, r, 0, Math.PI * 2); ctx.fill();
      P.data = p;
    }
    ctx.globalAlpha = 1;

    // A feltöltött dal: lime pont pulzáló gyűrűvel
    if (M.song) {
      const S = project(M.song, w, h), pulse = ((performance.now() - t0) / 1400) % 1;
      ctx.strokeStyle = `rgba(212,255,58,${0.6 * (1 - pulse)})`; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(S.x, S.y, 8 + pulse * 22, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = "rgba(212,255,58,0.75)";
      ctx.beginPath(); ctx.arc(S.x, S.y, 11, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#d4ff3a"; ctx.beginPath(); ctx.arc(S.x, S.y, 5.5, 0, Math.PI * 2); ctx.fill();
      ctx.font = "600 13px Space Grotesk, Segoe UI, sans-serif"; ctx.fillStyle = "#efeee8";
      ctx.fillText(M.labels.song, S.x + 16, S.y - 12);
    }

    // Rámutatás: a legközelebbi pont adatai
    hover = null;
    if (pointer) {
      let best = 14 * 14;
      for (const [P] of items) {
        const d = (P.x - pointer.x) ** 2 + (P.y - pointer.y) ** 2;
        if (d < best) { best = d; hover = P; }
      }
    }
    if (hover) {
      const p = hover.data;
      ctx.strokeStyle = "#efeee8"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(hover.x, hover.y, 7, 0, Math.PI * 2); ctx.stroke();
      tip.style.display = "block";
      tip.innerHTML = `<b></b><span></span><i></i>`;
      tip.querySelector("b").textContent = p[4];
      tip.querySelector("span").textContent = p[5];
      tip.querySelector("i").textContent = M.names[p[3]];
      tip.querySelector("i").style.color = M.colors[p[3]];
      const x = Math.min(hover.x + 14, w - tip.offsetWidth - 6);
      tip.style.left = x + "px"; tip.style.top = Math.max(6, hover.y - tip.offsetHeight - 10) + "px";
    } else {
      tip.style.display = "none";
    }
    requestAnimationFrame(draw);
  }

  let pointer = null;
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.clientX, y: e.clientY, yaw, pitch };
    auto = false; document.getElementById("spin").classList.remove("on");
  });
  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect();
    pointer = { x: e.clientX - r.left, y: e.clientY - r.top };
    if (drag && !pinch) {
      yaw = drag.yaw + (e.clientX - drag.x) * 0.008;
      pitch = Math.max(-1.4, Math.min(1.4, drag.pitch + (e.clientY - drag.y) * 0.008));
    }
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("pointerleave", () => { pointer = null; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoom = Math.max(0.5, Math.min(4, zoom * Math.exp(-e.deltaY * 0.0012)));
  }, { passive: false });
  // Két ujjas nagyítás telefonon
  canvas.addEventListener("touchmove", (e) => {
    if (e.touches.length !== 2) return;
    e.preventDefault();
    const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
    if (pinch) zoom = Math.max(0.5, Math.min(4, pinch.zoom * d / pinch.d)); else pinch = { d, zoom };
  }, { passive: false });
  canvas.addEventListener("touchend", () => { pinch = null; });
  canvas.addEventListener("dblclick", () => { yaw = -0.7; pitch = 0.35; zoom = 1; });

  document.getElementById("spin").addEventListener("click", (e) => { auto = !auto; e.currentTarget.classList.toggle("on", auto); });
  document.getElementById("reset").addEventListener("click", () => { yaw = -0.7; pitch = 0.35; zoom = 1; });
  document.getElementById("zin").addEventListener("click", () => { zoom = Math.min(4, zoom * 1.25); });
  document.getElementById("zout").addEventListener("click", () => { zoom = Math.max(0.5, zoom / 1.25); });
  document.querySelectorAll(".legend button").forEach((b) => b.addEventListener("click", () => {
    const k = Number(b.dataset.k);
    if (hidden.has(k)) hidden.delete(k); else hidden.add(k);
    b.classList.toggle("off", hidden.has(k));
  }));

  window.addEventListener("resize", resize);
  resize();
  requestAnimationFrame(draw);
})();
