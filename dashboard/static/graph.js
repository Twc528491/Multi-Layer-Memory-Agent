/* Interactive Memory Knowledge Graph Explorer + Client-side Trie Prefix Search */

window.MemoryGraphExplorer = (() => {
  const EDGE_COLORS = {
    about: "#52525b",
    relation: "#06b6d4",
    similar: "#818cf8",
    fixed_by: "#10b981",
    derived_from: "#f59e0b",
  };

  const NODE_COLORS = {
    experience_success: "#10b981",
    experience_fail: "#f43f5e",
    rule: "#f59e0b",
    concept: "#06b6d4",
  };

  class ClientTrie {
    constructor() {
      this.root = { children: {}, nodeIds: new Set(), terms: [] };
    }
    insert(term, nodeIds) {
      let cur = this.root;
      const clean = String(term || "").toLowerCase().trim();
      if (!clean) return;
      for (const ch of clean) {
        if (!cur.children[ch]) {
          cur.children[ch] = { children: {}, nodeIds: new Set(), terms: [] };
        }
        cur = cur.children[ch];
        for (const nid of nodeIds) cur.nodeIds.add(nid);
      }
      cur.terms.push(clean);
    }
    searchPrefix(prefix) {
      const clean = String(prefix || "").toLowerCase().trim();
      if (!clean) return { path: [], matchedTerms: [], directNodeIds: new Set() };
      let cur = this.root;
      const path = [];
      for (const ch of clean) {
        if (!cur.children[ch]) {
          return { path, matchedTerms: [], directNodeIds: new Set(), brokenAt: ch };
        }
        path.push(ch);
        cur = cur.children[ch];
      }
      const matchedTerms = [];
      const stack = [cur];
      while (stack.length && matchedTerms.length < 18) {
        const node = stack.pop();
        for (const t of node.terms) {
          matchedTerms.push(t);
          if (matchedTerms.length >= 18) break;
        }
        for (const key of Object.keys(node.children).sort().reverse()) {
          stack.push(node.children[key]);
        }
      }
      matchedTerms.sort();
      return { path, matchedTerms, directNodeIds: new Set(cur.nodeIds) };
    }
  }

  class GraphController {
    constructor(canvas, wrapEl, tooltipEl, onSelectNode, onStatsChange) {
      this.canvas = canvas;
      this.wrap = wrapEl;
      this.tooltip = tooltipEl;
      this.ctx = canvas.getContext("2d");
      this.onSelectNode = onSelectNode;
      this.onStatsChange = onStatsChange;

      this.nodes = [];
      this.nodeMap = new Map();
      this.edges = [];
      this.trie = new ClientTrie();

      this.preset = "core";
      this.activeEdges = new Set(["about", "relation", "similar", "fixed_by", "derived_from"]);
      this.activeKinds = new Set(["experience_success", "experience_fail", "rule", "concept"]);
      this.minWeight = 1.0;
      this.hideWeakPeripheralRelations = true;
      this.hideOrphanConcepts = true;
      this.showLabels = true;
      this.selectedId = null;
      this.hoverId = null;

      // Trie highlight state
      this.trieDirectIds = new Set();
      this.trieHop1Ids = new Set();
      this.trieHop2Ids = new Set();
      this.hasTrieQuery = false;

      // Camera & interaction
      this.cam = { x: 0, y: 0, scale: 1 };
      this.draggingNode = null;
      this.panning = false;
      this.lastMouse = { x: 0, y: 0 };
      this.dragMoved = false;
      this.rafId = null;
      this._visibleNodes = [];
      this._visibleEdges = [];

      this._bindEvents();
      this._resizeObserver = new ResizeObserver(() => this.resize());
      this._resizeObserver.observe(this.wrap);
      this.resize();
    }

    resize() {
      const rect = this.wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(320, Math.floor(rect.height));
      this.canvas.width = w * dpr;
      this.canvas.height = h * dpr;
      this.width = w;
      this.height = h;
      this.dpr = dpr;
      this.draw();
    }

    setData(memoryData) {
      const rawNodes = (memoryData.graph && memoryData.graph.nodes) || [];
      const rawEdges = (memoryData.graph && memoryData.graph.edges) || [];
      const vocab = memoryData.trie_vocabulary || [];

      this.trie = new ClientTrie();
      for (const item of vocab) {
        this.trie.insert(item.term, item.node_ids || []);
      }

      this.nodes = [];
      this.nodeMap.clear();

      const rules = [];
      const exps = [];
      const concepts = [];
      rawNodes.forEach((n) => {
        if (n.kind === "rule") rules.push(n);
        else if (n.kind === "experience") exps.push(n);
        else concepts.push(n);
      });

      // Group experiences by major_category into angular sectors
      exps.sort((a, b) => {
        const ca = a.major_category || "";
        const cb = b.major_category || "";
        if (ca !== cb) return ca.localeCompare(cb);
        return String(a.id).localeCompare(String(b.id));
      });

      const makeNode = (n, x, y, targetR) => {
        const radius =
          n.kind === "rule"
            ? 14
            : n.kind === "experience"
            ? 10.5
            : Math.min(10.5, 5.2 + Math.sqrt(n.degree || 1) * 1.0);
        const obj = { ...n, x, y, vx: 0, vy: 0, radius, targetR };
        this.nodes.push(obj);
        this.nodeMap.set(obj.id, obj);
      };

      rules.forEach((n, i) => {
        const angle = (i / Math.max(1, rules.length)) * Math.PI * 2;
        const r = rules.length === 1 ? 0 : 38;
        makeNode(n, Math.cos(angle) * r, Math.sin(angle) * r, r);
      });

      exps.forEach((n, i) => {
        const angle = (i / Math.max(1, exps.length)) * Math.PI * 2 - Math.PI / 2;
        const r = 165 + ((i % 2) * 18 - 9);
        makeNode(n, Math.cos(angle) * r, Math.sin(angle) * r, 165);
      });

      // Initial concept placement on outer ring near centroid of connected experiences/rules
      concepts.forEach((n, i) => {
        let sx = 0, sy = 0, cnt = 0;
        for (const e of rawEdges) {
          const otherId = e.src === n.id ? e.dst : e.dst === n.id ? e.src : null;
          if (otherId && this.nodeMap.has(otherId)) {
            const o = this.nodeMap.get(otherId);
            sx += o.x;
            sy += o.y;
            cnt += 1;
          }
        }
        let angle;
        if (cnt > 0) {
          angle = Math.atan2(sy / cnt, sx / cnt) + ((i % 5) - 2) * 0.08;
        } else {
          angle = (i / Math.max(1, concepts.length)) * Math.PI * 2;
        }
        const r = 300 + ((i % 3) - 1) * 26;
        makeNode(n, Math.cos(angle) * r, Math.sin(angle) * r, 300);
      });

      this.edges = rawEdges.filter((e) => this.nodeMap.has(e.src) && this.nodeMap.has(e.dst));
      this.selectedId = null;
      this.hoverId = null;

      // Synchronous warm-up ticks so graph starts settled & collision-free
      for (let t = 0; t < 140; t++) {
        this._tickPhysics(0.11 * Math.max(0.15, 1 - t / 150));
      }

      this.applyTrieQuery("");
      this.applyPreset(this.preset, true);
      this.fitView();
    }

    applyPreset(presetName, skipDraw = false) {
      this.preset = presetName || "core";
      if (this.preset === "core") {
        this.activeEdges = new Set(["about", "relation", "similar", "fixed_by", "derived_from"]);
        this.activeKinds = new Set(["experience_success", "experience_fail", "rule", "concept"]);
        this.minWeight = 1.0;
        this.hideWeakPeripheralRelations = true;
        this.hideOrphanConcepts = true;
      } else if (this.preset === "rules") {
        this.activeEdges = new Set(["derived_from", "fixed_by", "similar"]);
        this.activeKinds = new Set(["rule", "experience_success", "experience_fail"]);
        this.minWeight = 1.0;
        this.hideWeakPeripheralRelations = false;
        this.hideOrphanConcepts = true;
      } else if (this.preset === "locations") {
        const hasStrongRel = this.edges.some((e) => e.type === "relation" && e.weight >= 2);
        this.activeEdges = new Set(["relation"]);
        this.activeKinds = new Set(["concept"]);
        this.minWeight = hasStrongRel ? 2.0 : 1.0;
        this.hideWeakPeripheralRelations = false;
        this.hideOrphanConcepts = true;
      } else {
        this.activeEdges = new Set(["about", "relation", "similar", "fixed_by", "derived_from"]);
        this.activeKinds = new Set(["experience_success", "experience_fail", "rule", "concept"]);
        this.minWeight = 1.0;
        this.hideWeakPeripheralRelations = false;
        this.hideOrphanConcepts = false;
      }
      if (!skipDraw) {
        this.draw();
        this.fitView();
      }
    }

    setFilters({ edgeTypes, nodeKinds, minWeight, showLabels }) {
      if (edgeTypes) this.activeEdges = edgeTypes;
      if (nodeKinds) this.activeKinds = nodeKinds;
      if (minWeight !== undefined) this.minWeight = minWeight;
      if (showLabels !== undefined) this.showLabels = showLabels;
      this.hideWeakPeripheralRelations = false;
      this.draw();
    }

    zoomBy(factor) {
      this.cam.scale = Math.max(0.22, Math.min(3.8, this.cam.scale * factor));
      this.draw();
    }

    selectNode(nodeId) {
      this.selectedId = nodeId;
      if (nodeId && this.nodeMap.has(nodeId)) {
        const n = this.nodeMap.get(nodeId);
        const sx = n.x * this.cam.scale + this.width / 2 + this.cam.x;
        const sy = n.y * this.cam.scale + this.height / 2 + this.cam.y;
        if (sx < 50 || sx > this.width - 50 || sy < 50 || sy > this.height - 50) {
          this.cam.x = -n.x * this.cam.scale;
          this.cam.y = -n.y * this.cam.scale;
        }
      }
      this.draw();
      if (this.onSelectNode) this.onSelectNode(nodeId);
    }

    applyTrieQuery(prefix) {
      const clean = String(prefix || "").trim();
      if (!clean) {
        this.hasTrieQuery = false;
        this.trieDirectIds.clear();
        this.trieHop1Ids.clear();
        this.trieHop2Ids.clear();
        this.draw();
        return { path: [], matchedTerms: [], directNodeIds: [] };
      }

      this.hasTrieQuery = true;
      const res = this.trie.searchPrefix(clean);
      this.trieDirectIds = res.directNodeIds;
      this.trieHop1Ids = new Set();
      this.trieHop2Ids = new Set();

      for (const e of this.edges) {
        if (this.trieDirectIds.has(e.src) && !this.trieDirectIds.has(e.dst)) {
          this.trieHop1Ids.add(e.dst);
        }
        if (this.trieDirectIds.has(e.dst) && !this.trieDirectIds.has(e.src)) {
          this.trieHop1Ids.add(e.src);
        }
      }
      for (const e of this.edges) {
        if (e.type === "about") continue;
        if (this.trieHop1Ids.has(e.src) && !this.trieDirectIds.has(e.dst) && !this.trieHop1Ids.has(e.dst)) {
          this.trieHop2Ids.add(e.dst);
        }
        if (this.trieHop1Ids.has(e.dst) && !this.trieDirectIds.has(e.src) && !this.trieHop1Ids.has(e.src)) {
          this.trieHop2Ids.add(e.src);
        }
      }

      this.draw();
      return {
        path: res.path,
        matchedTerms: res.matchedTerms,
        directNodeIds: Array.from(this.trieDirectIds),
        brokenAt: res.brokenAt,
      };
    }

    runSimulation(steps = 140) {
      this._simTicksLeft = steps;
      if (this.rafId) cancelAnimationFrame(this.rafId);

      const stepLoop = () => {
        if (this._simTicksLeft > 0) {
          this._tickPhysics(0.09 * Math.max(0.15, this._simTicksLeft / steps));
          this._simTicksLeft -= 1;
          this.draw();
          this.rafId = requestAnimationFrame(stepLoop);
        } else {
          this.rafId = null;
          this.draw();
        }
      };
      this.rafId = requestAnimationFrame(stepLoop);
    }

    _tickPhysics(strength) {
      const nodes = this.nodes;
      const n = nodes.length;
      if (!n) return;

      // Repulsion + collision avoidance
      for (let i = 0; i < n; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < n; j++) {
          const b = nodes[j];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let dist2 = dx * dx + dy * dy;
          if (dist2 < 9) {
            dx = (i % 2 === 0 ? 1 : -1) * 3;
            dy = (j % 2 === 0 ? 1 : -1) * 3;
            dist2 = dx * dx + dy * dy;
          }
          if (dist2 > 220000) continue;
          const dist = Math.sqrt(dist2);
          const minDist = a.radius + b.radius + 16;
          let rep = (1650 / dist2) * strength;
          if (dist < minDist) {
            rep += (minDist - dist) * 0.45;
          }
          const fx = (dx / dist) * rep;
          const fy = (dy / dist) * rep;
          a.vx -= fx;
          a.vy -= fy;
          b.vx += fx;
          b.vy += fy;
        }
      }

      // Edge springs
      for (const e of this.edges) {
        const src = this.nodeMap.get(e.src);
        const dst = this.nodeMap.get(e.dst);
        if (!src || !dst) continue;
        const dx = dst.x - src.x;
        const dy = dst.y - src.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const targetLen = e.type === "relation" ? 110 : e.type === "about" ? 115 : 85;
        const k = e.type === "about" ? 0.035 : 0.075;
        const pull = (dist - targetLen) * k * strength;
        const fx = (dx / dist) * pull;
        const fy = (dy / dist) * pull;
        src.vx += fx;
        src.vy += fy;
        dst.vx -= fx;
        dst.vy -= fy;
      }

      // Mild radial layer restraint keeps core/middle/outer separation tidy
      for (const nd of nodes) {
        if (nd === this.draggingNode) {
          nd.vx = 0;
          nd.vy = 0;
          continue;
        }
        const curR = Math.sqrt(nd.x * nd.x + nd.y * nd.y) || 1;
        const radialDiff = (nd.targetR || 180) - curR;
        const radialPull = radialDiff * 0.03 * strength;
        nd.vx = (nd.vx + (nd.x / curR) * radialPull) * 0.78;
        nd.vy = (nd.vy + (nd.y / curR) * radialPull) * 0.78;
        nd.x += Math.max(-16, Math.min(16, nd.vx));
        nd.y += Math.max(-16, Math.min(16, nd.vy));
      }
    }

    _computeVisibleElements() {
      const visibleEdges = [];
      const connectedIds = new Set();

      // Identify concepts touched directly by experience/rule `about` edges (for Core preset)
      const coreConceptIds = new Set();
      if (this.hideWeakPeripheralRelations) {
        for (const e of this.edges) {
          if (e.type === "about") {
            coreConceptIds.add(e.src);
            coreConceptIds.add(e.dst);
          } else if (e.type === "relation" && e.weight >= 2) {
            coreConceptIds.add(e.src);
            coreConceptIds.add(e.dst);
          }
        }
      }

      for (const e of this.edges) {
        if (!this.activeEdges.has(e.type)) continue;
        if (e.type === "relation" && e.weight < this.minWeight) continue;
        if (e.type !== "relation" && this.minWeight > 1 && e.weight < this.minWeight) continue;
        if (this.hideWeakPeripheralRelations && e.type === "relation" && e.weight < 2) {
          // Keep w=1 relation only if Trie explicitly matched one end
          const trieMatch = this.hasTrieQuery && (this.trieDirectIds.has(e.src) || this.trieDirectIds.has(e.dst));
          if (!trieMatch) continue;
        }
        const src = this.nodeMap.get(e.src);
        const dst = this.nodeMap.get(e.dst);
        if (!src || !dst) continue;
        if (!this.activeKinds.has(src.sub_kind) || !this.activeKinds.has(dst.sub_kind)) continue;
        if (this.hideWeakPeripheralRelations) {
          if (src.kind === "concept" && !coreConceptIds.has(src.id) && !(this.hasTrieQuery && this.trieDirectIds.has(src.id))) continue;
          if (dst.kind === "concept" && !coreConceptIds.has(dst.id) && !(this.hasTrieQuery && this.trieDirectIds.has(dst.id))) continue;
        }
        visibleEdges.push(e);
        connectedIds.add(e.src);
        connectedIds.add(e.dst);
      }

      const visibleNodes = this.nodes.filter((n) => {
        if (!this.activeKinds.has(n.sub_kind)) return false;
        if (this.selectedId === n.id || (this.hasTrieQuery && this.trieDirectIds.has(n.id))) return true;
        if (this.hideOrphanConcepts && n.kind === "concept" && !connectedIds.has(n.id)) return false;
        return true;
      });

      this._visibleNodes = visibleNodes;
      this._visibleEdges = visibleEdges;
      if (this.onStatsChange) {
        this.onStatsChange(visibleNodes.length, this.nodes.length, visibleEdges.length, this.edges.length);
      }
      return { visibleNodes, visibleEdges };
    }

    fitView() {
      const { visibleNodes } = this._computeVisibleElements();
      const target = visibleNodes.length ? visibleNodes : this.nodes;
      if (!target.length) return;
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const n of target) {
        if (n.x < minX) minX = n.x;
        if (n.x > maxX) maxX = n.x;
        if (n.y < minY) minY = n.y;
        if (n.y > maxY) maxY = n.y;
      }
      const spanX = Math.max(140, maxX - minX + 100);
      const spanY = Math.max(140, maxY - minY + 100);
      const scale = Math.min(1.5, Math.max(0.35, Math.min((this.width || 700) / spanX, (this.height || 560) / spanY)));
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      this.cam.scale = scale;
      this.cam.x = -cx * scale;
      this.cam.y = -cy * scale;
      this.draw();
    }

    _screenToWorld(sx, sy) {
      return {
        x: (sx - this.width / 2 - this.cam.x) / this.cam.scale,
        y: (sy - this.height / 2 - this.cam.y) / this.cam.scale,
      };
    }

    _findNodeAt(sx, sy) {
      const pt = this._screenToWorld(sx, sy);
      const list = this._visibleNodes.length ? this._visibleNodes : this.nodes;
      for (let i = list.length - 1; i >= 0; i--) {
        const n = list[i];
        const dx = pt.x - n.x;
        const dy = pt.y - n.y;
        const hitR = n.radius + 6 / this.cam.scale;
        if (dx * dx + dy * dy <= hitR * hitR) return n;
      }
      return null;
    }

    _bindEvents() {
      this.canvas.addEventListener("mousedown", (ev) => {
        const rect = this.canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        this.lastMouse = { x: sx, y: sy };
        this.dragMoved = false;
        const hit = this._findNodeAt(sx, sy);
        if (hit) {
          this.draggingNode = hit;
        } else {
          this.panning = true;
        }
      });

      window.addEventListener("mousemove", (ev) => {
        if (!this.canvas.isConnected) return;
        const rect = this.canvas.getBoundingClientRect();
        const sx = ev.clientX - rect.left;
        const sy = ev.clientY - rect.top;
        if (this.draggingNode) {
          const dx = (sx - this.lastMouse.x) / this.cam.scale;
          const dy = (sy - this.lastMouse.y) / this.cam.scale;
          if (Math.abs(dx) + Math.abs(dy) > 0.5) this.dragMoved = true;
          this.draggingNode.x += dx;
          this.draggingNode.y += dy;
          this.lastMouse = { x: sx, y: sy };
          this.draw();
          return;
        }
        if (this.panning) {
          const dx = sx - this.lastMouse.x;
          const dy = sy - this.lastMouse.y;
          if (Math.abs(dx) + Math.abs(dy) > 1) this.dragMoved = true;
          this.cam.x += dx;
          this.cam.y += dy;
          this.lastMouse = { x: sx, y: sy };
          this.draw();
          return;
        }
        if (sx >= 0 && sy >= 0 && sx <= this.width && sy <= this.height) {
          const hit = this._findNodeAt(sx, sy);
          const nextHover = hit ? hit.id : null;
          if (nextHover !== this.hoverId) {
            this.hoverId = nextHover;
            this.draw();
          }
          if (hit && this.tooltip) {
            this.tooltip.innerHTML = `
              <strong>${hit.label}</strong><br/>
              <span class="muted">kind=${hit.kind} · deg=${hit.degree} · wdeg=${hit.weighted_degree}</span>
              ${hit.importance !== null ? `<br/>importance: <b>${hit.importance.toFixed(4)}</b>` : ""}
            `;
            this.tooltip.style.left = `${Math.min(this.width - 230, sx + 14)}px`;
            this.tooltip.style.top = `${Math.min(this.height - 80, sy + 14)}px`;
            this.tooltip.classList.remove("hidden");
          } else if (this.tooltip) {
            this.tooltip.classList.add("hidden");
          }
        }
      });

      window.addEventListener("mouseup", (ev) => {
        if (this.draggingNode && !this.dragMoved) {
          this.selectNode(this.draggingNode.id);
        } else if (this.panning && !this.dragMoved) {
          const rect = this.canvas.getBoundingClientRect();
          const hit = this._findNodeAt(ev.clientX - rect.left, ev.clientY - rect.top);
          if (!hit && this.selectedId) {
            this.selectNode(null);
          }
        }
        this.draggingNode = null;
        this.panning = false;
      });

      this.canvas.addEventListener(
        "wheel",
        (ev) => {
          ev.preventDefault();
          const rect = this.canvas.getBoundingClientRect();
          const sx = ev.clientX - rect.left;
          const sy = ev.clientY - rect.top;
          const before = this._screenToWorld(sx, sy);
          const factor = ev.deltaY < 0 ? 1.12 : 0.89;
          this.cam.scale = Math.max(0.22, Math.min(3.8, this.cam.scale * factor));
          this.cam.x = sx - this.width / 2 - before.x * this.cam.scale;
          this.cam.y = sy - this.height / 2 - before.y * this.cam.scale;
          this.draw();
        },
        { passive: false }
      );
    }

    draw() {
      const ctx = this.ctx;
      if (!ctx || !this.width || !this.height) return;

      const { visibleNodes, visibleEdges } = this._computeVisibleElements();

      ctx.save();
      ctx.scale(this.dpr, this.dpr);
      ctx.clearRect(0, 0, this.width, this.height);

      ctx.translate(this.width / 2 + this.cam.x, this.height / 2 + this.cam.y);
      ctx.scale(this.cam.scale, this.cam.scale);

      const focusId = this.selectedId || this.hoverId;
      const focusNeighbors = new Set();
      if (focusId) {
        focusNeighbors.add(focusId);
        for (const e of visibleEdges) {
          if (e.src === focusId) focusNeighbors.add(e.dst);
          if (e.dst === focusId) focusNeighbors.add(e.src);
        }
      }

      const isHighlighted = (id) => {
        if (focusId) return focusNeighbors.has(id);
        if (this.hasTrieQuery) {
          return this.trieDirectIds.has(id) || this.trieHop1Ids.has(id) || this.trieHop2Ids.has(id);
        }
        return true;
      };

      // Draw curved edges
      for (const e of visibleEdges) {
        const src = this.nodeMap.get(e.src);
        const dst = this.nodeMap.get(e.dst);
        if (!src || !dst) continue;

        const touchedByFocus = focusId ? e.src === focusId || e.dst === focusId : true;
        const touchedByTrie = this.hasTrieQuery
          ? (this.trieDirectIds.has(e.src) || this.trieHop1Ids.has(e.src)) &&
            (this.trieDirectIds.has(e.dst) || this.trieHop1Ids.has(e.dst) || this.trieHop2Ids.has(e.dst))
          : true;

        let alpha = e.type === "about" ? 0.16 : 0.72;
        if (focusId) alpha = touchedByFocus ? 0.92 : 0.04;
        else if (this.hasTrieQuery) alpha = touchedByTrie ? 0.85 : 0.05;

        ctx.globalAlpha = alpha;
        ctx.strokeStyle = EDGE_COLORS[e.type] || "#52525b";
        ctx.lineWidth = e.type === "relation" ? Math.min(3.8, 1 + e.weight * 0.65) : e.type === "about" ? 0.9 : 2.0;

        const dx = dst.x - src.x;
        const dy = dst.y - src.y;
        const len = Math.sqrt(dx * dx + dy * dy) || 1;
        // Subtle curve offset
        const bend = e.type === "about" ? 10 : 18;
        const mx = (src.x + dst.x) / 2 - (dy / len) * bend;
        const my = (src.y + dst.y) / 2 + (dx / len) * bend;

        ctx.beginPath();
        ctx.moveTo(src.x, src.y);
        ctx.quadraticCurveTo(mx, my, dst.x, dst.y);
        ctx.stroke();

        // Arrowhead aligned with tangent at dst
        if (e.type !== "about") {
          const tx = dst.x - mx;
          const ty = dst.y - my;
          const tLen = Math.sqrt(tx * tx + ty * ty) || 1;
          const ux = tx / tLen;
          const uy = ty / tLen;
          const tipX = dst.x - ux * (dst.radius + 3);
          const tipY = dst.y - uy * (dst.radius + 3);
          const aLen = 6;
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - ux * aLen - uy * 3, tipY - uy * aLen + ux * 3);
          ctx.lineTo(tipX - ux * aLen + uy * 3, tipY - uy * aLen - ux * 3);
          ctx.closePath();
          ctx.fillStyle = EDGE_COLORS[e.type] || "#52525b";
          ctx.fill();
        }
      }

      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      const labelCol = isLight ? "#111827" : "#f3f4f6";
      const pillBg = isLight ? "rgba(255,255,255,0.88)" : "rgba(4,4,6,0.84)";
      const ringBg = isLight ? "#ffffff" : "#020203";

      // Draw nodes
      for (const n of visibleNodes) {
        const active = isHighlighted(n.id);
        ctx.globalAlpha = active ? 1.0 : 0.12;

        const col = NODE_COLORS[n.sub_kind] || "#06b6d4";

        if (n.id === this.selectedId || (this.hasTrieQuery && this.trieDirectIds.has(n.id))) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.radius + 4.5, 0, Math.PI * 2);
          ctx.strokeStyle = n.id === this.selectedId ? (isLight ? "#111827" : "#ffffff") : "#fbbf24";
          ctx.lineWidth = 2.2;
          ctx.stroke();
        } else if (this.hasTrieQuery && this.trieHop1Ids.has(n.id)) {
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.radius + 3, 0, Math.PI * 2);
          ctx.strokeStyle = "#22d3ee";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        ctx.beginPath();
        if (n.kind === "rule") {
          const r = n.radius + 2;
          ctx.moveTo(n.x, n.y - r);
          ctx.lineTo(n.x + r, n.y);
          ctx.lineTo(n.x, n.y + r);
          ctx.lineTo(n.x - r, n.y);
          ctx.closePath();
        } else {
          ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
        }
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = ringBg;
        ctx.lineWidth = 1.8;
        ctx.stroke();

        // Decluttered crisp label pills
        const isPriorityNode =
          n.kind === "rule" ||
          n.id === focusId ||
          (focusId && focusNeighbors.has(n.id)) ||
          (this.hasTrieQuery && (this.trieDirectIds.has(n.id) || this.trieHop1Ids.has(n.id))) ||
          (n.kind === "experience" && this.cam.scale >= 0.68) ||
          (n.kind === "concept" && (n.degree >= 4 || this.cam.scale >= 1.15));

        if (this.showLabels && active && isPriorityNode) {
          const shortLabel = n.kind === "experience" ? `#${n.id}` : n.kind === "rule" ? `Rule #${n.id}` : n.id;
          ctx.font = n.kind === "rule" ? "600 11px sans-serif" : "10.5px sans-serif";
          const tw = ctx.measureText(shortLabel).width;
          const lx = n.x;
          const ly = n.y + n.radius + 13;

          ctx.globalAlpha = 0.92;
          ctx.fillStyle = pillBg;
          ctx.fillRect(lx - tw / 2 - 4, ly - 9.5, tw + 8, 13);

          ctx.globalAlpha = 1.0;
          ctx.fillStyle = labelCol;
          ctx.textAlign = "center";
          ctx.fillText(shortLabel, lx, ly);
        }
      }

      ctx.restore();
    }
  }

  return { GraphController, EDGE_COLORS, NODE_COLORS };
})();
