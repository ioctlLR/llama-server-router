// Dashboard app: state, polling, and the wiring between the router API, the
// model list, and the charts.
import * as api from './api.js';
import * as charts from './charts.js';
import { pal, modelColor, gpuColor, statusColors } from './colors.js';
import { parseModel } from './models.js';
import { fmtNum, fmtRate, fmtMib, formatTime } from './format.js';
import { renderReplicas, bindReplicas } from './replicas.js';

const T = window.LRTheme;
const { createApp, ref, reactive, computed, onMounted, onUnmounted, nextTick } = Vue;

createApp({
  setup() {
    // "Aa" popover state, mirroring LRTheme.state for active-highlighting.
    const ui = reactive({ ...T.state });
    const themeNames = T.themeNames;
    const modeOptions = [
      { value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }, { value: 'system', label: 'Auto' },
    ];
    const sizeOptions = [
      { value: 'small', label: 'S' }, { value: 'medium', label: 'M' },
      { value: 'large', label: 'L' }, { value: 'xlarge', label: 'XL' },
    ];
    const swatchStyle = (name) => {
      const t = T.THEMES[name];
      return { background: `linear-gradient(135deg, ${t.light.primary} 50%, ${t.dark.primary} 50%)` };
    };
    const selectTheme = (n) => { T.setTheme(n); ui.theme = T.state.theme; };
    const selectVariant = (m) => { T.setVariant(m); ui.variantMode = T.state.variantMode; };
    const selectFontSize = (s) => { T.setFontSize(s); ui.fontSize = T.state.fontSize; };

    const routerStatus = ref('unknown');
    const routerPorts = ref([]);
    const gpuReleased = ref(false);
    const numGpus = ref(0);
    const routerLoading = ref(null); // 'reload' | 'unload' | null
    const routerResult = ref(null);  // the last action's outcome: { ok, text, full? }
    const models = ref([]);
    const gpus = ref([]);
    const history = ref([]);
    const historyModel = ref('');
    const historySort = ref({ key: 'request_time', asc: false });
    const historyChartMode = ref('static');
    const loadingModels = reactive({});
    // GET /status, polled every 2 s: each model's state, ports, queue and
    // rolling rates, and every ready replica's live stats.
    const live = ref({ models: {}, replicas: [] });
    const pop = ref(null);       // the open replica popover: { model, style }
    const popBody = ref(null);

    // How far back to load; null means the whole DB. The chart's zoom slider
    // refines within the loaded window.
    const RANGES = [
      { key: '1h', label: '1H', sec: 3600 },
      { key: '6h', label: '6H', sec: 21600 },
      { key: '24h', label: '24H', sec: 86400 },
      { key: '7d', label: '7D', sec: 604800 },
      { key: '30d', label: '30D', sec: 2592000 },
      { key: 'all', label: 'All', sec: null },
    ];
    const historyRange = ref('24h');

    const gpuChart = ref(null);
    const historyChart = ref(null);

    let chartSet = null;
    let pollTimer = null;

    // Bumped on every theme change so palette-derived computeds re-run.
    const paletteTick = ref(0);
    const pal_blue = computed(() => (paletteTick.value, pal().blue));
    const pal_green = computed(() => (paletteTick.value, pal().green));

    const statusDotStyle = computed(() => {
      paletteTick.value;
      return { background: statusColors()[routerStatus.value] || pal().surface2 };
    });
    const statusPulse = computed(() => ['serving', 'swapping', 'starting', 'error'].includes(routerStatus.value));

    // Averages generation speed only over requests that produced tokens, so
    // idle/empty rows don't skew it.
    const historyStats = computed(() => {
      const h = history.value;
      let prompt = 0, predicted = 0, cached = 0, speedSum = 0, speedN = 0;
      for (const x of h) {
        prompt += x.prompt_n;
        predicted += x.predicted_n;
        cached += x.cache_n || 0;
        const dur = x.response_time - x.request_time;
        if (dur > 0 && x.predicted_n > 0) { speedSum += x.predicted_n / dur; speedN++; }
      }
      // Prompt tokens counts what the clients sent, so the reused prefix belongs in it
      const sent = prompt + cached;
      return {
        reqs: h.length, prompt: sent, predicted, cached,
        cacheRate: sent ? (100 * cached / sent) : 0,
        tokPerSec: speedN ? speedSum / speedN : 0,
      };
    });

    function gpuName(idx) {
      const g = gpus.value.find(x => x.index === idx);
      return g ? g.name : '';
    }

    // The model's GPUs once it has some: in their colors when ready, pulsing
    // while it loads. An unloaded model has no place yet (the GPU is chosen
    // when it loads), so the row shows the unknown glyph instead.
    function gpuDots(m, state, row) {
      if (state !== 'ready' && state !== 'loading') return [];
      const gs = (row && row.gpus && row.gpus.length) ? row.gpus : (m.gpus || []);
      return gs.map(g => ({ idx: g, color: gpuColor(g), pending: state === 'loading' }));
    }

    function slotCounts(reps) {
      const c = { idle: 0, reading: 0, generating: 0 };
      for (const r of reps) for (const i of ((r.stats && r.stats.slots) || {}).items || []) {
        if (i.phase in c) c[i.phase]++;
      }
      return c;
    }

    // The row's compact footprint, per replica, from /status's model `footprint` block: projected VRAM, the
    // sampler's p95 and the correction, a null a dash. Measured p95 and the correction outlive the replica
    // (the 2 h window, the EWMA), so a row with no replica ready (unloaded, or loading) dims them as history.
    function footprintLine(fp, state) {
      fp = fp || {};
      return {
        projected: fmtMib(fp.projected_vram_mib),
        p95: fmtMib(fp.measured_vram_p95_mib),
        correction: fp.correction == null ? '–' : '×' + Number(fp.correction).toFixed(2),
        // the line is dimmed (no added text: the column is 268 px) while nothing serves and a window is kept
        history: (state === 'unloaded' || state === 'loading') && fp.measured_vram_p95_mib != null,
      };
    }

    // The model list with each row's live part merged in from /status.
    const rows = computed(() => {
      paletteTick.value;
      const st = live.value;
      return models.value.map(m => {
        const row = (st.models || {})[m.id];
        const state = row ? row.state : (m.loaded ? 'ready' : 'unloaded');
        const reps = (st.replicas || []).filter(r => r.model === m.id);
        const ports = row ? row.ports : [];
        const recent = (row && row.recent) || {};
        const engineQueued = reps.reduce((a, r) => a + ((r.stats && r.stats.queued) || 0), 0);
        return {
          ...m,
          state,
          loaded: state === 'ready',
          loading: !!loadingModels[m.id],
          engine: row ? row.engine : '',
          gpuDots: gpuDots(m, state, row),
          portText: ports.length ? `:${ports[0]}` + (ports.length > 1 ? ` +${ports.length - 1}` : '') : ':–',
          queued: (row ? row.queued : 0) + engineQueued,
          decode: fmtRate(recent.decode_tok_s),
          prefill: fmtRate(recent.prefill_tok_s),
          rateTitle: `Token-weighted over the last ${recent.decode_n || 0} timed requests (decode) and ` +
                     `${recent.prefill_n || 0} that read a prompt past the cache (prefill)`,
          // the footprint block of /status's model row, shown in every state (replicas.js's popover has the full one)
          footprint: footprintLine(row && row.footprint, state),
          replicas: reps.length,
          slots: reps.length ? slotCounts(reps) : null,
        };
      });
    });

    // Left stripe: model color when loaded, grey when not.
    function stripColor(m) {
      return m.loaded ? modelColor(m.id) : pal().overlay0;
    }

    function tagStyle(t) {
      const p = pal();
      if (t.kind === 'param') return { color: p.blue, borderColor: p.blue, background: p.blue + '1f' };
      if (t.kind === 'active') return { color: p.mauve, borderColor: p.mauve, background: p.mauve + '1f' };
      return { color: p.subtext0, borderColor: 'transparent', background: p.surface1 };
    }

    // Every physical GPU when the count is known, else the union of GPUs any
    // model is pinned to.
    const gpuLegend = computed(() => {
      paletteTick.value;
      if (numGpus.value > 0) return Array.from({ length: numGpus.value }, (_, i) => i);
      const s = new Set();
      for (const m of models.value) for (const g of (m.gpus || [])) s.add(g);
      return [...s].sort((a, b) => a - b);
    });

    const sortedHistory = computed(() => {
      const arr = [...history.value];
      const { key, asc } = historySort.value;
      arr.sort((a, b) => {
        let va, vb;
        if (key === 'duration') {
          va = a.response_time - a.request_time;
          vb = b.response_time - b.request_time;
        } else {
          va = a[key];
          vb = b[key];
        }
        if (typeof va === 'string') return asc ? va.localeCompare(vb) : vb.localeCompare(va);
        return asc ? va - vb : vb - va;
      });
      return arr.slice(0, 100); // keep the DOM table light
    });

    function sortHistory(key) {
      if (historySort.value.key === key) {
        historySort.value.asc = !historySort.value.asc;
      } else {
        historySort.value = { key, asc: true };
      }
    }

    // --- data fetching ---

    async function fetchStatus() {
      try {
        const data = await api.getStatus();
        routerStatus.value = data.status;
        routerPorts.value = data.ports || [];
        gpuReleased.value = !!data.gpu_released;
        if (data.num_gpus) numGpus.value = data.num_gpus;
      } catch {}
    }

    async function fetchModels() {
      try {
        const data = await api.getModels();
        const list = data.data || data.models || [];
        models.value = list.map(m => {
          const parsed = parseModel(m.id, m.param_tags || []);
          return {
            id: m.id,
            displayName: parsed.name,
            // param/active counts ride line 1 with the name; plain
            // descriptors drop to line 2 with the GPU dots.
            paramTags: parsed.tags.filter(t => t.kind !== 'plain'),
            plainTags: parsed.tags.filter(t => t.kind === 'plain'),
            loaded: m.status?.value === 'loaded',
            gpus: m.gpus || [],
            loading: !!loadingModels[m.id],
          };
        });
        // Pre-assign colors so first-seen order stays stable.
        for (const m of models.value) modelColor(m.id);
      } catch {}
    }

    let cpu = null;
    async function fetchGpu() {
      try {
        const data = await api.getGpu();
        gpus.value = data.gpus || [];
        cpu = data.cpu || null;
        updateGpuCharts();
      } catch {}
    }

    async function fetchHistory() {
      try {
        // Load only the selected window; cap rows so a huge DB can't stall.
        const params = new URLSearchParams({ limit: '10000' });
        if (historyModel.value) params.set('model', historyModel.value);
        const r = RANGES.find(x => x.key === historyRange.value);
        if (r && r.sec) params.set('since', String(Math.floor(Date.now() / 1000) - r.sec));
        history.value = await api.getHistory(params);
        updateHistoryChart();
      } catch {}
    }

    // --- actions ---

    function setHistoryRange(key) {
      historyRange.value = key;
      fetchHistory();
    }

    function setChartMode(mode) {
      historyChartMode.value = mode;
      updateHistoryChart();
    }

    // POST /router/reload's reply as one line: what changed, or why nothing did.
    function describeReload(status, body) {
      if (!body) return { ok: false, text: `reload failed: HTTP ${status}` };
      if (body.error) {
        // The loader's message is "<path>: invalid config" then the reasons; the reasons go first
        // so the one-line card shows them, the file by its name, the whole message on hover.
        const [head, ...rest] = body.error.message.split('\n');
        const file = head.split('/').pop();
        const text = rest.length ? `${rest.map(s => s.trim()).join('; ')} (${file})` : file;
        return { ok: false, text, full: body.error.message };
      }
      const parts = [];
      const list = (label, ids) => { if (ids && ids.length) parts.push(`${label} ${ids.join(', ')}`); };
      list('reloaded', body.reloaded);
      list('unloaded', body.unloaded.filter(m => !body.reloaded.includes(m)));
      list('added', body.added);
      list('removed', body.removed);
      // Changed but not loaded: nothing to restart, the next load takes the new config.
      list('changed', body.affected.filter(m => !body.unloaded.includes(m) && !body.removed.includes(m)));
      list('[openai] only', body.openai_only);
      list('leased', body.leased);
      return { ok: true, text: parts.length ? `config reloaded: ${parts.join('; ')}` : 'config reloaded: no changes' };
    }

    async function routerAction(action, command, describe) {
      routerLoading.value = action;
      try {
        const res = await api.routerCommand(command);
        let body = null;
        try { body = await res.json(); } catch {} // a proxy's 401 page, say
        routerResult.value = describe(res.status, body);
      } catch (e) {
        routerResult.value = { ok: false, text: `${action} failed: ${e.message}` };
      }
      await fetchStatus();
      await fetchModels();
      routerLoading.value = null;
    }

    const reloadConfig = () => routerAction('reload', 'reload', describeReload);

    // POST /router/restart: kills every replica, revokes every lease and fails
    // the queued requests; the next request loads its model again.
    function unloadAll() {
      if (!confirm('Unload every model? Leases are revoked and queued requests fail.')) return;
      routerAction('unload', 'restart', (status, body) => body && body.success
        ? { ok: true, text: 'every model unloaded' }
        : { ok: false, text: `unload failed: HTTP ${status}` });
    }

    // POST /router/release | reclaim: outside GPU use. Release unloads everything (as Unload All)
    // and refuses every load and lease (503 gpu_released) until reclaimed, across router restarts.
    function toggleRelease() {
      if (gpuReleased.value) {
        routerAction('release', 'reclaim', (status, body) => body && body.success
          ? { ok: true, text: 'GPU reclaimed: models load on demand again' }
          : { ok: false, text: `reclaim failed: HTTP ${status}` });
        return;
      }
      if (!confirm('Release the GPU for outside use? Every model is unloaded, leases are revoked, and requests are refused until you reclaim it.')) return;
      routerAction('release', 'release', (status, body) => body && body.success
        ? { ok: true, text: 'GPU released: loads refused until reclaimed' }
        : { ok: false, text: body && body.error ? body.error.message : `release failed: HTTP ${status}` });
    }

    async function toggleModel(m) {
      loadingModels[m.id] = true;
      try { await api.modelAction(m.loaded ? 'unload' : 'load', m.id); } catch {}
      delete loadingModels[m.id];
      await Promise.all([fetchModels(), fetchLive()]);
    }

    async function fetchLive() {
      try {
        live.value = await api.getLive();
        drawPop();
      } catch {} // keep the last view; the router may be restarting
    }

    let liveTimer = null;
    async function pollLive() {
      await fetchLive();
      liveTimer = setTimeout(pollLive, document.hidden ? 10000 : 2000);
    }

    // --- replica popover ---

    // Beside the model column on a wide screen, level with the row; across
    // the page when the columns stack.
    function popStyle(rowEl) {
      const vw = window.innerWidth, vh = window.innerHeight;
      if (vw < 1024) return { left: '16px', right: '16px', top: '72px', maxHeight: `${vh - 88}px` };
      const side = rowEl.closest('.col-side').getBoundingClientRect();
      const left = side.right + 12;
      const top = Math.max(72, Math.min(rowEl.getBoundingClientRect().top, vh - 320));
      return { left: `${left}px`, top: `${top}px`, width: `${Math.min(780, vw - left - 16)}px`,
               maxHeight: `${vh - top - 16}px` };
    }

    const bound = new WeakSet();
    function drawPop() {
      const el = popBody.value;
      if (!pop.value || !el) return;
      if (!bound.has(el)) { bindReplicas(el, drawPop); bound.add(el); }
      renderReplicas(el, live.value, pop.value.model);
    }

    function openPop(m, ev) {
      if (pop.value && pop.value.model === m.id) { closePop(); return; }
      pop.value = { model: m.id, style: popStyle(ev.currentTarget.closest('.model-row')) };
      nextTick(drawPop);
    }

    function closePop() { pop.value = null; }

    function onKey(ev) { if (ev.key === 'Escape') closePop(); }

    async function resetHistory() {
      try { await api.clearHistory(); } catch {}
      await fetchHistory();
    }

    // --- charts ---

    function updateGpuCharts() {
      if (!chartSet) return;
      charts.renderGpu(chartSet.gpu, gpus.value, cpu);
    }

    function updateHistoryChart() {
      if (!chartSet) return;
      const r = RANGES.find(x => x.key === historyRange.value);
      charts.renderHistory(chartSet.history, history.value, historyChartMode.value, r ? r.sec : null);
    }

    function initCharts() {
      chartSet = charts.makeCharts({ gpu: gpuChart.value, history: historyChart.value });
      updateGpuCharts();
      updateHistoryChart();
    }

    function disposeCharts() {
      if (chartSet) Object.values(chartSet).forEach(c => c.dispose());
      chartSet = null;
    }

    function rebuildCharts() {
      disposeCharts();
      nextTick(async () => {
        initCharts();
        await Promise.all([fetchGpu(), fetchHistory()]);
      });
    }

    // --- lifecycle ---

    async function pollAll() {
      await Promise.all([fetchStatus(), fetchModels(), fetchGpu(), fetchHistory()]);
    }

    onMounted(async () => {
      await nextTick();
      initCharts();
      await pollAll();
      pollTimer = setInterval(pollAll, 5000);
      pollLive();
      window.addEventListener('keydown', onKey);
      window.addEventListener('resize', () => {
        if (chartSet) Object.values(chartSet).forEach(c => c.resize());
      });
      // Recolor charts + palette-bound styles when the theme changes.
      T.onChange(() => { paletteTick.value++; rebuildCharts(); });
    });

    onUnmounted(() => {
      clearInterval(pollTimer);
      clearTimeout(liveTimer);
      window.removeEventListener('keydown', onKey);
      disposeCharts();
    });

    return {
      ui, themeNames, modeOptions, sizeOptions, swatchStyle, selectTheme, selectVariant, selectFontSize,
      routerStatus, routerPorts, gpuReleased, toggleRelease, routerLoading, routerResult, statusDotStyle, statusPulse,
      models, rows, gpus, gpuName,
      gpuLegend, stripColor, tagStyle, modelColor, gpuColor, toggleModel,
      pop, popBody, openPop, closePop,
      history, historyModel, historySort, historyChartMode, sortedHistory, historyStats,
      ranges: RANGES, historyRange, setHistoryRange, setChartMode,
      fetchHistory, resetHistory, sortHistory, reloadConfig, unloadAll,
      fmtNum, formatTime, pal_blue, pal_green,
      gpuChart, historyChart,
    };
  },
}).mount('#app');
