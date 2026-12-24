/*
 * ESPectre - Monitor tool
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

    /* ============================================================= monitor */

    const MONITOR_CHART_WINDOW_MS = 60 * 1000;
    const MONITOR_PRESENCE_WINDOW_S = 30;
    const MONITOR_PRESENCE_SAMPLE_MS = 500;
    const MONITOR_PRESENCE_MAX_GAP_MS = MONITOR_PRESENCE_SAMPLE_MS * 1.5;
    const MONITOR_PRESENCE_MAX_POINTS = MONITOR_CHART_WINDOW_MS / MONITOR_PRESENCE_SAMPLE_MS + 1;
    const MONITOR_CALIBRATION_FALLBACK_MS = 45 * 1000;
    const MONITOR_CALIBRATION_SAFETY_MS = 90 * 1000;
    // Menu entry that reveals the typed MAC field; never sent to the device.
    const RAW_TARGET_MANUAL = 'manual';

    function monitorChartMaxPoints() {
        return Math.max(2, Math.ceil(MONITOR_CHART_WINDOW_MS / evaluationIntervalMs()) + 2);
    }

    function monitorChartCoalesceMs() {
        return Math.min(100, Math.floor(evaluationIntervalMs() / 2));
    }

    const monitor = {
        demoTimer: null,
        demoT: 0,
        demoMove: 0.05,
        points: [],
        chartFrame: 0,
        presence: null,
        lastTelemetryAt: 0,
        startedAt: 0,
        connectedAt: 0,
        entryPoint: '',
        inputMode: null,
        readyState: '',
        readyAt: 0,
        readyTracked: false,
        commands: new Set(),
        commandCatalogReady: false,
        sensingFields: null,
        switchingTransport: false,
        diagTimer: null,
        diagIntervalMs: 0,
        diagRequestPending: false,
        calibrating: false,
        calibrationTimer: null,
        rawTargetSavePending: null,
        rawTargetDiscovery: null
    };

    function monitorStatus(message) {
        const status = $('.js-mon-status');
        if (!status) return;
        status.hidden = !message;
        status.textContent = message || '';
    }

    function monitorDiagStatus(message) {
        const el = $('.js-mon-diag-status');
        if (!el) return;
        el.hidden = !message;
        el.textContent = message || '';
    }

    function monitorResetChart() {
        resetMonitorPresence();
        monitor.points = [];
        monitor.lastTelemetryAt = 0;
        if (monitor.chartFrame) {
            cancelAnimationFrame(monitor.chartFrame);
            monitor.chartFrame = 0;
        }
        const canvas = $('.js-mon-chart');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    function resetMonitorLiveView() {
        const session = directResourceSessions.get(directClient);
        if (session) {
            session.faults.length = 0;
            session.motion = null;
        }
        monitorResetChart();
        monitorSetState('.js-mon-state', '—', 'motion', false);
        monitorSetStat('.js-mon-move', null, 3, '');
        monitorStats({});
        monitorDiagStatus('');
        resetMonitorReportView();
        conn.movement = 0;
        conn.motion = false;
        renderTelemetry();
    }

    function monitorQueueChart() {
        if (monitor.chartFrame) return;
        monitor.chartFrame = requestAnimationFrame(() => {
            monitor.chartFrame = 0;
            monitorDrawChart();
        });
    }

    // Only the presence stream guarantees a shared 32-bit clock. Keep browser
    // time for motion-only devices, including MicroPython with shorter ticks.
    function monitorEventTime(stamp) {
        if (!supportsDirectPresence() || !Number.isInteger(stamp) || stamp < 0 || stamp > 0xffffffff) return Date.now();
        const session = directResourceSession(directClient);
        const previous = session.chartClock;
        const at = previous ? previous.at + ((stamp - previous.stamp) | 0) : Date.now();
        session.chartClock = { stamp, at };
        return at;
    }

    function monitorFeed(movement, threshold, state, stamp) {
        const now = monitorEventTime(stamp);
        const motion = state !== null && state !== undefined
            ? state === 1 || state === 'motion'
            : movement >= threshold;
        const last = monitor.points[monitor.points.length - 1];
        if (last && now - last.at < monitorChartCoalesceMs()) {
            // Keep the bucket's start time so a burst cannot absorb the entire series.
            last.m = movement;
            last.t = threshold;
            last.on = motion;
        } else {
            monitor.points.push({ m: movement, t: threshold, at: now, on: motion });
        }
        const oldest = now - MONITOR_CHART_WINDOW_MS;
        while (monitor.points.length
                && (monitor.points[0].at < oldest || monitor.points.length > monitorChartMaxPoints())) {
            monitor.points.shift();
        }
        monitorSetState('.js-mon-state', motion ? 'Detected' : 'Idle', 'motion', motion);
        monitorSetStat('.js-mon-move', movement, 3, '');
        monitorQueueChart();
    }

    function monitorSetState(selector, label, activeClass, active) {
        const element = $(selector);
        if (!element) return;
        // Announce state transitions only, even when samples arrive several times a second.
        if (element.textContent !== label) element.textContent = label;
        element.classList.toggle(activeClass, active);
    }

    function monitorStat(value, digits, suffix) {
        if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
        return Number(value).toFixed(digits) + suffix;
    }

    function monitorSetStat(selector, value, digits, suffix) {
        const element = $(selector);
        if (element) element.textContent = monitorStat(value, digits, suffix);
    }

    function monitorStats(data) {
        monitorSetStat('.js-mon-traffic', data.traffic_tx_pps, 1, ' pps');
        monitorSetStat('.js-mon-traffic-rx', data.traffic_rx_pps, 1, ' pps');
        monitorSetStat('.js-mon-callbacks', data.csi_callback_pps, 1, ' pps');
        monitorSetStat('.js-mon-accepted', data.csi_accepted_pps, 1, ' pps');
        monitorSetStat('.js-mon-occupancy', data.csi_occupancy == null ? null : data.csi_occupancy * 100, 1, '%');
        monitorSetStat('.js-mon-rssi', data.wifi_rssi_dbm, 0, ' dBm');
        monitorSetStat('.js-mon-heap', data.free_memory_kb, 1, ' KiB');
        monitorSetStat('.js-mon-loop', data.loop_time_ms, 2, ' ms');
    }

    // Each event is a complete snapshot. A null state must clear the previous
    // result, including any rate estimate or waveform from a different session.
    function resetMonitorPresence(disconnected = false) {
        const previous = monitor.presence;
        if (!previous) return;
        if (previous.expiry) clearTimeout(previous.expiry);
        monitor.presence = disconnected ? { status: 'Disconnected', rates: [], points: [] } : null;
        renderMonitorPresence();
    }

    function monitorRecordVerdict(p, interval) {
        const timeline = p.timeline ??= [];
        // A demo toggle replaces the current half-second bin, even between timer ticks.
        const at = conn.mode === 'demo' ? conn.connectedAt + p.stamp : monitorEventTime(p.stamp);
        if (timeline.at(-1)?.stamp === p.stamp) timeline.pop();
        timeline.push({ at, stamp: p.stamp, state: p.state, interval });
        while (timeline[0].at < at - MONITOR_CHART_WINDOW_MS || timeline.length > MONITOR_PRESENCE_MAX_POINTS) {
            timeline.shift();
        }
    }

    function monitorRecordWave(p, stamp, filtered) {
        const points = p.points;
        if (!p.state || p.warmup) {
            points.length = 0;
            return;
        }
        if (p.state !== 'ON' || !Number.isFinite(filtered) || Math.abs(filtered) > 1) filtered = null;
        if (points.at(-1)?.stamp === stamp) points.pop();
        points.push({ stamp, filtered });
        while (points.length > MONITOR_PRESENCE_MAX_POINTS
                || ((stamp - points[0].stamp) >>> 0) > MONITOR_CHART_WINDOW_MS) {
            points.shift();
        }
    }

    // The Native C5 demo shares the motion timer, but presence can stay on while motion is idle.
    function updateDemoPresence(toggle = false) {
        if (conn.mode !== 'demo' || !demoSysinfoSnapshot) return;
        const p = monitor.presence ??= { points: [], rates: [] };
        const elapsed = Math.max(p.stamp ?? 0, Date.now() - conn.connectedAt);
        const stamp = Math.floor(elapsed / MONITOR_PRESENCE_SAMPLE_MS) * MONITOR_PRESENCE_SAMPLE_MS;
        if (!toggle && p.stamp === stamp) return;
        const clockTick = Math.floor(stamp / 5000) !== Math.floor(p.stamp / 5000);
        p.stamp = stamp;
        const warmingUp = p.demoStationary === undefined;
        p.warmup = warmingUp && !toggle ? Math.max(0, MONITOR_PRESENCE_WINDOW_S - Math.floor(stamp / 1000)) : 0;
        if (!p.warmup && (warmingUp || toggle)) p.demoStationary = !p.demoStationary;
        // A simulated motion pulse can assert occupancy without a breathing signal.
        p.demoMotion ||= conn.motion;
        if (clockTick || toggle || (warmingUp && !p.warmup)) {
            p.state = p.demoMotion || p.demoStationary ? 'ON' : p.warmup ? null : 'OFF';
            p.demoMotion = false;
        }
        // Only observed demo verdicts belong on the timeline. Seed Breathing separately.
        monitorRecordVerdict(p, MONITOR_PRESENCE_SAMPLE_MS);
        if (p.warmup) return renderMonitorPresence();

        const active = p.demoStationary;
        p.rates = active ? [12, 18] : [];
        // Seed the demo window, then fill only visible samples after a tool change.
        const next = toggle || !p.points.length ? stamp : p.points.at(-1).stamp + MONITOR_PRESENCE_SAMPLE_MS;
        const start = warmingUp ? stamp - MONITOR_PRESENCE_WINDOW_S * 1000 : Math.max(stamp - MONITOR_CHART_WINDOW_MS, next);
        for (let at = start; at <= stamp; at += MONITOR_PRESENCE_SAMPLE_MS) {
            if (!active) {
                monitorRecordWave(p, at, null);
                continue;
            }
            const phase = 2 * Math.PI * at / 60000;
            const filtered = 0.41 * Math.sin(phase * p.rates[0]) + 0.30 * Math.sin(phase * p.rates[1]);
            monitorRecordWave(p, at, filtered);
        }
        renderMonitorPresence();
    }

    // Both tools read the same validated samples, including gaps and clock wrap.
    // Keep connection and expiry management private to the session.
    function getPresenceSignal() {
        if (!monitor.presence) return null;
        const { stamp, state, status, warmup, rates, points, demoStationary } = monitor.presence;
        return { stamp, state, status, warmup, rates, points, demoStationary };
    }

    function presenceDemoAction(signal) {
        if (signal?.warmup) return 'Skip warm-up';
        return signal?.demoStationary ? 'Simulate empty room' : 'Simulate presence';
    }

    function renderMonitorPresence() {
        // The monitor fragment may never have loaded on a direct visit to Breathing.
        const p = getPresenceSignal();
        window.breathingUpdate?.(p);
        const panel = $('.js-mon-presence');
        if (!panel) return;
        const active = p?.state === 'ON';
        const status = p?.status;
        panel.hidden = !p;
        $('.js-mon-presence-details').hidden = !p;
        $('.js-mon-presence-caption').hidden = !p;
        const button = $('.js-simulate-presence');
        if (button) {
            button.hidden = conn.mode !== 'demo' || !p;
            const action = presenceDemoAction(p);
            if (!button.hidden && button.textContent !== action) button.textContent = action;
        }
        const label = status || (active ? 'Detected' : p?.state === 'OFF' ? 'Not detected' : 'Unknown');
        monitorSetState('.js-mon-presence-state', label, 'detected', active);
        const note = $('.js-mon-presence-note');
        const warmup = $('.js-mon-presence-warmup');
        const progress = $('.js-mon-presence-progress');
        warmup.hidden = !p?.warmup;
        $('.js-mon-presence-countdown').textContent = p?.warmup ? p.warmup + ' s left' : '';
        progress.max = MONITOR_PRESENCE_WINDOW_S;
        progress.value = p?.warmup ? progress.max - p.warmup : 0;
        note.hidden = !p || !!status || !!p.state || !!p.warmup;
        const chart = $('.js-mon-chart');
        if (chart) {
            const demo = conn.mode === 'demo' && !!p;
            if (chart.tabIndex !== (demo ? 0 : -1)) {
                chart.tabIndex = demo ? 0 : -1;
                chart.setAttribute('aria-describedby', demo ? 'motion-chart-note monitor-demo-hint' : 'motion-chart-note');
            }
            monitorQueueChart();
        }
    }

    function supportsDirectPresence() {
        const events = directClient?.capabilities?.events;
        return conn.mode === 'direct' && directClient?.connected && directClient.compatible !== false
            && Array.isArray(events) && events.includes('presence');
    }

    function syncMonitorPresence(data) {
        if (conn.mode === 'demo') {
            if (!data) renderMonitorPresence();
            return;
        }
        if (!supportsDirectPresence()) {
            resetMonitorPresence();
            return;
        }
        if (monitor.presence?.client !== directClient) {
            resetMonitorPresence();
            monitor.presence = { client: directClient, points: [], rates: [] };
        }
        const p = monitor.presence;
        if (data) {
            const stamp = data.timestamp_ms;
            if (!Number.isInteger(stamp) || stamp < 0 || stamp > 0xffffffff) return;
            const elapsed = (stamp - p.stamp) >>> 0;
            if (p.stamp !== undefined && elapsed >= 0x80000000) return;
            p.status = '';
            p.stamp = stamp;
            p.state = ['ON', 'OFF'].includes(data.state) ? data.state : null;
            // Occupancy can be known while the device collects a new signal window.
            p.warmup = (data.state === null || p.state === 'ON') && Number.isInteger(data.warmup_s)
                && data.warmup_s > 0 && data.warmup_s <= MONITOR_PRESENCE_WINDOW_S ? data.warmup_s : null;
            // Older devices may omit score entirely while still reporting waveform and peaks.
            const signal = p.state === 'ON' && !p.warmup && data.score !== null;
            p.rates = signal && Array.isArray(data.rates)
                ? data.rates.filter(rate => Number.isFinite(rate) && rate >= 8 && rate <= 36).slice(0, 2) : [];
            // Direct pairs a filtered sample with a valid original sample.
            const filtered = signal && Number.isFinite(data.wave) && Math.abs(data.wave) <= 1 ? data.wave_filtered : null;
            // Native sends half-second samples, whole-second warm-up changes,
            // or five-second heartbeats when amplitude evidence is unavailable.
            const interval = p.warmup ? 1000 : data.score === null ? 5000 : MONITOR_PRESENCE_SAMPLE_MS;
            monitorRecordVerdict(p, interval);
            monitorRecordWave(p, stamp, filtered);
        }
        if (data || !p.expiry) {
            clearTimeout(p.expiry);
            p.expiry = setTimeout(() => {
                if (monitor.presence !== p) return;
                monitor.presence = { client: p.client, status: 'No data', rates: [], points: [] };
                renderMonitorPresence();
            }, 12000);
        }
        renderMonitorPresence();
    }

    function drawBreathingTrace(canvas, signal) {
        if (!canvas || canvas.hidden) return;
        const width = Math.round(canvas.getBoundingClientRect().width);
        if (width < 2) return;
        if (width !== canvas.width) canvas.width = width;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, width, canvas.height);
        if (!signal?.points.some(point => point.filtered !== null)) return;
        const { points, stamp } = signal;
        const { x, y, styles } = monitorChartAxes(canvas, ctx, stamp);
        const color = styles.getPropertyValue('--ok').trim();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2.5;
        const connects = (a, b) => a && b && a.filtered !== null && b.filtered !== null
            && ((b.stamp - a.stamp) >>> 0) <= MONITOR_PRESENCE_MAX_GAP_MS;
        ctx.beginPath();
        for (const [i, point] of points.entries()) {
            if (point.filtered === null) continue;
            const previous = points[i - 1];
            const px = x(stamp - ((stamp - point.stamp) >>> 0));
            const py = y((point.filtered + 1) / 2);
            const joined = connects(previous, point);
            if (joined) {
                ctx.lineTo(px, py);
            } else {
                ctx.moveTo(px, py);
            }
            // A moveTo alone draws nothing. Mark isolated samples and the live edge.
            if (i === points.length - 1 || (!joined && !connects(point, points[i + 1]))) {
                ctx.fillRect(Math.max(0, Math.min(width - 2, px - 1)), py - 1, 2, 2);
            }
        }
        ctx.stroke();
    }

    function monitorChartAxes(canvas, ctx, now, footer = 0) {
        const { width, height } = canvas;
        const styles = getComputedStyle(canvas);
        const dim = styles.getPropertyValue('--dim').trim() || '#888';
        const border = styles.getPropertyValue('--border').trim() || '#e6e9ee';
        const labelH = 16;
        const plotH = Math.max(8, height - labelH - footer);
        const t0 = now - MONITOR_CHART_WINDOW_MS;
        const x = (at) => ((at - t0) / MONITOR_CHART_WINDOW_MS) * width;
        const y = (v) => plotH - Math.min(1, Math.max(0, v)) * (plotH - 8) - 4;

        ctx.lineWidth = 1;
        ctx.strokeStyle = border;
        ctx.fillStyle = dim;
        ctx.font = '10px ui-monospace, "SFMono-Regular", Consolas, monospace';
        ctx.textBaseline = 'top';
        const tickMs = 10 * 1000;
        const labelEvery = width >= 420 ? 1 : 2;
        for (let age = MONITOR_CHART_WINDOW_MS; age >= 0; age -= tickMs) {
            const px = Math.max(0.5, Math.min(width - 0.5, x(now - age)));
            ctx.beginPath();
            ctx.moveTo(px, 0);
            ctx.lineTo(px, plotH);
            ctx.stroke();
            const ticks = age / tickMs;
            if (ticks % labelEvery !== 0 && ticks !== 0) continue;
            const label = age === 0 ? 'now' : `−${age / 1000}s`;
            ctx.textAlign = age === 0 ? 'right' : (age === MONITOR_CHART_WINDOW_MS ? 'left' : 'center');
            ctx.fillText(label, px, plotH + 2);
        }

        return { x, y, plotH, styles, dim };
    }

    function drawPresenceBand(ctx, timeline, x, styles, width, height) {
        // Join only consecutive reports. A single verdict still gets a visible
        // mark, including at the right edge, without extending through a gap.
        let start = null;
        for (const [i, sample] of timeline.entries()) {
            if (!sample.state) continue;
            start ??= sample.at;
            const next = timeline[i + 1];
            const adjacent = next && next.at - sample.at <= sample.interval * 1.5;
            if (adjacent && next.state === sample.state) continue;
            const end = adjacent ? next.at : sample.at;
            const left = Math.min(width - 2, x(start));
            ctx.fillStyle = styles.getPropertyValue(sample.state === 'ON' ? '--ok' : '--border').trim();
            ctx.fillRect(left, height - 14, Math.max(2, x(end) - left), 6);
            start = null;
        }
    }

    function monitorDrawChart() {
        const canvas = $('.js-mon-chart');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const width = canvas.width;
        const height = canvas.height;
        ctx.clearRect(0, 0, width, height);
        const timeline = monitor.presence?.timeline ?? [];
        const motionTime = monitor.points.at(-1)?.at;
        if (width < 2 || height < 2 || (!timeline.length && monitor.points.length < 2)) return;

        const now = Math.max(motionTime ?? -Infinity, timeline.at(-1)?.at ?? -Infinity);
        const { x, y, plotH, styles, dim } = monitorChartAxes(canvas, ctx, now, monitor.presence ? 20 : 0);
        drawPresenceBand(ctx, timeline, x, styles, width, height);
        if (monitor.points.length < 2) return;
        const accent = styles.getPropertyValue('--accent').trim() || '#4f6bff';
        const accentSoft = styles.getPropertyValue('--accent-soft').trim() || 'rgba(79, 107, 255, 0.09)';
        ctx.fillStyle = accentSoft;
        let bandStart = null;
        monitor.points.forEach((p) => {
            if (p.on) {
                if (bandStart === null) bandStart = p.at;
                return;
            }
            if (bandStart !== null) {
                ctx.fillRect(x(bandStart), 0, Math.max(1, x(p.at) - x(bandStart)), plotH);
                bandStart = null;
            }
        });
        if (bandStart !== null) {
            ctx.fillRect(x(bandStart), 0, Math.max(1, x(motionTime) - x(bandStart)), plotH);
        }

        ctx.strokeStyle = dim;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        monitor.points.forEach((p, i) => {
            const px = x(p.at);
            i === 0 ? ctx.moveTo(px, y(p.t)) : ctx.lineTo(px, y(p.t));
        });
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.lineWidth = 2;
        ctx.strokeStyle = accent;
        ctx.beginPath();
        monitor.points.forEach((p, i) => {
            const px = x(p.at);
            i === 0 ? ctx.moveTo(px, y(p.m)) : ctx.lineTo(px, y(p.m));
        });
        ctx.stroke();
    }

    function monitorResizeChart() {
        const canvas = $('.js-mon-chart');
        if (!canvas) return;
        const rect = canvas.getBoundingClientRect();
        if (rect.width > 0 && canvas.width !== Math.round(rect.width)) {
            canvas.width = Math.round(rect.width);
            monitorDrawChart();
        }
    }

    function markMonitorReady(readiness) {
        if (!monitor.inputMode) return;
        if (!monitor.readyState) monitor.readyAt = Date.now();
        monitor.readyState = readiness;
        if (monitor.readyTracked) return;
        monitor.readyTracked = track('tool_ready', {
            tool_name: 'monitor',
            entry_point: monitor.entryPoint || 'monitor',
            transport: 'simulation',
            input_mode: monitor.inputMode,
            readiness,
            latency_ms: Math.max(0, monitor.readyAt - (monitor.startedAt || monitor.connectedAt))
        });
    }

    function monitorStopAll(reason = 'replaced') {
        if (monitor.inputMode && monitor.connectedAt) {
            track('tool_disconnect', {
                tool_name: 'monitor',
                entry_point: monitor.entryPoint || 'monitor',
                transport: 'simulation',
                input_mode: monitor.inputMode,
                reason,
                duration_seconds: Math.max(0, Math.round((Date.now() - monitor.connectedAt) / 1000))
            });
        }
        resetMonitorSession();
    }

    function monitorPublishCommand(fields, {
        pendingMessage = 'Saving setting…',
        statusFn = monitorStatus,
        timeoutMs = 8000
    } = {}) {
        if (conn.mode === 'direct' && directClient?.connected) {
            const { command, ...params } = fields;
            statusFn(pendingMessage);
            if (command === 'read_diagnostics') {
                return directClient.request('get', 'diagnostics', params, { timeoutMs });
            }
            if (command === 'recalibrate') {
                return directClient.request('post', 'sensing/calibrations', {}, { timeoutMs });
            }
            if (command === 'check_ota') {
                return directClient.request('post', 'ota/checks', params, { timeoutMs });
            }
            if (command === 'start_ota') {
                return directClient.request('post', 'ota/updates', params, { timeoutMs });
            }
            return writeSensing(directClient, params, { timeoutMs });
        }
        const error = new Error('Connect to the device before changing its settings.');
        statusFn(error.message);
        return Promise.reject(error);
    }

    function reportSensingChange(action, result, error) {
        track('sensing_change', {
            ...connectionParams(),
            transport: connectionTransport(),
            input_mode: connectionInputMode(),
            action,
            result,
            ...(error ? { error_type: errorType(error) } : {})
        });
    }

    function diagnosticsRequestPending() {
        return conn.mode === 'direct' && monitor.diagRequestPending;
    }

    function diagnosticsPanelOpen() {
        const panel = $('.device-live-diagnostics');
        const workspace = $('.js-monitor-workspace');
        return !!(panel && panel.open && !document.hidden
            && route === 'tool-monitor' && workspace && !workspace.hidden);
    }

    function stopDiagnosticsPolling() {
        if (!monitor.diagTimer) return;
        clearInterval(monitor.diagTimer);
        monitor.diagTimer = null;
        monitor.diagIntervalMs = 0;
    }

    function syncDiagnosticsPolling() {
        const canPoll = diagnosticsPanelOpen() && !occupancyComparison.busy()
            && (conn.mode === 'demo' || conn.mode === 'direct');
        if (!canPoll) {
            stopDiagnosticsPolling();
            return;
        }
        const interval = DIAGNOSTICS_POLL_INTERVAL_MS;
        if (monitor.diagTimer && monitor.diagIntervalMs === interval) return;
        stopDiagnosticsPolling();
        monitorRequestStats();
        monitor.diagIntervalMs = interval;
        monitor.diagTimer = setInterval(monitorRequestStats, interval);
    }

    async function monitorRequestStats() {
        if (!diagnosticsPanelOpen()) {
            stopDiagnosticsPolling();
            return;
        }
        if (conn.mode === 'demo') {
            const targetPps = csiTargetPps();
            monitorStats({
                traffic_tx_pps: targetPps + 5,
                traffic_rx_pps: targetPps + 3,
                csi_callback_pps: Math.max(1, targetPps - 4),
                csi_accepted_pps: Math.max(1, targetPps - 10),
                csi_occupancy: Math.max(1, targetPps - 16) / targetPps,
                wifi_rssi_dbm: -55,
                free_memory_kb: 161.4,
                loop_time_ms: 0.31
            });
            return;
        }
        if (diagnosticsRequestPending()) return;
        const direct = conn.mode === 'direct';
        if (direct && !directClient?.connected) return;
        try {
            if (direct) monitor.diagRequestPending = true;
            const response = await monitorPublishCommand({ command: 'read_diagnostics', fields: [
                'traffic_tx_pps', 'traffic_rx_pps', 'csi_callback_pps', 'csi_accepted_pps',
                'csi_occupancy', 'wifi_rssi_dbm', 'free_memory_kb', 'loop_time_ms'
            ] }, {
                pendingMessage: '',
                statusFn: () => {}
            });
            const data = direct ? response : response?.data;
            if (data && typeof data === 'object') {
                markMonitorReady('diagnostics');
                monitorStats(data);
                monitorDiagStatus('');
            }
        } catch (error) {
            if (diagnosticsPanelOpen()) monitorDiagStatus(error.message);
        } finally {
            if (direct) monitor.diagRequestPending = false;
        }
    }

    function monitorOpenConnectivity() {
        setDeviceView('connectivity');
        renderConnection();
    }

    function monitorEditOrCancel() {
        monitorOpenConnectivity();
    }

    async function beginCalibration() {
        if (conn.mode === 'demo' || monitor.calibrating || directClient?.compatible === false) return;
        const client = directClient;
        const session = calibrationSessionFor(client);
        const current = () => client === directClient
            && (!session || calibrationSessionFor(client) === session);
        const state = session?.calibration;
        if (session) state.starting = true;
        setCalibrationBusy(true);
        let posted = false;
        try {
            if (session) {
                // Another controller or an automatic settings change may have started it.
                const options = { refreshControls: true, requireResponse: true };
                let snapshot = await readSensing(client, options);
                if (!current()) return;
                // A delayed idle event is useful for display but cannot authorize a POST.
                const latest = session.snapshots.get('sensing');
                if (!snapshot && latest?.calibrating === false && supportsRoomCalibration(latest)) {
                    snapshot = await readSensing(client, options);
                }
                if (!current() || state.active) return;
                if (snapshot?.mode === 'csi_collection') {
                    toast('Stop raw CSI collection before starting calibration.');
                    return;
                }
                if (snapshot?.mode !== 'sensing' || typeof snapshot.calibrating !== 'boolean') {
                    toast('Could not confirm the sensing state. Try again.');
                    return;
                }
                if (!supportsRoomCalibration(snapshot)) {
                    toast('Enable sensing and select Lightweight before starting calibration.');
                    return;
                }
                if (snapshot.calibrating) return;
            }
            if (session) state.request = {};
            posted = true;
            const result = await monitorPublishCommand({ command: 'recalibrate' }, {
                pendingMessage: 'Starting calibration…',
                statusFn: toast
            });
            if (!current()) return;
            reportSensingChange('recalibrate', 'accepted');
            if (!session) {
                toast(result.message || 'Calibration started. Keep the room still.');
                scheduleCalibrationIdle(MONITOR_CALIBRATION_FALLBACK_MS);
            } else if (state.request) {
                // An unrelated idle event may arrive before the first calibration event.
                scheduleCalibrationCheck(client, CALIBRATION_RETRY_MS);
            }
        } catch (error) {
            if (!current()) return;
            if (posted) reportSensingChange('recalibrate', 'failure', error);
            if (session && posted && !state.active) {
                try {
                    await readSensing(client, { refreshControls: true });
                } catch { /* The original request error is still actionable. */ }
            }
            if (!current() || state?.active) return;
            console.warn('Calibration failed:', error);
            toast('Calibration could not start. Check the connection and try again.');
            if (!session) setCalibrationBusy(false);
        } finally {
            if (session) {
                state.starting = false;
                if (current() && !state.active && !monitor.calibrationTimer) {
                    state.request = null;
                    setCalibrationBusy(false);
                }
            }
        }
    }

    async function runSensingCommand(fields, pendingMessage, successMessage, demoUpdate) {
        if (conn.mode === 'demo') {
            if (demoUpdate) demoUpdate();
            toast(successMessage + ' (demo)');
            return true;
        }
        try {
            const result = await monitorPublishCommand(fields, { pendingMessage, statusFn: toast });
            reportSensingChange(fields.command, 'accepted');
            toast(result.message || successMessage);
            return true;
        } catch (error) {
            console.warn('Sensing setting update failed:', error);
            reportSensingChange(fields.command, 'failure', error);
            toast('The setting could not be saved. Check the connection and try again.');
            return false;
        }
    }

    function selectMonitorTransport(mode) {
        document.querySelector('espectre-connection-picker[data-surface="monitor"]')?.select(mode);
    }

    function syncRawTrafficTargetControls() {
        const refresh = document.getElementById('sense-raw-target-refresh');
        if (refresh) {
            const scanning = monitor.rawTargetDiscovery !== null;
            refresh.disabled = scanning || (conn.mode !== 'demo' && (!directClient?.connected
                || !directClient.capabilities?.resources?.includes('devices')));
            refresh.classList.toggle('is-scanning', scanning);
            refresh.setAttribute('aria-busy', String(scanning));
        }
        const manual = document.getElementById('sense-raw-target-manual');
        if (manual) {
            manual.hidden = document.getElementById('sense-raw-target')?.value !== RAW_TARGET_MANUAL;
            if (manual.hidden) {
                manual.value = '';
                manual.setAttribute('aria-invalid', 'false');
            }
        }
    }

    // The device rejects its own MAC; group and zero addresses can never answer.
    function normalizeRawTargetMac(text) {
        const octets = String(text).trim().toLowerCase().split(/[:-]/);
        if (octets.length !== 6 || octets.some((octet) => !/^[0-9a-f]{2}$/.test(octet))) return null;
        if (parseInt(octets[0], 16) & 1 || octets.every((octet) => octet === '00')) return null;
        return octets.join(':');
    }

    function rawTrafficTargetValue() {
        return document.getElementById('sense-raw-target')?.value || 'auto';
    }

    function renderRawTrafficTargets(peers, target = rawTrafficTargetValue()) {
        const select = document.getElementById('sense-raw-target');
        if (!select) return;
        const options = [new Option('Automatic (AP)', 'auto')];
        // Results live only in this menu; each click replaces them with a fresh search.
        if (peers === undefined) {
            options.push(...[...select.options].filter((option) => option.dataset.discovered === 'true'));
        } else {
            const seen = new Set();
            for (const peer of peers) {
                const mac = peer.mac_address;
                if (peer.device_id === conn.deviceId || !mac || seen.has(mac)) continue;
                seen.add(mac);
                const option = new Option(`${peer.name || `ESPectre ${peer.device_id.slice(-6)}`} · ${mac}`, mac);
                option.dataset.discovered = 'true';
                options.push(option);
            }
        }
        // While a MAC is being typed, the saved destination stays listed.
        const kept = target === RAW_TARGET_MANUAL ? select.dataset.configuredTarget : target;
        if (kept && !options.some((option) => option.value === kept)) options.push(new Option(kept, kept));
        options.push(new Option('Enter a MAC address…', RAW_TARGET_MANUAL));
        select.replaceChildren(...options);
        select.value = target;
        syncRawTrafficTargetControls();
    }

    function cancelRawTrafficDiscovery({ clear = true, keepManual = false } = {}) {
        monitor.rawTargetDiscovery?.abort();
        monitor.rawTargetDiscovery = null;
        if (clear) {
            const select = document.getElementById('sense-raw-target');
            // Hiding the page must not drop a MAC the user left to copy from another tab.
            const typing = keepManual && select?.value === RAW_TARGET_MANUAL;
            if (select && typing) {
                renderRawTrafficTargets([]);
            } else if (select) {
                select.dataset.dirty = '';
                renderRawTrafficTargets([], select.dataset.configuredTarget || 'auto');
            }
        }
        syncRawTrafficTargetControls();
    }

    async function monitorRefreshRawTrafficTargets() {
        const client = directClient;
        const deviceId = conn.deviceId;
        const mode = conn.mode;
        if (monitor.rawTargetDiscovery || document.hidden || route !== 'tool-monitor') return;
        if (mode !== 'demo' && (!client?.connected || !client.capabilities?.resources?.includes('devices'))) return;
        const controller = new AbortController();
        monitor.rawTargetDiscovery = controller;
        const current = () => monitor.rawTargetDiscovery === controller && !controller.signal.aborted
            && directClient === client && conn.deviceId === deviceId && conn.mode === mode
            && route === 'tool-monitor' && !document.hidden;
        renderRawTrafficTargets([]);
        try {
            let peers;
            if (mode === 'demo') {
                await new Promise((resolve) => setTimeout(resolve, 700));
                peers = [{ device_id: '2222222222222222', name: 'Demo sensor', mac_address: '02:11:22:33:44:55' }];
            } else {
                const result = DirectProtocolClient.validatePeerDiscoveryResult(await client.request('get', 'devices', {}, {
                    signal: controller.signal, timeoutMs: 10000, retryTransportErrors: false
                }));
                peers = result.devices;
            }
            if (!current()) return;
            renderRawTrafficTargets(peers);
            const select = document.getElementById('sense-raw-target');
            if (![...(select?.options || [])].some((option) => option.dataset.discovered === 'true')) {
                toast('No other ESPectre sensor with a station MAC was found.');
            }
        } catch (error) {
            if (!current()) return;
            console.warn('Device discovery failed:', error);
            toast('The search failed. Check the connection and try again.');
        } finally {
            if (monitor.rawTargetDiscovery === controller) {
                monitor.rawTargetDiscovery = null;
                syncRawTrafficTargetControls();
            }
        }
    }

    function applyRawTrafficSettings(snapshot) {
        const select = document.getElementById('sense-raw-target');
        if (!select || snapshot.traffic_generator_target_mac === undefined) return;
        const target = String(snapshot.traffic_generator_target_mac).toLowerCase();
        if (select.dataset.deviceId !== conn.deviceId) {
            cancelRawTrafficDiscovery({ clear: false });
            select.dataset.dirty = '';
            renderRawTrafficTargets([], target);
        }
        select.dataset.deviceId = conn.deviceId;
        select.dataset.configuredTarget = target;
        const draft = rawTrafficTargetValue();
        if (!select.dataset.dirty || draft === target) {
            renderRawTrafficTargets(undefined, target);
            select.dataset.dirty = '';
        }
        syncRawTrafficTargetControls();
    }

    async function monitorChangeRawTarget() {
        const select = document.getElementById('sense-raw-target');
        const selection = select.value;
        if (!selection) return false;
        select.dataset.dirty = 'true';
        syncRawTrafficTargetControls();
        const manual = document.getElementById('sense-raw-target-manual');
        let target = selection;
        if (selection === RAW_TARGET_MANUAL) {
            if (!manual?.value.trim()) {
                manual?.focus();
                return false;
            }
            target = normalizeRawTargetMac(manual.value);
            if (!target) {
                manual.setAttribute('aria-invalid', 'true');
                toast('Enter a device MAC address, such as 02:11:22:33:44:55.');
                return false;
            }
            manual.setAttribute('aria-invalid', 'false');
        }
        const client = directClient;
        const deviceId = conn.deviceId;
        const mode = conn.mode;
        const sameSession = () => directClient === client && conn.deviceId === deviceId && conn.mode === mode;
        // Preserve edit order when a previous autosave is still in flight.
        const saving = (monitor.rawTargetSavePending || Promise.resolve()).then(async () => {
            if (!sameSession()) return false;
            const ok = await cfgApply('update_sensing', 'Raw Wi-Fi destination update accepted.',
                'patch', 'sensing', { traffic_generator_target_mac: target }, {
                    verify: snapshot => String(snapshot.traffic_generator_target_mac).toLowerCase() === target,
                    timeoutMessage: 'Could not verify the raw Wi-Fi destination. Check the current selection.'
                });
            if (!sameSession()) return false;
            if (ok && mode === 'demo') demoSysinfoSnapshot.traffic_generator_target_mac = target;
            if (ok) select.dataset.configuredTarget = target;
            if (ok && select.value === selection) {
                select.dataset.dirty = '';
                renderRawTrafficTargets(undefined, target);
            }
            return ok;
        });
        monitor.rawTargetSavePending = saving.catch(() => false);
        return saving;
    }

    function monitorChangeSampleSpacing() {
        const csiSampleSpacing = document.getElementById('sense-sample-spacing').value;
        return runSensingCommand(
            { command: 'update_sensing', csi_sample_spacing: csiSampleSpacing },
            'Saving packet spacing…',
            'Packet spacing updated.',
            () => { demoSysinfoSnapshot.csi_sample_spacing = csiSampleSpacing; }
        );
    }

    /* ============================================== diagnostic report */

    let monitorReportSampling = null;
    let monitorReportJson = '';

    function calculateRateStats(values) {
        const numbers = (values || [])
            .filter((v) => typeof v === 'number' && Number.isFinite(v))
            .sort((a, b) => a - b);
        if (!numbers.length) return { min: null, median: null, max: null };
        const min = numbers[0];
        const max = numbers[numbers.length - 1];
        const mid = Math.floor(numbers.length / 2);
        const median = numbers.length % 2 !== 0 ? numbers[mid] : (numbers[mid - 1] + numbers[mid]) / 2;
        return {
            min: Number(min.toFixed(4)),
            median: Number(median.toFixed(4)),
            max: Number(max.toFixed(4))
        };
    }

    function isMulticastOrBroadcastMac(mac) {
        return (parseInt(mac.slice(0, 2), 16) & 1) === 1;
    }

    function isMulticastOrLoopbackIp(ip) {
        if (ip.startsWith('127.') || ip === '::1' || ip === '0.0.0.0' || ip === '255.255.255.255') return true;
        const first = parseInt(ip.split('.')[0], 10);
        if (first >= 224 && first <= 239) return true;
        return false;
    }

    function redactDiagnosticReport(data) {
        if (!data || typeof data !== 'object') return data;

        const terms = new Map();
        for (const [value, replacement] of [
            [data.wifi?.ssid, '<redacted_ssid>'],
            [data.wifi?.sta_ssid, '<redacted_ssid>'],
            [data.wifi?.ap_ssid, '<redacted_ssid>'],
            [data.device?.name, '<redacted_name>'],
            [data.device?.label, '<redacted_label>'],
            [data.device?.hostname, '<redacted_hostname>'],
            [data.device?.device_id, '<redacted_id>']
        ]) {
            if (typeof value !== 'string' || !value.length) continue;
            const term = value.toLowerCase();
            if (!terms.has(term)) terms.set(term, replacement);
        }

        const secretKey = /password|passphrase|secret|token|api_key|private_key|credentials/i;
        function collectSecrets(obj, withinSecret = false) {
            for (const [key, val] of Object.entries(obj)) {
                const secret = withinSecret || secretKey.test(key);
                if (secret && typeof val === 'string' && val) terms.set(val.toLowerCase(), '[REDACTED]');
                if (val && typeof val === 'object') collectSecrets(val, secret);
            }
        }
        collectSecrets(data);

        // Match once, longest identity first, so short names cannot alter a longer match or a placeholder.
        const identities = [...terms.keys()].sort((a, b) => b.length - a.length)
            .map(term => term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
        const identityAvailable = Boolean(data.device?.name && (data.wifi?.ssid || data.wifi?.sta_ssid));
        const patterns = [
            /(?<ipv6>(?<![\da-f:])(?:[\da-f]{0,4}:){2,}[\da-f:]*(?:\.[\da-f]+)*(?:%[\w-]+(?:\.[\w-]+)*)?)(?![\da-f:])/.source,
            /(?<mac>\b(?:[\da-f]{2}[:-]){5}[\da-f]{2}\b)/.source,
            /(?<ip>\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b)/.source,
            /(?<hostname>\b(?:[a-z\d][-a-z\d]*\.)+local\b)/.source
        ];
        const addresses = new RegExp('^(?:' + patterns.join('|') + ')$', 'i');
        const sensitive = new RegExp([...patterns, ...identities].join('|'), 'gi');
        const replacement = (match, ipv6, mac, ip, hostname) => {
            if (ipv6) {
                // A colon-separated MAC or timestamp can also match the IPv6 candidate.
                if (/^(?:[\da-f]{2}:){5}[\da-f]{2}$/i.test(ipv6)) mac = ipv6;
                else {
                    const address = ipv6.split('%')[0];
                    try {
                        const host = new URL('http://[' + address + ']/').hostname;
                        return host === '[::1]' || host === '[::]' || host.startsWith('[ff')
                            ? address : '<redacted_ipv6>';
                    } catch {
                        if (address.includes('::') || address.split(':').length >= 8) return '<redacted_ipv6>';
                        return terms.get(match.toLowerCase()) ?? match;
                    }
                }
            }
            if (mac) {
                if (isMulticastOrBroadcastMac(mac)) return mac;
                return mac.slice(0, 5) + (mac[2] + '**').repeat(4);
            }
            if (ip) return isMulticastOrLoopbackIp(ip) ? ip : ip.split('.').slice(0, 2).join('.') + '.x.x';
            if (hostname) return '<redacted_hostname>.local';
            return terms.get(match.toLowerCase());
        };

        // These fields contain protocol tokens or report metadata even if a user picks the same name.
        const structuredStrings = new Set([
            'capabilities.resources', 'capabilities.events', 'capabilities.protocol_version',
            'capabilities.operations.name', 'capabilities.operations.method', 'capabilities.operations.path',
            'capabilities.operations.fields', 'sampling.status', 'timestamp', 'fault_events.timestamp',
            'device.firmware_version', 'diagnostics.esp_idf_version', 'diagnostics.firmware_build_date',
            'diagnostics.recent_logs.level', 'last_motion.state',
            'device.chip', 'device.frontend', 'device.firmware', 'device.csi_profile', 'health.status',
            'wifi.band', 'wifi.apply_state', 'sensing.mode', 'sensing.detector', 'sensing.traffic_generator_mode',
            'sensing.csi_sample_spacing'
        ]);

        const transform = (key, val, path) => {
            const lowerKey = key.toLowerCase();

            if (lowerKey === 'credentials' || lowerKey.endsWith('_credentials')) {
                return undefined;
            }

            if (secretKey.test(lowerKey)) {
                if (typeof val === 'boolean') return val;
                return val == null ? val : '[REDACTED]';
            }

            if (path === 'device.name' && typeof val === 'string') return '<redacted_name>';
            if (path === 'device.label' && typeof val === 'string') return '<redacted_label>';
            if (lowerKey === 'hostname' && typeof val === 'string') return '<redacted_hostname>';
            if (['ssid', 'sta_ssid', 'ap_ssid'].includes(lowerKey) && typeof val === 'string') return '<redacted_ssid>';

            if (lowerKey === 'device_id' && typeof val === 'string') {
                return val.length > 8 ? `${val.slice(0, 4)}...${val.slice(-4)}` : '<redacted_id>';
            }

            if (typeof val === 'string') {
                if (structuredStrings.has(path)) return val;
                if (!identityAvailable && !addresses.test(val)) return '[REDACTED]';
                return val.replace(sensitive, replacement);
            }

            if (Array.isArray(val)) {
                return val.map((item) => transform(key, item, path)).filter((item) => item !== undefined);
            }

            if (val && typeof val === 'object') {
                const result = {};
                for (const [k, v] of Object.entries(val)) {
                    const transformed = transform(k, v, path ? path + '.' + k : k);
                    if (transformed !== undefined) result[k] = transformed;
                }
                return result;
            }

            return val;
        };

        return transform('', data, '');
    }

    function monitorCancelDiagnosticReport({ silent = false } = {}) {
        if (!monitorReportSampling) return;
        monitorReportSampling.cancel(silent);
    }

    function resetMonitorReportView() {
        monitorCancelDiagnosticReport({ silent: true });
        monitorReportJson = '';
        const progressEl = $('.js-mon-report-progress');
        const resultEl = $('.js-mon-report-result');
        const previewEl = $('.js-mon-report-preview');
        if (progressEl) progressEl.hidden = true;
        if (resultEl) resultEl.hidden = true;
        if (previewEl) previewEl.textContent = '';
    }

    function monitorStartDiagnosticReport({
        sampleDurationSec = 30,
        sampleIntervalMs = 1000
    } = {}) {
        if (monitorReportSampling || occupancyComparison.busy()) return Promise.resolve(null);
        const mode = conn.mode;
        const client = directClient;
        if (mode !== 'direct') {
            toast('Connect to a device before generating a diagnostic report.');
            return Promise.resolve(null);
        }
        if (!client?.connected) {
            toast('Direct HTTP connection is not ready. Connect and try again.');
            return Promise.resolve(null);
        }

        const session = directResourceSession(client);
        monitorReportJson = '';

        const progressEl = $('.js-mon-report-progress');
        const trackEl = $('.js-mon-report-track');
        const statusEl = $('.js-mon-report-status');
        const resultEl = $('.js-mon-report-result');
        const previewEl = $('.js-mon-report-preview');
        const copyBtn = $('.js-mon-report-copy');

        if (progressEl) progressEl.hidden = false;
        if (resultEl) resultEl.hidden = true;
        if (trackEl) trackEl.value = 0;
        if (statusEl) statusEl.textContent = `Sampling diagnostics (0/${sampleDurationSec}s)…`;

        const samples = {
            csi_occupancy: [],
            csi_accepted_pps: [],
            csi_filtered_pps: [],
            csi_hw_error_pps: [],
            csi_callback_pps: [],
            generator_pps: [],
            wifi_rssi_dbm: []
        };

        let startedAt = Date.now();
        const durationMs = sampleDurationSec * 1000;
        let samplesCollected = 0;
        const controller = new AbortController();

        return new Promise((resolve) => {
            const samplingState = {
                timer: null,
                cancel(silent = false) {
                    if (samplingState.timer) clearTimeout(samplingState.timer);
                    controller.abort();
                    monitorReportSampling = null;
                    occupancyComparison.sync();
                    if (progressEl) progressEl.hidden = true;
                    $('.js-mon-report-start')?.focus?.();
                    if (!silent) toast('Diagnostic report cancelled.');
                    resolve(null);
                }
            };
            monitorReportSampling = samplingState;
            occupancyComparison.sync();

            const isCurrent = () => {
                if (monitorReportSampling !== samplingState) return false;
                if (conn.mode === mode && client.connected && directClient === client
                    && directResourceSessions.get(client) === session) return true;
                samplingState.cancel(true);
                toast('Device disconnected while sampling diagnostics.');
                return false;
            };

            let available;
            let sampleFields = Object.keys(samples);
            const readResource = async (name, params = {}) => {
                try {
                    const options = { timeoutMs: 5000, signal: controller.signal };
                    if (name === 'sensing') return await readSensing(client, { ...options, refreshControls: true });
                    return await client.request('get', name, params, options);
                } catch {
                    return { error: 'unavailable' };
                }
            };

            const pollSample = async () => {
                if (!isCurrent()) return;
                if (!available) {
                    const catalog = await readResource('diagnostics');
                    if (!isCurrent()) return;
                    available = new Set(Array.isArray(catalog?.fields) ? catalog.fields.map(f => f.name) : []);
                    sampleFields = available.size ? sampleFields.filter(field => available.has(field))
                        : ['csi_occupancy', 'csi_accepted_pps', 'csi_filtered_pps', 'csi_hw_error_pps'];
                    startedAt = Date.now();
                }
                const pollStartedAt = Date.now();
                let values;
                try {
                    if (sampleFields.length) values = await client.request('get', 'diagnostics', { fields: sampleFields }, {
                        timeoutMs: Math.min(2000, sampleIntervalMs), signal: controller.signal
                    });
                } catch {
                    // Keep sampling after a missed read.
                }
                if (!isCurrent()) return;
                let collected = false;
                for (const [field, readings] of Object.entries(samples)) {
                    if (Number.isFinite(values?.[field])) {
                        readings.push(values[field]);
                        if (field.startsWith('csi_')) collected = true;
                    }
                }
                if (collected) samplesCollected++;
                const elapsedMs = Date.now() - startedAt;
                const pct = Math.min(100, Math.round(100 * elapsedMs / durationMs));
                if (trackEl) trackEl.value = pct;
                if (statusEl) statusEl.textContent = `Sampling diagnostics (${Math.min(Math.floor(elapsedMs / 1000), sampleDurationSec)}/${sampleDurationSec}s)…`;

                const remainingMs = durationMs - elapsedMs;
                if (remainingMs <= 0) {
                    await finishReport();
                } else {
                    const untilNextPoll = Math.max(0, sampleIntervalMs - (Date.now() - pollStartedAt));
                    samplingState.timer = setTimeout(pollSample, Math.min(untilNextPoll, remainingMs));
                }
            };

            const finishReport = async () => {
                if (monitorReportSampling !== samplingState) return;
                if (statusEl) statusEl.textContent = 'Reading device resources…';

                const diagnostics = {};
                const reportFields = [
                    'wifi_channel', 'free_memory_kb', 'minimum_free_memory_kb', 'loop_time_ms',
                    'csi_callbacks_total', 'csi_accepted_total', 'csi_filtered_total', 'csi_hw_error_total',
                    'csi_admitted_pps', 'csi_missing_slots_pps', 'csi_excess_pps', 'csi_stale_pps'
                ];

                const [capabilities, device, health, sensing, wifi] = await Promise.all([
                    readResource('capabilities'),
                    readResource('device'),
                    readResource('health'),
                    readResource('sensing'),
                    readResource('wifi')
                ]);
                if (!isCurrent()) return;
                const selected = reportFields.filter(field => available.has(field));
                for (let i = 0; i < selected.length; i += 4) {
                    const fields = selected.slice(i, i + 4);
                    const values = await readResource('diagnostics', { fields });
                    if (!isCurrent()) return;
                    for (const field of fields) diagnostics[field] = values?.[field] ?? null;
                }

                const comparison = occupancyComparison.report();
                const rawReport = {
                    timestamp: new Date().toISOString(),
                    sampling: {
                        duration_seconds: sampleDurationSec,
                        status: samplesCollected ? 'complete' : 'no_samples',
                        samples_collected: samplesCollected,
                        rates: Object.fromEntries(Object.entries(samples)
                            .filter(([name]) => name !== 'wifi_rssi_dbm')
                            .map(([name, readings]) => [name, calculateRateStats(readings)])),
                        wifi_rssi_dbm: calculateRateStats(samples.wifi_rssi_dbm)
                    },
                    diagnostics,
                    ...(comparison ? { occupancy_comparison: comparison } : {}),
                    last_motion: session?.motion ?? null,
                    fault_events: session ? session.faults.slice() : [],
                    capabilities,
                    device,
                    health,
                    sensing,
                    wifi
                };

                const browser = window.ESPectreBrowserSupport?.current;
                const revision = document.querySelector?.('meta[name="espectre-site-revision"]')?.content;
                const asset = document.querySelector?.('script[src*="/assets/js/monitor-tool.js"]')?.src;
                const sanitized = {
                    privacy: 'Generated locally. Network and device identifiers are masked. Review before sharing.',
                    source: mode,
                    client: {
                        site: ['espectre.dev', 'test.espectre.dev'].includes(window.location?.hostname)
                            ? window.location.hostname : 'local_or_custom',
                        site_revision: /^[a-f0-9]{40}$/i.test(revision) ? revision : null,
                        monitor_revision: asset?.match(/[?&]v=([a-f0-9]{12})(?:&|$)/i)?.[1] ?? null,
                        browser: browser?.browser ?? null,
                        browser_version: browser?.browserVersion ?? null
                    },
                    ...redactDiagnosticReport(rawReport)
                };
                monitorReportJson = JSON.stringify(sanitized, null, 2);

                if (previewEl) previewEl.textContent = monitorReportJson;
                if (progressEl) progressEl.hidden = true;
                if (resultEl) resultEl.hidden = false;
                if (copyBtn && typeof copyBtn.focus === 'function') copyBtn.focus();
                monitorReportSampling = null;
                occupancyComparison.sync();
                toast(samplesCollected ? 'Diagnostic report ready.' : 'No diagnostic samples received. The report contains device state only.');
                resolve(sanitized);
            };

            pollSample();
        });
    }

    async function monitorCopyDiagnosticReport() {
        if (!monitorReportJson) {
            toast('No diagnostic report available to copy.');
            return;
        }
        const fenced = '```json\n' + monitorReportJson + '\n```';
        const copyBtn = $('.js-mon-report-copy');
        try {
            if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
                await navigator.clipboard.writeText(fenced);
            } else if (typeof document !== 'undefined') {
                const ta = document.createElement('textarea');
                ta.value = fenced;
                ta.style.position = 'fixed';
                ta.style.opacity = '0';
                document.body.appendChild(ta);
                ta.select();
                try {
                    if (!document.execCommand('copy')) throw new Error('Copy was declined');
                } finally {
                    document.body.removeChild(ta);
                }
            }
            if (copyBtn) {
                const prevText = copyBtn.textContent;
                copyBtn.textContent = 'Copied!';
                setTimeout(() => {
                    if (copyBtn.textContent === 'Copied!') copyBtn.textContent = prevText;
                }, 2000);
            }
            toast('Fenced JSON copied to clipboard.');
        } catch (err) {
            console.warn('Clipboard write failed:', err);
            toast('Failed to copy to clipboard.');
        }
    }

    function monitorDownloadDiagnosticReport() {
        if (!monitorReportJson) {
            toast('No diagnostic report available to download.');
            return;
        }
        try {
            const blob = new Blob([monitorReportJson], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const link = document.createElement('a');
            link.href = url;
            link.download = `espectre-diagnostic-report-${Date.now()}.json`;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            setTimeout(() => URL.revokeObjectURL(url), 0);
            toast('Diagnostic report downloaded.');
        } catch (err) {
            console.warn('Download failed:', err);
            toast('Failed to download report.');
        }
    }

    // Devices that do not list limits.motion_hits accept counts up to 20.
    const LEGACY_MOTION_HITS_MAX = 20;

    function motionHitLimits() {
        const sdk = window.ESPectreMotionHitLimits;
        if (conn.mode !== 'direct') return sdk;
        const declared = directClient?.capabilities?.limits?.motion_hits;
        const valid = (value) => Number.isInteger(value) && value >= sdk.min && value <= sdk.max;
        if (!valid(declared?.min) || !valid(declared?.max) || declared.min > declared.max) {
            return { min: sdk.min, max: LEGACY_MOTION_HITS_MAX };
        }
        return { min: declared.min, max: declared.max };
    }

    function syncMotionHitLimits() {
        const { min, max } = motionHitLimits();
        for (const id of ['sense-motion-on', 'sense-motion-off']) {
            const input = document.getElementById(id);
            if (input) {
                input.min = min;
                input.max = max;
            }
        }
        const help = document.getElementById('sense-motion-hits-help');
        if (help) {
            help.textContent = `This device accepts up to ${max} readings.`;
            help.hidden = max >= window.ESPectreMotionHitLimits.max;
        }
    }

    function saveMotionHits(counts) {
        return runSensingCommand(
            { command: 'update_sensing', ...counts },
            'Saving advanced motion settings…',
            'Advanced motion settings updated.',
            () => setDemoMotionHits(counts.motion_on_hits, counts.motion_off_hits)
        );
    }

    function sameMotionHits(counts, snapshot) {
        return counts.motion_on_hits === snapshot?.motion_on_hits && counts.motion_off_hits === snapshot?.motion_off_hits;
    }

    function validMotionHit(count) {
        if (!Number.isInteger(count)) return false;
        const { min, max } = motionHitLimits();
        return count >= min && count <= max;
    }

    function renderMotionHits(snapshot, pending) {
        for (const key of ['on', 'off']) {
            const field = 'motion_' + key + '_hits';
            const input = document.getElementById('sense-motion-' + key);
            const count = snapshot[field];
            if (input && pending?.[field] === undefined && validMotionHit(count)
                    && !deferSensingNumber(input, count)) input.value = count;
        }
    }

    function awaitMotionEcho(client, counts) {
        return client.capabilities?.events?.includes('sensing') ? { phase: 'awaiting', counts } : null;
    }

    function applyMotionHitSnapshot(snapshot, { event = false } = {}) {
        const session = directClient && directResourceSessions.get(directClient);
        const pending = session?.motionEdits;
        if (!pending) return renderMotionHits(snapshot);
        if (pending.phase === 'reading' || !validMotionHit(snapshot.motion_on_hits)
                || !validMotionHit(snapshot.motion_off_hits)) return;
        if (pending.phase === 'writing') {
            // The old pair can still be in transit until we see the echo.
            // A conflicting pair must be verified before reusing either field.
            if (sameMotionHits(pending.counts, snapshot)) pending.echo = true;
            else if (pending.echo || !pending.before || !sameMotionHits(pending.before, snapshot)) pending.conflict = snapshot;
            return;
        }
        // A GET may overtake several older events on the stream. It confirms
        // the pair for writes, but only a matching event catches the stream up.
        if (!event) {
            session.motionEdits = awaitMotionEcho(directClient, snapshot);
            renderMotionHits(snapshot);
        } else if (pending.phase === 'awaiting' && sameMotionHits(pending.counts, snapshot)) {
            session.motionEdits = null;
            renderMotionHits(snapshot);
        } else {
            void reconcileMotionHits(directClient, session);
        }
    }

    function motionSessionCurrent(client, session) {
        return client === directClient && client.connected && directResourceSessions.get(client) === session;
    }

    // Only explicit edits made since the last PATCH may override the GET.
    async function reconcileMotionHits(client, session, queued = {}) {
        session.motionEdits = { phase: 'reading', queued };
        let snapshot;
        try {
            snapshot = await readConfirmedSensing(client, { refreshControls: true });
        } catch { /* Leave the pair unconfirmed until a later read succeeds. */ }
        if (!motionSessionCurrent(client, session)) return;
        const changed = Object.keys(queued).length > 0;
        if (!validMotionHit(snapshot?.motion_on_hits) || !validMotionHit(snapshot?.motion_off_hits)) {
            session.motionEdits = { phase: 'unconfirmed' };
            if (changed) toast('Could not verify the motion counts. Check the connection and try again.');
            return;
        }
        session.motionEdits = awaitMotionEcho(client, snapshot);
        renderMotionHits(snapshot, queued);
        if (changed) {
            const { motion_on_hits, motion_off_hits } = snapshot;
            await flushMotionHits(client, session, { motion_on_hits, motion_off_hits, ...queued });
        }
    }

    // The device requires a pair, but the queue contains only user edits.
    // Merge those fields with the last acknowledged pair, never a draft or SSE.
    async function flushMotionHits(client, session, counts) {
        let before = session.motionEdits?.counts || session.snapshots.get('sensing');
        while (motionSessionCurrent(client, session)) {
            const write = session.motionEdits = { phase: 'writing', before, counts, queued: {} };
            const saved = await saveMotionHits(counts);
            if (!motionSessionCurrent(client, session)) return;
            if (!saved) return reconcileMotionHits(client, session);
            const next = { ...counts, ...write.queued };
            if (write.conflict && !sameMotionHits(next, { ...write.conflict, ...write.queued })) {
                return reconcileMotionHits(client, session, write.queued);
            }
            if (!Object.keys(write.queued).length) {
                session.motionEdits = write.echo ? null : awaitMotionEcho(client, counts);
                return;
            }
            before = counts;
            counts = next;
        }
    }

    function monitorInit() {
        syncMonitorPresence();
        $('.js-mon-chart')?.addEventListener('keydown', event => {
            if (conn.mode !== 'demo' || ![' ', 'Enter'].includes(event.key)) return;
            event.preventDefault();
            if (!event.repeat) simulateDemoMotion();
        });
        $('.js-simulate-presence')?.addEventListener('click', () => updateDemoPresence(true));
        occupancyComparison.init();
        const diagnostics = $('.device-live-diagnostics');
        if (diagnostics) {
            diagnostics.addEventListener('toggle', syncDiagnosticsPolling);
        }
        $('.js-device-edit-connectivity').addEventListener('click', monitorEditOrCancel);
        bindDeviceNameEditor('monitor');
        bindThresholdControls();
        document.getElementById('sense-detector').addEventListener('change', () => {
            const detector = document.getElementById('sense-detector').value;
            syncSensingControls();
            runSensingCommand(
                { command: 'update_sensing', detector },
                'Changing detection mode…',
                'Detection mode updated.'
            );
        });
        const motionOnInput = document.getElementById('sense-motion-on');
        const motionOffInput = document.getElementById('sense-motion-off');
        syncMotionHitLimits();
        const applyMotionHits = changed => {
            const session = conn.mode === 'direct' && directClient?.connected ? directResourceSession(directClient) : null;
            const pending = session?.motionEdits;
            const field = changed === motionOnInput ? 'motion_on_hits' : 'motion_off_hits';
            const value = Number(changed.value);
            const boundsError = () => {
                const { min, max } = motionHitLimits();
                toast(`Enter a whole number from ${min} to ${max} for each reading count.`);
                return false;
            };
            if (!validMotionHit(value)) return boundsError();
            if (pending?.queued) {
                pending.queued[field] = value;
                return;
            }
            if (pending?.phase === 'unconfirmed') {
                void reconcileMotionHits(directClient, session, { [field]: value });
                return;
            }
            // Never include an uncommitted draft from the other input.
            const count = (input, field) => {
                if (input === changed) return value;
                const edit = sensingNumberEdits.get(input);
                return Number(pending?.counts[field] ?? edit?.latest ?? edit?.committed ?? edit?.initial ?? input.value);
            };
            const counts = {
                motion_on_hits: count(motionOnInput, 'motion_on_hits'),
                motion_off_hits: count(motionOffInput, 'motion_off_hits')
            };
            if (!Object.values(counts).every(validMotionHit)) return boundsError();
            if (session) void flushMotionHits(directClient, session, counts);
            else void saveMotionHits(counts);
        };
        for (const input of [motionOnInput, motionOffInput]) {
            bindSensingNumber(input, applyMotionHits, count => { input.value = count; });
        }
        $('.js-sense-recalibrate').addEventListener('click', beginCalibration);
        document.getElementById('sense-generator-mode').addEventListener('change', () => {
            const trafficGeneratorMode = document.getElementById('sense-generator-mode').value;
            syncSensingControls();
            runSensingCommand(
                { command: 'update_sensing', traffic_generator_mode: trafficGeneratorMode },
                'Changing the Wi-Fi traffic source…',
                'Wi-Fi traffic source updated.',
                () => {
                    demoSysinfoSnapshot.traffic_mode = trafficGeneratorMode;
                    applySensingSnapshot({ traffic_generator_mode: trafficGeneratorMode });
                }
            );
        });
        document.getElementById('sense-sample-spacing').addEventListener('change', monitorChangeSampleSpacing);
        document.getElementById('sense-raw-target').addEventListener('change', monitorChangeRawTarget);
        document.getElementById('sense-raw-target-manual').addEventListener('change', monitorChangeRawTarget);
        document.getElementById('sense-raw-target-refresh').addEventListener('click', monitorRefreshRawTrafficTargets);
        $('.js-mon-report-start')?.addEventListener('click', () => monitorStartDiagnosticReport());
        $('.js-mon-report-cancel')?.addEventListener('click', () => monitorCancelDiagnosticReport());
        $('.js-mon-report-copy')?.addEventListener('click', () => monitorCopyDiagnosticReport());
        $('.js-mon-report-download')?.addEventListener('click', () => monitorDownloadDiagnosticReport());
        window.addEventListener('resize', monitorResizeChart);
    }
