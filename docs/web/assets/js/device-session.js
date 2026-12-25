/*
 * ESPectre - Device session
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

    /* ==================================================== shared connection */

    const EVALUATION_INTERVAL_MS_DEFAULT = 250;
    const DIAGNOSTICS_POLL_INTERVAL_MS = 1000;
    const CALIBRATION_RECHECK_MS = 15000;
    const CALIBRATION_READY_CHECK_MS = 3000;
    const CALIBRATION_RETRY_MS = 1500;
    const CSI_TARGET_PPS_DEFAULT = 100;
    const CONFIG_VERIFICATION_INITIAL_DELAY_MS = 250;
    const CONFIG_VERIFICATION_RETRY_MS = 1500;
    const CONFIG_VERIFICATION_MAX_ATTEMPTS = 4;
    const WIFI_BSSID_VERIFICATION_TIMEOUT_MS = 75 * 1000;
    const OTA_TRACKING_TIMEOUT_MS = 120000;
    // About a minute of retries, enough for a reboot or a short Wi-Fi outage.
    const DIRECT_RECONNECT_DELAYS_MS = Object.freeze([
        500, 1500, 3000, 5000, 5000, 5000, 5000, 5000, 5000, 5000
    ]);
    const DIRECT_FULL_DEVICE_ID = /^[0-9a-f]{16}$/;
    const DIRECT_SHORT_DEVICE_ID = /^[0-9a-f]{6}$/;
    const DIRECT_CANONICAL_HOSTNAME = /^espectre-([0-9a-f]{16})\.local$/;

    class DirectConnectElement extends HTMLElement {
        connectedCallback() {
            if (this.dataset.rendered === 'true') return;
            const template = document.getElementById('direct-connect-template');
            if (!template) throw new Error('Direct connection template is unavailable');
            const surface = this.dataset.surface || 'configure';
            const fragment = template.content.cloneNode(true);
            const inputId = `${surface}-direct-endpoint`;
            const input = fragment.querySelector('.js-direct-endpoint');
            const label = fragment.querySelector('.js-direct-endpoint-label');
            input.id = inputId;
            label.htmlFor = inputId;
            this.replaceChildren(fragment);
            this.dataset.rendered = 'true';
        }
    }

    if (!customElements.get('espectre-direct-connect')) {
        customElements.define('espectre-direct-connect', DirectConnectElement);
    }

    class ConnectionPickerElement extends HTMLElement {
        connectedCallback() {
            if (this.dataset.rendered === 'true') return;
            const template = document.getElementById('connection-picker-template');
            if (!template) throw new Error('Connection picker template is unavailable');
            const surface = this.dataset.surface || 'monitor';
            const fragment = template.content.cloneNode(true);
            const fieldset = fragment.querySelector('.transport-choice');
            fieldset.setAttribute('aria-label', `${surface.replace('-', ' ')} connection method`);
            fragment.querySelectorAll('input[data-connection-mode]').forEach((radio) => {
                const mode = radio.dataset.connectionMode;
                const id = `${surface}-transport-${mode}`;
                radio.id = id;
                radio.name = `${surface}-transport`;
                fragment.querySelector(`label[data-connection-label="${mode}"]`).htmlFor = id;
            });
            fragment.querySelectorAll('[data-connection-panel]').forEach((panel) => {
                panel.dataset.connectionSurface = surface;
            });
            const direct = fragment.querySelector('espectre-direct-connect');
            direct.dataset.surface = surface;
            if (this.dataset.openView) direct.dataset.openView = this.dataset.openView;
            this.replaceChildren(fragment);
            this.querySelectorAll('input[data-connection-mode]').forEach((radio) => {
                radio.addEventListener('change', () => {
                    if (radio.checked) this.select(radio.value);
                });
            });
            this.dataset.rendered = 'true';
            this.select('direct');
        }

        select(mode) {
            const selectedMode = ['direct', 'demo', 'relay'].includes(mode) ? mode : 'direct';
            const radio = this.querySelector(`input[data-connection-mode="${selectedMode}"]`);
            if (radio) radio.checked = true;
            this.querySelectorAll('[data-connection-panel]').forEach((panel) => {
                panel.hidden = panel.dataset.connectionPanel !== selectedMode;
            });
        }
    }

    if (!customElements.get('espectre-connection-picker')) {
        customElements.define('espectre-connection-picker', ConnectionPickerElement);
    }

    let deviceToolsReady = false;
    const conn = {
        mode: null,             // 'direct' | 'demo'
        status: 'disconnected', // disconnected | connecting | connected
        movement: 0,
        threshold: 0.5,
        motion: false,
        evaluationIntervalMs: 0,
        csiTargetPps: 0,
        trafficGeneratorMode: '',
        deviceName: '',
        deviceId: '',
        generatedName: '',
        deviceLabel: '',
        deviceConfigSupported: false,
        frontend: '',
        chip: '',
        firmwareVersion: '',
        endpoint: '',
        deviceBannerSub: '—',
        connectedAt: 0,
        startedAt: 0,
        toolName: '',
        entryPoint: '',
        readyState: '',
        readyAt: 0,
        readyTracked: false
    };

    let directClient = null;
    let directDiscoveryClient = null;
    let directDiscoveryGeneration = 0;
    let directReconnectTimer = 0;
    let directReconnectAttempt = 0;
    let configClearReturnFocus = null;
    let configClearResolve = null;
    let demoTimer = null;
    let demoSysinfoSnapshot = null;
    let demoInputEnergy = 0;
    let demoMotionPulse = null;
    let demoPendingMotionHits = 0;
    let connectionCalloutTimer = null;
    let directCalloutVisible = false;
    const DIRECT_CALLOUT_DURATION_MS = 4000;
    const demoPointer = { id: null, x: null, y: null, t: 0 };
    let route = 'home';
    const LIVE_EXPERIENCE_ROUTES = new Set(['tool-game', 'tool-theremin', 'tool-breathing']);
    let pendingLiveDestination = '';
    const deviceNameEditorState = {
        configure: { editing: false, savePending: false },
        monitor: { editing: false, savePending: false }
    };
    let lastTrackedProfile = null;
    let currentWifiBssid = '';
    let otaSupported = null;
    let otaDefaultChannel = '';
    let otaChannelChanged = false;
    let otaModalReturnFocus = null;
    let otaTracking = null;
    let pendingConfigVerification = null;
    let activeDeviceView = 'live';

    const sysinfoBoolean = (value) => value === true || value === 'true' || value === '1';

    function applyConfigureCapabilities(snapshot) {
        $$('[data-capability]').forEach((element) => {
            const capability = element.dataset.capability;
            if (!Object.prototype.hasOwnProperty.call(snapshot, capability)) return;
            element.hidden = !sysinfoBoolean(snapshot[capability]);
        });
        $$('[data-capability-unavailable]').forEach((element) => {
            const capability = element.dataset.capabilityUnavailable;
            if (!Object.prototype.hasOwnProperty.call(snapshot, capability)) return;
            element.hidden = sysinfoBoolean(snapshot[capability]);
        });
        $$('[data-capability-any]').forEach((element) => {
            const capabilities = element.dataset.capabilityAny.split(/\s+/).filter(Boolean);
            if (!capabilities.some((key) => Object.prototype.hasOwnProperty.call(snapshot, key))) return;
            element.hidden = !capabilities.some((key) => sysinfoBoolean(snapshot[key]));
        });
    }

    /*
     * Both detection profiles emit a probability on an absolute 0..1 scale, so
     * the display maps the value directly. Scaling against the threshold
     * would saturate well before 1 and hide how far past it a reading is.
     */
    function energyFraction() {
        return Math.min(1, Math.max(0, conn.movement));
    }

    function setStatus(status) {
        if (conn.status === 'connected' && status !== 'connected') {
            if (route === 'tool-breathing') window.breathingStop?.();
            if (route === 'tool-game' && conn.mode === 'direct') window.gamePause?.();
        }
        const enteringDirectConnection = status === 'connected'
            && conn.status !== 'connected'
            && conn.mode === 'direct';
        if (status !== 'connected') clearDirectConnectionCallout();
        conn.status = status;
        if (enteringDirectConnection) showDirectConnectionCallout();
        renderConnection();
        if (route === 'tool-breathing' && status === 'connected') window.breathingResize?.();
    }

    function connectionIntentRoute() {
        return pendingLiveDestination || route;
    }

    function rememberLiveDestination(routeName = route) {
        if (LIVE_EXPERIENCE_ROUTES.has(routeName)) pendingLiveDestination = routeName;
    }

    function completeLiveConnectionNavigation() {
        const destination = pendingLiveDestination;
        pendingLiveDestination = '';
        if (destination && routeRegistry.has(destination)) {
            if (route !== destination) window.navigateToRoute(destination);
            return;
        }
        if (route === 'tool-monitor' || route === 'tool-configure') {
            setDeviceView('live', { focus: true });
        }
    }

    function rememberConnectionOrigin() {
        const origin = connectionIntentRoute();
        conn.toolName = toolNameForRoute(origin);
        conn.entryPoint = toolNameForRoute(origin);
        conn.startedAt = Date.now();
        conn.readyState = '';
        conn.readyAt = 0;
        conn.readyTracked = false;
    }

    function connectionParams() {
        return {
            tool_name: conn.toolName || activeToolName(),
            entry_point: conn.entryPoint || activeToolName()
        };
    }

    function connectionTransport() {
        if (conn.mode === 'direct') return 'direct_http';
        if (conn.mode === 'demo') return 'simulation';
        return 'direct_http';
    }

    function connectionInputMode() {
        if (conn.mode === 'demo') return 'demo';
        return 'direct';
    }

    function hasLiveDetection() {
        return conn.status === 'connected' && ['demo', 'direct'].includes(conn.mode);
    }

    function setDeviceView(view, { focus = false } = {}) {
        const targetRoute = view === 'connectivity' ? 'tool-configure' : 'tool-monitor';
        activeDeviceView = targetRoute === 'tool-configure' ? 'connectivity' : 'live';
        if (route !== targetRoute) {
            window.navigateToRoute(targetRoute);
            return;
        }
        const targetPanel = document.querySelector(
            `[data-page="${targetRoute}"] .device-view[data-device-view="${activeDeviceView}"]`
        );
        if (focus && targetPanel) {
            if (!targetPanel.hasAttribute('tabindex')) targetPanel.setAttribute('tabindex', '-1');
            targetPanel.focus({ preventScroll: true });
        }
        if (targetRoute === 'tool-monitor') {
            monitorResizeChart();
        }
        syncDiagnosticsPolling();
    }

    function applySensingSnapshot(snapshot, options) {
        const detection = snapshot.detection || {};
        const detector = snapshot.detector || detection.algorithm;
        const threshold = Number(snapshot.threshold ?? detection.threshold);
        const detectorSelect = document.getElementById('sense-detector');
        const trafficGeneratorSelect = document.getElementById('sense-generator-mode');
        const sampleSpacingSelect = document.getElementById('sense-sample-spacing');
        applySensingThreshold(threshold);
        if (detector && detectorSelect) {
            detectorSelect.value = detector;
        }
        applyMotionHitSnapshot(snapshot, options);
        if (snapshot.csi_sample_spacing !== undefined && sampleSpacingSelect) {
            sampleSpacingSelect.value = snapshot.csi_sample_spacing;
        }
        const trafficGeneratorMode = snapshot.traffic_mode || snapshot.traffic_generator_mode;
        if (trafficGeneratorMode) {
            conn.trafficGeneratorMode = trafficGeneratorMode;
            if (trafficGeneratorSelect) {
                trafficGeneratorSelect.value = trafficGeneratorMode;
            }
        }
        syncSensingControls();
        applyRawTrafficSettings(snapshot);
        applySensingCadence(snapshot);
    }

    function positiveInt(value) {
        const n = Number(value);
        return Number.isInteger(n) && n > 0 ? n : 0;
    }

    function evaluationIntervalMs() {
        return conn.evaluationIntervalMs || EVALUATION_INTERVAL_MS_DEFAULT;
    }

    function motionIntervalMs() {
        const session = directClient && directResourceSessions.get(directClient);
        return conn.evaluationIntervalMs || session?.motionIntervalMs || EVALUATION_INTERVAL_MS_DEFAULT;
    }

    function csiTargetPps() {
        return conn.csiTargetPps || CSI_TARGET_PPS_DEFAULT;
    }

    function resetSensingCadence() {
        conn.evaluationIntervalMs = 0;
        conn.csiTargetPps = 0;
    }

    function applySensingCadence(snapshot) {
        if (!snapshot || typeof snapshot !== 'object') return;
        const evaluation = positiveInt(snapshot.evaluation_interval_ms);
        const pps = positiveInt(snapshot.csi_target_pps);
        if (evaluation) conn.evaluationIntervalMs = evaluation;
        if (pps) conn.csiTargetPps = pps;
        syncDiagnosticsPolling();
    }

    function syncTrafficGeneratorOptions() {
        const select = document.getElementById('sense-generator-mode');
        const wifiRawOption = select && Array.from(select.options).find((option) => option.value === 'wifi_raw');
        if (wifiRawOption) {
            const unsupported = conn.chip.replaceAll('-', '') === 'ESP32C6';
            wifiRawOption.hidden = unsupported;
            wifiRawOption.disabled = unsupported;
        }
    }

    function syncSensingControls() {
        if (typeof occupancyComparison !== 'undefined') occupancyComparison.sync();
        syncTrafficGeneratorOptions();
        syncMotionHitLimits();
        const detector = document.getElementById('sense-detector')?.value;
        const trafficMode = document.getElementById('sense-generator-mode')?.value;
        $$('[data-device-command]').forEach((panel) => {
            const field = panel.dataset.sensingField;
            const supported = conn.mode === 'demo'
                || !monitor.commandCatalogReady
                || (monitor.commands.has(panel.dataset.deviceCommand)
                    && (!field || !monitor.sensingFields || monitor.sensingFields.has(field)));
            const calibration = panel.dataset.deviceCommand === 'recalibrate';
            const lightweightOnly = calibration && detector !== 'lightweight';
            const trafficModeMismatch = panel.dataset.trafficMode && panel.dataset.trafficMode !== trafficMode;
            panel.hidden = !supported || lightweightOnly || !!trafficModeMismatch;
            panel.querySelectorAll('button, input, select').forEach((control) => {
                control.disabled = panel.hidden || (calibration && (conn.mode === 'demo' || monitor.calibrating))
                    || (conn.mode !== 'demo' && !hasLiveDetection());
            });
        });
        $$('.live-sensing-controls details.config-advanced').forEach((details) => {
            details.hidden = ![...details.querySelectorAll('[data-device-command]')]
                .some((panel) => !panel.hidden);
        });
        syncRawTrafficTargetControls();
    }

    // A readable sensing resource alone does not guarantee live calibration updates.
    function calibrationSessionFor(client) {
        const events = client?.capabilities?.events;
        if (!client?.connected || client !== directClient || conn.mode !== 'direct'
                || client.compatible === false || !Array.isArray(events) || !events.includes('sensing')) return null;
        return directResourceSession(client);
    }

    function calibrationActive() {
        return !!calibrationSessionFor(directClient) && monitor.calibrating;
    }

    function supportsRoomCalibration(snapshot) {
        return snapshot.enabled === true && snapshot.mode === 'sensing' && snapshot.detector === 'lightweight';
    }

    function currentCalibration() {
        return conn.status === 'connected' && calibrationSessionFor(directClient)?.calibration.active;
    }

    function syncCalibrationDialog() {
        const dialog = document.getElementById('calibration-dialog');
        if (!dialog) return;
        const active = currentCalibration();
        const show = active && !active.hidden && !$('.js-occ-dialog')?.open
            && !document.body.classList.contains('modal-open');
        if (show && !dialog.open) {
            // Moving focus can commit an unfinished edit. Keep the callout available instead.
            if (['INPUT', 'TEXTAREA'].includes(document.activeElement?.tagName)) active.hidden = true;
            else dialog.showModal();
        }
        if (!show && dialog.open) dialog.close();
        if (active) $('.js-calibration-delay').hidden = !active.delayed;
        syncConnectionCallout();
    }

    function hideCalibrationDialog(hidden) {
        const active = currentCalibration();
        if (active) active.hidden = hidden;
        syncCalibrationDialog();
    }

    function clearCalibrationTimer() {
        clearTimeout(monitor.calibrationTimer);
        monitor.calibrationTimer = null;
    }

    function clearPendingThreshold(state) {
        clearTimeout(state.thresholdTimer);
        state.thresholdTimer = null;
        state.pendingThreshold = null;
    }

    function recordCalibrationWrite(state, fields) {
        const owner = state.active || state.request || state;
        const field = 'threshold' in fields ? 'threshold' : 'detector';
        // An idle detector switch can cancel an unseen start on older firmware.
        // Its guard expires on a confirmed return to Lightweight, even if the
        // intermediate High Accuracy event was lost. Keep manual edits separate.
        const edit = { field, value: fields[field], outcome: 'pending' };
        if (owner === state && field === 'detector' && fields.detector === 'lightweight') {
            edit.resumes = state.edits.filter(item => item.field === field);
            if (!edit.resumes.length) return null;
        }
        (owner.edits ??= []).push(edit);
        state.pendingThreshold?.edits.push(edit);
        return edit;
    }

    function settleCalibrationWrite(session, edit, outcome) {
        const state = session.calibration;
        // Only a confirmed return cancels earlier detector writes. If the
        // return fails, each earlier write still has its own outcome.
        if (edit.outcome === 'superseded') return;
        if (edit.resumes && outcome === 'accepted') {
            for (const prior of edit.resumes) prior.outcome = 'superseded';
            outcome = 'superseded';
        }
        edit.outcome = outcome;
        // While idle, retain the last write per field until the device echoes
        // it. A later rejection cannot erase that write or its earlier echo.
        const index = state.edits.indexOf(edit);
        if (index >= 0) {
            if (outcome === 'rejected') state.edits.splice(index, 1);
            else if (outcome === 'superseded') state.edits = state.edits.filter(other => other.outcome !== 'superseded');
            else state.edits = state.edits.filter((other, i) => i >= index || other.field !== edit.field);
        }
        if (state.pendingThreshold?.edits.includes(edit)) checkPendingThreshold(session);
    }

    function checkPendingThreshold(session) {
        const state = session.calibration;
        const pending = state.pendingThreshold;
        // Only definite rejections preserve an observation. A lost ACK can
        // still mean the device applied the edit.
        if (!pending.edits.some(edit => edit.resumes && edit.outcome === 'pending')
                && pending.edits.some(edit => edit.outcome === 'accepted' || edit.outcome === 'unknown')) return clearPendingThreshold(state);
        if (!pending.confirmed) return checkThresholdReadiness(state, pending);
        if (!pending.edits.some(edit => edit.outcome === 'pending')) reportCalibrationThreshold(session, pending.sample);
    }

    function sameCalibrationSource(left, right) {
        return left.traffic_generator_mode === right.traffic_generator_mode
            && (left.traffic_generator_mode !== 'wifi_raw'
                || left.traffic_generator_target_mac === right.traffic_generator_target_mac);
    }

    function sameSensingThreshold(left, right) {
        return Number.isFinite(left) && Number.isFinite(right) && Math.fround(left) === Math.fround(right);
    }

    // The detector refills its window after calibration. If its ready event is
    // lost, check once without keeping the dialog open or polling an idle device.
    function checkThresholdReadiness(state, pending) {
        if (state.thresholdTimer) return;
        const client = directClient;
        state.thresholdTimer = setTimeout(async () => {
            if (state !== calibrationSessionFor(client)?.calibration || state.pendingThreshold !== pending) return;
            try {
                await readSensing(client, { refreshControls: true, retryTransportErrors: false });
            } catch { /* Without confirmation there is no threshold to report. */ }
            if (state.pendingThreshold === pending && !pending.confirmed) clearPendingThreshold(state);
        }, CALIBRATION_READY_CHECK_MS);
    }

    function observeCalibrationThreshold(session, snapshot, previous, restoring) {
        const state = session.calibration;
        // A detector switch can publish an idle Lightweight snapshot before the
        // new detector. Keep the end value only if the same detector becomes ready.
        if (previous && !previous.excludeThreshold
                && sameCalibrationSource(previous.source, snapshot)
                && previous.source.calibration_id === snapshot.calibration_id) {
            state.pendingThreshold = { sample: snapshot, edits: previous.edits };
        }
        const pending = state.pendingThreshold;
        if (!pending) return;
        const { sample } = pending;
        if (restoring || !supportsRoomCalibration(snapshot)
                || sample.calibration_id !== snapshot.calibration_id
                || (snapshot.calibration_id !== undefined && snapshot.calibration_result !== 'success')
                || !sameCalibrationSource(sample, snapshot)
                || !sameSensingThreshold(snapshot.threshold, sample.threshold)
                || sample.threshold < 0 || sample.threshold > 1) {
            clearPendingThreshold(state);
            return;
        }
        if (typeof snapshot.ready !== 'boolean') return clearPendingThreshold(state);
        pending.confirmed = snapshot.ready;
        checkPendingThreshold(session);
    }

    function reportCalibrationThreshold(session, sample) {
        clearPendingThreshold(session.calibration);
        // The handshake verifies the device before the connection UI refreshes.
        const device = session.snapshots.get('device');
        const firmware = device ? device.firmware_version || device.firmware || device.version : conn.firmwareVersion;
        const chip = device ? device.chip : conn.chip;
        track('calibration_observed', {
            threshold: sample.threshold, detector: sample.detector,
            ...(sample.traffic_generator_mode && { traffic_generator_mode: sample.traffic_generator_mode }),
            ...(firmware && { firmware_version: firmware }),
            ...(chip && { chip: String(chip).toLowerCase() })
        });
    }

    function clearCalibrationGap(state) {
        if (state.streamGap?.retryTimer) clearTimeout(state.streamGap.retryTimer);
        state.streamGap = null;
    }

    // The counter belongs to one device boot. A new Direct session starts
    // without a high-water mark, including after a reconnect or firmware change.
    function acceptCalibrationSnapshot(session, snapshot, client, event) {
        if (typeof snapshot?.calibrating !== 'boolean') return false;
        const state = session.calibration;
        const { calibration_id: id, calibration_result: result, calibration_reason: reason } = snapshot;
        if (id === undefined && result === undefined && reason === undefined) {
            return !state.cycle && (!event || !deferCalibrationEvent(session, client, snapshot));
        }
        if (!Number.isInteger(id) || id < 0 || id > 0xffffffff
                || snapshot.calibrating !== (result === 'running')) return false;
        if (id === 0) {
            if (reason !== 'none' || result !== 'none') return false;
        } else if (!['boot', 'manual', 'automatic', 'settings_change'].includes(reason)
                || !['running', 'success', 'failure', 'cancelled'].includes(result)) return false;
        const last = state.cycle;
        if (last && last.id === id) {
            // A completed cycle cannot restart or change its outcome.
            if (last.reason !== reason || (last.result !== 'running' && last.result !== result)) return false;
            if (event && state.request && !snapshot.calibrating) return false;
        } else if (last?.id && (!id || ((id - last.id) >>> 0) >= 0x80000000)) {
            return false;
        }
        state.cycle = { id, reason, result };
        return true;
    }

    // Older firmware has no common cycle ID for GET and SSE. Only the
    // stream can close a stream-confirmed start without another GET.
    function deferCalibrationEvent(session, client, snapshot) {
        const { active, request, streamGap } = session.calibration;
        if (snapshot.calibrating && supportsRoomCalibration(snapshot)) {
            // Until the first idle event, repeated starts can all belong
            // to the cycle already measured by GET.
            if (!streamGap) {
                if (!active || active.stream === 'current') return false;
                // A GET may already see another traffic source. Until the
                // stream reaches idle only a new GET can confirm a switch.
                if (sameCalibrationSource(active.source, snapshot)) return active.stream === 'replay';
                verifyCalibrationEvent(session, client, active);
                return true;
            }
            // A whole cycle completed via GET. The stream may be replaying it.
            session.sensing.ambiguousStarts++;
            streamGap.phase = 'running';
            verifyCalibrationEvent(session, client, streamGap);
            return true;
        }
        if (streamGap?.phase) {
            streamGap.phase = 'ended';
            if (streamGap.checking) return true;
            clearCalibrationGap(session.calibration);
        }
        if (request) return true;
        if (!active || (active.stream === 'current' && (!supportsRoomCalibration(snapshot)
                || sameCalibrationSource(active.source, snapshot)))) return false;
        active.stream = 'unconfirmed';
        verifyCalibrationEvent(session, client, active);
        return true;
    }

    async function verifyCalibrationEvent(session, client, transition, retry = false) {
        if (transition.checking) {
            // The pending GET may predate a newer start as well as a real end.
            transition.checkAgain = true;
            return;
        }
        if (transition.retryTimer) return;
        transition.checking = true;
        const state = session.calibration;
        try {
            // A GET already in flight may have sampled the device before this
            // event. Coalesce the burst and recheck only if still ambiguous.
            const earlier = currentSensingRead(session.sensing);
            if (earlier?.inFlight) await earlier.result.catch(() => {});
            for (let attempt = 0; attempt < 2; attempt++) {
                if (calibrationSessionFor(client) !== session
                        || (state.active !== transition && state.streamGap !== transition)
                        || transition.stream === 'current') return;
                transition.checkAgain = false;
                try {
                    await readSensing(client, { refreshControls: true, retryTransportErrors: false });
                } catch (error) {
                    // A newer idle event also warrants a fresh read when
                    // the previous check lost its response.
                    if (!transition.checkAgain) throw error;
                }
                if (!transition.checkAgain) return;
            }
        } catch {
            // Handle a lost response just like two interrupted reads below.
        } finally {
            transition.checking = false;
            if (state.streamGap === transition && transition.phase === 'ended') clearCalibrationGap(state);
        }
        // An unconfirmed start has no periodic check yet. Retry it once.
        if (!retry && state.streamGap === transition && calibrationSessionFor(client) === session) {
            transition.retryTimer = setTimeout(() => {
                transition.retryTimer = null;
                return verifyCalibrationEvent(session, client, transition, true);
            }, CALIBRATION_RETRY_MS);
        }
    }

    function observeCalibration(session, snapshot, client, event) {
        const state = session.calibration;
        const previous = state.active;
        const active = snapshot.calibrating && supportsRoomCalibration(snapshot);
        const restoring = typeof occupancyComparison !== 'undefined' && occupancyComparison.restoring();
        if (active) {
            clearPendingThreshold(state);
            // A source setter may publish before its worker restarts. On
            // numbered firmware only a new ID starts a new calibration.
            const gap = state.streamGap;
            if (!previous || (state.cycle ? previous.source.calibration_id !== snapshot.calibration_id
                    : !sameCalibrationSource(previous.source, snapshot))) {
                // In-flight writes belong to the connection. A replacement
                // cycle must wait for them even if the previous cycle vanished.
                const edits = new Set([...state.edits, ...(state.request?.edits || [])]);
                for (const edit of session.sensing.writes.values()) if (edit) edits.add(edit);
                const stream = gap?.phase === 'running' ? 'replay' : 'unconfirmed';
                state.active = { source: snapshot, hidden: false, delayed: false, excludeThreshold: restoring, edits: [...edits], stream };
                clearCalibrationTimer();
            }
            if (event || state.cycle) state.active.stream = 'current';
            state.edits = [];
            clearCalibrationGap(state);
            state.request = null;
            scheduleCalibrationCheck(client, CALIBRATION_RECHECK_MS);
            if (gap?.phase === 'ended') verifyCalibrationEvent(session, client, state.active);
        } else {
            if (!state.cycle && ((previous && previous.stream !== 'current')
                    || (!event && state.edits.some(edit => edit.field === 'threshold')))) {
                state.streamGap ??= {};
            }
            if (state.edits.length) state.edits = event
                ? state.edits.filter(edit => edit.field === 'threshold'
                    ? !sameSensingThreshold(snapshot.threshold, edit.value) : snapshot.detector !== edit.value) : [];
            if (previous && previous.source.calibration_id === snapshot.calibration_id
                    && snapshot.calibration_result === 'failure' && !restoring && !previous.excludeThreshold) {
                toast('Calibration failed. Keep the room still and try again.');
            }
            observeCalibrationThreshold(session, snapshot, previous, restoring);
            // An idle event alone cannot cancel a scheduled post-acceptance check.
            if (!previous && (!monitor.calibrating || monitor.calibrationTimer || state.starting)) return;
            state.request = null;
            state.active = null;
            clearCalibrationTimer();
        }
        setCalibrationBusy(active || state.starting);
    }

    // Only recheck while busy. A missed end event must not leave the UI stuck,
    // and a long calibration must not enable a second POST on a timer.
    function scheduleCalibrationCheck(client, delay) {
        if (monitor.calibrationTimer) return;
        monitor.calibrationTimer = setTimeout(async () => {
            monitor.calibrationTimer = null;
            const session = calibrationSessionFor(client);
            if (!session) return;
            const state = session.calibration;
            const active = state.active;
            if (active) active.delayed = true;
            try {
                await readSensing(client, { refreshControls: true });
            } catch (error) {
                if (calibrationSessionFor(client) !== session || state.active !== active
                        || monitor.calibrationTimer) return;
                // A concurrent edit can invalidate even the first post-acceptance check.
                if (active || error?.code === 'settings_changed') {
                    syncCalibrationDialog();
                    scheduleCalibrationCheck(client, delay);
                } else if (!state.starting) {
                    state.request = null;
                    setCalibrationBusy(false);
                }
            }
        }, delay);
    }

    function setCalibrationBusy(busy) {
        monitor.calibrating = !!busy;
        if (!monitor.calibrating && monitor.calibrationTimer) clearCalibrationTimer();
        const button = $('.js-sense-recalibrate');
        if (button) {
            button.dataset.idle ??= button.textContent;
            button.textContent = monitor.calibrating ? button.dataset.busy : button.dataset.idle;
            button.setAttribute('aria-busy', monitor.calibrating ? 'true' : 'false');
        }
        syncSensingControls();
        syncCalibrationDialog();
    }

    function scheduleCalibrationIdle(delayMs) {
        clearTimeout(monitor.calibrationTimer);
        monitor.calibrationTimer = setTimeout(() => setCalibrationBusy(false), delayMs);
    }

    function applyDeviceIdentity(data) {
        if (!data || typeof data !== 'object') return;
        if (data.device_id) adoptDeviceId(data.device_id);
        if (data.frontend) conn.frontend = String(data.frontend);
        if (data.name) conn.generatedName = data.name;
        if (data.label !== undefined) conn.deviceLabel = data.label;
        if (data.supports_device_config !== undefined) {
            conn.deviceConfigSupported = sysinfoBoolean(data.supports_device_config);
        }
        if (data.label || data.name) {
            conn.deviceName = data.label || data.name;
        }
        if (data.chip) conn.chip = String(data.chip).toUpperCase();
        syncTrafficGeneratorOptions();
        if (data.firmware_version || data.firmware || data.version) {
            conn.firmwareVersion = data.firmware_version || data.firmware || data.version;
        }
    }

    function renderDeviceIdentity(identity = conn) {
        const write = (selector, value) => {
            $$(selector).forEach((el) => { el.textContent = value || '—'; });
        };
        write('.js-menu-frontend', formatFrontendLabel(identity.frontend));
        write('.js-menu-chip', identity.chip);
        write('.js-menu-device-id', identity.deviceId);
        write('.js-menu-firmware', identity.firmwareVersion);
    }

    function formatFrontendLabel(frontend) {
        const value = String(frontend || '');
        const labels = { native: 'Native', esphome: 'ESPHome', matter: 'Matter', micro: 'Micro-ESPectre' };
        return labels[value.toLowerCase()] || value;
    }

    function formatDeviceIdentityLine(frontend, chip, deviceId, firmware) {
        const parts = [];
        if (frontend) parts.push('Frontend ' + formatFrontendLabel(frontend));
        if (chip) parts.push('Chip ' + chip);
        if (deviceId) parts.push('Device ID ' + deviceId);
        if (firmware) parts.push('Firmware ' + firmware);
        return parts.join(' · ');
    }

    function deviceNameEditorElements(surface) {
        return {
            editor: $(`.js-${surface}-name-editor`),
            trigger: $(`.js-${surface}-name-trigger`),
            display: $(`.js-${surface}-name-display`),
            input: $(`.js-${surface}-name-input`)
        };
    }

    function renderDeviceNameEditor(surface) {
        const state = deviceNameEditorState[surface];
        const { editor, trigger, display, input } = deviceNameEditorElements(surface);
        if (!state || !editor || !trigger || !display || !input) return;

        const displayName = conn.deviceLabel || conn.generatedName || conn.deviceId
            || conn.deviceName || 'ESPectre';
        const canEdit = conn.status === 'connected'
            && (conn.mode === 'direct' || conn.mode === 'demo')
            && conn.deviceConfigSupported;
        display.textContent = displayName;
        trigger.disabled = !canEdit || state.savePending;
        trigger.setAttribute('aria-label', canEdit
            ? (conn.deviceLabel ? 'Edit device name' : 'Set device name')
            : 'Device name (read-only)');
        trigger.title = canEdit ? 'Click to edit the device name' : 'Managed by the connected firmware';
        trigger.hidden = state.editing;
        input.hidden = !state.editing;
        input.disabled = state.savePending;
        if (!state.editing) input.value = conn.deviceLabel || '';
        editor.setAttribute('aria-busy', String(state.savePending));
        if (surface === 'configure') {
            const identity = $('.js-configure-device-banner-sub');
            if (identity) {
                identity.textContent = formatDeviceIdentityLine(
                    conn.frontend,
                    conn.chip,
                    conn.deviceId,
                    conn.firmwareVersion
                ) || '—';
            }
        }
    }

    function renderConfigureDeviceNameEditor() {
        renderDeviceNameEditor('configure');
    }

    function renderConfigureAvailability() {
        const esphome = conn.frontend.toLowerCase() === 'esphome';
        const matter = conn.frontend.toLowerCase() === 'matter';
        const nameNote = $('.js-configure-name-unavailable');
        const wifiNote = $('.js-wifi-unavailable');
        const mqttNote = $('.js-mqtt-unavailable');
        if (nameNote) {
            nameNote.hidden = conn.status !== 'connected' || conn.mode === 'demo'
                || conn.deviceConfigSupported;
            nameNote.textContent = 'The installed firmware does not allow the device name to be changed here.';
        }
        if (wifiNote) {
            wifiNote.textContent = esphome || matter
                ? 'You can view Wi-Fi status and choose an access point here, but this firmware manages the network name and password elsewhere.'
                : 'The installed firmware does not make Wi-Fi details available here.';
        }
        if (mqttNote) {
            mqttNote.textContent = esphome
                ? 'This ESPHome firmware manages MQTT in its ESPHome configuration. Change it through the ESPHome API or the adopted YAML file.'
                : 'The installed firmware does not allow MQTT settings to be changed here.';
        }
    }

    function renderMonitorDeviceNameEditor() {
        renderDeviceNameEditor('monitor');
    }

    function startDeviceNameEdit(surface) {
        const state = deviceNameEditorState[surface];
        const { trigger, input } = deviceNameEditorElements(surface);
        if (!state || !trigger || !input || trigger.disabled || state.savePending) return;
        state.editing = true;
        input.value = conn.deviceLabel || '';
        renderDeviceNameEditor(surface);
        requestAnimationFrame(() => {
            input.focus();
            input.select();
        });
    }

    function cancelDeviceNameEdit(surface) {
        const state = deviceNameEditorState[surface];
        if (!state || !state.editing) return;
        state.editing = false;
        renderDeviceNameEditor(surface);
        const { trigger } = deviceNameEditorElements(surface);
        if (trigger) trigger.focus();
    }

    async function saveDeviceNameOnBlur(surface) {
        const state = deviceNameEditorState[surface];
        if (!state || !state.editing || state.savePending) return;
        const { input } = deviceNameEditorElements(surface);
        const label = input ? input.value.trim() : '';
        const previousLabel = conn.deviceLabel;
        const previousName = conn.deviceName;
        state.editing = false;
        if (label === previousLabel) {
            renderDeviceNameEditor(surface);
            return;
        }

        state.savePending = true;
        conn.deviceLabel = label;
        conn.deviceName = label || conn.generatedName || 'ESPectre';
        renderConnection();
        const saved = await cfgSaveDeviceLabel(label);
        if (!saved) {
            conn.deviceLabel = previousLabel;
            conn.deviceName = previousName;
        }
        state.savePending = false;
        renderConnection();
    }

    function bindDeviceNameEditor(surface) {
        const { trigger, input } = deviceNameEditorElements(surface);
        trigger.addEventListener('click', () => startDeviceNameEdit(surface));
        input.addEventListener('blur', () => saveDeviceNameOnBlur(surface));
        input.addEventListener('keydown', (event) => {
            // Some IMEs report the final composition key after compositionend.
            if (event.isComposing || event.keyCode === 229) return;
            if (event.key === 'Enter') {
                event.preventDefault();
                input.blur();
            } else if (event.key === 'Escape') {
                event.preventDefault();
                cancelDeviceNameEdit(surface);
            }
        });
    }

    function adoptDeviceId(deviceId) {
        const next = String(deviceId || '').trim();
        if (!next) return;
        const previous = String(conn.deviceId || '').trim();
        conn.deviceId = next;
        const switched = previous && previous !== next;
        if (!switched) return;
        applyConfigureMqttDefaults();
        cancelWifiScan({ clear: true });
        monitor.handoffReady = false;
        resetSensingCadence();
        resetMonitorLiveView();
        resetOtaChannelSelection();
    }

    function markToolReady(readiness) {
        if (!conn.mode || conn.status !== 'connected') return;
        if (!conn.readyState) conn.readyAt = Date.now();
        conn.readyState = readiness;
        if (conn.readyTracked) return;
        conn.readyTracked = track('tool_ready', {
            ...connectionParams(),
            transport: connectionTransport(),
            input_mode: connectionInputMode(),
            readiness,
            latency_ms: Math.max(0, conn.readyAt - (conn.startedAt || conn.connectedAt))
        });
    }

    function thresholdControlActive() {
        return document.getElementById('sense-threshold') === document.activeElement;
    }

    // Keep actual sensing snapshots separate from motion ticks, which reuse conn.threshold.
    const sensingNumberEdits = new WeakMap();

    function sensingNumberSource() {
        return directClient ? directResourceSessions.get(directClient) || directClient : demoSysinfoSnapshot;
    }

    function deferSensingNumber(input, value) {
        if (!input || document.activeElement !== input) return false;
        const edit = sensingNumberEdits.get(input);
        if (edit) {
            edit.latest = value;
            edit.latestSource = sensingNumberSource();
        }
        return true;
    }

    function bindSensingNumber(input, commit, refresh) {
        input.addEventListener('focus', () => {
            sensingNumberEdits.set(input, { initial: input.value, source: sensingNumberSource() });
        });
        input.addEventListener('change', () => {
            const edit = sensingNumberEdits.get(input);
            if (edit && (edit.source !== sensingNumberSource() || edit.committed === input.value)) return;
            const valid = commit(input);
            if (edit && valid !== false) {
                edit.committed = input.value;
                // Only updates received after this edit can replace it on blur.
                edit.latest = undefined;
            }
        });
        input.addEventListener('blur', () => {
            const edit = sensingNumberEdits.get(input);
            sensingNumberEdits.delete(input);
            if (edit?.latest === undefined || edit.latestSource !== sensingNumberSource()) return;
            if (edit.source === edit.latestSource && input.value !== (edit.committed ?? edit.initial)) return;
            refresh(edit.latest);
        });
    }

    function formatThreshold(threshold) {
        return Number(threshold).toFixed(2);
    }

    const GAME_THRESHOLD_DEFAULT = 0.5;
    let gameThresholdOverride = GAME_THRESHOLD_DEFAULT;

    function gameThreshold() {
        return gameThresholdOverride;
    }

    function paintGameThresholdControl() {
        const threshold = gameThreshold();
        const display = formatThreshold(threshold);
        $$('.js-game-threshold-value').forEach((readout) => { readout.textContent = display; });
        renderGameMotionGauge();
        const sliders = [document.getElementById('game-threshold'), ...$$('.js-game-fullscreen-threshold')];
        sliders.filter(Boolean).forEach((slider) => {
            slider.setAttribute('aria-valuetext', display);
            if (slider === document.activeElement || Number(slider.value) === threshold) return;
            slider.value = String(threshold);
        });
    }

    function resetGameThreshold() {
        gameThresholdOverride = GAME_THRESHOLD_DEFAULT;
        paintGameThresholdControl();
    }

    function applyGameThreshold(threshold) {
        if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) return;
        // A drag that started before the level must not move a locked threshold.
        if (window.gameThresholdLocked?.()) return;
        gameThresholdOverride = threshold;
        paintGameThresholdControl();
        if (route === 'tool-game') {
            window.gameSetFlight(window.gameSensingActive());
            window.gameStartPreview();
        }
    }

    function paintThresholdControls(threshold) {
        const sense = document.getElementById('sense-threshold');
        if (sense && sense !== document.activeElement && sense.valueAsNumber !== threshold) {
            sense.value = String(threshold);
        }
    }

    function syncThresholdControl(threshold) {
        if (thresholdControlActive()) return;
        paintThresholdControls(threshold);
    }

    function applySensingThreshold(threshold) {
        if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) return;
        const pending = directClient && directResourceSessions.get(directClient)?.thresholdEdit;
        if (pending) pending.conflict = !sameSensingThreshold(threshold, pending.value);
        else if (!deferSensingNumber(document.getElementById('sense-threshold'), threshold)) applyRemoteThreshold(threshold);
    }

    function applyRemoteThreshold(threshold) {
        if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) return;
        if (thresholdControlActive()) return;
        conn.threshold = threshold;
        syncThresholdControl(threshold);
    }

    function applyLocalThreshold(threshold) {
        conn.threshold = threshold;
        paintThresholdControls(threshold);
        renderTelemetry();
    }

    function commitThreshold(input) {
        const threshold = input.valueAsNumber;
        if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) {
            input.value = String(conn.threshold);
            toast('Motion threshold must be between 0 and 1.');
            return false;
        }
        applyLocalThreshold(threshold);
        void saveThreshold(threshold);
    }

    async function saveThreshold(threshold) {
        const client = directClient;
        const session = conn.mode === 'direct' && client?.connected ? directResourceSession(client) : null;
        const edit = { value: threshold };
        if (session) session.thresholdEdit = edit;
        const saved = await runSensingCommand(
            { command: 'update_sensing', threshold },
            'Saving motion threshold…',
            'Motion threshold updated.',
            () => { conn.threshold = threshold; renderTelemetry(); }
        );
        const current = () => session?.thresholdEdit === edit && client === directClient
            && client.connected && directResourceSessions.get(client) === session;
        if (!current()) return;
        // A pre-acknowledgement value may predate the edit. Never replay it
        // on blur without checking the device after the write has settled.
        let snapshot;
        if (!saved || edit.conflict) {
            // A concurrent PATCH invalidates the GET even if it only changes
            // motion counts. Retry after those writes, once per revision.
            while (current()) {
                const revision = session.sensing.revision;
                try {
                    snapshot = await readConfirmedSensing(client, { refreshControls: true });
                    break;
                } catch (error) {
                    if (error?.code !== 'settings_changed' || revision === session.sensing.revision) break;
                }
            }
            if (!current()) return;
        }
        session.thresholdEdit = null;
        if (snapshot) applySensingThreshold(snapshot.threshold);
    }

    function bindThresholdControls() {
        const sense = document.getElementById('sense-threshold');
        if (sense) bindSensingNumber(sense, commitThreshold, applyRemoteThreshold);
    }

    function bindGameThresholdControls() {
        const gameSlider = document.getElementById('game-threshold');
        const gameSliders = [gameSlider, ...$$('.js-game-fullscreen-threshold')].filter(Boolean);
        if (!gameSliders.length) return;
        gameSliders.forEach((slider) => {
            slider.addEventListener('input', (event) => applyGameThreshold(Number(event.currentTarget.value)));
            slider.addEventListener('change', (event) => applyGameThreshold(Number(event.currentTarget.value)));
        });
        const fullscreenSlider = $('.js-game-fullscreen-threshold');
        if (!fullscreenSlider) return;
        const applyFullscreenPointerThreshold = (event) => {
            if (fullscreenSlider.disabled) return;
            if (event.type === 'pointermove' && !fullscreenSlider.hasPointerCapture(event.pointerId)) return;
            event.preventDefault();
            if (event.type === 'pointerdown') fullscreenSlider.setPointerCapture(event.pointerId);
            const bounds = fullscreenSlider.getBoundingClientRect();
            const threshold = Math.max(0, Math.min(1, (bounds.bottom - event.clientY) / bounds.height));
            fullscreenSlider.value = String(threshold);
            applyGameThreshold(threshold);
        };
        fullscreenSlider.addEventListener('pointerdown', applyFullscreenPointerThreshold);
        fullscreenSlider.addEventListener('pointermove', applyFullscreenPointerThreshold);
    }

    function applyLiveTelemetry(movement, threshold, motionState) {
        markToolReady('motion');
        conn.movement = movement;
        applyRemoteThreshold(threshold);
        conn.motion = motionState !== null && motionState !== undefined
            ? motionState === 1 || motionState === 'motion'
            : movement >= conn.threshold;
        renderTelemetry();
        if (typeof window.gameOnTelemetry === 'function') window.gameOnTelemetry();
    }

    /* --------------------------------------------------------- Direct mode */

    async function startDetection(preferredTransport = '') {
        rememberLiveDestination();
        if (conn.mode === 'demo') {
            completeLiveConnectionNavigation();
            return;
        }
        if (conn.mode === 'direct' && directClient?.connected) {
            try {
                if (directSupportsSensingField('enabled')) {
                    await writeSensing(directClient, { enabled: true });
                }
                setDeviceView('live');
                completeLiveConnectionNavigation();
                toast('Motion detection started.');
            } catch (error) {
                console.warn('Could not start motion detection:', error);
                toast('Motion detection could not start. Check the connection and try again.');
            }
            return;
        }
        if (preferredTransport === 'direct') {
            selectMonitorTransport('direct');
            window.navigateToRoute('tool-monitor');
            return;
        }
        selectMonitorTransport('direct');
        window.navigateToRoute('tool-monitor');
    }

    function applySysinfo(snapshot) {
        applyConfigureCapabilities(snapshot);
        const frontend = snapshot.frontend || conn.frontend;
        const chip = snapshot.chip ? String(snapshot.chip).toUpperCase() : conn.chip;
        const firmware = snapshot.firmware_version || snapshot.firmware || snapshot.version || conn.firmwareVersion;
        const deviceIdentity = formatDeviceIdentityLine(
            frontend,
            chip,
            snapshot.device_id || conn.deviceId,
            firmware
        ) || '—';
        conn.chip = chip;
        syncTrafficGeneratorOptions();
        conn.firmwareVersion = firmware;
        conn.deviceBannerSub = conn.mode === 'direct'
            ? deviceIdentity
            : [deviceIdentity, conn.endpoint].filter((value) => value && value !== '—').join(' · ') || '—';

        const set = (id, value) => {
            const el = document.getElementById(id);
            if (el && value !== undefined && value !== '') {
                if (el.tagName === 'INPUT' || el.tagName === 'SELECT') el.value = value;
                else el.textContent = value;
            }
        };
        const setConfigurationStatus = (surface, connectedValue, configuredValue) => {
            const status = $(`.js-${surface}-status`);
            const dot = $(`.js-${surface}-status-dot`);
            const text = $(`.js-${surface}-status-text`);
            if (!status || !dot || !text) return;
            let state;
            let label;
            if (configuredValue !== undefined && !sysinfoBoolean(configuredValue)) {
                state = 'not-configured';
                label = 'Not configured';
            } else if (connectedValue !== undefined) {
                const connected = sysinfoBoolean(connectedValue);
                state = connected ? 'connected' : 'disconnected';
                label = connected ? 'Connected' : 'Disconnected';
            } else if (configuredValue !== undefined && text.textContent === 'Checking…') {
                state = 'configured';
                label = 'Configured';
            } else {
                return;
            }
            status.dataset.state = state;
            text.textContent = label;
            dot.classList.toggle('dot-idle', state === 'not-configured' || state === 'configured');
            dot.classList.toggle('dot-ok', state === 'connected');
            dot.classList.toggle('dot-error', state === 'disconnected');
        };
        if (snapshot.wifi_ssid !== undefined) set('cfg-ssid', snapshot.wifi_ssid || '');
        if (snapshot.wifi_band !== undefined) {
            set('cfg-wifi-band', snapshot.wifi_band === '2g' ? '2.4 GHz'
                : snapshot.wifi_band === '5g' ? '5 GHz' : 'Unknown');
        }
        if (snapshot.wifi_channel !== undefined) {
            set('cfg-channel', Number(snapshot.wifi_channel) > 0 ? snapshot.wifi_channel : 'Unknown');
        }
        if (snapshot.csi_profile !== undefined) {
            const profile = String(snapshot.csi_profile || '').trim().toLowerCase();
            set('cfg-wifi-phy', profile ? profile.toUpperCase() : 'Unknown');
        }
        if (snapshot.wifi_bssid !== undefined) {
            const associatedBssid = String(snapshot.wifi_bssid || '').toUpperCase();
            currentWifiBssid = String(snapshot.wifi_pinned_bssid ?? associatedBssid).toUpperCase();
            const bssid = document.getElementById('cfg-bssid');
            if (bssid && ![...bssid.options].some((option) => option.value === currentWifiBssid)
                    && currentWifiBssid) {
                bssid.add(new Option(`${currentWifiBssid} · pinned`, currentWifiBssid));
            }
            if (bssid) bssid.value = currentWifiBssid;
            // Shown where the device cannot pin an access point.
            set('cfg-access-point', associatedBssid || 'Unknown');
        }
        applyDeviceIdentity(snapshot);
        if (snapshot.mqtt_host) applyConfigureMqttSnapshot(snapshot);
        if (snapshot.supports_ota !== undefined) otaSupported = sysinfoBoolean(snapshot.supports_ota);
        applySensingSnapshot(snapshot);
        syncFirmwareUpdateNotice();
        evaluateConfigVerification(snapshot);
        setConfigurationStatus('wifi', snapshot.wifi_connected, snapshot.wifi_configured);
        setConfigurationStatus('mqtt', snapshot.mqtt_connected, snapshot.mqtt_configured);
        renderConnection();
    }

    // The values come from three resources, so report only after all of them were read.
    function trackDeviceProfile({ device, sensing, capabilities }) {
        // Real hardware only: demo values would pollute the adoption report.
        if (conn.mode !== 'direct' || !device?.frontend || !device.chip) return;
        const profile = device.frontend + ':' + device.chip;
        if (profile === lastTrackedProfile) return;
        const reported = track('device_profile', {
            ...connectionParams(),
            frontend: String(device.frontend).toLowerCase(),
            chip: String(device.chip).toLowerCase(),
            detector: String(sensing?.detector || 'unknown').toLowerCase(),
            protocol_version: String(capabilities?.protocol_version || 'unknown'),
            firmware_version: String(device.firmware || device.firmware_version || device.version || 'unknown')
        });
        if (reported) lastTrackedProfile = profile;
    }

    /* ----------------------------------------------------------- demo mode */

    function simulateDemoMotion() {
        if (conn.mode !== 'demo' || !hasLiveDetection() || !demoSysinfoSnapshot) return;
        // Allow a second for the smoothed score to rise before counting the requested readings.
        const riseTicks = Math.ceil(1000 / evaluationIntervalMs());
        demoMotionPulse = { route, remaining: riseTicks + demoSysinfoSnapshot.motion_on_hits };
    }

    function demoMotionState(movement) {
        const candidate = movement >= conn.threshold;
        if (candidate === conn.motion) {
            demoPendingMotionHits = 0;
            return Number(conn.motion);
        }
        const requiredHits = candidate
            ? demoSysinfoSnapshot.motion_on_hits : demoSysinfoSnapshot.motion_off_hits;
        if (++demoPendingMotionHits >= requiredHits) {
            demoPendingMotionHits = 0;
            return Number(candidate);
        }
        return Number(conn.motion);
    }

    function setDemoMotionHits(motionOnHits, motionOffHits) {
        demoSysinfoSnapshot.motion_on_hits = motionOnHits;
        demoSysinfoSnapshot.motion_off_hits = motionOffHits;
        demoPendingMotionHits = 0;
    }

    function connectDemo(openView = '') {
        if (conn.status !== 'disconnected') return;
        cancelDirectDiscovery({ clear: true });
        if (openView === 'live') rememberLiveDestination();
        rememberConnectionOrigin();
        track('tool_demo_start', connectionParams());
        setStatus('connecting');
        setTimeout(() => {
            conn.mode = 'demo';
            otaSupported = false;
            syncFirmwareUpdateNotice();
            conn.deviceName = 'Demo Device';
            conn.deviceBannerSub = '—';
            conn.threshold = 0.5;
            conn.movement = 0.04;
            conn.motion = false;
            demoMotionPulse = null;
            demoPendingMotionHits = 0;
            conn.connectedAt = Date.now();
            setStatus('connected');
            markToolReady('motion');
            monitor.commands = new Set([
                'update_sensing', 'read_diagnostics', 'update_device'
            ]);
            monitor.sensingFields = null;
            monitor.commandCatalogReady = true;
            demoSysinfoSnapshot = {
                chip: 'esp32-c5',
                frontend: 'native',
                proto_version: '1.0',
                firmware_version: '3.3.0-dev',
                supports_wifi_bssid: 'true',
                supports_wifi_clear: 'true',
                supports_mqtt_config: 'true',
                supports_traffic_target_mac: 'true',
                supports_csi_sample_spacing: 'true',
                supports_device_config: 'true',
                supports_extended_diagnostics: 'true',
                supports_ota: 'false',
                detector: 'lightweight',
                threshold: '0.500000',
                window: '100',
                lowpass: 'off',
                hampel: 'on',
                hampel_window: '5',
                hampel_threshold: '3.0',
                traffic_mode: 'ping',
                traffic_generator_target_mac: 'auto',
                csi_sample_spacing: 'half_slot',
                csi_target_pps: '98',
                evaluation_interval_ms: '250',
                wifi_connected: 'true',
                mqtt_connected: 'true',
                wifi_configured: 'true',
                wifi_ssid: 'HomeNet',
                wifi_band: '5g',
                wifi_channel: '48',
                csi_profile: 'vht20',
                wifi_bssid: '',
                mqtt_scheme: 'mqtt',
                mqtt_host: 'homeassistant.local',
                mqtt_port: '1883',
                mqtt_username: 'mqtt',
                topic_prefix: 'espectre/v1/devices',
                device_id: '3cf79180d3a0aca4',
                device_name: 'Demo Device',
                device_label: 'Demo Device',
                motion_on_hits: 4,
                motion_off_hits: 3
            };
            applySysinfo(demoSysinfoSnapshot);
            if (openView === 'live') completeLiveConnectionNavigation();
            monitorResetChart();
            updateDemoPresence();
            let t = 0;
            const demoTickSec = evaluationIntervalMs() / 1000;
            demoTimer = setInterval(() => {
                t += demoTickSec;
                const gameReady = route === 'tool-game' && typeof game !== 'undefined';
                const gameDemoActive = gameReady && game.phase !== 'idle' && game.phase !== 'done';
                const idle = 0.035 + Math.sin(t * 0.8) * 0.01 + Math.sin(t * 1.9) * 0.004;
                const gameManualFlight = gameReady && game.manualFlight ? 1 : 0;
                const pulse = demoMotionPulse ? 1 : 0;
                if (demoMotionPulse && --demoMotionPulse.remaining === 0) demoMotionPulse = null;
                const target = Math.min(1, idle + Math.max(demoInputEnergy, gameManualFlight, pulse) * 0.95);
                const smoothingTau = gameDemoActive ? 0.29 : 0.49;
                const smoothing = 1 - Math.exp(-demoTickSec / smoothingTau);
                conn.movement += (target - conn.movement) * smoothing;
                conn.movement = Math.max(0.01, Math.min(1, conn.movement));
                const energyTau = gameDemoActive ? 0.33 : 0.49;
                demoInputEnergy *= Math.exp(-demoTickSec / energyTau);
                if (demoInputEnergy < 0.01) demoInputEnergy = 0;
                const motionState = demoMotionState(conn.movement);
                monitorFeed(conn.movement, conn.threshold, motionState);
                if (route === 'tool-monitor' || route === 'tool-breathing') updateDemoPresence();
                applyLiveTelemetry(conn.movement, conn.threshold, motionState);
            }, evaluationIntervalMs());
        }, 600);
    }

    function demoStartPointer(event) {
        if (conn.mode !== 'demo' || event.pointerType === 'mouse' || !event.isPrimary) return;
        const surface = event.target.closest('[data-demo-motion]');
        if (!surface) return;
        demoPointer.id = event.pointerId;
        demoPointer.x = event.clientX;
        demoPointer.y = event.clientY;
        demoPointer.t = performance.now();
        surface.setPointerCapture(event.pointerId);
    }

    function demoEndPointer(event) {
        if (event.pointerId !== demoPointer.id) return;
        demoPointer.id = null;
        demoPointer.x = null;
        demoPointer.y = null;
        demoPointer.t = 0;
    }

    function demoTrackPointer(event) {
        if (conn.mode !== 'demo' || !event.isPrimary) return;
        if (event.pointerType !== 'mouse' && event.pointerId !== demoPointer.id) return;
        if (event.pointerType === 'mouse' && demoPointer.id !== null) return;
        const now = performance.now();
        if (demoPointer.x !== null) {
            const dt = Math.max(16, now - demoPointer.t);
            const dx = event.clientX - demoPointer.x;
            const dy = event.clientY - demoPointer.y;
            const pxPerSecond = Math.hypot(dx, dy) * 1000 / dt;
            const normalized = Math.min(1, pxPerSecond / 1800);
            demoInputEnergy = Math.max(demoInputEnergy, normalized);
        }
        demoPointer.x = event.clientX;
        demoPointer.y = event.clientY;
        demoPointer.t = now;
    }

    /* ----------------------------------------------------- shared teardown */

    function usbSetupActive() {
        return typeof flash !== 'undefined' && Boolean(flash.usbDialog);
    }

    function disconnect() {
        if (usbSetupActive() && typeof window.flashDisconnect === 'function') {
            void window.flashDisconnect();
            return;
        }
        cancelDirectDiscovery({ clear: true });
        cancelDirectReconnect();
        if (typeof window.rawCsiStop === 'function') void window.rawCsiStop('user');
        const client = directClient;
        directClient = null;
        client?.close();
        teardownConnection('user');
    }

    function resetMonitorSession() {
        cancelRawTrafficDiscovery();
        monitor.commands.clear();
        monitor.sensingFields = null;
        monitor.commandCatalogReady = false;
        setCalibrationBusy(false);
        stopDiagnosticsPolling();
        resetMonitorLiveView();
        clearInterval(monitor.demoTimer);
        monitor.demoTimer = null;
        monitor.startedAt = 0;
        monitor.connectedAt = 0;
        monitor.entryPoint = '';
        monitor.inputMode = null;
        monitor.readyState = '';
        monitor.readyAt = 0;
        monitor.readyTracked = false;
        renderConnection();
    }

    function teardownConnection(reason = 'route_change') {
        if (configClearResolve) closeConfigClearDialog(false);
        applyConfigureMqttDefaults();
        cancelRawTrafficDiscovery();
        cancelWifiScan({ clear: true });
        cancelDirectDiscovery({ clear: true });
        cancelDirectReconnect();
        if (typeof window.rawCsiStop === 'function') void window.rawCsiStop(reason);
        monitor.switchingTransport = false;
        if (otaTracking) finishOtaTracking('unconfirmed', 'ClientDisconnected');
        if (pendingConfigVerification) {
            finishConfigVerification('unconfirmed', 'ClientDisconnected');
        }
        if (typeof window.reportGameAbandon === 'function') {
            window.reportGameAbandon('disconnect');
        }
        const previousMode = conn.mode;
        const durationSeconds = conn.connectedAt
            ? Math.max(0, Math.round((Date.now() - conn.connectedAt) / 1000))
            : 0;
        if (previousMode) {
            track('tool_disconnect', {
                ...connectionParams(),
                transport: previousMode === 'demo' ? 'simulation' : 'direct_http',
                input_mode: previousMode === 'demo' ? 'demo' : 'direct',
                reason,
                duration_seconds: durationSeconds
            });
        }
        clearInterval(demoTimer);
        demoTimer = null;
        directClient?.close();
        directClient = null;
        demoSysinfoSnapshot = null;
        demoInputEnergy = 0;
        demoMotionPulse = null;
        demoPendingMotionHits = 0;
        demoPointer.id = null;
        demoPointer.x = null;
        demoPointer.y = null;
        demoPointer.t = 0;
        resetMonitorSession();
        conn.mode = null;
        conn.movement = 0;
        conn.motion = false;
        resetSensingCadence();
        conn.deviceName = '';
        conn.deviceId = '';
        conn.generatedName = '';
        conn.deviceLabel = '';
        conn.deviceConfigSupported = false;
        conn.frontend = '';
        conn.chip = '';
        conn.firmwareVersion = '';
        conn.endpoint = '';
        conn.deviceBannerSub = '—';
        conn.connectedAt = 0;
        conn.startedAt = 0;
        conn.toolName = '';
        conn.entryPoint = '';
        conn.readyState = '';
        conn.readyAt = 0;
        conn.readyTracked = false;
        Object.values(deviceNameEditorState).forEach((state) => {
            state.editing = false;
            state.savePending = false;
        });
        pendingLiveDestination = '';
        lastTrackedProfile = null;
        otaSupported = null;
        resetOtaChannelSelection();
        syncFirmwareUpdateNotice();
        if (typeof window.gameReset === 'function') window.gameReset();
        if (typeof window.thereminStop === 'function') window.thereminStop();
        otaClose(false);
        if (previousMode === 'demo') {
            $$('espectre-connection-picker').forEach((picker) => picker.select('direct'));
        }
        setStatus('disconnected');
    }

    /* ----------------------------------------------------------- rendering */

    let dropdownOpen = false;

    function syncModalOpenState() {
        const openModals = Array.from(document.querySelectorAll('.modal-backdrop'))
            .filter((modal) => !modal.hidden);
        const openModal = openModals.at(-1) || null;
        document.body.classList.toggle('modal-open', Boolean(openModal));

        document.querySelectorAll('[data-modal-inert="true"]').forEach((element) => {
            element.inert = false;
            delete element.dataset.modalInert;
        });
        // showModal() needs a focusable dialog when the previous modal closes.
        syncCalibrationDialog();
        if (!openModal) return;

        let modalBranch = openModal;
        while (modalBranch && modalBranch !== document.body) {
            const parent = modalBranch.parentElement;
            if (!parent) break;
            Array.from(parent.children).forEach((sibling) => {
                if (!(sibling instanceof HTMLElement)
                        || sibling === modalBranch || sibling.inert) return;
                sibling.inert = true;
                sibling.dataset.modalInert = 'true';
            });
            modalBranch = parent;
        }
    }

    function flashUnsupportedMessage() {
        if (browserSupport.mobile) {
            return 'USB flashing is not available on mobile. Use desktop Chrome or Edge.';
        }
        return 'USB flashing is not available in this browser. Use desktop Chrome or Edge.';
    }

    function renderBrowserSupport() {
        const directConnecting = conn.status === 'connecting' && !!directClient && !directClient.connected;
        $$('.js-connect-direct').forEach((button) => {
            button.disabled = directConnecting;
            button.setAttribute('aria-disabled', String(button.disabled));
            const label = button.querySelector('.js-connect-label');
            if (label) {
                if (!label.dataset.supportedLabel) label.dataset.supportedLabel = label.textContent;
                label.textContent = directConnecting ? 'Connecting…' : label.dataset.supportedLabel;
            }
        });

        $$('.js-flash-chip').forEach((chip) => {
            chip.classList.toggle('unavailable', !browserSupport.flash);
            chip.textContent = browserSupport.flash
                ? 'USB'
                : browserSupport.mobile ? 'DESKTOP ONLY' : 'UNAVAILABLE';
        });
        const flashRequirement = $('.js-flash-requirement');
        if (flashRequirement) {
            flashRequirement.classList.toggle('is-error', !browserSupport.flash);
            flashRequirement.textContent = browserSupport.flash
                ? 'USB flashing requires desktop Chrome or Edge.'
                : flashUnsupportedMessage();
        }
        if (typeof flashSyncControls === 'function') flashSyncControls();
    }

    function renderConnection() {
        if (!deviceToolsReady) return;
        const connected = conn.status === 'connected';
        if (demoMotionPulse && demoMotionPulse.route !== route) demoMotionPulse = null;
        document.body.classList.toggle('demo-mode', connected && conn.mode === 'demo');
        const usbConnected = usbSetupActive();
        const displayedConnected = usbConnected || connected;
        const displayedConnecting = !usbConnected && conn.status === 'connecting';
        const displayedMode = usbConnected ? 'usb' : conn.mode;
        const live = hasLiveDetection();
        const directSetup = connected && conn.mode === 'direct';

        $('.js-conn-disconnected').hidden = displayedConnected || displayedConnecting;
        $('.js-conn-connecting').hidden = !displayedConnecting;
        // Only an established Direct session reconnects by itself.
        const reconnecting = displayedConnecting && conn.mode === 'direct';
        const connectingLabel = $('.js-conn-connecting-label');
        if (connectingLabel) connectingLabel.textContent = reconnecting ? 'Reconnecting…' : 'Connecting…';
        const stopReconnect = $('.js-stop-reconnect');
        if (stopReconnect) stopReconnect.hidden = !reconnecting;
        $('.js-conn-connected').hidden = !displayedConnected;
        $('.js-dropdown').hidden = !(displayedConnected && dropdownOpen);
        $('.js-dropdown-toggle').setAttribute('aria-expanded', String(displayedConnected && dropdownOpen));
        $('.js-demo-tag').hidden = displayedMode !== 'demo';
        const transportTag = $('.js-transport-tag');
        if (transportTag) {
            const transportLabels = { direct: 'HTTP', usb: 'USB' };
            transportTag.textContent = transportLabels[displayedMode] || '';
            transportTag.hidden = !displayedConnected || !transportLabels[displayedMode];
        }

        $$('.js-needs-conn').forEach((el) => { el.hidden = connected; });
        $$('.js-has-conn').forEach((el) => { el.hidden = !connected; });
        $$('.js-needs-live').forEach((el) => { el.hidden = live; });
        $$('.js-has-live').forEach((el) => { el.hidden = !live; });
        const showLiveEnergy = live;
        $$('.js-live-energy').forEach((el) => { el.hidden = !showLiveEnergy; });
        const configureOnboarding = $('.js-configure-onboarding');
        const configureWorkspace = $('.js-configure-workspace');
        const monitorOnboarding = $('.js-monitor-onboarding');
        const monitorWorkspace = $('.js-monitor-workspace');
        const connectivitySetup = $('.js-connectivity-setup');
        const edit = $('.js-device-edit-connectivity');
        const startSensing = document.querySelector('[data-page="tool-configure"] .js-start-detection');
        if (configureOnboarding) configureOnboarding.hidden = directSetup || conn.mode === 'demo';
        if (configureWorkspace) configureWorkspace.hidden = !(directSetup || conn.mode === 'demo');
        if (monitorOnboarding) monitorOnboarding.hidden = live;
        if (monitorWorkspace) monitorWorkspace.hidden = !live;
        if (typeof window.rawCsiUseConnection === 'function') window.rawCsiUseConnection();
        if (connectivitySetup) connectivitySetup.hidden = !(directSetup || conn.mode === 'demo');
        if (startSensing) startSensing.disabled = monitor.switchingTransport;
        if (edit) {
            edit.hidden = false;
            edit.disabled = false;
            edit.textContent = 'Device settings';
        }

        $$('.js-device-name').forEach((el) => { el.textContent = conn.deviceName || 'ESPectre'; });
        const displayedIdentity = usbConnected ? flashUsbIdentity() : conn;
        $$('.js-connection-device-name').forEach((el) => {
            el.textContent = displayedIdentity.deviceName || 'ESPectre';
        });
        $$('.js-device-banner-sub').forEach((el) => { el.textContent = conn.deviceBannerSub; });
        renderConfigureDeviceNameEditor();
        renderMonitorDeviceNameEditor();
        renderConfigureAvailability();
        renderDeviceIdentity(displayedIdentity);
        const frontendRow = $('.js-menu-frontend-row');
        if (frontendRow) frontendRow.hidden = usbConnected;
        const deviceIdLabel = $('.js-menu-device-id-label');
        if (deviceIdLabel) deviceIdLabel.textContent = usbConnected ? 'USB VID:PID' : 'Device ID';
        const firmwareLabel = $('.js-menu-firmware-label');
        if (firmwareLabel) firmwareLabel.textContent = usbConnected ? 'Target firmware' : 'Firmware';
        const usbNote = $('.js-usb-port-note');
        if (usbNote) usbNote.hidden = !usbConnected;
        const disconnectButton = $('.js-disconnect');
        if (disconnectButton) disconnectButton.hidden = false;
        $$('.js-direct-chip').forEach((chip) => {
            chip.classList.toggle('ready', connected && conn.mode === 'direct');
        });

        syncSensingControls();
        syncDiagnosticsPolling();
        syncFirmwareUpdateNotice();
        renderBrowserSupport();
        renderTelemetry();
        syncCalibrationDialog();
        if (live && route === 'tool-game' && typeof window.gameResizeCanvas === 'function') {
            requestAnimationFrame(window.gameResizeCanvas);
        }
    }

    function renderTelemetry() {
        const pct = Math.round(energyFraction() * 100) + '%';
        const duration = (evaluationIntervalMs() / 1000) + 's';
        $$('.js-energy-fill').forEach((el) => {
            el.style.transitionDuration = duration;
            el.style.width = pct;
        });
        $$('.js-motion-label').forEach((el) => {
            el.textContent = conn.motion ? 'MOTION' : 'IDLE';
            el.classList.toggle('motion', conn.motion);
        });
        renderGameMotionGauge();
    }

    function renderGameMotionGauge() {
        const fill = $('.js-game-motion-fill');
        const marker = $('.js-game-motion-threshold');
        const gauge = $('.js-game-motion-gauge');
        if (fill) {
            fill.style.height = Math.round(energyFraction() * 100) + '%';
            fill.style.transitionDuration = (evaluationIntervalMs() / 1000) + 's';
        }
        if (marker) marker.style.bottom = Math.round(gameThreshold() * 100) + '%';
        if (gauge) gauge.classList.toggle('is-active', conn.movement >= gameThreshold());
    }
