/*
 * ESPectre - Direct discovery
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

    function directEndpointInput() {
        return document.querySelector(`[data-page="${route}"] .js-direct-endpoint`)
            || document.querySelector('.js-direct-endpoint');
    }

    function syncDirectEndpointInputs(target) {
        $$('.js-direct-endpoint').forEach((input) => {
            if (input && target) input.value = target;
        });
    }

    function privateIpv4Address(value) {
        const octets = value.split('.');
        if (octets.length !== 4 || octets.some((octet) => !/^(0|[1-9][0-9]{0,2})$/.test(octet))) {
            return false;
        }
        const values = octets.map(Number);
        if (values.some((octet) => octet > 255)) return false;
        return values[0] === 10
            || (values[0] === 172 && values[1] >= 16 && values[1] <= 31)
            || (values[0] === 192 && values[1] === 168);
    }

    function directTargetForEndpoint(endpoint) {
        const url = new URL(DirectProtocolClient.normalizeEndpoint(endpoint));
        const canonical = url.hostname.toLowerCase().match(DIRECT_CANONICAL_HOSTNAME);
        if (canonical) return canonical[1];
        if (privateIpv4Address(url.hostname)) return url.hostname;
        if (url.hostname.includes(':')) return url.hostname;
        return url.hostname;
    }

    function parseDirectTarget(value) {
        const input = String(value || '').trim().toLowerCase();
        if (!input) throw new Error('Enter a device IP address, ID, or name.');
        if (DIRECT_FULL_DEVICE_ID.test(input)) {
            return {
                display: input,
                endpoint: DirectProtocolClient.normalizeEndpoint(`espectre-${input}.local`),
                deviceId: input,
                shortId: '',
                discoveryFallback: true
            };
        }
        if (DIRECT_SHORT_DEVICE_ID.test(input)) {
            return { display: input, endpoint: '', deviceId: '', search: input, shortId: input };
        }
        if (privateIpv4Address(input)) {
            return {
                display: input,
                endpoint: DirectProtocolClient.normalizeEndpoint(input),
                deviceId: '',
                shortId: ''
            };
        }
        try {
            const endpoint = DirectProtocolClient.normalizeEndpoint(input);
            return {
                display: directTargetForEndpoint(endpoint), endpoint, deviceId: '', shortId: ''
            };
        } catch (error) {
            if (/^[a-z][a-z0-9+.-]*:\/\//i.test(input)
                || /^\d{1,3}(?:\.\d{1,3}){3}$/.test(input)) {
                throw new Error('Enter a private device IP address from the same Wi-Fi network.', { cause: error });
            }
            if (input.length <= 63 && [...input].every((character) => character >= ' ')) {
                return { display: input, endpoint: '', deviceId: '', search: input, shortId: '' };
            }
            throw new Error('Enter a device IP address, ID, or name.', { cause: error });
        }
    }

    function consumeDirectHandoff() {
        const params = new URLSearchParams(location.search);
        const directTarget = params.get('target') || '';
        if (!directTarget) return;
        try {
            const target = parseDirectTarget(directTarget);
            syncDirectEndpointInputs(target.display);
            const radio = document.getElementById('monitor-transport-direct');
            if (radio) radio.checked = true;
            history.replaceState(null, '', location.pathname + location.hash);
        } catch (_error) {
            history.replaceState(null, '', location.pathname + location.hash);
            toast('The device handoff contained an invalid local device.');
        }
    }

    function directCapabilitiesSnapshot(capabilities) {
        const methods = new Set((capabilities.operations || []).map((item) => item?.name).filter(Boolean));
        const sections = new Set(capabilities.resources || []);
        monitor.commands = methods;
        // Firmware before 3.2.0 does not list the fields, and accepts every field its other flags imply.
        const sensingFields = (capabilities.operations || [])
            .find((item) => item?.name === 'update_sensing')?.fields;
        monitor.sensingFields = Array.isArray(sensingFields)
            ? new Set(sensingFields.filter((field) => typeof field === 'string'))
            : null;
        monitor.commandCatalogReady = true;
        return {
            supports_wifi_status: sections.has('wifi'),
            supports_wifi_bssid: methods.has('set_wifi_bssid')
                && methods.has('clear_wifi_bssid') && methods.has('scan_wifi'),
            supports_wifi_clear: methods.has('clear_wifi_credentials'),
            supports_mqtt_config: methods.has('update_mqtt'),
            supports_device_config: methods.has('update_device'),
            supports_runtime_threshold: methods.has('update_sensing'),
            supports_runtime_motion_hits: methods.has('update_sensing'),
            supports_runtime_detector: methods.has('update_sensing'),
            supports_manual_recalibration: methods.has('recalibrate'),
            supports_traffic_control: methods.has('update_sensing'),
            supports_traffic_target_mac: methods.has('update_sensing')
                && capabilities.features?.traffic_generator_target_mac === true,
            supports_csi_sample_spacing: methods.has('update_sensing')
                && capabilities.features?.csi_sample_spacing === true,
            supports_ota: sections.has('ota')
        };
    }

    function directSupportsCommand(name) {
        return Boolean(directClient?.capabilities?.operations?.some((item) => item?.name === name));
    }

    function directSupportsSensingField(field) {
        return directSupportsCommand('update_sensing')
            && (!monitor.sensingFields || monitor.sensingFields.has(field));
    }

    function applyDirectConfig(config, options) {
        const device = config.device || {};
        const runtime = config.runtime || config.sensing || {};
        const wifi = config.wifi || {};
        const mqtt = config.mqtt || {};
        applySysinfo({
            ...device,
            device_label: device.label,
            wifi_configured: wifi.configured,
            wifi_connected: wifi.connected,
            wifi_ssid: wifi.ssid,
            wifi_band: wifi.band,
            wifi_channel: wifi.channel,
            wifi_rssi_dbm: wifi.rssi_dbm,
            wifi_pinned_bssid: wifi.pinned_bssid,
            wifi_bssid: wifi.bssid,
            wifi_apply_state: wifi.apply_state,
            wifi_apply_message: wifi.apply_message,
            mqtt_configured: mqtt.configured,
            mqtt_scheme: mqtt.scheme,
            mqtt_host: mqtt.host,
            mqtt_port: mqtt.port,
            mqtt_topic_prefix: mqtt.topic_prefix,
            mqtt_username_configured: mqtt.username_configured
        });
        applySensingSnapshot(runtime, options);
        if (config.wifi && route === 'tool-breathing') window.breathingRenderBand?.();
    }

    // Direct motion events carry device timestamps even when the evaluation interval
    // is absent. Require two similar intervals so a single lost reading or stall
    // cannot extend the timeout. A faster confirmed cadence supersedes missed events.
    function observeMotionInterval(session, timestamp) {
        const previous = session.motion?.timestamp_ms;
        const gap = Number.isFinite(timestamp) && Number.isFinite(previous) ? timestamp - previous : 0;
        const last = session.motionGapMs;
        if (gap > 0 && last > 0 && Math.abs(gap - last) <= 0.1 * last) {
            session.motionIntervalMs = Math.min(session.motionIntervalMs ?? Infinity, Math.max(gap, last));
        }
        session.motionGapMs = gap;
    }

    function ingestDirectEvent(name, data) {
        if (name === 'presence') {
            syncMonitorPresence(data);
            return;
        }
        if (name === 'motion') {
            if (directClient?.connected && Number.isFinite(data.score)) {
                const session = directResourceSession(directClient);
                observeMotionInterval(session, data.timestamp_ms);
                session.motion = {
                    score: data.score,
                    state: data.state,
                    timestamp_ms: data.timestamp_ms ?? null
                };
            }
            applySensingCadence(data);
            applyLiveTelemetry(
                Number(data.score ?? 0),
                Number(conn.threshold),
                data.state
            );
            monitorFeed(conn.movement, conn.threshold, data.state, data.timestamp_ms);
            monitorResizeChart();
            return;
        }
        if (name === 'device' || name === 'health' || name === 'capabilities') {
            applySysinfo(data);
            return;
        }
        if (name === 'sensing') {
            if (directClient?.connected && !acceptSensing(directClient, data, { event: true })) return;
            applyDirectConfig({ runtime: data }, { event: true });
            if (!calibrationSessionFor(directClient) && data.calibrating !== undefined) {
                const calibrating = sysinfoBoolean(data.calibrating);
                setCalibrationBusy(calibrating);
                if (calibrating) scheduleCalibrationIdle(MONITOR_CALIBRATION_SAFETY_MS);
            }
            return;
        }
        if (name === 'wifi') {
            applyDirectConfig({ wifi: data });
            return;
        }
        if (name === 'ota') applyOtaStatus(data);
        if (name === 'fault') {
            if (directClient?.connected) {
                const at = Date.now();
                directResourceSession(directClient).faults.push({ at, timestamp: new Date(at).toISOString(), fault: data });
            }
            toast(data.message || 'The device reported a runtime fault.');
        }
    }

    const directResourceSessions = new WeakMap();

    function directResourceSession(client) {
        if (!directResourceSessions.has(client)) {
            directResourceSessions.set(client, {
                snapshots: new Map(), pending: new Map(), faults: [],
                sensing: { revision: 0, ambiguousStarts: 0, writes: new Map(), latest: null },
                calibration: {
                    active: null, request: null, starting: false, streamGap: null,
                    cycle: null, edits: [], pendingThreshold: null, thresholdTimer: null
                }
            });
        }
        return directResourceSessions.get(client);
    }

    function forgetDirectResources(client) {
        const session = directResourceSessions.get(client);
        if (session) {
            clearPendingThreshold(session.calibration);
            clearCalibrationGap(session.calibration);
        }
        directResourceSessions.delete(client);
    }

    function verifiedSensingSession(client) {
        if (client !== directClient || !client?.connected || client.compatible === false) {
            throw Object.assign(new Error('Device session is not verified.'), { code: 'disconnected' });
        }
        return directResourceSession(client);
    }

    async function writeSensing(client, fields, options) {
        const session = verifiedSensingSession(client);
        // A pre-write GET may finish after the acknowledgement, even if the
        // corresponding event was lost. Never replay it into the new settings.
        const io = session.sensing;
        io.revision++;
        io.latest = null;
        session.snapshots.delete('sensing');
        session.pending.delete('sensing');
        const edit = ('threshold' in fields || 'detector' in fields) && calibrationSessionFor(client)
            ? recordCalibrationWrite(session.calibration, fields) : null;
        let request;
        let outcome = 'accepted';
        try {
            request = client.request('patch', 'sensing', fields, options);
            io.writes.set(request, edit);
            return await request;
        } catch (error) {
            // Withdraw only this edit on a definite rejection. A lost
            // acknowledgement can still mean the setting changed.
            const rejected = /^http_4\d\d$/.test(error?.code)
                || ['busy', 'busy_raw_collection', 'invalid_params', 'unsupported'].includes(error?.code);
            outcome = rejected ? 'rejected' : 'unknown';
            throw error;
        } finally {
            io.writes.delete(request);
            if (edit && calibrationSessionFor(client) === session) settleCalibrationWrite(session, edit, outcome);
        }
    }

    function acceptSensing(client, snapshot, { event = false } = {}) {
        // An incomplete event cannot supersede a pending GET or change the controls.
        const live = calibrationSessionFor(client);
        if (live && !acceptCalibrationSnapshot(live, snapshot, client, event)) return false;
        const session = live || directResourceSession(client);
        session.sensing.latest = null;
        session.snapshots.set('sensing', snapshot);
        session.sensing.onSnapshot?.(snapshot, { event });
        if (live) observeCalibration(session, snapshot, client, event);
        return true;
    }

    // A cancelled diagnostic read withdraws its claim on the shared snapshot.
    // Only cancellable reads need a link to the request they displaced.
    function currentSensingRead(io) {
        while (io.latest?.signal?.aborted) io.latest = io.latest.previous;
        return io.latest;
    }

    // A live event supersedes all outstanding reads. Between GETs the latest
    // non-cancelled start wins, including when its response is an error.
    async function readSensing(client, { refreshControls = false, requireResponse = false, ...options } = {}) {
        const session = verifiedSensingSession(client);
        const io = session.sensing;
        const revision = io.revision;
        const { signal } = options;
        function checkCurrent() {
            signal?.throwIfAborted();
            if (verifiedSensingSession(client) !== session) {
                throw Object.assign(new Error('Device session changed.'), { code: 'disconnected' });
            }
            if (io.revision !== revision) {
                throw Object.assign(new Error('Sensing settings changed during the read.'), { code: 'settings_changed' });
            }
        }
        if (io.writes.size) await Promise.allSettled(io.writes.keys());
        checkCurrent();
        // A cancelled read can uncover an older one. Both must be newer
        // than the last unconfirmed calibration start to authorize a write.
        const starts = io.ambiguousStarts;
        const read = { signal, inFlight: true, previous: signal && currentSensingRead(io) };
        io.latest = read;
        read.result = requestSnapshot();
        // A caller verifying device state needs its own GET. Other readers can
        // still use the winning snapshot, even when they share this promise.
        const snapshot = await read.result;
        checkCurrent();
        if (requireResponse && (!read.accepted || starts !== io.ambiguousStarts || currentSensingRead(io)
                || session.snapshots.get('sensing') !== snapshot)) {
            return null;
        }
        return snapshot;

        async function requestSnapshot() {
            let snapshot, failure;
            try {
                snapshot = await client.request('get', 'sensing', {}, options);
            } catch (error) {
                failure = error;
            } finally {
                read.inFlight = false;
            }
            checkCurrent();
            let latest = currentSensingRead(io);
            while (latest && latest !== read) {
                try {
                    return await latest.result;
                } catch (error) {
                    if (!latest.signal?.aborted) throw error;
                    checkCurrent();
                    latest = currentSensingRead(io);
                }
            }
            if (!latest) return session.snapshots.get('sensing');
            if (failure) throw failure;
            if (!acceptSensing(client, snapshot)) {
                throw Object.assign(new Error('Missing calibration state.'), { code: 'invalid_envelope' });
            }
            read.accepted = true;
            if (refreshControls) applySensingSnapshot(snapshot);
            return snapshot;
        }
    }

    // A delayed stream event can look like a successful write. Give a displaced
    // verification one independent retry, always on the same connection.
    async function readConfirmedSensing(client, options = {}) {
        const session = verifiedSensingSession(client);
        const settings = { ...options, requireResponse: true };
        const first = await readSensing(client, settings);
        if (first) return first;
        if (verifiedSensingSession(client) !== session) {
            throw Object.assign(new Error('Device session changed.'), { code: 'disconnected' });
        }
        const second = await readSensing(client, settings);
        if (second) return second;
        throw Object.assign(new Error('Could not confirm the sensing settings.'), { code: 'settings_changed' });
    }

    function rememberDirectResource(client, resource, snapshot) {
        if (directClient === client && client.connected) {
            directResourceSession(client).snapshots.set(resource, snapshot);
        }
    }

    function makeDirectClient(endpoint, target = {}) {
        // Keep the original selection across reconnects, even when DHCP reuses an address.
        let deviceId = target.deviceId || new URL(endpoint).hostname.match(DIRECT_CANONICAL_HOSTNAME)?.[1];
        let frontend = target.frontend;
        const matchesDevice = (info) => typeof info.device_id === 'string' && DIRECT_FULL_DEVICE_ID.test(info.device_id)
            && (!deviceId || info.device_id === deviceId) && (!frontend || info.frontend === frontend);
        const client = new DirectProtocolClient(endpoint, {
            verifyDevice(info) {
                if (!matchesDevice(info)) {
                    throw new window.ESPectreDirectError('Unexpected device identity.', 'device_mismatch');
                }
                deviceId = info.device_id;
                frontend = info.frontend;
                rememberDirectResource(client, 'device', info);
            }
        });
        client.on('open', () => forgetDirectResources(client));
        client.on('event', (name, data) => {
            if (directClient !== client || !client.compatible) return;
            if (name === 'device' && !matchesDevice(data)) {
                disconnectMismatchedDevice();
                return;
            }
            if (['device', 'health', 'wifi', 'ota'].includes(name)) {
                rememberDirectResource(client, name, data);
            }
            ingestDirectEvent(name, data);
        });
        client.on('protocol-error', (error) => console.warn('Ignored invalid Direct frame:', error.message));
        client.on('close', ({ expected }) => {
            forgetDirectResources(client);
            if (expected || directClient !== client) return;
            if (monitor.presence) resetMonitorPresence(true);
            if (monitor.calibrating) setCalibrationBusy(false);
            if (conn.mode === 'direct') {
                syncOtaUpdateButton();
                scheduleDirectReconnect(client);
            } else {
                // The stream ended before the initial handshake could establish a session.
                directClient = null;
                setStatus('disconnected');
                toast('The device disconnected while connecting. Try again.');
            }
        });
        return client;
    }

    function disconnectMismatchedDevice() {
        teardownConnection('device_mismatch');
        const message = 'A different device answered at this address. Search again to select the device.';
        setDirectConnectionHelp(message);
        toast(message);
    }

    function directPageOriginKind() {
        return sitePolicy.directOriginKind(location);
    }

    // These browsers block an HTTPS page from calling a device over HTTP. A
    // local HTTP portal is not affected.
    function directBrowserBlocked() {
        return browserSupport.hostedDirect === 'unsupported' && location.protocol === 'https:';
    }

    function directBrowserGuidance() {
        if (directBrowserBlocked()) {
            return browserSupport.mobile
                ? 'This browser cannot connect to devices on your local network. Open this page on a computer, in Chrome 151 or later.'
                : 'This browser cannot connect to devices on your local network. Open this page in Chrome 151 or later on macOS, Windows, or native Linux.';
        }
        if (location.protocol !== 'https:') {
            return 'Local development mode: the firmware must explicitly allow HTTP loopback Origins. Development builds accept localhost on any port.';
        }
        if (browserSupport.hostedDirect === 'targeted'
            && ['windows', 'linux'].includes(browserSupport.operatingSystem)) {
            const platform = browserSupport.operatingSystem === 'windows' ? 'Windows' : 'Linux';
            return `Local connections are supported in desktop Chrome on ${platform}. If search does not find the device, enter its current IP address.`;
        }
        if (browserSupport.hostedDirect === 'targeted') return '';
        return 'This browser may not connect to local devices. Use Chrome 151 or later on macOS, Windows, or native Linux.';
    }

    function renderDirectBrowserGuidance() {
        $$('.js-direct-browser-note').forEach((note) => {
            const message = directBrowserGuidance();
            note.textContent = message;
            note.hidden = !message;
        });
        syncDirectDiscoveryButtons();
    }

    function syncDirectDiscoveryButtons() {
        $$('.js-direct-discover').forEach((button) => {
            const blocked = directBrowserBlocked();
            button.disabled = blocked;
            button.setAttribute('aria-disabled', String(blocked));
        });
    }

    function directConnectionErrorMessage(error, endpoint, permissionState = 'unavailable') {
        const code = error?.code || 'connection_failed';
        let url;
        try { url = new URL(endpoint); } catch (_error) { url = null; }
        const localName = Boolean(url?.hostname.endsWith('.local'));
        const hostedCleartext = location.protocol === 'https:' && url?.protocol === 'http:';
        if (code === 'local_network_denied' || permissionState === 'denied') {
            return 'Local network access is blocked. Allow it for this site in Chrome settings, then try again. On macOS, you may also need to allow Chrome in System Settings > Privacy & Security > Local Network.';
        }
        if (code === 'timeout') {
            return localName
                ? 'The device did not respond. Make sure it is powered on and connected to the same Wi-Fi network, then search again or enter its IP address.'
                : 'The device did not respond. Make sure it is powered on, connected to the same Wi-Fi network, and still uses this IP address.';
        }
        if (code === 'subprotocol_mismatch' || code === 'unsupported_version'
            || code === 'invalid_capabilities' || code === 'invalid_envelope') {
            return 'This device is not compatible with the current browser tools. Update its firmware, then try again.';
        }
        if (code === 'connection_failed' || code === 'closed') {
            if (directPageOriginKind() === 'other') {
                return 'The device may have rejected this page Origin. Use https://espectre.dev, https://test.espectre.dev, or a loopback development portal explicitly enabled in the firmware.';
            }
            if (directPageOriginKind() === 'loopback') {
                return 'A local HTTP portal does not require a Local network access prompt. Confirm that this is a development firmware with loopback Origins enabled, reflash if it predates any-port localhost support, close other ESPectre tabs, and retry.';
            }
            if (hostedCleartext && browserSupport.hostedDirect === 'unsupported') {
                return directBrowserGuidance();
            }
            if (hostedCleartext && permissionState === 'prompt') {
                return 'Chrome is waiting for local network permission. Try again, allow access for this site, and keep the device on the same Wi-Fi network.';
            }
            const addressHelp = localName
                ? 'Search again or enter the device IP address. '
                : 'Check the device IP address. ';
            return `The browser could not connect to ESPectre. ${addressHelp}Make sure the device is powered on and connected to the same Wi-Fi network, close other ESPectre tabs, and try again.`;
        }
        console.warn('Local device connection failed:', error);
        return 'The browser could not connect to ESPectre. Check the device and try again.';
    }

    function setDirectConnectionHelp(message = '') {
        const help = directEndpointInput()?.closest('.device-connect-card')?.querySelector('.js-direct-help');
        if (!help) return;
        const copy = help.querySelector('.js-direct-help-copy');
        if (copy) copy.textContent = message;
        help.hidden = !message;
    }

    function setDirectConnectionStatus(message = '') {
        const status = directEndpointInput()?.closest('.device-connect-card')?.querySelector('.js-direct-status');
        if (!status) return;
        status.textContent = message;
        status.hidden = !message;
    }

    function directDiscoveryPanel(button) {
        return button?.closest('.device-connect-card')?.querySelector('.js-direct-discovery') || null;
    }

    let localDiscoveryAttempt = null;

    function beginLocalDiscovery(method) {
        finishLocalDiscovery(localDiscoveryAttempt, 'cancelled');
        const attempt = { tool_name: activeToolName(), method, startedAt: Date.now() };
        localDiscoveryAttempt = attempt;
        track('local_discovery', { tool_name: attempt.tool_name, method, result: 'attempt' });
        return attempt;
    }

    function finishLocalDiscovery(attempt, result, params = {}) {
        if (!attempt || localDiscoveryAttempt !== attempt) return;
        localDiscoveryAttempt = null;
        track('local_discovery', {
            tool_name: attempt.tool_name, method: attempt.method, result,
            duration_ms: Math.max(0, Date.now() - attempt.startedAt),
            ...(params.device_count !== undefined
                ? { device_count: params.device_count, truncated: params.truncated } : {}),
            ...(params.error_type
                ? { error_type: params.error_type, network_permission: params.network_permission } : {})
        });
    }

    function cancelDirectDiscovery({ clear = false } = {}) {
        finishLocalDiscovery(localDiscoveryAttempt, 'cancelled');
        directDiscoveryGeneration += 1;
        const client = directDiscoveryClient;
        directDiscoveryClient = null;
        client?.close();
        setDirectConnectionStatus();
        syncDirectDiscoveryButtons();
        if (clear) {
            $$('.js-direct-discovery').forEach((panel) => {
                panel.hidden = true;
                panel.replaceChildren();
            });
        }
    }

    function discoveredPeerChipLabel(chip) {
        return String(chip || '').toUpperCase().replace(/^ESP32([A-Z]\d)$/, 'ESP32-$1');
    }

    function createDiscoveryDeviceButton({
        deviceId,
        displayDeviceId = deviceId,
        displayName,
        frontend,
        chip,
        endpoint = '',
        className = '',
        actionText = 'Connect →',
        ariaLabel
    }) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = `btn-ghost direct-discovery-device ${className}`.trim();
        button.dataset.deviceId = deviceId;
        if (endpoint) button.dataset.endpoint = endpoint;
        button.setAttribute('aria-label', ariaLabel);
        const heading = document.createElement('span');
        heading.className = 'direct-discovery-device-heading';
        const name = document.createElement('strong');
        name.className = 'direct-discovery-device-name';
        name.textContent = displayName;
        const action = document.createElement('span');
        action.className = 'direct-discovery-device-action';
        action.setAttribute('aria-hidden', 'true');
        action.textContent = actionText;
        heading.append(name, action);
        const metadata = document.createElement('span');
        metadata.className = 'direct-discovery-device-meta';
        for (const [label, value, valueClass = ''] of [
            ['Frontend', frontend || 'Unknown'],
            ['Hardware', chip || 'Unknown'],
            ['Device ID', displayDeviceId, 'mono']
        ]) {
            const field = document.createElement('span');
            field.className = 'direct-discovery-device-field';
            const fieldLabel = document.createElement('span');
            fieldLabel.className = 'direct-discovery-device-label';
            fieldLabel.textContent = label;
            const fieldValue = document.createElement('span');
            fieldValue.className = `direct-discovery-device-value ${valueClass}`.trim();
            fieldValue.textContent = value;
            field.append(fieldLabel, fieldValue);
            metadata.appendChild(field);
        }
        button.append(heading, metadata);
        return button;
    }

    function discoveryNotice(result) {
        const notices = [];
        if (result.status === 'timeout') notices.push('A scan timed out.');
        else if (result.scanFailed) notices.push('Only one scan finished.');
        if (result.truncated) notices.push('A scan reached its result limit.');
        if (result.rejected_results > 0) notices.push('Some discovery records were rejected.');
        return notices.join(' ');
    }

    function renderDiscoveredPeers(panel, result, { selectionRequired = false } = {}) {
        panel.replaceChildren();
        const summary = document.createElement('p');
        summary.className = 'direct-discovery-summary';
        const count = result.devices.length;
        const notice = discoveryNotice(result);
        summary.textContent = selectionRequired
            ? `${count} matching device${count === 1 ? '' : 's'} found. Select one to connect.`
            : count
            ? `${count} local device${count === 1 ? '' : 's'} found.`
            : 'No compatible devices found. You can still enter a private IP address or device ID.';
        if (notice) {
            const warning = document.createElement('strong');
            warning.textContent = ` ${notice} Search again if a device is missing.`;
            summary.appendChild(warning);
        }
        panel.appendChild(summary);
        if (!result.devices.length) return;
        const list = document.createElement('ul');
        list.className = 'direct-discovery-list';
        for (const peer of result.devices) {
            const item = document.createElement('li');
            const displayName = peer.name || `ESPectre ${peer.device_id.slice(-6)}`;
            const frontend = formatFrontendLabel(peer.frontend);
            const chip = discoveredPeerChipLabel(peer.chip);
            const shortId = peer.device_id.slice(-6);
            const button = createDiscoveryDeviceButton({
                deviceId: peer.device_id,
                displayDeviceId: shortId,
                displayName,
                frontend,
                chip,
                endpoint: peer.endpoints[0],
                ariaLabel: `Connect to ${displayName}, ${frontend}, ${chip}, device ID ${shortId}`
            });
            button.dataset.frontend = peer.frontend;
            item.appendChild(button);
            list.appendChild(item);
        }
        panel.appendChild(list);
    }

    function directDiscoveryFailureMessage(error, permissionState) {
        if (error?.code === 'local_network_denied' || permissionState === 'denied') {
            return 'Local network access is blocked. Allow it for this site in Chrome settings, then search again.';
        }
        if (error?.code === 'unsupported_crypto') {
            return 'This browser cannot search for local devices. Enter the device IP address instead.';
        }
        if (error?.code === 'unsupported_capability') {
            return 'This device does not support browser search. Enter its IP address instead.';
        }
        if (error?.code === 'timeout') {
            return 'No device responded in time. Make sure ESPectre is powered on and connected to the same Wi-Fi network, then search again or enter its IP address.';
        }
        if (error?.code === 'invalid_envelope' || error?.code === 'unsupported_version') {
            return 'Search found an incompatible device. Update its firmware, or enter the IP address of another ESPectre device.';
        }
        if (error?.code === 'invalid_peer_result' || error?.code === 'frame_too_large') {
            return 'Search found a device it could not recognize. Enter the IP address of the ESPectre device you trust.';
        }
        if (error?.code === 'connection_failed') {
            return 'Search could not reach any devices. Make sure ESPectre is on the same Wi-Fi network, or enter its IP address.';
        }
        return 'Device search is unavailable on this network. Enter the ESPectre IP address instead.';
    }

    async function queryLocalPeers(onProgress = () => {}) {
        const client = makeDirectClient(DirectProtocolClient.createDiscoveryEndpoint());
        directDiscoveryClient = client;
        try {
            onProgress('Looking for compatible ESPectre devices…');
            try {
                return await client.discoverPeersBootstrap();
            } catch (error) {
                error.discoveryStage = 'query';
                throw error;
            }
        } finally {
            if (directDiscoveryClient === client) directDiscoveryClient = null;
            client.close();
        }
    }

    async function discoverLocalPeers(button) {
        cancelDirectDiscovery({ clear: true });
        if (directBrowserBlocked()) return;
        const panel = directDiscoveryPanel(button);
        if (!panel) return;
        const generation = directDiscoveryGeneration;
        panel.hidden = false;
        panel.textContent = 'Starting device search…';
        button.disabled = true;
        button.setAttribute('aria-disabled', 'true');
        const attempt = beginLocalDiscovery('browse');
        try {
            const result = await queryLocalPeers((message) => {
                if (generation === directDiscoveryGeneration) panel.textContent = message;
            });
            if (generation !== directDiscoveryGeneration) return;
            setDirectConnectionHelp();
            renderDiscoveredPeers(panel, result);
            finishLocalDiscovery(attempt, result.devices.length ? 'success' : 'empty', {
                device_count: result.devices.length, truncated: result.truncated
            });
        } catch (error) {
            if (generation !== directDiscoveryGeneration) return;
            const permissionState = await localNetworkAccessState();
            if (generation !== directDiscoveryGeneration) return;
            panel.textContent = directDiscoveryFailureMessage(error, permissionState);
            finishLocalDiscovery(attempt, 'failure', {
                error_type: errorType(error), network_permission: permissionState
            });
        } finally {
            if (generation === directDiscoveryGeneration) {
                button.disabled = false;
                button.setAttribute('aria-disabled', 'false');
            }
        }
    }

    async function localNetworkAccessState() {
        const detectState = window.ESPectreBrowserSupport.localNetworkAccessState;
        return typeof detectState === 'function'
            ? detectState(navigator) : 'unavailable';
    }

    function cancelDirectReconnect() {
        clearTimeout(directReconnectTimer);
        directReconnectTimer = 0;
        directReconnectAttempt = 0;
    }

    // The network or the page came back. Retry now, with a full set of attempts.
    function retryDirectReconnect() {
        if (!directClient || conn.mode !== 'direct' || conn.status !== 'connecting') return;
        directReconnectAttempt = 0;
        // Without a timer, an attempt is already in flight and must stay the only one.
        if (!directReconnectTimer) return;
        clearTimeout(directReconnectTimer);
        directReconnectTimer = 0;
        void reconnectDirect(directClient);
    }

    function scheduleDirectReconnect(client) {
        if (directClient !== client || conn.mode !== 'direct' || directReconnectTimer) return;
        if (pendingConfigVerification?.waitForReconnect) {
            pendingConfigVerification.observedDisconnect = true;
        }
        const extendedVerification = pendingConfigVerification?.waitForReconnect === true
            && Date.now() < pendingConfigVerification.deadlineAt;
        if (directReconnectAttempt >= DIRECT_RECONNECT_DELAYS_MS.length && !extendedVerification) {
            if (pendingConfigVerification?.waitForReconnect) {
                finishConfigVerification(
                    'unconfirmed', 'VerificationTimeout', pendingConfigVerification.timeoutMessage);
            }
            directClient = null;
            teardownConnection('reconnect_failed');
            toast('The device disconnected. Enter its address to reconnect.');
            return;
        }
        const delay = DIRECT_RECONNECT_DELAYS_MS[
            Math.min(directReconnectAttempt++, DIRECT_RECONNECT_DELAYS_MS.length - 1)
        ];
        setStatus('connecting');
        directReconnectTimer = setTimeout(() => {
            directReconnectTimer = 0;
            void reconnectDirect(client);
        }, delay);
    }

    async function reconnectDirect(client) {
        if (directClient !== client || conn.mode !== 'direct') return;
        let session;
        try {
            await client.connect({ timeoutMs: 5000 });
            session = directResourceSession(client);
            await client.handshake({ timeoutMs: 5000 });
            if (directResourceSessions.get(client) !== session) return;
            if (directClient !== client || conn.mode !== 'direct') {
                client.close();
                return;
            }
            if (!await refreshDirectDevice({ client })) return;
            if (directClient !== client || !client.connected) return;
            directReconnectAttempt = 0;
            setStatus('connected');
            toast('Device reconnected.');
            if (pendingConfigVerification) requestConfigVerification();
        } catch (error) {
            if (directClient !== client
                    || (session && directResourceSessions.get(client) !== session)) return;
            if (error?.code === 'device_mismatch') {
                disconnectMismatchedDevice();
                return;
            }
            client.close();
            if (monitor.calibrating) setCalibrationBusy(false);
            const permissionState = await localNetworkAccessState();
            if (directClient !== client) return;
            if (error?.code === 'local_network_denied' || permissionState === 'denied') {
                directClient = null;
                teardownConnection('local_network_denied');
                const message = directConnectionErrorMessage(error, client.endpoint, permissionState);
                setDirectConnectionHelp(message);
                toast(message);
                return;
            }
            scheduleDirectReconnect(client);
        }
    }

    async function refreshDirectDevice({ client = directClient } = {}) {
        if (!client?.connected || client.compatible === false || directClient !== client) return false;
        const session = directResourceSession(client);
        const current = () => directClient === client && client.connected
            && directResourceSessions.get(client) === session;
        const resources = ['device', 'health', 'sensing'];
        // OTA state feeds the shared firmware notice, even outside Device settings.
        if (client.capabilities?.resources?.includes('ota')) resources.push('ota');
        const needsWifi = () => activeToolName() === 'configure'
            || (route === 'tool-breathing' && window.breathingSupportsBand?.());
        if (needsWifi()) resources.push('wifi');
        if (activeToolName() === 'configure') {
            if (client.capabilities?.resources?.includes('mqtt')) resources.push('mqtt');
            if (directSupportsCommand('read_diagnostics')) resources.push('diagnostics');
        }
        // Keep local-network requests serial. Chrome may still be resolving its
        // Local Network Access grant when the Direct stream and handshake have
        // just completed, and rejects a concurrent fan-out before CORS runs.
        for (const resource of resources) {
            if (!current()) return false;
            const needed = () => resource === 'wifi' ? needsWifi()
                : !['mqtt', 'diagnostics'].includes(resource) || activeToolName() === 'configure';
            if (!needed()) continue;
            if (session.snapshots.has(resource)) continue;
            if (!session.pending.has(resource)) {
                const read = resource === 'sensing' ? readSensing(client)
                    : client.request('get', resource, resource === 'diagnostics' ? { fields: ['wifi_channel'] } : {});
                const request = read.then((snapshot) => {
                    if (resource === 'sensing') return;
                    if (!needed()) return;
                    // A write can invalidate this read, and a live event can supersede it.
                    if (current() && session.pending.get(resource) === request && !session.snapshots.has(resource)) {
                        session.snapshots.set(resource, snapshot);
                    }
                }).finally(() => {
                    if (session.pending.get(resource) === request) session.pending.delete(resource);
                });
                session.pending.set(resource, request);
            }
            try {
                await session.pending.get(resource);
            } catch (error) {
                if (!current()) return false;
                // A missing optional band control must not interrupt the presence stream.
                if (resource === 'wifi' && activeToolName() !== 'configure') continue;
                throw error;
            }
        }
        if (!current()) return false;
        const info = session.snapshots.get('device');
        const status = session.snapshots.get('health');
        const sensing = session.snapshots.get('sensing');
        const wifi = session.snapshots.get('wifi');
        const mqtt = session.snapshots.get('mqtt');
        const diagnostics = session.snapshots.get('diagnostics');
        const otaStatus = session.snapshots.get('ota');
        applySysinfo({
            ...directCapabilitiesSnapshot(client.capabilities),
            ...info,
            ...status,
            ...(diagnostics || {})
        });
        applyDirectConfig({ device: info, runtime: sensing, wifi, mqtt });
        trackDeviceProfile({ device: info, sensing, capabilities: client.capabilities });
        if (typeof syncMonitorPresence === 'function') syncMonitorPresence();
        // The OTA dialog lives in the shared shell. Seed it once, then let live events drive it.
        if (otaStatus && !session.ota) applyOtaStatus(otaStatus);
        return true;
    }

    async function resolveDiscoveredTarget(target, input) {
        const generation = directDiscoveryGeneration;
        const description = target.deviceId
            ? `device ID ${target.deviceId}`
            : target.shortId ? `device ID …${target.shortId}` : `device name “${target.search}”`;
        if (directBrowserBlocked()) throw new Error(directBrowserGuidance());
        setDirectConnectionHelp();
        setDirectConnectionStatus(`Looking for ${description} on this Wi-Fi network.`);
        const attempt = beginLocalDiscovery('target');
        let result;
        try {
            result = await queryLocalPeers();
        } catch (error) {
            if (generation !== directDiscoveryGeneration) return null;
            const permissionState = await localNetworkAccessState();
            if (generation !== directDiscoveryGeneration) return null;
            finishLocalDiscovery(attempt, 'failure', {
                error_type: errorType(error), network_permission: permissionState
            });
            throw new Error(directDiscoveryFailureMessage(error, permissionState), { cause: error });
        } finally {
            if (generation === directDiscoveryGeneration) setDirectConnectionStatus();
        }
        if (generation !== directDiscoveryGeneration) return null;
        const query = target.search.toLowerCase();
        const matches = result.devices.filter((peer) => target.deviceId
            ? peer.device_id === target.deviceId
            : target.shortId ? peer.device_id.endsWith(target.shortId)
                : [peer.name, peer.instance].some((value) => String(value || '').toLowerCase().includes(query)));
        finishLocalDiscovery(attempt, matches.length === 1 ? 'success' : (matches.length ? 'multiple' : 'empty'), {
            device_count: result.devices.length, truncated: result.truncated
        });
        const notice = discoveryNotice(result);
        if (matches.length === 0) {
            throw new Error(`No matching ${description} was found. ${notice ? notice + ' ' : ''}Search again, or enter the device IP address.`);
        }
        // An incomplete search can hide another device with the same name or short ID.
        if (matches.length > 1 || (notice && !target.deviceId)) {
            const panel = directDiscoveryPanel(input);
            if (panel) {
                panel.hidden = false;
                renderDiscoveredPeers(panel, { ...result, devices: matches }, { selectionRequired: true });
            }
            setDirectConnectionHelp();
            return null;
        }
        const peer = matches[0];
        return { display: peer.device_id, endpoint: peer.endpoints[0], deviceId: peer.device_id, frontend: peer.frontend };
    }

    async function connectDirect({ endpoint, deviceId, frontend, openView } = {}) {
        if (directClient || conn.status !== 'disconnected') return;
        cancelDirectDiscovery();
        const generation = directDiscoveryGeneration;
        const input = directEndpointInput();
        let target;
        try {
            if (endpoint) {
                const normalizedEndpoint = DirectProtocolClient.normalizeEndpoint(endpoint);
                target = {
                    display: deviceId || directTargetForEndpoint(normalizedEndpoint),
                    endpoint: normalizedEndpoint,
                    deviceId: deviceId || '',
                    frontend
                };
            } else {
                target = parseDirectTarget(input?.value || '');
                if (target.search) target = await resolveDiscoveredTarget(target, input);
                if (!target) return;
            }
        } catch (error) {
            if (generation !== directDiscoveryGeneration) return;
            setDirectConnectionHelp(error.message);
            toast(error.message);
            input?.setAttribute('aria-invalid', 'true');
            return;
        }
        if (generation !== directDiscoveryGeneration
            || directClient || conn.status !== 'disconnected') return;
        let normalizedEndpoint;
        try {
            normalizedEndpoint = DirectProtocolClient.normalizeEndpoint(target.endpoint);
        } catch (error) {
            console.warn('Invalid local device endpoint:', error);
            toast('This device address is not valid. Enter a private IP address, device ID, or device name.');
            input?.setAttribute('aria-invalid', 'true');
            return;
        }
        input?.removeAttribute('aria-invalid');
        setDirectConnectionHelp();
        rememberConnectionOrigin();
        track('tool_connection', {
            ...connectionParams(), transport: 'direct_http', result: 'attempt'
        });
        setStatus('connecting');
        let client;
        let session;
        try {
            client = makeDirectClient(normalizedEndpoint, target);
            directClient = client;
            cancelDirectReconnect();
            await client.connect();
            session = directResourceSession(client);
            await client.handshake();
            if (directClient !== client || directResourceSessions.get(client) !== session) return;
            conn.mode = 'direct';
            conn.endpoint = normalizedEndpoint;
            conn.deviceBannerSub = normalizedEndpoint;
            conn.connectedAt = Date.now();
            syncDirectEndpointInputs(target.display);
            if (!await refreshDirectDevice({ client })) return;
            if ((openView || (route === 'tool-monitor' ? 'live' : 'connectivity')) === 'live'
                && directSupportsSensingField('enabled')
                && session.snapshots.get('sensing')?.enabled !== true) {
                await writeSensing(client, { enabled: true });
            }
            if (directClient !== client || directResourceSessions.get(client) !== session) return;
            setStatus('connected');
            setDirectConnectionHelp();
            if (route === 'tool-raw-csi') {
                if (typeof window.rawCsiUseConnection === 'function') {
                    window.rawCsiUseConnection();
                }
            } else if (!LIVE_EXPERIENCE_ROUTES.has(route)) {
                const view = openView || (route === 'tool-monitor' ? 'live' : 'connectivity');
                setDeviceView(view);
            }
            track('tool_connection', {
                ...connectionParams(), transport: 'direct_http', result: 'success'
            });
            if (conn.toolName === 'configure') markToolReady('info');
            if (pendingLiveDestination) completeLiveConnectionNavigation();
        } catch (error) {
            let connectionError = error;
            if (directClient !== client
                    || (session && directResourceSessions.get(client) !== session)) return;
            if (error?.code === 'device_mismatch') {
                disconnectMismatchedDevice();
                return;
            }
            if (conn.mode === 'direct') {
                teardownConnection('connection_failed');
            } else {
                client?.close();
                directClient = null;
                setStatus('disconnected');
            }
            if (target.discoveryFallback) {
                try {
                    const discoveredTarget = await resolveDiscoveredTarget({
                        deviceId: target.deviceId,
                        search: target.deviceId,
                        shortId: ''
                    }, input);
                    if (discoveredTarget) {
                        return connectDirect({
                            endpoint: discoveredTarget.endpoint,
                            deviceId: discoveredTarget.deviceId,
                            frontend: discoveredTarget.frontend,
                            openView
                        });
                    }
                    return;
                } catch (fallbackError) {
                    connectionError = fallbackError;
                }
            }
            track('tool_connection', {
                ...connectionParams(), transport: 'direct_http', result: 'failure',
                error_type: errorType(connectionError)
            });
            const message = directConnectionErrorMessage(
                connectionError, normalizedEndpoint, await localNetworkAccessState());
            setDirectConnectionHelp(message);
            toast(message);
        }
    }
