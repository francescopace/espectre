/*
 * ESPectre - Configure tool
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

    function isFlespiBroker(host) {
        return host.trim().toLowerCase() === MQTT_PRESETS.flespi.configure.host;
    }

    // A clean form can still have a write pending. Each submission tracks only
    // which fields have since changed, so a later save cannot lose an earlier acknowledgement.
    let mqttDraft = { dirty: false, pending: new Set() };
    const MQTT_CREDENTIAL_FIELDS = [['username', 'cfg-mqtt-user'], ['password', 'cfg-mqtt-pass']];

    function applyConfigureMqttSnapshot(snapshot) {
        const preset = document.getElementById('cfg-mqtt-preset');
        if (!preset || mqttDraft.dirty || mqttDraft.pending.size || !snapshot.mqtt_host) return;
        // Autofill can populate credentials before an input event is delivered.
        if (cfgValue('cfg-mqtt-user') || cfgValue('cfg-mqtt-pass')) return;
        const { mqtt_scheme: scheme, mqtt_host: host, mqtt_port: port } = snapshot;
        preset.value = scheme ? configuredBrokerPreset(scheme, host, port) : 'cloud_broker';
        if (scheme) document.getElementById('cfg-mqtt-scheme').value = scheme;
        document.getElementById('cfg-mqtt-host').value = host;
        if (port) document.getElementById('cfg-mqtt-port').value = port;
        document.getElementById('cfg-topic-prefix').value =
            snapshot.mqtt_topic_prefix || snapshot.topic_prefix || MQTT_FORM_DEFAULTS.topicPrefix;
        applyMqttPresetFieldLocks('configure', MQTT_PRESETS[preset.value].configure);
        syncConfigureMqttCredentialMode();
    }

    function syncConfigureMqttCredentialMode() {
        const clear = document.getElementById('cfg-mqtt-credentials-clear').checked;
        const username = document.getElementById('cfg-mqtt-user');
        const password = document.getElementById('cfg-mqtt-pass');
        const isFlespi = isFlespiBroker(cfgValue('cfg-mqtt-host'));
        password.toggleAttribute('data-preset-locked', isFlespi);
        password.title = isFlespi ? 'Flespi does not use a password' : '';
        username.disabled = clear;
        password.disabled = clear || isFlespi;
        username.placeholder = clear ? 'No username' : isFlespi ? 'Enter a new token' : 'Enter a new username';
        password.placeholder = clear ? 'No password' : isFlespi ? 'Flespi does not use one' : 'Enter a new password';
        if (clear) username.value = '';
        if (clear || isFlespi) password.value = '';
    }

    function applyMqttPresetFieldLocks(_target, preset) {
        const fields = { scheme: 'cfg-mqtt-scheme', host: 'cfg-mqtt-host', port: 'cfg-mqtt-port' };
        const locked = new Set(preset.locked || []);
        Object.entries(fields).forEach(([name, id]) => {
            const input = document.getElementById(id);
            if (!input) return;
            const isLocked = locked.has(name);
            if (input instanceof HTMLSelectElement) input.disabled = isLocked;
            else input.readOnly = isLocked;
            input.toggleAttribute('data-preset-locked', isLocked);
            input.title = isLocked ? 'Set by the selected broker preset' : '';
        });
    }

    function browserBrokerHost(host) {
        return String(host || '')
            .trim()
            .replace(/^mqtts?:\/\//, '')
            .replace(/:\d+$/, '');
    }

    function configuredBrokerPreset(scheme, host, port) {
        const normalizedHost = browserBrokerHost(host).toLowerCase();
        if (scheme === 'mqtt' && normalizedHost === 'homeassistant.local'
                && Number(port) === Number(MQTT_PRESETS.home_assistant.configure.port)) {
            return 'home_assistant';
        }
        if (isFlespiBroker(normalizedHost)) return 'flespi';
        if (normalizedHost.endsWith('.hivemq.cloud')) return 'hivemq_cloud';
        if (normalizedHost.endsWith('.emqxsl.com') || normalizedHost.endsWith('.emqx.cloud')) {
            return 'emqx_cloud';
        }
        const localIpv4 = /^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)/.test(normalizedHost);
        if (normalizedHost === 'localhost' || normalizedHost.endsWith('.local') || localIpv4) {
            return 'lan_broker';
        }
        return 'cloud_broker';
    }

    function applyConfigureMqttPreset(presetName, { clearCredentials = true } = {}) {
        const select = document.getElementById('cfg-mqtt-preset');
        const resolvedName = MQTT_PRESETS[presetName] ? presetName : 'cloud_broker';
        const preset = MQTT_PRESETS[resolvedName];
        select.value = resolvedName;
        document.getElementById('cfg-mqtt-scheme').value = preset.configure.scheme;
        document.getElementById('cfg-mqtt-host').value = preset.configure.host;
        document.getElementById('cfg-mqtt-host').placeholder = preset.configure.hostPlaceholder;
        document.getElementById('cfg-mqtt-port').value = preset.configure.port;
        document.getElementById('cfg-topic-prefix').value = MQTT_FORM_DEFAULTS.topicPrefix;
        applyMqttPresetFieldLocks('configure', preset.configure);
        if (clearCredentials) {
            document.getElementById('cfg-mqtt-user').value = '';
            document.getElementById('cfg-mqtt-pass').value = '';
            document.getElementById('cfg-mqtt-credentials-clear').checked = false;
        }
        syncConfigureMqttCredentialMode();
    }

    /* =========================================================== configure */

    const WIFI_SCAN_POLL_INTERVAL_MS = 1000;
    const WIFI_SCAN_TIMEOUT_MS = 30 * 1000;
    let wifiScanGeneration = 0;
    let wifiScanActive = false;

    function cfgValue(id) {
        return document.getElementById(id).value;
    }

    const utf8Length = (value) => new TextEncoder().encode(String(value)).byteLength;

    function directConfigSnapshot(config) {
        const device = config.device || {};
        const wifi = config.wifi || {};
        const mqtt = config.mqtt || {};
        const sensing = config.sensing || {};
        return {
            traffic_generator_target_mac: sensing.traffic_generator_target_mac,
            device_label: device.label ?? '',
            wifi_ssid: wifi.ssid || '',
            wifi_band: wifi.band || '',
            wifi_pinned_bssid: wifi.pinned_bssid,
            wifi_bssid: wifi.bssid || '',
            wifi_connected: wifi.connected === true,
            wifi_apply_state: wifi.apply_state || '',
            mqtt_host: mqtt.host || '',
            mqtt_scheme: mqtt.scheme || '',
            mqtt_port: mqtt.port || 0,
            topic_prefix: mqtt.topic_prefix || ''
        };
    }

    function finishConfigVerification(result, errorType, message = '') {
        if (!pendingConfigVerification) return;
        clearTimeout(pendingConfigVerification.timer);
        const action = pendingConfigVerification.action;
        pendingConfigVerification = null;
        if (message) toast(message);
        track('configure_change', {
            action,
            result,
            ...(errorType ? { error_type: errorType } : {})
        });
    }

    function configVerificationCanWait(pending) {
        return pending.waitForReconnect && Date.now() < pending.deadlineAt;
    }

    function scheduleConfigVerification(pending) {
        if (pendingConfigVerification !== pending) return;
        clearTimeout(pending.timer);
        pending.timer = setTimeout(requestConfigVerification, CONFIG_VERIFICATION_RETRY_MS);
    }

    async function requestConfigVerification() {
        const pending = pendingConfigVerification;
        if (!pending || pending.requestPending) return;
        clearTimeout(pending.timer);
        if (directClient && conn.mode === 'direct' && conn.status === 'connecting') {
            if (configVerificationCanWait(pending)) {
                pending.observedDisconnect = true;
                scheduleConfigVerification(pending);
            } else {
                finishConfigVerification(
                    'unconfirmed', 'VerificationTimeout', pending.timeoutMessage);
            }
            return;
        }
        if (!directClient?.connected) {
            if (configVerificationCanWait(pending)) {
                pending.observedDisconnect = true;
                scheduleConfigVerification(pending);
            } else {
                finishConfigVerification(
                    'unconfirmed', 'VerificationUnavailable', pending.timeoutMessage);
            }
            return;
        }
        pending.attempts += 1;
        const client = directClient;
        const session = directResourceSession(client);
        const sensing = pending.resource === 'sensing';
        pending.requestPending = true;
        try {
            const snapshot = await (sensing ? readConfirmedSensing(client, { refreshControls: true })
                : client.request('get', pending.resource));
            if (pendingConfigVerification !== pending || directClient !== client) return;
            if (directResourceSessions.get(client) !== session) {
                if (pending.waitForReconnect) scheduleConfigVerification(pending);
                return;
            }
            const config = { [pending.resource]: snapshot };
            if (!sensing) {
                rememberDirectResource(client, pending.resource, snapshot);
                applyDirectConfig(config);
            }
            evaluateConfigVerification(directConfigSnapshot(config), pending);
        } catch (_error) {
            if (pendingConfigVerification !== pending) return;
            if (configVerificationCanWait(pending)) {
                pending.observedDisconnect = true;
                scheduleConfigVerification(pending);
            } else {
                finishConfigVerification(
                    'unconfirmed', 'VerificationRequestFailed', pending.timeoutMessage);
            }
        } finally {
            pending.requestPending = false;
        }
    }

    function beginConfigVerification(action, verification, acknowledgement = {}, resource) {
        if (pendingConfigVerification) finishConfigVerification('unconfirmed', 'Superseded');
        const normalized = typeof verification === 'function'
            ? { verify: verification }
            : verification;
        const timeoutMs = Number(normalized.timeoutMs) || 0;
        const waitForReconnect = normalized.waitForReconnect === true;
        pendingConfigVerification = {
            action,
            resource,
            requestPending: false,
            verify: normalized.verify,
            evaluate: normalized.evaluate,
            attempts: 0,
            timer: null,
            waitForReconnect,
            observedDisconnect: waitForReconnect
                && (conn.status === 'connecting' || !directClient?.connected || directReconnectAttempt > 0),
            requiresReconnect: typeof normalized.requiresReconnect === 'function'
                ? normalized.requiresReconnect(acknowledgement?.data || acknowledgement)
                : false,
            deadlineAt: timeoutMs > 0 ? Date.now() + timeoutMs : 0,
            timeoutMessage: normalized.timeoutMessage || ''
        };
        pendingConfigVerification.timer = setTimeout(
            requestConfigVerification,
            Number(normalized.initialDelayMs) || CONFIG_VERIFICATION_INITIAL_DELAY_MS
        );
    }

    function evaluateConfigVerification(snapshot, request = null) {
        const pending = pendingConfigVerification;
        if (!pending) return;
        // A delayed sensing event can match a previous destination. Only the
        // verification request can confirm the saved target or count a mismatch.
        if (pending.resource === 'sensing' && request !== pending) return;
        const field = { device: 'device_label', wifi: 'wifi_bssid', mqtt: 'mqtt_host' }[pending.resource];
        if (field && snapshot[field] === undefined) return;
        clearTimeout(pending.timer);
        if (pending.evaluate) {
            const outcome = pending.evaluate(snapshot, pending);
            if (outcome) {
                finishConfigVerification(outcome.result, outcome.errorType, outcome.message);
            } else if (pending.deadlineAt > 0 && Date.now() >= pending.deadlineAt) {
                finishConfigVerification(
                    'unconfirmed', 'VerificationTimeout', pending.timeoutMessage);
            } else {
                scheduleConfigVerification(pending);
            }
            return;
        }
        if (pending.verify(snapshot)) {
            finishConfigVerification('success');
        } else if (pending.attempts >= CONFIG_VERIFICATION_MAX_ATTEMPTS) {
            finishConfigVerification('unconfirmed', 'VerificationMismatch', pending.timeoutMessage);
        } else {
            pending.timer = setTimeout(requestConfigVerification, CONFIG_VERIFICATION_RETRY_MS);
        }
    }

    async function cfgApply(action, successMessage, requestMethod, resource, params = {}, verification, current = () => true) {
        const resolvedSuccessMessage = (result = {}) => (
            typeof successMessage === 'function' ? successMessage(result) : successMessage
        );
        if (conn.mode === 'demo') {
            toast(resolvedSuccessMessage() + ' (demo — nothing written)');
            return true;
        }
        if (!directClient?.connected) {
            toast('ESPectre is not connected.');
            track('configure_change', { action, result: 'failure', error_type: 'NotConnected' });
            return false;
        }
        try {
            const result = await (resource === 'sensing' && requestMethod === 'patch'
                ? writeSensing(directClient, params)
                : directClient.request(requestMethod, resource, params));
            // A superseded request can still have been accepted by the device.
            if (current()) {
                toast(resolvedSuccessMessage(result?.data || result));
                track('configure_change', { action, result: 'accepted' });
                if (verification) beginConfigVerification(
                    action, verification, result?.data || result, resource.split('/')[0]);
            }
            return true;
        } catch (error) {
            if (!current()) return false;
            console.warn('Device setting update failed:', error);
            toast('The setting could not be saved. Check the values and try again.');
            track('configure_change', { action, result: 'failure', error_type: errorType(error) });
            return false;
        }
    }

    function cfgValidationFailed(action, message) {
        toast(message);
        track('configure_change', { action, result: 'validation_failure' });
    }

    async function cfgRefreshDevice() {
        if (conn.mode === 'direct' && directClient?.connected) {
            try {
                await refreshDirectDevice();
            } catch (error) {
                console.warn('Direct device refresh failed:', error);
            }
        }
    }

    function renderWifiAccessPoints(snapshot = {}) {
        const select = document.getElementById('cfg-bssid');
        const scanButton = $('.js-wifi-scan');
        if (!select || !scanButton) return;
        const scanning = snapshot.scanning === true;
        if (!scanning && Array.isArray(snapshot.access_points)) {
            const options = [new Option('Automatic (strongest available)', '')];
            snapshot.access_points.forEach((accessPoint) => {
                const bssid = String(accessPoint?.bssid || '').toUpperCase();
                const rssi = Number(accessPoint?.rssi_dbm);
                if (!/^[0-9A-F]{2}(?::[0-9A-F]{2}){5}$/.test(bssid)
                        || !Number.isInteger(rssi)) return;
                options.push(new Option(`${bssid} · ${rssi} dBm`, bssid));
            });
            if (currentWifiBssid && !options.some((option) => option.value === currentWifiBssid)) {
                options.push(new Option(`${currentWifiBssid} · preferred`, currentWifiBssid));
            }
            select.replaceChildren(...options);
        }
        select.value = currentWifiBssid;
        select.disabled = scanning;
        scanButton.disabled = scanning;
        scanButton.classList.toggle('is-scanning', scanning);
        scanButton.setAttribute('aria-busy', String(scanning));
    }

    async function cfgRefreshWifiAccessPoints() {
        if (wifiScanActive || document.hidden || route !== 'tool-configure') return;
        const demo = conn.mode === 'demo';
        const client = directClient;
        if (!demo && (!client?.connected || !monitor.commands.has('scan_wifi'))) return;
        const generation = ++wifiScanGeneration;
        wifiScanActive = true;
        renderWifiAccessPoints({ scanning: true, message: 'Scanning for nearby access points…' });
        try {
            if (demo) {
                await new Promise((resolve) => setTimeout(resolve, 700));
                if (generation !== wifiScanGeneration || conn.mode !== 'demo') return;
                renderWifiAccessPoints({
                    access_points: [
                        { bssid: 'E6:FA:C4:20:19:DE', channel: 6, rssi_dbm: -43 },
                        { bssid: 'A2:11:7C:09:88:31', channel: 11, rssi_dbm: -67 }
                    ]
                });
                return;
            }
            await client.request('post', 'wifi/scans');
            const deadline = Date.now() + WIFI_SCAN_TIMEOUT_MS;
            let interval = WIFI_SCAN_POLL_INTERVAL_MS;
            while (Date.now() < deadline) {
                await new Promise((resolve) => setTimeout(resolve, interval));
                if (generation !== wifiScanGeneration || document.hidden
                        || route !== 'tool-configure' || directClient !== client || !client.connected) return;
                const snapshot = await client.request('get', 'wifi/access-points');
                if (generation !== wifiScanGeneration || directClient !== client || !client.connected) return;
                renderWifiAccessPoints(snapshot);
                if (!snapshot.scanning) return;
                interval = Math.min(interval + WIFI_SCAN_POLL_INTERVAL_MS, 3000);
            }
            if (directClient !== client || !client.connected) return;
            renderWifiAccessPoints({ scanning: false, message: 'The scan took too long. Try again.' });
        } catch (error) {
            if (generation !== wifiScanGeneration || directClient !== client || !client?.connected) return;
            console.warn('Access point scan failed:', error);
            renderWifiAccessPoints({
                scanning: false,
                message: 'The scan failed. Check the connection and try again.'
            });
        } finally {
            if (generation === wifiScanGeneration) {
                wifiScanActive = false;
                renderWifiAccessPoints({ scanning: false });
            }
        }
    }

    function cancelWifiScan({ clear = false } = {}) {
        if (!wifiScanActive && !clear) return;
        wifiScanGeneration += 1;
        wifiScanActive = false;
        if (clear) currentWifiBssid = '';
        renderWifiAccessPoints(clear ? { access_points: [] } : {});
    }

    async function cfgSaveWifi() {
        const bssid = cfgValue('cfg-bssid').trim().toUpperCase();
        const action = bssid ? 'set_wifi_bssid' : 'clear_wifi_bssid';
        const requestMethod = bssid ? 'put' : 'delete';
        const params = bssid ? { bssid, force: false } : {};
        const verification = {
            waitForReconnect: true,
            timeoutMs: WIFI_BSSID_VERIFICATION_TIMEOUT_MS,
            initialDelayMs: CONFIG_VERIFICATION_RETRY_MS,
            timeoutMessage: 'The Wi-Fi update could not be confirmed. Reconnect to the device and check its current access point.',
            requiresReconnect: (acknowledgement) => {
                const current = String(acknowledgement?.current_bssid || '').toUpperCase();
                return !bssid || current !== bssid;
            },
            evaluate: (snapshot, pending) => {
                const state = String(snapshot.wifi_apply_state || '').toLowerCase();
                const configuredBssid = String(snapshot.wifi_pinned_bssid ?? snapshot.wifi_bssid ?? '').toUpperCase();
                const matches = configuredBssid === bssid;
                if (state === 'recovery_required') {
                    return {
                        result: 'failure', errorType: 'WifiRecoveryRequired',
                        message: 'The previous Wi-Fi selection could not be restored. Device recovery is required.'
                    };
                }
                if (state === 'rolled_back') {
                    return {
                        result: 'failure', errorType: 'WifiRolledBack',
                        message: 'The requested access point was unavailable. The previous Wi-Fi selection was restored.'
                    };
                }
                if (state === 'applied') {
                    return matches
                        ? { result: 'success', message: 'Wi-Fi access-point selection verified.' }
                        : {
                            result: 'unconfirmed', errorType: 'VerificationMismatch',
                            message: 'The device reconnected with a different Wi-Fi selection.'
                        };
                }
                if (state) return null;
                if (pending.requiresReconnect && !pending.observedDisconnect) return null;
                if (snapshot.wifi_connected && matches) {
                    return { result: 'success', message: 'Wi-Fi access-point selection verified.' };
                }
                if (pending.observedDisconnect && snapshot.wifi_connected && !matches) {
                    return {
                        result: 'failure', errorType: 'WifiRolledBack',
                        message: 'The requested access point was unavailable. The previous Wi-Fi selection was restored.'
                    };
                }
                return null;
            }
        };
        await cfgApply(
            action,
            (acknowledgement) => {
                if (!bssid) return 'Automatic Wi-Fi selection saved. The device is reconnecting.';
                const currentBssid = String(acknowledgement?.current_bssid || '').toUpperCase();
                return currentBssid === bssid
                    ? 'Wi-Fi preference saved. This access point is already active.'
                    : 'Wi-Fi preference saved. The device is reconnecting.';
            },
            requestMethod, 'wifi/bssid', params, verification);
    }

    const CONFIG_CLEAR_DIALOGS = Object.freeze({
        wifi: Object.freeze({
            kicker: 'Wi-Fi connection',
            title: 'Reset Wi-Fi configuration?',
            description: 'This removes the saved Wi-Fi network and password from the device.',
            warning: 'The device will disconnect. Connect it to Wi-Fi again over USB to restore network access.',
            confirm: 'Reset Wi-Fi'
        }),
        mqtt: Object.freeze({
            kicker: 'MQTT integration',
            title: 'Remove MQTT configuration?',
            description: 'This removes the broker host, port, username, password, and topic prefix.',
            warning: 'Wi-Fi stays connected, but MQTT automations and Home Assistant discovery will stop.',
            confirm: 'Remove MQTT'
        }),
        mqttCredentials: Object.freeze({
            kicker: 'MQTT integration',
            title: 'Clear blank fields?',
            description: 'This firmware may reuse saved credentials on a different broker. Cancel to enter any username or password you want to keep.',
            warning: 'Saving clears the stored username or password for each field you left blank.',
            confirm: 'Clear and save'
        })
    });

    function closeConfigClearDialog(confirmed = false) {
        const modal = $('.js-config-clear-modal');
        if (!modal || modal.hidden) return;
        modal.hidden = true;
        syncModalOpenState();
        if (configClearReturnFocus && configClearReturnFocus.isConnected) configClearReturnFocus.focus();
        configClearReturnFocus = null;
        const resolve = configClearResolve;
        configClearResolve = null;
        if (resolve) resolve(confirmed);
    }

    function openConfigClearDialog(kind, returnFocus) {
        const copy = CONFIG_CLEAR_DIALOGS[kind];
        if (!copy) return Promise.resolve(false);
        if (configClearResolve) closeConfigClearDialog(false);
        const modal = $('.js-config-clear-modal');
        $('.js-config-clear-kicker').textContent = copy.kicker;
        $('.js-config-clear-title').textContent = copy.title;
        $('.js-config-clear-description').textContent = copy.description;
        $('.js-config-clear-warning').textContent = copy.warning;
        $('.js-config-clear-confirm').textContent = copy.confirm;
        configClearReturnFocus = returnFocus || document.activeElement;
        modal.hidden = false;
        syncModalOpenState();
        document.getElementById('config-clear-cancel').focus();
        return new Promise((resolve) => { configClearResolve = resolve; });
    }

    async function cfgClearWifi() {
        if (conn.mode !== 'demo' && !directClient?.connected) {
            toast('ESPectre is not connected.');
            track('configure_change', {
                action: 'clear_wifi', result: 'failure', error_type: 'NotConnected'
            });
            return;
        }
        if (!await openConfigClearDialog('wifi', document.activeElement)) return;
        if (conn.mode === 'demo') {
            toast('Wi-Fi configuration removed. (demo — nothing written)');
            return;
        }
        let result = 'accepted';
        let message = 'Wi-Fi settings removed. Connect the device to Wi-Fi again over USB.';
        try {
            await directClient.request('delete', 'wifi/credentials', {}, { timeoutMs: 3000 });
        } catch (error) {
            if (error?.code !== 'timeout' && error?.code !== 'closed') {
                console.warn('Wi-Fi reset failed:', error);
                toast('Wi-Fi settings could not be removed. Check the connection and try again.');
                track('configure_change', {
                    action: 'clear_wifi', result: 'failure', error_type: errorType(error)
                });
                return;
            }
            result = 'unconfirmed';
            message = 'Wi-Fi reset sent. The device disconnected as expected; connect it to Wi-Fi again over USB.';
        }
        ['cfg-ssid', 'cfg-channel', 'cfg-wifi-band', 'cfg-wifi-phy', 'cfg-bssid'].forEach((id) => {
            document.getElementById(id).value = '';
        });
        track('configure_change', { action: 'clear_wifi', result });
        toast(message);
        teardownConnection('wifi_cleared');
    }

    async function cfgSaveMqtt() {
        const scheme = cfgValue('cfg-mqtt-scheme');
        const host = cfgValue('cfg-mqtt-host').trim();
        const username = cfgValue('cfg-mqtt-user').trim();
        const password = cfgValue('cfg-mqtt-pass');
        const clearCredentials = document.getElementById('cfg-mqtt-credentials-clear').checked;
        if (!scheme || !host || !cfgValue('cfg-mqtt-port')) {
            cfgValidationFailed('update_mqtt', 'MQTT needs a scheme, host, and port.');
            return;
        }
        if (!['mqtt', 'mqtts'].includes(scheme) || /[\s/?#@[\]]/.test(host)
                || (host.includes(':') && !/^[0-9a-f:.]+$/i.test(host))) {
            cfgValidationFailed('update_mqtt', 'Enter a host or IP address without a scheme, port, path, or credentials.');
            return;
        }
        const port = Number(cfgValue('cfg-mqtt-port'));
        const topicPrefix = cfgValue('cfg-topic-prefix').trim().replace(/\/+$/, '');
        if (!Number.isInteger(port) || port < 1 || port > 65535 || !topicPrefix || /[+#\0]/.test(topicPrefix)) {
            cfgValidationFailed('update_mqtt', 'Use a port from 1 to 65535 and a topic prefix without MQTT wildcards.');
            return;
        }
        const mqttParams = { scheme, host, port, topic_prefix: topicPrefix };
        const isFlespi = isFlespiBroker(host);
        if (username || clearCredentials) mqttParams.username = clearCredentials ? '' : username;
        if (isFlespi || clearCredentials) mqttParams.password = '';
        else if (password) mqttParams.password = password;
        await submitMqttDraft(mqttParams);
    }

    // A queued save can capture the form before a prior write clears its fields.
    function omitPreviousMqttCredentials(params, previous) {
        for (const [key, id] of MQTT_CREDENTIAL_FIELDS) {
            if (!params[key] || previous.edits.has(id)) continue;
            delete params[key];
            // Clear fields from another broker even if the new save needs a retry.
            // A pending removal clears the form only after it succeeds.
            if (previous.broker) document.getElementById(id).value = '';
        }
    }

    async function submitMqttDraft(params) {
        const draft = mqttDraft;
        const broker = params && `${params.scheme}://${params.host.toLowerCase()}:${params.port}`;
        for (const previous of draft.pending) {
            if (params && previous.broker !== broker) omitPreviousMqttCredentials(params, previous);
        }
        const edits = new Set();
        const submission = { broker, edits };
        draft.pending.add(submission);
        try {
            if (!await queueMqttChange(params) || mqttDraft !== draft) return;
        } finally {
            draft.pending.delete(submission);
        }
        draft.dirty = edits.size > 0;
        if (!params && !draft.dirty && !draft.pending.size) return applyConfigureMqttDefaults();

        for (const [, id] of MQTT_CREDENTIAL_FIELDS) {
            if (!edits.has(id)) document.getElementById(id).value = '';
        }
        if (!edits.has('cfg-mqtt-credentials-clear')) {
            document.getElementById('cfg-mqtt-credentials-clear').checked = false;
        }
        syncConfigureMqttCredentialMode();
    }

    async function queueMqttChange(params) {
        const client = directClient;
        if (!client?.connected) return applyMqttChange(params);
        if (pendingConfigVerification?.resource === 'mqtt') {
            finishConfigVerification('unconfirmed', 'Superseded');
        }
        const session = directResourceSession(client);
        const deviceId = conn.deviceId;
        const sameSession = () => directClient === client && client.connected && conn.deviceId === deviceId
            && directResourceSessions.get(client) === session;
        const current = () => sameSession() && session.mqttChange === pending;
        // Only saves can supersede each other. A later save may rely on a confirmed deletion
        // to clear omitted credentials, so it must also stop if that deletion fails.
        const removal = session.mqttRemoval;
        const apply = async () => {
            if (params && removal && !await removal) return false;
            const active = params ? current : sameSession;
            if (!active() || !await applyMqttChange(params, session, active) || !sameSession()) return false;
            // Neither a cached snapshot nor an in-flight settings refresh
            // predating this write may seed the editor again.
            session.pending.delete('mqtt');
            session.snapshots.delete('mqtt');
            return true;
        };
        const pending = (session.mqttChange || Promise.resolve()).then(apply, apply);
        session.mqttChange = pending;
        if (params) return pending;
        session.mqttRemoval = pending;
        try {
            return await pending;
        } finally {
            if (session.mqttRemoval === pending) delete session.mqttRemoval;
        }
    }

    function nativeBindsMqttCredentials(device) {
        // Native 3.2.3 first clears omitted credentials on a broker change.
        if (device?.frontend !== 'native' || typeof device.firmware !== 'string' || device.firmware.length > 31) return false;
        const version = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(-.*)?$/.exec(device.firmware);
        if (!version) return false;
        const suffix = version[4];
        const snapshot = /^-(?:dev|preview)\.[1-9]\d{0,4}\+g[0-9a-f]{7}$/.test(suffix);
        if (suffix && !snapshot && !/^-\d+-g[0-9a-f]+$/.test(suffix)) return false;
        const [, major, minor, patch] = version.map(Number);
        // A 3.2.3 snapshot predates the fix's release. A Git build based on 3.2.3 follows it.
        return major > 3 || (major === 3 && (minor > 2 || (minor === 2 && patch >= (snapshot ? 4 : 3))));
    }

    async function applyMqttChange(mqttParams, session, current) {
        if (!mqttParams) {
            return cfgApply('clear_mqtt', 'MQTT settings cleared.', 'delete', 'mqtt', {},
                (snapshot) => !snapshot.mqtt_host, current);
        }
        const { scheme, host, port } = mqttParams;
        const omitted = mqttParams.username === undefined || mqttParams.password === undefined;
        if (session && omitted && !nativeBindsMqttCredentials(session.snapshots.get('device'))) {
            if (route !== 'tool-configure' || configClearResolve) return false;
            if (!await openConfigClearDialog('mqttCredentials', document.activeElement) || !current()) return false;
            mqttParams.username ??= '';
            mqttParams.password ??= '';
        }
        return cfgApply('update_mqtt', 'MQTT settings saved.',
            'patch', 'mqtt', mqttParams,
            (snapshot) => snapshot.mqtt_scheme === scheme
                && snapshot.mqtt_host === host && Number(snapshot.mqtt_port) === port, current);
    }

    function applyConfigureMqttDefaults() {
        mqttDraft = { dirty: false, pending: new Set() };
        if (!document.getElementById('cfg-mqtt-preset')) return;
        applyConfigureMqttPreset('home_assistant');
    }

    async function cfgClearMqtt() {
        if (conn.mode !== 'demo' && !directClient?.connected) {
            toast('ESPectre is not connected.');
            track('configure_change', {
                action: 'clear_mqtt', result: 'failure', error_type: 'NotConnected'
            });
            return;
        }
        const client = directClient;
        const session = client && directResourceSession(client);
        const deviceId = conn.deviceId;
        if (!await openConfigClearDialog('mqtt', document.activeElement)) return;
        if (client !== directClient || conn.deviceId !== deviceId
                || (session && directResourceSessions.get(client) !== session)) return;
        await submitMqttDraft(null);
    }

    async function cfgSaveDeviceLabel(label) {
        if (typeof label !== 'string' || /[\r\n\0]/.test(label) || utf8Length(label) > 32) {
            cfgValidationFailed('update_device', 'Use a single-line device name that fits within the 32-byte limit. Shorten names with accented or non-Latin characters if needed.');
            return false;
        }
        return cfgApply('update_device', 'Device name saved.', 'patch', 'device',
            { label },
            (snapshot) => (snapshot.device_label || '') === label);
    }

    // A check belongs to one Direct connection. An accepted installation can
    // outlive it because Native stops Direct before downloading the image.
    const otaInstallationErrors = new WeakMap();

    function finishOtaTracking(result, errorType, state) {
        if (!otaTracking) return;
        const { startedAt, channel, timer } = otaTracking;
        clearTimeout(timer);
        otaTracking = null;
        track('ota_update_result', {
            result,
            ota_state: state || 'unknown',
            duration_ms: Math.max(0, Date.now() - startedAt),
            channel,
            ...(errorType ? { error_type: errorType } : {})
        });
    }

    function rememberUnconfirmedInstallation(installation) {
        const status = {
            state: 'error', channel: installation.channel,
            current_version: installation.ota.lastStatus?.current_version,
            message: 'The update could not be confirmed. Check the installed version and try again.'
        };
        otaInstallationErrors.set(installation.client, status);
        return status;
    }

    function beginOtaTracking(installation) {
        otaTracking = installation;
        installation.timer = setTimeout(() => {
            if (otaTracking !== installation) return;
            finishOtaTracking('unconfirmed', 'StatusTimeout', installation.lastState);
            const { ota, lastState } = installation;
            if (currentOtaSession()?.ota === ota && ['starting', 'checking'].includes(lastState)) {
                ota.check = null;
                renderOtaStatus(ota, rememberUnconfirmedInstallation(installation));
                return;
            }
            syncOtaUpdateButton();
        }, OTA_TRACKING_TIMEOUT_MS);
    }

    function reconcileOtaInstallation(ota, status) {
        const installation = otaTracking || ota.start;
        if (!installation || installation.client !== directClient) return;
        if (!otaTracking && installation.outcome) return;
        const { state, channel } = status;
        const version = status.current_version || currentOtaSession()?.snapshots.get('device')?.firmware;
        const reconnected = installation.ota !== ota;
        // Native stops Direct before reboot_scheduled can arrive. Another client
        // may already have started a new catalog check when we reconnect.
        const freshBoot = Number.isInteger(installation.bootId) && Number.isInteger(status.boot_id)
            && installation.bootId !== status.boot_id;
        if (reconnected && version && version === installation.targetVersion
                && (installation.action !== 'reinstall' || installation.lastState === 'reboot_scheduled' || freshBoot)) {
            finishOtaTracking('success', null, 'reconnected');
            otaClose();
            toast('Device is back online on ' + version + '.');
            return;
        }
        // A foreign snapshot can precede our first progress event. Once Native's
        // single worker has started our check, a new channel replaces its result.
        const superseded = channel && channel !== installation.channel;
        if (superseded && !reconnected && installation.lastState !== 'checking') return;
        if (!superseded) {
            installation.lastState = state;
            if (!['idle', 'up_to_date', 'update_available', 'error'].includes(state)) return;
        }
        if (!otaTracking) {
            // Keep the first outcome until HTTP confirms this installation was accepted.
            installation.outcome = status;
            return;
        }
        if (superseded) {
            if (!reconnected) rememberUnconfirmedInstallation(installation);
            finishOtaTracking('unconfirmed', 'Superseded', state);
        } else if (state === 'error') {
            otaInstallationErrors.set(directClient, { ...status, current_version: version });
            finishOtaTracking('failure', 'DeviceReportedError', state);
        } else {
            // The device is no longer installing. A new check cannot establish
            // the outcome of an earlier installation on a different version.
            finishOtaTracking('unconfirmed', 'VerificationMismatch', state);
        }
    }

    function otaModalDescriptionElement() {
        const modal = $('.js-ota-modal');
        return modal ? modal.querySelector('.modal-description') : null;
    }

    function setOtaModalDescription(text) {
        const description = otaModalDescriptionElement();
        if (description && text) description.textContent = text;
    }

    function syncOtaModalDescription() {
        const modal = $('.js-ota-modal');
        if (!modal || modal.hidden) return;
        const ota = currentOtaSession()?.ota;
        const state = ota?.state;
        if (state === 'downloading') {
            setOtaModalDescription('Downloading firmware…');
        } else if (state === 'applying') {
            setOtaModalDescription('Applying firmware…');
        } else if (state === 'reboot_scheduled') {
            setOtaModalDescription('Update applied. Waiting for the device to come back online…');
        } else if (state === 'error') {
            setOtaModalDescription(ota.message || 'Update failed.');
        } else if (state === 'checking') {
            setOtaModalDescription('Checking for updates…');
        } else {
            setOtaModalDescription('Choose a channel and review the firmware before installing it.');
        }
    }

    function selectedOtaChannel() {
        const el = document.getElementById('ota-channel');
        const value = (el && el.value ? String(el.value) : '').trim();
        return value;
    }

    function resetOtaChannelSelection() {
        syncOtaConfirmation(null);
        otaDefaultChannel = '';
        otaChannelChanged = false;
        otaInstallationErrors.delete(directClient);
        const session = directResourceSessions.get(directClient);
        if (session) delete session.ota;
        const el = document.getElementById('ota-channel');
        if (el) {
            el.disabled = false;
            el.value = 'release';
        }
    }

    function applyOtaDefaultChannel(channel) {
        const normalized = String(channel || '').trim().toLowerCase();
        if (!['release', 'preview', 'develop'].includes(normalized)) return;
        if (!otaDefaultChannel) otaDefaultChannel = normalized;
        if (otaChannelChanged) return;
        const el = document.getElementById('ota-channel');
        if (el) el.value = otaDefaultChannel;
    }

    function otaStateLabel(state) {
        const value = String(state || '').toLowerCase();
        const labels = {
            idle: 'Ready',
            checking: 'Checking',
            superseded: 'Check again',
            update_available: 'Update available',
            up_to_date: 'Up to date',
            downloading: 'Downloading',
            applying: 'Installing',
            reboot_scheduled: 'Restarting',
            error: 'Error'
        };
        return labels[value] || String(state || '—').replaceAll('_', ' ');
    }

    const OTA_ACTION_LABELS = Object.freeze({
        update: 'Update device', switch_channel: 'Switch channel', downgrade: 'Downgrade', reinstall: 'Reinstall'
    });

    function otaInstallOffer(ota, status) {
        const { state, channel, install_action: action, target_version: targetVersion } = status;
        if (!channel || channel !== ota.checkedChannel) return null;
        // Legacy devices only offer newer builds and accept a channel alone.
        if (action === undefined) return state === 'update_available' ? { channel, targetVersion } : null;
        if (typeof action !== 'string' || !Object.hasOwn(OTA_ACTION_LABELS, action)
                || typeof targetVersion !== 'string' || !targetVersion.trim()) return null;
        const currentVersion = status.current_version || currentOtaSession()?.snapshots.get('device')?.firmware;
        if (action === 'downgrade' && (typeof currentVersion !== 'string' || !currentVersion.trim())) return null;
        const available = action === 'update' || action === 'switch_channel';
        if (state !== (available ? 'update_available' : 'up_to_date')) return null;
        const last = ota.offer;
        // Repeated snapshots of the same offer must not erase a partially typed confirmation.
        if (last?.action === action && last.checkId === status.check_id && last.bootId === status.boot_id
                && last.channel === channel
                && last.currentVersion === currentVersion && last.targetVersion === targetVersion) return last;
        return { channel, targetVersion, currentVersion, action, checkId: status.check_id, bootId: status.boot_id };
    }

    let displayedOtaOffer = null;

    function syncOtaConfirmation(offer) {
        if (offer === displayedOtaOffer) return;
        displayedOtaOffer = offer;
        const warning = document.getElementById('ota-downgrade');
        const confirmation = document.getElementById('ota-confirm');
        if (!warning || !confirmation) return;
        document.getElementById('ota-downgrade-word').value = '';
        document.getElementById('ota-confirm-action').checked = false;
        warning.hidden = offer?.action !== 'downgrade';
        confirmation.hidden = !['reinstall', 'switch_channel'].includes(offer?.action);
        if (!warning.hidden) {
            document.getElementById('ota-downgrade-versions').textContent =
                'Downgrade from ' + offer.currentVersion + ' to ' + offer.targetVersion;
        } else if (!confirmation.hidden) {
            const action = offer.action === 'reinstall' ? 'Reinstall' : 'Switch to';
            document.getElementById('ota-confirm-label').textContent =
                action + ' ' + offer.targetVersion + ' from the ' + offer.channel + ' channel and restart this device.';
        }
    }

    function otaConfirmed(offer) {
        if (offer.action === 'downgrade') {
            return displayedOtaOffer === offer && document.getElementById('ota-downgrade-word')?.value === 'DOWNGRADE';
        }
        if (offer.action === 'switch_channel' || offer.action === 'reinstall') {
            return displayedOtaOffer === offer && document.getElementById('ota-confirm-action')?.checked === true;
        }
        return true;
    }

    function otaCanStart(ota) {
        return !!ota?.offer && !ota.start && !otaTracking && !ota.busy && !ota.check
            && ota.offer.channel === selectedOtaChannel();
    }

    function syncOtaUpdateButton() {
        const ota = currentOtaSession()?.ota;
        const installing = !!ota?.start || !!otaTracking || ota?.state === 'reboot_scheduled'
            || (ota?.busy && ota.state !== 'checking');
        const channel = document.getElementById('ota-channel');
        if (channel) channel.disabled = !!installing;
        const retry = $('.js-ota-retry');
        const canRetry = (ota?.state === 'error' || ota?.state === 'superseded') && !installing;
        if (retry) retry.hidden = !canRetry;
        const button = $('.js-ota-start');
        if (!button) return;
        button.hidden = canRetry;
        const offer = otaCanStart(ota) ? ota.offer : null;
        syncOtaConfirmation(offer);
        button.disabled = !offer || !otaConfirmed(offer);
        button.textContent = installing ? 'Update in progress…' : OTA_ACTION_LABELS[offer?.action || 'update'];
    }

    function syncFirmwareUpdateNotice() {
        const ota = currentOtaSession()?.ota;
        const target = ota?.offer?.targetVersion;
        const state = ota?.state || '';
        let status = 'idle';
        let copy = 'Checking for updates…';
        if (state === 'checking' || state === 'idle' || state === '') {
            status = 'idle';
            copy = 'Checking for updates…';
        } else if (state === 'superseded') {
            copy = 'Check again';
        } else if (ota?.busy || state === 'downloading' || state === 'applying') {
            status = 'busy';
            copy = 'Updating…';
        } else if (state === 'reboot_scheduled') {
            status = 'busy';
            copy = 'Reboot scheduled';
        } else if (state === 'error') {
            status = 'error';
            copy = ota.message || 'Unable to check for updates';
        } else if (ota?.offer?.action === 'switch_channel') {
            status = 'update';
            copy = 'Switch channel · ' + target;
        } else if (ota?.offer?.action === 'downgrade' || ota?.offer?.action === 'reinstall') {
            status = 'latest';
            copy = ota.offer.action === 'downgrade' ? 'Older version · ' + target : 'Latest';
        } else if (ota?.offer) {
            status = 'update';
            copy = target && target !== '—'
                ? 'Update available · ' + target
                : 'Update available';
        } else if (state === 'up_to_date') {
            status = 'latest';
            copy = 'Latest';
        }
        $$('.js-firmware-update-copy').forEach((el) => { el.textContent = copy; });
        $$('.js-firmware-update-notice').forEach((el) => {
            el.dataset.otaStatus = status;
            el.hidden = conn.mode === 'demo' || usbSetupActive() || otaSupported === false;
        });
    }

    function currentOtaSession() {
        if (conn.mode !== 'direct' || !directClient?.connected || directClient.compatible === false) return null;
        return directResourceSession(directClient);
    }

    function renderOtaStatus(ota, status) {
        const { state, target_version: target } = status;
        ota.state = state;
        ota.message = status.message || '';
        ota.busy = sysinfoBoolean(status.busy);
        ota.offer = otaInstallOffer(ota, status);
        const write = (id, value) => {
            const el = document.getElementById(id);
            if (el) el.textContent = value || '—';
        };
        write('cfg-ota-state', otaStateLabel(state));
        write('cfg-ota-target', target);
        write('cfg-ota-message', ota.message);
        write('cfg-ota-action', ota.offer && OTA_ACTION_LABELS[ota.offer.action || 'update']);
        syncOtaUpdateButton();
        syncFirmwareUpdateNotice();
        syncOtaModalDescription();
    }

    function applyOtaStatus(status) {
        const session = currentOtaSession();
        if (!session || !status?.state) return;
        const ota = session.ota ??= {};
        const { state, channel } = status;
        const terminal = ['update_available', 'up_to_date', 'error'].includes(state);
        const receivedAt = Date.now();
        const previous = ota.lastStatus;
        const pending = ota.check || ota.start || otaTracking;
        // A new check can finish with the same version and timestamp as the last one.
        const checkDelta = Number.isInteger(status.check_id) && Number.isInteger(previous?.check_id)
            ? (status.check_id - previous.check_id) | 0 : null;
        if (checkDelta < 0) return;
        if (checkDelta === 0 && pending && terminal && previous.state === state && previous.channel === channel) return;
        // Older firmware only has a wrapping 32-bit timestamp. After half a
        // cycle, let the next event establish a fresh baseline.
        if (previous && !checkDelta && (pending || ota.offer?.action)
                && receivedAt - ota.lastStatusAt < 2 ** 31) {
            // A delayed snapshot must not finish a newer operation.
            if (Number.isFinite(status.timestamp_ms) && Number.isFinite(previous.timestamp_ms)
                    && ((status.timestamp_ms - previous.timestamp_ms) | 0) < 0) return;
            // The previous result may be delivered again after it started a queued check.
            if (terminal && pending
                    && channel === previous.channel && state === previous.state
                    && status.timestamp_ms === previous.timestamp_ms
                    && (Number.isFinite(status.timestamp_ms) || channel !== ota.check?.channel)) return;
        }
        ota.lastStatus = status;
        ota.lastStatusAt = receivedAt;
        applyOtaDefaultChannel(status.default_channel || (!otaDefaultChannel ? channel : ''));
        const current = document.getElementById('cfg-ota-current');
        if (current && status.current_version) current.textContent = status.current_version;

        reconcileOtaInstallation(ota, status);
        const selected = selectedOtaChannel();
        const installation = ota.start || otaTracking;
        const otherChannel = channel && channel !== selected;
        // Native has one worker. A different channel can supersede a check
        // even when its first visible event is the result. Retry a lost local check.
        if ((state === 'checking' || terminal) && channel && ota.check && channel !== ota.check.channel) {
            if (ota.check.channel === ota.checkedChannel) ota.checkedChannel = '';
            ota.check = null;
        }
        if (state === 'checking' && channel && channel !== installation?.channel) ota.check ??= { channel };
        if (terminal) ota.check = null;
        // A second disconnect or another client's result must not acknowledge
        // this failure on the user's behalf.
        const failure = otaInstallationErrors.get(directClient);
        if (failure) {
            if (!status.current_version || !failure.current_version || status.current_version === failure.current_version) {
                renderOtaStatus(ota, failure);
                return;
            }
            otaInstallationErrors.delete(directClient);
        }
        if ((state === 'checking' || terminal) && otherChannel) {
            if (ota.offer?.action) {
                // Invalidate consent, but keep the completed channel. Automatically
                // checking it again would make two tabs trigger each other indefinitely.
                renderOtaStatus(ota, { state: 'superseded', message: 'Another client checked a different channel.' });
            } else if (!ota.state) {
                renderOtaStatus(ota, { state: 'checking', busy: true });
            } else syncOtaUpdateButton();
            if (terminal && !installation && ota.checkedChannel !== selected) runOtaCheck();
            return;
        }
        renderOtaStatus(ota, status);
        if (!ota.checkedChannel && !ota.busy && !installation
                && state !== 'reboot_scheduled') runOtaCheck();
    }

    function runOtaCheck() {
        const ota = currentOtaSession()?.ota;
        const channel = selectedOtaChannel();
        if (!ota || !channel || ota.start || otaTracking) return;
        const checking = { state: 'checking', busy: true };
        if (ota.check) {
            // Coalesce selections while the device is busy and check the last
            // selected channel once the current worker finishes.
            ota.checkedChannel = '';
            renderOtaStatus(ota, checking);
            return;
        }
        if (ota.busy && ota.state !== 'checking') return;
        const check = { channel };
        ota.check = check;
        ota.checkedChannel = channel;
        renderOtaStatus(ota, checking);
        monitorPublishCommand({ command: 'check_ota', channel }, {
            pendingMessage: '',
            statusFn: () => {}
        }).catch((error) => {
            if (ota.check !== check || currentOtaSession()?.ota !== ota) return;
            console.warn('OTA check failed:', error);
            applyOtaStatus({
                state: 'error', channel, busy: false, message: 'Unable to check for updates'
            });
        });
    }

    function startManualOtaCheck() {
        otaInstallationErrors.delete(directClient);
        runOtaCheck();
    }

    function otaOpen(returnFocus) {
        if (conn.mode === 'demo') return;
        const modal = $('.js-ota-modal');
        otaModalReturnFocus = returnFocus || document.activeElement;
        modal.hidden = false;
        syncOtaUpdateButton();
        syncOtaModalDescription();
        syncModalOpenState();
        modal.querySelector('.modal-card').focus();
    }

    function otaClose(restoreFocus = true) {
        const modal = $('.js-ota-modal');
        if (!modal || modal.hidden) return;
        modal.hidden = true;
        syncOtaConfirmation(null);
        syncModalOpenState();
        if (restoreFocus && otaModalReturnFocus && otaModalReturnFocus.isConnected) {
            otaModalReturnFocus.focus();
        }
        otaModalReturnFocus = null;
    }

    async function cfgOtaStart() {
        const ota = currentOtaSession()?.ota;
        if (!otaCanStart(ota) || !otaConfirmed(ota.offer)) return;
        const installation = { ...ota.offer, ota, client: directClient, startedAt: Date.now(), lastState: 'starting' };
        ota.start = installation;
        syncOtaUpdateButton();
        const description = $('.js-ota-modal') && $('.js-ota-modal').querySelector('.modal-description');
        const analyticsParams = {
            channel: installation.channel, transport: 'direct_http', input_mode: 'direct'
        };
        track('ota_update_attempt', { ...analyticsParams, result: 'attempt' });
        try {
            await monitorPublishCommand({
                command: 'start_ota', channel: installation.channel,
                ...(installation.action && {
                    expected_version: installation.targetVersion, install_action: installation.action
                })
            }, {
                pendingMessage: 'Starting firmware update…',
                statusFn: (message) => { if (description) description.textContent = message; }
            });
            if (currentOtaSession()?.ota !== ota) return;
            track('ota_update_attempt', { ...analyticsParams, result: 'accepted' });
            beginOtaTracking(installation);
            if (installation.outcome) {
                reconcileOtaInstallation(ota, installation.outcome);
                const failure = otaInstallationErrors.get(directClient);
                if (failure) renderOtaStatus(ota, failure);
            } else if (installation.lastState === 'starting') {
                ota.offer = null;
                ota.busy = true;
            }
            if (ota.busy) toast('Firmware update started.');
        } catch (error) {
            if (currentOtaSession()?.ota !== ota) return;
            console.warn('Firmware update failed to start:', error);
            syncOtaModalDescription();
            track('ota_update_attempt', {
                ...analyticsParams, result: 'failure', error_type: errorType(error)
            });
            toast('The firmware update could not start. Check the connection and try again.');
        }
        ota.start = null;
        syncOtaUpdateButton();
        syncFirmwareUpdateNotice();
    }

    function configureInit() {
        const presetName = document.getElementById('cfg-mqtt-preset').value;
        applyMqttPresetFieldLocks('configure', MQTT_PRESETS[presetName].configure);
        syncConfigureMqttCredentialMode();
        for (const id of ['cfg-mqtt-scheme', 'cfg-mqtt-host', 'cfg-mqtt-port', 'cfg-topic-prefix',
            'cfg-mqtt-user', 'cfg-mqtt-pass', 'cfg-mqtt-credentials-clear', 'cfg-mqtt-preset']) {
            document.getElementById(id).addEventListener('input', () => {
                mqttDraft.dirty = true;
                for (const submission of mqttDraft.pending) submission.edits.add(id);
            });
        }
        document.getElementById('cfg-mqtt-host').addEventListener('input', syncConfigureMqttCredentialMode);
        $('.js-wifi-save').addEventListener('click', cfgSaveWifi);
        $('.js-wifi-scan').addEventListener('click', cfgRefreshWifiAccessPoints);
        $('.js-wifi-clear').addEventListener('click', cfgClearWifi);
        $('.js-mqtt-save').addEventListener('click', cfgSaveMqtt);
        $('.js-mqtt-clear').addEventListener('click', cfgClearMqtt);
        document.getElementById('cfg-mqtt-credentials-clear').addEventListener('change', syncConfigureMqttCredentialMode);
        document.getElementById('cfg-mqtt-preset').addEventListener('change', (event) => {
            applyConfigureMqttPreset(event.currentTarget.value);
        });
        bindDeviceNameEditor('configure');
    }
