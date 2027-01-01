/*
 * ESPectre - Headless Web Serial firmware installer
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francescopace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

    const FLASH_SERIAL_BUNDLE = '/vendor/espectre-web-serial-0.7.1-3.1.1/headless.js?v=9';
    const FLASH_ANSI_BUNDLE = '/vendor/ansi_up-6.0.6/ansi_up.js';
    const FLASH_SERIAL_BAUD = 115200;
    const FLASH_IMPROV_PROBE_TIMEOUT_MS = 1500;
    const FLASH_IMPROV_BOOT_TIMEOUT_MS = 10000;
    const FLASH_ESPRESSIF_USB_VENDOR_ID = 0x303a;
    const FLASH_FIRMWARE_PROBE_TIMEOUT_MS = 10000;
    const FLASH_METADATA_READ_TIMEOUT_MS = 10000;
    // Larger blocks of erased flash (0xFF) can lose bytes over native USB in Chrome
    // on macOS, which stops the read.
    const FLASH_METADATA_BLOCK_SIZE = 128;
    const FLASH_SERIAL_BUFFER_SIZE = 64 * 1024;
    const FLASH_CLOSE_TIMEOUT_MS = 3000;
    const FLASH_DISCONNECT_EVENT_MS = 250;
    const FLASH_READ_RETRY_MS = 20;
    // A later disconnection does not come from the restart.
    const FLASH_RESTART_DROP_WINDOW_MS = 3000;
    const FLASH_CATALOG_TIMEOUT_MS = 10000;
    const FLASH_SERIAL_SETTLE_MS = 250;
    const FLASH_SERIAL_REOPEN_DELAY_MS = 500;
    // ESPHome can take 90 seconds to switch networks. Allow time for the USB reply.
    const FLASH_PROVISION_TIMEOUT_MS = 120000;
    const FLASH_CONSOLE_LIMIT = 512 * 1024;
    const FLASH_PARTITION_TABLE_LENGTH = 0xC00;
    const FLASH_APP_DESCRIPTOR_LENGTH = 0x100;
    const FLASH_APP_DESCRIPTOR_MAGIC = 0xABCD5432;
    const FLASH_FRONTEND_ORDER = ['native', 'esphome', 'matter'];
    const FLASH_CHANNELS = Object.freeze([
        Object.freeze({ value: 'release', label: 'Release', description: 'Latest published version' }),
        Object.freeze({ value: 'preview', label: 'Preview', description: 'Rolling build from ', branch: 'main' }),
        Object.freeze({ value: 'develop', label: 'Develop', description: 'Rolling build from ', branch: 'develop' })
    ]);
    const FLASH_FRONTEND_DESCRIPTIONS = Object.freeze({
        native: 'Built-in web tools and Direct HTTP.',
        esphome: 'ESPHome and Home Assistant integration.',
        matter: 'Matter smart home integration.'
    });
    const FLASH_FIRMWARE_NAMES = Object.freeze({
        native: 'ESPectre Native',
        esphome: 'ESPectre ESPHome',
        matter: 'ESPectre Matter'
    });
    const FLASH_CHIP_ORDER = ['esp32', 'esp32s2', 'esp32s3', 'esp32c3', 'esp32c5', 'esp32c6'];
    const FLASH_CRITICAL_STATES = new Set(['erase', 'write']);
    const FLASH_TRANSITION_STATES = new Set(['selecting', 'detecting', 'restart']);
    const FLASH_FLOW_MODAL_STEPS = new Set(['onboarding', 'error']);
    // Stands in for the port of a closed bootloader session.
    const FLASH_CLOSED_PORT = Object.freeze({ readable: null, writable: null });
    // The browser replaces the stream after these errors, so reading can continue.
    const FLASH_RECOVERABLE_READ_ERRORS = new Set(['BufferOverrunError', 'FramingError', 'BreakError', 'ParityError']);
    const FLASH_LOST_OUTPUT_NOTE = '\n[some serial output was lost]\n';
    // Chrome reports all of these as NetworkError. It does not say why a port did not open.
    const FLASH_PORT_ERRORS = Object.freeze({
        UsbPortOpenError: 'The USB port could not be opened. Close other programs and browser tabs that use it, then try again. If that does not help, unplug the USB cable and plug it back in.',
        UsbPortLostError: 'The USB device was disconnected. Check the USB cable, reconnect the board, then try again.',
        UsbResetLostError: 'The USB port closed when the installer restarted the board. Put the board in boot mode, then try again and choose its port.'
    });
    const FLASH_RESET_NOTE = 'Firmware installed. Press RESET to start it, or unplug the USB cable and plug it back in.';

    const flash = {
        manifests: {}, catalogReports: new Set(), refreshRequest: 0, loadedChannel: '',
        channelVersionFailures: new Set(), channelVersionsPromise: null,
        targetVersion: '', supportedChipLabels: [], selectedArtifact: null,
        selectedUpdateArtifact: null, frontends: {},
        detectedChip: '', usbDialog: null, usbPortInfo: null,
        port: null, transport: null, loader: null, improv: null,
        improvAnswered: false, installNote: '', installChip: '', startingOperation: null, reader: null, mode: null, state: 'loading', step: 'select',
        currentInfo: null, detectedFrontend: '', installChoice: 'change', nextUrl: '',
        sameFirmware: false, requiresErase: true,
        resultReported: false, dependency: null, initialized: false,
        installMenus: {},
        eraseDialogResolve: null, eraseDialogReturnFocus: null,
        flowDialogReturnFocus: null,
        consoleOpen: false, consoleText: '', consoleAnsiText: '', consoleRedacting: false,
        ansiDependency: null, ansiConstructor: null, ansiRenderer: null,
        attempt: null, usbAttempt: null, wifiAttempt: null, flow: 'flash', operation: 0,
        opening: null, closePromise: null, lastSerialCloseAt: 0,
        boardRestart: null, matterRead: null,
        activityTimer: null
    };
    const flashRestartedTransports = new WeakSet();

    function flashDelay(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }

    async function flashWithTimeout(promise, timeoutMs, createError) {
        let timer;
        try {
            return await Promise.race([
                promise,
                new Promise((_resolve, reject) => {
                    timer = setTimeout(() => reject(createError()), timeoutMs);
                })
            ]);
        } finally {
            clearTimeout(timer);
        }
    }

    function flashWaitForClose(promise) {
        return flashWithTimeout(promise, FLASH_CLOSE_TIMEOUT_MS, () =>
            new Error('USB cleanup is still pending. Unplug the board, reconnect it, and try again.'));
    }

    async function flashWaitForSerialReopen() {
        const remaining = FLASH_SERIAL_REOPEN_DELAY_MS - (Date.now() - flash.lastSerialCloseAt);
        if (remaining > 0) await flashDelay(remaining);
    }

    // Every new user action and every disconnection starts another operation.
    // An earlier one must then stop, and leave the port and the page alone.
    function flashCheckOperation(operation) {
        if (operation !== flash.operation) {
            throw new DOMException('Another USB operation has started.', 'AbortError');
        }
    }

    function flashPortError(name, cause) {
        return Object.assign(new Error(FLASH_PORT_ERRORS[name], { cause }), { name });
    }

    // Record a pending open, so closing the session can wait for it.
    async function flashOpenSession(operation, open) {
        flashCheckOperation(operation);
        const port = flash.port;
        const opening = open();
        flash.opening = opening;
        try {
            await opening;
        } catch (error) {
            if (error?.name !== 'NetworkError') throw error;
            throw flashPortError(port?.connected === false ? 'UsbPortLostError' : 'UsbPortOpenError', error);
        } finally {
            if (flash.opening === opening) flash.opening = null;
        }
        flashCheckOperation(operation);
    }

    function flashUsbId(info) {
        if (!info || (!info.usbVendorId && !info.usbProductId)) return '';
        const hex = (value) => Number(value || 0).toString(16).toUpperCase().padStart(4, '0');
        return hex(info.usbVendorId) + ':' + hex(info.usbProductId);
    }

    function flashUsbIdentity() {
        const chip = String(flash.detectedChip || '').toUpperCase();
        const portId = flashUsbId(flash.usbPortInfo);
        return {
            deviceName: chip || portId || 'USB device',
            chip,
            deviceId: portId,
            firmwareVersion: flash.targetVersion
        };
    }

    function flashActivateUsb(port, updateUi = true) {
        flash.port = port;
        flash.usbDialog = { port };
        try {
            flash.usbPortInfo = port.getInfo();
        } catch (_error) {
            flash.usbPortInfo = null;
        }
        if (!updateUi) return;
        dropdownOpen = false;
        renderConnection();
        syncFirmwareUpdateNotice();
        flashSyncUsbActions();
        const connect = $('.js-flash-connect-label');
        if (connect) connect.textContent = 'Continue with selected device';
    }

    function flashReleaseUsb() {
        flash.usbDialog = null;
        flash.usbPortInfo = null;
        flash.detectedChip = '';
        dropdownOpen = false;
        renderConnection();
        syncFirmwareUpdateNotice();
        flashSyncUsbActions();
        const connect = $('.js-flash-connect-label');
        if (connect) connect.textContent = 'Connect USB device';
    }

    function flashParams() {
        return {
            frontend: document.getElementById('flash-frontend')?.value || '',
            channel: document.getElementById('flash-channel')?.value || '',
            chip: flash.detectedChip
        };
    }

    function flashReportResult(result, error) {
        if (flash.resultReported || !flash.attempt) return;
        flash.resultReported = true;
        track('firmware_install_result', {
            ...flash.attempt.params, result, stage: flash.attempt.stage,
            duration_ms: Math.max(0, Date.now() - flash.attempt.startedAt),
            ...(error ? { error_type: errorType(error) } : {})
        });
    }

    function flashReportUsbResult(result, error) {
        const attempt = flash.usbAttempt;
        if (!attempt) return;
        flash.usbAttempt = null;
        const { frontend, channel } = flashParams();
        track('firmware_usb_result', {
            frontend, channel, flow: attempt.flow, result, stage: attempt.stage,
            ...(['identified', 'unsupported'].includes(result) ? { chip: flash.detectedChip } : {}),
            duration_ms: Math.max(0, Date.now() - attempt.startedAt),
            ...(error ? { error_type: errorType(error) } : {})
        });
    }

    function flashBeginWifiTracking(stage) {
        flash.wifiAttempt = {
            startedAt: Date.now(), stage,
            // The selector holds the firmware to install, not what this device runs.
            params: { frontend: flash.detectedFrontend || (flash.flow === 'wifi' ? 'unknown' : flashParams().frontend),
                chip: flash.detectedChip, flow: flash.flow }
        };
    }

    function flashReportWifiResult(result, error) {
        const attempt = flash.wifiAttempt;
        if (!attempt) return;
        flash.wifiAttempt = null;
        track('wifi_provision_result', {
            ...attempt.params, result, stage: attempt.stage,
            duration_ms: Math.max(0, Date.now() - attempt.startedAt),
            ...(error ? { error_type: errorType(error) } : {})
        });
    }

    function flashBeginInstallAttempt(erase, loader, onStart) {
        const attempt = { erase, loader, startedAt: Date.now(), stage: 'prepare' };
        flash.attempt = attempt;
        onStart(attempt);
        return attempt;
    }

    function flashShouldReportInstallResult(flow = flash.flow, attempt = flash.attempt) {
        return flow === 'flash' && Boolean(attempt);
    }

    function flashStageVisible(stageStep, activeStep, reviewing) {
        return stageStep === activeStep
            || (reviewing && stageStep === 'review' && activeStep !== 'select');
    }

    function flashSetStep(step) {
        flash.step = step;
        const reviewing = Boolean(flash.detectedChip && flash.port);
        $$('.js-flash-stage').forEach((stage) => {
            stage.hidden = !flashStageVisible(stage.dataset.flashStep, step, reviewing);
        });
        const modal = $('.js-flash-flow-modal');
        const showModal = FLASH_FLOW_MODAL_STEPS.has(step);
        if (showModal && modal.hidden) flash.flowDialogReturnFocus = document.activeElement;
        modal.hidden = !showModal;
        syncModalOpenState();
        if (showModal) {
            modal.querySelector('[data-flash-step="' + step + '"]')?.focus();
        }
        flashSyncUsbActions();
    }

    function flashSetFlow(flow) {
        flash.flow = flow;
    }

    function flashSetState(state, message = '') {
        flash.state = state;
        flashSyncActivity(state, message);
        if (message) toast(message);
    }

    function flashSyncActivity(state, message = '') {
        const active = FLASH_TRANSITION_STATES.has(state);
        if (!active) {
            clearInterval(flash.activityTimer);
            flash.activityTimer = null;
        }
        const connect = $('.js-flash-connect');
        const idleLabel = $('.js-flash-connect-label');
        const spinner = $('.js-flash-activity-spinner');
        const label = $('.js-flash-activity-label');
        const elapsed = $('.js-flash-activity-elapsed');
        if (!connect || !idleLabel || !spinner || !label || !elapsed) return;
        connect.setAttribute('aria-busy', String(active));
        idleLabel.hidden = active;
        spinner.hidden = !active;
        label.hidden = !active;
        elapsed.hidden = !active;
        if (!active) return;
        label.textContent = message || {
            selecting: 'Waiting for USB device selection…',
            detecting: 'Identifying the connected device…',
            restart: 'Restarting the device…'
        }[state];
        if (flash.activityTimer !== null) return;
        const startedAt = Date.now();
        const updateElapsed = () => {
            elapsed.textContent = '(' + Math.floor((Date.now() - startedAt) / 1000) + ' s)';
        };
        updateElapsed();
        flash.activityTimer = setInterval(updateElapsed, 1000);
    }

    function flashNotifyTransition(state, message) {
        flashSetState(state, message);
        flashSyncControls();
    }

    function flashReportUsbStep(message) {
        if (!FLASH_TRANSITION_STATES.has(flash.state)) return;
        flashSyncActivity(flash.state, message);
    }

    function flashTrackUsbMethod(target, method, message, nextMessage = '') {
        const original = target[method];
        if (typeof original !== 'function') return;
        const operation = flash.operation;
        target[method] = async function (...args) {
            if (operation === flash.operation) {
                flashReportUsbStep(typeof message === 'function' ? message() : message);
            }
            const result = await original.apply(this, args);
            if (nextMessage && operation === flash.operation) flashReportUsbStep(nextMessage);
            return result;
        };
    }

    function flashSetProgress(value, label) {
        const progress = $('.js-flash-progress');
        const bounded = Math.max(0, Math.min(100, Math.round(value)));
        progress.value = bounded;
        progress.textContent = bounded + '%';
        $('.js-flash-progress-label').textContent = label;
    }

    function flashShowProgress(visible) {
        const panel = $('.js-flash-progress-card');
        if (panel) panel.hidden = !visible;
    }

    function flashManifestFrontends(manifest) {
        const frontends = manifest && manifest.frontends;
        if (!frontends || typeof frontends !== 'object' || Array.isArray(frontends)) {
            const error = new Error('Firmware catalog format is invalid for browser flashing.');
            error.name = 'FirmwareCatalogFormatError';
            throw error;
        }
        return frontends;
    }

    function flashPreferredOrder(order, a, b) {
        const left = order.indexOf(a);
        const right = order.indexOf(b);
        if (left === -1 && right === -1) return 0;
        if (left === -1) return 1;
        if (right === -1) return -1;
        return left - right;
    }

    const flashNetworkErrors = new WeakSet();

    async function flashFetchManifest(channel) {
        let response;
        try {
            response = await fetch(
                '/artifacts/firmware/' + channel + '/firmware-manifest-' + channel + '.json',
                { cache: 'no-store' }
            );
            if (response.ok) return await response.json();
        } catch (error) {
            // A syntax error means that the server answered with an invalid catalog.
            if (error?.name !== 'SyntaxError') flashNetworkErrors.add(error);
            throw error;
        }
        const error = new Error('Unable to load the ' + channel + ' firmware catalog.');
        error.status = response.status;
        throw error;
    }

    async function flashLoadManifest(channel) {
        if (!flash.manifests[channel]) {
            const manifest = await flashFetchManifest(channel);
            // A concurrent request may have stored a newer catalog.
            flash.manifests[channel] ??= manifest;
        }
        return flash.manifests[channel];
    }

    function flashReportCatalogFailure(channel, error) {
        const key = channel + ':failure';
        if (flash.catalogReports.has(key)) return;
        if (track('firmware_catalog', {
            channel, result: 'failure', error_type: errorType(error)
        })) flash.catalogReports.add(key);
    }

    function flashCreateChannelMenu(mountSelector, initialLabel, onSelect) {
        const mount = $(mountSelector);
        const root = document.createElement('details');
        root.className = 'sdk-download flash-install-menu';
        const toggle = document.createElement('summary');
        toggle.className = 'btn-primary btn-sm';
        toggle.setAttribute('aria-disabled', 'true');
        const label = document.createElement('span');
        label.textContent = initialLabel;
        toggle.appendChild(label);
        toggle.addEventListener('click', (event) => {
            if (toggle.getAttribute('aria-disabled') === 'true') event.preventDefault();
        });
        const menu = document.createElement('nav');
        menu.className = 'sdk-download-menu flash-install-channel-menu';
        menu.setAttribute('aria-label', 'Firmware installation channel');
        const buttons = FLASH_CHANNELS.map((channel) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'js-flash-start';
            button.dataset.flashChannel = channel.value;
            button.disabled = true;
            const title = document.createElement('strong');
            title.textContent = channel.label;
            const description = document.createElement('span');
            description.textContent = channel.description;
            if (channel.branch) {
                const branch = document.createElement('code');
                branch.textContent = channel.branch;
                description.appendChild(branch);
            }
            const version = document.createElement('code');
            version.className = 'sdk-download-version';
            version.textContent = 'Loading version…';
            button.append(title, description, version);
            button.addEventListener('click', () => { void onSelect(channel.value); });
            menu.appendChild(button);
            return button;
        });
        root.append(toggle, menu);
        mount.replaceChildren(root);
        return { root, toggle, label, buttons };
    }

    function flashRenderChannelVersions() {
        Object.values(flash.installMenus).flatMap((menu) => menu.buttons).forEach((button) => {
            const channel = button.dataset.flashChannel;
            const manifest = flash.manifests[channel];
            const version = manifest?.version || '';
            const detail = button.querySelector('.sdk-download-version');
            if (!detail) return;
            detail.textContent = version
                ? 'Version ' + version
                : flash.channelVersionFailures.has(channel)
                    ? 'Version unavailable'
                    : 'Loading version…';
        });
    }

    function flashChannelAvailable(channel) {
        return Boolean(flash.manifests[channel]) && !flash.channelVersionFailures.has(channel);
    }

    async function flashPopulateChannelVersions() {
        flashRenderChannelVersions();
        if (flash.channelVersionsPromise) return flash.channelVersionsPromise;
        flash.channelVersionsPromise = Promise.all(FLASH_CHANNELS.map(async ({ value: channel }) => {
            try {
                await flashLoadManifest(channel);
                flash.channelVersionFailures.delete(channel);
            } catch (_error) {
                if (!flash.manifests[channel]) flash.channelVersionFailures.add(channel);
            } finally {
                flashRenderChannelVersions();
                if (flash.initialized) flashSyncInstallActions();
            }
        }));
        return flash.channelVersionsPromise;
    }

    function flashReleaseChannelLabel(manifest) {
        const version = String(manifest?.release_tag || manifest?.version || '').replace(/^v/, '');
        return /(?:^|[-.])rc(?:[.-]?\d+)(?:$|[-.])/i.test(version)
            ? 'Release candidate'
            : 'Stable — recommended';
    }

    function flashFrontendDescription(frontend, supported) {
        if (!supported) return 'Not available for this board.';
        return FLASH_FRONTEND_DESCRIPTIONS[frontend] || 'Alternative ESPectre firmware.';
    }

    function flashApplyFrontendSelection() {
        const frontendKey = document.getElementById('flash-frontend').value;
        const frontend = flash.frontends[frontendKey] || {};
        const frontendArtifacts = frontend.artifacts || [];
        const artifacts = frontendArtifacts
            .filter((artifact) => artifact.build_type === 'factory'
                && artifact.chip_family && artifact.url)
            .sort((a, b) => flashPreferredOrder(FLASH_CHIP_ORDER, a.chip, b.chip));
        flash.availableArtifacts = artifacts;
        flash.supportedChipLabels = artifacts.map((artifact) => artifact.chip_label);
        flash.selectedArtifact = flash.detectedChip
            ? flashSelectArtifact(artifacts, flash.detectedChip)
            : null;
        flash.selectedUpdateArtifact = flash.detectedChip
            ? frontendArtifacts.find((item) => item.build_type === 'ota'
                && flashNormalizeChip(item.chip_family) === flash.detectedChip && item.url) || null
            : null;
        flash.sameFirmware = flashFirmwareMatches(frontendKey, flash.currentInfo);
        flash.requiresErase = !flashFrontendMatches(frontendKey, flash.currentInfo);
        return artifacts;
    }

    async function flashRefresh({ reviewing = false } = {}) {
        const frontendSelect = document.getElementById('flash-frontend');
        const channelSelect = document.getElementById('flash-channel');
        if (!frontendSelect || !channelSelect) return false;
        const requestId = ++flash.refreshRequest;
        const selectedChannel = channelSelect.value;
        flash.targetVersion = '';
        flash.selectedArtifact = null;
        if (!reviewing) flashSetState('loading');
        try {
            const manifest = await flashLoadManifest(selectedChannel);
            if (requestId !== flash.refreshRequest) return false;
            if (selectedChannel === 'release') {
                const option = channelSelect.querySelector('option[value="release"]');
                if (option) option.textContent = flashReleaseChannelLabel(manifest);
            }
            const frontendsMap = flashManifestFrontends(manifest);
            flash.frontends = frontendsMap;
            flash.loadedChannel = selectedChannel;
            flash.channelVersionFailures.delete(selectedChannel);
            flashRenderChannelVersions();
            const frontends = Object.entries(frontendsMap)
                .sort(([a], [b]) => flashPreferredOrder(FLASH_FRONTEND_ORDER, a, b));
            const previous = frontendSelect.value;
            frontendSelect.replaceChildren();
            for (const [key, value] of frontends) {
                const option = document.createElement('option');
                option.value = key;
                option.textContent = value.label || key;
                frontendSelect.appendChild(option);
            }
            if (frontends.some(([key]) => key === previous)) frontendSelect.value = previous;
            flash.targetVersion = manifest.version || '';
            const artifacts = flashApplyFrontendSelection();
            const key = selectedChannel + ':success:' + flash.targetVersion;
            if (!flash.catalogReports.has(key)) {
                if (track('firmware_catalog', {
                    channel: selectedChannel,
                    result: 'success',
                    firmware_version: flash.targetVersion,
                    frontend_count: frontends.length,
                    artifact_count: frontends.reduce(
                        (total, [, item]) => total + (item.artifacts || []).length, 0
                    )
                })) flash.catalogReports.add(key);
            }
            if (!artifacts.length) {
                flashSetState('error', 'No firmware matches these options.');
            } else if (!browserSupport.flash) {
                flashSetState('error', flashUnsupportedMessage());
            } else if (!reviewing) {
                flashSetState('ready');
            }
            flashSyncControls();
            return true;
        } catch (error) {
            if (requestId !== flash.refreshRequest) return false;
            console.warn('Firmware catalog could not be loaded:', error);
            flash.channelVersionFailures.add(selectedChannel);
            flashRenderChannelVersions();
            flashSetState('error', flashNetworkErrors.has(error)
                ? 'Check your connection, then try again.'
                : 'The firmware catalog is not available right now. Try again later.');
            flashReportCatalogFailure(selectedChannel, error);
            flashSyncControls();
            return false;
        }
    }

    function flashCreateAnsiRenderer() {
        if (!flash.ansiConstructor) return null;
        const renderer = new flash.ansiConstructor();
        renderer.escape_html = true;
        renderer.url_allowlist = {};
        return renderer;
    }

    async function flashLoadAnsi() {
        if (!flash.ansiDependency) flash.ansiDependency = import(FLASH_ANSI_BUNDLE);
        try {
            const dependency = await flash.ansiDependency;
            if (typeof dependency.AnsiUp !== 'function') {
                throw new TypeError('The ANSI renderer module is invalid.');
            }
            flash.ansiConstructor = dependency.AnsiUp;
            if (!flash.ansiRenderer) flash.ansiRenderer = flashCreateAnsiRenderer();
        } catch (error) {
            flash.ansiDependency = null;
            throw error;
        }
    }

    async function flashLoadHeadless() {
        if (!flash.dependency) flash.dependency = import(FLASH_SERIAL_BUNDLE);
        try {
            const [dependency] = await Promise.all([flash.dependency, flashLoadAnsi()]);
            return dependency;
        } catch (error) {
            flash.dependency = null;
            const failure = new Error(
                'The Web Serial installer is unavailable. Stage the browser dependencies, then reload.',
                { cause: error }
            );
            failure.name = 'WebSerialBundleError';
            track('tool_load_error', {
                tool_name: 'flash', stage: 'dependency', error_type: failure.name
            });
            throw failure;
        }
    }

    async function flashCloseReader(reader) {
        if (!reader) return;
        flashReportUsbStep('Releasing the USB reader…');
        await reader.cancel().catch(() => {});
        try { reader.releaseLock(); } catch (_error) { /* already released */ }
    }

    async function flashCloseMode({ keepPort = true } = {}) {
        const port = flash.port;
        if (flash.closePromise) {
            flashReportUsbStep('Waiting for the USB session to close…');
            await flash.closePromise;
            if (!keepPort && port && flash.port === port) {
                flash.port = null;
                flashReleaseUsb();
            }
            return;
        }

        const closingConsole = flash.mode === 'console';
        if (closingConsole) flash.consoleOpen = false;
        const improv = flash.improv;
        const transport = flash.transport;
        const loader = flash.loader;
        const opening = flash.opening;
        const reader = flash.reader;
        const hadOpenSession = Boolean(improv || transport || opening
            || port?.readable || port?.writable || reader);
        if (hadOpenSession) flashReportUsbStep('Closing the USB session…');
        flash.reader = null;
        flash.improv = null;
        flash.transport = null;
        flash.loader = null;
        flash.mode = null;

        const closing = (async () => {
            if (opening) await opening.catch(() => {});
            await flashCloseReader(reader);
            if (improv) await improv.close().catch(() => {});
            if (transport) {
                // A board left in the ROM bootloader stays offline until it is reset.
                if (loader && !flashRestartedTransports.has(transport)) {
                    await flashHardResetLoader(loader, transport).catch(() => {});
                }
                await transport.disconnect().catch(() => {});
                // The loader can still be running. Keep it away from the next session.
                transport.device = FLASH_CLOSED_PORT;
            } else if (port && (port.readable || port.writable)) {
                await port.close().catch(() => {});
            }
            if (hadOpenSession) flash.lastSerialCloseAt = Date.now();
            if (closingConsole && !flash.consoleOpen) flashSyncConsoleControls(false);
        })();
        flash.closePromise = closing;
        try {
            await closing;
        } finally {
            if (flash.closePromise === closing) flash.closePromise = null;
        }
        if (!keepPort && flash.port === port) {
            flash.port = null;
            flashReleaseUsb();
        }
    }

    async function flashOpenPort(mode) {
        const operation = flash.operation;
        await flashCloseMode({ keepPort: true });
        flashReportUsbStep('Waiting for the USB port to reopen…');
        await flashWaitForSerialReopen();
        flashCheckOperation(operation);
        const port = flash.port;
        if (!port) throw flashPortError('UsbPortLostError');
        flashReportUsbStep('Opening the USB port…');
        await flashOpenSession(operation, () =>
            port.open({ baudRate: FLASH_SERIAL_BAUD, bufferSize: FLASH_SERIAL_BUFFER_SIZE }));
        flash.mode = mode;
        flashReportUsbStep('Waiting for the USB port to become ready…');
        await flashDelay(FLASH_SERIAL_SETTLE_MS);
        flashCheckOperation(operation);
    }

    function flashImprovLogger() {
        return {
            log: () => {},
            debug: () => {},
            error: () => {}
        };
    }

    async function flashProbeImprov(api, timeout = FLASH_IMPROV_PROBE_TIMEOUT_MS) {
        const operation = flash.operation;
        await flashOpenPort('probe');
        const improv = new api.ImprovSerial(flash.port, flashImprovLogger());
        flash.improv = improv;
        flashTrackUsbMethod(improv, 'requestCurrentState', 'Waiting for the device to answer Improv…');
        flashTrackUsbMethod(improv, 'requestInfo', 'Reading firmware information through Improv…');
        try {
            flashReportUsbStep('Starting Improv detection…');
            await improv.initialize(timeout);
            flashCheckOperation(operation);
            flash.currentInfo = improv.info || null;
            flash.nextUrl = improv.nextUrl || '';
            flash.mode = 'improv';
            flashShowInstallNote('');
            return improv;
        } catch (_error) {
            if (operation === flash.operation) {
                // Tell a silent device apart from one that failed after answering.
                flash.improvAnswered = improv.state !== undefined || Boolean(improv.error);
                flash.currentInfo = null;
                flash.nextUrl = '';
            }
            // A later operation may already have replaced this session.
            if (flash.improv === improv) await flashCloseMode({ keepPort: true });
            return null;
        }
    }

    // Stay on the page until the installed firmware answers, unlike a toast.
    function flashShowInstallNote(message) {
        const note = $('.js-flash-install-note');
        if (message !== flash.installNote) flash.installChip = message ? flash.detectedChip : '';
        flash.installNote = message;
        note.textContent = message;
        note.hidden = !message;
    }

    function flashInstallReason(frontend, answered = false) {
        return frontend === 'matter'
            ? 'Firmware installed. The Matter setup codes were not received. Press RESET, then select Matter QR code.'
            : 'Firmware installed. Wi-Fi is not set up yet. ' + flashImprovFailure(answered).message;
    }

    function flashImprovFailure(answered = flash.improvAnswered) {
        // Except on the classic ESP32, the firmware console is the native USB
        // port. A USB-to-serial adapter still flashes and identifies the board.
        const vendorId = flash.usbPortInfo?.usbVendorId;
        const adapter = vendorId && vendorId !== FLASH_ESPRESSIF_USB_VENDOR_ID
            && flash.detectedChip && flash.detectedChip !== 'ESP32';
        const [name, message] = answered
            ? ['ImprovIncompleteError', 'The device started Wi-Fi setup but did not complete it. Reset the board, then try again.']
            : adapter
                ? ['ImprovWrongPortError', 'This connection uses a USB-to-serial adapter, but the firmware normally accepts Wi-Fi settings only through the chip’s native USB port. Connect the board through its other USB port, then try again.']
                : ['ImprovUnavailableError', 'The device did not answer over USB. Press RESET, close other programs that use this port, then try again. Wi-Fi setup over USB requires the Native or ESPHome firmware.'];
        return Object.assign(new Error(message), { name });
    }

    function flashFirmwareMatches(frontend, info, targetVersion = flash.targetVersion) {
        if (!info) return false;
        const actual = String(info.version || '').replace(/^v/, '');
        const target = String(targetVersion || '').replace(/^v/, '');
        return flashFrontendMatches(frontend, info) && actual !== '' && actual === target;
    }

    // USB also works without a running OTA service. Only compare recognized ESPectre builds.
    function flashBuildVersion(value) {
        const match = /^v?(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?:-(.+))?$/.exec(value);
        if (!match) return null;
        const core = match.slice(1, 4).map(Number);
        const suffix = match[4];
        if (!suffix) return { order: [...core, 2], number: 0 };
        const snapshot = /^(dev|preview)\.([1-9]\d{0,4})(?:\+g[0-9a-f]{7})?$/.exec(suffix);
        if (snapshot) return { order: [...core, 0], channel: snapshot[1], number: Number(snapshot[2]) };
        const rc = /^rc[.-]?([1-9]\d*)$/.exec(suffix);
        if (rc) return { order: [...core, 1], number: Number(rc[1]) };
        const legacy = /^(\d+)-g[0-9a-f]{7,40}$/.exec(suffix);
        return legacy ? { order: [...core, 2], number: Number(legacy[1]) } : null;
    }

    function flashIsDowngrade(current, target) {
        const from = flashBuildVersion(current);
        const to = flashBuildVersion(target);
        if (!from || !to) return false;
        const difference = from.order.findIndex((value, i) => value !== to.order[i]);
        if (difference !== -1) return from.order[difference] > to.order[difference];
        // Develop and Preview runs are comparable only within the same channel.
        return from.channel === to.channel && from.number > to.number;
    }

    function flashFrontendMatches(frontend, info) {
        if (!info) return false;
        if (flashIsMicroFirmware(info)) return false;
        const firmware = String(info.firmware || '').toLowerCase();
        const isEspHome = firmware.includes('esphome')
            || firmware === 'francescopace.espectre';
        if (frontend === 'esphome') return isEspHome;
        if (frontend === 'native') {
            return firmware.includes('native')
                || (firmware.includes('espectre')
                    && !isEspHome && !firmware.includes('matter'));
        }
        return firmware.includes(frontend);
    }

    function flashCurrentFrontend(info) {
        return FLASH_FRONTEND_ORDER.find((frontend) => flashFrontendMatches(frontend, info)) || '';
    }

    function flashIsMicroFirmware(info) {
        return ['Micro-ESPectre', 'MicroPython'].includes(info?.firmware);
    }

    function flashInstalledInfo(frontend, version, chipFamily, label, reportedInfo = null) {
        const firmware = FLASH_FIRMWARE_NAMES[frontend]
            || (/^espectre\b/i.test(label || '') ? label : 'ESPectre ' + (label || frontend));
        if (flashCurrentFrontend(reportedInfo) === frontend) {
            return {
                ...reportedInfo,
                firmware,
                version: reportedInfo.version || version,
                chipFamily: reportedInfo.chipFamily || chipFamily
            };
        }
        return { firmware, version, chipFamily };
    }

    function flashRecordInstalledFirmware(frontend, reportedInfo = null) {
        const label = flash.frontends[frontend]?.label || frontend;
        flash.currentInfo = flashInstalledInfo(
            frontend, flash.targetVersion, flash.detectedChip, label, reportedInfo
        );
        flash.detectedFrontend = frontend;
        flash.installChoice = 'update';
        const frontendSelect = document.getElementById('flash-frontend');
        if ([...frontendSelect.options].some((option) => option.value === frontend)) {
            frontendSelect.value = frontend;
        }
        flashSyncInstallChoice();
    }

    function flashFrontendSupportsChip(frontend, chip) {
        const artifacts = (flash.frontends[frontend]?.artifacts || []).filter(
            (artifact) => artifact.build_type === 'factory' && artifact.chip_family && artifact.url
        );
        return Boolean(flashSelectArtifact(artifacts, chip));
    }

    function flashAnyFrontendSupportsChip(chip) {
        return Object.keys(flash.frontends).some(
            (frontend) => flashFrontendSupportsChip(frontend, chip)
        );
    }

    function flashAlternativeFrontend() {
        return [...document.getElementById('flash-frontend').options]
            .map((option) => option.value)
            .find((frontend) => frontend !== flash.detectedFrontend
                && flashFrontendSupportsChip(frontend, flash.detectedChip)) || '';
    }

    function flashRenderFrontendSwitch() {
        const select = document.getElementById('flash-frontend');
        const switcher = $('.js-flash-frontend-switch');
        if (!select || !switcher) return;
        switcher.replaceChildren();
        const alternatives = [...select.options]
            .filter((option) => option.value !== flash.detectedFrontend);
        alternatives.forEach((option) => {
            const button = document.createElement('button');
            const supported = flashFrontendSupportsChip(option.value, flash.detectedChip);
            const selected = flash.installChoice === 'change' && select.value === option.value;
            button.type = 'button';
            button.className = 'flash-frontend-choice';
            button.dataset.frontend = option.value;
            button.setAttribute('aria-pressed', String(selected));
            button.disabled = !supported || flashIsBusy();
            const label = document.createElement('strong');
            label.textContent = option.textContent;
            const detail = document.createElement('span');
            detail.textContent = flashFrontendDescription(option.value, supported);
            button.append(label, detail);
            button.addEventListener('click', () => {
                select.value = option.value;
                flash.installChoice = 'change';
                void flashHandleFirmwareSelection('flash-frontend', 'frontend');
            });
            switcher.appendChild(button);
        });
        if (!alternatives.length) {
            const message = document.createElement('p');
            message.className = 'tool-note';
            message.textContent = 'No other firmware types are available for this board.';
            switcher.appendChild(message);
        }
    }

    function flashSyncInstallChoice({ chooseAlternative = false } = {}) {
        const frontend = document.getElementById('flash-frontend');
        const canUpdate = Boolean(flash.detectedFrontend
            && flashFrontendSupportsChip(flash.detectedFrontend, flash.detectedChip));
        if (flash.installChoice === 'update' && !canUpdate) flash.installChoice = 'change';
        if (flash.installChoice === 'update') {
            frontend.value = flash.detectedFrontend;
        } else if (chooseAlternative && frontend.value === flash.detectedFrontend) {
            const alternative = flashAlternativeFrontend();
            if (alternative) frontend.value = alternative;
        }

        flashApplyFrontendSelection();
        if (canUpdate) {
            const label = flash.frontends[flash.detectedFrontend]?.label || flash.detectedFrontend;
            const title = flash.sameFirmware
                ? 'Reinstall ' + label
                : 'Update ' + label;
            flash.installMenus.current.label.textContent = title;
        } else {
            flash.installMenus.current.label.textContent = 'Firmware unavailable';
        }
        flashRenderFrontendSwitch();
        flashRenderReview();
        if (!flash.selectedArtifact) {
            if (!canUpdate && !flashAlternativeFrontend()) {
                flashSetState('error', flashUnsupportedBoardMessage(flash.detectedChip));
                flashSyncControls();
                return false;
            }
        }
        flashSetState('review');
        flashSyncControls();
        void flashPopulateChannelVersions();
        return true;
    }

    function flashNormalizeChip(chip) {
        const description = String(chip || '')
            .trim()
            .toUpperCase()
            .replace(/^CHIP IS\s+/, '')
            .replace(/\s+\(REVISION\s+V?[0-9.]+\)$/, '');
        const compact = description.replace(/[-_]/g, '');
        const reportedFamily = {
            ESP32: 'ESP32', ESP32S2: 'ESP32-S2', ESP32S3: 'ESP32-S3',
            ESP32C3: 'ESP32-C3', ESP32C5: 'ESP32-C5', ESP32C6: 'ESP32-C6'
        }[compact];
        if (reportedFamily) return reportedFamily;
        const family = [
            ['ESP32-C6', /\bESP32-C6(?=\s|\(|$)/],
            ['ESP32-C5', /\bESP32-C5(?=\s|\(|$)/],
            ['ESP32-C3', /\b(?:ESP32-C3|ESP8685|ESP8686)(?=\s|\(|$)/],
            ['ESP32-S3', /\bESP32-S3(?:-PICO-1)?(?=\s|\(|$)/],
            ['ESP32-S2', /\bESP32-S2(?:FH2|FH4|FNR2|R2)?(?=\s|\(|$)/],
        ].find(([, pattern]) => pattern.test(description));
        if (family) return family[0];
        if (description === 'ESP32' || /^ESP32-(?:D[02]WD|S0WD|U4WDH|PICO)/.test(description)
                || description === 'UNKNOWN ESP32') return 'ESP32';
        return description;
    }

    function flashSelectArtifact(artifacts, chip) {
        const normalized = flashNormalizeChip(chip);
        return (artifacts || []).find(
            (artifact) => flashNormalizeChip(artifact.chip_family) === normalized
        ) || null;
    }

    function flashEnglishList(items) {
        if (items.length < 2) return items[0] || '';
        if (items.length === 2) return items.join(' and ');
        return items.slice(0, -1).join(', ') + ', and ' + items.at(-1);
    }

    function flashUnsupportedBoardMessage(chip) {
        const supported = flashEnglishList(flash.supportedChipLabels);
        return (chip ? 'This ' + chip + ' board is not supported.' : 'This board is not supported.')
            + (supported ? ' Published firmware is available for ' + supported + '.' : '');
    }

    function flashTerminal() {
        return {
            clean: () => {},
            write: (data) => flashAppendConsole(data),
            writeLine: (data) => flashAppendConsole(data + '\n')
        };
    }

    async function flashCreateLoader(api, mode) {
        const operation = flash.operation;
        await flashCloseMode({ keepPort: true });
        flashReportUsbStep('Waiting for the USB port before bootloader connection…');
        await flashWaitForSerialReopen();
        flashCheckOperation(operation);
        const port = flash.port;
        if (!port) throw flashPortError('UsbPortLostError');
        const transport = new api.Transport(port, false);
        const { connect } = transport;
        transport.connect = (...args) => flashOpenSession(operation, () => connect.apply(transport, args));
        flash.transport = transport;
        flash.mode = mode;
        transport.setDeviceLostCallback((error) => {
            if (flash.transport !== transport || !FLASH_CRITICAL_STATES.has(flash.state)) return;
            if (!error || error.name === 'NetworkError') flashLosePort('UsbPortLostError');
            else {
                // End this attempt, so that neither the loader nor Try again reports it twice.
                flash.operation += 1;
                void flashFail(error);
                flash.attempt = null;
                flashSyncControls();
            }
        });
        const loader = new api.ESPLoader({
            transport, baudrate: FLASH_SERIAL_BAUD, terminal: flashTerminal(),
            serialOptions: { bufferSize: FLASH_SERIAL_BUFFER_SIZE }
        });
        flash.loader = loader;
        return loader;
    }

    async function flashEnterLoader(api, resetMode = 'default_reset') {
        const loader = await flashCreateLoader(api, 'loader');
        let attempt = 0;
        flashTrackUsbMethod(loader, 'connect', 'Opening the bootloader connection…', 'Reading chip information…');
        flashTrackUsbMethod(loader, '_connectAttempt', () => 'Connecting to bootloader (attempt ' + (++attempt) + ')…');
        flashTrackUsbMethod(loader, 'runStub', 'Starting the flash reader…');
        flashTrackUsbMethod(loader, 'readFlashId', 'Checking the flash connection…');
        flashReportUsbStep('Starting board identification…');
        const { operation } = flash;
        if (resetMode !== 'no_reset') {
            const connectAttempt = loader._connectAttempt;
            loader._connectAttempt = async function (...args) {
                flashExpectRestart(operation);
                const result = await connectAttempt.apply(this, args);
                if (result === 'success') flashEndRestart(operation);
                return result;
            };
        }
        try {
            return flashNormalizeChip(await loader.main(resetMode));
        } catch (error) {
            throw await flashPortFailure(error, operation, true);
        } finally {
            flashEndRestart(operation);
        }
    }

    // The installer restarts the board to identify it. A chip with a software USB
    // stack drops its port then, which is not the same as an unplugged cable. The
    // port can come back as another device, and USB IDs do not tell two boards of
    // the same model apart, so only the user can choose it again.
    function flashExpectRestart(operation) {
        if (operation === flash.operation) flash.boardRestart = { operation, startedAt: Date.now() };
    }

    function flashEndRestart(operation) {
        if (flash.boardRestart?.operation === operation) flash.boardRestart = null;
    }

    function flashLostPortName() {
        const restart = flash.boardRestart;
        // Reading Matter codes also restarts the board, but does not need the bootloader.
        return (flash.usbAttempt || flash.attempt) && restart?.operation === flash.operation
            && Date.now() - restart.startedAt <= FLASH_RESTART_DROP_WINDOW_MS
            ? 'UsbResetLostError' : 'UsbPortLostError';
    }

    // Name the error of a request that failed because the port is gone. Give the
    // browser time to report the lost port first, which starts another operation.
    // A failed signal does not prove a loss, unless the browser says so.
    async function flashPortFailure(error, operation, signal = false) {
        if (!['NetworkError', 'InvalidStateError'].includes(error?.name)) return error;
        const name = flashLostPortName();
        await flashDelay(FLASH_DISCONNECT_EVENT_MS);
        flashCheckOperation(operation);
        if (signal && flash.port?.connected) return error;
        return error.name === 'NetworkError' || name === 'UsbResetLostError' ? flashPortError(name, error) : error;
    }

    // After manual boot mode, some chips return to the bootloader when the installer
    // restarts them, and need RESET. Ask the chip, because the connection steps do
    // not tell: an automatic reset can also succeed on a board in manual boot mode.
    async function flashStillInBootloader(api) {
        const operation = flash.operation;
        const loader = await flashCreateLoader(api, 'probe');
        const { transport } = loader;
        // Closing this session must not reset the board.
        flashRestartedTransports.add(transport);
        try {
            await loader.openAndSync('no_reset', 1);
            return true;
        } catch (_error) {
            return false;
        } finally {
            if (operation === flash.operation || flash.transport === transport) {
                await flashCloseMode({ keepPort: true });
            }
        }
    }

    async function flashHardResetLoader(loader = flash.loader, transport = flash.transport) {
        if (!loader || !transport) return;
        await transport.setRTS(true);
        await flashDelay(100);
        await loader.after();
        flashRestartedTransports.add(transport);
    }

    async function flashDetect(reusePort = false, inBootMode = false) {
        if (!browserSupport.flash) {
            toast(flashUnsupportedMessage());
            return;
        }
        flashReportUsbResult('cancelled');
        flashReportWifiResult('cancelled');
        flash.resultReported = false;
        flashSetFlow('flash');
        flash.currentInfo = null;
        flash.detectedFrontend = '';
        flash.installChoice = 'change';
        flash.nextUrl = '';
        $('.js-flash-force-erase').checked = false;
        const operation = ++flash.operation;
        let choosesPort = false;
        flash.usbAttempt = { startedAt: Date.now(), stage: 'dependency', flow: 'flash' };
        flashNotifyTransition('selecting', 'Loading USB tools…');
        track('firmware_installer_open', flashParams());
        try {
            if (flash.closePromise) await flashWaitForClose(flash.closePromise);
            const api = await flashLoadHeadless();
            if (operation !== flash.operation) return;
            flash.usbAttempt.stage = 'port_selection';
            flashReportUsbStep(reusePort
                ? 'Checking the selected USB device…'
                : 'Choose the ESPectre USB device in the browser dialog.');
            choosesPort = !(reusePort && flash.port);
            const port = choosesPort ? await navigator.serial.requestPort() : flash.port;
            if (operation !== flash.operation) return;
            flash.usbAttempt.stage = 'detection';
            flashActivateUsb(port, false);
            let chip = '';
            if (inBootMode) {
                // The firmware probes and the automatic boot sequence reset the
                // board, which can undo manual boot mode. Look for the bootloader first.
                flashNotifyTransition('detecting', 'Identifying the connected board…');
                try {
                    chip = await flashEnterLoader(api, 'no_reset');
                } catch (error) {
                    if (error?.name !== 'BootloaderNotRespondingError') throw error;
                }
                if (operation !== flash.operation) return;
            }
            const inLoader = Boolean(chip);
            if (!inLoader) flashNotifyTransition('detecting', 'USB device selected. Reading its firmware…');
            const improv = inLoader ? null : await flashProbeImprov(api);
            if (operation !== flash.operation) return;
            let serialInfo = null;
            if (!improv && !inLoader) {
                flashNotifyTransition('detecting', 'Identifying installed firmware…');
                serialInfo = await flashProbeFirmware();
                if (operation !== flash.operation) return;
                if (serialInfo) flashShowInstallNote('');
            }
            const reportedChip = flashNormalizeChip(
                improv?.info?.chipFamily || serialInfo?.chipFamily || ''
            );
            if (!inLoader) chip = reportedChip;
            const needsFirmwareDescriptor = (!serialInfo || !serialInfo.version)
                && !flashIsMicroFirmware(serialInfo);
            if (!inLoader && (!flashAnyFrontendSupportsChip(reportedChip)
                    || (serialInfo && needsFirmwareDescriptor))) {
                flashNotifyTransition('detecting', 'Identifying the connected board…');
                chip = await flashEnterLoader(api);
                if (operation !== flash.operation) return;
            }
            if (!improv && needsFirmwareDescriptor && flash.loader) {
                const storedInfo = await flashReadInstalledFirmwareInfo(flash.loader, chip, (message) => {
                    if (operation === flash.operation) flashReportUsbStep(message);
                });
                if (storedInfo && (!serialInfo || flashCurrentFrontend(storedInfo) === flashCurrentFrontend(serialInfo))) {
                    flash.currentInfo = storedInfo;
                }
            }
            if (operation !== flash.operation) return;
            flash.detectedChip = chip;
            flash.detectedFrontend = flashCurrentFrontend(flash.currentInfo);
            const frontend = document.getElementById('flash-frontend');
            if (flash.detectedFrontend
                    && [...frontend.options].some((option) => option.value === flash.detectedFrontend)) {
                frontend.value = flash.detectedFrontend;
            }
            flash.installChoice = flash.detectedFrontend
                && flashFrontendSupportsChip(flash.detectedFrontend, chip)
                ? 'update'
                : 'change';
            if (!flashSyncInstallChoice({ chooseAlternative: flash.installChoice === 'change' })) {
                const error = new Error(flashUnsupportedBoardMessage(chip));
                error.name = 'UnsupportedChipError';
                throw error;
            }
            flashActivateUsb(port);
            flashSetStep('review');
            flashReportUsbResult('identified');
            // The board is connected again, but its new firmware has not started.
            if (flash.installNote) flashShowInstallNote(chip === flash.installChip ? flash.installNote : '');
            toast('Device connected.');
        } catch (error) {
            if (operation !== flash.operation) return;
            if (error?.name === 'NotFoundError' && flash.usbAttempt?.stage === 'port_selection') {
                flashReportUsbResult('cancelled');
                await flashCleanup(false);
                // Keep the boot mode steps, so Try again still skips the board reset.
                if (!inBootMode) flashSetStep('select');
                flashSetState(inBootMode ? 'error' : 'ready');
                flashSyncControls();
                toast('No USB device was selected.');
                return;
            }
            const portUnavailable = inBootMode
                && (Object.hasOwn(FLASH_PORT_ERRORS, error?.name) || ['NetworkError', 'InvalidStateError'].includes(error?.name));
            const failing = flashFail(error, portUnavailable);
            // Let Try again offer the ports again, in case the wrong one was chosen.
            // Do it now, because the user can select Try again while the port closes.
            if (inBootMode && (choosesPort || portUnavailable)) {
                flash.port = null;
                flashReleaseUsb();
            }
            await failing;
        }
    }

    async function flashContinueToDetection() {
        const reusePort = Boolean(flash.port);
        if (flash.closePromise || flash.mode === 'console') {
            try {
                await flashWaitForClose(flashCloseMode({ keepPort: true }));
            } catch (error) {
                await flashFail(error);
                return;
            }
        }
        if (route !== 'tool-flash') return;
        const consoleDetails = $('.js-flash-console');
        if (consoleDetails) consoleDetails.open = false;
        await flashDetect(reusePort);
    }

    async function flashConfigureWifi(reusePort = false) {
        if (!browserSupport.flash || flash.detectedFrontend === 'matter'
                || flashIsMicroFirmware(flash.currentInfo)) {
            toast('Wi-Fi configuration over USB is available for Native and ESPHome.');
            return;
        }
        flashReportUsbResult('cancelled');
        flashReportWifiResult('cancelled');
        flash.resultReported = false;
        flashSetFlow('wifi');
        flash.nextUrl = '';
        const operation = ++flash.operation;
        flash.usbAttempt = { startedAt: Date.now(), stage: 'dependency', flow: 'wifi' };
        flashBeginWifiTracking('prepare');
        flashNotifyTransition('selecting', reusePort
            ? 'Preparing Wi-Fi configuration…'
            : 'Choose the ESPectre USB device in the browser dialog.');
        try {
            const api = await flashLoadHeadless();
            if (operation !== flash.operation) return;
            flash.usbAttempt.stage = 'port_selection';
            const usingExistingPort = Boolean(reusePort && flash.port);
            const port = usingExistingPort ? flash.port : await navigator.serial.requestPort();
            if (operation !== flash.operation) return;
            flash.usbAttempt.stage = 'detection';
            flashActivateUsb(port, usingExistingPort);
            let improv = usingExistingPort && flash.mode === 'improv' ? flash.improv : null;
            if (usingExistingPort && flash.mode === 'loader' && flash.loader) {
                flashNotifyTransition('restart', 'Restarting the device for Wi-Fi configuration…');
                await flashHardResetLoader();
                if (operation !== flash.operation) return;
                await flashCloseMode({ keepPort: true });
                if (operation !== flash.operation) return;
                await flashDelay(500);
                if (operation !== flash.operation) return;
            }
            if (!improv) {
                flashNotifyTransition('detecting', 'Connecting to Wi-Fi configuration…');
                improv = await flashProbeImprov(api, FLASH_IMPROV_BOOT_TIMEOUT_MS);
                if (operation !== flash.operation) return;
            }
            if (!improv) {
                throw flashImprovFailure();
            }
            if (improv.state === api.ImprovSerialCurrentState.STOPPED) {
                const error = new Error('Wi-Fi is disabled on this device and cannot be configured right now.');
                error.name = 'ImprovWifiStoppedError';
                throw error;
            }
            flash.mode = 'improv';
            flashActivateUsb(port);
            $('.js-flash-improv-onboarding').hidden = false;
            $('.js-flash-matter-onboarding').hidden = true;
            flashSetStep('onboarding');
            flashSetState('provisioning');
            flashReportUsbResult('identified');
            toast('Wi-Fi configuration is ready.');
        } catch (error) {
            if (operation !== flash.operation) return;
            if (error?.name === 'NotFoundError' && flash.usbAttempt?.stage === 'port_selection') {
                flashReportUsbResult('cancelled');
                await flashCleanup(false);
                flashSetFlow('flash');
                flashSetStep('select');
                flashSetState('ready');
                flashSyncControls();
                toast('No USB device was selected.');
                return;
            }
            await flashFail(error);
        }
    }

    function flashRenderReview() {
        $('.js-flash-review-chip').textContent = flash.selectedArtifact?.chip_label
            || flash.detectedChip;
        const detectedFrontend = flash.detectedFrontend || flashCurrentFrontend(flash.currentInfo);
        $('.js-flash-review-frontend').textContent = flash.frontends[detectedFrontend]?.label
            || (flash.currentInfo?.firmware
                ? flash.currentInfo.firmware + (flash.currentInfo.inferred ? ' (inferred)' : '') : '')
            || 'Unknown';
        $('.js-flash-review-version').textContent = detectedFrontend || flash.currentInfo?.firmware
            ? flash.currentInfo?.version || (flash.currentInfo?.runtimeVersion
                ? 'MicroPython ' + flash.currentInfo.runtimeVersion + '; application version unavailable.'
                : 'Version unavailable.')
            : 'Firmware not recognized. Choose a firmware type to install.';
        const configureWifi = $('.js-flash-configure-wifi');
        configureWifi.hidden = flash.detectedFrontend === 'matter' || flashIsMicroFirmware(flash.currentInfo);
        flashSyncDeviceSettingsLinks(detectedFrontend);
        const matterCodes = $('.js-flash-show-matter');
        matterCodes.hidden = flash.detectedFrontend !== 'matter';
        $('.js-flash-force-erase').disabled = false;
        flashSyncInstallActions();
    }

    function flashSyncInstallActions() {
        const changing = flash.installChoice === 'change';

        const currentInstallDisabled = flashIsBusy() || !flash.detectedFrontend;
        flashSyncInstallMenu('current', currentInstallDisabled);

        const target = document.getElementById('flash-frontend').value;
        const validChange = changing && target !== flash.detectedFrontend
            && Boolean(flash.selectedArtifact);
        const changeInstallDisabled = flashIsBusy() || !validChange;
        flashSyncInstallMenu('change', changeInstallDisabled, validChange
            ? 'Install ' + (flash.frontends[target]?.label || target)
            : 'Choose a firmware type');
    }

    function flashSyncInstallMenu(kind, disabled, label) {
        const menu = flash.installMenus[kind];
        if (!menu) return;
        menu.buttons.forEach((button) => {
            button.disabled = disabled || !flashChannelAvailable(button.dataset.flashChannel);
        });
        menu.toggle.setAttribute('aria-disabled', String(disabled));
        if (disabled) menu.root.open = false;
        if (label !== undefined) menu.label.textContent = label;
    }

    async function flashFetchBinary(url) {
        const response = await fetch(url, { cache: 'no-store' });
        if (!response.ok) {
            const error = new Error('The firmware image could not be downloaded.');
            error.name = 'FirmwareDownloadError';
            error.status = response.status;
            throw error;
        }
        const data = new Uint8Array(await response.arrayBuffer());
        if (!data.length) {
            const error = new Error('The downloaded firmware image is empty.');
            error.name = 'FirmwareDownloadError';
            throw error;
        }
        return data;
    }

    async function flashDownloadFirmware(erase) {
        flashSetState('download');
        flashSetProgress(5, 'Downloading and verifying firmware…');
        const auth = await import('./firmware-auth.mjs');
        const frontend = document.getElementById('flash-frontend').value;
        const manifest = flash.manifests[flash.loadedChannel];
        if (!manifest || manifest.channel !== flash.loadedChannel) {
            throw new Error('The selected firmware catalog is no longer available.');
        }
        const artifacts = [flash.selectedArtifact];
        if (!erase && flash.selectedUpdateArtifact) artifacts.push(flash.selectedUpdateArtifact);
        const [factory, update = null] = await auth.authenticateDownload(
            manifest, frontend, artifacts, flashFetchBinary, window.location,
            (error) => window.confirm('Firmware verification failed.\n\n' + error.message
                + '\n\nInstall this unverified firmware anyway? Only continue if you trust this build.')
        );
        return { factory, update };
    }

    function flashUint32(bytes, offset) {
        return (bytes[offset] | (bytes[offset + 1] << 8)
            | (bytes[offset + 2] << 16) | (bytes[offset + 3] << 24)) >>> 0;
    }

    function flashPartitions(factory, tableOffset = 0x8000) {
        const entries = [];
        for (let offset = tableOffset; offset + 32 <= factory.length; offset += 32) {
            if (factory[offset] !== 0xAA || factory[offset + 1] !== 0x50) break;
            entries.push({
                type: factory[offset + 2],
                subtype: factory[offset + 3],
                address: flashUint32(factory, offset + 4),
                size: flashUint32(factory, offset + 8)
            });
        }
        return entries.sort((a, b) => a.address - b.address);
    }

    function flashCString(bytes, offset, length) {
        const limit = Math.min(bytes.length, offset + length);
        let end = offset;
        while (end < limit && bytes[end] !== 0) end += 1;
        return new TextDecoder().decode(bytes.slice(offset, end)).trim();
    }

    function flashAppDescriptor(bytes) {
        if (bytes.length < 0x70 || bytes[0] !== 0xE9
                || flashUint32(bytes, 0x20) !== FLASH_APP_DESCRIPTOR_MAGIC) return null;
        return {
            version: flashCString(bytes, 0x30, 32),
            projectName: flashCString(bytes, 0x50, 32)
        };
    }

    function flashProjectFrontend(projectName) {
        switch (projectName.toLowerCase()) {
            case 'espectre-native': return 'native';
            case 'espectre-matter': return 'matter';
            case 'espectre': return 'esphome';
            default: return '';
        }
    }

    async function flashReadFirmwareBytes(loader, address, size, phase) {
        const startedAt = Date.now();
        let receivedBytes = 0;
        let stage = 'command_write';
        let stopped = false;
        let writer = null;
        const transport = loader.transport;
        // Isolate metadata-read limits from the loader used for later installation.
        const session = Object.create(loader);
        session.transport = Object.create(transport);
        // Commands must discard stale bytes from the live receive buffer.
        session.transport.flushInput = () => transport.flushInput();
        const ensureActive = () => {
            if (stopped) throw new Error('The USB flash read has been stopped.');
        };
        session.transport.write = async (packet) => {
            ensureActive();
            const acknowledging = stage === 'ack_write';
            if (!transport.device.writable) throw new Error('The USB output stream is closed.');
            const currentWriter = transport.device.writable.getWriter();
            writer = currentWriter;
            try {
                await currentWriter.write(transport.slipWriter(packet));
                ensureActive();
                if (acknowledging) {
                    stage = 'data_read';
                } else {
                    stage = 'command_response';
                }
            } finally {
                currentWriter.releaseLock();
                if (writer === currentWriter) writer = null;
            }
        };
        session.transport.read = async (timeout) => {
            ensureActive();
            const remaining = Math.max(1, FLASH_METADATA_READ_TIMEOUT_MS - (Date.now() - startedAt));
            const packet = await transport.read(Math.min(timeout, remaining));
            ensureActive();
            if (stage === 'data_read') {
                const expectedBlockBytes = Math.min(FLASH_METADATA_BLOCK_SIZE, size - receivedBytes);
                const blockBytes = packet.length;
                receivedBytes += packet.length;
                if (blockBytes !== expectedBlockBytes) {
                    throw new Error('Incomplete or invalid USB flash block: received ' + blockBytes
                        + ' bytes, expected ' + expectedBlockBytes + '.');
                }
                stage = 'ack_write';
            }
            return packet;
        };
        session.checkCommand = async (description, op, data, ...args) => {
            if (op === loader.ESP_READ_FLASH) {
                data = data.slice();
                const request = new DataView(data.buffer, data.byteOffset, data.byteLength);
                // One smaller block in flight; each ACK permits the next block.
                request.setUint32(8, FLASH_METADATA_BLOCK_SIZE, true);
                request.setUint32(12, FLASH_METADATA_BLOCK_SIZE, true);
            }
            const result = await loader.checkCommand.call(session, description, op, data, ...args);
            ensureActive();
            if (result === 0) {
                stage = 'data_read';
            }
            return result;
        };
        try {
            const reading = (async () => {
                const bytes = await session.readFlash(address, size);
                ensureActive();
                // The stub sends a trailing MD5 frame after the final ACK.
                // Consume it so it cannot become the next command's response.
                stage = 'digest_read';
                const digest = await session.transport.read(FLASH_METADATA_READ_TIMEOUT_MS);
                if (digest.length !== 16) throw new Error('Invalid USB flash digest length.');
                return bytes;
            })();
            const bytes = await flashWithTimeout(reading, FLASH_METADATA_READ_TIMEOUT_MS, () =>
                new Error('USB flash identification timed out during ' + phase + ' (' + stage + '). Reconnect the board and try again.'));
            return bytes;
        } catch (error) {
            stopped = true;
            // Stop pending I/O before cleanup; late completions cannot send ACKs.
            const pendingWriter = writer;
            const pendingReader = transport.reader;
            if (pendingWriter) void Promise.resolve().then(() => pendingWriter.abort()).catch(() => {});
            if (pendingReader) void Promise.resolve().then(() => pendingReader.cancel()).catch(() => {});
            const failure = new Error(error?.message || String(error));
            failure.name = 'UsbFlashReadError';
            failure.phase = phase;
            failure.stage = stage;
            throw failure;
        } finally {
            stopped = true;
        }
    }

    function flashEspHomeAppVersion(version) {
        // Older ESPHome images stamp the framework's calendar version.
        return /^v?\d{1,3}\.\d+\.\d+(?:[-+][0-9A-Za-z.+-]+)?$/.test(version) ? version : '';
    }

    async function flashSelectedOtaApp(loader, partitions) {
        const otaData = partitions.find(p => p.type === 1 && p.subtype === 0);
        const slots = partitions.filter(p => p.type === 0 && p.subtype >= 0x10 && p.subtype < 0x20)
            .sort((a, b) => a.subtype - b.subtype);
        if (!otaData || otaData.size < 0x2000 || !slots.length
                || !slots.every((slot, index) => slot.subtype === 0x10 + index)) return null;

        // ESP-IDF stores one esp_ota_select_entry_t at the start of each sector.
        // Its CRC covers only the little-endian sequence with a 0xffffffff seed.
        let latest = 0;
        let confirmed = false;
        for (const offset of [0, 0x1000]) {
            const entry = await flashReadFirmwareBytes(loader, otaData.address + offset, 32, 'ota_selection');
            const sequence = flashUint32(entry, 0);
            const state = flashUint32(entry, 24);
            if (sequence === 0xffffffff || sequence <= latest || state === 3 || state === 4) continue;
            let crc = sequence;
            for (let bit = 0; bit < 32; bit++) {
                crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
            }
            if ((~crc >>> 0) !== flashUint32(entry, 28)) continue;
            latest = sequence;
            // A new or unconfirmed update may still roll back on restart.
            confirmed = state === 2 || state === 0xffffffff;
        }
        return confirmed ? slots[(latest - 1) % slots.length] : null;
    }

    function flashDescriptorInfo(descriptor, partitions, chipFamily) {
        if (!descriptor) return null;
        const frontend = flashProjectFrontend(descriptor.projectName);
        const { version } = descriptor;
        if (frontend) {
            return {
                firmware: FLASH_FIRMWARE_NAMES[frontend],
                version: frontend === 'esphome' ? flashEspHomeAppVersion(version) : version,
                chipFamily
            };
        }
        if (descriptor.projectName.toLowerCase() === 'micro-espectre') {
            return { firmware: 'Micro-ESPectre', version, chipFamily };
        }
        if (descriptor.projectName.toLowerCase() === 'micropython') {
            return { firmware: 'MicroPython', version, chipFamily };
        }
        if (!descriptor.projectName && !version && flashHasMicroPythonLayout(partitions)) {
            return { firmware: 'MicroPython', version: '', chipFamily, inferred: true };
        }
        return null;
    }

    async function flashReadInstalledFirmwareInfo(loader, chipFamily, onProgress = () => {}) {
        try {
            onProgress('Reading the flash partition table…');
            const table = await flashReadFirmwareBytes(loader, 0x8000, FLASH_PARTITION_TABLE_LENGTH, 'partition_table');
            const partitions = flashPartitions(table, 0);
            const apps = partitions.filter(partition => partition.type === 0x00);
            const selected = apps.length > 1 ? await flashSelectedOtaApp(loader, partitions) : null;
            const appPartitions = selected ? [selected] : apps;
            let identity = null;
            for (const [index, partition] of appPartitions.entries()) {
                onProgress('Reading installed firmware (partition ' + (index + 1) + ' of ' + appPartitions.length + ')…');
                const header = await flashReadFirmwareBytes(
                    loader, partition.address, FLASH_APP_DESCRIPTOR_LENGTH,
                    'firmware_partition_' + (index + 1)
                );
                if (header.every(byte => byte === 0xff)) continue;
                const info = flashDescriptorInfo(flashAppDescriptor(header), partitions, flashNormalizeChip(chipFamily));
                // Without a stable slot selection, show only details shared by all populated slots.
                if (!info || (identity && identity.firmware !== info.firmware)) return null;
                if (!identity) identity = info;
                else if (identity.version !== info.version) identity.version = '';
            }
            return identity;
        } catch (error) {
            if (error?.name === 'UsbFlashReadError') throw error;
            // Invalid descriptors leave the installed firmware unidentified.
        }
        return null;
    }

    function flashHasMicroPythonLayout(partitions) {
        // MicroPython's 4 MiB+ profile leaves the filesystem outside these entries.
        // This layout is evidence of a likely runtime, not proof of an application.
        const layout = [
            [1, 2, 0x9000, 0x6000],
            [1, 1, 0xF000, 0x1000],
            [0, 0, 0x10000, 0x1F0000]
        ];
        return partitions.length === layout.length && partitions.every((entry, index) => {
            const [type, subtype, address, size] = layout[index];
            return entry.type === type && entry.subtype === subtype
                && entry.address === address && entry.size === size;
        });
    }

    function flashEspImageLength(bytes, offset = 0) {
        if (bytes[offset] !== 0xE9 || offset + 24 > bytes.length) {
            throw new Error('The firmware catalog does not contain a valid ESP application image.');
        }
        const segmentCount = bytes[offset + 1];
        let cursor = offset + 24;
        for (let segment = 0; segment < segmentCount; segment += 1) {
            if (cursor + 8 > bytes.length) throw new Error('The ESP application image is truncated.');
            const size = flashUint32(bytes, cursor + 4);
            cursor += 8 + size;
            if (cursor > bytes.length) throw new Error('The ESP application image is truncated.');
        }
        cursor += 1;
        cursor = (cursor + 15) & ~15;
        if (bytes[offset + 23] === 1) cursor += 32;
        if (cursor > bytes.length) throw new Error('The ESP application checksum is truncated.');
        return cursor - offset;
    }

    async function flashCheckPreservedLayout(loader, factory) {
        // Improv identifies the firmware, but releases of the same frontend can move NVS.
        // Compare the entire table we would write, including labels, flags, and the digest.
        let installed;
        try {
            installed = await flashReadFirmwareBytes(loader, 0x8000, FLASH_PARTITION_TABLE_LENGTH, 'partition_table');
        } catch (error) {
            error.message = 'Could not read the device partition table. Nothing was written. Reconnect the board and try again.';
            throw error;
        }
        if (installed.length !== FLASH_PARTITION_TABLE_LENGTH
                || !installed.every((byte, index) => byte === factory[0x8000 + index])) {
            const error = new Error(
                'The device partition table does not match this firmware. Nothing was written. '
                + 'To install it, select “Erase device data” only if you are ready to lose all saved settings.'
            );
            error.name = 'FirmwareLayoutError';
            throw error;
        }
    }

    function flashPreservedParts(payload, chip) {
        // Factory images start at zero, but the ROM may skip one or two sectors.
        // Bound the bootloader parser at the partition table, excluding any padding.
        const bootloaderOffset = chip?.BOOTLOADER_FLASH_OFFSET;
        const bootloader = payload.factory.subarray(bootloaderOffset, 0x8000);
        const partitions = flashPartitions(payload.factory);
        const appPartition = partitions.find((partition) =>
            partition.type === 0x00 && payload.factory[partition.address] === 0xE9);
        const otaData = partitions.find((partition) =>
            partition.type === 0x01 && partition.subtype === 0x00);
        if (!appPartition || !otaData || ![0, 0x1000, 0x2000].includes(bootloaderOffset)
                || bootloader[0] !== 0xE9 || (bootloader[12] | (bootloader[13] << 8)) !== chip.IMAGE_CHIP_ID) {
            const error = new Error('The image layout cannot be updated safely without an erase.');
            error.name = 'FirmwareLayoutError';
            throw error;
        }
        let app = payload.update;
        if (app) {
            flashEspImageLength(app);
        } else {
            flashEspImageLength(payload.factory, appPartition.address);
            // Signature blocks and secure padding follow the ESP image checksum.
            // Preserve the app partition instead of stripping those trailing bytes.
            app = payload.factory.slice(appPartition.address, appPartition.address + appPartition.size);
        }
        if (app.length > appPartition.size) {
            const error = new Error('The application image does not fit the published partition layout.');
            error.name = 'FirmwareLayoutError';
            throw error;
        }
        const bootloaderLength = flashEspImageLength(bootloader);
        return [
            { data: bootloader.slice(0, bootloaderLength), address: bootloaderOffset },
            {
                data: payload.factory.slice(
                    0x8000,
                    0x8000 + FLASH_PARTITION_TABLE_LENGTH
                ),
                address: 0x8000
            },
            {
                data: payload.factory.slice(otaData.address, otaData.address + otaData.size),
                address: otaData.address
            },
            { data: app, address: appPartition.address }
        ];
    }

    async function flashProgramImage({
        download, validate, erase, eraseFlash, writeFlash, onErase, onWrite
    }) {
        const image = await download();
        if (validate) await validate(image);
        if (erase) {
            onErase();
            await eraseFlash();
        }
        onWrite();
        await writeFlash(image);
        return image;
    }

    async function flashInstall() {
        if (flash.attempt) return;
        const erase = flash.requiresErase || $('.js-flash-force-erase').checked;
        const espHomeUpdate = flash.installChoice === 'update' && flash.detectedFrontend === 'esphome';
        const current = flash.currentInfo?.version;
        const target = flash.targetVersion;
        const downgrade = !flash.requiresErase && flashIsDowngrade(current, target);
        if (erase || espHomeUpdate || downgrade) {
            const review = flash.operation;
            const artifact = flash.selectedArtifact;
            if (!await flashConfirmEraseDialog(erase, espHomeUpdate, downgrade)) return;
            if (review !== flash.operation || artifact !== flash.selectedArtifact ||
                    current !== flash.currentInfo?.version || target !== flash.targetVersion) return;
        }
        if (flash.attempt) return;
        // Stop waiting for the firmware installed before this one.
        const operation = ++flash.operation;
        flashReportWifiResult('cancelled');
        flash.resultReported = false;
        flashSetFlow('flash');
        if (!flash.port) {
            const error = new Error(
                'The serial installation session is no longer active. Reconnect the board and try again.'
            );
            error.name = 'SerialSessionError';
            await flashFail(error);
            return;
        }
        let loader = flash.mode === 'loader' ? flash.loader : null;
        const expectedChip = flash.detectedChip;
        const attempt = flashBeginInstallAttempt(erase, loader, (activeAttempt) => {
            activeAttempt.params = { ...flashParams(), firmware_version: flash.targetVersion };
            track('firmware_install_start', activeAttempt.params);
        });
        flashShowInstallNote('');
        flashShowProgress(true);
        flashSyncControls();
        try {
            if (!loader) {
                flashSetState('restart');
                flashSetProgress(2, 'Opening firmware installation mode…');
                const api = await flashLoadHeadless();
                flashCheckOperation(operation);
                const detectedChip = await flashEnterLoader(api);
                flashCheckOperation(operation);
                if (expectedChip && detectedChip !== expectedChip) {
                    const error = new Error(
                        'The connected board changed before installation. Reconnect it and try again.'
                    );
                    error.name = 'SerialDeviceChangedError';
                    throw error;
                }
                loader = flash.loader;
                attempt.loader = loader;
            }
            // Name serial failures here, because a download can also fail.
            const serial = (request) => request.catch(async (error) => {
                throw await flashPortFailure(error, operation);
            });
            const checkSession = () => {
                if (flash.attempt !== attempt || flash.loader !== loader || flash.mode !== 'loader') {
                    const error = new Error(
                        'The serial installation session ended before writing began. Reconnect the board and try again.'
                    );
                    error.name = 'SerialSessionError';
                    throw error;
                }
            };
            await flashProgramImage({
                download: () => {
                    attempt.stage = 'download';
                    return flashDownloadFirmware(erase);
                },
                validate: async ({ factory }) => {
                    checkSession();
                    if (!erase) {
                        flashSetProgress(8, 'Checking the device partition table…');
                        await serial(flashCheckPreservedLayout(loader, factory));
                        checkSession();
                    }
                },
                erase,
                eraseFlash: () => serial(loader.eraseFlash()),
                writeFlash: (payload) => {
                    const fileArray = erase
                        ? [{ data: payload.factory, address: 0 }]
                        : flashPreservedParts(payload, loader.chip);
                    const totals = fileArray.map(() => 0);
                    const allBytes = fileArray.reduce((sum, part) => sum + part.data.length, 0);
                    return serial(loader.writeFlash({
                    fileArray,
                    flashMode: 'keep', flashFreq: 'keep', flashSize: 'keep',
                    eraseAll: false, compress: true,
                    reportProgress: (index, written) => {
                        // This also stops the loader from sending the next block.
                        flashCheckOperation(operation);
                        totals[index] = written;
                        const fraction = allBytes
                            ? totals.reduce((sum, value) => sum + value, 0) / allBytes : 0;
                        flashSetProgress(erase ? 15 + fraction * 80 : 10 + fraction * 85,
                            'Writing firmware… ' + Math.round(fraction * 100) + '%');
                    }
                    }));
                },
                onErase: () => {
                    attempt.stage = 'erase';
                    flashSetState('erase');
                    flashSetProgress(12, 'Erasing flash memory…');
                    flashSyncControls();
                },
                onWrite: () => {
                    checkSession();
                    attempt.stage = 'write';
                    flashSetState('write');
                    flashSyncControls();
                }
            });
            checkSession();
            attempt.stage = 'reset';
            flashSetState('restart');
            flashSetProgress(98, 'Restarting the board…');
            try {
                await flashHardResetLoader(loader, flash.transport);
            } catch (error) {
                // The request can fail just before the browser reports the lost port.
                // The disconnect handler then completes this installation.
                if (['NetworkError', 'InvalidStateError'].includes(error?.name)) await flashDelay(FLASH_DISCONNECT_EVENT_MS);
                throw error;
            }
            flashCheckOperation(operation);
            await flashCloseMode({ keepPort: true });
            flashCheckOperation(operation);
            flashFinishInstall();
            const installedFrontend = document.getElementById('flash-frontend').value;
            flashRecordInstalledFirmware(installedFrontend);
            await flashPostInstall(installedFrontend);
        } catch (error) {
            // Whatever started another operation has already updated the page.
            const failing = operation === flash.operation ? flashFail(error) : null;
            // The attempt is over, even if its port is still closing.
            if (flash.attempt === attempt) flash.attempt = null;
            await failing;
        } finally {
            flashSyncControls();
        }
    }

    function flashFinishInstall() {
        flashSetProgress(100, 'Firmware installed.');
        flashShowProgress(false);
        flashReportResult('success');
        flash.attempt = null;
    }

    async function flashPostInstall(frontend) {
        const operation = flash.operation;
        // RESET is expected from here on. It can drop the port while this waits.
        flash.startingOperation = operation;
        try {
            await flashStartFirmware(frontend, operation);
        } catch (error) {
            if (operation === flash.operation) throw error;
        } finally {
            if (flash.startingOperation === operation) flash.startingOperation = null;
        }
    }

    async function flashStartFirmware(frontend, operation) {
        flash.improvAnswered = false;
        if (frontend !== 'matter') flashBeginWifiTracking('prepare');
        const api = await flashLoadHeadless();
        flashCheckOperation(operation);
        flashSetState('onboarding', 'Waiting for the new firmware…');
        await flashDelay(500);
        flashCheckOperation(operation);
        let portError = null;
        const improv = await flashProbeImprov(api, FLASH_IMPROV_BOOT_TIMEOUT_MS).catch((error) => {
            if (Object.hasOwn(FLASH_PORT_ERRORS, error?.name)) portError = error;
            // The firmware is already written. A port that cannot be opened is not a failed installation.
            console.warn('The new firmware could not be reached:', error);
            return null;
        });
        flashCheckOperation(operation);
        const inBootloader = !improv && !flash.improvAnswered
            && await flashStillInBootloader(api).catch(() => false);
        flashCheckOperation(operation);
        if (frontend === 'matter') {
            if (improv && flashCurrentFrontend(improv.info) === 'matter') {
                flashRecordInstalledFirmware(frontend, improv.info);
                flash.detectedFrontend = 'matter';
            } else if (inBootloader) {
                flashShowInstallNote(FLASH_RESET_NOTE);
                flashComplete('Firmware installed.');
                return;
            }
            flashSetStep('onboarding');
            $('.js-flash-improv-onboarding').hidden = true;
            $('.js-flash-matter-onboarding').hidden = false;
            flashSetState('onboarding', 'Waiting for Matter setup codes…');
            if (await flashReadMatterCodes() === false) {
                flashShowInstallNote(flashInstallReason(frontend));
                flashComplete('Firmware installed.');
            }
            return;
        }
        if (!improv) {
            const error = flashImprovFailure();
            flashReportWifiResult('unavailable', portError || error);
            flashRecordInstalledFirmware(frontend);
            flashShowInstallNote(!inBootloader && portError
                ? 'Firmware installed. Wi-Fi is not set up yet. ' + portError.message
                : !inBootloader
                ? flashInstallReason(frontend, flash.improvAnswered)
                : error.name === 'ImprovWrongPortError'
                    ? FLASH_RESET_NOTE + ' ' + error.message
                    : FLASH_RESET_NOTE);
            flashComplete('Firmware installed.');
            return;
        }
        flashRecordInstalledFirmware(frontend, improv.info);
        flash.nextUrl = improv.nextUrl || '';
        if (improv.state === api.ImprovSerialCurrentState.PROVISIONED || flash.nextUrl) {
            flashReportWifiResult('already_configured');
            flashComplete('Firmware installed, and the device is already connected to a network.');
            return;
        }
        flash.mode = 'improv';
        flashSetStep('onboarding');
        $('.js-flash-improv-onboarding').hidden = false;
        $('.js-flash-matter-onboarding').hidden = true;
        flashSetState('provisioning', 'Enter a Wi-Fi network for the new device.');
    }

    async function flashProvision(event) {
        event.preventDefault();
        if (!flash.improv) return;
        const operation = flash.operation;
        const ssid = $('.js-flash-wifi-ssid').value;
        const password = $('.js-flash-wifi-password');
        if (!ssid) return;
        if (flash.wifiAttempt?.stage === 'provision') return;
        flashBeginWifiTracking('provision');
        $('.js-flash-provision').disabled = true;
        flashSetState('provisioning');
        toast('Sending Wi-Fi settings directly to the device…');
        try {
            await flash.improv.provision(ssid, password.value, FLASH_PROVISION_TIMEOUT_MS);
            if (operation !== flash.operation) return;
            flashReportWifiResult('success');
            flash.nextUrl = flash.improv.nextUrl || '';
            password.value = '';
            $('.js-flash-wifi-ssid').value = '';
            flashComplete(flash.flow === 'wifi'
                ? 'Wi-Fi settings updated. The device joined the new network.'
                : 'Firmware installed, and the device joined the network.');
        } catch (error) {
            if (operation !== flash.operation) return;
            flashReportWifiResult('failure', error);
            password.value = '';
            console.warn('Improv Serial provisioning failed:', error);
            if (error === 'INVALID_RPC_PACKET') {
                toast('The board rejected the Improv Serial packet. Check the firmware version and retry.');
            } else if (error === 'UNABLE_TO_CONNECT') {
                toast('The board could not join that network. Check the credentials and try again.');
            } else {
                toast('Wi-Fi setup over USB did not complete. Reconnect the board and try again.');
            }
        } finally {
            $('.js-flash-provision').disabled = false;
        }
    }

    async function flashResetDevice() {
        const { port } = flash;
        if (!port) return;
        await port.setSignals({ dataTerminalReady: false, requestToSend: true });
        await flashDelay(100);
        if (flash.port !== port) return;
        // Keep DTR released: DTR alone holds IO0 low and boots a USB-UART board into the bootloader.
        await port.setSignals({ dataTerminalReady: false, requestToSend: false });
    }

    function flashSerialIdentity(input) {
        // eslint-disable-next-line no-control-regex -- strips ANSI terminal escape sequences.
        input = input.replace(/\x1B\[[0-?]*[ -/]*[@-~]/g, '');
        const project = input.match(/Project name:[ \t]*([^\r\n]+)[\r\n]/i)?.[1]?.trim() || '';
        const appVersion = input.match(/App version:[ \t]*([^\r\n]+)[\r\n]/i)?.[1]?.trim() || '';
        const namedMicro = project.toLowerCase() === 'micro-espectre';
        const banner = input.match(/MicroPython(?: \(with v2\.0 preview\))?\s+(\S+) on [^;\r\n]+; ([^\r\n]+)[\r\n]/);
        const microStarted = /Micro-ESPectre starting\.\.\./.test(input);
        const brandedBoard = banner && /\bESPectre ESP32(?:-[CS][2356])?\b/.test(banner[2]);
        if (namedMicro && !appVersion && !microStarted && !banner) return null;
        if (namedMicro || microStarted || banner) {
            const romChip = input.match(/ESP-ROM:(esp32(?:s2|s3|c3|c5|c6)?)/i)?.[1];
            const detected = input.match(/Detected chip:\s*(ESP32|[CS][2356])\s*[\r\n]/)?.[1];
            const chip = romChip || (detected && (detected === 'ESP32' ? detected : 'ESP32-' + detected))
                || banner?.[2].match(/\bESP32(?:-[CS][2356])?\b/)?.[0];
            if (chip) {
                const micro = namedMicro || microStarted || brandedBoard;
                return {
                    firmware: micro ? 'Micro-ESPectre' : 'MicroPython',
                    version: namedMicro ? appVersion : micro ? '' : banner[1],
                    chipFamily: flashNormalizeChip(chip),
                    ...(micro && banner ? { runtimeVersion: banner[1] } : {}),
                    ...(brandedBoard && !microStarted && !namedMicro ? { inferred: true } : {})
                };
            }
        }
        const esphomeProject = input.match(/Project francescopace\.espectre version ([^\r\n]+)[\r\n]/);
        const runtime = input.match(/ESPectre (native|Matter) firmware started/i)?.[1]?.toLowerCase();
        const frontend = esphomeProject ? 'esphome' : flashProjectFrontend(project) || runtime;
        const version = frontend === 'esphome' ? esphomeProject?.[1]?.trim() || flashEspHomeAppVersion(appVersion) : appVersion;
        if (!frontend || (!version && !runtime)) return null;
        const romChip = input.match(/ESP-ROM:(esp32(?:s2|s3|c3|c5|c6)?)/i)?.[1] || '';
        return {
            firmware: FLASH_FIRMWARE_NAMES[frontend],
            version,
            chipFamily: flashNormalizeChip(romChip)
        };
    }

    function flashMatterCodes(input) {
        // Only the end of the line completes a code.
        const lines = flashStripAnsi(input);
        const qr = lines.match(/MATTER_QR=(MT:[A-Z0-9.-]+)[\r\n]/);
        const manual = lines.match(/MATTER_MANUAL_CODE=([0-9]{11}(?:[0-9]{10})?)[\r\n]/);
        return qr && manual ? { qr: qr[1], manual: manual[1] } : null;
    }

    async function flashReadSerial(timeoutMs, match) {
        const operation = flash.operation;
        await flashOpenPort('probe');
        const port = flash.port;
        let reader = null;
        let decoder = new TextDecoder();
        const deadline = Date.now() + timeoutMs;
        let input = '';
        let skipLine = false;
        try {
            flashReportUsbStep('Restarting the device to read startup logs…');
            flashExpectRestart(operation);
            await flashResetDevice();
            flashCheckOperation(operation);
            flashReportUsbStep('Waiting for device startup logs…');
            while (Date.now() < deadline && port.readable) {
                if (!reader) {
                    reader = port.readable.getReader();
                    flash.reader = reader;
                }
                let result;
                try {
                    result = await Promise.race([
                        reader.read(),
                        flashDelay(Math.max(0, deadline - Date.now())).then(() => ({ timedOut: true }))
                    ]);
                } catch (error) {
                    if (!FLASH_RECOVERABLE_READ_ERRORS.has(error?.name)) throw error;
                    // Bytes are missing here. Drop the line on both sides, so that two
                    // fragments never form a version or a setup code.
                    input = input.slice(0, input.lastIndexOf('\n') + 1);
                    skipLine = true;
                    decoder = new TextDecoder();
                    flashAppendConsole(FLASH_LOST_OUTPUT_NOTE);
                    if (flash.reader === reader) flash.reader = null;
                    reader.releaseLock();
                    reader = null;
                    await flashDelay(FLASH_READ_RETRY_MS);
                    flashCheckOperation(operation);
                    continue;
                }
                if (result.timedOut || result.done) break;
                const chunk = decoder.decode(result.value, { stream: true });
                flashAppendConsole(chunk);
                const lineStart = skipLine ? chunk.indexOf('\n') + 1 : 0;
                if (skipLine && !lineStart) continue;
                skipLine = false;
                input = (input + chunk.slice(lineStart)).slice(-65536);
                const value = match(input);
                if (value) return value;
            }
        } catch (error) {
            throw await flashPortFailure(error, operation, !reader);
        } finally {
            // A disconnection can start another session at any time. Close only this one.
            if (operation === flash.operation || (reader && flash.reader === reader)) {
                await flashCloseMode({ keepPort: true });
            } else {
                try { reader?.releaseLock(); } catch (_error) { /* already released */ }
            }
            flashEndRestart(operation);
        }
        return null;
    }

    async function flashProbeFirmware(timeoutMs = FLASH_FIRMWARE_PROBE_TIMEOUT_MS) {
        const operation = flash.operation;
        const info = await flashReadSerial(timeoutMs, flashSerialIdentity);
        if (info && operation === flash.operation) flash.currentInfo = info;
        return info;
    }

    async function flashReadMatterInput(timeoutMs = 20000) {
        const operation = flash.operation;
        if (!flash.improv) {
            if (flash.loader) {
                await flashHardResetLoader();
                flashCheckOperation(operation);
                await flashCloseMode({ keepPort: true });
                await flashDelay(500);
            }
            const api = await flashLoadHeadless();
            flashCheckOperation(operation);
            await flashProbeImprov(api, FLASH_IMPROV_BOOT_TIMEOUT_MS);
            flashCheckOperation(operation);
        }
        if (flash.improv && flashCurrentFrontend(flash.improv.info) === 'matter'
                && typeof flash.improv.requestMatterOnboarding === 'function') {
            try {
                const codes = await flash.improv.requestMatterOnboarding(timeoutMs);
                if (codes.qr && codes.manual) {
                    return { ...codes, info: flash.improv.info || flash.currentInfo };
                }
            } catch (_error) {
                // Older firmware can still expose onboarding codes in serial logs.
            }
            flashCheckOperation(operation);
        }
        const result = await flashReadSerial(timeoutMs, (input) => {
            const codes = flashMatterCodes(input);
            return codes ? { ...codes, info: flashSerialIdentity(input) } : null;
        });
        if (result) return result;
        const error = new Error('Matter setup codes were not received. Reset the board, then try again.');
        error.name = 'MatterCodeTimeoutError';
        throw error;
    }

    async function flashReadMatterCodes() {
        const operation = flash.operation;
        const read = flash.matterRead = {};
        const buttons = $$('.js-flash-show-matter');
        buttons.forEach((button) => { button.disabled = true; });
        $('.js-matter-loading').hidden = false;
        $('.js-matter-result').hidden = true;
        try {
            const codes = await flashReadMatterInput();
            if (operation !== flash.operation) return;
            if (codes.info) {
                flashRecordInstalledFirmware('matter', codes.info);
            }
            const canvas = $('.js-matter-canvas');
            canvas.replaceChildren();
            let drawError = null;
            try {
                await loadScriptOnce('/vendor/qrcodejs-1.0.0/qrcode.min.js');
                if (operation !== flash.operation) return;
                new window.QRCode(canvas, {
                    text: codes.qr, width: 220, height: 220,
                    colorDark: '#000000', colorLight: '#ffffff',
                    correctLevel: window.QRCode.CorrectLevel.M
                });
            } catch (error) {
                // The manual code still works without the picture.
                if (operation !== flash.operation) return;
                console.warn('Matter QR code could not be drawn:', error);
                canvas.replaceChildren();
                drawError = error;
            }
            $('.js-matter-payload').textContent = codes.qr;
            $('.js-matter-manual').textContent = codes.manual;
            $('.js-matter-loading').hidden = true;
            $('.js-matter-result').hidden = false;
            track('matter_qr_read', drawError
                ? { result: 'failure', error_type: errorType(drawError) } : { result: 'success' });
            flashShowInstallNote('');
            flashComplete(drawError
                ? 'The QR code could not be drawn. Use the manual code to commission the device.'
                : 'Matter setup codes are ready. Use them to commission the device.', true);
        } catch (error) {
            if (operation !== flash.operation) return;
            console.warn('Matter setup code could not be read:', error);
            toast(error.message || 'The Matter setup code could not be read.');
            track('matter_qr_read', { result: 'failure', error_type: errorType(error) });
            return false;
        } finally {
            // A later request still uses these controls.
            if (flash.matterRead === read) {
                $('.js-matter-loading').hidden = true;
                buttons.forEach((button) => { button.disabled = false; });
                flashSyncControls();
            }
        }
    }

    async function flashShowMatterCodes() {
        if (flashIsBusy()) return;
        flash.operation += 1;
        $('.js-flash-improv-onboarding').hidden = true;
        $('.js-flash-matter-onboarding').hidden = false;
        flashSetStep('onboarding');
        flashSetState('onboarding', 'Waiting for Matter setup codes…');
        await flashReadMatterCodes();
    }

    function flashSettingsUrl(origin, nextUrl, includeTarget) {
        const destination = new URL('/tools/device-settings/', origin);
        if (!includeTarget || !nextUrl) return destination;
        try {
            const target = new URL(nextUrl, origin).searchParams.get('target');
            if (target) destination.searchParams.set('target', target);
        } catch (_error) {
            // Ignore malformed firmware responses instead of forwarding their URL.
        }
        return destination;
    }

    function flashDeviceSettingsUrl(frontend = '') {
        const activeFrontend = frontend || (flash.flow === 'wifi'
            ? flash.detectedFrontend
            : document.getElementById('flash-frontend')?.value);
        return flashSettingsUrl(
            location.origin,
            flash.nextUrl,
            activeFrontend !== 'matter'
        );
    }

    function flashSyncDeviceSettingsLinks(frontend = '') {
        const destination = flashDeviceSettingsUrl(frontend);
        $$('.js-flash-device-settings').forEach((link) => {
            link.href = destination.toString();
            link.hidden = !destination.searchParams.get('target');
        });
    }

    function flashComplete(message, keepOnboarding = false) {
        flashSyncDeviceSettingsLinks();
        if (!keepOnboarding) flashSetStep('review');
        flashSetState('complete', message);
        void flashCloseMode({ keepPort: true });
    }

    async function flashFail(error, portUnavailable = false) {
        const operation = flash.operation;
        console.warn('Web Serial operation failed:', error);
        flashShowProgress(false);
        flashReportUsbResult(error?.name === 'UnsupportedChipError' ? 'unsupported' : 'failure', error);
        flashReportWifiResult('failure', error);
        if (flashShouldReportInstallResult()) {
            flashReportResult(error?.name === 'UnsupportedChipError' ? 'unsupported' : 'failure', error);
        }
        const noBootloader = error?.name === 'BootloaderNotRespondingError';
        const portLost = ['UsbPortLostError', 'UsbResetLostError'].includes(error?.name);
        $('.js-flash-boot-steps').hidden = !noBootloader && !portUnavailable && error?.name !== 'UsbResetLostError';
        $('.js-flash-error-detail').textContent = portUnavailable && !portLost
            ? 'The selected port could not be opened. Close other programs that use it, or choose another port. Then put the board in boot mode and try again.'
            : noBootloader
            ? 'The board did not respond to the installer. Put it in boot mode, then try again.'
            : error?.message || 'The USB operation failed. Reconnect the board and try again.';
        flashSetStep('error');
        flashSetState('error', 'The operation was interrupted.');
        flashSyncControls();
        const closing = flashCloseMode({ keepPort: true });
        // A lost port cannot be opened again, so Try again must ask for one.
        if (portLost) {
            flash.port = null;
            flashReleaseUsb();
        }
        try {
            await flashWaitForClose(closing);
        } catch (closeError) {
            console.warn('USB cleanup failed:', closeError);
            if (operation === flash.operation) {
                $('.js-flash-error-detail').textContent += ' ' + closeError.message;
            }
        }
    }

    function flashRedactConsole(value, redactionState) {
        let output = '';
        for (const line of String(value).split(/(?<=\n)/)) {
            if (/\[\[\s*(?:secret|sensitive)\s*:(?:start|begin)\s*\]\]/i.test(line)) {
                redactionState.active = true;
                output += '\x1B[0m[sensitive output redacted]\x1B[0m\n';
                continue;
            }
            if (/\[\[\s*(?:secret|sensitive)\s*:(?:end|stop)\s*\]\]/i.test(line)) {
                redactionState.active = false;
                continue;
            }
            if (!redactionState.active) output += line;
        }
        return output;
    }

    function flashStripAnsi(value) {
        return String(value).replace(
            // eslint-disable-next-line no-control-regex -- strips ANSI terminal escape sequences.
            /\x1B(?:[@-_][0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1B\\))/g, ''
        );
    }

    function flashSanitizeConsole(value, redactionState) {
        return flashStripAnsi(flashRedactConsole(value, redactionState));
    }

    function flashAnsiFragment(html) {
        const template = document.createElement('template');
        // ansi_up escapes terminal text and emits only its own formatting markup.
        template.innerHTML = html;
        return template.content;
    }

    function flashAppendConsole(value) {
        const redactionState = { active: flash.consoleRedacting };
        const safe = flashRedactConsole(value, redactionState);
        flash.consoleRedacting = redactionState.active;
        if (!safe) return;
        const combinedLength = flash.consoleAnsiText.length + safe.length;
        flash.consoleAnsiText = flashLimitConsole(flash.consoleAnsiText, safe);
        const rebuild = flash.consoleAnsiText.length !== combinedLength;
        const output = $('.js-flash-console-output');
        if (!flash.ansiRenderer) {
            flash.consoleText = flashLimitConsole(flash.consoleText, flashStripAnsi(safe));
            if (output) output.textContent = flash.consoleText;
        } else if (rebuild) {
            flash.ansiRenderer = flashCreateAnsiRenderer();
            const fragment = flashAnsiFragment(
                flash.ansiRenderer.ansi_to_html(flash.consoleAnsiText)
            );
            flash.consoleText = flashLimitConsole('', fragment.textContent);
            if (output) output.replaceChildren(fragment);
        } else {
            const fragment = flashAnsiFragment(flash.ansiRenderer.ansi_to_html(safe));
            flash.consoleText = flashLimitConsole(flash.consoleText, fragment.textContent);
            if (output) output.append(fragment);
        }
        if (output) output.scrollTop = output.scrollHeight;
    }

    function flashLimitConsole(previous, next, limit = FLASH_CONSOLE_LIMIT) {
        return (String(previous || '') + String(next || '')).slice(-limit);
    }

    function flashSyncConsoleControls(connected) {
        const reset = $('.js-flash-console-reset');
        if (reset) reset.disabled = !connected;
    }

    function flashConsoleCanStream() {
        return Boolean(flash.port) && !flash.attempt && !flashIsBusy();
    }

    function flashSessionPanelVisible(step, connected) {
        return Boolean(connected) && step !== 'select';
    }

    function flashSyncUsbActions() {
        const consoleDetails = $('.js-flash-console');
        if (!consoleDetails) return;
        const connected = Boolean(flash.port);
        const visible = flashSessionPanelVisible(flash.step, connected);
        consoleDetails.hidden = !visible;
        if (!visible) consoleDetails.open = false;
    }

    async function flashToggleConsole(open) {
        if (!open) {
            if (flash.mode === 'console') await flashCloseMode({ keepPort: true });
            return;
        }
        if (!flashConsoleCanStream()) {
            flashSyncConsoleControls(false);
            return;
        }
        if (flash.mode === 'console') return;
        flashSyncConsoleControls(false);
        if (!flash.port) {
            try {
                const port = await navigator.serial.requestPort();
                flashActivateUsb(port);
            } catch (error) {
                if (error?.name !== 'NotFoundError') await flashFail(error);
                $('.js-flash-console').open = false;
                return;
            }
        }
        // Stop waiting for new firmware, which would close the console again.
        const operation = ++flash.operation;
        try {
            await flashOpenPort('console');
        } catch (error) {
            if (operation === flash.operation) await flashFail(error);
            $('.js-flash-console').open = false;
            return;
        }
        flash.consoleOpen = true;
        flashSyncConsoleControls(true);
        const { port } = flash;
        try {
            while (flash.consoleOpen && flash.port === port && port.readable) {
                if (!await flashStreamConsole(port.readable.getReader())) break;
                flashAppendConsole(FLASH_LOST_OUTPUT_NOTE);
                await flashDelay(FLASH_READ_RETRY_MS);
            }
        } catch (_error) {
            if (flash.consoleOpen && flash.port === port) flashAppendConsole('\n[serial connection closed]\n');
        } finally {
            if (flash.port === port && flash.mode === 'console' && flash.consoleOpen) {
                await flashCloseMode({ keepPort: true });
            }
        }
    }

    // Resolves to true when the browser replaced the stream and reading can continue.
    async function flashStreamConsole(reader) {
        flash.reader = reader;
        const decoder = new TextDecoder();
        try {
            while (flash.consoleOpen) {
                const result = await reader.read();
                if (result.done) return false;
                flashAppendConsole(decoder.decode(result.value, { stream: true }));
            }
            return false;
        } catch (error) {
            if (!FLASH_RECOVERABLE_READ_ERRORS.has(error?.name)) throw error;
            return true;
        } finally {
            if (flash.reader === reader) flash.reader = null;
            try { reader.releaseLock(); } catch (_error) { /* already released */ }
        }
    }

    function flashDownloadConsole() {
        const url = URL.createObjectURL(new Blob([flash.consoleText], { type: 'text/plain' }));
        const link = document.createElement('a');
        link.href = url;
        link.download = 'espectre-serial.log';
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 0);
    }

    function flashSyncConsoleFullscreen() {
        const consoleBody = $('.flash-console-body');
        const button = $('.js-flash-console-fullscreen');
        if (!consoleBody || !button) return;
        const active = document.fullscreenElement === consoleBody;
        button.setAttribute('aria-pressed', String(active));
        button.textContent = active ? 'Exit full screen' : 'Full screen';
    }

    async function flashToggleConsoleFullscreen() {
        const consoleBody = $('.flash-console-body');
        if (!consoleBody?.requestFullscreen || !document.exitFullscreen) return;
        try {
            if (document.fullscreenElement === consoleBody) {
                await document.exitFullscreen();
            } else {
                await consoleBody.requestFullscreen();
            }
        } catch (error) {
            console.warn('Serial console full screen failed:', error);
            toast('The browser could not open the serial console in full screen.');
        }
    }

    async function flashCleanup(reportCancelled = true) {
        flashSyncActivity('ready');
        const operation = ++flash.operation;
        flashShowProgress(false);
        if (reportCancelled && !flash.resultReported && flash.attempt) flashReportResult('cancelled');
        flashReportUsbResult('cancelled');
        flashReportWifiResult('cancelled');
        flash.consoleOpen = false;
        const password = $('.js-flash-wifi-password');
        if (password) password.value = '';
        await flashCloseMode({ keepPort: false });
        if (operation !== flash.operation) return;
        flash.selectedArtifact = null;
        flash.selectedUpdateArtifact = null;
        flash.currentInfo = null;
        flash.detectedFrontend = '';
        flash.installChoice = 'change';
        flash.nextUrl = '';
        flash.attempt = null;
        flash.flow = 'flash';
    }

    function flashResetUi() {
        flashSyncActivity('ready');
        flashCloseEraseDialog(false);
        flash.flowDialogReturnFocus = null;
        const password = $('.js-flash-wifi-password');
        const ssid = $('.js-flash-wifi-ssid');
        const matterResult = $('.js-matter-result');
        if (password) password.value = '';
        if (ssid) ssid.value = '';
        if (matterResult) matterResult.hidden = true;
        flashSetStep('select');
        flashSetFlow('flash');
    }

    async function flashStartOver() {
        flashShowInstallNote('');
        flashResetUi();
        const cleanup = flashCleanup();
        const { operation } = flash;
        await cleanup;
        // The user can already have started another session.
        if (operation !== flash.operation) return;
        flash.resultReported = false;
        await flashRefresh();
    }

    function flashIsCritical() {
        return Boolean(flash.attempt) || FLASH_CRITICAL_STATES.has(flash.state);
    }

    function flashIsBusy() {
        return flashIsCritical() || FLASH_TRANSITION_STATES.has(flash.state);
    }

    function flashRouteLeave() {
        if (flashIsCritical()) {
            toast('Wait until the board has finished writing before leaving this page.');
            return false;
        }
        flashShowInstallNote('');
        flashResetUi();
        void flashCleanup();
        return true;
    }

    function flashSyncControls() {
        const unsupported = !browserSupport.flash;
        const busy = flashIsBusy();
        const connect = $('.js-flash-connect');
        if (connect) connect.disabled = unsupported || busy || !flash.availableArtifacts?.length;
        const configureWifi = $('.js-flash-configure-wifi');
        if (configureWifi) {
            configureWifi.disabled = unsupported || busy
                || flash.detectedFrontend === 'matter'
                || flashIsMicroFirmware(flash.currentInfo)
                || !flash.currentInfo;
        }
        const matterCodes = $('.js-flash-show-matter');
        if (matterCodes) matterCodes.disabled = unsupported || busy || !flash.port;
        flashSyncUsbActions();
        ['flash-frontend', 'flash-channel'].forEach((id) => {
            const control = document.getElementById(id);
            if (control) control.disabled = busy;
        });
        ['.js-flash-force-erase'].forEach((selector) => {
            const control = $(selector);
            if (control) control.disabled = busy;
        });
        $$('.flash-frontend-choice').forEach((control) => {
            control.disabled = busy
                || !flashFrontendSupportsChip(control.dataset.frontend, flash.detectedChip);
        });
        if (flash.installMenus.current) flashSyncInstallActions();
    }

    async function flashHandleFirmwareSelection(id, selection) {
        track('firmware_selection', {
            selection_type: selection,
            frontend: document.getElementById('flash-frontend').value,
            channel: document.getElementById('flash-channel').value
        });
        return flashApplySelection(id);
    }

    async function flashApplySelection(id) {
        const reviewing = Boolean(flash.detectedChip && flash.port);
        const refreshed = await flashRefresh({ reviewing });
        if (!refreshed || !reviewing) return refreshed;
        if (id === 'flash-frontend') {
            flash.installChoice = document.getElementById(id).value === flash.detectedFrontend
                && flashFrontendSupportsChip(flash.detectedFrontend, flash.detectedChip)
                ? 'update'
                : 'change';
        }
        const updateUnavailable = flash.installChoice === 'update'
            && !flashFrontendSupportsChip(flash.detectedFrontend, flash.detectedChip);
        return flashSyncInstallChoice({
            chooseAlternative: flash.installChoice === 'change' || updateUnavailable
        });
    }

    // A deployment removes the images of the previous build. A page opened before it
    // still holds the old catalog, so read the channel again before every installation.
    // Resolves to null when the installation cannot continue.
    async function flashPrepareInstall(kind, channel) {
        const operation = ++flash.operation;
        const shownVersion = flash.manifests[channel].version;
        flashSetState('detecting');
        flashSyncControls();
        // A toast would stay on screen after the check. Restoring the review resets this label.
        flash.installMenus[kind].label.textContent = 'Checking version…';
        let manifest;
        try {
            manifest = await flashWithTimeout(flashFetchManifest(channel), FLASH_CATALOG_TIMEOUT_MS, () =>
                new DOMException('The firmware catalog did not respond.', 'TimeoutError'));
            flashManifestFrontends(manifest);
        } catch (error) {
            if (operation !== flash.operation) return null;
            // Images come from the same server, and the cached catalog may list
            // missing files. Keep the review so the user can try again.
            console.warn('Firmware catalog could not be checked:', error);
            flashReportCatalogFailure(channel, error);
            flashSyncInstallChoice();
            toast('Could not check the latest firmware version. Nothing was installed. Try again.');
            return null;
        }
        if (operation !== flash.operation) return null;
        flash.manifests[channel] = manifest;
        const channelChanged = flash.loadedChannel !== channel;
        document.getElementById('flash-channel').value = channel;
        const ready = channelChanged
            ? await flashHandleFirmwareSelection('flash-channel', 'channel')
            : await flashApplySelection('flash-channel');
        return ready ? { versionChanged: manifest.version !== shownVersion } : null;
    }

    async function flashInstallReviewed({ versionChanged }) {
        // Never install a version the user has not seen.
        if (versionChanged) {
            toast('Version ' + flash.targetVersion + ' is now available. Nothing was installed. Start again to install it.');
            return;
        }
        await flashInstall();
    }

    function flashNotifyFirmwareUnavailable() {
        toast('This firmware is no longer available for your board. Choose another firmware type or channel.');
    }

    async function flashInstallCurrent(channel) {
        if (flash.attempt || flashIsBusy() || !flashChannelAvailable(channel)) return;
        flash.installMenus.current.root.open = false;
        const review = await flashPrepareInstall('current', channel);
        if (!review) return;
        flash.installChoice = 'update';
        document.getElementById('flash-frontend').value = flash.detectedFrontend;
        if (!flashSyncInstallChoice()) return;
        if (flash.installChoice !== 'update') {
            flashNotifyFirmwareUnavailable();
            return;
        }
        await flashInstallReviewed(review);
    }

    async function flashInstallChange(channel) {
        if (flash.attempt || flashIsBusy() || !flashChannelAvailable(channel)) return;
        const frontendSelect = document.getElementById('flash-frontend');
        const target = frontendSelect.value;
        flash.installMenus.change.root.open = false;
        const review = await flashPrepareInstall('change', channel);
        if (!review) return;
        if (!flashFrontendSupportsChip(target, flash.detectedChip)) {
            flashNotifyFirmwareUnavailable();
            return;
        }
        frontendSelect.value = target;
        flash.installChoice = 'change';
        if (!flashSyncInstallChoice()) return;
        await flashInstallReviewed(review);
    }

    function flashCloseFlowDialog() {
        const modal = $('.js-flash-flow-modal');
        if (!modal || modal.hidden) return;
        const returnFocus = flash.flowDialogReturnFocus;
        flash.flowDialogReturnFocus = null;
        flash.operation += 1;
        flashReportWifiResult('cancelled');
        $('.js-flash-wifi-password').value = '';
        $('.js-flash-wifi-ssid').value = '';
        const returnStep = flash.detectedChip && flash.port ? 'review' : 'select';
        flashSetStep(returnStep);
        flashSetState('restart');
        flashSyncControls();
        const operation = flash.operation;
        void flashWaitForClose(flashCloseMode({ keepPort: true })).then(() => {
            if (operation !== flash.operation) return;
            flashSetState(returnStep === 'review' ? 'review' : 'ready');
            flashSyncControls();
            if (returnFocus?.isConnected && route === 'tool-flash') returnFocus.focus();
        }).catch((error) => {
            if (operation === flash.operation) void flashFail(error);
        });
    }

    function flashCloseEraseDialog(confirmed = false) {
        const modal = $('.js-flash-erase-modal');
        if (!modal || modal.hidden) return;
        modal.hidden = true;
        syncModalOpenState();
        if (flash.eraseDialogReturnFocus?.isConnected) flash.eraseDialogReturnFocus.focus();
        flash.eraseDialogReturnFocus = null;
        const resolve = flash.eraseDialogResolve;
        flash.eraseDialogResolve = null;
        if (resolve) resolve(confirmed);
    }

    function flashConfirmEraseDialog(erase = true, espHomeUpdate = false, downgrade = false) {
        if (flash.eraseDialogResolve) flashCloseEraseDialog(false);
        const modal = $('.js-flash-erase-modal');
        const title = document.getElementById('flash-erase-modal-title');
        const description = $('.js-flash-erase-description');
        const confirm = $('.js-flash-erase-confirm');
        if (downgrade) {
            title.textContent = erase ? 'Erase data and downgrade?' : 'Downgrade firmware?';
            description.textContent = 'Replace ' + flash.currentInfo.version + ' with ' + flash.targetVersion
                + '? Older firmware may contain known vulnerabilities and may be unable to read saved settings.';
            confirm.textContent = erase ? 'Erase and downgrade' : 'Downgrade';
        } else {
            title.textContent = erase ? 'Erase device data?' : 'Install ESPHome?';
            description.textContent = erase
                ? (flash.installChoice === 'change' ? 'Changing firmware type requires a full erase.'
                    : 'This installation will erase the existing device data.')
                : 'This installation keeps the settings saved on your device.';
            confirm.textContent = erase ? 'Erase and install' : 'Install ESPHome';
        }
        document.getElementById('flash-erase-modal-warning').hidden = !erase && !espHomeUpdate;
        $('.js-flash-erase-warning').hidden = !erase;
        $('.js-flash-ha-warning').hidden = !espHomeUpdate;
        confirm.className = (erase || downgrade ? 'btn-danger' : 'btn-primary') + ' js-flash-erase-confirm';
        flash.eraseDialogReturnFocus = document.activeElement;
        modal.hidden = false;
        syncModalOpenState();
        document.getElementById('flash-erase-cancel').focus();
        return new Promise((resolve) => { flash.eraseDialogResolve = resolve; });
    }

    function flashBeforeUnload(event) {
        if (!flashIsCritical()) return;
        event.preventDefault();
        event.returnValue = '';
    }

    function flashLosePort(name) {
        // After writing, RESET or a new USB connection only starts the new firmware.
        const written = flash.attempt?.stage === 'reset';
        const starting = written || flash.startingOperation === flash.operation;
        if (starting) {
            flashShowInstallNote(flashInstallReason(document.getElementById('flash-frontend').value));
        }
        if (written) flashFinishInstall();
        const critical = flashIsCritical();
        flash.operation += 1;
        const error = flashPortError(name);
        flashReportUsbResult('failure', error);
        if (starting) flashReportWifiResult('cancelled');
        else flashReportWifiResult('failure', error);
        flash.consoleOpen = false;
        flash.transport?.setDeviceLostCallback(null);
        flash.improv?.close().catch(() => {});
        flash.improv = null;
        flash.transport = null;
        flash.loader = null;
        flash.reader = null;
        flash.opening = null;
        flash.closePromise = null;
        flash.mode = null;
        flash.port = null;
        flashReleaseUsb();
        flashSyncConsoleControls(false);
        if (critical || name === 'UsbResetLostError') {
            void flashFail(error);
            flash.attempt = null;
            flashSyncControls();
        } else {
            // Entering boot mode can drop the USB port. Keep the steps on
            // screen; Try again then asks for the port.
            const keepSteps = flash.step === 'error' && !$('.js-flash-boot-steps').hidden;
            if (!keepSteps) flashResetUi();
            flashSetState(keepSteps ? 'error' : 'ready');
            flashSyncControls();
            // RESET or a new USB connection starts the installed firmware.
            if (flash.installNote) {
                $('.js-flash-install-note').textContent =
                    'Firmware installed. Connect the device again to finish its setup.';
            } else toast('The USB device was disconnected. Reconnect it to continue.');
        }
    }

    function flashInit() {
        if (flash.initialized) return;
        flash.initialized = true;
        flash.installMenus.current = flashCreateChannelMenu(
            '.js-flash-current-install-slot', 'Reinstall firmware', flashInstallCurrent
        );
        flash.installMenus.change = flashCreateChannelMenu(
            '.js-flash-change-install-slot', 'Choose a firmware type', flashInstallChange
        );
        const selectionType = { 'flash-frontend': 'frontend', 'flash-channel': 'channel' };
        Object.entries(selectionType).forEach(([id, selection]) => {
            document.getElementById(id).addEventListener('change', () => {
                void flashHandleFirmwareSelection(id, selection);
            });
        });
        $('.js-flash-connect').addEventListener('click', () => { void flashContinueToDetection(); });
        $('.js-flash-configure-wifi').addEventListener('click', () => {
            void flashConfigureWifi(true);
        });
        $('.js-flash-show-matter').addEventListener('click', () => {
            void flashShowMatterCodes();
        });
        $('.js-flash-force-erase').addEventListener('change', flashSyncInstallActions);
        $$('.js-flash-erase-cancel').forEach((button) => {
            button.addEventListener('click', () => { flashCloseEraseDialog(false); });
        });
        $('.js-flash-erase-confirm').addEventListener('click', () => {
            flashCloseEraseDialog(true);
        });
        $('.js-flash-erase-modal').addEventListener('click', (event) => {
            if (event.target === event.currentTarget) flashCloseEraseDialog(false);
        });
        $$('.js-flash-flow-close').forEach((button) => {
            button.addEventListener('click', flashCloseFlowDialog);
        });
        $('.js-flash-flow-modal').addEventListener('click', (event) => {
            if (event.target === event.currentTarget) flashCloseFlowDialog();
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && !$('.js-flash-erase-modal').hidden) {
                flashCloseEraseDialog(false);
            } else if (event.key === 'Escape' && !$('.js-flash-flow-modal').hidden) {
                flashCloseFlowDialog();
            }
        });
        $('.js-flash-wifi-form').addEventListener('submit', flashProvision);
        $('.js-flash-skip-onboarding').addEventListener('click', () => {
            if (!flash.wifiAttempt) flashBeginWifiTracking('prepare');
            flashReportWifiResult(flash.wifiAttempt.stage === 'provision' ? 'cancelled' : 'skipped');
            $('.js-flash-wifi-password').value = '';
            flashComplete(flash.flow === 'wifi'
                ? 'Wi-Fi settings were not changed.'
                : 'Firmware installed. Wi-Fi setup was left for later.');
        });
        $$('.js-flash-new-session').forEach((button) => {
            button.addEventListener('click', () => { void flashStartOver(); });
        });
        $('.js-flash-retry').addEventListener('click', () => {
            const inBootMode = !$('.js-flash-boot-steps').hidden;
            // Restarting this attempt would reset the board out of boot mode.
            if (inBootMode && FLASH_TRANSITION_STATES.has(flash.state)) return;
            if (flash.flow === 'wifi') void flashConfigureWifi(true);
            else void flashDetect(true, inBootMode);
        });
        const consoleDetails = $('.js-flash-console');
        consoleDetails.addEventListener('toggle', () => {
            void flashToggleConsole(consoleDetails.open);
        });
        $('.js-flash-console-reset').addEventListener('click', () => {
            flashResetDevice().catch((error) => { console.warn('The board could not be restarted:', error); });
        });
        $('.js-flash-console-clear').addEventListener('click', () => {
            flash.consoleText = '';
            flash.consoleAnsiText = '';
            flash.ansiRenderer = flashCreateAnsiRenderer();
            $('.js-flash-console-output').replaceChildren();
        });
        $('.js-flash-console-download').addEventListener('click', flashDownloadConsole);
        const fullscreen = $('.js-flash-console-fullscreen');
        fullscreen.hidden = !$('.flash-console-body').requestFullscreen || !document.exitFullscreen;
        fullscreen.addEventListener('click', () => { void flashToggleConsoleFullscreen(); });
        document.addEventListener('fullscreenchange', flashSyncConsoleFullscreen);
        $('.js-firmware-releases').addEventListener('click', () => {
            track('firmware_releases_open', { ...flashParams(), entry_point: 'flash' });
        });
        window.addEventListener('beforeunload', flashBeforeUnload);
        navigator.serial?.addEventListener('disconnect', (event) => {
            if (event.target !== flash.port) return;
            flashLosePort(flashLostPortName());
        });
        flashSetStep('select');
        flashSyncControls();
    }

    window.flashRouteLeave = flashRouteLeave;
    window.flashCleanup = flashCleanup;
    window.flashDisconnect = flashStartOver;
    window.ESPectreFlashCore = Object.freeze({
        programImage: flashProgramImage,
        beginInstallAttempt: flashBeginInstallAttempt,
        shouldReportInstallResult: flashShouldReportInstallResult,
        sanitizeConsole: flashSanitizeConsole,
        limitConsole: flashLimitConsole,
        settingsUrl: flashSettingsUrl,
        firmwareMatches: flashFirmwareMatches,
        frontendMatches: flashFrontendMatches,
        currentFrontend: flashCurrentFrontend,
        installedInfo: flashInstalledInfo,
        stageVisible: flashStageVisible,
        sessionPanelVisible: flashSessionPanelVisible,
        selectArtifact: flashSelectArtifact,
        hardResetLoader: flashHardResetLoader,
        serialIdentity: flashSerialIdentity,
        matterCodes: flashMatterCodes,
        appDescriptor: flashAppDescriptor,
        readInstalledFirmwareInfo: flashReadInstalledFirmwareInfo,
        espImageLength: flashEspImageLength,
        preservedParts: flashPreservedParts,
        syncModalOpenState: () => syncModalOpenState(),
        consoleLimit: FLASH_CONSOLE_LIMIT
    });
