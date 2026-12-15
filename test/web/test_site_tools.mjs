/*
 * ESPectre - Website tool contracts
 *
 * Copyright 2026 Francesco Pace <francescopace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { before, describe, it } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { crc32 } from 'node:zlib';
import { createHash, generateKeyPairSync, sign, constants } from 'node:crypto';
import { verifyCatalog, verifyArtifact, authenticateDownload } from '../../docs/web/assets/js/firmware-auth.mjs';
import { AnsiUp } from '../../docs/web/node_modules/ansi_up/ansi_up.js';
import { build } from '../../docs/web/node_modules/esbuild/lib/main.js';
import serialConfig from '../../docs/web/esbuild.config.mjs';
import { SERIAL_PACKET_HEADER, ImprovSerialMessageType, ImprovSerialCurrentState } from '../../docs/web/node_modules/@improv-wifi/serial-sdk/dist/const.js';
import { index, read, routeManifest, runAppShell, runSiteScript, toolContent } from './fixtures/site_test_helpers.mjs';
import { peer, result } from './fixtures/peer_discovery_fixture.mjs';

function loadFlashRuntime(globals = {}) {
    const window = {};
    const context = {
        window, URL, Set, Map, Object, String, Number, Math, RegExp,
        Promise, TextEncoder, TextDecoder, Uint8Array, Blob,
        setTimeout, clearTimeout, setInterval, clearInterval, console,
        ...globals,
    };
    vm.createContext(context);
    runSiteScript('docs/web/assets/js/flash-tool.js', context);
    context.flashState = vm.runInContext('flash', context);
    return context;
}

function loadFlashCore(globals = {}) {
    return loadFlashRuntime(globals).window.ESPectreFlashCore;
}

describe('tool reliability analytics', () => {
    const errorType = (error) => error.code || error.name;

    for (const failedStage of ['download', 'erase', 'write', 'reset', 'onboarding', null]) {
        it(`reports one install outcome with its stage (${failedStage || 'success'})`, async () => {
            const events = [];
            const nodes = new Map();
            const node = (selector) => {
                if (!nodes.has(selector)) nodes.set(selector, { value: 'native', checked: false });
                return nodes.get(selector);
            };
            const failAt = (stage) => {
                if (stage === failedStage) throw Object.assign(new Error('private device details'), { name: 'NetworkError' });
            };
            const context = loadFlashRuntime({
                $: node, document: { getElementById: node }, errorType,
                track: (name, params) => events.push({ name, params }),
                console: { warn() {} }
            });
            Object.assign(context.flashState, {
                port: {}, mode: 'loader', requiresErase: true, targetVersion: '3.0.0-rc3',
                loader: { eraseFlash: async () => failAt('erase'), writeFlash: async () => failAt('write') }
            });
            Object.assign(context, {
                flashConfirmEraseDialog: async () => true,
                flashShowProgress() {}, flashSetState() {}, flashSetStep() {},
                flashSetProgress() {}, flashSyncControls() {},
                flashDownloadFirmware: async () => { failAt('download'); return { factory: new Uint8Array(8) }; },
                flashHardResetLoader: async () => failAt('reset'),
                flashCloseMode: async () => {}, flashWaitForClose: async (promise) => promise,
                flashRecordInstalledFirmware() {},
                flashPostInstall: async () => failAt('onboarding')
            });
            await context.flashInstall();
            const results = events.filter((event) => event.name === 'firmware_install_result');
            assert.equal(events.filter((event) => event.name === 'firmware_install_start').length, 1);
            assert.equal(results.length, 1);
            const result = results[0].params;
            const failed = failedStage && failedStage !== 'onboarding';
            assert.equal(result.result, failed ? 'failure' : 'success');
            assert.equal(result.stage, failed ? failedStage : 'reset');
            assert.equal(result.firmware_version, '3.0.0-rc3');
            assert.ok(result.duration_ms >= 0);
            assert.equal(result.error_type, failed ? 'NetworkError' : undefined);
            assert.doesNotMatch(JSON.stringify(events), /private device/);
        });
    }

    it('reports chooser cancellation separately without an install result', async () => {
        const events = [];
        const context = loadFlashRuntime({
            $: () => ({}), document: { getElementById: () => ({ value: 'native' }) },
            browserSupport: { flash: true }, errorType, toast() {},
            navigator: { serial: { requestPort: async () => { throw Object.assign(new Error(), { name: 'NotFoundError' }); } } },
            track: (name, params) => events.push({ name, params })
        });
        Object.assign(context, {
            flashSetFlow() {}, flashNotifyTransition() {}, flashReportUsbStep() {},
            flashLoadHeadless: async () => ({}), flashCleanup: async () => {},
            flashSetStep() {}, flashSetState() {}, flashSyncControls() {}
        });
        await context.flashDetect();
        assert.deepEqual(events.map((event) => event.name), ['firmware_installer_open', 'firmware_usb_result']);
        assert.equal(events[1].params.result, 'cancelled');
        assert.equal(events[1].params.stage, 'port_selection');
        context.flashReportUsbResult('failure');
        assert.equal(events.length, 2);
    });

    it('reports Wi-Fi retries and ignores a completion after cancellation', async () => {
        const events = [];
        const fields = new Map();
        const field = (selector) => {
            if (!fields.has(selector)) fields.set(selector, { value: 'private-value' });
            return fields.get(selector);
        };
        const context = loadFlashRuntime({
            $: field, document: { getElementById: () => ({ value: 'native' }) },
            errorType, toast() {}, console: { warn() {} },
            track: (name, params) => events.push({ name, params })
        });
        Object.assign(context, { flashSetState() {}, flashComplete() {} });
        context.flashState.improv = { provision: async () => { throw Object.assign(new Error('secret'), { name: 'NetworkError' }); } };
        await context.flashProvision({ preventDefault() {} });
        assert.equal(events.at(-1).params.result, 'failure');
        context.flashState.improv.provision = async () => {};
        await context.flashProvision({ preventDefault() {} });
        assert.equal(events.at(-1).params.result, 'success');
        let finish;
        context.flashState.improv.provision = () => new Promise((resolve) => { finish = resolve; });
        field('.js-flash-wifi-ssid').value = 'private-value';
        const pending = context.flashProvision({ preventDefault() {} });
        context.flashReportWifiResult('cancelled');
        context.flashState.operation += 1;
        finish();
        await pending;
        assert.deepEqual(events.map((event) => event.params.result), ['failure', 'success', 'cancelled']);
        assert.ok(events.every((event) => event.name === 'wifi_provision_result'));
        assert.doesNotMatch(JSON.stringify(events), /secret|private-value/);
    });

    for (const outcome of ['empty', 'failure', 'cancelled']) {
        it(`finishes target discovery exactly once (${outcome})`, async () => {
            const events = [];
            let finish;
            const context = vm.createContext({
                Date, errorType, $$: () => [], activeToolName: () => 'game',
                track: (name, params) => events.push({ name, params })
            });
            runSiteScript('docs/web/assets/js/direct-discovery.js', context);
            vm.runInContext('let directDiscoveryGeneration = 0; let directDiscoveryClient = null;', context);
            Object.assign(context, {
                setDirectConnectionHelp() {}, setDirectConnectionStatus() {},
                localNetworkAccessState: async () => 'denied',
                queryLocalPeers: async () => {
                    if (outcome === 'failure') throw Object.assign(new Error('private network'), { code: 'connection_failed' });
                    if (outcome === 'cancelled') await new Promise((resolve) => { finish = resolve; });
                    return { devices: [], truncated: false };
                }
            });
            const pending = context.resolveDiscoveredTarget({ search: 'private-name' }, {});
            if (outcome === 'cancelled') {
                context.cancelDirectDiscovery();
                finish();
                await pending;
            } else await assert.rejects(pending);
            assert.deepEqual(events.map((event) => event.params.result), ['attempt', outcome]);
            assert.equal(events[1].params.method, 'target');
            assert.ok(events[1].params.duration_ms >= 0);
            assert.equal(events[1].params.network_permission, outcome === 'failure' ? 'denied' : undefined);
            assert.doesNotMatch(JSON.stringify(events), /private-name|private network/);
        });
    }

    it('loads shared scripts on the first tool visit and requests only the active tool extras', async () => {
        const source = read('docs/web/assets/js/app.js');
        const template = index.match(/<template id="device-tool-scripts">([\s\S]*?)<\/template>/)[1];
        const shared = [...template.matchAll(/<script src="([^"]+)"/g)].map(([, src]) => src);
        const extras = new Map([...index.matchAll(/<main\b[^>]*data-page="([^"]+)"[^>]*data-script-src="([^"]+)"/g)]
            .map(([, page, src]) => [page, src]));
        const shell = index.replace(template, '');
        for (const src of [...shared, ...extras.values()]) {
            assert.ok(!shell.includes(`<script src="${src}"`), `${src} must stay off the initial load path`);
        }
        const requests = [];
        const context = vm.createContext({
            deviceToolsReady: false,
            $: selector => selector === '#device-tool-scripts'
                ? { content: { querySelectorAll: () => shared.map(src => ({ getAttribute: () => src })) } }
                : { dataset: { scriptSrc: extras.get(selector.match(/data-page="([^"]+)"/)[1]) } },
            loadScriptOnce: async src => { requests.push(src); },
        });
        vm.runInContext(source.slice(source.indexOf('    const toolInitializers ='), source.indexOf('    async function ensureActiveToolScripts(')), context);
        await context.loadToolScript('home');
        await context.loadToolScript('tools');
        assert.deepEqual(requests, []);
        await context.loadToolScript('tool-monitor');
        assert.ok(shared.length && extras.has('tool-monitor'));
        assert.deepEqual(requests.splice(0), [...shared, extras.get('tool-monitor')]);
        await context.loadToolScript('tool-flash');
        assert.ok(extras.has('tool-flash'));
        assert.deepEqual(requests, [extras.get('tool-flash')]);
    });

    it('reports lazy-script and initializer failures while allowing a retry', async () => {
        const source = read('docs/web/assets/js/app.js');
        const container = { dataset: {} };
        const window = { ESPectreRouteManifest: routeManifest };
        runSiteScript('docs/web/assets/js/route-registry.js', vm.createContext({ window, URL }));
        const routeRegistry = window.ESPectreRoutes;
        const path = routeRegistry.get('tool-game').staticPath;
        const context = vm.createContext({
            window, errorType, conn: {}, demoSysinfoSnapshot: null,
            deviceToolsReady: true, console: { warn() {} },
            $: selector => selector.includes('.js-static-content') ? container
                : { dataset: { scriptSrc: '/assets/js/game-tool.js' } },
            toolNameForRoute: () => 'game',
            routeRegistry, location: new URL(path, routeRegistry.siteOrigin),
            navigateToRoute: (route) => { context.destination = route; },
            fetch: async () => ({ ok: true, text: async () => toolContent.game }),
            loadScriptOnce: async () => { throw new TypeError('private URL'); },
            cfgRefreshDevice: async () => { context.refreshes += 1; },
            refreshes: 0,
            events: []
        });
        vm.runInContext('const track = (name, params) => events.push({ name, params });', context);
        const start = source.indexOf('    const staticContentCache =');
        const end = source.indexOf('    /*', source.indexOf('    function interceptCanonicalLinks('));
        vm.runInContext(source.slice(start, end), context);
        assert.equal(await context.prepareRouteContent('tool-game'), false);

        const click = (markup) => {
            const href = markup.match(/href="([^"]+)"/)[1];
            assert.equal(href, path);
            const link = { getAttribute: () => href, hasAttribute: name => markup.includes(name) };
            let prevented = false;
            context.interceptCanonicalLinks({
                button: 0, target: { closest: () => link }, preventDefault() { prevented = true; }
            });
            return prevented;
        };
        const fallback = container.innerHTML.match(/<a\b[^>]*>/)[0];
        assert.equal(click(fallback), false, 'The browser must follow the standalone link');
        assert.equal(context.destination, undefined);
        assert.equal(click(`<a href="${path}">`), true, 'Ordinary tool links stay in the SPA');
        assert.equal(context.destination, 'tool-game');

        assert.equal(vm.runInContext("initializedToolRoutes.has('tool-game')", context), false);
        assert.equal(context.events.at(-1).params.stage, 'script');
        context.loadScriptOnce = async () => {};
        await assert.rejects(context.prepareRouteContent('tool-game'));
        assert.equal(context.events.at(-1).params.stage, 'initialization');
        context.window.gameInit = () => {};
        assert.equal(context.refreshes, 0, 'A page that failed to load does not refresh the device');
        assert.equal(await context.prepareRouteContent('tool-game'), true);
        assert.equal(context.events.length, 2);
        assert.ok(vm.runInContext("initializedToolRoutes.has('tool-game')", context));
        // A page that loads after the device connected missed its snapshots.
        assert.equal(context.refreshes, 1);
        assert.equal(await context.prepareRouteContent('tool-game'), true);
        assert.equal(context.refreshes, 1);
        assert.doesNotMatch(JSON.stringify(context.events), /private URL|game-tool\.js/);
    });
});

describe('Demo game controls', () => {
    function loadGame({ monitorFirst = false, random = () => 0.1 } = {}) {
        const element = () => Object.assign(new EventTarget(), {
            dataset: {}, style: {}, classList: { toggle() {} },
            setAttribute(name, value) { this[name] = value; },
            focus() { context.document.activeElement = this; },
            setPointerCapture(id) { this.capture = id; },
            hasPointerCapture(id) { return this.capture === id; },
        });
        const nodes = new Map();
        const $ = selector => {
            if (!nodes.has(selector)) nodes.set(selector, element());
            return nodes.get(selector);
        };
        const canvas = $('.js-game-canvas');
        const bounds = { width: 800, height: 320 };
        const images = [];
        const crops = [];
        const gradient = () => ({ addColorStop() {} });
        const drawing = {
            setTransform() {}, clearRect() {}, fillRect() {}, createLinearGradient: gradient,
            createRadialGradient: gradient, save() {}, restore() {}, rotate() {}, translate() {},
            moveTo() {}, lineTo() {}, arc() {}, arcTo() {}, ellipse() {}, beginPath() {},
            closePath() {}, stroke() {}, fill() {}, fillText() {},
            drawImage(image, ...args) {
                assert.ok(args.every(Number.isFinite));
                if (args.length === 8) crops.push(args);
            },
        };
        canvas.getBoundingClientRect = () => bounds;
        canvas.getContext = () => drawing;
        const slider = element();
        const fullscreen = $('.js-game-fullscreen-threshold');
        fullscreen.getBoundingClientRect = () => ({ bottom: 200, height: 100 });
        const frames = new Map();
        const timers = new Map();
        const events = [];
        let now = 0, id = 0;
        function advance(ms) {
            now += ms;
            for (const [key, { callback, due }] of [...timers]) {
                if (due <= now && timers.delete(key)) callback();
            }
            for (const [key, frame] of [...frames]) if (frames.delete(key)) frame(now);
        }
        const context = vm.createContext({
            window: new EventTarget(), document: new EventTarget(),
            Image: class extends EventTarget { constructor() { super(); images.push(this); } },
            HTMLElement: class {}, customElements: { get: () => true },
            $, $$: () => [], Math: Object.assign(Object.create(Math), { random }),
            performance: { now: () => now },
            setTimeout(callback, ms) { timers.set(++id, { callback, due: now + ms }); return id; },
            clearTimeout: key => timers.delete(key),
            requestAnimationFrame(callback) { frames.set(++id, callback); return id; },
            cancelAnimationFrame: key => frames.delete(key),
            track: (event, data) => events.push({ event, ...data }),
        });
        runSiteScript('docs/web/assets/js/device-session.js', context);
        context.document.getElementById = id => id === 'sense-threshold' ? element() : null;
        if (monitorFirst) context.bindThresholdControls();
        context.document.getElementById = id => id === 'game-threshold' ? slider : null;
        context.$$ = selector => selector === '.js-game-fullscreen-threshold' ? [fullscreen] : [];
        vm.runInContext("route = 'tool-game'; conn.mode = 'demo'; conn.movement = 0.6", context);
        runSiteScript('docs/web/assets/js/game-tool.js', context);
        Object.assign(context.window, {
            gameSetFlight: context.gameSetFlight, gameSensingActive: context.gameSensingActive,
            gameStartPreview: context.gameStartPreview
        });
        context.gameInit();
        const state = vm.runInContext(
            '({ game, conn, delay: GAME_START_DELAY_MS, orbPoints: GAME_ORB_POINTS })', context);
        return { ...state, canvas, context, slider, fullscreen, $, events, images, bounds, crops, advance, frames, timers };
    }

    for (const monitorFirst of [false, true]) {
        it(`applies both flight sliders when opened ${monitorFirst ? 'after Monitor' : 'directly'}`, () => {
            const { game, slider, fullscreen } = loadGame({ monitorFirst });
            game.phase = 'running';
            slider.value = '0.8';
            slider.dispatchEvent(new Event('input'));
            assert.equal(game.flightActive, false);
            assert.equal(fullscreen.value, '0.8');
            fullscreen.value = '0.4';
            fullscreen.dispatchEvent(new Event('change'));
            assert.equal(game.flightActive, true);
            assert.equal(slider.value, '0.4');
        });
    }

    it('releases manual flight when the canvas or window loses focus before keyup', () => {
        const { canvas, context, game } = loadGame();
        game.phase = 'running';
        const keydown = key => canvas.dispatchEvent(Object.assign(new Event('keydown', { cancelable: true }), { key }));

        for (const [key, target] of [['ArrowUp', canvas], [' ', context.window]]) {
            assert.equal(keydown(key), false);
            assert.equal(game.flightActive, true);
            assert.equal(keydown('Tab'), true);
            target.dispatchEvent(new Event('blur'));
            assert.equal(game.manualFlight, false);
            assert.equal(game.flightActive, false);
            assert.equal(vm.runInContext('demoInputEnergy', context), 0);
        }

        canvas.dispatchEvent(new Event('pointerdown'));
        assert.equal(game.flightActive, true);
        canvas.dispatchEvent(new Event('pointercancel'));
        assert.equal(game.flightActive, false);
    });

    function installGameAudio(context) {
        const voices = [];
        class Parameter {
            setTargetAtTime(value) { this.value = value; }
            setValueAtTime(value) { this.value = value; }
            exponentialRampToValueAtTime(value) { this.value = value; }
            cancelScheduledValues() {}
        }
        context.window.AudioContext = class {
            get currentTime() { return context.performance.now() / 1000; }
            async resume() {
                if (!voices.length) throw new Error('Audio playback temporarily blocked');
            }
            createGain() { return { gain: new Parameter(), connect() {} }; }
            createOscillator() {
                const voice = {
                    frequency: new Parameter(),
                    connect(output) { this.output = output; },
                    start(time) { this.startAt = time; }, stop(time) { this.stopAt = time; },
                };
                voices.push(voice);
                return voice;
            }
        };
        return voices;
    }

    for (const phase of ['ready', 'running']) {
        it(`keeps flight audio muted across ${phase} frames until sound is enabled again`, () => {
            const { context, advance, delay, game, $, conn } = loadGame();
            const voices = installGameAudio(context);
            const sound = $('.js-game-sound');
            context.gameStart();
            if (phase === 'running') advance(delay);
            advance(50);
            assert.equal(game.phase, phase);
            assert.ok(game.flightActive);
            const motion = voices.find(voice => voice.stopAt === undefined);
            const gain = motion.output.gain;
            const active = gain.value;
            sound.dispatchEvent(new Event('click'));
            const muted = gain.value;
            assert.ok(muted < active);
            conn.movement = 1;
            context.gameOnTelemetry();
            for (let frame = 0; frame < 3; frame++) {
                advance(50);
                assert.equal(gain.value, muted);
            }
            sound.dispatchEvent(new Event('click'));
            advance(50);
            assert.ok(gain.value > muted);
        });
    }
});

describe('Monitor traffic source availability', () => {
    it('disables calibration in Demo and enables it on a connected Lightweight device that supports it', async () => {
        const runtime = loadDeviceHttpRuntime();
        const button = {};
        const panel = { dataset: { deviceCommand: 'recalibrate' }, querySelectorAll: () => [button] };
        runtime.context.document.getElementById = id => id === 'sense-detector' ? { value: 'lightweight' } : null;
        runtime.context.$$ = selector => selector === '[data-device-command]' ? [panel] : [];
        runtime.run("conn.mode = 'demo'; conn.status = 'connected'");
        runtime.context.syncSensingControls();
        assert.equal(panel.hidden, false);
        assert.equal(button.disabled, true);
        await runtime.context.beginCalibration();
        assert.equal(runtime.run('monitor.calibrating'), false);

        runtime.setClient({ connected: true });
        runtime.context.directCapabilitiesSnapshot({ operations: [{ name: 'recalibrate' }], resources: ['sensing'] });
        runtime.context.syncSensingControls();
        assert.equal(panel.hidden, false);
        assert.equal(button.disabled, false);
    });

    it('shows a sensing control only when the device accepts its field', () => {
        const runtime = loadDeviceHttpRuntime();
        const panels = ['threshold', 'detector', 'traffic_generator_mode'].map((field) => ({
            dataset: { deviceCommand: 'update_sensing', sensingField: field },
            hidden: false, querySelectorAll: () => []
        }));
        runtime.context.document.getElementById = () => null;
        runtime.context.$$ = (selector) => selector === '[data-device-command]' ? panels : [];
        runtime.run("conn.mode = 'direct'; conn.status = 'connected'");
        runtime.context.directCapabilitiesSnapshot({
            operations: [{ name: 'update_sensing', fields: ['traffic_generator_mode'] }], resources: ['sensing']
        });
        runtime.context.syncSensingControls();
        assert.deepEqual(panels.map((panel) => panel.hidden), [true, true, false]);

        // Firmware that lists no fields accepts them all.
        runtime.context.directCapabilitiesSnapshot({
            operations: [{ name: 'update_sensing' }], resources: ['sensing']
        });
        runtime.context.syncSensingControls();
        assert.deepEqual(panels.map((panel) => panel.hidden), [false, false, false]);
    });

    it('offers packet spacing only when advertised, for every traffic source', async () => {
        const runtime = loadDeviceHttpRuntime();
        const caps = { operations: [{ name: 'update_sensing' }], resources: ['sensing'] };
        assert.equal(runtime.context.directCapabilitiesSnapshot(caps).supports_csi_sample_spacing, false);
        caps.features = { csi_sample_spacing: true };
        assert.equal(runtime.context.directCapabilitiesSnapshot(caps).supports_csi_sample_spacing, true);

        const spacing = { value: 'half_slot', disabled: false };
        const panel = {
            dataset: { deviceCommand: 'update_sensing' },
            hidden: true, querySelectorAll: () => [spacing]
        };
        const generator = { value: 'ping', options: [] };
        const fields = { 'sense-generator-mode': generator, 'sense-sample-spacing': spacing };
        runtime.context.document.getElementById = (id) => fields[id] || null;
        runtime.context.$$ = (selector) => selector === '[data-device-command]' ? [panel] : [];
        runtime.run("conn.mode = 'demo'; conn.status = 'connected'");
        for (const mode of ['ping', 'dns', 'dns_tcp', 'wifi_raw', 'external']) {
            generator.value = mode;
            runtime.context.syncSensingControls();
            assert.equal(panel.hidden, false, mode);
            assert.equal(spacing.disabled, false, mode);
        }

        const requests = [];
        runtime.setClient({ connected: true, request: async (method, resource, params) => {
            requests.push({ method, resource, params });
            return { message: 'ok' };
        } });
        runtime.run("route = 'tool-monitor'; conn.mode = 'direct'");
        spacing.value = 'distinct';
        await runtime.context.monitorChangeSampleSpacing();
        assert.deepEqual(requests.map(({ method, resource }) => [method, resource]), [['patch', 'sensing']]);
        assert.deepEqual({ ...requests[0].params }, { csi_sample_spacing: 'distinct' });
    });

    it('disables wifi_raw on C6 and restores it when the connected chip changes', () => {
        const options = ['ping', 'dns', 'dns_tcp', 'wifi_raw', 'external'].map((value) => ({ value }));
        const context = vm.createContext({
            window: {}, HTMLElement: class {}, customElements: { get: () => true },
            document: { getElementById: (id) => id === 'sense-generator-mode' ? { options } : null },
        });
        runSiteScript('docs/web/assets/js/device-session.js', context);
        for (const chip of ['ESP32-C6', 'ESP32-C5', 'esp32c6', 'ESP32-S3', 'ESP32-C6', '']) {
            vm.runInContext(`conn.chip = ''; applyDeviceIdentity({ chip: ${JSON.stringify(chip)} });`, context);
            const unsupported = chip.toUpperCase().replaceAll('-', '') === 'ESP32C6';
            assert.equal(options[3].hidden, unsupported);
            assert.equal(options[3].disabled, unsupported);
            for (const option of [...options.slice(0, 3), options[4]]) {
                assert.ok(!option.hidden && !option.disabled);
            }
        }
    });
});

function flashReadFixture(contents) {
    const reads = [];
    const writes = [];
    const transport = {
        packets: [],
        flushInput() { this.packets = []; },
        getInfo: () => 'test',
        slipWriter: (packet) => packet,
        async read() {
            assert.ok(transport.packets.length, 'A read must have a pending protocol frame');
            return transport.packets.shift();
        },
        device: {
            writable: {
                getWriter: () => ({
                    async write(packet) {
                        writes.push(packet);
                        if (packet.length !== 24) return;
                        const view = new DataView(packet.buffer, packet.byteOffset);
                        const address = view.getUint32(8, true);
                        const size = view.getUint32(12, true);
                        const blockSize = view.getUint32(16, true);
                        assert.equal(view.getUint32(20, true), blockSize);
                        reads.push([address, size]);
                        // Command response, data frame, and stub's trailing digest.
                        const response = new Uint8Array(10);
                        response[0] = 1;
                        response[1] = packet[1];
                        const bytes = contents(address, size);
                        transport.packets.push(response);
                        for (let offset = 0; offset < bytes.length; offset += blockSize) {
                            transport.packets.push(bytes.slice(offset, offset + blockSize));
                        }
                        transport.packets.push(new Uint8Array(16));
                    },
                    releaseLock() {},
                    async abort() {},
                }),
            },
        },
    };
    const loader = new ESPLoader({
        transport, baudrate: 115200,
        terminal: { clean() {}, writeLine() {}, write() {} },
    });
    return { loader, transport, reads, writes, get packets() { return transport.packets; } };
}

function loadDeviceHttpRuntime({
    renderDiagnostics = false, renderDevice = false, renderSettings = false, renderSensing = false
} = {}) {
    let now = 0;
    let timerId = 0;
    const timers = new Map();
    const panel = { open: true };
    const context = vm.createContext({
        window: {}, HTMLElement: class {}, customElements: { get: () => true },
        URL, TextEncoder, console, AbortController,
        Option: class { constructor(text, value) { this.text = text; this.value = value; this.dataset = {}; } },
        Date: class extends Date { static now() { return now; } },
        document: { hidden: false, getElementById: () => null },
        $: (selector) => selector === '.device-live-diagnostics' ? panel : { hidden: false },
        setTimeout: (fn, ms) => { timers.set(++timerId, { fn, at: now + ms }); return timerId; },
        clearTimeout: (id) => timers.delete(id),
        setInterval: (fn, ms) => { timers.set(++timerId, { fn, at: now + ms, interval: ms }); return timerId; },
        clearInterval: (id) => timers.delete(id),
        toast() {}, track() {},
    });
    runSiteScript('docs/web/assets/js/espectre-direct.js', context);
    context.DirectProtocolClient = context.window.ESPectreDirectClient;
    for (const file of ['device-session', 'occupancy-comparison', 'motion-hit-limits', 'monitor-tool', 'configure-tool', 'direct-discovery']) {
        runSiteScript(`docs/web/assets/js/${file}.js`, context);
    }
    if (!renderDevice) context.applySysinfo = (snapshot) => context.evaluateConfigVerification(snapshot);
    if (!renderSensing) context.applySensingSnapshot = () => {};
    if (!renderSettings) {
        context.applyOtaStatus = () => {};
        context.renderWifiAccessPoints = () => {};
    }
    if (!renderDiagnostics) context.monitorStats = () => {};
    context.activeToolName = () => vm.runInContext("route === 'tool-configure' ? 'configure' : 'monitor'", context);
    const run = (code) => vm.runInContext(code, context);
    return {
        context, run, timers, panel,
        setClient(client) {
            context.testClient = client;
            run("directClient = testClient; conn.mode = 'direct'; conn.status = 'connected'; route = 'tool-configure'");
        },
        async nextTimer() {
            for (let i = 0; i < 20; i++) await Promise.resolve();
            const [id, timer] = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
            timers.delete(id);
            now = timer.at;
            if (timer.interval) timers.set(id, { ...timer, at: now + timer.interval });
            timer.fn();
            for (let i = 0; i < 20; i++) await Promise.resolve();
        },
    };
}

describe('Direct connection lifecycle', () => {
    function connection({ renderSettings = false } = {}) {
        const runtime = loadDeviceHttpRuntime({ renderDevice: true, renderSettings });
        const { context, run } = runtime;
        const target = peer();
        const requests = [];
        const applied = [];
        const state = { device: target };
        const render = context.applySysinfo;
        run("route = 'tool-monitor'");
        context.document.querySelector = () => null;
        Object.assign(context, {
            TextDecoder, $: () => null, $$: () => [],
            renderConnection() {}, showDirectConnectionCallout() {}, clearDirectConnectionCallout() {},
            setDeviceView() {}, rememberConnectionOrigin() {}, syncFirmwareUpdateNotice() {},
            resetMonitorSession() {}, resetMonitorLiveView() {}, otaClose() {},
            applySysinfo(snapshot) {
                if (snapshot.device_id) applied.push(snapshot.device_id);
                render(snapshot);
            },
            async fetch(url, { method, signal, body }) {
                const resource = new URL(url).pathname.split('/').at(-1);
                requests.push({ method, resource, data: body && JSON.parse(body) });
                if (resource === 'events') {
                    return { ok: true, body: new ReadableStream({ start(stream) { state.stream = stream; } }) };
                }
                if (resource === 'capabilities' && state.dropHandshake) {
                    state.stream.close();
                    return new Promise((_, reject) => signal.addEventListener('abort', () => reject(signal.reason)));
                }
                if (resource === 'device' && state.beforeDevice) await state.beforeDevice();
                if (method === 'POST' && ['checks', 'updates'].includes(resource)) {
                    if (resource === 'updates' && state.beforeUpdate) await state.beforeUpdate();
                    const accepted = resource === 'checks' || !state.updateBusy;
                    return { ok: accepted, status: accepted ? 202 : 409, text: async () => JSON.stringify({
                        accepted, code: accepted ? 'ok' : 'busy', message: ''
                    }) };
                }
                const data = {
                    capabilities: { protocol_version: '1.0', resources: state.ota ? ['ota'] : [], operations: [
                        { name: 'update_sensing', fields: ['enabled'] },
                        { name: 'update_mqtt' }
                    ] },
                    device: state.device,
                    ota: state.ota,
                    mqtt: method === 'GET' ? { configured: false, host: '' }
                        : { accepted: true, code: 'ok', message: '' },
                    sensing: method === 'GET' ? { enabled: false } : { accepted: true, code: 'ok', message: '' }
                };
                return { ok: true, text: async () => JSON.stringify(data[resource] || {}) };
            }
        });
        const connect = (selection = {}) => context.connectDirect({
            endpoint: target.addresses[0], deviceId: target.device_id, frontend: target.frontend, ...selection
        });
        const sendEvent = (name, data) => state.stream.enqueue(new TextEncoder().encode(
            `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`));
        return { ...runtime, state, requests, applied, connect, sendEvent, conn: run('conn') };
    }

    for (const mismatch of [{ device_id: 'abcdef0123456789' }, { frontend: 'matter' }, { device_id: '' }]) {
        it(`rejects a mismatched ${Object.keys(mismatch)[0]} before adopting SSE or starting sensing (${Object.values(mismatch)[0]})`, async () => {
            const f = connection();
            f.state.device = peer(mismatch);
            f.state.beforeDevice = async () => {
                f.sendEvent('device', f.state.device);
                await assert.rejects(f.run("directClient.request('patch', 'sensing', { enabled: true })"),
                    error => error.code === 'handshake_required');
            };
            await f.connect();
            assert.deepEqual(f.applied, []);
            assert.deepEqual(f.requests.map(r => r.resource), ['events', 'capabilities', 'device']);
            assert.equal(f.conn.status, 'disconnected');
            assert.equal(f.run('directClient'), null);
        });
    }

    it('pins an address-only connection to the verified device across reconnects', async () => {
        const f = connection();
        await f.connect({ deviceId: '', frontend: '' });
        assert.equal(f.conn.deviceId, f.state.device.device_id);
        assert.equal(f.requests.filter(r => r.resource === 'device').length, 1);
        assert.deepEqual(f.requests.at(-1), { method: 'PATCH', resource: 'sensing', data: { enabled: true } });
        f.state.stream.close();
        f.state.device = peer({ device_id: 'abcdef0123456789' });
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'disconnected');
        assert.equal(f.applied.includes(f.state.device.device_id), false);
        assert.equal(f.requests.at(-1).resource, 'device');
    });

    it('allows another connection after the event stream ends during the first handshake', async () => {
        const f = connection();
        f.state.dropHandshake = true;
        await f.connect();
        assert.equal(f.conn.status, 'disconnected');
        f.state.dropHandshake = false;
        await f.connect();
        assert.equal(f.conn.status, 'connected');
        f.sendEvent('device', peer({ device_id: 'abcdef0123456789' }));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'disconnected');
    });

    function control(properties = {}) {
        const classes = new Set();
        const attributes = new Map();
        return Object.assign(new EventTarget(), {
            dataset: {}, style: {}, children: [], classes, attributes, value: '',
            setAttribute(key, value) { attributes.set(key, value); },
            removeAttribute(key) { attributes.delete(key); },
            hasAttribute(key) { return attributes.has(key); },
            classList: {
                toggle(name, enabled) { if (enabled) classes.add(name); else classes.delete(name); },
                remove(name) { classes.delete(name); },
            },
            append(...items) { this.children.push(...items); },
            appendChild(item) { this.append(item); },
            replaceChildren(...items) { this.children = items; },
            focus() { this.focused = true; }, select() {},
        }, properties);
    }

    function discovery() {
        const f = connection();
        const { context, state } = f;
        const events = [];
        const notices = [];
        const input = control();
        const button = control();
        const panel = control();
        const help = control({ querySelector: () => control() });
        const status = control();
        const card = { querySelector: selector => ({
            '.js-direct-discovery': panel, '.js-direct-help': help, '.js-direct-status': status
        })[selector] };
        input.closest = button.closest = () => card;
        const controls = {
            '.js-direct-endpoint': input, '.js-direct-discover': button, '.js-direct-discovery': panel
        };
        context.document.querySelector = selector => controls[selector] || null;
        context.document.createElement = tagName => control({ tagName });
        context.window.ESPectreBrowserSupport = { localNetworkAccessState: () => state.permission || 'granted' };
        const fetchDevice = context.fetch;
        state.peers = result([state.device]);
        Object.assign(context, {
            URLSearchParams, navigator: {}, performance: { now: context.Date.now },
            crypto: { getRandomValues: bytes => bytes.fill(1) },
            location: new URL('https://espectre.dev/tools/monitor/#live'),
            sitePolicy: { directOriginKind: () => 'hosted' },
            browserSupport: { hostedDirect: 'targeted' },
            $$: selector => controls[selector] ? [controls[selector]] : [],
            track(name, params) { events.push({ name, ...params }); return true; },
            toast: message => notices.push(message), errorType: error => error.code || error.name,
            async fetch(url, options) {
                const { hostname, pathname } = new URL(url);
                if (pathname.endsWith('/devices')) {
                    if (state.beforeDiscovery) await state.beforeDiscovery();
                    return { ok: true, text: async () => JSON.stringify(state.peers) };
                }
                if (state.offline || (state.failLocal && hostname.endsWith('.local'))) throw new Error('Offline');
                return fetchDevice(url, options);
            },
        });
        const choices = () => panel.children.find(child => child.tagName === 'ul')
            ?.children.map(item => item.children[0]) || [];
        return { ...f, input, button, panel, help, status, events, notices, choices };
    }

    function session() {
        const f = loadDeviceHttpRuntime({ renderDevice: true, renderSensing: true });
        const { context, run } = f;
        const events = [];
        const destinations = [];
        const notices = [];
        const selectors = new Map();
        const fields = {};
        const add = (selector, node = control()) => {
            selectors.set(selector, [node]);
            return node;
        };
        const element = name => selectors.get('.js-' + name)?.[0];
        for (const name of [
            'conn-disconnected', 'conn-connecting', 'conn-connected', 'dropdown', 'dropdown-toggle', 'demo-tag',
            'transport-tag', 'needs-conn', 'has-conn', 'needs-live', 'has-live', 'live-energy', 'configure-onboarding',
            'configure-workspace', 'monitor-onboarding', 'monitor-workspace', 'connectivity-setup', 'device-edit-connectivity',
            'device-name', 'connection-device-name', 'device-banner-sub', 'configure-device-banner-sub', 'menu-frontend',
            'menu-chip', 'menu-device-id', 'menu-firmware', 'menu-frontend-row', 'menu-device-id-label', 'menu-firmware-label',
            'usb-port-note', 'disconnect', 'direct-chip', 'flash-chip', 'flash-requirement', 'configure-name-unavailable',
            'wifi-unavailable', 'mqtt-unavailable', 'energy-fill', 'motion-label', 'game-motion-fill', 'game-motion-gauge',
            'game-motion-threshold', 'game-threshold-value', 'game-fullscreen-threshold', 'sense-recalibrate'
        ]) add('.js-' + name);
        for (const surface of ['configure', 'monitor']) {
            for (const name of ['editor', 'display', 'trigger', 'input']) add('.js-' + surface + '-name-' + name);
        }
        for (const surface of ['wifi', 'mqtt']) {
            for (const suffix of ['', '-dot', '-text']) add('.js-' + surface + '-status' + suffix);
        }
        for (const id of ['sense-detector', 'sense-generator-mode', 'sense-motion-on', 'sense-motion-off',
            'sense-sample-spacing', 'sense-threshold', 'game-threshold']) fields[id] = control();
        fields['sense-generator-mode'].options = [{ value: 'wifi_raw' }];
        const label = control({ textContent: 'Initial' });
        add('.js-connect-direct', control({ querySelector: () => label }));
        add('[data-page="tool-configure"] .js-start-detection');
        const panel = add('[data-page="tool-monitor"] .device-view[data-device-view="live"]');
        const query = selector => selectors.get(selector)?.[0] || null;
        Object.assign(context.document, {
            body: control(), activeElement: null, querySelector: query, getElementById: id => fields[id] || null
        });
        Object.assign(context, {
            $: query, $$: selector => selectors.get(selector) || [],
            browserSupport: { flash: true, mobile: false }, routeRegistry: { has: name => routeManifest.routes.some(r => r.name === name) },
            requestAnimationFrame(fn) { fn(); return 1; }, cancelAnimationFrame() {},
            showDirectConnectionCallout() {}, clearDirectConnectionCallout() {}, syncConnectionCallout() {},
            track(name, params) { events.push({ name, ...params }); return true; },
            toast: message => notices.push(message), toolNameForRoute: name => name.replace('tool-', ''),
        });
        context.window.navigateToRoute = name => destinations.push(name);
        run("deviceToolsReady = true; route = 'tool-monitor'");
        return { ...f, conn: run('conn'), add, element, selectors, fields, events, notices, destinations, panel };
    }

    it('switches connection, setup, and firmware controls between disconnected, Direct, and USB sessions', () => {
        const { context, element, conn, setClient, run } = session();
        const client = { connected: false, close() { this.closed = true; } };
        context.renderConnection();
        assert.equal(element('conn-disconnected').hidden, false);
        assert.equal(element('has-live').hidden, true);
        assert.equal(element('transport-tag').hidden, true);
        setClient(client);
        context.setStatus('connecting');
        assert.equal(element('conn-connecting').hidden, false);
        assert.equal(element('connect-direct').attributes.get('aria-disabled'), 'true');
        client.connected = true;
        run('dropdownOpen = true');
        context.applySysinfo({ ...peer(), label: 'Hall', supports_device_config: true });
        context.setStatus('connected');
        assert.equal(element('dropdown-toggle').attributes.get('aria-expanded'), 'true');
        assert.equal(element('direct-chip').classes.has('ready'), true);
        assert.equal(element('connect-direct').disabled, false);
        assert.equal(element('configure-workspace').hidden, false);
        assert.equal(element('monitor-onboarding').hidden, true);
        assert.equal(element('menu-device-id').textContent, peer().device_id);
        assert.equal(element('connection-device-name').textContent, 'Hall');
        assert.equal(element('monitor-name-trigger').disabled, false);
        context.applySysinfo({ frontend: 'esphome', supports_device_config: false });
        assert.equal(element('configure-name-unavailable').hidden, false);
        assert.equal(element('configure-name-trigger').disabled, true);
        const stopped = [];
        context.beginConfigVerification('update_device', () => false, {}, 'device');
        Object.assign(context.window, {
            reportGameAbandon: reason => stopped.push(reason),
            gameReset: () => stopped.push('game'),
            thereminStop: () => stopped.push('theremin'),
        });
        context.disconnect();
        assert.equal(client.closed, true);
        assert.deepEqual(stopped, ['disconnect', 'game', 'theremin']);
        assert.equal(conn.status, 'disconnected');
        assert.equal(element('configure-workspace').hidden, true);
        assert.equal(element('dropdown-toggle').attributes.get('aria-expanded'), 'false');
        context.flash = { usbDialog: true };
        context.flashUsbIdentity = () => ({ deviceName: 'USB device', deviceId: '0001:0002' });
        context.window.flashDisconnect = () => { context.flash.usbDialog = false; };
        context.renderConnection();
        assert.equal(element('connection-device-name').textContent, 'USB device');
        assert.equal(element('menu-device-id').textContent, '0001:0002');
        assert.equal(element('usb-port-note').hidden, false);
        assert.equal(element('has-live').hidden, true);
        context.disconnect();
        assert.equal(context.flash.usbDialog, false);
        for (const mobile of [true, false]) {
            context.browserSupport = { mobile, flash: false };
            context.renderConnection();
            assert.ok(element('flash-requirement').classes.has('is-error'));
            assert.ok(element('flash-chip').classes.has('unavailable'));
        }
    });

    it('applies capability, Wi-Fi, and MQTT updates without erasing unrelated settings', () => {
        const { context, add, fields, element, setClient, events } = session();
        setClient({ connected: true });
        const wifi = add('[data-capability]', control({ dataset: { capability: 'supports_wifi_status' } }));
        const unavailable = add('[data-capability-unavailable]', control({ dataset: { capabilityUnavailable: 'supports_wifi_status' } }));
        const any = add('[data-capability-any]', control({ dataset: { capabilityAny: 'supports_wifi_status supports_mqtt_config' } }));
        fields['cfg-ssid'] = control({ tagName: 'INPUT' });
        fields['cfg-bssid'] = control({ options: [], add(option) { this.options.push(option); } });
        for (const id of ['cfg-channel', 'cfg-wifi-band', 'cfg-wifi-phy', 'cfg-access-point']) fields[id] = control();
        const operations = ['set_wifi_bssid', 'clear_wifi_bssid', 'scan_wifi'].map(name => ({ name }));
        assert.equal(context.directCapabilitiesSnapshot({ operations }).supports_wifi_bssid, true);
        assert.equal(context.directCapabilitiesSnapshot({ operations: operations.slice(0, 2) }).supports_wifi_bssid, false);
        context.applySysinfo({ ...peer(), supports_wifi_status: false, supports_mqtt_config: false, mqtt_configured: false });
        assert.equal(wifi.hidden, true);
        assert.equal(unavailable.hidden, false);
        assert.equal(any.hidden, true);
        assert.equal(element('mqtt-status').dataset.state, 'not-configured');
        context.applySysinfo({ ...peer(), supports_wifi_status: true, csi_profile: 'vht20', mqtt_connected: false });
        assert.equal(wifi.hidden, false);
        assert.equal(unavailable.hidden, true);
        assert.equal(any.hidden, false);
        assert.equal(element('mqtt-status').dataset.state, 'disconnected');
        assert.equal(events.filter(event => event.name === 'device_profile').length, 1);
        context.ingestDirectEvent('wifi', { connected: true, ssid: 'Lab', band: '2g', channel: 6,
            bssid: '11:22:33:44:55:66', pinned_bssid: 'aa:bb:cc:dd:ee:ff' });
        context.ingestDirectEvent('health', { mqtt_connected: true });
        assert.equal(element('wifi-status').dataset.state, 'connected');
        assert.equal(element('mqtt-status').dataset.state, 'connected');
        assert.equal(fields['cfg-bssid'].value, 'AA:BB:CC:DD:EE:FF');
        assert.equal(fields['cfg-access-point'].textContent, '11:22:33:44:55:66');
        assert.equal(fields['cfg-ssid'].value, 'Lab');
        assert.equal(fields['cfg-channel'].textContent, 6);
        assert.equal(fields['cfg-wifi-phy'].textContent, 'VHT20');
        assert.equal(wifi.hidden, false);
        context.ingestDirectEvent('wifi', { connected: false, ssid: '', band: '', channel: 0 });
        assert.equal(element('wifi-status').dataset.state, 'disconnected');
        context.ingestDirectEvent('sensing', { threshold: 0.3 });
        assert.equal(element('wifi-status').dataset.state, 'disconnected');
    });

    it('preserves local threshold edits while accepting runtime cadence, gate, and calibration changes', async () => {
        const { context, selectors, fields, element, nextTimer, conn, setClient, add } = session();
        setClient({ connected: true });
        const threshold = fields['sense-threshold'];
        const calibrate = element('sense-recalibrate');
        const calibration = { dataset: { deviceCommand: 'recalibrate' }, querySelectorAll: () => [calibrate] };
        const settings = { dataset: { deviceCommand: 'update_sensing', sensingField: 'threshold' }, querySelectorAll: () => [threshold] };
        selectors.set('[data-device-command]', [calibration, settings]);
        const advanced = add('.live-sensing-controls details.config-advanced', { querySelectorAll: () => [calibration] });
        context.directCapabilitiesSnapshot({ operations: [{ name: 'recalibrate' }, { name: 'update_sensing', fields: ['threshold'] }] });
        context.ingestDirectEvent('sensing', { detection: { algorithm: 'lightweight', threshold: 0.6 },
            motion_on_hits: 3, motion_off_hits: 2, csi_sample_spacing: 'half_slot', traffic_mode: 'ping',
            evaluation_interval_ms: 100, csi_target_pps: 85, calibrating: true });
        assert.equal(fields['sense-motion-on'].value, 3);
        assert.equal(fields['sense-motion-off'].value, 2);
        assert.equal(fields['sense-sample-spacing'].value, 'half_slot');
        assert.equal(fields['sense-generator-mode'].value, 'ping');
        assert.equal(context.evaluationIntervalMs(), 100);
        assert.equal(context.csiTargetPps(), 85);
        assert.equal(threshold.value, '0.6');
        assert.equal(threshold.disabled, false);
        assert.equal(advanced.hidden, false);
        assert.equal(calibrate.disabled, true);
        assert.equal(calibrate.attributes.get('aria-busy'), 'true');
        await nextTimer();
        assert.equal(calibrate.disabled, false);
        context.document.activeElement = threshold;
        threshold.value = '0.8';
        context.ingestDirectEvent('sensing', { threshold: 0.4, evaluation_interval_ms: -1, csi_target_pps: 1.5, calibrating: true });
        assert.equal(context.evaluationIntervalMs(), 100);
        assert.equal(context.csiTargetPps(), 85);
        assert.equal(threshold.value, '0.8');
        assert.equal(conn.threshold, 0.6);
        context.document.activeElement = null;
        context.ingestDirectEvent('sensing', { detector: 'high_accuracy', threshold: 0.4, calibrating: false });
        assert.equal(advanced.hidden, true);
        assert.equal(threshold.value, '0.4');
        assert.equal(calibrate.attributes.get('aria-busy'), 'false');
        context.directCapabilitiesSnapshot({ operations: [{ name: 'update_sensing', fields: ['enabled'] }] });
        context.syncSensingControls();
        assert.equal(threshold.disabled, true);
    });

    it('saves valid sensing thresholds, rejects out-of-range values, and keeps game controls local', async () => {
        const { context, fields, setClient, conn, element, run } = session();
        const writes = [];
        setClient({ connected: true, request: async (method, resource, data) => {
            writes.push({ method, resource, ...data });
            return {};
        } });
        const sense = fields['sense-threshold'];
        context.bindThresholdControls();
        for (const invalid of [-1, 2, NaN]) {
            sense.valueAsNumber = invalid;
            sense.dispatchEvent(new Event('change'));
            assert.equal(sense.value, String(conn.threshold));
        }
        sense.valueAsNumber = 0.7;
        sense.dispatchEvent(new Event('change'));
        await Promise.resolve();
        assert.equal(conn.threshold, 0.7);

        const slider = fields['game-threshold'];
        const fullscreen = element('game-fullscreen-threshold');
        run("route = 'tool-game'");
        let flight;
        Object.assign(context.window, {
            gameSetFlight(value) { flight = value; }, gameSensingActive: () => conn.movement >= context.gameThreshold(),
            gameStartPreview() {}
        });
        context.bindGameThresholdControls();
        context.applyLiveTelemetry(0.5, 0.7);
        slider.value = '0.4';
        slider.dispatchEvent(new Event('input'));
        assert.equal(fullscreen.value, '0.4');
        assert.equal(flight, true);
        let captured;
        fullscreen.getBoundingClientRect = () => ({ bottom: 200, height: 100 });
        fullscreen.setPointerCapture = id => { captured = id; };
        fullscreen.hasPointerCapture = id => captured === id;
        const drag = (type, y) => fullscreen.dispatchEvent(Object.assign(new Event(type, { cancelable: true }),
            { pointerId: 7, clientY: y }));
        assert.equal(drag('pointermove', 100), true);
        assert.equal(context.gameThreshold(), 0.4);
        assert.equal(drag('pointerdown', 125), false);
        assert.equal(flight, false);
        assert.equal(slider.value, '0.75');
        assert.equal(element('game-motion-threshold').style.bottom, '75%');
        drag('pointermove', 90);
        assert.equal(slider.value, '1');
        fullscreen.value = '0.2';
        fullscreen.dispatchEvent(new Event('change'));
        assert.equal(slider.value, '0.2');
        context.resetGameThreshold();
        assert.equal(slider.value, String(run('GAME_THRESHOLD_DEFAULT')));
        assert.equal(conn.threshold, 0.7);
        assert.deepEqual(writes, [{ method: 'patch', resource: 'sensing', threshold: 0.7 }]);
    });

    it('extends reconnect attempts while verifying a Wi-Fi change and reports failure once the deadline expires', async () => {
        const f = discovery();
        await f.connect();
        const delays = f.run('DIRECT_RECONNECT_DELAYS_MS');
        const timeoutMs = delays.reduce((a, b) => a + b) + 1;
        f.context.beginConfigVerification('set_wifi_bssid', {
            waitForReconnect: true, timeoutMs, initialDelayMs: timeoutMs * 2,
            verify: () => false
        }, {}, 'wifi');
        f.state.offline = true;
        f.state.stream.close();
        for (let i = 0; i < delays.length; i++) await f.nextTimer();
        assert.equal(f.conn.status, 'connecting');
        await f.nextTimer();
        assert.equal(f.conn.status, 'disconnected');
        assert.equal(f.timers.size, 0);
        const verification = f.events.filter(event => event.name === 'configure_change');
        assert.equal(verification.length, 1);
        assert.equal(verification[0].result, 'unconfirmed');
        assert.equal(verification[0].error_type, 'VerificationTimeout');
    });

    it('rechecks Wi-Fi settings immediately on reconnect, then ignores refreshes from the old session', async () => {
        const f = discovery();
        await f.connect();
        const client = f.run('directClient');
        f.context.beginConfigVerification('set_wifi_bssid', {
            waitForReconnect: true, timeoutMs: 30000, initialDelayMs: 10000,
            verify: snapshot => snapshot.wifi_bssid === '11:22:33:44:55:66'
        }, {}, 'wifi');
        const fetchDevice = f.context.fetch;
        f.context.fetch = (url, options) => url.endsWith('/wifi')
            ? { ok: true, text: async () => JSON.stringify({ bssid: '11:22:33:44:55:66' }) } : fetchDevice(url, options);
        f.state.stream.close();
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'connected');
        assert.equal(f.events.at(-1).name, 'configure_change');
        assert.equal(f.events.at(-1).result, 'success');
        f.context.disconnect();
        const count = f.requests.length;
        assert.equal(await f.context.refreshDirectDevice({ client }), false);
        f.context.scheduleDirectReconnect(client);
        assert.equal(f.timers.size, 0);
        assert.equal(f.requests.length, count);
    });

    const mqttOptions = vm.runInContext('({ MQTT_PRESETS, MQTT_FORM_DEFAULTS })', runAppShell());

    function mqttFields(f) {
        class HTMLSelectElement extends EventTarget {}
        const fields = Object.fromEntries([...toolContent.configure.matchAll(/<(input|select)\b[^>]*\bid="(cfg-mqtt-[^"]+|cfg-topic-prefix)"/g)]
            .map(([, type, id]) => [id, Object.assign(type === 'select' ? new HTMLSelectElement() : new EventTarget(), {
                tagName: type.toUpperCase(), value: '', toggleAttribute() {}
            })]));
        f.context.document.getElementById = id => fields[id] || null;
        Object.assign(f.context, { HTMLSelectElement, ...mqttOptions });
        return fields;
    }

    it('resets MQTT drafts and credential removal on disconnect and device changes', async () => {
        const f = connection();
        const fields = mqttFields(f);
        await f.connect();
        fields['cfg-mqtt-user'].value = 'draft';
        fields['cfg-mqtt-pass'].value = 'unsaved';
        fields['cfg-mqtt-host'].value = 'first.local';
        fields['cfg-topic-prefix'].value = 'first';
        f.context.teardownConnection('user');
        assert.equal(fields['cfg-mqtt-pass'].value, '');
        f.state.device = peer({ device_id: 'abcdef0123456789', firmware: '3.2.3-7-g123abcd' });
        await f.connect({ deviceId: f.state.device.device_id });
        f.context.applyDirectConfig({ mqtt: { configured: false, host: '' } });
        let payload;
        f.context.cfgApply = async (_action, _message, _method, _resource, data) => { payload = data; };
        await f.context.cfgSaveMqtt();
        assert.deepEqual({ ...payload }, {
            scheme: 'mqtt', host: 'homeassistant.local', port: 1883, topic_prefix: 'espectre/v1/devices'
        });
        fields['cfg-mqtt-credentials-clear'].checked = true;
        f.context.adoptDeviceId(peer().device_id);
        assert.equal(fields['cfg-mqtt-credentials-clear'].checked, false);
    });

    it('leaves blank credentials to Native in a single PATCH and always clears the Flespi password', async () => {
        const f = connection();
        const fields = mqttFields(f);
        f.state.device = peer({ firmware: '3.2.3' });
        await f.connect();
        const save = async () => {
            const before = f.requests.length;
            await f.context.cfgSaveMqtt();
            assert.deepEqual(f.requests.slice(before).map(r => [r.method, r.resource]), [['PATCH', 'mqtt']]);
            return f.requests.at(-1).data;
        };
        f.context.applyConfigureMqttPreset('home_assistant');
        const endpoint = { scheme: 'mqtt', host: 'homeassistant.local', port: 1883, topic_prefix: 'espectre/v1/devices' };
        assert.deepEqual(await save(), endpoint);
        fields['cfg-mqtt-host'].value = 'other.local';
        fields['cfg-mqtt-user'].value = 'new-user';
        assert.deepEqual(await save(), { ...endpoint, host: 'other.local', username: 'new-user' });
        fields['cfg-mqtt-pass'].value = 'new-password';
        assert.deepEqual(await save(), { ...endpoint, host: 'other.local', password: 'new-password' });
        fields['cfg-mqtt-credentials-clear'].checked = true;
        assert.deepEqual(await save(), { ...endpoint, host: 'other.local', username: '', password: '' });
        f.context.applyConfigureMqttPreset('flespi');
        fields['cfg-mqtt-user'].value = 'new-token';
        assert.equal(fields['cfg-mqtt-pass'].disabled, true);
        const flespi = await save();
        assert.deepEqual([flespi.username, flespi.password], ['new-token', '']);
        const retainedToken = await save();
        assert.ok(!('username' in retainedToken));
        assert.equal(retainedToken.password, '');
        fields['cfg-mqtt-preset'].value = 'cloud_broker';
        fields['cfg-mqtt-host'].value = 'MQTT.FLESPI.IO';
        fields['cfg-mqtt-pass'].value = 'draft';
        f.context.syncConfigureMqttCredentialMode();
        assert.equal(fields['cfg-mqtt-pass'].disabled, true);
        assert.equal(fields['cfg-mqtt-pass'].value, '');
        fields['cfg-mqtt-pass'].value = 'autofill';
        const custom = await save();
        assert.equal(custom.password, '');
        assert.ok(!('username' in custom));
        fields['cfg-mqtt-host'].value = 'other.local';
        f.context.syncConfigureMqttCredentialMode();
        assert.equal(fields['cfg-mqtt-pass'].disabled, false);
    });

    it('keeps the edited MQTT broker when an earlier verification arrives during confirmation', async () => {
        const f = connection();
        const fields = mqttFields(f);
        f.state.device = peer({ firmware: '3.2.2' });
        await f.connect();
        f.run("route = 'tool-configure'");
        const fetch = f.context.fetch;
        let finishRead;
        f.context.fetch = (url, options) => {
            if (options.method !== 'GET' || !url.endsWith('/mqtt')) return fetch(url, options);
            return new Promise(resolve => {
                finishRead = () => resolve({ ok: true, text: async () => JSON.stringify({
                    configured: true, scheme: 'mqtt', host: 'homeassistant.local', port: 1883,
                    topic_prefix: 'first'
                }) });
            });
        };
        f.context.applyConfigureMqttPreset('home_assistant');
        fields['cfg-topic-prefix'].value = 'first';
        fields['cfg-mqtt-credentials-clear'].checked = true;
        await f.context.cfgSaveMqtt();
        await f.nextTimer();
        fields['cfg-mqtt-host'].value = 'second.local';
        fields['cfg-topic-prefix'].value = 'second';
        fields['cfg-mqtt-user'].value = 'replacement';
        let cancel;
        f.context.openConfigClearDialog = () => new Promise(resolve => { cancel = () => resolve(false); });
        const save = f.context.cfgSaveMqtt();
        await new Promise(resolve => setImmediate(resolve));
        finishRead();
        await new Promise(resolve => setImmediate(resolve));
        cancel();
        await save;
        assert.equal(fields['cfg-mqtt-host'].value, 'second.local');
        assert.equal(fields['cfg-topic-prefix'].value, 'second');
        fields['cfg-mqtt-pass'].value = 'replacement-password';
        await f.context.cfgSaveMqtt();
        assert.deepEqual(f.requests.filter(r => r.resource === 'mqtt' && r.method === 'PATCH')
            .map(({ data }) => [data.host, data.topic_prefix, data.username]), [
            ['homeassistant.local', 'first', ''], ['second.local', 'second', 'replacement']
        ]);
    });

    function mqttEditor(f) {
        const fields = mqttFields(f);
        f.context.applyConfigureMqttPreset('lan_broker');
        f.context.$ = () => ({ addEventListener() {} });
        f.context.bindDeviceNameEditor = () => {};
        f.context.configureInit();
        f.context.$ = () => null;
        return fields;
    }

    function mqttWriteSequence({ firmware = '3.2.3', failures = [] } = {}) {
        const f = connection();
        const fields = mqttEditor(f);
        const writes = [];
        const release = Promise.withResolvers();
        f.setClient({ connected: true, async request(method, resource, data) {
            writes.push({ method, resource, ...data });
            const index = writes.length;
            if (index === 1) await release.promise;
            if (failures.includes(index)) throw new Error('Rejected');
            return {};
        } });
        f.context.rememberDirectResource(f.context.testClient, 'device', peer({ firmware }));
        f.context.openConfigClearDialog = async kind => kind === 'mqtt';
        f.context.console = { warn() {} };
        f.context.errorType = error => error.name;
        const edit = (name, value) => {
            const field = fields['cfg-mqtt-' + name];
            field.value = value;
            field.dispatchEvent(new Event('input'));
        };
        const snapshot = host => f.context.applyDirectConfig({
            mqtt: { configured: true, scheme: 'mqtt', host, port: 1883, topic_prefix: host }
        });
        snapshot('first.local');
        return { ...f, fields, writes, edit, snapshot, acknowledge: release.resolve };
    }

    it('never pairs autofilled MQTT credentials with a refreshed endpoint', () => {
        for (const id of ['cfg-mqtt-user', 'cfg-mqtt-pass']) {
            const f = mqttWriteSequence();
            f.fields[id].value = 'autofill';
            f.snapshot('second.local');
            assert.equal(f.fields['cfg-mqtt-host'].value, 'first.local');
            assert.equal(f.fields[id].value, 'autofill');
        }
    });

    it('restores MQTT provider controls and credential clearing from the device editor', () => {
        const f = connection();
        const fields = mqttEditor(f);
        for (const [provider, { configure }] of Object.entries(mqttOptions.MQTT_PRESETS)) {
            const host = configure.host || '192.168.1.100';
            const port = Number(configure.port || 8883);
            f.context.applyDirectConfig({ mqtt: { configured: true, scheme: configure.scheme, host, port } });
            assert.equal(fields['cfg-mqtt-preset'].value, provider);
            assert.equal(fields['cfg-mqtt-scheme'].disabled, !!configure.locked?.includes('scheme'));
            assert.equal(fields['cfg-mqtt-host'].value, host);
            assert.equal(Number(fields['cfg-mqtt-port'].value), port);
            assert.equal(fields['cfg-mqtt-pass'].disabled, provider === 'flespi');
        }
        fields['cfg-mqtt-user'].value = 'user';
        fields['cfg-mqtt-pass'].value = 'draft';
        const clear = fields['cfg-mqtt-credentials-clear'];
        clear.checked = true;
        clear.dispatchEvent(new Event('change'));
        for (const id of ['cfg-mqtt-user', 'cfg-mqtt-pass']) {
            assert.equal(fields[id].disabled, true);
            assert.equal(fields[id].value, '');
        }
    });

    it('rejects invalid MQTT fields without submitting or clearing a draft', async () => {
        const f = mqttWriteSequence();
        f.acknowledge();
        f.edit('user', 'draft');
        for (const [id, input] of [['cfg-mqtt-host', ''], ['cfg-mqtt-host', 'broker.local:1883'],
            ['cfg-mqtt-scheme', 'https'], ['cfg-mqtt-port', '65536'], ['cfg-topic-prefix', 'prefix/#']]) {
            const original = f.fields[id].value;
            f.fields[id].value = input;
            await f.context.cfgSaveMqtt();
            assert.equal(f.fields['cfg-mqtt-user'].value, 'draft');
            f.fields[id].value = original;
        }
        assert.deepEqual(f.writes, []);
    });

    it('limits confirmed MQTT removal to the session that opened the dialog', async () => {
        for (const state of ['disconnected', 'cancelled', 'reconnected']) {
            const f = mqttWriteSequence();
            f.acknowledge();
            if (state === 'disconnected') f.context.testClient.connected = false;
            f.context.openConfigClearDialog = async () => {
                if (state === 'reconnected') f.run('directResourceSessions.delete(directClient)');
                return state !== 'cancelled';
            };
            await f.context.cfgClearMqtt();
            assert.deepEqual(f.writes, []);
        }
    });

    for (const action of ['save', 'removal']) {
        it(`clears accepted MQTT fields even if a subsequent ${action} fails`, async () => {
            for (const firstFails of [false, true]) {
                for (const newUser of [false, true]) {
                    const f = mqttWriteSequence({ failures: firstFails ? [1, 2] : [2] });
                    f.edit('user', 'first-user');
                    f.edit('pass', 'first-value');
                    const first = f.context.cfgSaveMqtt();
                    await new Promise(resolve => setImmediate(resolve));
                    const next = action === 'save' ? f.context.cfgSaveMqtt() : f.context.cfgClearMqtt();
                    await new Promise(resolve => setImmediate(resolve));
                    if (newUser) f.edit('user', 'replacement');
                    assert.equal(f.writes.length, 1);
                    f.acknowledge();
                    await Promise.all([first, next]);
                    assert.deepEqual(f.writes.map(w => w.method), ['patch', action === 'save' ? 'patch' : 'delete']);
                    assert.equal(f.fields['cfg-mqtt-user'].value, newUser ? 'replacement' : firstFails ? 'first-user' : '');
                    assert.equal(f.fields['cfg-mqtt-pass'].value, firstFails ? 'first-value' : '');
                    if (firstFails) continue;
                    f.edit('host', 'second.local');
                    await f.context.cfgSaveMqtt();
                    assert.equal(f.writes.at(-1).host, 'second.local');
                    assert.equal(f.writes.at(-1).username, newUser ? 'replacement' : undefined);
                    assert.ok(!('password' in f.writes.at(-1)));
                }
            }
        });
    }

    it('sends only freshly edited MQTT credentials when a different broker is queued before acknowledgement', async () => {
        for (const [field, value] of [['host', 'second.local'], ['scheme', 'mqtts'], ['port', '8883']]) {
            for (const edited of ['user', 'pass', null]) {
                const f = mqttWriteSequence();
                f.edit('user', 'first-user');
                f.edit('pass', 'first-value');
                const first = f.context.cfgSaveMqtt();
                await new Promise(resolve => setImmediate(resolve));
                f.edit(field, value);
                if (edited) f.edit(edited, 'replacement');
                const next = f.context.cfgSaveMqtt();
                f.acknowledge();
                await Promise.all([first, next]);
                assert.equal(f.writes.length, 2);
                assert.equal(String(f.writes[1][field]), value);
                assert.equal(f.writes[1].username, edited === 'user' ? 'replacement' : undefined);
                assert.equal(f.writes[1].password, edited === 'pass' ? 'replacement' : undefined);
            }
        }
    });

    it('does not reintroduce the previous MQTT credentials when a queued broker change needs a retry', async () => {
        const f = mqttWriteSequence({ failures: [1, 2] });
        f.edit('user', 'first-user');
        f.edit('pass', 'first-value');
        const first = f.context.cfgSaveMqtt();
        await new Promise(resolve => setImmediate(resolve));
        f.edit('host', 'second.local');
        f.edit('user', 'replacement');
        const next = f.context.cfgSaveMqtt();
        f.acknowledge();
        await Promise.all([first, next]);
        await f.context.cfgSaveMqtt();
        assert.deepEqual(f.writes.slice(1).map(w => [w.host, w.username, w.password]), [
            ['second.local', 'replacement', undefined], ['second.local', 'replacement', undefined]
        ]);
    });

    it('does not undo a pending MQTT removal by saving unchanged credentials', async () => {
        for (const outcome of ['accepted', 'rejected']) {
            const f = mqttWriteSequence({ failures: outcome === 'rejected' ? [1] : [] });
            f.edit('user', 'first-user');
            f.edit('pass', 'first-value');
            const removal = f.context.cfgClearMqtt();
            await new Promise(resolve => setImmediate(resolve));
            f.edit('user', 'replacement');
            const save = f.context.cfgSaveMqtt();
            f.acknowledge();
            await Promise.all([removal, save]);
            assert.equal(f.writes[0].method, 'delete');
            if (outcome === 'accepted') {
                assert.equal(f.writes[1].username, 'replacement');
                assert.ok(!('password' in f.writes[1]));
            } else {
                assert.equal(f.writes.length, 1);
                assert.equal(f.fields['cfg-mqtt-user'].value, 'replacement');
                assert.equal(f.fields['cfg-mqtt-pass'].value, 'first-value');
            }
        }
    });

    for (const outcome of ['failure', 'cancellation']) {
        it(`resumes MQTT refresh after ${outcome} only if there are no unsaved edits`, async () => {
            for (const timing of ['none', 'before', 'during']) {
                const f = mqttWriteSequence({ firmware: outcome === 'failure' ? '3.2.3' : '3.2.2', failures: [1] });
                if (timing === 'before') f.edit('host', 'draft.local');
                const save = f.context.cfgSaveMqtt();
                if (timing === 'during') f.edit('host', 'draft.local');
                f.snapshot('pending.local');
                assert.equal(f.fields['cfg-mqtt-host'].value, timing === 'none' ? 'first.local' : 'draft.local');
                f.acknowledge();
                await save;
                assert.equal(f.writes.length, outcome === 'failure' ? 1 : 0);
                f.snapshot('second.local');
                assert.equal(f.fields['cfg-mqtt-host'].value, timing === 'none' ? 'second.local' : 'draft.local');
                assert.equal(f.fields['cfg-topic-prefix'].value, timing === 'none' ? 'second.local' : 'first.local');
            }
        });
    }

    it('sends only MQTT credentials edited after submitting the previous broker', async () => {
        for (const changes of [{}, { username: 'second-user' }, { password: 'second-value' },
            { username: 'first-user', password: 'second-value' }]) {
            const f = mqttWriteSequence();
            const { fields, writes, edit, acknowledge } = f;
            fields['cfg-topic-prefix'].value = mqttOptions.MQTT_FORM_DEFAULTS.topicPrefix;
            edit('host', 'first.local');
            edit('user', 'first-user');
            edit('pass', 'first-value');
            const first = f.context.cfgSaveMqtt();
            await new Promise(resolve => setImmediate(resolve));
            edit('host', 'second.local');
            if ('username' in changes) edit('user', changes.username);
            if ('password' in changes) edit('pass', changes.password);
            acknowledge();
            await first;
            assert.equal(fields['cfg-mqtt-host'].value, 'second.local');
            assert.equal(fields['cfg-mqtt-user'].value, changes.username ?? '');
            assert.equal(fields['cfg-mqtt-pass'].value, changes.password ?? '');
            await f.context.cfgSaveMqtt();
            const common = { method: 'patch', resource: 'mqtt', scheme: 'mqtt', port: 1883, topic_prefix: 'espectre/v1/devices' };
            assert.deepEqual(writes, [
                { ...common, host: 'first.local', username: 'first-user', password: 'first-value' },
                { ...common, host: 'second.local', ...changes }
            ]);
        }
    });

    it('preserves new MQTT edits through delayed saves, removals, and refreshed snapshots', async () => {
        for (const action of ['save', 'remove', 'refresh']) {
            const f = connection();
            const fields = mqttEditor(f);
            f.context.openConfigClearDialog = async () => true;
            let acknowledge;
            f.setClient({ connected: true, request: () => new Promise(resolve => { acknowledge = resolve; }) });
            const original = { mqtt: { configured: true, scheme: 'mqtt', host: 'first.local', port: 1883 } };
            f.context.applyDirectConfig(original);
            assert.equal(fields['cfg-mqtt-host'].value, 'first.local');
            let operation;
            if (action === 'save') operation = f.context.cfgSaveMqtt();
            if (action === 'remove') operation = f.context.cfgClearMqtt();
            await new Promise(resolve => setImmediate(resolve));
            fields['cfg-topic-prefix'].value = 'edited';
            fields['cfg-topic-prefix'].dispatchEvent(new Event('input'));
            f.context.applyDirectConfig(original);
            assert.equal(fields['cfg-topic-prefix'].value, 'edited');
            fields['cfg-mqtt-pass'].value = 'new-draft';
            fields['cfg-mqtt-pass'].dispatchEvent(new Event('input'));
            if (operation) acknowledge({});
            await operation;
            f.context.applyDirectConfig(original);
            assert.equal(fields['cfg-topic-prefix'].value, 'edited');
            assert.equal(fields['cfg-mqtt-pass'].value, 'new-draft');
        }
    });

    it('discards MQTT reads that began before the submitted settings were accepted', async () => {
        const f = connection();
        const fields = mqttFields(f);
        const previous = { configured: true, scheme: 'mqtt', host: 'first.local', port: 1883 };
        let finishRead;
        const client = {
            connected: true, capabilities: { resources: ['mqtt'] },
            request: async (method, resource) => {
                if (method !== 'get' || resource !== 'mqtt') return {};
                return new Promise(resolve => { finishRead = () => resolve(previous); });
            }
        };
        f.setClient(client);
        f.context.applyConfigureMqttPreset('home_assistant');
        const refresh = f.context.refreshDirectDevice();
        await new Promise(resolve => setImmediate(resolve));
        fields['cfg-mqtt-host'].value = 'second.local';
        fields['cfg-mqtt-credentials-clear'].checked = true;
        await f.context.cfgSaveMqtt();
        finishRead();
        await refresh;
        assert.equal(fields['cfg-mqtt-host'].value, 'second.local');
        assert.equal(fields['cfg-mqtt-credentials-clear'].checked, false);
    });

    it('requires explicit MQTT credentials or confirmed removal on older Native firmware', async () => {
        const f = connection();
        const fields = mqttFields(f);
        f.state.device = peer({ firmware: '3.2.2' });
        await f.connect();
        f.run("route = 'tool-configure'");
        const confirmations = [];
        f.context.openConfigClearDialog = async kind => {
            confirmations.push(kind);
            return confirmations.length === 2;
        };
        f.context.applyConfigureMqttPreset('home_assistant');
        fields['cfg-mqtt-user'].value = 'replacement';
        await f.context.cfgSaveMqtt();
        assert.deepEqual(f.requests.filter(r => r.resource === 'mqtt'), []);
        assert.equal(fields['cfg-mqtt-user'].value, 'replacement');
        await f.context.cfgSaveMqtt();
        fields['cfg-mqtt-user'].value = 'replacement';
        fields['cfg-mqtt-pass'].value = 'new-password';
        await f.context.cfgSaveMqtt();
        fields['cfg-mqtt-credentials-clear'].checked = true;
        await f.context.cfgSaveMqtt();
        assert.deepEqual(confirmations, ['mqttCredentials', 'mqttCredentials']);
        assert.deepEqual(f.requests.filter(r => r.resource === 'mqtt' && r.method === 'PATCH')
            .map(({ data }) => [data.username, data.password]), [
            ['replacement', ''], ['replacement', 'new-password'], ['', '']
        ]);
    });

    it('cancels a pending credential clear when the unversioned device disconnects', async () => {
        const f = connection();
        const fields = mqttFields(f);
        const requests = [];
        let confirm;
        const client = {
            connected: true, close() { this.connected = false; },
            request(method, resource) { requests.push([method, resource]); }
        };
        f.setClient(client);
        f.context.openConfigClearDialog = () => new Promise(resolve => { confirm = resolve; });
        f.context.applyConfigureMqttPreset('home_assistant');
        fields['cfg-mqtt-user'].value = 'replacement';
        const save = f.context.cfgSaveMqtt();
        await new Promise(resolve => setImmediate(resolve));
        f.context.teardownConnection('user');
        f.setClient({ ...client, connected: true });
        confirm(true);
        await save;
        assert.deepEqual(requests, []);
    });

    it('keeps the MQTT draft when a write fails without retrying', async () => {
        const f = connection();
        const fields = mqttFields(f);
        const writes = [];
        f.setClient({
            connected: true,
            request: async (method, resource, data) => {
                writes.push([method, resource, data.username]);
                throw Object.assign(new Error('Failed'), { code: 'unavailable' });
            }
        });
        f.context.console = { warn() {} };
        f.context.errorType = error => error.code;
        f.context.applyConfigureMqttPreset('home_assistant');
        fields['cfg-mqtt-user'].value = 'replacement';
        fields['cfg-mqtt-pass'].value = 'new-password';
        await f.context.cfgSaveMqtt();
        assert.deepEqual(writes, [['patch', 'mqtt', 'replacement']]);
        assert.equal(fields['cfg-mqtt-user'].value, 'replacement');
        assert.equal(fields['cfg-mqtt-pass'].value, 'new-password');
    });

    it('skips superseded MQTT saves and discards queued changes on disconnect', async () => {
        const f = connection();
        const fields = mqttFields(f);
        const requests = [];
        let finishWrite;
        const client = {
            connected: true, close() { this.connected = false; },
            request(method, resource, params) {
                requests.push([method, resource, params.host]);
                return new Promise(resolve => { finishWrite = resolve; });
            }
        };
        f.setClient(client);
        f.context.applyConfigureMqttPreset('home_assistant');
        fields['cfg-mqtt-credentials-clear'].checked = true;
        const first = f.context.cfgSaveMqtt();
        await new Promise(resolve => setImmediate(resolve));
        fields['cfg-mqtt-host'].value = 'superseded.local';
        const second = f.context.cfgSaveMqtt();
        fields['cfg-mqtt-host'].value = 'other.local';
        const third = f.context.cfgSaveMqtt();
        finishWrite({});
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(requests, [['patch', 'mqtt', 'homeassistant.local'], ['patch', 'mqtt', 'other.local']]);
        fields['cfg-mqtt-host'].value = 'queued.local';
        const queued = f.context.cfgSaveMqtt();
        f.context.teardownConnection('user');
        f.setClient({ ...client, connected: true });
        finishWrite({});
        await Promise.all([first, second, third, queued]);
        assert.equal(requests.length, 2);
    });

    it('serializes MQTT removal with a write in progress', async () => {
        const f = connection();
        const fields = mqttFields(f);
        const requests = [];
        let finishWrite;
        f.setClient({ connected: true, request(method, resource) {
            requests.push([method, resource]);
            if (method === 'patch') return new Promise(resolve => { finishWrite = resolve; });
            return Promise.resolve({});
        } });
        f.context.openConfigClearDialog = async () => true;
        f.context.applyConfigureMqttPreset('home_assistant');
        fields['cfg-mqtt-credentials-clear'].checked = true;
        const save = f.context.cfgSaveMqtt();
        await new Promise(resolve => setImmediate(resolve));
        fields['cfg-mqtt-host'].value = 'superseded.local';
        const superseded = f.context.cfgSaveMqtt();
        const remove = f.context.cfgClearMqtt();
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(requests, [['patch', 'mqtt']]);
        finishWrite({});
        await Promise.all([save, superseded, remove]);
        assert.deepEqual(requests, [['patch', 'mqtt'], ['delete', 'mqtt']]);
    });

    it('keeps a confirmed MQTT removal ahead of later saves for the same broker', async () => {
        for (const failRemoval of [false, true]) {
            const f = connection();
            const fields = mqttFields(f);
            const requests = [];
            let finishWrite;
            f.setClient({ connected: true, async request(method, resource, data) {
                requests.push([method, resource, data.topic_prefix]);
                if (requests.length === 1) await new Promise(resolve => { finishWrite = resolve; });
                if (method === 'delete' && failRemoval) throw new Error('Removal failed');
                return {};
            } });
            f.context.rememberDirectResource(f.context.testClient, 'device', peer({ firmware: '3.2.3' }));
            f.context.openConfigClearDialog = async () => true;
            f.context.console = { warn() {} };
            f.context.errorType = error => error.name;
            f.context.applyConfigureMqttPreset('home_assistant');
            fields['cfg-topic-prefix'].value = 'first';
            const first = f.context.cfgSaveMqtt();
            await new Promise(resolve => setImmediate(resolve));
            const remove = f.context.cfgClearMqtt();
            await new Promise(resolve => setImmediate(resolve));
            fields['cfg-topic-prefix'].value = 'last';
            const last = f.context.cfgSaveMqtt();
            finishWrite();
            await Promise.all([first, remove, last]);
            const expected = [['patch', 'mqtt', 'first'], ['delete', 'mqtt', undefined]];
            if (!failRemoval) expected.push(['patch', 'mqtt', 'last']);
            assert.deepEqual(requests, expected);
            assert.equal(fields['cfg-topic-prefix'].value, 'last');
        }
    });

    it('clears scanned access points and cancels pending demo results on disconnect', async () => {
        const f = connection({ renderSettings: true });
        const select = { replaceChildren(...options) { this.options = options; } };
        const button = { classList: { toggle() {} }, setAttribute() {} };
        f.context.document.getElementById = id => id === 'cfg-bssid' ? select : null;
        f.context.$ = selector => selector === '.js-wifi-scan' ? button : null;
        f.run("route = 'tool-configure'; conn.mode = 'demo'");
        const scan = f.context.cfgRefreshWifiAccessPoints();
        await f.nextTimer();
        await scan;
        assert.ok(select.options.some(option => option.value));
        f.context.teardownConnection('user');
        assert.deepEqual(select.options.map(option => option.value), ['']);
        f.conn.mode = 'demo';
        const pending = f.context.cfgRefreshWifiAccessPoints();
        assert.equal(button.disabled, true);
        f.context.teardownConnection('user');
        f.conn.mode = 'demo';
        await f.nextTimer();
        await pending;
        assert.deepEqual(select.options.map(option => option.value), ['']);
        assert.equal(select.disabled, false);
        assert.equal(button.disabled, false);
    });

    function otaClient() {
        const runtime = loadDeviceHttpRuntime({ renderSettings: true });
        const { context } = runtime;
        const requests = [];
        const channel = { value: 'release' };
        const target = {};
        const update = {};
        context.document.getElementById = id => ({ 'ota-channel': channel, 'cfg-ota-target': target })[id];
        context.$ = selector => selector === '.js-ota-start' ? update : null;
        context.$$ = () => [];
        runtime.setClient({ connected: true, request: async (method, resource, params) => {
            requests.push([method, resource, params.channel]);
        } });
        const available = (name, version) => context.applyOtaStatus({
            state: 'update_available', busy: false, update_available: true, channel: name, target_version: version
        });
        context.applyOtaStatus({ state: 'idle', default_channel: 'release', busy: false });
        available('release', '3.0.0');
        return { runtime, context, channel, target, update, requests, available };
    }

    async function otaConnection() {
        const f = connection({ renderSettings: true });
        const current = {};
        const target = {};
        const update = {};
        const retry = {};
        const status = {};
        const message = {};
        const channel = { value: 'release' };
        const results = [];
        f.context.track = (name, data) => {
            if (name === 'ota_update_result') results.push(data.result);
        };
        f.context.document.getElementById = id => ({
            'ota-channel': channel, 'cfg-ota-current': current, 'cfg-ota-target': target,
            'cfg-ota-state': status, 'cfg-ota-message': message
        })[id];
        f.context.$ = selector => ({ '.js-ota-start': update, '.js-ota-retry': retry })[selector] || null;
        const posts = () => f.requests.filter(r => r.method === 'POST').map(r => [r.resource, r.data.channel]);
        const assertState = state => assert.equal(status.textContent, f.context.otaStateLabel(state));
        const sendOta = async data => {
            f.sendEvent('ota', { ...f.state.ota, channel: 'release', ...data });
            await new Promise(resolve => setImmediate(resolve));
        };
        const available = version => sendOta({
            state: 'update_available', update_available: true, target_version: version
        });
        const reconnect = async (version, data = {}) => {
            f.state.stream.close();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(update.disabled, true);
            f.state.device = peer({ firmware: version });
            f.state.ota = { ...f.state.ota, current_version: version, ...data };
            await f.nextTimer();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.conn.status, 'connected');
            assert.equal(current.textContent, version);
        };
        f.state.device = peer({ firmware: '3.2.2' });
        f.state.ota = { state: 'idle', default_channel: 'release', channel: 'release', busy: false,
            current_version: '3.2.2', target_version: '', message: '', update_available: false };
        await f.connect();
        await new Promise(resolve => setImmediate(resolve));
        assertState('checking');
        await available('3.2.3');
        assert.equal(update.disabled, false);
        return { ...f, update, retry, target, channel, message, results, posts, assertState, sendOta, available, reconnect };
    }

    it('keeps the OTA dialog and update notice in sync through installation and restart', async () => {
        const { runtime, context, channel, update, requests } = otaClient();
        const description = {};
        let focused;
        const card = { focus() { focused = this; } };
        const modal = {
            hidden: true,
            querySelector: selector => selector === '.modal-card' ? card : description
        };
        const notice = { dataset: {}, isConnected: true, focus() { focused = this; } };
        context.$ = selector => ({ '.js-ota-modal': modal, '.js-ota-start': update })[selector];
        context.$$ = selector => selector === '.js-firmware-update-notice' ? [notice] : [];
        context.syncModalOpenState = () => {};
        context.otaOpen(notice);
        assert.equal(modal.hidden, false);
        assert.equal(focused, card);
        await context.cfgOtaStart();
        for (const [state, expected] of [['checking', 'idle'], ['downloading', 'busy'],
            ['applying', 'busy'], ['reboot_scheduled', 'busy']]) {
            description.textContent = '';
            context.applyOtaStatus({ channel: 'release', state, busy: state !== 'reboot_scheduled' });
            assert.ok(description.textContent);
            assert.equal(notice.dataset.otaStatus, expected);
            assert.equal(notice.hidden, false);
            assert.equal(channel.disabled, true);
            assert.equal(update.disabled, true);
            context.startManualOtaCheck();
        }
        await runtime.nextTimer();
        assert.equal(channel.disabled, true);
        assert.equal(requests.length, 2);
        context.otaClose();
        assert.equal(modal.hidden, true);
        assert.equal(focused, notice);
        context.resetOtaChannelSelection();
        assert.equal(channel.disabled, false);
        runtime.run("conn.mode = 'demo'");
        context.otaOpen(notice);
        assert.equal(modal.hidden, true);
    });

    it('reports an OTA check failure only while the request is current', async () => {
        const { context, update, available, runtime } = otaClient();
        const retry = {};
        const notice = { dataset: {} };
        const description = {};
        const modal = { hidden: false, querySelector: () => description };
        context.$ = selector => ({
            '.js-ota-modal': modal, '.js-ota-start': update, '.js-ota-retry': retry
        })[selector];
        context.$$ = selector => selector === '.js-firmware-update-notice' ? [notice] : [];
        context.console = { warn() {} };
        let reject;
        context.testClient.request = () => new Promise((_, fail) => { reject = fail; });
        context.startManualOtaCheck();
        reject(new Error('offline'));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(retry.hidden, false);
        assert.equal(notice.dataset.otaStatus, 'error');
        assert.ok(description.textContent);
        context.startManualOtaCheck();
        context.applyOtaStatus({ state: 'up_to_date', channel: 'release', busy: false });
        reject(new Error('late response'));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(notice.dataset.otaStatus, 'latest');
        assert.equal(retry.hidden, true);
        context.startManualOtaCheck();
        available('release', '3.2.3');
        assert.equal(update.disabled, false);
        const start = context.cfgOtaStart();
        runtime.setClient({ connected: true, request: async () => ({}) });
        context.applyOtaStatus({ state: 'idle', default_channel: 'release', busy: false });
        available('release', '3.2.4');
        reject(new Error('previous session'));
        await start;
        assert.equal(notice.dataset.otaStatus, 'update');
        assert.equal(update.disabled, false);
    });

    it('requires a new OTA check after reconnecting, even if another channel was checked while offline', async () => {
        const { reconnect, assertState, target, update, context, posts, available } = await otaConnection();
        await reconnect('3.2.3', { state: 'up_to_date', channel: 'preview', target_version: '3.2.3' });
        assertState('checking');
        assert.notEqual(target.textContent, '3.2.3');
        assert.equal(update.disabled, true);
        await context.cfgOtaStart();
        assert.deepEqual(posts(), [['checks', 'release'], ['checks', 'release']]);
        await available('3.2.4');
        assert.equal(target.textContent, '3.2.4');
        assert.equal(update.disabled, false);
    });

    it('allows a new OTA check when another channel wins a race with the update request', async () => {
        for (const resultFirst of [false, true]) {
            const f = await otaConnection();
            const finishPreview = () => f.sendOta({ state: 'up_to_date', channel: 'preview' });
            f.context.console = { warn() {} };
            f.context.errorType = error => error.code;
            f.state.updateBusy = true;
            f.state.beforeUpdate = async () => {
                await f.sendOta({ state: 'checking', channel: 'preview', busy: true });
                if (resultFirst) await finishPreview();
            };
            await f.context.cfgOtaStart();
            if (!resultFirst) await finishPreview();
            assert.equal(f.channel.disabled, false);
            f.run('otaChannelChanged = true');
            f.channel.value = 'develop';
            f.context.startManualOtaCheck();
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(f.posts(), [['checks', 'release'], ['updates', 'release'], ['checks', 'develop']]);
            await f.sendOta({ state: 'update_available', channel: 'develop', update_available: true,
                target_version: '3.2.4-dev' });
            assert.equal(f.update.disabled, false);
            assert.deepEqual(f.results, []);
        }
    });

    for (const progress of [true, false]) {
        const events = [
            { state: 'checking', channel: 'release', busy: true, timestamp_ms: 100 },
            { state: 'checking', channel: 'preview', busy: true, timestamp_ms: 200 },
            { state: 'up_to_date', channel: 'preview', timestamp_ms: 300 },
        ];
        if (!progress) events.splice(1, 1);
        const timing = progress ? 'with progress' : 'with a coalesced result';
        it(`unlocks an accepted OTA installation superseded by another channel ${timing}`, async () => {
            // The HTTP response can arrive before, between, or after the live events.
            for (let ack = 0; ack <= events.length; ++ack) {
                const f = await otaConnection();
                f.state.beforeUpdate = async () => {
                    for (const event of events.slice(0, ack)) await f.sendOta(event);
                    assert.equal(f.channel.disabled, true);
                };
                await f.context.cfgOtaStart();
                for (const event of events.slice(ack)) await f.sendOta(event);
                assert.equal(f.channel.disabled, false);
                assert.equal(f.update.disabled, true);
                assert.equal(f.retry.hidden, false);
                assert.deepEqual(f.results, ['unconfirmed']);
                f.run('otaChannelChanged = true');
                f.channel.value = 'develop';
                f.context.startManualOtaCheck();
                await new Promise(resolve => setImmediate(resolve));
                assert.deepEqual(f.posts(), [['checks', 'release'], ['updates', 'release'], ['checks', 'develop']]);
                await f.sendOta({ state: 'update_available', channel: 'develop', update_available: true,
                    target_version: '3.2.4-dev', timestamp_ms: 400 });
                assert.equal(f.update.disabled, false);
                assert.deepEqual(f.results, ['unconfirmed']);
            }
        });
    }

    it('waits for the superseding OTA worker before retrying the original channel', async () => {
        const f = await otaConnection();
        await f.context.cfgOtaStart();
        await f.sendOta({ state: 'checking', busy: true });
        await f.sendOta({ state: 'checking', channel: 'preview', busy: true });
        assert.equal(f.retry.hidden, false);
        f.context.startManualOtaCheck();
        assert.deepEqual(f.posts(), [['checks', 'release'], ['updates', 'release']]);
        await f.sendOta({ state: 'error', channel: 'preview' });
        assert.deepEqual(f.posts().at(-1), ['checks', 'release']);
        await f.available('3.2.3');
        assert.equal(f.update.disabled, false);
        assert.deepEqual(f.results, ['unconfirmed']);
    });

    it('keeps an OTA installation locked on older snapshots and unrelated activity before its first progress', async () => {
        for (const ackFirst of [true, false]) {
            const f = await otaConnection();
            const statuses = async () => {
                await f.sendOta({ state: 'up_to_date', channel: 'preview', timestamp_ms: 100 });
                await f.sendOta({ state: 'checking', busy: true, timestamp_ms: 300 });
                await f.sendOta({ state: 'checking', channel: 'preview', busy: true, timestamp_ms: 150 });
                await f.sendOta({ state: 'error', channel: 'preview', timestamp_ms: 200 });
                await f.sendOta({ state: 'error', timestamp_ms: 250 });
            };
            if (!ackFirst) f.state.beforeUpdate = statuses;
            await f.context.cfgOtaStart();
            if (ackFirst) await statuses();
            assert.equal(f.channel.disabled, true);
            assert.deepEqual(f.results, []);
            await f.sendOta({ state: 'error', timestamp_ms: 400, message: 'manifest fetch failed' });
            assert.equal(f.channel.disabled, false);
            assert.deepEqual(f.results, ['failure']);
            assert.equal(f.message.textContent, 'manifest fetch failed');
        }
    });

    it('preserves an explicit OTA failure across a second worker until the firmware changes', async () => {
        for (const channel of ['preview', 'release']) {
            const f = await otaConnection();
            const failure = { state: 'error', message: 'manifest fetch failed', timestamp_ms: 100 };
            f.state.beforeUpdate = async () => {
                await f.sendOta(failure);
                await f.sendOta({ state: 'checking', busy: true, channel, timestamp_ms: 200 });
                await f.sendOta({ state: 'up_to_date', channel, timestamp_ms: 300 });
            };
            await f.context.cfgOtaStart();
            assert.deepEqual(f.results, ['failure']);
            assert.equal(f.message.textContent, failure.message);
            assert.equal(f.retry.hidden, false);
            await f.reconnect('3.2.3');
            assert.equal(f.retry.hidden, true);
            assert.deepEqual(f.posts().at(-1), ['checks', 'release']);
            await f.available('3.2.4');
            assert.equal(f.update.disabled, false);
        }
    });

    it('offers an OTA retry after the installation times out without a result', async () => {
        for (const progress of [true, false]) {
            const f = await otaConnection();
            await f.context.cfgOtaStart();
            if (progress) await f.sendOta({ state: 'checking', busy: true });
            await f.nextTimer();
            assert.deepEqual(f.results, ['unconfirmed']);
            assert.equal(f.channel.disabled, false);
            assert.equal(f.update.disabled, true);
            assert.equal(f.retry.hidden, false);
            f.context.startManualOtaCheck();
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(f.posts().at(-1), ['checks', 'release']);
            await f.available('3.2.3');
            assert.equal(f.update.disabled, false);
        }
    });

    it('clears the previous OTA offer while a different channel is being checked on reconnect', async () => {
        const f = await otaConnection();
        await f.reconnect('3.2.3', { state: 'checking', channel: 'preview', busy: true });
        f.assertState('checking');
        assert.notEqual(f.target.textContent, '3.2.3');
        assert.equal(f.update.disabled, true);
        assert.deepEqual(f.posts(), [['checks', 'release']]);
        await f.sendOta({ state: 'up_to_date', channel: 'preview', busy: false });
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'release']]);
    });

    it('keeps the Native OTA download error visible on reconnect until a manual check', async () => {
        const f = await otaConnection();
        await f.context.cfgOtaStart();
        await f.sendOta({ state: 'checking', busy: true });
        const failure = { state: 'error', target_version: '3.2.3', message: 'ESP_ERR_OTA_VALIDATE_FAILED' };
        await f.reconnect('3.2.2', failure);
        f.assertState('error');
        assert.equal(f.message.textContent, failure.message);
        assert.deepEqual(f.results, ['failure']);
        assert.deepEqual(f.posts(), [['checks', 'release'], ['updates', 'release']]);
        assert.equal(f.update.disabled, true);
        assert.equal(f.retry.hidden, false);
        assert.equal(f.channel.disabled, false);
        await f.sendOta({ state: 'checking', busy: true });
        await f.sendOta({ state: 'error', message: 'manifest fetch failed', target_version: '' });
        assert.equal(f.message.textContent, failure.message);
        assert.equal(f.target.textContent, failure.target_version);
        await f.reconnect('3.2.2', { state: 'up_to_date', channel: 'preview', message: '' });
        f.assertState('error');
        assert.equal(f.message.textContent, failure.message);
        assert.deepEqual(f.results, ['failure']);
        assert.deepEqual(f.posts(), [['checks', 'release'], ['updates', 'release']]);
        f.context.startManualOtaCheck();
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(f.posts().at(-1), ['checks', 'release']);
        f.assertState('checking');
        assert.equal(f.retry.hidden, true);
        await f.available('3.2.3');
        assert.equal(f.update.disabled, false);
    });

    it('confirms the installed Native OTA version independently of the next check', async () => {
        for (const checkingFirst of [true, false]) {
            const f = await otaConnection();
            // Native stops Direct after checking the manifest, before it downloads and reboots.
            const checking = () => f.sendOta({ state: 'checking', busy: true });
            if (checkingFirst) f.state.beforeUpdate = checking;
            await f.context.cfgOtaStart();
            if (!checkingFirst) await checking();
            await f.reconnect('3.2.3');
            assert.deepEqual(f.results, ['success']);
            assert.deepEqual(f.posts(), [['checks', 'release'], ['updates', 'release'], ['checks', 'release']]);
            f.assertState('checking');
            await f.sendOta({ state: 'error', message: 'manifest fetch failed' });
            f.assertState('error');
            assert.deepEqual(f.results, ['success']);
            assert.equal(f.channel.disabled, false);
        }
    });

    it('does not confirm a Native OTA update when the previous firmware reconnects', async () => {
        const f = await otaConnection();
        await f.context.cfgOtaStart();
        await f.sendOta({ state: 'checking', busy: true });
        await f.reconnect('3.2.2');
        assert.deepEqual(f.results, ['unconfirmed']);
        f.assertState('checking');
        await f.sendOta({ state: 'error', message: 'manifest fetch failed' });
        assert.deepEqual(f.results, ['unconfirmed']);
    });

    it('checks the latest OTA selection before offering or starting an update', async () => {
        const { runtime, context, channel, target, update, requests, available } = otaClient();
        assert.equal(update.disabled, false);
        runtime.run('otaChannelChanged = true');
        channel.value = 'preview';
        await context.cfgOtaStart();
        context.startManualOtaCheck();
        assert.equal(update.disabled, true);
        assert.notEqual(target.textContent, '3.0.0');
        channel.value = 'develop';
        context.startManualOtaCheck();
        available('preview', '3.1.0-rc1');
        available('preview', '3.1.0-rc1');
        assert.equal(update.disabled, true);
        assert.notEqual(target.textContent, '3.1.0-rc1');
        await context.cfgOtaStart();
        assert.deepEqual(requests, ['release', 'preview', 'develop'].map(name => ['post', 'ota/checks', name]));
        available('develop', '3.2.0-dev');
        assert.equal(target.textContent, '3.2.0-dev');
        assert.equal(update.disabled, false);
        await context.cfgOtaStart();
        assert.deepEqual(requests.at(-1), ['post', 'ota/updates', 'develop']);
        assert.equal(channel.disabled, true);
    });

    it('allows another channel check after an OTA error on either side of the HTTP acknowledgement', async () => {
        for (const errorFirst of [true, false]) {
            const { runtime, context, channel, update, requests, available } = otaClient();
            const results = [];
            context.track = (name, data) => {
                if (name === 'ota_update_result') results.push(data.result);
            };
            const fail = () => context.ingestDirectEvent('ota', {
                state: 'error', channel: 'release', busy: false, update_available: false
            });
            const start = context.cfgOtaStart();
            assert.equal(channel.disabled, true);
            context.ingestDirectEvent('ota', { state: 'checking', channel: 'release', busy: true });
            if (errorFirst) fail();
            await start;
            if (!errorFirst) fail();
            assert.equal(channel.disabled, false);
            assert.equal(update.disabled, true);
            assert.deepEqual(results, ['failure']);
            runtime.run('otaChannelChanged = true');
            channel.value = 'preview';
            context.startManualOtaCheck();
            assert.deepEqual(requests.at(-1), ['post', 'ota/checks', 'preview']);
            available('preview', '3.1.0-rc1');
            assert.equal(update.disabled, false);
        }
    });

    it('ignores a late OTA start acknowledgement after changing sessions', async () => {
        const { runtime, context, channel, update, available } = otaClient();
        const start = context.cfgOtaStart();
        runtime.setClient({ connected: true, request: async () => ({}) });
        context.applyOtaStatus({ state: 'idle', default_channel: 'release', busy: false });
        available('release', '3.2.3');
        await start;
        assert.equal(channel.disabled, false);
        assert.equal(update.disabled, false);
    });

    it('does not accept a cached OTA result while rechecking the same channel', async () => {
        const { runtime, context, channel, target, update, requests, available } = otaClient();
        context.testClient.capabilities = { resources: ['ota'] };
        const previous = {
            state: 'update_available', busy: false, update_available: true, channel: 'preview', target_version: '3.1.0-rc1'
        };
        context.rememberDirectResource(context.testClient, 'ota', previous);
        context.ingestDirectEvent('ota', previous);
        runtime.run('otaChannelChanged = true');
        channel.value = 'preview';
        context.startManualOtaCheck();
        await context.refreshDirectDevice();
        assert.equal(update.disabled, true);
        assert.notEqual(target.textContent, previous.target_version);
        await context.cfgOtaStart();
        assert.deepEqual(requests.filter(([method]) => method === 'post'), [
            ['post', 'ota/checks', 'release'], ['post', 'ota/checks', 'preview']
        ]);
        available('preview', '3.1.0-rc2');
        assert.equal(update.disabled, false);
        assert.equal(target.textContent, '3.1.0-rc2');
    });

    it('does not repeat checks when other clients select a different OTA channel', () => {
        const release = otaClient();
        const preview = otaClient();
        preview.runtime.run('otaChannelChanged = true');
        preview.channel.value = 'preview';
        preview.context.startManualOtaCheck();
        const checking = { state: 'checking', busy: true, channel: 'preview' };
        for (const tab of [release, preview]) {
            tab.context.ingestDirectEvent('ota', checking);
            tab.context.applyOtaStatus(checking);
            assert.equal(tab.update.disabled, true);
            tab.available('preview', '3.1.0-rc1');
            tab.available('preview', '3.1.0-rc1');
            assert.equal(tab.update.disabled, false);
        }
        assert.equal(release.target.textContent, '3.0.0');
        assert.equal(preview.target.textContent, '3.1.0-rc1');
        assert.deepEqual(release.requests.map(r => r[2]), ['release']);
        assert.deepEqual(preview.requests.map(r => r[2]), ['release', 'preview']);
    });

    for (const [timing, progress] of [
        ['during', true], ['after', true], ['during', false], ['after', false]
    ]) {
        const missing = progress ? 'a missing result' : 'missing intermediate events';
        it(`checks the OTA channel selected ${timing} back-to-back checks with ${missing}`, async () => {
            const f = await otaConnection();
            const selectDevelop = async () => {
                f.run('otaChannelChanged = true');
                f.channel.value = 'develop';
                f.context.startManualOtaCheck();
                await new Promise(resolve => setImmediate(resolve));
            };
            await f.sendOta({ state: 'checking', channel: 'preview', busy: true });
            if (timing === 'during') await selectDevelop();
            // Native can coalesce the previous result and the next worker's progress.
            if (progress) await f.sendOta({ state: 'checking', channel: 'release', busy: true });
            assert.deepEqual(f.posts(), [['checks', 'release']]);
            assert.equal(f.update.disabled, true);
            await f.sendOta({ state: 'up_to_date', channel: 'release' });
            if (timing === 'after') await selectDevelop();
            assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'develop']]);
            f.assertState('checking');
            assert.equal(f.update.disabled, true);
            await f.sendOta({ state: 'update_available', channel: 'develop', update_available: true,
                target_version: '3.2.4-dev' });
            assert.equal(f.target.textContent, '3.2.4-dev');
            assert.equal(f.update.disabled, false);
        });
    }

    it('accepts a new OTA check after 25 days of silence and still rejects delayed events', async () => {
        const f = await otaConnection();
        await f.sendOta({ state: 'up_to_date', timestamp_ms: 100 });
        const elapsed = 25 * 24 * 60 * 60 * 1000;
        f.context.Date.now = () => elapsed;
        f.run('otaChannelChanged = true');
        f.channel.value = 'preview';
        f.context.startManualOtaCheck();
        await f.sendOta({ state: 'checking', channel: 'preview', busy: true, timestamp_ms: elapsed + 100 });
        await f.sendOta({ state: 'update_available', channel: 'preview', update_available: true,
            target_version: '3.2.4-rc1', timestamp_ms: elapsed + 50 });
        f.assertState('checking');
        assert.equal(f.update.disabled, true);
        await f.sendOta({ state: 'update_available', channel: 'preview', update_available: true,
            target_version: '3.2.4-rc2', timestamp_ms: elapsed + 300 });
        assert.equal(f.target.textContent, '3.2.4-rc2');
        assert.equal(f.update.disabled, false);
        f.channel.value = 'develop';
        f.context.startManualOtaCheck();
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'preview'], ['checks', 'develop']]);
    });

    it('keeps a local OTA check pending when a stale offer arrives for the queued channel', async () => {
        const f = await otaConnection();
        f.run('otaChannelChanged = true');
        f.channel.value = 'develop';
        f.context.startManualOtaCheck();
        await f.sendOta({ state: 'checking', channel: 'develop', busy: true, timestamp_ms: 200 });
        f.channel.value = 'preview';
        f.context.startManualOtaCheck();
        await f.sendOta({ state: 'update_available', channel: 'preview', update_available: true,
            target_version: '3.2.4-rc1', timestamp_ms: 100 });
        assert.equal(f.update.disabled, true);
        assert.notEqual(f.target.textContent, '3.2.4-rc1');
        await f.context.cfgOtaStart();
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'develop']]);
        await f.sendOta({ state: 'up_to_date', channel: 'develop', timestamp_ms: 300 });
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'develop'], ['checks', 'preview']]);
        assert.equal(f.update.disabled, true);
        await f.sendOta({ state: 'update_available', channel: 'preview', update_available: true,
            target_version: '3.2.4-rc2', timestamp_ms: 400 });
        assert.equal(f.target.textContent, '3.2.4-rc2');
        assert.equal(f.update.disabled, false);
    });

    it('does not use a replayed OTA offer to complete the queued check it triggered', async () => {
        const f = await otaConnection();
        await f.sendOta({ state: 'checking', channel: 'preview', busy: true, timestamp_ms: 100 });
        f.run('otaChannelChanged = true');
        f.channel.value = 'develop';
        f.context.startManualOtaCheck();
        const prior = { state: 'update_available', channel: 'develop', update_available: true,
            target_version: '3.2.4-dev', timestamp_ms: 200 };
        await f.sendOta(prior);
        await f.sendOta(prior);
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'develop']]);
        assert.equal(f.update.disabled, true);
        f.assertState('checking');
        await f.sendOta({ ...prior, timestamp_ms: 300 });
        assert.equal(f.update.disabled, false);
    });

    it('rechecks the selected OTA channel if its result was replaced by another worker', async () => {
        const f = await otaConnection();
        f.run('otaChannelChanged = true');
        f.channel.value = 'develop';
        f.context.startManualOtaCheck();
        await f.sendOta({ state: 'checking', channel: 'develop', busy: true });
        await f.sendOta({ state: 'checking', channel: 'preview', busy: true });
        await f.sendOta({ state: 'up_to_date', channel: 'preview' });
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'develop'], ['checks', 'develop']]);
        assert.equal(f.update.disabled, true);
        await f.sendOta({ state: 'update_available', channel: 'develop', update_available: true,
            target_version: '3.2.4-dev' });
        assert.equal(f.update.disabled, false);
    });

    it('retries a lost local OTA result once when another channel finishes across a clock wrap', async () => {
        const f = await otaConnection();
        f.run('otaChannelChanged = true');
        f.channel.value = 'preview';
        f.context.startManualOtaCheck();
        await f.sendOta({ state: 'checking', channel: 'preview', busy: true, timestamp_ms: 0xfffffff0 });
        const foreign = { state: 'update_available', channel: 'release', update_available: true,
            target_version: '3.2.4', timestamp_ms: 10 };
        await f.sendOta(foreign);
        await f.sendOta(foreign);
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'preview'], ['checks', 'preview']]);
        assert.equal(f.update.disabled, true);
        assert.notEqual(f.target.textContent, foreign.target_version);
        await f.sendOta({ state: 'update_available', channel: 'preview', update_available: true,
            target_version: '3.3.0-rc1', timestamp_ms: 20 });
        assert.equal(f.target.textContent, '3.3.0-rc1');
        assert.equal(f.update.disabled, false);
    });

    it('honors a local OTA selection made during another client’s check', () => {
        const { runtime, context, channel, target, update, requests, available } = otaClient();
        context.ingestDirectEvent('ota', { state: 'checking', busy: true, channel: 'preview' });
        runtime.run('otaChannelChanged = true');
        channel.value = 'develop';
        context.startManualOtaCheck();
        assert.notEqual(target.textContent, '3.0.0');
        assert.equal(update.disabled, true);
        assert.equal(requests.length, 1);
        available('preview', '3.1.0-rc1');
        assert.deepEqual(requests.map(r => r[2]), ['release', 'develop']);
        available('develop', '3.2.0-dev');
        assert.equal(update.disabled, false);
    });
});

function rawTargetFields(runtime) {
    let selection = 'auto';
    const select = {
        options: [{ value: 'auto', dataset: {} }], dataset: {},
        get value() { return selection; },
        set value(value) { selection = this.options.some((option) => option.value === value) ? value : ''; },
        replaceChildren(...options) { this.options = options; this.value = options[0]?.value || ''; }
    };
    const refresh = { disabled: false, attributes: {}, classes: new Set(),
        setAttribute(name, value) { this.attributes[name] = value; }
    };
    refresh.classList = { toggle(name, enabled) { if (enabled) refresh.classes.add(name); else refresh.classes.delete(name); } };
    const manual = { value: '', hidden: true, attributes: {}, focused: false,
        setAttribute(name, value) { this.attributes[name] = value; },
        focus() { this.focused = true; }
    };
    const fields = { 'sense-raw-target': select, 'sense-raw-target-refresh': refresh, 'sense-raw-target-manual': manual };
    runtime.context.document.getElementById = (id) => fields[id] || null;
    return { select, refresh, manual };
}

describe('device name editing', () => {
    for (const surface of ['monitor', 'configure']) {
        it(`leaves Enter and Escape to the IME until composition ends in ${surface}`, () => {
            const { context, run } = loadDeviceHttpRuntime();
            const saved = [];
            const trigger = Object.assign(new EventTarget(), { setAttribute() {}, focus() {} });
            const input = Object.assign(new EventTarget(), {
                focus() {}, select() {}, blur() { this.dispatchEvent(new Event('blur')); }
            });
            context.deviceNameEditorElements = () => ({ trigger, input, editor: { setAttribute() {} }, display: {} });
            context.requestAnimationFrame = fn => fn();
            context.renderConnection = () => context.renderDeviceNameEditor(surface);
            context.cfgSaveDeviceLabel = label => { saved.push(label); return true; };
            run("Object.assign(conn, { mode: 'demo', status: 'connected', deviceConfigSupported: true })");
            context.bindDeviceNameEditor(surface);
            const keydown = (key, options) => input.dispatchEvent(
                Object.assign(new Event('keydown', { cancelable: true }), { key, ...options })
            );

            trigger.dispatchEvent(new Event('click'));
            input.value = '書';
            for (const key of ['Enter', 'Escape']) {
                assert.ok(keydown(key, { isComposing: true }));
                assert.ok(keydown(key, { isComposing: false, keyCode: 229 }));
                assert.equal(input.hidden, false);
                assert.equal(input.value, '書');
            }
            keydown('Escape');
            assert.equal(input.hidden, true);
            assert.deepEqual(saved, []);

            trigger.dispatchEvent(new Event('click'));
            input.value = '書斎';
            keydown('Enter');
            assert.deepEqual(saved, ['書斎']);
        });
    }
});

describe('device HTTP request budgets', () => {
    it('discovers raw destinations only on click, replaces results, and preserves the configured MAC', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { select, refresh } = rawTargetFields(runtime);
        const calls = [];
        const self = peer({ mac_address: '02:aa:bb:cc:dd:00' });
        const destination = peer({ device_id: '2222222222222222', mac_address: '02:AA:BB:CC:DD:EE' });
        let snapshot = result([self, destination,
            peer({ device_id: '3333333333333333', mac_address: destination.mac_address }),
            peer({ device_id: '4444444444444444' })]);
        runtime.setClient({ connected: true, capabilities: { resources: ['devices'] },
            request: async (...args) => { calls.push(args); return snapshot; } });
        const toasts = [];
        runtime.context.toast = (message) => toasts.push(message);
        runtime.run(`route = 'tool-monitor'; conn.deviceId = '${self.device_id}'`);
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: destination.mac_address });
        assert.equal(select.value, '02:aa:bb:cc:dd:ee');
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', '02:aa:bb:cc:dd:ee', 'manual']);
        assert.equal(calls.length, 0);
        await runtime.context.monitorRefreshRawTrafficTargets();
        assert.equal(calls.length, 1);
        assert.deepEqual(calls[0].slice(0, 2), ['get', 'devices']);
        assert.equal(calls[0][3].retryTransportErrors, false);
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', '02:aa:bb:cc:dd:ee', 'manual']);
        assert.equal(select.value, '02:aa:bb:cc:dd:ee');
        assert.equal(refresh.disabled, false);
        assert.deepEqual(toasts, []);
        snapshot = result([]);
        await runtime.context.monitorRefreshRawTrafficTargets();
        assert.equal(calls.length, 2);
        assert.equal(toasts.length, 1);
        assert.match(toasts[0], /No other ESPectre sensor/);
        assert.equal(select.value, '02:aa:bb:cc:dd:ee');
        runtime.context.cancelRawTrafficDiscovery();
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', '02:aa:bb:cc:dd:ee', 'manual']);
        assert.equal(select.value, '02:aa:bb:cc:dd:ee');
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
        runtime.context.cancelRawTrafficDiscovery();
        assert.equal(select.value, 'auto');
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', 'manual']);
        assert.equal(calls.length, 2);
    });

    it('saves a discovered MAC and replaces an undiscovered configured destination', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { select } = rawTargetFields(runtime);
        const calls = [];
        runtime.setClient({ connected: true, request: async (...args) => { calls.push(args); return {}; } });
        runtime.run("route = 'tool-monitor'");
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: '02:11:22:33:44:55' });
        runtime.context.renderRawTrafficTargets([peer({ mac_address: '02:aa:bb:cc:dd:ee' })]);
        select.value = '02:aa:bb:cc:dd:ee';
        assert.equal(await runtime.context.monitorChangeRawTarget(), true);
        assert.equal(calls[0][2].traffic_generator_target_mac, '02:aa:bb:cc:dd:ee');
        assert.equal(select.value, '02:aa:bb:cc:dd:ee');
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', '02:aa:bb:cc:dd:ee', 'manual']);
        runtime.run("conn.deviceId = 'another-device'");
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', 'manual']);
    });

    it('saves a typed MAC in the device format and rejects addresses no device can answer from', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { select, manual } = rawTargetFields(runtime);
        const calls = [];
        runtime.setClient({ connected: true, request: async (...args) => { calls.push(args); return {}; } });
        runtime.context.toast = () => {};
        runtime.run("route = 'tool-monitor'");
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
        assert.equal(manual.hidden, true);
        select.value = 'manual';
        assert.equal(await runtime.context.monitorChangeRawTarget(), false);
        assert.equal(manual.hidden, false);
        assert.equal(manual.focused, true);
        // Neither a device snapshot nor hiding the page closes the field while the user is typing.
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: '02:11:22:33:44:55' });
        manual.value = '02:aa';
        runtime.context.cancelRawTrafficDiscovery({ keepManual: true });
        assert.equal(select.value, 'manual');
        assert.equal(manual.value, '02:aa');
        assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', '02:11:22:33:44:55', 'manual']);
        runtime.context.cancelRawTrafficDiscovery();
        assert.equal(select.value, '02:11:22:33:44:55');
        assert.equal(manual.hidden, true);
        select.value = 'manual';
        await runtime.context.monitorChangeRawTarget();
        for (const rejected of ['02:aa:bb:cc:dd', '02:aa:bb:cc:dd:zz', '01:00:5e:00:00:01', 'ff:ff:ff:ff:ff:ff', '00:00:00:00:00:00']) {
            manual.value = rejected;
            assert.equal(await runtime.context.monitorChangeRawTarget(), false, rejected);
            assert.equal(manual.attributes['aria-invalid'], 'true', rejected);
        }
        assert.equal(calls.length, 0);
        manual.value = ' 02-AA-BB-CC-DD-EE ';
        assert.equal(await runtime.context.monitorChangeRawTarget(), true);
        assert.equal(calls.length, 1);
        assert.equal(calls[0][2].traffic_generator_target_mac, '02:aa:bb:cc:dd:ee');
        assert.equal(select.value, '02:aa:bb:cc:dd:ee');
        assert.equal(manual.hidden, true);
        assert.equal(manual.value, '');
        assert.equal(manual.attributes['aria-invalid'], 'false');
    });

    it('deduplicates active searches and ignores results after cancellation or a device change', async () => {
        for (const end of ['cancel', 'device', 'route', 'hidden']) {
            const runtime = loadDeviceHttpRuntime();
            const { select, refresh } = rawTargetFields(runtime);
            const requests = [];
            const toasts = [];
            runtime.context.toast = (message) => toasts.push(message);
            runtime.setClient({ connected: true, capabilities: { resources: ['devices'] },
                request: (...args) => new Promise((resolve) => requests.push({ args, resolve })) });
            runtime.run("route = 'tool-monitor'");
            runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
            const pending = runtime.context.monitorRefreshRawTrafficTargets();
            await runtime.context.monitorRefreshRawTrafficTargets();
            assert.equal(requests.length, 1);
            assert.equal(refresh.attributes['aria-busy'], 'true');
            if (end === 'cancel') runtime.context.cancelRawTrafficDiscovery();
            if (end === 'device') runtime.run("conn.deviceId = 'new-device'");
            if (end === 'route') runtime.run("route = 'tool-configure'");
            if (end === 'hidden') runtime.context.document.hidden = true;
            requests[0].resolve(result([peer({ mac_address: '02:aa:bb:cc:dd:ee' })]));
            await pending;
            assert.deepEqual(Array.from(select.options, (option) => option.value), ['auto', 'manual']);
            assert.equal(select.value, 'auto');
            assert.equal(refresh.attributes['aria-busy'], 'false');
            assert.deepEqual(toasts, []);
            if (end === 'cancel') assert.equal(requests[0].args[3].signal.aborted, true);
        }
    });

    it('keeps edits and the configured destination when discovery fails', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { select, refresh } = rawTargetFields(runtime);
        let reject;
        const toasts = [];
        runtime.context.toast = (message) => toasts.push(message);
        runtime.setClient({ connected: true, capabilities: { resources: ['devices'] },
            request: () => new Promise((_resolve, fail) => { reject = fail; }) });
        runtime.run("route = 'tool-monitor'");
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: '02:11:22:33:44:55' });
        const pending = runtime.context.monitorRefreshRawTrafficTargets();
        select.value = 'auto';
        select.dataset.dirty = 'true';
        reject(new Error('offline'));
        await pending;
        assert.equal(select.value, 'auto');
        assert.equal(refresh.disabled, false);
        assert.equal(refresh.attributes['aria-busy'], 'false');
        assert.equal(toasts.length, 1);
        assert.match(toasts[0], /search failed/);
        runtime.context.cancelRawTrafficDiscovery();
        assert.equal(select.value, '02:11:22:33:44:55');
    });

    it('autosaves raw MAC choices in order and preserves pending edits', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { select } = rawTargetFields(runtime);
        const calls = [];
        runtime.setClient({ connected: true, request: async (method, resource, params) => {
            calls.push({ method, resource, params });
            return { traffic_generator_target_mac: params?.traffic_generator_target_mac || 'auto' };
        } });
        runtime.run("route = 'tool-monitor'");
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
        assert.equal(calls.length, 0);
        runtime.context.renderRawTrafficTargets([
            peer({ mac_address: '10:b4:1d:e8:ec:00' }),
            peer({ mac_address: '10:b4:1d:e8:ec:02' }),
            peer({ mac_address: '02:11:22:33:44:55' })
        ]);
        select.value = '10:b4:1d:e8:ec:00';
        assert.equal(await runtime.context.monitorChangeRawTarget(), true);
        assert.equal(calls[0].resource, 'sensing');
        assert.equal(calls[0].method, 'patch');
        assert.equal(calls[0].params.traffic_generator_target_mac, '10:b4:1d:e8:ec:00');
        assert.equal(select.value, '10:b4:1d:e8:ec:00');
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: '10:b4:1d:e8:ec:00' });
        assert.equal(runtime.run('pendingConfigVerification'), null);
        select.value = 'auto';
        assert.equal(await runtime.context.monitorChangeRawTarget(), true);
        assert.equal(calls[1].params.traffic_generator_target_mac, 'auto');
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
        select.value = '10:b4:1d:e8:ec:02';
        select.dataset.dirty = 'true';
        runtime.context.applyRawTrafficSettings({ traffic_generator_target_mac: 'auto' });
        assert.equal(select.value, '10:b4:1d:e8:ec:02');
        const caps = { operations: [{ name: 'update_sensing' }], resources: ['sensing'] };
        assert.equal(runtime.context.directCapabilitiesSnapshot(caps).supports_traffic_target_mac, false);
        caps.features = { traffic_generator_target_mac: true };
        assert.equal(runtime.context.directCapabilitiesSnapshot(caps).supports_traffic_target_mac, true);
        const requests = [];
        runtime.setClient({ connected: true, request: (method, resource, params) => new Promise((resolve) => {
            requests.push({ target: params.traffic_generator_target_mac, resolve });
        }) });
        const saving = runtime.context.monitorChangeRawTarget();
        await Promise.resolve();
        select.value = '02:11:22:33:44:55';
        const nextSave = runtime.context.monitorChangeRawTarget();
        assert.equal(requests.length, 1);
        requests[0].resolve({});
        await saving;
        assert.equal(select.value, '02:11:22:33:44:55');
        assert.equal(requests.length, 2);
        requests[1].resolve({});
        await nextSave;
        assert.deepEqual(requests.map((request) => request.target), ['10:b4:1d:e8:ec:02', '02:11:22:33:44:55']);
        runtime.run("conn.mode = 'demo'; demoSysinfoSnapshot = {}");
        select.value = 'auto';
        await runtime.context.monitorChangeRawTarget();
        assert.equal(runtime.run('demoSysinfoSnapshot.traffic_generator_target_mac'), 'auto');
        select.value = '02:11:22:33:44:55';
        await runtime.context.monitorChangeRawTarget();
        assert.equal(runtime.run('demoSysinfoSnapshot.traffic_generator_target_mac'), select.value);
        assert.equal(requests.length, 2, 'Demo must not send a request');
    });

    it('renders selected diagnostics and every demo indicator, preserving unavailable values', async () => {
        const runtime = loadDeviceHttpRuntime({ renderDiagnostics: true });
        const stats = new Map(Array.from(toolContent.monitor.matchAll(/class="stat-value (js-mon-[\w-]+)"/g),
            ([, name]) => ['.' + name, { textContent: '' }]));
        const loopStat = stats.get('.js-mon-loop');
        const select = runtime.context.$;
        runtime.context.$ = (selector) => stats.get(selector) || select(selector);
        let loopTimeMs;
        runtime.setClient({ connected: true, request: async (method, resource, params) => {
            assert.equal(method, 'get');
            assert.equal(resource, 'diagnostics');
            const diagnostics = {
                traffic_tx_pps: 100, traffic_rx_pps: 120,
                csi_callback_pps: 98, csi_accepted_pps: 95,
                csi_occupancy: 0.9, wifi_rssi_dbm: -55,
                free_memory_kb: 120, loop_time_ms: loopTimeMs,
            };
            assert.deepEqual(Array.from(params.fields).sort(), Object.keys(diagnostics).sort());
            return Object.fromEntries(params.fields.map((field) => [field, diagnostics[field]]));
        } });
        runtime.run("route = 'tool-monitor'");
        for (const [value, expected] of [[0.314, '0.31 ms'], [0, '0.00 ms'], [null, '—'], [undefined, '—']]) {
            loopTimeMs = value;
            await runtime.context.monitorRequestStats();
            assert.equal(loopStat.textContent, expected);
        }
        runtime.setClient({ connected: true, request: async () => assert.fail('Demo must not request hardware diagnostics') });
        runtime.run("route = 'tool-monitor'; conn.mode = 'demo'");
        for (const targetPps of [1, 98, 250]) {
            runtime.run(`conn.csiTargetPps = ${targetPps}`);
            for (const stat of stats.values()) stat.textContent = '';
            await runtime.context.monitorRequestStats();
            for (const [selector, stat] of stats) {
                assert.ok(Number.isFinite(parseFloat(stat.textContent)), `${selector} needs demo data`);
            }
            const value = (selector) => parseFloat(stats.get(selector).textContent);
            assert.ok(value('.js-mon-traffic') >= value('.js-mon-callbacks'));
            assert.ok(value('.js-mon-traffic-rx') >= value('.js-mon-callbacks'));
            assert.ok(value('.js-mon-callbacks') >= value('.js-mon-accepted'));
            assert.ok(value('.js-mon-accepted') > 0);
            assert.ok(value('.js-mon-occupancy') > 0 && value('.js-mon-occupancy') <= 100);
            assert.ok(value('.js-mon-rssi') < 0);
            assert.ok(value('.js-mon-heap') > 0);
            assert.equal(loopStat.textContent, '0.31 ms');
        }
    });

    for (const [resource, field, value] of [
        ['device', 'device_label', 'office'],
        ['mqtt', 'mqtt_host', 'broker.local'],
        ['wifi/bssid', 'wifi_bssid', 'AA:BB:CC:DD:EE:FF'],
    ]) {
        it(`verifies ${resource} with a single resource read`, async () => {
            const runtime = loadDeviceHttpRuntime();
            const calls = [];
            runtime.setClient({ connected: true, request: async (method, path) => {
                calls.push([method, path]);
                return { label: value, host: value, bssid: value };
            } });
            await runtime.context.cfgApply('save', '', 'patch', resource, {}, (snapshot) => snapshot[field] === value);
            await runtime.nextTimer();
            assert.deepEqual(calls, [['patch', resource], ['get', resource.split('/')[0]]]);
            assert.equal(runtime.run('pendingConfigVerification'), null);
            assert.equal(runtime.timers.size, 0);
        });
    }

    it('keeps one-second diagnostics only while the panel and browser are visible', async () => {
        const runtime = loadDeviceHttpRuntime();
        let reads = 0;
        runtime.setClient({ connected: true, request: async () => { reads++; return {}; } });
        runtime.run("route = 'tool-monitor'");
        runtime.context.syncDiagnosticsPolling();
        assert.equal(reads, 1);
        await runtime.nextTimer();
        assert.equal(reads, 2);
        assert.equal([...runtime.timers.values()][0].interval, 1000);
        runtime.context.document.hidden = true;
        runtime.context.syncDiagnosticsPolling();
        assert.equal(runtime.timers.size, 0);
        await runtime.context.monitorRequestStats();
        assert.equal(reads, 2);
        runtime.context.document.hidden = false;
        runtime.context.syncDiagnosticsPolling();
        assert.equal(reads, 3);
        runtime.panel.open = false;
        runtime.context.syncDiagnosticsPolling();
        assert.equal(runtime.timers.size, 0);
        await runtime.context.monitorRequestStats();
        assert.equal(reads, 3);
    });

    it('confirms automatic Wi-Fi selection while still associated with the same AP', async () => {
        const runtime = loadDeviceHttpRuntime();
        const bssid = '02:00:00:00:00:01';
        runtime.context.document.getElementById = () => ({ value: '' });
        const results = [];
        runtime.context.track = (_name, event) => results.push(event.result);
        runtime.setClient({ connected: true, request: async (method, path) => {
            if (method === 'delete' && path === 'wifi/bssid') return { current_bssid: bssid };
            assert.equal(path, 'wifi');
            return { connected: true, bssid, pinned_bssid: '', apply_state: 'applied' };
        } });
        await runtime.context.cfgSaveWifi();
        await runtime.nextTimer();
        assert.deepEqual(results, ['accepted', 'success']);
    });

    it('keeps a failed refresh recoverable and rejects invalid or offline edits before writing', async () => {
        const runtime = loadDeviceHttpRuntime();
        const actions = [];
        const client = { connected: false, request: async () => assert.fail('Unexpected device write') };
        runtime.setClient(client);
        runtime.context.track = (_name, event) => actions.push([event.action, event.result]);
        await runtime.context.cfgClearWifi();
        assert.equal(await runtime.context.cfgSaveDeviceLabel('Office'), false);
        client.connected = true;
        assert.equal(await runtime.context.cfgSaveDeviceLabel('é'.repeat(17)), false);
        assert.deepEqual(actions, [
            ['clear_wifi', 'failure'], ['update_device', 'failure'], ['update_device', 'validation_failure']
        ]);
        let attempts = 0;
        runtime.context.console = { warn() {} };
        runtime.context.refreshDirectDevice = async () => {
            if (++attempts === 1) throw new Error('Temporary refresh failure');
        };
        await runtime.context.cfgRefreshDevice();
        await runtime.context.cfgRefreshDevice();
        assert.equal(attempts, 2);
    });

    it('verifies Wi-Fi changes across a reconnect and distinguishes rollback from a mismatched selection', async () => {
        const selected = '02:00:00:00:00:01';
        const previous = '02:00:00:00:00:02';
        for (const [phase, actual, result, error] of [
            ['applied', selected, 'success'],
            ['applied', previous, 'unconfirmed', 'VerificationMismatch'],
            ['rolled_back', previous, 'failure', 'WifiRolledBack'],
            ['recovery_required', previous, 'failure', 'WifiRecoveryRequired'],
            ['', selected, 'success'],
            ['', previous, 'failure', 'WifiRolledBack'],
        ]) {
            const runtime = loadDeviceHttpRuntime();
            const results = [];
            let reads = 0;
            runtime.context.document.getElementById = () => ({ value: selected });
            runtime.context.track = (_name, event) => results.push(event);
            runtime.setClient({ connected: true, request: async (method, path) => {
                if (method === 'put' && path === 'wifi/bssid') return { current_bssid: previous };
                assert.equal(path, 'wifi');
                if (++reads === 1) return { connected: true, bssid: previous };
                if (reads === 2) throw new Error('Reconnecting');
                return { connected: true, bssid: actual, pinned_bssid: actual, apply_state: phase };
            } });
            await runtime.context.cfgSaveWifi();
            await runtime.nextTimer();
            await runtime.nextTimer();
            assert.deepEqual(results.map(event => event.result), ['accepted']);
            await runtime.nextTimer();
            assert.deepEqual(results.map(event => event.result), ['accepted', result]);
            assert.equal(results.at(-1).error_type, error);
            assert.equal(runtime.timers.size, 0);
        }
    });

    it('bounds Wi-Fi verification when the device stays offline or never finishes applying', async () => {
        for (const state of ['connecting', 'disconnected', 'applying']) {
            const runtime = loadDeviceHttpRuntime();
            const results = [];
            runtime.context.document.getElementById = () => ({ value: '' });
            runtime.context.track = (_name, event) => results.push(event.result);
            const client = { connected: true, request: async () => ({ bssid: '', apply_state: 'pending' }) };
            runtime.setClient(client);
            await runtime.context.cfgSaveWifi();
            if (state !== 'applying') {
                client.connected = false;
                runtime.run(`conn.status = '${state}'`);
            }
            const budget = runtime.run('Math.ceil(WIFI_BSSID_VERIFICATION_TIMEOUT_MS / CONFIG_VERIFICATION_RETRY_MS)');
            for (let i = 0; i < budget; i++) await runtime.nextTimer();
            assert.deepEqual(results, ['accepted', 'unconfirmed']);
            assert.equal(runtime.timers.size, 0);
        }
    });

    it('only clears the displayed Wi-Fi settings after acceptance or an expected connection loss', async () => {
        for (const [outcome, result] of [
            ['cancel', undefined], ['rejected', 'failure'], ['timeout', 'unconfirmed'],
            ['closed', 'unconfirmed'], ['ok', 'accepted'],
        ]) {
            const runtime = loadDeviceHttpRuntime();
            const events = [];
            const actions = [];
            const ssid = { value: 'Demo' };
            Object.assign(runtime.context, {
                console: { warn() {} }, errorType: error => error.code,
                track: (_name, event) => events.push(event.result),
                openConfigClearDialog: async () => outcome !== 'cancel',
                teardownConnection: () => actions.push('disconnect'),
            });
            runtime.context.document.getElementById = id => id === 'cfg-ssid' ? ssid : {};
            runtime.setClient({ connected: true, request: async (method, resource) => {
                actions.push(method + ' ' + resource);
                if (outcome !== 'ok') throw Object.assign(new Error('Failed'), { code: outcome });
            } });
            await runtime.context.cfgClearWifi();
            const cleared = result === 'accepted' || result === 'unconfirmed';
            assert.deepEqual(events, result ? [result] : []);
            assert.deepEqual(actions, outcome === 'cancel' ? []
                : cleared ? ['delete wifi/credentials', 'disconnect'] : ['delete wifi/credentials']);
            assert.equal(ssid.value, cleared ? '' : 'Demo');
        }
    });

    it('limits verification retries to the changed resource and ignores unrelated events', async () => {
        const runtime = loadDeviceHttpRuntime();
        const reads = [];
        runtime.setClient({ connected: true, request: async (method, resource) => {
            if (method === 'get') reads.push(resource);
            return { label: 'old' };
        } });
        await runtime.context.cfgSaveDeviceLabel('new');
        const timer = [...runtime.timers.keys()][0];
        runtime.context.evaluateConfigVerification({ wifi_connected: true });
        assert.equal([...runtime.timers.keys()][0], timer);
        const attempts = runtime.run('CONFIG_VERIFICATION_MAX_ATTEMPTS');
        for (let i = 0; i < attempts; i++) await runtime.nextTimer();
        assert.deepEqual(reads, Array(attempts).fill('device'));
        assert.equal(runtime.run('pendingConfigVerification'), null);
        assert.equal(runtime.timers.size, 0);
    });

    it('ignores a late Wi-Fi scan failure when a newer scan is already running', async () => {
        const runtime = loadDeviceHttpRuntime();
        const first = Promise.withResolvers();
        const second = Promise.withResolvers();
        const requests = [first, second];
        const busy = [];
        runtime.context.renderWifiAccessPoints = data => busy.push(data.scanning === true);
        runtime.context.console = { warn() {} };
        runtime.setClient({ connected: true, request: () => requests.shift().promise });
        runtime.run("monitor.commands.add('scan_wifi')");
        const original = runtime.context.cfgRefreshWifiAccessPoints();
        runtime.context.cancelWifiScan();
        const replacement = runtime.context.cfgRefreshWifiAccessPoints();
        const updates = busy.length;
        first.reject(new Error('Cancelled scan'));
        await original;
        assert.equal(busy.length, updates);
        assert.equal(busy.at(-1), true);
        second.reject(new Error('Current scan failed'));
        await replacement;
        assert.equal(busy.at(-1), false);
    });

    it('backs off scan polling and cancels it without restarting the device scan', async () => {
        const runtime = loadDeviceHttpRuntime();
        const calls = [];
        runtime.setClient({ connected: true, request: async (method, resource) => {
            calls.push([method, resource]);
            return { scanning: true };
        } });
        runtime.run("monitor.commands.add('scan_wifi')");
        const scan = runtime.context.cfgRefreshWifiAccessPoints();
        await runtime.context.cfgRefreshWifiAccessPoints();
        const intervals = [];
        for (let i = 0; i < 3; i++) {
            intervals.push([...runtime.timers.values()][0].at - runtime.context.Date.now());
            await runtime.nextTimer();
        }
        assert.deepEqual(intervals, [1000, 2000, 3000]);
        assert.deepEqual(calls, [['post', 'wifi/scans'], ...Array.from({ length: 3 }, () => ['get', 'wifi/access-points'])]);
        runtime.context.document.hidden = true;
        runtime.context.cancelWifiScan();
        await runtime.nextTimer();
        await scan;
        assert.equal(calls.length, 4);
        assert.equal(runtime.run('wifiScanActive'), false);
        assert.equal(runtime.timers.size, 0);
    });

    it('loads settings on demand and shares concurrent refresh reads', async () => {
        const runtime = loadDeviceHttpRuntime();
        const reads = [];
        runtime.setClient({ connected: true, capabilities: {
            resources: ['device', 'health', 'sensing', 'wifi', 'mqtt', 'ota', 'diagnostics'],
            operations: [{ name: 'read_diagnostics' }],
        }, request: async (_method, resource) => { reads.push(resource); return {}; } });
        runtime.run("route = 'tool-monitor'");
        await Promise.all([runtime.context.refreshDirectDevice(), runtime.context.refreshDirectDevice()]);
        assert.deepEqual(reads, ['device', 'health', 'sensing', 'ota']);
        runtime.run("route = 'tool-configure'");
        await runtime.context.refreshDirectDevice();
        assert.deepEqual(reads.slice(4), ['wifi', 'mqtt', 'diagnostics']);
        await runtime.context.refreshDirectDevice();
        assert.equal(reads.length, 7);
    });

    it('shows the connected access point where the device cannot pin one', () => {
        const field = toolContent.configure.match(
            /data-capability-unavailable="([^"]+)"[^>]*>(?:(?!<\/div>).)*<input[^>]*\bid="cfg-access-point"[^>]*\breadonly/s
        );
        assert.ok(field, 'The access point is a read-only field tied to a missing capability');
        const wrapper = { dataset: { capabilityUnavailable: field[1] }, hidden: true };
        const input = { tagName: 'INPUT', value: '' };
        const other = () => ({
            tagName: 'INPUT', value: '', dataset: {}, options: [], add() {},
            classList: { toggle() {} }, setAttribute() {},
        });
        const context = vm.createContext({
            window: { addEventListener() {} }, HTMLElement: class {}, customElements: { get: () => true },
            Option: class { constructor(text, value) { this.text = text; this.value = value; } },
            document: { getElementById: (id) => id === 'cfg-access-point' ? input : other() },
            $: other,
            $$: (selector) => selector === '[data-capability-unavailable]' ? [wrapper] : [],
            toast() {}, track() {}, syncFirmwareUpdateNotice() {}, evaluateConfigVerification() {},
        });
        runSiteScript('docs/web/assets/js/device-session.js', context);
        context.applySensingSnapshot = () => {};
        context.renderConnection = () => {};

        context.applySysinfo({ supports_wifi_bssid: false, wifi_bssid: 'aa:bb:cc:dd:ee:ff' });
        assert.equal(wrapper.hidden, false);
        assert.equal(input.value, 'AA:BB:CC:DD:EE:FF');

        context.applySysinfo({ supports_wifi_bssid: true, wifi_bssid: 'aa:bb:cc:dd:ee:ff' });
        assert.equal(wrapper.hidden, true);
    });

    it('prevents an obsolete refresh from continuing after reconnection', async () => {
        const runtime = loadDeviceHttpRuntime();
        const reads = [];
        let resolveOld;
        runtime.setClient({ connected: true, capabilities: {}, request: async (_method, resource) => {
            reads.push(resource);
            if (reads.length === 1) return new Promise((resolve) => { resolveOld = resolve; });
            return {};
        } });
        runtime.run("route = 'tool-monitor'");
        const old = runtime.context.refreshDirectDevice();
        runtime.run('directResourceSessions.delete(directClient)');
        await runtime.context.refreshDirectDevice();
        resolveOld({});
        assert.equal(await old, false);
        assert.deepEqual(reads, ['device', 'device', 'health', 'sensing']);
    });

    it('retains newer SSE snapshots while an initial GET is pending', async () => {
        const runtime = loadDeviceHttpRuntime();
        let resolveDevice;
        runtime.setClient({ connected: true, capabilities: {}, request: async (_method, resource) => {
            if (resource === 'device') return new Promise((resolve) => { resolveDevice = resolve; });
            return {};
        } });
        runtime.run("route = 'tool-monitor'");
        let label;
        runtime.context.applySysinfo = (snapshot) => { if (snapshot.label) label = snapshot.label; };
        const refresh = runtime.context.refreshDirectDevice();
        runtime.context.rememberDirectResource(runtime.context.testClient, 'device', { label: 'new' });
        resolveDevice({ label: 'old' });
        assert.equal(await refresh, true);
        assert.equal(label, 'new');
    });

    it('stops loading settings resources when the user leaves settings', async () => {
        const runtime = loadDeviceHttpRuntime();
        const reads = [];
        let resolveWifi;
        runtime.setClient({ connected: true, capabilities: {
            resources: ['mqtt'], operations: [{ name: 'read_diagnostics' }],
        }, request: async (_method, resource) => {
            reads.push(resource);
            if (resource === 'wifi') return new Promise((resolve) => { resolveWifi = resolve; });
            return {};
        } });
        const refresh = runtime.context.refreshDirectDevice();
        for (let i = 0; i < 20; i++) await Promise.resolve();
        runtime.run("route = 'tool-monitor'");
        resolveWifi({});
        await refresh;
        assert.deepEqual(reads, ['device', 'health', 'sensing', 'wifi']);
        assert.equal(runtime.run("directResourceSession(directClient).snapshots.has('wifi')"), false);
    });
});

describe('High Accuracy occupancy comparison', () => {
    function fixture({ onSample, initial = {}, chip = 'ESP32-C6' } = {}) {
        let now = 0;
        const events = [];
        const storage = new Map();
        const elements = new Map();
        const writes = [];
        const state = { enabled: true, mode: 'sensing', calibrating: false, ready: true, detector: 'lightweight',
            threshold: 0.62, traffic_generator_mode: 'ping', csi_sample_spacing: 'half_slot', csi_target_pps: 100, ...initial };
        const before = { ...state };
        const client = {
            connected: true,
            capabilities: { features: { csi_sample_spacing: true }, operations: [{ name: 'update_sensing' }], resources: ['diagnostics'] },
            async request(method, resource, data) {
                if (method === 'patch') {
                    writes.push({ ...data });
                    if (data.detector) state.threshold = 0.5;
                    Object.assign(state, data);
                    return { accepted: true };
                }
                if (resource === 'sensing') return { ...state };
                if (!data.fields) return { fields: [{ name: 'csi_occupancy' }] };
                assert.equal(state.detector, 'high_accuracy');
                const occupancy = onSample ? onSample(state, context) :
                    (state.traffic_generator_mode === 'dns' && state.csi_sample_spacing === 'distinct' ? 0.95 : 0.72);
                return { timestamp_ms: now, csi_occupancy: occupancy };
            }
        };
        const context = vm.createContext({
            directClient: client, conn: { deviceId: 'device-A', chip, mode: 'direct' },
            track: (name, params) => events.push([name, { ...params }]),
            monitorReportSampling: null, stopDiagnosticsPolling() {}, syncDiagnosticsPolling() {},
            Date: { now: () => now }, setTimeout: (fn, ms) => { now += ms; queueMicrotask(fn); },
            localStorage: { getItem: k => storage.get(k) || null, setItem: (k, v) => storage.set(k, v),
                removeItem: k => storage.delete(k) },
            $: sel => {
                if (!elements.has(sel)) elements.set(sel, {
                    dataset: {}, addEventListener(type, fn) { this[type] = fn; },
                    removeAttribute(name) { delete this[name]; },
                    showModal() { this.open = true; }, close() { this.open = false; }
                });
                return elements.get(sel);
            }
        });
        runSiteScript('docs/web/assets/js/occupancy-comparison.js', context);
        const api = vm.runInContext('occupancyComparison', context);
        api.init();
        return { client, api, writes, storage, before, state, elements, context, events };
    }

    it('shows both actions disabled in Demo and restores device-specific availability on reconnect', () => {
        const { api, client, context } = fixture();
        const panel = context.$('.js-occ-panel');
        const tune = context.$('.js-occ-start');
        const report = context.$('.js-mon-report-start');
        context.conn.mode = 'demo';
        api.sync();
        assert.equal(panel.hidden, false);
        assert.equal(tune.disabled, true);
        assert.equal(report.disabled, true);

        context.conn.mode = 'direct';
        api.sync();
        assert.equal(panel.hidden, false);
        assert.equal(tune.disabled, false);
        assert.equal(report.disabled, false);

        client.capabilities.features.csi_sample_spacing = false;
        api.sync();
        assert.equal(panel.hidden, true);
        assert.equal(report.disabled, false);
    });

    it('confirms a winning pair, restores detector and threshold, and applies only on request', async () => {
        const f = fixture();
        const result = await f.api.start('compare');
        assert.equal(result.rows.length, 8); // Three generators on C6, two spacings, and two confirmations.
        assert.deepEqual({ ...result.winner }, { traffic_generator_mode: 'dns', csi_sample_spacing: 'distinct' });
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
        assert.equal(f.api.report().complete, true);
        assert.equal(f.api.report().csi_target_pps, 100);
        assert.deepEqual({ ...f.api.report().recommended }, { ...result.winner });
        assert.equal(f.elements.get('.js-occ-apply').hidden, false);
        assert.deepEqual(f.events, [
            ['autotune_start', {}],
            ['autotune_end', { result: 'success', recommendation: 'change', ...result.winner }]
        ]);
        const count = f.writes.length;
        await f.api.start('apply');
        assert.deepEqual(f.events.slice(2), [['autotune_applied', { ...result.winner }]]);
        assert.deepEqual(f.writes.slice(count), [{ ...result.winner }]);
        assert.equal(f.state.detector, 'lightweight');
        assert.equal(f.state.threshold, 0.62);
    });

    it('opens live progress, resumes the same run after closing, and keeps its result available', async () => {
        const progress = [];
        const estimates = new Set();
        const f = fixture({ onSample() {
            const get = f.context.$;
            const dialog = get('.js-occ-dialog');
            assert.ok(dialog.open);
            assert.equal(get('.js-occ-test').dataset.state, 'active');
            progress.push(get('.js-occ-progress').value);
            estimates.add(get('.js-occ-eta').textContent);
            if (progress.length === 2) {
                dialog.close();
                assert.equal(dialog.open, false);
                get('.js-occ-start').click();
                assert.ok(dialog.open);
            }
            return 0.8;
        } });
        const get = f.context.$;
        await get('.js-occ-start').click();
        assert.ok(progress.some(value => value > 0 && value < get('.js-occ-progress').max));
        assert.ok(estimates.size > 1);
        assert.equal(get('.js-occ-test').dataset.state, 'done');
        assert.equal(get('.js-occ-confirm').dataset.state, 'skipped');
        assert.equal(get('.js-occ-recover').dataset.state, 'done');
        assert.ok(get('.js-occ-measure').hidden);
        get('.js-occ-dialog').close();
        const writes = f.writes.length;
        await get('.js-occ-start').click();
        assert.ok(get('.js-occ-dialog').open);
        assert.equal(f.writes.length, writes);
        assert.deepEqual(f.events, [
            ['autotune_start', {}],
            ['autotune_end', { result: 'success', recommendation: 'keep',
                traffic_generator_mode: 'ping', csi_sample_spacing: 'half_slot' }]
        ]);
    });

    it('reports no recommendation when the baseline has insufficient samples', async () => {
        const f = fixture({ onSample: () => undefined });
        await f.api.start('compare');
        assert.deepEqual(f.events.at(-1), ['autotune_end', { result: 'success', recommendation: 'none' }]);
    });

    it('keeps the original pair on a tie and excludes stale samples', async () => {
        const f = fixture({ onSample: () => 0.8 });
        f.client.request = ((request) => async (...args) => {
            const response = await request(...args);
            if (response.timestamp_ms !== undefined && f.state.csi_sample_spacing === 'distinct') response.timestamp_ms = 42;
            return response;
        })(f.client.request);
        const result = await f.api.start('compare');
        assert.ok(result.rows.some(row => row.reason === 'Insufficient fresh samples'));
        assert.ok(!result.winner);
        assert.deepEqual(f.state, f.before);
    });

    for (const [scenario, original, rawMedian, rawP10, expected] of [
        ['switches from ping at the raw preference limits', 'ping', 0.97, 0.91, 'wifi_raw'],
        ['keeps raw at comparable occupancy', 'wifi_raw', 0.97, 0.91, null],
        ['chooses ping when raw falls behind on median', 'dns', 0.969, 0.96, 'ping'],
        ['chooses ping when raw falls behind on P10', 'wifi_raw', 0.98, 0.909, 'ping'],
    ]) {
        it(scenario, async () => {
            let samples = 0;
            const f = fixture({ chip: 'ESP32-C5', initial: { traffic_generator_mode: original }, onSample: state => {
                const lowerTail = samples++ % 30 < 5;
                if (state.traffic_generator_mode === 'ping') return lowerTail ? 0.96 : 0.98;
                if (state.traffic_generator_mode === 'wifi_raw' && state.csi_sample_spacing === 'half_slot')
                    return lowerTail ? rawP10 : rawMedian;
                return 0.75;
            } });
            await f.api.start('compare');
            const report = f.api.report();
            assert.equal(report.recommended?.traffic_generator_mode ?? null, expected);
            if (expected) {
                assert.equal(report.recommended.csi_sample_spacing, 'half_slot');
                assert.deepEqual(Array.from(report.measurements.filter(row => row.repeat), row => row.traffic_generator_mode),
                    [original, expected]);
            }
            assert.deepEqual(f.state, f.before);
        });
    }

    it('withholds raw when confirmation falls behind a competing source despite beating the original', async () => {
        let samples = 0;
        const f = fixture({ chip: 'ESP32-C5', initial: { traffic_generator_mode: 'external' }, onSample: state => {
            if (state.traffic_generator_mode === 'ping') return 0.98;
            if (state.traffic_generator_mode === 'wifi_raw' && state.csi_sample_spacing === 'distinct')
                return ++samples <= 30 ? 0.98 : 0.90;
            return 0.40;
        } });
        await f.api.start('compare');
        const report = f.api.report();
        assert.equal(report.measurements.at(-1).traffic_generator_mode, 'wifi_raw');
        assert.equal(report.measurements.at(-1).repeat, true);
        assert.equal(report.recommended, null);
        assert.deepEqual(f.state, f.before);
    });

    it('withholds a recommendation when the second measurement loses its advantage', async () => {
        let winnerSamples = 0;
        const f = fixture({ onSample: state => {
            if (state.traffic_generator_mode !== 'dns' || state.csi_sample_spacing !== 'distinct') return 0.70;
            return ++winnerSamples <= 30 ? 0.90 : 0.70;
        } });
        const result = await f.api.start('compare');
        assert.equal(result.rows.filter(row => row.repeat).length, 2);
        assert.ok(!result.winner);
        assert.deepEqual(f.state, f.before);
    });

    it('restores on cancellation and retries recovery only for the matching device', async () => {
        let cancel = true;
        const f = fixture({ onSample: () => {
            if (cancel) f.elements.get('.js-occ-cancel').click();
            else f.client.connected = false;
            return 0.75;
        } });
        let result = await f.api.start('compare');
        assert.match(result.status, /cancelled/i);
        assert.deepEqual(f.state, f.before);
        cancel = false;
        result = await f.api.start('compare');
        assert.match(result.status, /restoration pending/i);
        assert.equal(f.storage.size, 1);
        f.client.connected = true;
        f.context.conn.deviceId = 'device-B';
        assert.equal(await f.api.start('restore'), undefined);
        assert.equal(f.state.detector, 'high_accuracy');
        f.context.conn.deviceId = 'device-A';
        await f.api.start('restore');
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
        assert.deepEqual(f.events, [
            ['autotune_start', {}], ['autotune_end', { result: 'cancelled' }],
            ['autotune_start', {}], ['autotune_end', { result: 'failure' }]
        ]);
    });

    it('leaves read-only devices alone and rejects an obsolete recommendation', async () => {
        const f = fixture();
        f.client.capabilities.features.csi_sample_spacing = false;
        await f.api.start('compare');
        assert.equal(f.writes.length, 0);
        assert.deepEqual(f.events, []);
        f.client.capabilities.features.csi_sample_spacing = true;
        await f.api.start('compare');
        f.state.threshold = 0.78;
        const count = f.writes.length;
        await f.api.start('apply');
        assert.equal(f.writes.length, count);
        assert.deepEqual(f.events.map(([name]) => name), ['autotune_start', 'autotune_end']);
    });
});

describe('Web Monitor diagnostic report', () => {
    it('calculates min, median, and max for sampled rate values', () => {
        const runtime = loadDeviceHttpRuntime();
        const calc = runtime.context.calculateRateStats;
        assert.deepEqual({ ...calc([10, 20, 30, 40, 50]) }, { min: 10, median: 30, max: 50 });
        assert.deepEqual({ ...calc([10, 20, 30, 40]) }, { min: 10, median: 25, max: 40 });
        assert.deepEqual({ ...calc([5]) }, { min: 5, median: 5, max: 5 });
        assert.deepEqual({ ...calc([]) }, { min: null, median: null, max: null });
        assert.deepEqual({ ...calc([null, undefined, NaN]) }, { min: null, median: null, max: null });
    });

    it('redacts sensitive identifiers while preserving multicast, loopback, and broadcast', () => {
        const runtime = loadDeviceHttpRuntime();
        const redact = runtime.context.redactDiagnosticReport;
        const payload = {
            device: {
                name: 'Living Room ESP32',
                label: 'Living Room',
                hostname: 'espectre-livingroom',
                device_id: '30aea4070a240001',
            },
            wifi: {
                ssid: 'Home_IoT_5G',
                passphrase: 'SuperPassphrase',
                private_key: 'MyPrivateKey',
                sta_ip: '192.168.1.105',
                sta_mac: '30:ae:a4:07:0a:24',
                gateway_ip: '192.168.1.1',
                bssid: 'aa:bb:cc:dd:ee:ff',
                credentials: { username: 'admin', password: 'SecretPassword' },
                password: 'SecretPassword',
                password_configured: true,
                multicast_ip: '239.255.255.250',
                multicast_mac: '01:00:5e:00:00:01',
                broadcast_ip: '255.255.255.255',
                broadcast_mac: 'ff:ff:ff:ff:ff:ff',
                loopback_ip: '127.0.0.1',
                apply_message: 'Device Living Room ESP32 connected to Home_IoT_5G at 192.168.1.105 via espectre-livingroom.local'
            }
        };

        const result = redact(payload);
        assert.equal(result.device.name, '<redacted_name>');
        assert.equal(result.device.label, '<redacted_label>');
        assert.equal(result.device.hostname, '<redacted_hostname>');
        assert.equal(result.device.device_id, '30ae...0001');

        assert.equal(result.wifi.ssid, '<redacted_ssid>');
        assert.equal(result.wifi.passphrase, '[REDACTED]');
        assert.equal(result.wifi.private_key, '[REDACTED]');
        assert.equal(result.wifi.credentials, undefined);
        assert.equal(result.wifi.password, '[REDACTED]');
        assert.equal(result.wifi.password_configured, true);
        assert.equal(result.wifi.sta_ip, '192.168.x.x');
        assert.equal(result.wifi.sta_mac, '30:ae:**:**:**:**');
        assert.equal(result.wifi.gateway_ip, '192.168.x.x');
        assert.equal(result.wifi.bssid, 'aa:bb:**:**:**:**');

        assert.equal(result.wifi.broadcast_ip, '255.255.255.255');
        assert.equal(result.wifi.broadcast_mac, 'ff:ff:ff:ff:ff:ff');
        assert.equal(result.wifi.multicast_ip, '239.255.255.250');
        assert.equal(result.wifi.multicast_mac, '01:00:5e:00:00:01');
        assert.equal(result.wifi.loopback_ip, '127.0.0.1');

        assert.equal(
            result.wifi.apply_message,
            'Device <redacted_name> connected to <redacted_ssid> at 192.168.x.x via <redacted_hostname>.local'
        );
    });

    it('masks IPv6 identifiers and suppresses text when an identity read fails', () => {
        const { context } = loadDeviceHttpRuntime();
        const report = context.redactDiagnosticReport({
            device: { name: 'Office' }, wifi: { ssid: 'Guest' },
            diagnostics: { recent_logs: [{ message: 'Peers [fe80::1234%en0], ::ffff:10.20.30.40 and ff02::1 via ::1. Peer 2001:db8::2.' }] }
        });
        assert.equal(report.diagnostics.recent_logs[0].message,
            'Peers [<redacted_ipv6>], <redacted_ipv6> and ff02::1 via ::1. Peer <redacted_ipv6>.');
        for (const resource of [{ device: {}, wifi: { ssid: 'Guest' } }, { device: { name: 'Office' }, wifi: {} }]) {
            const partial = context.redactDiagnosticReport({
                ...resource, fault_events: [{ fault: { message: 'Office failed to join Guest at 10.20.30.40' } }]
            });
            assert.equal(partial.fault_events[0].fault.message, '[REDACTED]');
        }
    });

    it('redacts short and overlapping identities in messages while retaining protocol identifiers', () => {
        const { context } = loadDeviceHttpRuntime();
        const capabilities = {
            resources: ['sensing'], events: ['fault'],
            operations: [{ name: 'update_sensing', method: 'PATCH', path: 'sensing', fields: ['threshold'] }]
        };
        const report = context.redactDiagnosticReport({
            device: { name: 'TV', label: 'T' },
            wifi: { ssid: 'TV.[1]', apply_message: 'TV / t / tv.[1]' },
            fault_events: [{ fault: { message: 't / TV' } }],
            capabilities
        });
        assert.equal(report.wifi.apply_message, '<redacted_name> / <redacted_label> / <redacted_ssid>');
        assert.equal(report.fault_events[0].fault.message, '<redacted_label> / <redacted_name>');
        assert.deepEqual(JSON.parse(JSON.stringify(report.capabilities)), capabilities);

        const collision = context.redactDiagnosticReport({
            device: { name: 'update_sensing' }, wifi: { ssid: 'AB', apply_message: 'Connected to AB' }, capabilities
        });
        assert.equal(collision.capabilities.operations[0].name, 'update_sensing');
        assert.equal(collision.wifi.apply_message, 'Connected to <redacted_ssid>');
    });

    it('exports faults only from the current Direct session', async () => {
        const runtime = loadDeviceHttpRuntime();
        runtime.context.$ = () => null;
        const client = () => ({ connected: true, request: async (_method, resource) => {
            if (resource === 'device') return { name: 'Example' };
            if (resource === 'wifi') return { ssid: 'Guest' };
            return { csi_accepted_pps: 0 };
        } });
        runtime.setClient(client());
        runtime.context.ingestDirectEvent('fault', { code: 'old_device' });
        runtime.setClient(client());
        runtime.context.ingestDirectEvent('fault', { code: 'current_device' });
        const result = runtime.context.monitorStartDiagnosticReport({ sampleDurationSec: 1 });
        await runtime.nextTimer();
        const report = await result;
        assert.deepEqual(Array.from(report.fault_events, event => event.fault.code), ['current_device']);
        assert.equal(report.sampling.status, 'complete');
        assert.equal(report.sampling.rates.csi_accepted_pps.median, 0);
    });

    it('keeps a cancelled resource read from publishing over a new report', async () => {
        const runtime = loadDeviceHttpRuntime();
        const result = { hidden: true };
        runtime.context.$ = selector => selector === '.js-mon-report-result' ? result : null;
        let finishRead;
        runtime.setClient({ connected: true, request: async (_method, resource) => {
            if (resource === 'device') return new Promise(resolve => { finishRead = resolve; });
            return { csi_accepted_pps: 1 };
        } });
        const first = runtime.context.monitorStartDiagnosticReport({ sampleDurationSec: 1 });
        await runtime.nextTimer();
        runtime.context.monitorCancelDiagnosticReport();
        assert.equal(await first, null);
        const second = runtime.context.monitorStartDiagnosticReport({ sampleDurationSec: 3 });
        finishRead({ name: 'old device' });
        await runtime.nextTimer();
        assert.equal(result.hidden, true);
        runtime.context.monitorCancelDiagnosticReport();
        assert.equal(await second, null);
    });

    it('flags a report with device state but no usable diagnostic samples', async () => {
        const runtime = loadDeviceHttpRuntime();
        runtime.context.$ = () => null;
        let polls = 0;
        runtime.setClient({ connected: true, request: async (_method, resource) => {
            if (resource === 'device') return { frontend: 'native' };
            if (resource === 'diagnostics' && ++polls === 1) throw new Error('timeout');
            return { csi_accepted_pps: null };
        } });
        const pending = runtime.context.monitorStartDiagnosticReport({ sampleDurationSec: 1 });
        await runtime.nextTimer();
        const report = await pending;
        assert.equal(report.device.frontend, 'native');
        assert.equal(report.sampling.samples_collected, 0);
        assert.equal(report.sampling.status, 'no_samples');
        assert.equal(report.sampling.rates.csi_accepted_pps.median, null);
    });

    it('samples diagnostics rates, gathers resources, and exposes copy/download actions', async () => {
        const runtime = loadDeviceHttpRuntime();
        const elements = new Map();
        const element = (selector) => {
            if (!elements.has(selector)) {
                elements.set(selector, {
                    textContent: '',
                    hidden: false,
                    disabled: false,
                    focus() { this.focused = true; }
                });
            }
            return elements.get(selector);
        };
        const prev$ = runtime.context.$;
        runtime.context.$ = (selector) => {
            if (selector.startsWith('.js-mon-diag-report') || selector.startsWith('.js-mon-report')) {
                return element(selector);
            }
            return prev$(selector);
        };

        const diagnosticsData = {
            csi_occupancy: 0.85,
            csi_accepted_pps: 98.5,
            csi_filtered_pps: 1.2,
            csi_hw_error_pps: 0.0,
            wifi_rssi_dbm: -68,
            csi_missing_slots_pps: 0,
            wifi_channel: 6
        };

        const requests = [];
        runtime.setClient({
            connected: true,
            request: async (method, resource, params) => {
                requests.push([method, resource, params]);
                if (resource === 'diagnostics') {
                    if (!params.fields) return { fields: Object.keys(diagnosticsData).map(name => ({ name })) };
                    assert.ok(params.fields.every(field => Object.hasOwn(diagnosticsData, field)));
                    return Object.fromEntries(params.fields.map(name => [name, diagnosticsData[name]]));
                }
                if (resource === 'device') return { name: 'Sensor 1', device_id: '1122334455667788' };
                if (resource === 'wifi') return { ssid: 'LabWiFi', sta_ip: '10.0.0.45', sta_mac: '12:34:56:78:9a:bc' };
                return {};
            }
        });

        runtime.run("route = 'tool-monitor'");
        runtime.context.ingestDirectEvent('fault', { message: 'Synthetic fault', code: 42 });

        runtime.context.window.navigator = { userAgent: 'Chrome/151.0.0.0' };
        runSiteScript('docs/web/assets/js/browser-support.js', runtime.context);
        const reportPromise = runtime.context.monitorStartDiagnosticReport({
            sampleDurationSec: 1,
            sampleIntervalMs: 500
        });

        assert.equal(element('.js-mon-report-start').disabled, true);
        assert.equal(element('.js-mon-report-progress').hidden, false);
        assert.equal(element('.js-mon-report-track').value, 0);

        await runtime.nextTimer();
        assert.equal(element('.js-mon-report-track').value, 50);
        await runtime.nextTimer();
        const report = await reportPromise;

        assert.equal(element('.js-mon-report-progress').hidden, true);
        assert.equal(element('.js-mon-report-result').hidden, false);
        assert.equal(element('.js-mon-report-start').disabled, false);
        assert.equal(element('.js-mon-report-track').value, 100);
        assert.equal(element('.js-mon-report-copy').focused, true);

        const json = element('.js-mon-report-preview').textContent;
        assert.ok(json.length > 0);

        assert.equal(report.client.browser_version, '151.0.0.0');
        assert.equal(report.diagnostics.csi_missing_slots_pps, 0);
        assert.equal(report.diagnostics.wifi_channel, 6);
        assert.equal(report.sampling.wifi_rssi_dbm.min, -68);
        assert.equal(report.sampling.duration_seconds, 1);
        assert.equal(report.sampling.rates.csi_accepted_pps.min, 98.5);
        assert.equal(report.sampling.rates.csi_accepted_pps.max, 98.5);
        assert.equal(report.device.name, '<redacted_name>');
        assert.equal(report.wifi.ssid, '<redacted_ssid>');
        assert.equal(report.wifi.sta_ip, '10.0.x.x');
        assert.equal(report.fault_events.length, 1);
        assert.equal(report.fault_events[0].fault.message, 'Synthetic fault');

        let copied;
        runtime.context.navigator = { clipboard: { writeText: async value => { copied = value; } } };
        await runtime.context.monitorCopyDiagnosticReport();
        assert.equal(copied, '```json\n' + json + '\n```');

        let downloaded;
        const link = { click() { this.clicked = true; } };
        runtime.context.Blob = Blob;
        runtime.context.URL = class extends URL {
            static createObjectURL(blob) { downloaded = blob; return 'blob:report'; }
            static revokeObjectURL() {}
        };
        runtime.context.document.createElement = () => link;
        runtime.context.document.body = { appendChild() {}, removeChild() {} };
        runtime.context.monitorDownloadDiagnosticReport();
        assert.equal(link.clicked, true);
        assert.equal(await downloaded.text(), json);
        assert.equal(downloaded.type, 'application/json');

        const pendingPromise = runtime.context.monitorStartDiagnosticReport({ sampleDurationSec: 5, sampleIntervalMs: 1000 });
        assert.equal(element('.js-mon-report-progress').hidden, false);
        assert.equal(element('.js-mon-report-track').value, 0);
        runtime.context.monitorCancelDiagnosticReport();
        assert.equal(element('.js-mon-report-progress').hidden, true);
        assert.equal(element('.js-mon-report-start').disabled, false);
        const cancelled = await pendingPromise;
        assert.equal(cancelled, null);

        runtime.context.resetMonitorReportView();
        assert.equal(element('.js-mon-report-result').hidden, true);
        assert.equal(element('.js-mon-report-preview').textContent, '');
    });
});

let ImprovSerial;
let ESPLoader;
let Transport;
before(async () => {
    const { outputFiles } = await build({ ...serialConfig, write: false });
    ({ ImprovSerial, ESPLoader, Transport } = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].contents).toString('base64')}`));
});

describe('Improv Serial initialization', () => {
    function device(onCommand) {
        let input;
        const commands = [];
        const port = {
            readable: new ReadableStream({ start(controller) { input = controller; } }),
            writable: new WritableStream({
                write(packet) {
                    commands.push(packet[9]);
                    onCommand(packet[9], reply, commands);
                },
            }),
        };
        function reply(type, data) {
            const bytes = [...SERIAL_PACKET_HEADER, type, data.length, ...data];
            const frame = Uint8Array.from([...bytes, bytes.reduce((sum, value) => sum + value, 0) & 0xff, 10]);
            for (let offset = 0; offset < frame.length; offset += 64) {
                input.enqueue(frame.subarray(offset, offset + 64));
            }
        }
        const serial = new ImprovSerial(port, { log() {}, debug() {}, error() {} });
        return { serial, port, commands };
    }

    it('settles a silent probe and releases the pending RPC and serial reader', async () => {
        const { serial, port, commands } = device(() => {});
        await assert.rejects(serial.initialize(20));
        assert.deepEqual(commands, [2]);
        assert.equal(serial._rpcFeedback, undefined);
        assert.equal(port.readable.locked, false);
        assert.equal(port.writable.locked, false);
    });

    it('propagates device errors and closes the probe', async () => {
        const { serial, port } = device((command, reply) => {
            reply(ImprovSerialMessageType.ERROR_STATE, [2]);
        });
        await assert.rejects(serial.initialize(1000), /UNKNOWN_RPC_COMMAND/);
        assert.equal(serial._rpcFeedback, undefined);
        assert.equal(port.readable.locked, false);
    });

    it('reads the complete settings URL across USB transfers after provisioning', async () => {
        const url = 'https://espectre.dev/tools/device-settings/?target=192.168.254.254';
        const { serial } = device((cmd, reply) => {
            if (cmd === 2) {
                reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
            } else if (cmd === 3) {
                reply(ImprovSerialMessageType.RPC_RESULT, [cmd, 0]);
            } else if (cmd === 1) {
                reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.PROVISIONING]);
                reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.PROVISIONED]);
                const bytes = new TextEncoder().encode(url);
                reply(ImprovSerialMessageType.RPC_RESULT, [cmd, bytes.length + 1, bytes.length, ...bytes]);
            }
        });
        try {
            await serial.initialize();
            await serial.provision('lab', 'test', 2000);
            assert.equal(serial.nextUrl, url);
        } finally {
            await serial.close();
        }
    });

    it('rejects stale connected state and a credential error while reprovisioning', async () => {
        const { serial } = device((cmd, reply) => {
            if (cmd === 2) {
                reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.PROVISIONED]);
                reply(ImprovSerialMessageType.RPC_RESULT, [cmd, 0]);
            } else if (cmd === 3) {
                reply(ImprovSerialMessageType.RPC_RESULT, [cmd, 0]);
            } else {
                reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.PROVISIONED]);
                setTimeout(() => reply(ImprovSerialMessageType.ERROR_STATE, [3]), 600);
            }
        });
        try {
            await serial.initialize();
            await assert.rejects(serial.provision('lab', 'wrong', 1500), /UNABLE_TO_CONNECT/);
        } finally {
            await serial.close();
        }
    });

    for (const state of [ImprovSerialCurrentState.READY, ImprovSerialCurrentState.PROVISIONED]) {
        it(`retries a booting device and initializes state ${state}`, async () => {
            const url = 'http://espectre.local';
            const { serial, port, commands } = device((command, reply, sent) => {
                const result = (values) => {
                    const data = values.flatMap((value) => [value.length, ...new TextEncoder().encode(value)]);
                    reply(ImprovSerialMessageType.RPC_RESULT, [command, data.length, ...data]);
                };
                if (sent.length === 1) return;
                if (command === 2) {
                    reply(ImprovSerialMessageType.CURRENT_STATE, [state]);
                    if (state === ImprovSerialCurrentState.PROVISIONED) result([url]);
                } else if (command === 3) {
                    result(['ESPectre', '1.0.0', 'ESP32', 'test-device']);
                }
            });
            try {
                const info = await serial.initialize(2000);
                assert.equal(info.firmware, 'ESPectre');
                assert.equal(serial.state, state);
                assert.equal(serial.nextUrl, state === ImprovSerialCurrentState.PROVISIONED ? url : undefined);
                assert.deepEqual(commands, [2, 2, 3]);
            } finally {
                await serial.close();
            }
            assert.equal(port.readable.locked, false);
        });
    }
});

function loadDemoMonitor() {
    let now = 0;
    let connect;
    let tick;
    const elements = new Map();
    const element = (key) => {
        if (!elements.has(key)) elements.set(key, {
            value: '', dataset: {}, options: [], listeners: {},
            classList: { toggle() {}, remove() {} },
            setAttribute() {},
            replaceChildren(...options) { this.options = options; },
            addEventListener(type, handler) { this.listeners[type] = handler; },
        });
        return elements.get(key);
    };
    const context = vm.createContext({
        window: { addEventListener() {} }, HTMLElement: class {}, AbortController,
        directResourceSessions: new WeakMap(),
        Option: class { constructor(text, value) { this.text = text; this.value = value; this.dataset = {}; } },
        customElements: { get: () => true },
        Date: class extends Date { static now() { return now; } },
        document: { getElementById: element },
        $: (selector) => selector === '.js-mon-chart' ? null : element(selector),
        $$: () => [],
        setTimeout: (callback) => { connect = callback; return 1; },
        setInterval: (callback) => { tick = callback; return 1; },
        requestAnimationFrame: () => 1, cancelAnimationFrame() {},
        toast() {}, track() {}, cancelDirectDiscovery() {},
        evaluateConfigVerification() {},
        monitorEditOrCancel() {},
        monitorPublishCommand() { assert.fail('Demo must not send device commands'); },
    });
    for (const file of ['device-session', 'occupancy-comparison', 'motion-hit-limits', 'monitor-tool']) {
        runSiteScript(`docs/web/assets/js/${file}.js`, context);
    }
    const state = vm.runInContext('conn', context);
    Object.assign(context, {
        rememberConnectionOrigin() {}, connectionParams: () => ({}),
        syncFirmwareUpdateNotice() {}, markToolReady() {}, renderTelemetry() {},
        syncDiagnosticsPolling() {},
    });
    context.setStatus = (status) => { state.status = status; };
    context.applySysinfo = context.applySensingSnapshot;
    context.applyRemoteThreshold = (threshold) => { state.threshold = Number(threshold); };
    context.monitorInit();
    vm.runInContext("route = 'tool-monitor'", context);

    const demo = {
        state, element, context,
        simulateMotion: context.simulateDemoMotion,
        chartTimes: () => Array.from(vm.runInContext('monitor.points', context), point => point.at),
        feedAt(time, score) {
            now = time;
            context.monitorFeed(score, state.threshold);
            return vm.runInContext('monitor.points.at(-1)', context);
        },
        changeThreshold(value) {
            const input = element('sense-threshold');
            input.value = value;
            input.valueAsNumber = value === '' ? NaN : Number(value);
            input.listeners.change();
            return input.value;
        },
        nextReading() {
            now += context.evaluationIntervalMs();
            tick();
            return vm.runInContext('monitor.points.at(-1)', context);
        },
        connect() {
            state.status = 'disconnected';
            context.connectDemo();
            connect();
        },
        connectDirect(capabilities) {
            const requests = [];
            context.testClient = { connected: true, capabilities, request: async (method, resource, params) => {
                if ('threshold' in params) requests.push([method, resource, params.threshold]);
                else requests.push([method, resource, params.motion_on_hits, params.motion_off_hits]);
                return {};
            } };
            vm.runInContext("directClient = testClient; conn.mode = 'direct'", context);
            context.applySensingSnapshot({});
            return requests;
        },
        limits: context.window.ESPectreMotionHitLimits,
        maxima: () => [element('sense-motion-on').max, element('sense-motion-off').max].map(Number),
        limitNoticeHidden: () => element('sense-motion-hits-help').hidden,
        hits: () => [element('sense-motion-on').value, element('sense-motion-off').value].map(Number),
        setHits(on, off) {
            element('sense-motion-on').value = String(on);
            element('sense-motion-off').value = String(off);
            element('sense-motion-on').listeners.change();
        },
        // Simulates a tool view change, which reapplies the demo snapshot to fresh inputs.
        reapplySnapshot() {
            element('sense-motion-on').value = '';
            element('sense-motion-off').value = '';
            context.applySensingSnapshot(vm.runInContext('demoSysinfoSnapshot', context));
        },
        sample(above) {
            state.movement = above ? 1 : 0;
            vm.runInContext(`demoInputEnergy = ${above ? 1 : 0}`, context);
            const point = demo.nextReading();
            assert.equal(point.m >= point.t, above, 'Hits must not alter the movement score');
            assert.equal(point.on, state.motion, 'Chart and live state must agree');
            return point.on;
        },
        samples: (pattern) => [...pattern].map((above) => demo.sample(above === '1')),
    };
    demo.connect();
    return demo;
}

describe('Monitor motion hits', () => {
    it('keeps the first timestamp and the last score in each burst of readings', () => {
        const demo = loadDemoMonitor();
        demo.state.evaluationIntervalMs = 100;
        for (const time of [0, 20, 40, 60, 80, 100, 120]) {
            const score = time / 200;
            assert.equal(demo.feedAt(time, score).m, score);
        }
        assert.deepEqual(demo.chartTimes(), [0, 60, 120]);
    });

    it('restores invalid thresholds without sending a change and accepts explicit zero', () => {
        const demo = loadDemoMonitor();
        const requests = demo.connectDirect({});
        const previous = demo.state.threshold;
        for (const invalid of ['', '-0.1', '1.1']) {
            assert.equal(demo.changeThreshold(invalid), String(previous));
            assert.equal(demo.state.threshold, previous);
        }
        assert.deepEqual(requests, []);
        demo.changeThreshold('0');
        assert.deepEqual(requests, [['patch', 'sensing', 0]]);
        assert.equal(demo.changeThreshold(''), '0');
        assert.equal(requests.length, 1);
    });

    it('retains the time series at the fastest supported evaluation intervals', () => {
        for (const interval of [10, 15, 16, 250]) {
            const demo = loadDemoMonitor();
            demo.state.evaluationIntervalMs = interval;
            const times = Array.from({ length: 200 }, (_, i) => (i + 1) * interval);
            for (const _ of times) demo.nextReading();
            assert.deepEqual(demo.chartTimes(), times);
        }
    });

    it('simulates a finite pulse through the normal threshold and reading counts', () => {
        for (const tool of ['monitor', 'theremin']) {
            assert.match(toolContent[tool], /<button\b[^>]*type="button"[^>]*\bjs-simulate-motion\b[^>]*>/);
        }
        const demo = loadDemoMonitor();
        const onHits = 12;
        const offHits = 2;
        demo.setHits(onHits, offHits);
        demo.simulateMotion();
        const readings = Array.from({ length: 32 }, () => demo.nextReading());
        const rise = readings.findIndex(p => p.m >= p.t);
        const fall = readings.findIndex((p, i) => i > rise && p.m < p.t);
        assert.ok(rise >= 0 && fall >= rise + onHits);
        assert.equal(readings.findIndex(p => p.on), rise + onHits - 1);
        assert.equal(readings.findIndex((p, i) => i >= fall && !p.on), fall + offHits - 1);
        assert.equal(demo.state.motion, false);

        demo.simulateMotion();
        demo.connect();
        assert.ok(Array.from({ length: onHits }, () => demo.nextReading()).every(p => p.m < p.t));
    });

    it('limits writes to the range the connected device lists', () => {
        const monitor = loadDemoMonitor();
        const capped = monitor.connectDirect({ limits: { motion_hits: { min: 1, max: 20 } } });
        assert.deepEqual(monitor.maxima(), [20, 20]);
        assert.equal(monitor.limitNoticeHidden(), false);
        monitor.setHits(21, 20);
        monitor.setHits(20, 240);
        monitor.setHits(20, 1);
        assert.deepEqual(capped, [['patch', 'sensing', 20, 1]]);

        const full = monitor.connectDirect({ limits: { motion_hits: monitor.limits } });
        assert.deepEqual(monitor.maxima(), [monitor.limits.max, monitor.limits.max]);
        assert.equal(monitor.limitNoticeHidden(), true);
        monitor.setHits(1, monitor.limits.max);
        assert.deepEqual(full, [['patch', 'sensing', 1, monitor.limits.max]]);
    });

    it('treats a device that lists no motion hit limits as accepting up to 20', () => {
        const monitor = loadDemoMonitor();
        for (const capabilities of [{}, { limits: { motion_hits: { min: 1, max: monitor.limits.max + 1 } } }]) {
            monitor.connectDirect(capabilities);
            assert.deepEqual(monitor.maxima(), [20, 20]);
            assert.equal(monitor.limitNoticeHidden(), false);
        }
    });

    it('counts an exact threshold match as a motion reading in Demo mode', () => {
        const demo = loadDemoMonitor();
        const firstScore = demo.nextReading().m;
        // Restart the simulation to replay the same score at the new threshold.
        demo.connect();
        demo.setHits(1, 1);
        demo.changeThreshold(String(firstScore));
        const reading = demo.nextReading();
        assert.equal(reading.m, reading.t);
        assert.equal(reading.on, true);
        assert.equal(demo.state.motion, true);
    });

    it('requires consecutive opposite readings before changing state', () => {
        const demo = loadDemoMonitor();
        demo.setHits(3, 2);
        assert.deepEqual(demo.samples('110'), [false, false, false], 'An idle reading restarts the on count');
        assert.deepEqual(demo.samples('111'), [false, false, true]);
        assert.deepEqual(demo.samples('0100'), [true, true, true, false], 'A motion reading restarts the off count');
    });

    it('applies the bounds of the accepted hit range', () => {
        const demo = loadDemoMonitor();
        for (const count of [demo.limits.min, demo.limits.max]) {
            demo.setHits(count, count);
            for (const above of [true, false]) {
                for (let i = 1; i <= count; i++) assert.equal(demo.sample(above), i === count ? above : !above);
            }
        }
    });

    it('discards pending readings when the settings change', () => {
        const demo = loadDemoMonitor();
        demo.setHits(3, 2);
        demo.sample(true);
        demo.setHits(2, 3);
        assert.deepEqual(demo.samples('11'), [false, true]);
        assert.deepEqual(demo.samples('000'), [true, true, false]);
    });

    it('keeps valid settings across tool views and ignores invalid ones', () => {
        const demo = loadDemoMonitor();
        demo.setHits(5, 6);
        demo.reapplySnapshot();
        assert.deepEqual(demo.hits(), [5, 6]);
        demo.setHits(0, 1);
        demo.reapplySnapshot();
        assert.deepEqual(demo.hits(), [5, 6]);
        demo.setHits(demo.limits.min, demo.limits.max + 1);
        demo.reapplySnapshot();
        assert.deepEqual(demo.hits(), [5, 6]);
    });

    it('restores the default settings for a new demo session', () => {
        const demo = loadDemoMonitor();
        const defaults = demo.hits();
        demo.setHits(1, 1);
        demo.sample(true);
        demo.connect();
        assert.equal(demo.state.motion, false);
        assert.deepEqual(demo.hits(), defaults);
        const [onHits] = defaults;
        for (let i = 1; i <= onHits; i++) assert.equal(demo.sample(true), i === onHits);
    });
});

describe('website tool contracts', () => {
    it('simulates motion from captured touch and pen drags while preserving mouse input', () => {
        let now = 0;
        const context = vm.createContext({
            HTMLElement: class {},
            customElements: { get: () => true },
            performance: { now: () => now },
        });
        runSiteScript('docs/web/assets/js/device-session.js', context);
        vm.runInContext("conn.mode = 'demo'", context);
        let captured = null;
        const surface = { setPointerCapture: (id) => { captured = id; } };
        const event = (pointerType, clientX, onSurface = true) => ({
            pointerType, clientX, clientY: 0, pointerId: 7, isPrimary: true,
            target: { closest: () => onSurface ? surface : null },
        });
        const energy = () => vm.runInContext('demoInputEnergy', context);

        for (const type of ['touch', 'pen']) {
            vm.runInContext('demoInputEnergy = 0', context);
            context.demoStartPointer(event(type, 0, false));
            now += 100;
            context.demoTrackPointer(event(type, 180, false));
            assert.equal(energy(), 0);

            context.demoStartPointer(event(type, 0));
            assert.equal(captured, 7);
            now += 100;
            context.demoTrackPointer({ ...event(type, 180), pointerId: 8, isPrimary: false });
            assert.equal(energy(), 0);
            context.demoTrackPointer(event(type, 180));
            assert.equal(energy(), 1);
            context.demoEndPointer(event(type, 180));
            vm.runInContext('demoInputEnergy = 0', context);
            now += 100;
            context.demoTrackPointer(event(type, 360));
            assert.equal(energy(), 0);
        }

        context.demoTrackPointer(event('mouse', 0, false));
        now += 100;
        context.demoTrackPointer(event('mouse', 180, false));
        assert.equal(energy(), 1);
        vm.runInContext("conn.mode = 'direct'; demoInputEnergy = 0", context);
        now += 100;
        context.demoTrackPointer(event('mouse', 360, false));
        assert.equal(energy(), 0);
    });

    for (const outcome of ['resolve', 'reject', 'cancel']) {
        it(`ignores stale name discovery after ${outcome === 'cancel' ? 'navigation' : `Demo starts (${outcome})`}`, async () => {
            let resolveDiscovery;
            let rejectDiscovery;
            let discoveryClosed = false;
            let connections = 0;
            const timers = [];
            const errors = [];
            const discovery = new Promise((resolve, reject) => {
                resolveDiscovery = resolve;
                rejectDiscovery = reject;
            });
            const input = {
                value: 'office', closest: () => null,
                setAttribute: (...args) => errors.push(args)
            };
            const context = {
                console, URL, HTMLElement: class {},
                customElements: { get: () => true },
                document: { querySelector: () => input },
                $$: () => [], monitor: {},
                setTimeout: (callback) => { timers.push(callback); return timers.length; },
                setInterval: () => 1,
                DirectProtocolClient: {
                    normalizeEndpoint(value) {
                        if (value === 'office') throw new Error('Name requires discovery');
                        return value;
                    },
                    createDiscoveryEndpoint: () => 'bootstrap'
                }
            };
            vm.createContext(context);
            for (const file of ['device-session.js', 'direct-discovery.js']) {
                runSiteScript(`docs/web/assets/js/${file}`, context);
            }
            const state = vm.runInContext('conn', context);
            Object.assign(context, {
                track() {}, activeToolName: () => 'monitor',
                rememberConnectionOrigin() {}, connectionParams: () => ({}),
                setStatus: (status) => { state.status = status; },
                syncFirmwareUpdateNotice() {}, markToolReady() {},
                applySysinfo() {}, monitorResetChart() {},
                setDirectConnectionHelp: (...args) => { if (args[0]) errors.push(args); },
                toast: (...args) => errors.push(args),
                makeDirectClient(endpoint) {
                    if (endpoint !== 'bootstrap') connections += 1;
                    return {
                        discoverPeersBootstrap: () => discovery,
                        close() { discoveryClosed = true; }
                    };
                }
            });
            const pending = context.connectDirect();
            if (outcome === 'cancel') context.cancelDirectDiscovery({ clear: true });
            else {
                context.connectDemo();
                timers.shift()();
                assert.equal(state.mode, 'demo');
            }
            assert.equal(discoveryClosed, true);
            if (outcome === 'reject') rejectDiscovery(new Error('Discovery aborted'));
            else resolveDiscovery({ devices: [{
                name: 'office', device_id: '0011223344556677',
                endpoints: ['http://192.168.1.10:62587']
            }], truncated: false });
            await pending;
            assert.equal(connections, 0);
            assert.equal(state.mode, outcome === 'cancel' ? null : 'demo');
            assert.equal(state.status, outcome === 'cancel' ? 'disconnected' : 'connected');
            assert.deepEqual(errors, []);
        });
    }

    it('publishes the firmware and SDK artifact channels', () => {
        const sdk = read('docs/web/content/sdk.html');
        for (const { sdkChannel: channel, path } of routeManifest.sdkChannels) {
            assert.match(toolContent.flash, new RegExp(`<option value="${channel}"`));
            assert.match(
                sdk,
                new RegExp(`href="${path}"[\\s\\S]*?data-sdk-version="${channel}"`)
            );
        }
        assert.match(
            read('docs/web/content/sdk/api.html'),
            /data-api-index="\/artifacts\/sdk\/api\/api-index\.json"/
        );
    });

    it('exposes an accessible Web Serial workflow', () => {
        const flash = toolContent.flash;
        assert.match(flash, /class="btn-primary js-flash-connect"[^>]+aria-describedby="flash-requirement"/);
        const stages = [...flash.matchAll(/data-flash-step="([^"]+)"/g)]
            .map((match) => match[1]);
        assert.deepEqual(stages.sort(), ['error', 'onboarding', 'review', 'select']);
        assert.match(flash, /<progress[^>]+class="flash-progress js-flash-progress"[^>]+max="100"/);
        assert.match(flash, /<label for="flash-frontend">[^<]+<\/label>\s*<select id="flash-frontend"/);
        for (const step of ['onboarding', 'error']) {
            assert.match(
                flash,
                new RegExp(
                    `class="modal-card [^"]*js-flash-stage" data-flash-step="${step}" `
                    + 'role="dialog" aria-modal="true"'
                )
            );
        }
        assert.match(flash, /class="flash-console-output js-flash-console-output"[^>]+tabindex="0"/);
    });

    it('keeps nested dialogs modal and restores managed inert state', () => {
        class FakeHTMLElement {
            constructor({ hidden = false } = {}) {
                this.children = [];
                this.dataset = {};
                this.hidden = hidden;
                this.inert = false;
                this.parentElement = null;
            }

            append(...children) {
                for (const child of children) {
                    child.parentElement = this;
                    this.children.push(child);
                }
            }
        }

        const body = new FakeHTMLElement();
        const classes = new Set();
        body.classList = {
            contains: (name) => classes.has(name),
            toggle(name, enabled) {
                if (enabled) classes.add(name);
                else classes.delete(name);
            },
        };
        const navigation = new FakeHTMLElement();
        const main = new FakeHTMLElement();
        const page = new FakeHTMLElement();
        const pageContent = new FakeHTMLElement();
        const modal = new FakeHTMLElement();
        const permanentlyInert = new FakeHTMLElement();
        permanentlyInert.inert = true;
        body.append(navigation, main, permanentlyInert);
        main.append(page);
        page.append(pageContent, modal);
        const nodes = [body, navigation, main, page, pageContent, modal, permanentlyInert];
        const document = {
            body,
            querySelectorAll(selector) {
                if (selector === '.modal-backdrop') return [modal];
                if (selector === '[data-modal-inert="true"]') {
                    return nodes.filter((node) => node.dataset.modalInert === 'true');
                }
                return [];
            },
        };
        const { context: core } = loadDeviceHttpRuntime();
        Object.assign(core, { document, HTMLElement: FakeHTMLElement });

        core.syncModalOpenState();
        assert.equal(body.classList.contains('modal-open'), true);
        assert.equal(navigation.inert, true);
        assert.equal(main.inert, false);
        assert.equal(pageContent.inert, true);
        assert.equal(modal.inert, false);
        assert.equal(permanentlyInert.inert, true);

        modal.hidden = true;
        core.syncModalOpenState();
        assert.equal(body.classList.contains('modal-open'), false);
        assert.equal(navigation.inert, false);
        assert.equal(pageContent.inert, false);
        assert.equal(permanentlyInert.inert, true);
    });

    it('programs only after download and preserves erase ordering with fake dependencies', async () => {
        const core = loadFlashCore();
        const calls = [];
        const image = new Uint8Array([1, 2, 3]);
        await core.programImage({
            download: async () => { calls.push('download'); return image; },
            erase: true,
            eraseFlash: async () => { calls.push('erase'); },
            writeFlash: async (received) => {
                assert.deepEqual([...received], [...image]);
                calls.push('write');
            },
            onErase: () => calls.push('erase-state'),
            onWrite: () => calls.push('write-state'),
        });
        assert.deepEqual(calls, ['download', 'erase-state', 'erase', 'write-state', 'write']);

        calls.length = 0;
        await core.programImage({
            download: async () => { calls.push('download'); return image; },
            erase: false,
            eraseFlash: async () => calls.push('erase'),
            writeFlash: async () => calls.push('write'),
            onErase: () => calls.push('erase-state'),
            onWrite: () => calls.push('write-state'),
        });
        assert.deepEqual(calls, ['download', 'write-state', 'write']);

        calls.length = 0;
        await assert.rejects(core.programImage({
            download: async () => { calls.push('download'); return image; },
            validate: async () => { calls.push('validate'); throw new Error('session ended'); },
            erase: true,
            eraseFlash: async () => calls.push('erase'),
            writeFlash: async () => calls.push('write'),
            onErase: () => calls.push('erase-state'),
            onWrite: () => calls.push('write-state'),
        }), /session ended/);
        assert.deepEqual(calls, ['download', 'validate']);
    });

    it('starts analytics with the active install attempt and limits terminal results to it', () => {
        const core = loadFlashCore();
        const loader = {};
        let reportedAttempt = null;
        const attempt = core.beginInstallAttempt(true, loader, (activeAttempt) => {
            reportedAttempt = activeAttempt;
        });

        assert.equal(reportedAttempt, attempt);
        assert.equal(attempt.erase, true);
        assert.equal(attempt.loader, loader);
        assert.equal(core.shouldReportInstallResult('flash', attempt), true);
        assert.equal(core.shouldReportInstallResult('flash', null), false);
        assert.equal(core.shouldReportInstallResult('wifi', attempt), false);
    });

    it('keeps the connected-device panels visible beside operation results', () => {
        const { stageVisible } = loadFlashCore();
        for (const activeStep of ['onboarding', 'error']) {
            assert.equal(stageVisible('review', activeStep, true), true);
            assert.equal(stageVisible(activeStep, activeStep, true), true);
        }
        assert.equal(stageVisible('review', 'select', true), false);
        assert.equal(stageVisible('review', 'error', false), false);
        assert.equal(stageVisible('error', 'error', false), true);
    });

    it('hides the serial console until the connection step is complete', () => {
        const { sessionPanelVisible } = loadFlashCore();
        assert.equal(sessionPanelVisible('select', true), false);
        assert.equal(sessionPanelVisible('review', true), true);
        assert.equal(sessionPanelVisible('review', false), false);
    });

    it('matches chip and firmware identity without trusting device URLs', () => {
        const core = loadFlashCore();
        const artifacts = [
            { chip_family: 'ESP32', url: '/firmware-esp32.bin' },
            { chip_family: 'ESP32-C3', url: '/firmware-c3.bin' },
            { chip_family: 'ESP32-C6', url: '/firmware-c6.bin' },
        ];
        assert.equal(core.selectArtifact(artifacts, 'ESP32-D0WDQ6 (revision 1)'), artifacts[0]);
        assert.equal(core.selectArtifact(artifacts, 'esp32-c3'), artifacts[1]);
        assert.equal(core.selectArtifact(artifacts, 'ESP32-C3 (QFN32) (revision v0.4)'), artifacts[1]);
        assert.equal(core.selectArtifact(artifacts, 'ESP8685 (QFN28) (revision v0.4)'), artifacts[1]);
        assert.equal(core.selectArtifact(artifacts, 'ESP32-C6 (revision 1)'), artifacts[2]);
        assert.equal(core.selectArtifact(artifacts, 'esp32c6'), artifacts[2]);
        assert.equal(core.selectArtifact(artifacts, 'ESP32-C61 (revision v0.1)'), null);
        assert.equal(core.selectArtifact(artifacts, 'ESP32-S3'), null);
        assert.equal(core.firmwareMatches(
            'esphome', { firmware: 'ESPectre ESPHome', version: 'v1.2.3' }, '1.2.3'
        ), true);
        assert.equal(core.firmwareMatches(
            'esphome', { firmware: 'francescopace.espectre', version: 'v1.2.3' }, '1.2.3'
        ), true);
        assert.equal(core.firmwareMatches(
            'native', { firmware: 'ESPectre ESPHome', version: '1.2.3' }, '1.2.3'
        ), false);
        assert.equal(core.frontendMatches(
            'native', { firmware: 'ESPectre Native', version: '1.0.0' }
        ), true);
        assert.equal(core.frontendMatches(
            'native', { firmware: 'ESPectre ESPHome', version: '1.0.0' }
        ), false);
        assert.equal(core.currentFrontend({ firmware: 'ESPectre Native' }), 'native');
        assert.equal(core.currentFrontend({ firmware: 'ESPHome ESPectre' }), 'esphome');
        assert.equal(core.currentFrontend({ firmware: 'francescopace.espectre' }), 'esphome');
        assert.equal(core.currentFrontend({ firmware: 'unknown' }), '');

        const local = core.settingsUrl(
            'https://test.espectre.dev',
            'http://192.168.1.5/?target=192.168.1.5&ignored=secret',
            true
        );
        assert.equal(local.origin, 'https://test.espectre.dev');
        assert.equal(local.pathname, '/tools/device-settings/');
        assert.equal(local.search, '?target=192.168.1.5');
        assert.equal(core.settingsUrl(
            'http://localhost:8090', 'https://host.invalid/?target=10.0.0.2', false
        ).search, '');
    });

    it('shows device settings only when the link forwards a known device target', () => {
        const link = {};
        const context = loadFlashRuntime({
            location: { origin: 'https://test.espectre.dev' },
            $$: () => [link],
        });
        for (const nextUrl of ['', 'http://[invalid', 'http://192.168.1.5/']) {
            context.flashState.nextUrl = nextUrl;
            context.flashSyncDeviceSettingsLinks('native');
            assert.equal(link.hidden, true);
            assert.equal(new URL(link.href).search, '');
        }
        context.flashState.nextUrl = 'https://espectre.dev/?target=192.168.1.5';
        context.flashSyncDeviceSettingsLinks('native');
        assert.equal(link.hidden, false);
        assert.equal(new URL(link.href).pathname, '/tools/device-settings/');
        assert.equal(new URL(link.href).searchParams.get('target'), '192.168.1.5');

        context.flashSyncDeviceSettingsLinks('matter');
        assert.equal(link.hidden, true);
        context.flashState.nextUrl = '';
        context.flashSyncDeviceSettingsLinks('native');
        assert.equal(link.hidden, true);
        assert.equal(new URL(link.href).search, '');
    });

    it('uses the esp-web-tools hard-reset sequence after flashing', async () => {
        const core = loadFlashCore();
        const calls = [];
        await core.hardResetLoader(
            { after: async (...args) => calls.push(['after', ...args]) },
            { setRTS: async (value) => calls.push(['rts', value]) }
        );
        assert.deepEqual(calls, [['rts', true], ['after']]);
    });

    it('restarts a board left in the bootloader when the USB session closes', async () => {
        for (const restartedBeforeClose of [false, true]) {
            const context = loadFlashRuntime();
            const calls = [];
            const loader = { after: async () => calls.push('after') };
            const transport = {
                setRTS: async (value) => calls.push(['rts', value]),
                disconnect: async () => calls.push('disconnect')
            };
            Object.assign(context.flashState, { port: {}, mode: 'loader', loader, transport });
            if (restartedBeforeClose) {
                await context.window.ESPectreFlashCore.hardResetLoader(loader, transport);
                calls.length = 0;
            }
            await context.flashCloseMode({ keepPort: true });
            assert.deepEqual(calls, restartedBeforeClose
                ? ['disconnect']
                : [['rts', true], 'after', 'disconnect']);
            assert.equal(context.flashState.loader, null);
            assert.equal(context.flashState.transport, null);
        }
    });

    it('resets a USB-UART board into its app instead of the bootloader', async () => {
        const context = loadFlashRuntime();
        const signals = [];
        context.flashState.port = { setSignals: async (value) => signals.push({ ...value }) };
        await context.flashResetDevice();
        assert.deepEqual(signals.at(0), { dataTerminalReady: false, requestToSend: true });
        assert.deepEqual(signals.at(-1), { dataTerminalReady: false, requestToSend: false });
    });

    it('recognizes Native and Matter from serial app metadata', () => {
        const core = loadFlashCore();
        for (const frontend of ['native', 'matter']) {
            const log = [
                'ESP-ROM:esp32s3-20210327',
                `\x1b[0;32mI (100) app_init: Project name:     espectre-${frontend}\x1b[0m`,
                'I (101) app_init: App version:      2.8.0-417-g2b49a9c',
                '',
            ].join('\n');
            const identity = core.serialIdentity(log);
            assert.equal(core.currentFrontend(identity), frontend);
            assert.equal(identity.version, '2.8.0-417-g2b49a9c');
            assert.equal(identity.chipFamily, 'ESP32-S3');
        }
    });

    it('uses the ESPHome project version instead of the framework version', () => {
        const core = loadFlashCore();
        const log = [
            'ESP-ROM:esp32s3-20210327',
            'I (100) app_init: Project name:     custom-bedroom-node',
            'I (101) app_init: App version:      2026.7.4',
            '[I][app:151]: ESPHome version 2026.7.4 compiled on Sep 4 2026',
            '[I][app:153]: Project francescopace.espectre version 2.8.0-417-g2b49a9c',
            '',
        ].join('\n');
        const identity = core.serialIdentity(log);
        assert.equal(core.currentFrontend(identity), 'esphome');
        assert.equal(identity.version, '2.8.0-417-g2b49a9c');
        assert.equal(identity.chipFamily, 'ESP32-S3');
        const startup = 'Project name: espectre\nApp version: 3.2.4';
        assert.equal(core.serialIdentity(startup), null);
        assert.equal(core.serialIdentity(startup + '\n').version, '3.2.4');
    });

    it('waits for complete version lines and rejects unidentified serial output', () => {
        const core = loadFlashCore();
        const partial = 'Project name: espectre-native\nApp version: 2.8';
        assert.equal(core.serialIdentity(partial), null);
        assert.equal(core.serialIdentity(partial + '.0\n').version, '2.8.0');
        for (const log of [
            'ESP-ROM:esp32s3-20210327\n',
            'Project name: unrelated\nApp version: 2.8.0\n',
            'Project name: espectre\nApp version: 2026.7.4\n',
            'Project somebody.espectre version 2.8.0\n',
            'MATTER_QR=MT:EXAMPLE\nMATTER_MANUAL_CODE=12345678901\n',
        ]) {
            assert.equal(core.serialIdentity(log), null);
        }
        for (const frontend of ['native', 'matter']) {
            const identity = core.serialIdentity(`ESPectre ${frontend} firmware started\n`);
            assert.equal(core.currentFrontend(identity), frontend);
            assert.equal(identity.version, '');
        }
    });

    it('parses Matter serial onboarding codes independently of firmware identity', () => {
        const core = loadFlashCore();
        const codes = core.matterCodes('MATTER_QR=MT:EXAMPLE\nMATTER_MANUAL_CODE=12345678901\n');
        assert.equal(codes.qr, 'MT:EXAMPLE');
        assert.equal(codes.manual, '12345678901');
    });

    it('recognizes Micro-ESPectre startup and distinguishes its application version from MicroPython', () => {
        const core = loadFlashCore();
        for (const chip of ['ESP32', 'C3', 'C5', 'C6', 'S2', 'S3']) {
            const info = core.serialIdentity(`[INFO] Micro-ESPectre starting...\n[INFO] Detected chip: ${chip}\n`);
            assert.equal(info.firmware, 'Micro-ESPectre');
            assert.equal(info.chipFamily, chip === 'ESP32' ? chip : `ESP32-${chip}`);
            assert.equal(info.version, '');
            assert.equal(info.inferred, undefined);
            assert.equal(core.currentFrontend(info), '');
            assert.equal(core.frontendMatches('native', info), false);
        }
        const branded = core.serialIdentity('MicroPython v1.27.0 on 2026-08-31; ESPectre ESP32-C5 with ESP32-C5\n');
        assert.equal(branded.firmware, 'Micro-ESPectre');
        assert.equal(branded.version, '');
        assert.equal(branded.runtimeVersion, 'v1.27.0');
        assert.equal(branded.inferred, true);
        const generic = core.serialIdentity('MicroPython v1.27.0 on 2026-08-31; Generic ESP32-C5 with ESP32-C5\n');
        assert.equal(generic.firmware, 'MicroPython');
        assert.equal(generic.version, 'v1.27.0');
        assert.equal(generic.inferred, undefined);
        const named = core.serialIdentity('ESP-ROM:esp32c5-20250101\nProject name: micro-espectre\nApp version: 2.8.0-417-g2b49a9c\n');
        assert.equal(named.firmware, 'Micro-ESPectre');
        assert.equal(named.version, '2.8.0-417-g2b49a9c');
        assert.equal(named.inferred, undefined);
        assert.equal(core.serialIdentity('ESP-ROM:esp32c5-20250101\nProject name: micro-espectre\nApp version: 2.8.'), null);
        assert.equal(core.serialIdentity('Micro-ESPectre starting...\n'), null);
    });

    it('stops USB detection at the first successful identity source for each frontend', async () => {
        for (const frontend of ['native', 'matter', 'esphome', 'micro', 'micropython']) {
            const micro = frontend === 'micro' || frontend === 'micropython';
            const sources = micro ? ['serial'] : ['improv', 'serial', 'descriptor'];
            if (frontend === 'native') sources.push('conflict');
            for (const source of sources) {
                const calls = [];
                const info = {
                    firmware: micro ? (frontend === 'micro' ? 'Micro-ESPectre' : 'MicroPython') : `ESPectre ${frontend}`,
                    version: micro || source === 'conflict' ? '' : '2.8.0', chipFamily: 'ESP32-S3'
                };
                const context = loadFlashRuntime({
                    browserSupport: { flash: true },
                    navigator: { serial: { requestPort: async () => ({}) } },
                    document: { getElementById: () => ({ options: [{ value: frontend }] }) },
                    $: () => ({}),
                    track() {},
                    toast() {},
                });
                const flash = context.flashState;
                Object.assign(context, {
                    flashNotifyTransition() {},
                    flashParams: () => ({}),
                    flashLoadHeadless: async () => ({}),
                    flashActivateUsb: (port) => { flash.port = port; },
                    flashProbeImprov: async () => {
                        calls.push('improv');
                        if (source !== 'improv') return null;
                        flash.currentInfo = info;
                        return { info };
                    },
                    flashProbeFirmware: async () => {
                        calls.push('serial');
                        if (source !== 'serial' && source !== 'conflict') return null;
                        flash.currentInfo = info;
                        return info;
                    },
                    flashEnterLoader: async () => {
                        calls.push('loader');
                        flash.loader = {};
                        return 'ESP32-S3';
                    },
                    flashReadInstalledFirmwareInfo: async () => {
                        calls.push('descriptor');
                        if (source === 'conflict') return { firmware: 'ESPectre ESPHome', version: '3.2.3' };
                        return info;
                    },
                    flashAnyFrontendSupportsChip: (chip) => chip === 'ESP32-S3',
                    flashFrontendSupportsChip: () => true,
                    flashSyncInstallChoice: () => true,
                    flashSetStep: (step) => { flash.step = step; },
                    flashFail: (error) => { throw error; },
                    flashReadMatterInput: async () => { calls.push('pairing'); },
                });
                await context.flashDetect();
                assert.deepEqual(calls, source === 'improv' ? ['improv']
                    : source === 'serial' ? ['improv', 'serial']
                        : ['improv', 'serial', 'loader', 'descriptor']);
                assert.equal(flash.detectedFrontend, micro ? '' : frontend);
                assert.equal(flash.currentInfo.version, info.version);
                assert.equal(flash.step, 'review');
                assert.equal(flash.installChoice, micro ? 'change' : 'update');
            }
        }
    });

    it('restarts a detected Matter app from the bootloader before requesting its Improv codes', async () => {
        const calls = [];
        const info = { firmware: 'ESPectre Matter', version: '2.8.0' };
        const context = loadFlashRuntime();
        const flash = context.flashState;
        Object.assign(flash, { loader: {}, currentInfo: info });
        Object.assign(context, {
            flashHardResetLoader: async () => { calls.push('reset'); },
            flashCloseMode: async () => { calls.push('close'); flash.loader = null; },
            flashDelay: async () => {},
            flashLoadHeadless: async () => ({}),
            flashProbeImprov: async () => {
                calls.push('improv');
                flash.improv = {
                    info,
                    requestMatterOnboarding: async () => {
                        calls.push('pairing');
                        return { qr: 'MT:EXAMPLE', manual: '12345678901' };
                    },
                };
                return flash.improv;
            },
            flashReadSerial: async () => { calls.push('serial'); },
        });
        const codes = await context.flashReadMatterInput();
        assert.deepEqual(calls, ['reset', 'close', 'improv', 'pairing']);
        assert.equal(codes.qr, 'MT:EXAMPLE');
        assert.equal(codes.manual, '12345678901');
    });

    it('replaces the detected firmware identity after changing firmware type', () => {
        const core = loadFlashCore();
        const installed = core.installedInfo(
            'matter',
            '2.9.0',
            'ESP32-S3',
            'Matter',
            { firmware: 'ESPectre Native', version: '2.8.0', chipFamily: 'ESP32-S3' }
        );
        assert.equal(installed.firmware, 'ESPectre Matter');
        assert.equal(installed.version, '2.9.0');
        assert.equal(installed.chipFamily, 'ESP32-S3');
        assert.equal(core.currentFrontend(installed), 'matter');
    });

    it('normalizes the ESPHome project identity after installation', () => {
        const core = loadFlashCore();
        const installed = core.installedInfo(
            'esphome',
            '2.8.0-417-g2b49a9c',
            'ESP32-S3',
            'ESPHome',
            {
                firmware: 'francescopace.espectre',
                version: '2.8.0-417-g2b49a9c',
                chipFamily: 'ESP32-S3'
            }
        );
        assert.equal(installed.firmware, 'ESPectre ESPHome');
        assert.equal(installed.version, '2.8.0-417-g2b49a9c');
    });

    it('identifies supported firmware from installed app descriptors', async () => {
        const core = loadFlashCore();
        const table = new Uint8Array(0xC00);
        table[0] = 0xAA;
        table[1] = 0x50;
        table[2] = 0x00;
        table[3] = 0x10;
        new DataView(table.buffer).setUint32(4, 0x20000, true);
        new DataView(table.buffer).setUint32(8, 0x3D0000, true);

        for (const [project, version, frontend, expectedVersion] of [
            ['espectre-native', '2.8.0-417-g2b49a9c', 'native', '2.8.0-417-g2b49a9c'],
            ['espectre-matter', '2.8.0-417-g2b49a9c', 'matter', '2.8.0-417-g2b49a9c'],
            ['espectre', '3.2.3', 'esphome', '3.2.3'],
            ['espectre', '3.2.3-1-gabcdef0', 'esphome', '3.2.3-1-gabcdef0'],
            ['espectre', '2026.7.4', 'esphome', ''],
            ['espectre', '2026.12.0b3', 'esphome', ''],
            ['unrelated', '1.0.0', '', ''],
        ]) {
            const header = new Uint8Array(0x100);
            header[0] = 0xE9;
            new DataView(header.buffer).setUint32(0x20, 0xABCD5432, true);
            header.set(new TextEncoder().encode(version), 0x30);
            header.set(new TextEncoder().encode(project), 0x50);

            const fixture = flashReadFixture((address) => address === 0x8000 ? table : header);
            const info = await core.readInstalledFirmwareInfo(fixture.loader, 'ESP32-S3');
            assert.deepEqual(fixture.reads, [[0x8000, 0xC00], [0x20000, 0x100]]);
            assert.equal(fixture.packets.length, 0);
            assert.equal(core.currentFrontend(info), frontend);
            if (frontend) {
                assert.equal(info.version, expectedVersion);
                assert.equal(info.chipFamily, 'ESP32-S3');
            } else {
                assert.equal(info, null);
            }
        }
    });

    it('uses the newest valid OTA selection and withholds conflicting metadata when it is uncertain', async () => {
        const core = loadFlashCore();
        const table = new Uint8Array(0xC00);
        const view = new DataView(table.buffer);
        // Reverse the application addresses to distinguish slot numbers from flash order.
        for (const [index, type, subtype, address, size] of [
            [0, 1, 0, 0xe000, 0x2000], [1, 0, 0x11, 0x10000, 0x1e0000], [2, 0, 0x10, 0x200000, 0x1e0000],
        ]) {
            table.set([0xaa, 0x50, type, subtype], index * 32);
            view.setUint32(index * 32 + 4, address, true);
            view.setUint32(index * 32 + 8, size, true);
        }
        function entry(sequence, state = 2) {
            const bytes = new Uint8Array(32).fill(0xff);
            const data = new DataView(bytes.buffer);
            data.setUint32(0, sequence, true);
            data.setUint32(24, state, true);
            data.setUint32(28, crc32(bytes.subarray(0, 4), 0xffffffff), true);
            return bytes;
        }
        function app(version, name = 'espectre') {
            const header = new Uint8Array(0x100);
            header[0] = 0xe9;
            new DataView(header.buffer).setUint32(0x20, 0xabcd5432, true);
            header.set(new TextEncoder().encode(version), 0x30);
            header.set(new TextEncoder().encode(name), 0x50);
            return header;
        }
        const identify = async (first, second, slot1 = app('3.2.4')) => {
            const flash = new Map([
                [0x8000, table], [0xe000, first], [0xf000, second],
                [0x10000, slot1], [0x200000, app('3.2.3')],
            ]);
            const fixture = flashReadFixture(address => flash.get(address));
            const info = await core.readInstalledFirmwareInfo(fixture.loader, 'ESP32-S3');
            assert.equal(fixture.packets.length, 0);
            return info;
        };
        assert.equal((await identify(entry(3), entry(2))).version, '3.2.3');
        assert.equal((await identify(entry(3), entry(4, 0xffffffff))).version, '3.2.4');
        const corrupt = entry(4);
        corrupt[28] ^= 1;
        for (const unusable of [corrupt, entry(4, 3), entry(4, 4)]) {
            assert.equal((await identify(entry(3), unusable)).version, '3.2.3');
        }
        const erased = new Uint8Array(32).fill(0xff);
        for (const uncertain of [erased, corrupt, entry(4, 0), entry(4, 1)]) {
            const info = await identify(erased, uncertain);
            assert.equal(core.currentFrontend(info), 'esphome');
            assert.equal(info.version, '');
            assert.equal(core.firmwareMatches('esphome', info, '3.2.4'), false);
        }
        assert.equal((await identify(erased, erased, app('3.2.3'))).version, '3.2.3');
        assert.equal((await identify(erased, erased, new Uint8Array(256).fill(0xff))).version, '3.2.3');
        assert.equal(await identify(erased, erased, app('3.2.3', 'espectre-native')), null);
        assert.equal(await identify(entry(3), entry(4), app('3.2.4', 'unrelated')), null);
    });

    it('marks a blank MicroPython-style flash layout as inferred and preserves known descriptor identity', async () => {
        const context = loadFlashRuntime({ console: { info() {}, warn() {} } });
        const table = new Uint8Array(3072);
        const entries = [[1, 2, 0x9000, 0x6000], [1, 1, 0xf000, 0x1000], [0, 0, 0x10000, 0x1f0000]];
        entries.forEach(([type, subtype, address, size], index) => {
            const offset = index * 32;
            table.set([0xaa, 0x50, type, subtype], offset);
            const view = new DataView(table.buffer);
            view.setUint32(offset + 4, address, true);
            view.setUint32(offset + 8, size, true);
        });
        const header = new Uint8Array(256);
        header[0] = 0xe9;
        new DataView(header.buffer).setUint32(0x20, 0xabcd5432, true);
        const identify = async () => {
            const fixture = flashReadFixture((address) => address === 0x8000 ? table : header);
            return context.flashReadInstalledFirmwareInfo(fixture.loader, 'esp32c5');
        };
        const inferred = await identify();
        assert.equal(inferred.firmware, 'MicroPython');
        assert.equal(inferred.inferred, true);
        assert.equal(inferred.version, '');
        assert.equal(inferred.chipFamily, 'ESP32-C5');
        header.set(new TextEncoder().encode('unrelated'), 0x50);
        assert.equal(await identify(), null);
        header.fill(0, 0x50, 0x70);
        table[3] = 3;
        assert.equal(await identify(), null);
        header.set(new TextEncoder().encode('micropython'), 0x50);
        header.set(new TextEncoder().encode('v1.27.0'), 0x30);
        const named = await identify();
        assert.equal(named.firmware, 'MicroPython');
        assert.equal(named.inferred, undefined);
        assert.equal(named.version, 'v1.27.0');
        header.fill(0, 0x50, 0x70);
        header.set(new TextEncoder().encode('micro-espectre'), 0x50);
        const micro = await identify();
        assert.equal(micro.firmware, 'Micro-ESPectre');
        assert.equal(micro.version, 'v1.27.0');
        assert.equal(micro.inferred, undefined);
    });

    it('drains the digest before another read without changing the installation transport', async () => {
        const context = loadFlashRuntime();
        const fixture = flashReadFixture((_address, size) => new Uint8Array(size));
        const originalTransport = fixture.loader.transport;
        for (const address of [0x8000, 0x20000]) {
            const bytes = await context.flashReadFirmwareBytes(fixture.loader, address, 256, 'test');
            assert.equal(bytes.length, 256);
        }
        assert.equal(fixture.loader.transport, originalTransport);
        assert.equal(fixture.packets.length, 0);
    });

    it('discards stale input from the live transport before each metadata read', async () => {
        const context = loadFlashRuntime();
        const fixture = flashReadFixture((_address, size) => new Uint8Array(size).fill(7));
        for (const address of [0x8000, 0x20000]) {
            fixture.packets.push(new Uint8Array([0xff]));
            const bytes = await context.flashReadFirmwareBytes(fixture.loader, address, 4, 'test');
            assert.deepEqual(Array.from(bytes), [7, 7, 7, 7]);
            assert.equal(fixture.packets.length, 0);
        }
    });

    it('reads metadata in bounded blocks with cumulative ACKs and rejects truncated frames before ACK', async () => {
        const context = loadFlashRuntime({ console: { info() {}, warn() {} } });
        const blockSize = vm.runInContext('FLASH_METADATA_BLOCK_SIZE', context);
        const size = blockSize * 2 + 256;
        const fixture = flashReadFixture((_address, length) => new Uint8Array(length));
        await context.flashReadFirmwareBytes(fixture.loader, 0x8000, size, 'test');
        assert.deepEqual(fixture.writes.slice(1).map((packet) =>
            new DataView(packet.buffer, packet.byteOffset).getUint32(0, true)),
        [blockSize, blockSize * 2, size]);
        assert.equal(fixture.packets.length, 0);

        for (const corruptBlock of [0, 1]) {
            const broken = flashReadFixture((_address, length) => new Uint8Array(length));
            const readPacket = broken.transport.read;
            let frame = -1;
            broken.transport.read = async () => {
                const packet = await readPacket();
                return frame++ === corruptBlock ? packet.slice(0, -115) : packet;
            };
            await assert.rejects(context.flashReadFirmwareBytes(broken.loader, 0x8000, size, 'test'),
                { name: 'UsbFlashReadError' });
            assert.equal(broken.writes.length, 1 + corruptBlock);
        }
    });

    it('decodes fragmented SLIP input and releases the reader on cancellation', async () => {
        let input;
        const port = {
            readable: new ReadableStream({ start(controller) { input = controller; } }),
        };
        const transport = new Transport(port, false);
        const payload = new Uint8Array([1, 0xc0, 0xdb, 4]);
        const wire = transport.slipWriter(payload);
        const loop = transport.readLoop();
        const decoded = transport.read(1000);
        input.enqueue(wire.slice(0, 4));
        await new Promise((resolve) => setImmediate(resolve));
        input.enqueue(wire.slice(4));
        assert.deepEqual(await decoded, payload);
        await transport.reader.cancel();
        await loop;
        assert.equal(port.readable.locked, false);
        assert.equal(transport.reader, undefined);
    });

    it('opens the bootloader transport with the configured receive buffer', async () => {
        const context = loadFlashRuntime();
        let options;
        context.flashState.port = { async open(value) { options = value; } };
        Object.assign(context, {
            flashCloseMode: async () => {},
            flashWaitForSerialReopen: async () => {},
            flashReportUsbStep() {},
        });
        await context.flashEnterLoader({
            Transport,
            ESPLoader: class {
                constructor(value) { this.options = value; }
                async main() {
                    const { transport, baudrate, serialOptions } = this.options;
                    await transport.connect(baudrate, serialOptions);
                    return 'ESP32-C5';
                }
            },
        });
        assert.equal(options.bufferSize, vm.runInContext('FLASH_SERIAL_BUFFER_SIZE', context));
        assert.equal(options.baudRate, vm.runInContext('FLASH_SERIAL_BAUD', context));
    });

    it('resumes recoverable serial input failures and reports device loss for fatal errors', async () => {
        for (const [name, recoverable] of [['BufferOverrunError', true], ['NetworkError', false]]) {
            let input;
            let current = new ReadableStream({ start(controller) { input = controller; } });
            let disconnected = 0;
            const port = { get readable() { return current; } };
            const transport = new Transport(port, false);
            transport.setDeviceLostCallback(() => { disconnected += 1; });
            const loop = transport.readLoop();
            const first = current;
            current = new ReadableStream({
                start(controller) {
                    controller.enqueue(new Uint8Array([7, 8]));
                    controller.close();
                },
            });
            const error = new Error('test');
            error.name = name;
            input.error(error);
            await loop;
            assert.equal(transport.buffer.length, recoverable ? 2 : 0);
            assert.equal(disconnected, recoverable ? 0 : 1);
            assert.equal(first.locked, false);
            assert.equal(current.locked, false);
        }
    });

    it('bounds every flash-read I/O stage and prevents late ACKs after cancellation', async () => {
        for (const blockedStage of ['command_write', 'command_response', 'data_read', 'ack_write', 'digest_read']) {
            let deadline;
            let signalBlocked;
            let resume;
            let cancelled = 0;
            let aborted = 0;
            let released = 0;
            let writeCount = 0;
            let readCount = 0;
            let deadlineCleared = false;
            const blocked = new Promise((resolve) => { signalBlocked = resolve; });
            const pause = () => {
                signalBlocked();
                return new Promise((resolve) => { resume = resolve; });
            };
            const context = loadFlashRuntime({
                setTimeout: (callback) => { deadline = callback; return 1; },
                clearTimeout: () => { deadlineCleared = true; },
            });
            const fixture = flashReadFixture((_address, size) => new Uint8Array(size));
            fixture.transport.reader = { async cancel() { cancelled += 1; } };
            const originalRead = fixture.transport.read;
            fixture.transport.read = async (...args) => {
                const stage = ['command_response', 'data_read', 'digest_read'][readCount++];
                if (stage === blockedStage) await pause();
                return originalRead(...args);
            };
            const getWriter = fixture.transport.device.writable.getWriter;
            fixture.transport.device.writable.getWriter = () => {
                const writer = getWriter();
                return {
                    async write(packet) {
                        const stage = writeCount++ === 0 ? 'command_write' : 'ack_write';
                        if (stage === blockedStage) await pause();
                        return writer.write(packet);
                    },
                    async abort() { aborted += 1; },
                    releaseLock() { released += 1; },
                };
            };
            const result = context.flashReadFirmwareBytes(fixture.loader, 0x8000, 4, 'partition_table');
            await blocked;
            const rejected = assert.rejects(result, { name: 'UsbFlashReadError', stage: blockedStage, phase: 'partition_table' });
            deadline();
            await rejected;
            assert.equal(cancelled, 1);
            assert.equal(aborted, blockedStage.endsWith('_write') ? 1 : 0);
            assert.equal(deadlineCleared, true);
            const writesAtTimeout = writeCount;
            resume();
            await new Promise((resolve) => setImmediate(resolve));
            assert.equal(writeCount, writesAtTimeout);
            assert.equal(released, writeCount);
        }
    });

    it('propagates flash transport failures instead of treating them as unidentified firmware', async () => {
        const context = loadFlashRuntime({ console: { info() {}, warn() {} } });
        const fixture = flashReadFixture(() => new Uint8Array(0));
        await assert.rejects(
            context.flashReadInstalledFirmwareInfo(fixture.loader, 'ESP32-S3'),
            { name: 'UsbFlashReadError' },
        );
        assert.equal(fixture.writes.length, 1);
    });

    it('shows USB errors before blocked cleanup and bounds waiting without releasing the pending session', async () => {
        let deadline;
        let finishClose;
        const detail = { textContent: '' };
        const context = loadFlashRuntime({
            $: () => detail,
            setTimeout: (callback) => { deadline = callback; return 1; },
            clearTimeout() {},
            console: { warn() {} },
        });
        Object.assign(context, {
            flashShowProgress() {},
            flashShouldReportInstallResult: () => false,
            flashSetStep: (step) => { context.flashState.step = step; },
            flashSetState: (state) => { context.flashState.state = state; },
            flashSyncControls() {},
            flashReportUsbStep() {},
        });
        const transport = { disconnect: () => new Promise((resolve) => { finishClose = resolve; }) };
        context.flashState.transport = transport;
        context.flashState.mode = 'loader';
        const failing = context.flashFail(new Error('test failure'));
        assert.equal(context.flashState.state, 'error');
        assert.equal(context.flashState.step, 'error');
        const closing = context.flashState.closePromise;
        assert.ok(closing);
        await Promise.resolve();
        deadline();
        await failing;
        assert.equal(context.flashState.closePromise, closing);
        assert.equal(context.flashState.loader, null);
        assert.equal(context.flashState.transport, null);
        finishClose();
        await closing;
        assert.equal(context.flashState.closePromise, null);
    });

    it('matches the CLI flash regions while preserving device data', () => {
        const core = loadFlashCore();
        const factory = new Uint8Array(0x50000).fill(0xFF);
        const partition = (offset, type, subtype, address, size) => {
            factory[offset] = 0xAA;
            factory[offset + 1] = 0x50;
            factory[offset + 2] = type;
            factory[offset + 3] = subtype;
            new DataView(factory.buffer).setUint32(offset + 4, address, true);
            new DataView(factory.buffer).setUint32(offset + 8, size, true);
        };
        factory[0] = 0xE9;
        factory[1] = 0;
        factory[23] = 0;
        partition(0x8000, 0x01, 0x02, 0x9000, 0x5000);
        partition(0x8020, 0x01, 0x00, 0xE000, 0x2000);
        partition(0x8040, 0x01, 0x04, 0x10000, 0x1000);
        partition(0x8060, 0x00, 0x10, 0x20000, 0x10000);
        partition(0x8080, 0x00, 0x11, 0x30000, 0x10000);
        factory[0x20000] = 0xE9;
        factory[0x20001] = 0;
        factory[0x20017] = 0;
        const parts = core.preservedParts({ factory, update: null });
        assert.deepEqual(Array.from(parts, (part) => part.address), [0, 0x8000, 0xE000, 0x20000]);
        assert.deepEqual(Array.from(parts, (part) => part.data.length), [32, 0xC00, 0x2000, 0x10000]);
        // A signed app has padding and a signature after the ESP image checksum.
        // Both factory-only and application-only updates must preserve that tail.
        factory[0x21000] = 0xE7;
        factory[0x21FFF] = 0x42;
        assert.equal(core.preservedParts({ factory, update: null }).at(-1).data[0x1000], 0xE7);
        const signedApp = factory.slice(0x20000, 0x22000);
        const signedPart = core.preservedParts({ factory, update: signedApp }).at(-1);
        assert.equal(signedPart.data.length, signedApp.length);
        assert.equal(signedPart.data.at(-1), 0x42);
        assert.equal(parts.some((part) => part.address === 0x9000), false);
        assert.equal(parts.some((part) => part.address === 0x30000), false);
    });

    it('bounds and sanitizes the advanced serial console', () => {
        const core = loadFlashCore();
        const state = { active: false };
        const safe = core.sanitizeConsole(
            '\u001b[31mvisible\u001b[0m\n[[secret:start]]\npassword\n[[secret:end]]\ndone\n',
            state
        );
        assert.equal(safe, 'visible\n[sensitive output redacted]\ndone\n');
        assert.equal(state.active, false);
        assert.equal(core.limitConsole('12345', '67890', 6), '567890');
        assert.equal(core.consoleLimit, 512 * 1024);
    });

    it('renders split ANSI color sequences without exposing terminal HTML', () => {
        const renderer = new AnsiUp();
        renderer.url_allowlist = {};
        assert.equal(renderer.ansi_to_html('\x1b[0;'), '');
        const html = renderer.ansi_to_html('32mready <safe>\x1b[0m');
        assert.match(html, /color:rgb\(0,187,0\)/);
        assert.match(html, /ready &lt;safe&gt;/);
        assert.doesNotMatch(html, /\[0;32m|<safe>/);
    });

    it('offers the shared connection picker from every connected browser tool', () => {
        for (const tool of ['configure', 'monitor', 'raw-csi', 'theremin', 'game']) {
            assert.match(
                toolContent[tool],
                new RegExp(`<espectre-connection-picker[^>]*data-surface="${tool}"`)
            );
        }
    });

    it('does not prefill MQTT credentials in Device settings', () => {
        const configure = toolContent.configure;
        assert.doesNotMatch(configure, /id="cfg-mqtt-user"[^>]*value=/);
        assert.doesNotMatch(configure, /id="cfg-mqtt-pass"[^>]*value=/);
    });

    it('publishes one Raw CSI visualization selector with stable option values', () => {
        const rawCsi = toolContent['raw-csi'];
        const values = [...rawCsi.matchAll(/<option value="([^"]+)"/g)].map((match) => match[1]);
        assert.deepEqual(values, [
            'subcarrier-amplitudes',
            'csi-amplitude-surface',
            'channel-profile-deviation',
            'iq-constellation',
            'relative-phase-trails',
        ]);
        assert.equal((rawCsi.match(/class="js-raw-visualization"/g) || []).length, 1);
    });
});

describe('Firmware artifact authentication', () => {
    let keys;
    before(() => { keys = generateKeyPairSync('rsa', { modulusLength: 3072 }); });

    function fixture() {
        const bytes = new Uint8Array([0xE9, 1, 2, 3, 4]);
        const artifact = {
            chip: 'esp32c6', chip_family: 'ESP32-C6', build_type: 'factory', filename: 'espectre-matter-3.0.0-esp32c6.bin',
            url: '/artifacts/firmware/release/espectre-matter-3.0.0-esp32c6.bin',
            size: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex'),
        };
        const manifest = {
            channel: 'release', version: '3.0.0', release_tag: '3.0.0', commit: 'a'.repeat(40),
            frontends: { matter: { artifacts: [artifact] } },
        };
        const payload = Buffer.from(JSON.stringify({
            format: 'espectre-firmware-v1', channel: manifest.channel, version: manifest.version,
            release_tag: manifest.release_tag, commit: manifest.commit,
            artifacts: [{ ...artifact, frontend: 'matter', url: undefined }],
        }));
        const spki = keys.publicKey.export({ type: 'spki', format: 'der' });
        const id = createHash('sha256').update(spki).digest('hex');
        manifest.authentication = {
            key_id: id, payload: payload.toString('base64'),
            signature: sign('sha256', payload, { key: keys.privateKey,
                padding: constants.RSA_PKCS1_PSS_PADDING, saltLength: 32 }).toString('base64'),
        };
        return { manifest, artifact, bytes,
            registry: { schema_version: 1, keys: [{ id, algorithm: 'rsa3072', spki: spki.toString('base64') }] } };
    }

    it('verifies signatures and hashes while allowing staging URL changes', async () => {
        const { manifest, artifact, bytes, registry } = fixture();
        artifact.url = '/another/staging/path/' + artifact.filename;
        const inventory = await verifyCatalog(manifest, registry, { channel: 'release' });
        await verifyArtifact(inventory, 'matter', artifact, bytes);
        await assert.rejects(verifyArtifact(inventory, 'native', artifact, bytes));
        await assert.rejects(verifyArtifact(inventory, 'matter', artifact, bytes.slice(1)));
        const corrupt = bytes.slice();
        corrupt[2] ^= 1;
        await assert.rejects(verifyArtifact(inventory, 'matter', artifact, corrupt));
    });

    it('rejects unsigned catalogs, unknown keys, invalid signatures, and altered identities', async () => {
        const { manifest, registry } = fixture();
        const unsigned = { ...manifest, authentication: undefined };
        await assert.rejects(verifyCatalog(unsigned, registry));
        await assert.rejects(verifyCatalog(manifest, { schema_version: 1, keys: [] }));
        await assert.rejects(verifyCatalog(manifest, registry, { channel: 'develop' }));
        for (const [field, value] of [['version', '3.1.0'], ['channel', 'preview'], ['release_tag', 'snapshot'], ['commit', 'b']]) {
            await assert.rejects(verifyCatalog({ ...manifest, [field]: value }, registry));
        }
        for (const field of ['payload', 'signature']) {
            const altered = structuredClone(manifest);
            const data = Buffer.from(altered.authentication[field], 'base64');
            data[0] ^= 1;
            altered.authentication[field] = data.toString('base64');
            await assert.rejects(verifyCatalog(altered, registry));
        }
        for (const [field, value] of [['chip', 'esp32s3'], ['chip_family', 'ESP32-S3'], ['size', 1], ['sha256', '0'.repeat(64)]]) {
            const altered = structuredClone(manifest);
            altered.frontends.matter.artifacts[0][field] = value;
            await assert.rejects(verifyCatalog(altered, registry));
        }
        const duplicate = structuredClone(manifest);
        duplicate.frontends.matter.artifacts.push(duplicate.frontends.matter.artifacts[0]);
        await assert.rejects(verifyCatalog(duplicate, registry));
    });

    it('blocks erase and write after a signature or hash failure and writes the verified bytes', async (t) => {
        const { manifest, artifact, bytes, registry } = fixture();
        t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => registry }));
        const core = loadFlashCore();
        for (const fail of ['signature', 'hash', null]) {
            let downloads = 0;
            const operations = [];
            const catalog = structuredClone(manifest);
            if (fail === 'signature') catalog.authentication.signature = 'AA==';
            const downloaded = bytes.slice();
            if (fail === 'hash') downloaded[1] ^= 1;
            const operation = core.programImage({
                download: () => authenticateDownload(catalog, 'matter', [artifact], async () => {
                    downloads += 1;
                    return downloaded;
                }, new URL('https://espectre.dev/tools/flash/')),
                erase: true,
                onErase() {}, onWrite() {},
                eraseFlash: async () => operations.push('erase'),
                writeFlash: async ([received]) => {
                    assert.equal(received, downloaded);
                    operations.push('write');
                },
            });
            if (fail) {
                await assert.rejects(operation);
                assert.deepEqual(operations, []);
            } else {
                await operation;
                assert.deepEqual(operations, ['erase', 'write']);
            }
            assert.equal(downloads, fail === 'signature' ? 0 : 1);
        }
    });

    it('always verifies on development hosts and requires approval before erase or write', async (t) => {
        const core = loadFlashCore();
        for (const host of ['localhost', '127.0.0.1', '[::1]', 'test.espectre.dev']) {
            for (const failure of ['unsigned', 'key', 'signature', 'hash', 'registry', null]) {
                for (const approve of [false, true]) {
                    const { manifest, artifact, bytes, registry } = fixture();
                    if (failure === 'unsigned') delete manifest.authentication;
                    if (failure === 'key') registry.keys = [];
                    if (failure === 'signature') manifest.authentication.signature = 'AA==';
                    if (failure === 'hash') bytes[1] ^= 1;
                    t.mock.method(globalThis, 'fetch', async () => ({
                        ok: failure !== 'registry', json: async () => registry,
                    }));
                    const operations = [];
                    const operation = core.programImage({
                        download: () => authenticateDownload(manifest, 'matter', [artifact], async () => {
                            operations.push('download');
                            return bytes;
                        }, new URL(`https://${host}/tools/flash/`), async (error) => {
                            assert.ok(error instanceof Error);
                            operations.push('confirm');
                            return approve;
                        }),
                        erase: true, onErase() {}, onWrite() {},
                        eraseFlash: async () => operations.push('erase'),
                        writeFlash: async ([received]) => {
                            assert.equal(received, bytes);
                            operations.push('write');
                        },
                    });
                    if (failure && !approve) {
                        await assert.rejects(operation);
                        assert.deepEqual(operations, ['download', 'confirm']);
                    } else {
                        await operation;
                        assert.deepEqual(operations, failure
                            ? ['download', 'confirm', 'erase', 'write'] : ['download', 'erase', 'write']);
                    }
                }
            }
        }
    });

    it('never offers an override on production, LAN, or lookalike hosts', async () => {
        const { manifest, artifact, bytes } = fixture();
        delete manifest.authentication;
        for (const host of ['espectre.dev', 'www.espectre.dev', '192.168.1.2', 'localhost.example',
            'test.espectre.dev.example', 'other.espectre.dev', 'example.test.espectre.dev']) {
            let prompts = 0;
            let downloads = 0;
            await assert.rejects(authenticateDownload(manifest, 'matter', [artifact], async () => {
                downloads += 1;
                return bytes;
            }, new URL(`https://${host}/?unsigned=1`), () => { prompts += 1; return true; }));
            assert.equal(prompts, 0);
            assert.equal(downloads, 0);
        }
    });

    it('asks again for every attempt and defaults to rejection without explicit approval', async () => {
        const { manifest, artifact, bytes } = fixture();
        delete manifest.authentication;
        const args = [manifest, 'matter', [artifact], async () => bytes, new URL('http://localhost/')];
        await assert.rejects(authenticateDownload(...args));
        await assert.rejects(authenticateDownload(...args, () => 'true'));
        let prompts = 0;
        const confirm = () => { prompts += 1; return prompts === 1; };
        assert.equal((await authenticateDownload(...args, confirm))[0], bytes);
        await assert.rejects(authenticateDownload(...args, confirm));
        assert.equal(prompts, 2);
    });

    it('asks once after all downloads and never overrides a failed firmware download', async (t) => {
        const { manifest, artifact, bytes, registry } = fixture();
        t.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => registry }));
        bytes[1] ^= 1;
        const artifacts = [artifact, { ...artifact, filename: 'unlisted.bin', url: '/unlisted.bin' }];
        const location = new URL('https://test.espectre.dev/');
        const downloads = [];
        let prompts = 0;
        const result = await authenticateDownload(manifest, 'matter', artifacts, async (url) => {
            downloads.push(url);
            return bytes;
        }, location, () => {
            assert.deepEqual(downloads, artifacts.map((item) => item.url));
            prompts += 1;
            return true;
        });
        assert.equal(prompts, 1);
        assert.equal(result.length, artifacts.length);
        for (const received of result) assert.equal(received, bytes);
        const downloadError = new Error('Download failed');
        await assert.rejects(authenticateDownload(manifest, 'matter', artifacts, async (url) => {
            if (url === artifacts[1].url) throw downloadError;
            return bytes;
        }, location, () => { prompts += 1; return true; }), (error) => error === downloadError);
        assert.equal(prompts, 1);
    });
});
