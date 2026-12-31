/*
 * ESPectre - Website tool contracts
 *
 * Copyright 2026 Francesco Pace <francescopace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { before, describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';
import { crc32 } from 'node:zlib';
import { createHash, generateKeyPairSync, sign, constants } from 'node:crypto';
import { verifyCatalog, verifyArtifact, authenticateDownload } from '../../docs/web/assets/js/firmware-auth.mjs';
import { AnsiUp } from '../../docs/web/node_modules/ansi_up/ansi_up.js';
import { build } from '../../docs/web/node_modules/esbuild/lib/main.js';
import serialConfig from '../../docs/web/esbuild.config.mjs';
import { simulatedBoard } from './fixtures/simulated_board.mjs';
import { SERIAL_PACKET_HEADER, ImprovSerialMessageType, ImprovSerialCurrentState } from '../../docs/web/node_modules/@improv-wifi/serial-sdk/dist/const.js';
import { index, read, routeManifest, runAppShell, runSiteScript, toolContent } from './fixtures/site_test_helpers.mjs';
import { peer, result } from './fixtures/peer_discovery_fixture.mjs';
import { rawFrame } from './fixtures/raw_csi_fixture.mjs';

// Exercise the real markup's message slots with distinct tokens. Changing the
// copy, including the language or the order of the words, must not break tests.
function monitorLabels(selector) {
    const tag = toolContent.monitor.match(new RegExp('<[^>]*\\b' + selector.slice(1) + '\\b[^>]*>'))?.[0] || '';
    return Object.fromEntries(Array.from(tag.matchAll(/\bdata-([\w-]+)=/g), ([, name]) =>
        [name.replace(/-([a-z])/g, (_, c) => c.toUpperCase()), '<' + name + '>']));
}

function loadFlashRuntime(globals = {}) {
    const window = {};
    const context = {
        window, URL, Set, Map, Object, String, Number, Math, RegExp,
        Promise, TextEncoder, TextDecoder, Uint8Array, Blob,
        setTimeout, clearTimeout, setInterval, clearInterval, console,
        ...globals,
    };
    vm.createContext(context);
    runSiteScript('docs/web/assets/js/flash-tool.js', context, {
        importModuleDynamically: vm.constants.USE_MAIN_CONTEXT_DEFAULT_LOADER,
    });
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
                flashRecordInstalledFirmware() {}, flashReleaseUsb() {}, flashDelay: async () => {},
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
            const lost = ['erase', 'write'].includes(failedStage);
            assert.equal(result.error_type, lost ? 'UsbPortLostError' : failed ? 'NetworkError' : undefined);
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
                Date, errorType, $$: () => [], activeToolName: () => 'game', browserSupport: {},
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
        const template = index.match(/<template id="device-tool-scripts">([\s\S]*?)<\/template>/)[1];
        const shared = [...template.matchAll(/<script src="([^"]+)"/g)].map(([, src]) => src);
        const extras = new Map([...index.matchAll(/<main\b[^>]*data-page="([^"]+)"[^>]*data-script-src="([^"]+)"/g)]
            .map(([, page, src]) => [page, src]));
        const shell = index.replace(template, '');
        for (const src of [...shared, ...extras.values()]) {
            assert.ok(!shell.includes(`<script src="${src}"`), `${src} must stay off the initial load path`);
        }
        const requests = [];
        const context = runAppShell({
            deviceToolsReady: false,
            document: { querySelector: selector => selector === '#device-tool-scripts'
                ? { content: { querySelectorAll: () => shared.map(src => ({ getAttribute: () => src })) } }
                : { dataset: { scriptSrc: extras.get(selector.match(/data-page="([^"]+)"/)[1]) } } },
            loadScriptOnce: async src => { requests.push(src); },
        });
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

    it('shares a pending script request and retries the failed load once', async () => {
        const scripts = [];
        const context = runAppShell({
            document: {
                createElement: () => Object.assign(new EventTarget(), {
                    dataset: {}, remove() { scripts.splice(scripts.indexOf(this), 1); }
                }),
                head: { appendChild: script => scripts.push(script) },
            },
        });
        const url = '/assets/js/configure-tool.js';
        const first = context.loadScriptOnce(url);
        assert.equal(context.loadScriptOnce(url), first);
        assert.equal(scripts.length, 1);
        scripts[0].dispatchEvent(new Event('error'));
        await assert.rejects(first);
        assert.equal(scripts.length, 0);
        const retry = context.loadScriptOnce(url);
        scripts[0].dispatchEvent(new Event('load'));
        await retry;
        await context.loadScriptOnce(url);
        assert.equal(scripts.length, 1);
        const freshShell = runAppShell({
            document: { querySelector: selector => selector === `script[src="${url}"]` ? scripts[0] : null },
        });
        await freshShell.loadScriptOnce(url);
        assert.equal(scripts.length, 1);
    });

    it('reports lazy-script and initializer failures while allowing a retry', async () => {
        const container = { dataset: {} };
        const path = routeManifest.routes.find(route => route.name === 'tool-game').staticPath;
        const context = runAppShell({
            window: { trackEvent: (name, params) => context.events.push({ name, params }) },
            conn: {}, demoSysinfoSnapshot: null,
            deviceToolsReady: true, console: { warn() {} },
            document: { querySelector: selector => selector.includes('.js-static-content') ? container
                : { dataset: { scriptSrc: '/assets/js/game-tool.js' } } },
            location: new URL(path, routeManifest.siteOrigin),
            navigateToRoute: (route) => { context.destination = route; },
            fetch: async () => ({ ok: true, text: async () => toolContent.game }),
            loadScriptOnce: async () => { throw new TypeError('private URL'); },
            cfgRefreshDevice: async () => { context.refreshes += 1; },
            refreshes: 0,
            events: []
        });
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

describe('Live tool playback', () => {
    it('updates the theremin pitch and waveform and stops both audio and animation on exit', () => {
        const toggle = new EventTarget();
        const wave = Object.assign(new EventTarget(), { value: 'sine' });
        const pitches = [], notices = [];
        let frame, stopped = false, closed = false, energy = 0;
        const oscillator = {
            frequency: { setTargetAtTime: hz => pitches.push(hz) },
            connect: gain => gain, start() {}, stop() { stopped = true; },
        };
        class AudioContext {
            createOscillator() { return oscillator; }
            createGain() { return { gain: { setTargetAtTime() {} }, connect() {} }; }
            close() { closed = true; }
        }
        const context = vm.createContext({
            window: {}, document: { getElementById: () => wave }, toast: message => notices.push(message),
            $: selector => selector === '.js-th-toggle' ? toggle : {}, track() {},
            performance: { now: () => 10 + pitches.length * 20 },
            energyFraction: () => energy, evaluationIntervalMs: () => 100,
            requestAnimationFrame: callback => { frame = callback; return 1; },
            cancelAnimationFrame: id => { assert.equal(id, 1); frame = null; },
        });
        runSiteScript('docs/web/assets/js/theremin-tool.js', context);
        context.thereminInit();
        toggle.dispatchEvent(new Event('click'));
        assert.equal(notices.length, 1);
        assert.equal(frame, undefined);
        context.window.AudioContext = AudioContext;
        toggle.dispatchEvent(new Event('click'));
        assert.equal(oscillator.type, 'sine');
        context.thereminStart();
        assert.equal(pitches.length, 1);
        energy = 1;
        frame();
        assert.ok(pitches[1] > pitches[0]);
        wave.value = 'triangle';
        wave.dispatchEvent(new Event('change'));
        assert.equal(oscillator.type, 'triangle');
        toggle.dispatchEvent(new Event('click'));
        assert.ok(stopped && closed);
        assert.equal(frame, null);
        context.thereminStop();
        assert.equal(notices.length, 1);
    });

    const views = [...toolContent['raw-csi'].matchAll(/<option value="([^"]+)"/g)].map(([, value]) => value);

    function loadCsi({ mode = 'direct', observer = true } = {}) {
        let now = 100, frame, points = 0;
        const events = [];
        const timers = new Map();
        const arcs = [];
        const stage = { clientWidth: 960 };
        const nodes = new Map([['.raw-csi-visualization-stage', stage]]);
        const $ = selector => {
            if (!nodes.has(selector)) {
                const classes = new Set();
                nodes.set(selector, Object.assign(new EventTarget(), {
                    classList: {
                        toggle: (cls, active) => active ? classes.add(cls) : classes.delete(cls),
                        contains: cls => classes.has(cls),
                    },
                }));
            }
            return nodes.get(selector);
        };
        const sample = (x, y) => {
            assert.ok(Number.isFinite(x) && Number.isFinite(y));
            points++;
        };
        const drawing = {
            moveTo: sample, lineTo: sample, arc(x, y) { sample(x, y); arcs.push({ x, y }); },
            clearRect() {}, fillRect() {}, strokeRect() {},
            beginPath() {}, closePath() {}, stroke() {}, fill() {}, fillText() {}, setLineDash() {},
            save() {}, restore() {}, rotate() {}, translate() {},
        };
        const canvas = Object.assign($('.js-raw-visualization'), {
            style: {}, closest: () => stage, getContext: () => drawing,
            setAttribute(name, value) { this[name] = value; },
        });
        const select = $('.js-raw-visualization-select');
        const client = {
            connected: true, rawEndpoint: '/espectre/v1/csi',
            capabilities: { features: { csi: true }, csi: { protocol_version: 1, marker: '👻' } },
        };
        const conn = { status: 'connected', mode, movement: 0.6 };
        const context = vm.createContext({
            $, conn, directClient: mode === 'demo' ? null : client, AbortController, Uint8Array,
            window: Object.assign(new EventTarget(), { matchMedia: () => ({ matches: stage.clientWidth < 620 }) }),
            ResizeObserver: observer ? class {
                constructor(onResize) { this.onResize = onResize; }
                observe(node) { node.resize = this.onResize; }
            } : undefined,
            performance: { now: () => now },
            setInterval(callback, ms) { timers.set(callback, ms); return callback; },
            clearInterval: callback => timers.delete(callback),
            requestAnimationFrame: callback => { frame = callback; return 1; },
            markToolReady() {}, connectionParams: () => ({}), connectionInputMode: () => mode,
            connectionTransport: () => mode === 'demo' ? 'simulation' : 'direct_http',
            track(event, data) { events.push({ event, ...data }); return true; },
            errorType: error => error.name,
        });
        runSiteScript('docs/web/assets/js/espectre-direct.js', context);
        runSiteScript('docs/web/assets/js/csi-tool.js', context);
        context.rawCsiInit();
        function advance(ms) {
            for (let elapsed = 10; elapsed <= ms; elapsed += 10) {
                now += 10;
                for (const [callback, interval] of timers) if (elapsed % interval === 0) callback();
            }
        }
        function draw(value, delta = 50) {
            select.value = value;
            select.dispatchEvent(new Event('change'));
            points = 0;
            arcs.length = 0;
            now += delta;
            frame(now);
            return points;
        }
        return { $, context, conn, client, timerCount: () => timers.size, events, draw, advance, canvas, stage, select, arcs };
    }

    it('renders finite CSI data in every selectable view and stops the demo timers', async () => {
        const { $, context, timerCount, draw, advance, select, canvas } = loadCsi({ mode: 'demo', observer: false });
        assert.ok(context.rawCsiUseConnection());
        assert.ok(views.length);
        for (const view of views) assert.equal(draw(view), 0);
        await context.rawCsiStart();
        advance(1100);
        assert.ok(Number($('.js-raw-fresh').textContent) > 0);
        const labels = new Set();
        for (const value of views) {
            assert.ok(draw(value) > 0, value);
            assert.equal(select.value, value);
            labels.add(canvas['aria-label']);
        }
        assert.equal(labels.size, views.length);
        await context.rawCsiStop();
        assert.equal(timerCount(), 0);
    });

    it('offers the CSI workspace only for a compatible connection and restores device selection', async () => {
        const { $, conn, client, context, events } = loadCsi();
        const workspace = $('.js-raw-csi-workspace');
        const hint = $('.js-raw-csi-external-hint');
        const unavailable = $('.js-raw-csi-unavailable');
        conn.status = 'disconnected';
        assert.equal(context.rawCsiUseConnection(), false);
        assert.ok(workspace.hidden && unavailable.hidden);
        assert.equal($('.js-raw-csi-onboarding').hidden, false);
        await context.rawCsiStart();
        conn.status = 'connected';
        client.connected = false;
        await context.rawCsiStart();
        client.connected = true;
        client.capabilities.features.csi = false;
        await context.rawCsiStart();
        assert.equal(events.length, 0);
        assert.equal(context.rawCsiUseConnection(), false);
        assert.equal(unavailable.hidden, false);
        client.capabilities.features.csi = true;
        const protocol = client.capabilities.csi;
        for (const change of [{ marker: '?' }, { protocol_version: 2 }]) {
            client.capabilities.csi = { ...protocol, ...change };
            assert.equal(context.rawCsiUseConnection(), false);
            assert.ok(workspace.hidden);
        }
        client.capabilities.csi = protocol;
        assert.ok(context.rawCsiUseConnection());
        assert.equal(workspace.hidden, false);
        assert.ok(hint.hidden);
        conn.trafficGeneratorMode = 'external';
        assert.ok(context.rawCsiUseConnection());
        assert.equal(hint.hidden, false);
        const actions = [];
        context.disconnect = () => actions.push('disconnect');
        context.directEndpointInput = () => ({ focus() { actions.push('focus'); } });
        $('.js-raw-csi-choose-device').dispatchEvent(new Event('click'));
        assert.deepEqual(actions, ['disconnect', 'focus']);
    });

    it('ignores a late response from a cancelled CSI start while the replacement is streaming', async () => {
        const { $, context, events, timerCount } = loadCsi();
        const first = Promise.withResolvers();
        const toggle = $('.js-raw-csi-toggle');
        const calls = [];
        let stream;
        context.fetch = (url, options) => {
            calls.push({ url, ...options });
            if (calls.length === 1) return first.promise;
            return { ok: true, body: new ReadableStream({ start(controller) { stream = controller; } }) };
        };
        const starting = context.rawCsiStart();
        await context.rawCsiStart();
        assert.equal(calls.length, 1);
        toggle.dispatchEvent(new Event('click'));
        assert.ok(calls[0].signal.aborted);
        const streaming = context.rawCsiStart();
        first.resolve({ ok: false, status: 503 });
        await starting;
        assert.equal(timerCount(), 1);
        assert.ok(toggle.classList.contains('btn-secondary'));
        await context.rawCsiStop();
        assert.ok(calls[1].signal.aborted);
        stream.enqueue(new Uint8Array([0]));
        await streaming;
        assert.deepEqual(events.map(entry => entry.result), ['attempt', 'cancelled', 'attempt', 'cancelled']);
        assert.equal(timerCount(), 0);
    });

    it('recovers after a failed HTTP response, missing stream body, and premature end of data', async () => {
        const { $, context, events, timerCount } = loadCsi();
        const status = $('.js-raw-csi-status');
        const toggle = $('.js-raw-csi-toggle');
        for (const response of [
            { ok: false, status: 503 }, { ok: true, status: 204, body: null },
            { ok: true, body: new ReadableStream({ start(controller) { controller.close(); } }) },
        ]) {
            context.fetch = async () => response;
            await context.rawCsiStart();
            assert.ok(status.classList.contains('is-error'));
            assert.ok(toggle.classList.contains('btn-primary'));
            assert.equal(timerCount(), 0);
            assert.deepEqual(events.splice(0).map(entry => entry.result), ['attempt', 'failure']);
        }
        $('.js-raw-csi-toggle').dispatchEvent(new Event('click'));
        assert.equal(status.classList.contains('is-error'), false);
        await context.rawCsiStop();
        assert.equal(events.at(-1).result, 'cancelled');
    });

    function openCsiStream() {
        const fixture = loadCsi();
        const { context } = fixture;
        let source, request;
        const body = new ReadableStream({ start(controller) { source = controller; } });
        context.fetch = async (url, options) => {
            request = { url, ...options };
            return { ok: true, body };
        };
        const streaming = context.rawCsiStart();
        return {
            ...fixture, request,
            async send(chunk) {
                source.enqueue(chunk);
                await new Promise(resolve => setImmediate(resolve));
            },
            async stop() {
                await context.rawCsiStop();
                source.close();
                await streaming;
            },
        };
    }

    it('decodes fragmented HTTP frames, reports radio metrics, and plots signed I/Q coordinates', async () => {
        const { $, client, request, send, stop, advance, draw, arcs, canvas, events } = openCsiStream();
        assert.equal(request.url, client.rawEndpoint);
        assert.equal(request.headers.Accept, 'application/octet-stream');
        assert.equal(request.cache, 'no-store');
        const first = rawFrame({
            captureUs: 200000n, rssi: -65, noiseFloor: -93, payload: [0, 0, 1, 2, 3, 4, 0, 0],
        });
        await send(first.subarray(0, first.length - 1));
        assert.deepEqual(events.map(entry => entry.result), ['attempt']);
        advance(1000);
        assert.equal(Number($('.js-raw-pps').textContent), 0);
        const second = rawFrame({
            sequence: 0x100000000n, fresh: 2n, dropped: 3n, backpressure: 4n,
            captureUs: 250000n, rssi: -55, noiseFloor: -97,
            payload: [0, 0, 10, -20, -8, 24, 0, 0],
        });
        await send(Buffer.concat([first.subarray(-1), second]));
        advance(1000);
        for (const [field, expected] of Object.entries({
            pps: 2, fresh: 2, dropped: 3, backpressure: 4, 'capture-interval': 50, rssi: -60, snr: 35,
        })) assert.equal(Number($('.js-raw-' + field).textContent), expected, field);
        draw('iq-constellation');
        assert.equal(arcs.length, 2);
        assert.ok(arcs[0].x < canvas.width / 2 && arcs[0].y < canvas.height / 2);
        assert.ok(arcs[1].x > canvas.width / 2 && arcs[1].y > canvas.height / 2);
        await stop();
        assert.ok(request.signal.aborted);
        assert.equal(Number($('.js-raw-pps').textContent), 0);
        assert.deepEqual(events.map(entry => entry.result), ['attempt', 'success', 'stopped']);
    });

    it('renders sparse carriers after empty readings, throttles redraws, and resizes for mobile', async () => {
        const { draw, stage, canvas, select, send, stop } = openCsiStream();
        const original = canvas.width;
        stage.clientWidth = 0;
        stage.resize();
        assert.equal(canvas.width, original);
        stage.clientWidth = 380;
        stage.resize();
        assert.equal(canvas.width, 380);
        assert.equal(canvas.style.height, canvas.height + 'px');
        stage.resize();
        draw('unknown');
        assert.ok(views.includes(select.value));
        const empty = new Uint8Array(128);
        await send(rawFrame({ payload: empty }));
        await send(rawFrame({ sequence: 2n, fresh: 2n, payload: empty }));
        assert.equal(draw('relative-phase-trails'), 0);
        assert.ok(draw('csi-amplitude-surface') > 0);
        await send(rawFrame({ sequence: 3n, fresh: 3n, payload: [0, 0, 0, 0] }));
        assert.equal(draw('csi-amplitude-surface'), 0);
        assert.equal(draw('channel-profile-deviation'), 0);
        await send(rawFrame({ sequence: 4n, fresh: 4n, payload: [0, 0, 1, 2, 0, 0, 3, 4, 0, 0] }));
        assert.equal(draw('subcarrier-amplitudes', 1), 0);
        for (const view of ['subcarrier-amplitudes', 'csi-amplitude-surface', 'channel-profile-deviation']) {
            assert.ok(draw(view) > 0, view);
        }
        await stop();
    });

    it('does not present a malformed CSI stream as ready or retain its metrics timer', async () => {
        const { $, request, send, stop, events, timerCount } = openCsiStream();
        await send(rawFrame({ payload: [1, 2, 3] }));
        assert.deepEqual(events.map(entry => entry.result), ['attempt', 'failure']);
        assert.ok($('.js-raw-csi-status').classList.contains('is-error'));
        assert.ok(request.signal.aborted);
        assert.equal(timerCount(), 0);
        await stop();
    });
});

describe('Demo game controls', () => {
    // The Node canvas fixture cannot measure CSS layout. Use a single offline browser
    // process and one frame per viewport when a Chrome executable is supplied.
    if (process.env.ESPECTRE_TEST_CHROME) {
        it('keeps the result and both actions visible and leaves the flight lanes clear at different screen sizes', (t) => {
            const dir = mkdtempSync(join(tmpdir(), 'espectre-game-'));
            t.after(() => rmSync(dir, { recursive: true, force: true }));
            const file = join(dir, 'game.html');
            const { context, $ } = startFight(3, { input: 'demo' });
            context.gameDefeatBoss();
            writeFileSync(file, `<!doctype html><meta charset="utf-8"><body>
                <template><style>${read('docs/web/assets/css/styles.css')}</style>
                    <main class="page-narrow page-tool">${toolContent.game}</main>
                </template>
                <script>
                ${read('docs/web/assets/js/game-tool.js')}
                let $;
                const conn = { mode: 'demo' };
                const failures = [];
                for (const width of [220, 240, 280, 320, 360, 375, 480, 481, 600, 768, 800, 850, 930, 1280]) {
                    const frame = document.createElement('iframe');
                    frame.width = width;
                    frame.height = 1000;
                    document.body.append(frame);
                    const doc = frame.contentDocument;
                    doc.open();
                    doc.write('<!doctype html><body>');
                    doc.close();
                    doc.body.append(document.querySelector('template').content.cloneNode(true));
                    const get = selector => doc.querySelector(selector);
                    const rect = selector => get(selector).getBoundingClientRect();
                    $ = get;
                    get('.js-has-live').hidden = false;
                    gameSetPhase('idle', 'READY');
                    gameResizeCanvas();
                    const preview = rect('.game-canvas');
                    const actions = rect('.game-actions');
                    // Rose follows Spectre from the ground to the flight lane in the opening preview.
                    const roseRight = preview.left + gameRoseX() + gameRoseSize() / 2;
                    if (!actions.height || actions.left < preview.left || actions.right > preview.right || actions.bottom > preview.bottom ||
                        (actions.left < roseRight && actions.right > preview.left + game.player.x &&
                            actions.top < preview.top + gameGroundY() && actions.bottom > preview.top + gameFlightY())) {
                        failures.push([width, 'preview', actions.left - preview.left, actions.top - preview.top]);
                    }
                    get('.game-screen').dataset.phase = 'done';
                    get('.js-game-levels').hidden = true;
                    get('.js-game-secondary').hidden = false;
                    get('.js-game-badge').textContent = ${JSON.stringify($('.js-game-badge').textContent)};
                    get('.js-game-start').textContent = ${JSON.stringify($('.js-game-start').textContent)};
                    get('.js-game-stars').textContent = '★★★';
                    get('.js-game-score').textContent = '45000';
                    const screen = rect('.game-screen');
                    const resultCanvas = rect('.game-canvas');
                    const result = rect('.game-status');
                    if (!result.height || result.top < rect('.game-screen-controls').bottom) failures.push([width, 'result']);
                    for (const action of ['.js-game-start', '.js-game-secondary']) {
                        const button = rect(action);
                        if (!button.height || button.top < result.bottom || button.bottom > screen.bottom ||
                            button.left < screen.left || button.right > screen.right) failures.push([width, action]);
                    }
                    const touch = () => frame.contentWindow.getComputedStyle(get('.game-canvas')).touchAction;
                    conn.mode = 'direct';
                    gameSetPhase('running');
                    if (touch() === 'pinch-zoom' || touch() === 'none') failures.push([width, 'sensor scroll']);
                    conn.mode = 'demo';
                    gameSetPhase('running');
                    if (!['pinch-zoom', 'none'].includes(touch())) failures.push([width, 'demo hold', touch()]);
                    const replay = rect('.game-canvas');
                    if (replay.width !== resultCanvas.width || replay.height !== resultCanvas.height) {
                        failures.push([width, 'replay canvas', resultCanvas.height, replay.height]);
                    }
                    if (rect('.js-game-badge').width) failures.push([width, 'flight badge']);
                    get('.js-game-best').textContent = '45000';
                    gameResizeCanvas();
                    const canvas = rect('.game-canvas');
                    const controls = rect('.game-screen-controls');
                    const status = rect('.game-status');
                    if ((controls.right > status.left && controls.bottom > status.top) || status.right > canvas.right || status.left < canvas.left ||
                        Math.max(controls.bottom, status.bottom) > canvas.top + gameFlightY()) {
                        failures.push([width, 'flight', canvas.width, controls.right, status.left, status.bottom - canvas.top]);
                    }
                    for (let level = 1; level <= GAME_LEVELS.length; level++) {
                        game.level = level;
                        gameStartCourse();
                        for (const { text, action } of game.cues) {
                            gameSetCue(text, action);
                            if (rect('.game-cue').top < canvas.top + gameGroundY()) {
                                failures.push([width, 'ground', level, canvas.width, rect('.game-cue').height]);
                                break;
                            }
                        }
                        gameStartBoss();
                        game.boss.entered = 1;
                        const headroom = Math.max(controls.bottom, status.bottom) - canvas.top;
                        for (const sprites of [false, true]) {
                            gameBossImage = sprites ? { complete: true, naturalWidth: 1024 } : null;
                            const box = gameBossBox();
                            const bar = [];
                            gameDrawBossHealth({
                                save() {}, restore() {}, fillText() {},
                                fillRect: (x, y, w, h) => bar.push({ x, y, w, h }),
                            }, box, 1);
                            const playerRight = game.player.x + game.player.size;
                            if (!bar.length || bar.some(({ x, y, w, h }) =>
                                x < 0 || x + w > canvas.width || y < headroom || y + h > box.y ||
                                (x < playerRight && y + h > gameFlightY()))) {
                                failures.push([width, 'boss health', level, sprites, headroom, box.y, bar[0]]);
                            }
                        }
                        gameBossImage = null;
                    }
                    // The last victory keeps the field in place, even after the score is shown.
                    game.won = true;
                    game.player.y = gameFlightY();
                    gameSetPhase('done');
                    const hearts = [];
                    const drawHeart = gameDrawHeart;
                    gameDrawHeart = (ctx, x, y) => hearts.push(y);
                    gameDrawSharedHeart(game.ctx);
                    gameShowRescueResult();
                    gameDrawSharedHeart(game.ctx);
                    gameDrawHeart = drawHeart;
                    if (hearts.length !== 2 || hearts[0] !== hearts[1]) failures.push([width, 'heart', ...hearts]);
                    const field = rect('.game-canvas');
                    if (field.width !== canvas.width || field.height !== canvas.height || !rect('.js-game-stars').width ||
                        rect('.game-status').bottom > field.top + gameFlightY()) failures.push([width, 'reunion']);
                    for (const action of ['.js-game-start', '.js-game-secondary']) {
                        const button = rect(action);
                        if (!button.height || button.top < field.top + gameGroundY() || button.bottom > field.bottom ||
                            button.left < field.left || button.right > field.right) failures.push([width, 'reunion', action]);
                    }
                    gameClearRun();
                }
                document.body.textContent = JSON.stringify(failures);
                </script>`);
            const html = execFileSync(process.env.ESPECTRE_TEST_CHROME, [
                '--headless', '--no-first-run', '--disable-background-networking', '--disable-extensions',
                '--user-data-dir=' + join(dir, 'profile'), '--dump-dom', pathToFileURL(file).href,
            ], { encoding: 'utf8', timeout: 15000, stdio: ['ignore', 'pipe', 'pipe'] });
            assert.deepEqual(JSON.parse(html.match(/<body>(.+?)<\/body>/)[1]), []);
        });
    }

    function loadGame({ monitorFirst = false, intro = false, tutorial = false, level = 1, saved = new Map(), beforeMount } = {}) {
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
            createRadialGradient: gradient, save() {}, restore() {}, rotate() {}, translate() {}, scale() {}, rect() {}, clip() {},
            moveTo() {}, lineTo() {}, arc() {}, ellipse() {}, quadraticCurveTo() {}, beginPath() {},
            arcTo(x1, y1, x2, y2, radius) {
                assert.ok(radius >= 0, 'Canvas arcs need a nonnegative radius');
            },
            closePath() {}, stroke() {}, fill() {}, fillText() {},
            drawImage(image, ...args) {
                assert.ok(args.every(Number.isFinite));
                if (args.length === 8) crops.push(args);
            },
        };
        canvas.getBoundingClientRect = () => bounds;
        canvas.getContext = () => drawing;
        const slider = $('.js-game-threshold');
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
            $, $$: () => [], Math: Object.assign(Object.create(Math), { random: () => 0.1 }),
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
        vm.runInContext("route = 'tool-game'; conn.mode = 'demo'; conn.status = 'connected'; conn.movement = 0.6", context);
        runSiteScript('docs/web/assets/js/game-tool.js', context);
        Object.assign(context.window, {
            gameSetFlight: context.gameSetFlight, gameSensingActive: context.gameSensingActive,
            gameStartPreview: context.gameStartPreview, gameThresholdLocked: context.gameThresholdLocked
        });
        context.window.localStorage = {
            getItem: key => saved.get(key) ?? null, setItem: (key, value) => saved.set(key, value),
        };
        if (beforeMount) {
            context.$ = () => null;
            beforeMount(context);
            context.$ = $;
        }
        context.gameInit();
        $(`.js-game-level${level}`).dispatchEvent(new Event('click'));
        const state = vm.runInContext(
            '({ game, conn, delay: GAME_START_DELAY_MS, orbPoints: GAME_ORB_POINTS, levels: GAME_LEVELS, bosses: GAME_BOSSES })', context);
        if (!intro) state.game.introSeen = true;
        if (!tutorial) ['demo', 'direct'].forEach(input => state.game.tutorialDone.add(input));
        return { ...state, boss: state.bosses.router.phases[0], canvas, context, slider, fullscreen, $, events, images, bounds, crops, advance, frames, timers };
    }

    it('handles telemetry and a device reset while the game fragment is still loading', () => {
        const { $, frames, game } = loadGame({
            beforeMount(context) {
                context.gameOnTelemetry();
                context.gameReset();
            },
        });
        assert.equal(frames.size, 0);
        assert.equal($('.js-game-score').textContent, String(game.score));
        assert.ok($('.js-game-lives-label').textContent);
        assert.equal($('.game-screen').dataset.hurt, 'false');
    });

    for (const monitorFirst of [false, true]) {
        it(`applies both flight sliders when opened ${monitorFirst ? 'after Monitor' : 'directly'}`, () => {
            const { game, slider, fullscreen } = loadGame({ monitorFirst });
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

    it('keeps the focused sensor game in view without letting flight keys override the device', () => {
        const { game, canvas } = startLevel();
        for (const key of [' ', 'ArrowUp', 'Tab']) {
            const event = Object.assign(new Event('keydown', { cancelable: true }), { key });
            canvas.dispatchEvent(event);
            assert.equal(event.defaultPrevented, key !== 'Tab');
            assert.equal(game.flightActive, false);
        }
    });

    it('uses device readings for preview and ignores demo controls outside demo mode', () => {
        const { canvas, context, conn, game, advance, frames } = loadGame();
        conn.mode = 'direct';
        const initialY = game.player.y;
        context.gameOnTelemetry();
        context.gameOnTelemetry();
        assert.equal(frames.size, 1);
        advance(50);
        assert.ok(game.player.y < initialY);
        conn.movement = 0;
        context.gameOnTelemetry();
        canvas.dispatchEvent(new Event('pointerdown'));
        assert.equal(game.flightActive, false);
        const raisedY = game.player.y;
        advance(50);
        assert.ok(game.player.y > raisedY);
        assert.equal(game.distance, 0);
        vm.runInContext("route = 'tool-monitor'", context);
        conn.movement = 1;
        context.gameOnTelemetry();
        advance(50);
        assert.equal(game.flightActive, false);
        assert.equal(frames.size, 0);
    });

    it('captures pointer drags on the vertical slider and releases the flight keys', () => {
        const { canvas, game, slider, fullscreen } = loadGame();
        const drag = (type, clientY) => fullscreen.dispatchEvent(Object.assign(
            new Event(type, { cancelable: true }), { pointerId: 7, clientY }));
        assert.equal(drag('pointermove', 100), true);
        assert.equal(drag('pointerdown', 70), false);
        assert.equal(slider.value, '1');
        assert.equal(drag('pointermove', 225), false);
        assert.equal(slider.value, '0');
        canvas.dispatchEvent(Object.assign(new Event('pointerdown'), { pointerId: 2 }));
        assert.equal(canvas.capture, 2);
        canvas.dispatchEvent(new Event('pointerup'));
        assert.equal(game.flightActive, false);
        for (const type of ['keydown', 'keyup']) {
            canvas.dispatchEvent(Object.assign(new Event(type), { key: ' ' }));
            assert.equal(game.flightActive, type === 'keydown');
        }
    });

    it('keeps the game playable through image fallback and crops the factory to the resized canvas', async () => {
        const { context, images, bounds, crops, canvas } = loadGame();
        context.window.devicePixelRatio = 3;
        context.gameResizeCanvas();
        assert.equal(canvas.width, 2 * bounds.width);
        const pending = context.gameLoadBackdrop();
        assert.equal(context.gameLoadBackdrop(), pending);
        const [ghost] = images;
        const factory = images.find(image => image.src.endsWith('/factory.avif'));
        assert.ok(statSync(new URL('../../docs/web' + ghost.src, import.meta.url)).size > 0);
        ghost.dispatchEvent(new Event('error'));
        assert.equal(ghost.src, '/assets/images/brand/espectre-logo.svg');
        assert.equal(factory.src, '/assets/images/game/factory.avif');
        factory.dispatchEvent(new Event('error'));
        assert.equal(factory.src, '/assets/images/game/factory.webp');
        Object.assign(factory, { complete: true, naturalWidth: 1200, naturalHeight: 600 });
        factory.dispatchEvent(new Event('load'));
        assert.equal(await pending, factory);
        assert.ok(crops.at(-1)[1] > 0);
        Object.assign(ghost, { complete: true, naturalWidth: 128 });
        ghost.dispatchEvent(new Event('load'));
        context.gameStart();
        bounds.width = 480;
        context.window.dispatchEvent(new Event('resize'));
        assert.ok(crops.at(-1)[0] > 0);
        assert.equal(crops.at(-1)[6], bounds.width);
        assert.equal(crops.at(-1)[7], Math.round(context.gameGroundY()));
        for (const [x, y, width, height, , , w, h] of crops) {
            assert.ok(x >= 0 && x + width <= factory.naturalWidth);
            assert.ok(y >= 0 && y + height <= factory.naturalHeight);
            assert.equal(width / height, w / h);
        }
    });

    it('retries an unavailable panorama on start and keeps the recovered image for replays', async () => {
        const { context, images, canvas } = loadGame();
        const pending = context.gameLoadBackdrop();
        const original = images.at(-1);
        const path = original.src;
        original.dispatchEvent(new Event('error'));
        original.dispatchEvent(new Event('error'));
        assert.equal(await pending, null);

        context.gameStart();
        const retry = images.find(image => image.src === path && image !== original);
        assert.ok(retry);
        const drawn = [];
        canvas.getContext('2d').drawImage = image => drawn.push(image);
        Object.assign(retry, { complete: true, naturalWidth: 1400, naturalHeight: 500 });
        retry.dispatchEvent(new Event('load'));
        assert.ok(drawn.includes(retry));
        context.gameStart();
        assert.equal(images.filter(image => image.src === path).length, 1);
    });

    it('draws only the selected panorama when image loads finish out of order', () => {
        const { context, canvas, images, $, levels } = loadGame();
        const drawn = [];
        canvas.getContext('2d').drawImage = image => drawn.push(image);
        const finish = image => {
            Object.assign(image, { complete: true, naturalWidth: 1400, naturalHeight: 500 });
            image.dispatchEvent(new Event('load'));
        };
        context.gameResizeCanvas();
        const first = images.find(image => image.src.endsWith('/' + levels[0].theme + '.avif'));
        assert.deepEqual(images.map(image => image.src).sort(), [
            '/assets/images/game/arcade-pink-spectre.webp',
            '/assets/images/game/arcade-spectre.webp',
            first.src,
        ].sort());
        $('.js-game-level2').dispatchEvent(new Event('click'));
        const second = images.at(-1);
        assert.equal(second.src, '/assets/images/game/' + levels[1].theme + '.avif');
        finish(second);
        finish(first);
        context.gameResizeCanvas();
        assert.ok(drawn.length && drawn.every(image => image === second));
        $('.js-game-level1').dispatchEvent(new Event('click'));
        assert.equal(drawn.at(-1), first);
        assert.equal(images.length, 4, 'Switching back reuses the loaded panorama');
    });

    it('defers a stale fallback and loads the next level panorama on a win', async () => {
        const { context, $, images, levels } = startFight(2, { input: 'demo' });
        const pending = context.gameLoadBackdrop();
        const prior = images.find(image => image.src.endsWith('/' + levels[1].theme + '.avif'));
        assert.ok(prior);
        context.gameDefeatBoss();
        $('.js-game-start').dispatchEvent(new Event('click'));
        assert.equal(images.at(-1).src, '/assets/images/game/' + levels[2].theme + '.avif');
        prior.dispatchEvent(new Event('error'));
        assert.equal(await pending, null);
        assert.ok(prior.src.endsWith('.avif'));
    });

    it('starts and keeps running when zoom leaves little room for the progress bar', () => {
        const { bounds, context, game, advance, delay } = loadGame();
        bounds.width = 140;
        context.gameStart();
        advance(delay);
        assert.equal(game.phase, 'running');
        for (const width of [800, 120, 240]) {
            bounds.width = width;
            context.window.dispatchEvent(new Event('resize'));
            const before = game.distance;
            advance(50);
            assert.ok(game.distance > before);
        }
    });

    it('cancels the countdown on departure, including when both image formats failed', async () => {
        const { context, images, advance, frames, timers, events, delay } = loadGame();
        const pending = context.gameLoadBackdrop();
        images.at(-1).dispatchEvent(new Event('error'));
        images.at(-1).dispatchEvent(new Event('error'));
        assert.equal(await pending, null);
        context.gameStart();
        vm.runInContext("route = 'home'", context);
        context.reportGameAbandon('navigation');
        context.reportGameAbandon('navigation');
        advance(delay);
        assert.equal(timers.size + frames.size, 0);
        assert.deepEqual(events.map(entry => entry.event), ['game_start', 'game_abandon']);
        assert.equal(events.at(-1).reason, 'navigation');
    });

    it('ends the run after the last life and preserves the best score across retries', () => {
        // Nothing lands in this run, so every high obstacle hits.
        const { canvas, context, advance, delay, game, $, events, frames, images } = loadGame();
        const start = $('.js-game-start');
        const screen = $('.game-screen');
        start.dispatchEvent(new Event('click'));
        assert.equal(screen.dataset.phase, 'ready');
        assert.ok(start.hidden);
        assert.equal(context.document.activeElement, canvas);
        advance(delay - 1);
        assert.equal(game.distance, 0);
        advance(1);
        assert.equal(screen.dataset.phase, 'running');
        Object.assign(images[0], { complete: true, naturalWidth: 128 });
        for (let step = 0; step < 800 && frames.size; step++) advance(50);
        assert.equal(screen.dataset.phase, 'done');
        assert.equal(frames.size, 0);
        assert.equal(start.hidden, false);
        assert.ok(game.orbs > 0);
        const total = game.score;
        assert.equal(Number($('.js-game-score').textContent), total);
        assert.deepEqual(events.at(-1), {
            event: 'game_over', input_mode: 'demo', score: total, orbs: game.orbs,
            distance: Math.floor(game.distance),
        });
        canvas.dispatchEvent(new Event('pointerdown'));
        assert.equal(game.manualFlight, false);
        start.dispatchEvent(new Event('click'));
        assert.equal(Number($('.js-game-best').textContent), total);
        assert.equal(game.score, 0);
        assert.equal(game.orbs, 0);
        assert.equal(game.player.grounded, true);
        assert.deepEqual(events.map(entry => entry.event), ['game_start', 'game_over', 'game_start']);
    });

    it('keeps one animation and one countdown when restarting', () => {
        const { context, game, frames, timers, advance, delay, events } = loadGame();
        const play = () => {
            advance(delay);
            for (let step = 0; step < 85; step++) advance(50);
        };
        context.gameStart();
        play();
        const { orbs } = game;
        assert.ok(orbs > 0);
        context.gameStart();
        assert.equal(events.at(-2).reason, 'restart');
        assert.equal(frames.size, 1);
        assert.equal(timers.size, 1);
        assert.equal(game.entities.length, 0);
        play();
        assert.equal(game.orbs, orbs);
        assert.equal(frames.size, 1);
    });

    // Keep the last action between prompts, when the player has no new instruction.
    function followCue($, flying) {
        const cue = $('.js-game-cue');
        return cue.hidden || !cue.dataset.action ? flying : cue.dataset.action === 'fly';
    }

    // Plays the level through telemetry, like a person whose movements the sensor reports late.
    function playLevel(loaded, {
        takeoff = 0.9, release = 1.5, until = () => false, fly, obeyCues = false, offset = 0, maxSteps = 3000,
    } = {}) {
        const { context, conn, game, advance, $ } = loaded;
        const stepsPerReading = Math.max(1, Math.round(context.evaluationIntervalMs() / 50));
        const hazards = () => [
            ...game.entities.filter(entity => entity.kind !== 'orb' && !entity.resolved),
            ...(game.boss?.charge ? [game.boss.charge] : []),
        ].sort((left, right) => left.at - right.at);
        let wanted = false, since = 0, elapsed = 0;
        for (let step = 0; step < maxSteps && game.phase !== 'done' && !until(); step++) {
            let want;
            if (obeyCues && !fly) {
                want = followCue($, wanted);
            } else {
                const [next] = hazards();
                const low = next && (next.lane ? next.lane === 'low' : next.obstacleKind !== 'aerial_spikes');
                const lane = next && (low ? 'low' : 'high');
                want = fly ? fly(lane) : next ? low : wanted;
            }
            if (want !== wanted) [wanted, since] = [want, elapsed];
            if (elapsed - since >= (wanted ? takeoff : release)) conn.movement = wanted ? 1 : 0;
            if (step % stepsPerReading === offset) context.gameOnTelemetry();
            advance(50);
            elapsed += 0.05;
        }
    }

    function startLevel(options) {
        const loaded = loadGame(options);
        if (options?.width) loaded.bounds.width = options.width;
        if (options?.height) loaded.bounds.height = options.height;
        const { context, conn, $, advance, delay } = loaded;
        conn.mode = options?.input ?? 'direct';
        conn.movement = 0;
        context.gameStart();
        advance(delay);
        return loaded;
    }

    // Starts the fight of a level directly.
    function startFight(level, options) {
        const loaded = startLevel({ level, ...options });
        loaded.context.gameStartBoss();
        return loaded;
    }
    const slow = { release: 1.9, obeyCues: true };

    it('keeps the flight trail behind the Spectre and clear of the space underneath', () => {
        const { context, canvas, game, advance } = startLevel({ input: 'demo' });
        context.gameSetFlight(true);
        for (let frame = 0; frame < 20; frame++) advance(50);
        const { x, y, size } = game.player;
        const ctx = canvas.getContext('2d');
        const marks = [];
        ctx.fillRect = (...rect) => marks.push(rect);
        context.gameDrawPlayer(ctx);
        assert.ok(!game.player.grounded && marks.some(([left]) => left < x));
        const center = x + size / 2;
        for (const [left, top, width, height] of marks) {
            if (left > center || left + width < center || top >= context.gameGroundY()) continue;
            assert.ok(top + height <= y + size, 'A flight effect sticks out below the sprite');
        }
    });

    it('stops the panorama and platform at the boss while attacks continue, including on retry', () => {
        const loaded = startLevel({ level: 2, width: 375, height: 812 });
        const { context, images, canvas, game, advance, delay } = loaded;
        const image = images.find(item => item.src.endsWith('/' + context.gameLevel().theme + '.avif'));
        Object.assign(image, { complete: true, naturalWidth: 1400, naturalHeight: 500 });
        image.dispatchEvent(new Event('load'));
        const background = () => {
            const rects = [];
            context.gameDrawBackground({
                ...canvas.getContext('2d'),
                drawImage: (_, ...args) => rects.push(args),
                fillRect: (...args) => rects.push(args),
            });
            return rects;
        };
        const start = background();
        playLevel(loaded, { ...slow, until: () => game.stage === 'boss' });
        const arena = background();
        const { distance } = game;
        assert.notDeepEqual(start[0], arena[0]);
        assert.ok(distance > 0);
        playLevel(loaded, { ...slow, until: () => game.strikes.length });
        assert.ok(game.strikes.length);
        assert.deepEqual(background(), arena);
        assert.equal(game.distance, distance);
        playLevel(loaded, { takeoff: 0, release: 0, fly: () => false });
        assert.equal(game.won, false);
        context.gameStart();
        assert.deepEqual(background(), arena);
        advance(delay);
        assert.equal(game.stage, 'boss');
        assert.deepEqual(background(), arena);
    });

    // The extended WebP header stores each dimension minus one in three little-endian bytes.
    function loadSheet({ images }, name) {
        const sheet = images.find(image => image.src.endsWith('/arcade-' + name + '.webp'));
        assert.ok(sheet, name);
        const bytes = readFileSync(new URL('../../docs/web' + sheet.src, import.meta.url));
        assert.equal(bytes.toString('ascii', 12, 16), 'VP8X');
        Object.assign(sheet, {
            complete: true, naturalWidth: 1 + bytes.readUIntLE(24, 3), naturalHeight: 1 + bytes.readUIntLE(27, 3)
        });
        sheet.dispatchEvent(new Event('load'));
        return sheet;
    }

    it('ships a panorama, fallback, and soundtrack for every playable theme', () => {
        const { levels, context, $ } = loadGame();
        const themes = new Set();
        for (const [index, { theme }] of levels.entries()) {
            context.gameSelectLevel(index + 1);
            assert.equal($('.game-screen').dataset.theme, theme);
            themes.add(theme);
            for (const path of ['images/game/' + theme + '.avif', 'images/game/' + theme + '.webp', 'audio/game/' + theme + '.mp3']) {
                assert.ok(statSync(new URL('../../docs/web/assets/' + path, import.meta.url)).size > 0, path);
            }
        }
        assert.equal(themes.size, levels.length);
    });

    it('renders distinct boss tiles and plays through every course with the arcade sprites loaded', () => {
        const { levels } = loadGame();
        const bossTiles = new Set();
        for (let level = 1; level <= levels.length; level++) {
            const loaded = startLevel({ level });
            const { game, canvas } = loaded;
            const items = loadSheet(loaded, 'items');
            const bosses = loadSheet(loaded, 'bosses');
            const tiles = new Set();
            let sawItems = false;
            canvas.getContext('2d').drawImage = (image, sx, sy, sw, sh, x, y, w, h) => {
                assert.ok(sx >= 0 && sy >= 0 && sw > 0 && sh > 0);
                assert.ok(sx + sw <= image.naturalWidth && sy + sh <= image.naturalHeight);
                assert.ok(Number.isFinite(x + y + w + h) && w > 0 && h > 0);
                if (image === items) sawItems = true;
                if (image === bosses) tiles.add([sx, sy, sw, sh].join(','));
            };
            playLevel(loaded, slow);
            assert.ok(game.won && !game.hits);
            assert.ok(sawItems);
            assert.equal(tiles.size, 1, 'A boss keeps its identity across phases');
            bossTiles.add([...tiles][0]);
        }
        assert.equal(bossTiles.size, new Set(levels.map(level => level.boss)).size);
    });

    it('retries failed sheets on the next run without reloading successful sprites', () => {
        const loaded = startLevel({ level: 2 });
        const { context, images } = loaded;
        const bosses = loadSheet(loaded, 'bosses');
        const items = images.find(image => image.src.endsWith('/arcade-items.webp'));
        Object.assign(items, { complete: true, naturalWidth: 0 });
        items.dispatchEvent(new Event('error'));
        context.gameStart();
        assert.equal(images.filter(image => image.src === items.src).length, 2);
        assert.equal(images.filter(image => image.src === bosses.src).length, 1);
    });

    it('keeps sprite edges on the scheduled hazards and the searchlight on the drone', () => {
        for (const width of [240, 800, 1920]) {
            const loaded = startLevel({ level: 4, width });
            const { context, canvas, crops, game, levels } = loaded;
            loadSheet(loaded, 'items');
            const ctx = canvas.getContext('2d');
            const kinds = new Set(levels.flatMap(level => level.obstacles.map(([, kind]) => kind)));
            const tiles = new Set();
            for (const kind of kinds) {
                context.gameAddObstacle(kind);
                const obstacle = game.entities.at(-1);
                context.gameDrawObstacle(ctx, obstacle);
                const crop = crops.pop();
                assert.deepEqual(crop.slice(4), [obstacle.x, obstacle.y, obstacle.w, obstacle.h]);
                tiles.add(crop.slice(0, 4).join(','));
            }
            assert.equal(tiles.size, kinds.size);
            for (const lane of ['low', 'high']) {
                context.gameAddLasting('zone', { lane, at: 2, hold: 2 });
                const zone = game.entities.at(-1);
                zone.x = width * 0.1;
                crops.length = 0;
                context.gameDrawZone(ctx, zone);
                assert.ok(crops.length);
                assert.equal(crops[0][4], zone.x);
                assert.ok(Math.abs(crops.at(-1)[4] + crops.at(-1)[6] - zone.x - zone.w) < 0.01);
                for (const [, , , , , y, , h] of crops) assert.ok(y >= zone.y && y + h <= zone.y + zone.h + 0.01);
            }
            const watch = { at: 3, warnAt: 1, hold: 2 };
            game.levelTime = 3.5;
            const eye = context.gameDroneView(watch);
            context.gameDrawWatch(ctx, watch);
            const [, , , , x, y, w, h] = crops.at(-1);
            assert.ok(eye.x > x && eye.x < x + w && eye.y > y && eye.y < y + h);
            assert.ok(y > context.gameOrbY('high') && y + h < context.gameOrbY('low'));
        }
    });

    it('keeps obstacle and drone details inside their sprite bounds', () => {
        const loaded = startLevel({ level: 4 });
        const { context, canvas, crops, game, levels } = loaded;
        loadSheet(loaded, 'items');
        const ctx = canvas.getContext('2d');
        const points = [];
        ctx.moveTo = ctx.lineTo = (x, y) => points.push([x, y]);
        ctx.fillRect = (x, y, w, h) => points.push([x, y], [x + w, y + h]);
        const checkBounds = () => {
            const [, , , , left, top, width, height] = crops.pop();
            for (const [x, y] of points) {
                assert.ok(x >= left && x <= left + width && y >= top && y <= top + height,
                    `Detail at (${x}, ${y}) lies outside the sprite`);
            }
            points.length = 0;
        };
        for (const kind of new Set(levels.flatMap(level => level.obstacles.map(([, kind]) => kind)))) {
            context.gameAddObstacle(kind);
            context.gameDrawObstacle(ctx, game.entities.at(-1));
            checkBounds();
        }
        // The lens lights up during the warning, before the searchlight sweeps the lane.
        game.levelTime = 2;
        context.gameDrawWatch(ctx, { warnAt: 1, at: 3, hold: 2 });
        checkBounds();
    });

    it('keeps a wave on schedule when the boss sprite finishes loading mid-flight', () => {
        const loaded = startFight(1);
        const { context, game } = loaded;
        const wave = { kind: 'wave', lane: 'high', at: game.levelTime + 1, ...context.gameWaveBox('high') };
        context.gameMoveLevelEntity(wave);
        const before = context.gameCrossing(wave, context.gamePlayerHitbox());
        loadSheet(loaded, 'bosses');
        context.gameMoveLevelEntity(wave);
        assert.deepEqual(context.gameCrossing(wave, context.gamePlayerHitbox()), before);
    });

    for (const [width, height, level] of [
        [240, 250], [295, 250], [800, 320], [375, 812], [1920, 1080], [3440, 1080]
    ].flatMap(size => [1, 2, 3, 4].map(number => [...size, number]))) {
        it(`leaves enough time to clear level ${level} with a slow sensor at ${width} by ${height}`, () => {
            const saved = new Map();
            const loaded = loadGame({ level, saved });
            Object.assign(loaded.bounds, { width, height });
            loaded.context.gameResizeCanvas();
            loaded.conn.mode = 'direct';
            loaded.conn.movement = 0;
            loaded.context.gameStart();
            loaded.advance(loaded.delay);
            // The slowest measured release, 1.6 s, plus a person's reaction time.
            playLevel(loaded, { release: 1.9, obeyCues: true });
            const { game, $, events } = loaded;
            assert.equal(game.phase, 'done');
            assert.equal(game.hits, 0);
            assert.ok(game.won);
            assert.ok(game.stars >= 2);
            assert.ok(game.levelTime >= 60 && game.levelTime <= 105, `${game.levelTime} s`);
            assert.equal($('.game-screen').dataset.result, 'won');
            assert.deepEqual(events.map(entry => entry.event), ['game_start', 'game_over']);

            const again = loadGame({ level, saved });
            again.conn.mode = 'direct';
            again.context.gameOnTelemetry();
            assert.equal(Number(again.$('.js-game-best').textContent), game.score);
            again.conn.mode = 'demo';
            again.context.gameOnTelemetry();
            assert.equal(Number(again.$('.js-game-best').textContent), 0);
        });
    }

    it('leaves the same time wherever the sensor readings fall', () => {
        for (const level of [1, 2, 3, 4]) {
            for (let offset = 1; offset < 5; offset++) {
                const loaded = startLevel({ width: 240, height: 250, level });
                playLevel(loaded, { release: 1.9, obeyCues: true, offset });
                assert.equal(loaded.game.hits, 0);
                assert.ok(loaded.game.won);
            }
        }
    });

    for (const interval of [1000, 2000]) {
        it(`allows a full sensor reading after reacting to each cue at ${interval} ms intervals`, () => {
            const { levels } = loadGame();
            for (const index of levels.keys()) {
                const loaded = startLevel({ level: index + 1 });
                loaded.conn.evaluationIntervalMs = interval;
                playLevel(loaded, { ...slow, maxSteps: 6000 });
                assert.equal(loaded.game.hits, 0, levels[index].name);
                assert.ok(loaded.game.won, levels[index].name);
            }
        });
    }

    it('lets a Demo player act immediately on course prompts without entering a previous hazard', () => {
        const { levels } = loadGame();
        for (const index of levels.keys()) {
            const { game, $, context, advance } = startLevel({ level: index + 1, input: 'demo' });
            const frames = Math.ceil(levels[index].bossAt * 100) + 1;
            for (let frame = 0; frame < frames && game.stage === 'course' && game.phase === 'running'; frame++) {
                const fly = followCue($, game.manualFlight);
                if (fly !== game.manualFlight) context.gameDemoFlight(fly);
                advance(10);
            }
            assert.equal(game.stage, 'boss');
            assert.equal(game.hits, 0, levels[index].name);
        }
    });

    it('protects the player for two seconds after a hit, and no longer', () => {
        const loaded = startLevel();
        const { context, game } = loaded;
        const still = { fly: () => false };
        playLevel(loaded, { ...still, until: () => game.hits === 1 });
        const hitAt = game.levelTime;
        Object.assign(game, { timeline: [], entities: [] });
        for (const delay of [1.5, 2.6]) {
            context.gameAddObstacle('spikes');
            game.entities.at(-1).at = hitAt + delay;
        }
        playLevel(loaded, { ...still, until: () => game.levelTime > hitAt + 2 });
        assert.equal(game.hits, 1);
        playLevel(loaded, { ...still, until: () => game.levelTime > hitAt + 3 });
        assert.equal(game.hits, 2);
    });

    it('takes one life per hit, breaks the chain, and ends the level after the last life', () => {
        const loaded = startLevel();
        const { game, $ } = loaded;
        assert.ok($('.js-game-threshold').disabled);
        const crash = { takeoff: 0, release: 0, fly: lane => lane === 'high' };
        const lives = game.lives;
        playLevel(loaded, { ...crash, until: () => game.hits === 1 });
        assert.equal(game.lives, lives - 1);
        assert.equal(game.chain, 0);
        playLevel(loaded, { ...crash, until: () => game.hits === 2 });
        playLevel(loaded, crash);
        assert.equal(game.lives, 0);
        assert.equal(game.won, false);
        assert.equal(game.checkpoint, null);
        assert.equal(game.stars, 0);
        $('.js-game-secondary').dispatchEvent(new Event('click'));
        assert.equal(game.phase, 'idle');
        assert.equal($('.js-game-threshold').disabled, false);
        assert.equal(game.lives, lives);
    });

    it('raises the multiplier with consecutive orbs and drops it when one is missed', () => {
        const loaded = startLevel();
        const { game, orbPoints } = loaded;
        const perfect = { takeoff: 0, release: 0 };
        playLevel(loaded, { ...perfect, until: () => game.chain === 5 });
        assert.equal(game.score, 5 * orbPoints);
        playLevel(loaded, { ...perfect, until: () => game.chain === 6 });
        assert.equal(game.score, 7 * orbPoints);
        playLevel(loaded, { ...perfect, until: () => game.chain === 0 });
        assert.equal(game.hits, 0);
        assert.ok(game.orbsSeen > game.orbs);
    });

    it('awards the third star for collecting most orbs and caps the multiplier at four', () => {
        const loaded = startLevel();
        const { game, $ } = loaded;
        // With no obstacle in sight, fly for the optional orbs.
        let peak = 0;
        playLevel(loaded, {
            takeoff: 0, release: 0, fly: lane => lane !== 'high',
            until: () => {
                peak = Math.max(peak, Number($('.js-game-chain').textContent.slice(1)));
                return false;
            },
        });
        assert.equal(peak, 4);
        assert.equal(game.stars, 3);
        assert.equal(game.lives, 3);
    });

    it('lets the player beat the Router in its opening volley', () => {
        const loaded = startFight(1);
        const { game } = loaded;
        const { nextRoundAt } = game.boss;
        playLevel(loaded, slow);
        assert.ok(game.won);
        assert.ok(game.levelTime < nextRoundAt);
    });

    it('offers the Router bonus orbs only when another round is needed', () => {
        for (const width of [120, 240, 800]) {
            for (const missLast of [false, true]) {
                const loaded = startFight(1, { width, height: 250 });
                const { game } = loaded;
                playLevel(loaded, {
                    takeoff: 0, release: 0,
                    // Fly for the bonus after catching the last wave, or early enough to miss it.
                    fly: lane => lane === 'low' || (game.boss.health === 1 && (missLast || game.strikes.length > 0)),
                });
                assert.ok(game.won);
                assert.equal(game.hits, missLast ? 1 : 0);
                assert.equal(game.orbs, missLast ? 3 : 0);
            }
        }
    });

    it('damages the Router only for waves that never touched the player', () => {
        for (const width of [800, 3440]) {
            const loaded = startLevel({ width });
            const { game, boss, bounds, context } = loaded;
            playLevel(loaded, { until: () => game.stage === 'boss' });
            const wave = () => game.entities.find(entity => entity.kind === 'wave');
            playLevel(loaded, { until: () => game.boss.health < boss.health });
            assert.equal(game.boss.health, boss.health - 1);
            const { score } = game;
            // The wave is still on screen. Leaving fullscreen must not bring it back.
            Object.assign(bounds, { width: 480, height: 250 });
            context.gameResizeCanvas();
            loaded.advance(50);
            assert.equal(game.hits, 0);
            Object.assign(bounds, { width, height: 320 });
            context.gameResizeCanvas();
            const stayHigh = { takeoff: 0, release: 0, fly: () => true };
            playLevel(loaded, { ...stayHigh, until: () => game.hits === 1 });
            const hitAt = game.levelTime;
            playLevel(loaded, { ...stayHigh, until: () => !wave() || wave().resolved });
            assert.equal(game.boss.health, boss.health - 1);
            assert.equal(game.score, score);
            assert.ok(Math.abs(game.safeTime - (2 - (game.levelTime - hitAt))) < 0.06);
        }
    });

    it('throws a dodged attack back, and the boss loses health when it lands', () => {
        for (const [level, kind] of [[1, 'wave'], [3, 'beam']]) {
            const loaded = startFight(level);
            const { game } = loaded;
            const { health } = game.boss;
            let attack;
            const watch = () => {
                attack ??= game.entities.find(entity => entity.kind === kind);
                return Boolean(attack?.resolved);
            };
            playLevel(loaded, { ...slow, until: watch });
            assert.equal(attack.touched, undefined);
            assert.equal(game.boss.health, health);
            const dodgedAt = game.levelTime;
            playLevel(loaded, { ...slow, until: () => game.boss.health < health });
            assert.equal(game.boss.health, health - 1);
            const flight = game.levelTime - dodgedAt;
            assert.ok(flight > 0.7 && flight < 0.95, `${flight} s`);
            // The bar shows the blow before it settles.
            assert.ok(game.boss.shownHealth > game.boss.health);
            playLevel(loaded, { ...slow, until: () => game.levelTime > dodgedAt + 1.6 });
            assert.equal(game.boss.shownHealth, game.boss.health);
        }
    });

    it('throws floor waves back in every fight, and they only heat the Microwave', () => {
        for (const level of [2, 3]) {
            const loaded = startFight(level);
            const { game } = loaded;
            const quick = { takeoff: 0, release: 0, fly: lane => lane === 'low' };
            playLevel(loaded, { ...quick, until: () => game.strikes.length });
            const { health, energy } = game.boss;
            playLevel(loaded, { ...quick, fly: () => false, until: () => !game.strikes.length });
            assert.equal(health - game.boss.health, level === 2 ? 1 : 0);
            if (level === 3) assert.ok(game.boss.energy >= energy + 1);
        }
    });

    it('keeps the red light above a Spectre that has landed and over one that flies', () => {
        for (const [width, height] of [[240, 250], [295, 250], [800, 320], [375, 812], [1920, 1080], [3440, 1080]]) {
            const { context, game } = startLevel({ level: 2, width, height });
            const { size } = game.player;
            const floor = context.gameLightFloor();
            assert.ok(floor < context.gameGroundY() - size);
            assert.ok(floor > context.gameFlightY() + size * 0.5, `${width} by ${height}`);
        }
    });

    it('shows a lost life on the page and lets the Spectre fall after the last one', () => {
        const loaded = startLevel();
        const { game, $, advance, frames } = loaded;
        const { dataset } = $('.game-screen');
        const fly = { takeoff: 0, release: 0, fly: () => true };
        playLevel(loaded, { ...fly, until: () => game.hits === 1 });
        assert.equal(dataset.hurt, 'true');
        assert.match($('.js-game-announcer').textContent, /2/);
        const hitAt = game.levelTime;
        playLevel(loaded, { ...fly, until: () => game.levelTime > hitAt + 1.5 });
        assert.equal(dataset.hurt, 'false');
        playLevel(loaded, fly);
        const { y } = game.player;
        assert.equal(frames.size, 1);
        for (let step = 0; step < 50; step++) advance(50);
        assert.equal(frames.size, 0);
        assert.ok(game.player.y > y + game.player.size);
    });

    it('hits a still player with fast waves wherever the frames fall', () => {
        for (let offset = 0; offset < 0.05; offset += 0.01) {
            const loaded = startLevel({ width: 3440 });
            const { game, boss } = loaded;
            playLevel(loaded, { until: () => game.stage === 'boss' });
            game.levelTime += offset;
            playLevel(loaded, { fly: () => false, until: () => game.hits === 1 || game.boss.health < boss.health });
            assert.equal(game.hits, 1);
            assert.equal(game.boss.health, boss.health);
        }
    });

    it('does not add hits from slow frames when the player lands behind a fast wave', () => {
        const land = (frame, lead) => {
            const { context, game, boss, advance, ...loaded } = startLevel({ width: 3440, height: 1080 });
            playLevel({ context, game, advance, ...loaded }, { until: () => game.stage === 'boss' });
            const [{ at }] = game.boss.waves;
            Object.assign(game, { levelTime: at - 1.8, entities: [], timeline: [], lastTelemetryAt: Infinity });
            context.gameSetFlight(true);
            while (!game.hits && game.boss.health === boss.health) {
                if (game.levelTime >= at - lead) context.gameSetFlight(false);
                advance(frame);
            }
            return game.hits;
        };
        const hits = [];
        for (let lead = 0.4; lead < 0.56; lead += 0.01) {
            hits.push(land(10, lead));
            assert.ok(land(50, lead) <= hits.at(-1), `${lead} s`);
        }
        assert.deepEqual([hits[0], hits.at(-1)], [0, 1]);
    });

    it('launches each wave from the Router and settles it in its lane before it arrives', () => {
        for (const [width, height] of [[240, 250], [800, 320], [1920, 1080]]) {
            const loaded = startLevel({ width, height });
            const { context, game } = loaded;
            const lanes = new Set();
            const launched = new Set();
            playLevel(loaded, {
                until: () => {
                    const router = context.gameBossBox();
                    for (const wave of game.entities.filter(entity => entity.kind === 'wave')) {
                        const view = context.gameWaveView(wave);
                        if (!launched.has(wave)) {
                            launched.add(wave);
                            lanes.add(wave.lane);
                            assert.ok(view.x > router.x - game.player.size && view.x < router.x + router.w);
                            assert.ok(view.y > router.y - game.player.size && view.y < router.y + router.h);
                        }
                        if (wave.at - game.levelTime < 0.4) {
                            assert.ok(Math.abs(view.y - (wave.y + wave.h / 2)) < 0.01);
                            assert.equal(view.scale, 1);
                        }
                    }
                    return false;
                },
            });
            assert.equal(lanes.size, 2);
        }
    });

    it('sends Glitch waves from the visible port toward the player on narrow screens', () => {
        for (const [width, height] of [[140, 320], [240, 250], [375, 812]]) {
            const loaded = startFight(4, { width, height });
            loadSheet(loaded, 'bosses');
            const { context, game } = loaded;
            const travel = vm.runInContext('GAME_BOSS.travelSeconds', context);
            for (const lane of ['low', 'high']) {
                const wave = { kind: 'wave', lane, at: game.levelTime + travel, ...context.gameWaveBox(lane) };
                const port = context.gameBossPort(context.gameBossBox(), lane);
                let previous = port.x;
                for (let frame = 0; frame <= 32; frame++) {
                    game.levelTime = wave.at - travel * (1 - frame / 32);
                    context.gameMoveLevelEntity(wave);
                    const { x } = context.gameWaveView(wave);
                    if (!frame) assert.ok(Math.abs(x - port.x) < 0.001);
                    assert.ok(x <= previous + 0.001);
                    previous = x;
                }
                assert.ok(Math.abs(previous - context.gameAnchorX()) < 0.001);
            }
        }
    });

    it('names the action for the wave that arrives first', () => {
        const loaded = startLevel();
        const { game } = loaded;
        const actions = new Set();
        playLevel(loaded, {
            until: () => {
                const waves = game.entities.filter(entity => entity.kind === 'wave' && !entity.resolved);
                const [next] = [...waves, ...(game.boss?.charge ? [game.boss.charge] : [])]
                    .sort((left, right) => left.at - right.at);
                if (next && game.phase === 'running') {
                    const action = loaded.$('.js-game-cue').dataset.action;
                    assert.equal(action, next.lane === 'low' ? 'fly' : 'land');
                    actions.add(action);
                    assert.equal(loaded.$('.js-game-announcer').textContent, game.cue);
                }
                return false;
            },
        });
        assert.equal(actions.size, 2);
    });

    for (const level of [1, 2, 3, 4]) {
        it(`beats only the player who follows the rules of boss ${level}`, () => {
            for (const flying of [false, true]) {
                const { game, ...loaded } = startFight(level);
                playLevel({ game, ...loaded }, { takeoff: 0, release: 0, fly: () => flying });
                assert.equal(game.phase, 'done');
                assert.equal(game.won, false);
            }
            const fair = startFight(level);
            playLevel(fair, slow);
            assert.ok(fair.game.won);
            assert.equal(fair.game.hits, 0);
        });
    }

    it('lets a patrol light catch movement, but not one wrong reading or a resting player', () => {
        for (const [seconds, hits] of [[0, 0], [0.25, 0], [0.5, 1], [5, 1]]) {
            const { context, game, advance } = startLevel({ input: 'demo', level: 2 });
            Object.assign(game, { timeline: [], entities: [] });
            context.gameAddLasting('watch', { at: game.levelTime + 1, hold: 4 });
            const [watch] = game.entities;
            while (!watch.resolved) {
                const open = game.levelTime - watch.at;
                context.gameSetFlight(open >= 0 && open < seconds);
                advance(10);
            }
            assert.equal(game.hits, hits, `${seconds} s`);
        }
    });

    it('detects repeated movement without landing during a patrol, even with alternating readings', () => {
        const { context, conn, game, levels, advance } = startLevel({ level: 2 });
        const [[at, hold]] = levels[game.level - 1].watches;
        for (let reading = 0; reading * 0.25 < at + hold; reading++) {
            conn.movement = reading * 0.25 < at || reading % 2 === 0 ? 1 : 0;
            context.gameOnTelemetry();
            for (let frame = 0; frame < 5; frame++) advance(50);
        }
        assert.equal(game.hits, 1);
    });

    it('takes one life for a long zone and forgives a short drop in the readings', () => {
        const cross = (lane, flying) => {
            const { context, game, advance } = startLevel({ input: 'demo', level: 3 });
            Object.assign(game, { timeline: [], entities: [] });
            context.gameAddLasting('zone', { at: game.levelTime + 1, hold: 4, lane });
            const [zone] = game.entities;
            while (!zone.resolved) {
                context.gameSetFlight(flying(game.levelTime - zone.at));
                advance(10);
            }
            return game.hits;
        };
        assert.equal(cross('low', () => true), 0);
        assert.equal(cross('low', since => since < 2 || since > 2.25), 0);
        assert.equal(cross('low', () => false), 1);
        assert.equal(cross('high', () => false), 0);
        assert.equal(cross('high', () => true), 1);
    });

    it('never asks for flight during a watch or before the player can take off again', () => {
        const { levels } = loadGame();
        for (const { watches, zones, obstacles, bossAt } of levels) {
            const low = [
                ...obstacles.filter(([, kind]) => kind !== 'aerial_spikes').map(([at]) => [at - 0.3, at + 0.3]),
                ...zones.filter(([, lane]) => lane === 'low').map(([at, , hold]) => [at, at + hold]),
            ];
            const still = [
                ...obstacles.filter(([, kind]) => kind === 'aerial_spikes').map(([at]) => [at - 0.3, at + 0.3]),
                ...zones.filter(([, lane]) => lane === 'high').map(([at, , hold]) => [at, at + hold]),
                ...watches.map(([at, hold]) => [at, at + hold]),
            ];
            for (const [start, end] of still) {
                for (const [from, to] of low) {
                    assert.ok(to <= start - 2.4 || from >= end + 1.5, `${start} s, ${from} s`);
                }
            }
            assert.ok(Math.max(...[...low, ...still].map(([, end]) => end)) < bossAt);
        }
    });

    it('keeps the phase badge out of flight and restores it for pauses and results', () => {
        const { context, $ } = startFight(2);
        const badge = $('.js-game-badge');
        for (const active of [true, false]) {
            context.gameSetFlight(active);
            assert.equal(badge.hidden, true);
        }
        context.gamePause();
        assert.equal(badge.hidden, false);
        context.gameResume();
        assert.equal(badge.hidden, true);
        context.gameDefeatBoss();
        assert.equal(badge.hidden, false);
    });

    it('centers health above each boss as it enters and hovers', () => {
        const { levels } = loadGame();
        for (const [index] of levels.entries()) {
            const loaded = startFight(index + 1);
            const { context, game, canvas } = loaded;
            const ctx = canvas.getContext('2d');
            loadSheet(loaded, 'bosses');
            const positions = [];
            ctx.fillText = (text, x, y) => {
                if (/\d+\/\d+/.test(text)) positions.push({ x, y });
            };
            for (const entered of [0.8, 1, 1]) {
                game.boss.entered = entered;
                game.elapsed += 0.6;
                context.gameDraw();
                const box = context.gameBossBox();
                const label = positions.at(-1);
                assert.ok(label && label.y < box.y && label.y > box.y - 36);
                if (entered === 1) assert.ok(Math.abs(label.x - (box.x + box.w / 2)) <= 1);
            }
            assert.ok(positions[0].x > positions[1].x);
        }
    });

    for (const [index, hits] of [4, 6, 8, 12].entries()) {
        it(`counts down from ${hits} to zero on impact in level ${index + 1}`, () => {
            const loaded = startFight(index + 1);
            const { context, canvas, game } = loaded;
            loadSheet(loaded, 'bosses');
            const { phases } = context.gameBoss();
            const readings = [];
            const ctx = canvas.getContext('2d');
            ctx.fillText = text => {
                const match = String(text).match(/(\d+)\/(\d+)/);
                if (!match) return;
                const future = phases.slice(game.boss.index + 1).reduce((sum, phase) => sum + phase.health, 0);
                const remaining = game.boss.health + future;
                assert.equal(Number(match[2]), hits);
                assert.equal(Number(match[1]), remaining);
                if (readings.at(-1) !== remaining) readings.push(remaining);
            };
            context.gameDraw();
            playLevel(loaded, slow);
            assert.ok(game.won);
            assert.deepEqual(readings, Array.from({ length: hits + 1 }, (_, i) => hits - i));
            assert.equal(game.boss.shownHealth, 0);
        });
    }

    it('hurts the Guardian only with its own waves', () => {
        const loaded = startFight(2);
        const { game, bosses } = loaded;
        const [{ health }] = bosses.guardian.phases;
        const quick = { takeoff: 0, release: 0 };
        // Movement alone does nothing.
        playLevel(loaded, { ...quick, fly: () => true, until: () => game.strikes.length });
        assert.equal(game.boss.health, health);
        let watched = false;
        playLevel(loaded, { ...slow, until: () => {
            const watch = game.entities.some(entity => entity.kind === 'watch' && game.levelTime > entity.at);
            watched ||= watch;
            return watched && !watch;
        } });
        // The light passes over a still Spectre, and nothing goes back to the boss.
        assert.equal(game.hits, 0);
        assert.equal(game.strikes.length, 0);
        assert.equal(game.boss.health, health - 2);
    });

    it('lets a drone fly away after its search', () => {
        const loaded = startLevel({ level: 2 });
        const { context, game } = loaded;
        context.gameAddLasting('watch', { at: game.levelTime + 1, hold: 1 });
        const [drone] = game.entities;
        const { x } = context.gameDroneView(drone);
        const { score } = game;
        const still = { takeoff: 0, release: 0, fly: () => false };
        playLevel(loaded, { ...still, until: () => game.levelTime > drone.at + 1.5 });
        assert.ok(context.gameDroneView(drone).x > x);
        assert.equal(game.strikes.length, 0);
        playLevel(loaded, { ...still, until: () => game.levelTime > drone.at + 2 });
        assert.equal(game.entities.includes(drone), false);
        assert.equal(game.score, score);
        assert.equal(game.hits, 0);
    });

    it('keeps the charge of the Microwave when the player rests, then clears its waves', () => {
        const loaded = startFight(3);
        const { game, context, advance } = loaded;
        const quick = { takeoff: 0, release: 0 };
        playLevel(loaded, { ...quick, fly: () => true, until: () => game.boss.energy > 1 });
        const { energy } = game.boss;
        playLevel(loaded, { ...quick, fly: lane => lane === 'low', until: () => game.boss.waves[0]?.at - game.levelTime > 4 });
        assert.ok(game.boss.energy >= energy);
        playLevel(loaded, { ...quick, fly: lane => lane === 'low', until: () => game.entities.some(entity => entity.kind === 'wave') });
        const [wave] = game.entities.filter(entity => entity.kind === 'wave');
        game.boss.energy = game.boss.current.seconds;
        context.gameSetFlight(true);
        loaded.conn.movement = 1;
        advance(10);
        assert.equal(game.entities.includes(wave), false);
        const [beam] = game.entities.filter(entity => entity.kind === 'beam');
        assert.equal(beam.lane, 'high');
        assert.ok(beam.at - game.levelTime > 2.5);
        const { hits } = game;
        playLevel(loaded, { ...quick, fly: () => false, until: () => beam.resolved });
        assert.equal(game.hits, hits);
    });

    for (const sprites of [false, true]) {
        it('draws every attack from the boss that makes it with ' + (sprites ? 'sprites' : 'fallback art'), () => {
            for (const level of [2, 3, 4]) {
                for (const [width, height] of [[240, 250], [800, 320], [1920, 1080]]) {
                    const loaded = startFight(level, { width, height });
                    if (sprites) loadSheet(loaded, 'bosses');
                    const { context, game } = loaded;
                    const kinds = new Set();
                    const inside = ({ x, y }) => {
                        const box = context.gameBossBox();
                        if (sprites) return x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h;
                        const { size } = game.player;
                        return x > box.x - size && x < box.x + box.w && y > box.y - size && y < box.y + box.h;
                    };
                    playLevel(loaded, { ...slow, until: () => {
                        for (const entity of game.entities) {
                            if (entity.kind === 'beam') {
                                const [[x, y]] = context.gameBeamPoints(entity);
                                assert.ok(inside({ x, y }));
                            } else if (entity.kind === 'watch') assert.ok(inside(context.gameEye()));
                            else if (entity.kind !== 'wave' || entity.drawn) continue;
                            else assert.ok(inside(context.gameWaveView(entity)));
                            entity.drawn = true;
                            kinds.add(entity.kind);
                        }
                        return false;
                    } });
                    assert.ok(kinds.has('wave') && kinds.size >= 2);
                }
            }
        });
    }

    it('drains the Glitch health bar from the right in one evenly spaced row', () => {
        const loaded = startFight(4);
        const { context, game, canvas } = loaded;
        const { health } = game.boss;
        playLevel(loaded, { ...slow, until: () =>
            game.boss.health < health && game.boss.shownHealth === game.boss.health });
        const ctx = canvas.getContext('2d');
        const rects = [];
        ctx.fillRect = (x, y, w) => rects.push({ x, y, w, color: ctx.fillStyle });
        context.gameDrawBossHealth(ctx, context.gameBossBox(), 1);
        const cells = rects.slice(1);
        assert.equal(cells.length, 12);
        const gap = cells[1].x - cells[0].x - cells[0].w;
        for (const [i, cell] of cells.entries()) {
            assert.equal(cell.y, cells[0].y);
            if (i) assert.equal(cell.x - cells[i - 1].x - cells[i - 1].w, gap);
            assert.equal(cell.color === cells[0].color, i < cells.length - 1);
        }
    });

    it('keeps the captive behind the Glitch through all three forms in order', () => {
        const loaded = startFight(4);
        const { game, canvas, context } = loaded;
        const pink = loadSheet(loaded, 'pink-spectre');
        const bosses = loadSheet(loaded, 'bosses');
        const drawn = [];
        const ctx = canvas.getContext('2d');
        const drawImage = ctx.drawImage;
        ctx.drawImage = (image, ...args) => {
            drawn.push(image);
            drawImage(image, ...args);
        };
        const forms = [];
        playLevel(loaded, { ...slow, until: () => {
            if (forms.at(-1) !== game.boss.phase.look && game.boss.entered === 1) {
                forms.push(game.boss.phase.look);
                drawn.length = 0;
                context.gameDraw();
                assert.ok(drawn.includes(pink) && drawn.indexOf(pink) < drawn.indexOf(bosses));
            }
            return false;
        } });
        assert.deepEqual(forms, ['router', 'guardian', 'microwave']);
    });

    it('saves a Glitch win immediately after a retry, then finishes the rescue without another result', () => {
        const saved = new Map();
        const loaded = startFight(4, { saved });
        const { game, $, advance, delay, events } = loaded;
        const { dataset } = $('.game-screen');
        playLevel(loaded, { fly: () => false });
        assert.equal(dataset.result, 'lost');
        assert.notEqual(dataset.scene, 'rescue');
        $('.js-game-start').dispatchEvent(new Event('click'));
        advance(delay);
        assert.equal(game.stage, 'boss');
        assert.notEqual(dataset.scene, 'rescue');
        playLevel(loaded, slow);
        assert.equal(game.phase, 'done');
        assert.equal(dataset.result, 'won');
        assert.equal(dataset.scene, 'rescue');
        const record = JSON.parse(saved.get('espectre.game.records.v1'))['level4.sensor'];
        assert.deepEqual(record, { score: game.score, stars: game.stars });
        assert.equal(events.at(-1).event, 'game_over');
        for (let frame = 0; frame < 100; frame++) advance(50);
        assert.equal(dataset.scene, '');
        assert.equal(game.phase, 'done');
        assert.equal($('.js-game-start').hidden, false);
        assert.deepEqual(events.map(entry => entry.event), ['game_start', 'game_over', 'game_start', 'game_over']);
    });

    it('moves on to the next level after a win, and stays on the last one', () => {
        const loaded = startFight(3);
        const { game, $ } = loaded;
        const next = $('.js-game-start');
        for (const level of [4, 4]) {
            playLevel(loaded, slow);
            assert.ok(game.won);
            const { dataset } = $('.game-screen');
            if (game.level === 4) {
                assert.equal(dataset.scene, 'rescue');
                const skip = $('.js-game-secondary');
                assert.equal(skip.hidden, false);
                skip.dispatchEvent(new Event('click'));
                assert.equal(game.phase, 'done');
                assert.equal(dataset.scene, '');
            } else assert.notEqual(dataset.scene, 'rescue');
            assert.equal(next.hidden, false);
            next.dispatchEvent(new Event('click'));
            loaded.advance(loaded.delay);
            assert.equal(game.level, level);
            assert.equal(game.stage, 'course');
            assert.equal($(`.js-game-level${level}`)['aria-pressed'], 'true');
            loaded.conn.movement = 0;
            loaded.context.gameStartBoss();
        }
    });

    it('keeps long hazards in place when the screen changes size', () => {
        const { context, game, bounds } = startLevel({ level: 3 });
        context.gameAddLasting('zone', { at: game.levelTime + 1, hold: 2, lane: 'low' });
        context.gameAddLasting('watch', { at: game.levelTime + 1, hold: 2 });
        const zone = game.entities.at(-2);
        const seconds = () => zone.w / context.gameLevelSpeed();
        const before = seconds();
        Object.assign(bounds, { width: 400, height: 600 });
        context.gameResizeCanvas();
        assert.ok(Math.abs(seconds() - before) < 1e-9);
        assert.ok(Math.abs(zone.y + zone.h - context.gameGroundY()) < 1e-9);
    });

    it('saves a win at once, then finishes the Router animation', () => {
        const saved = new Map();
        const loaded = startLevel({ saved });
        const { context, game, advance, frames, events } = loaded;
        playLevel(loaded);
        assert.ok(game.won);
        assert.ok(JSON.parse(saved.get('espectre.game.records.v1'))['level1.sensor'].stars >= 2);
        assert.equal(frames.size, 1);
        for (let step = 0; step < 50; step++) advance(50);
        assert.equal(frames.size, 0);
        context.reportGameAbandon('navigation');
        assert.equal(events.at(-1).event, 'game_over');
    });

    it('retries the Router from its checkpoint without restoring the lost stars', () => {
        const loaded = startLevel();
        const { context, game, $, advance, delay } = loaded;
        playLevel(loaded, { until: () => game.stage === 'boss' });
        const { score, orbs } = game;
        playLevel(loaded, { takeoff: 0, release: 0, fly: lane => lane === 'high' });
        assert.equal(game.won, false);
        assert.ok(game.boss.health > 0);
        $('.js-game-start').dispatchEvent(new Event('click'));
        assert.equal(game.phase, 'ready');
        assert.equal(game.score, score);
        assert.equal(game.orbs, orbs);
        assert.equal(game.lives, 3);
        advance(delay);
        assert.equal(game.stage, 'boss');
        playLevel(loaded);
        assert.ok(game.won);
        assert.equal(game.hits, 3);
        assert.ok(game.stars < 3);
        assert.notEqual($('.game-screen').dataset.scene, 'rescue');
        // A new run starts from the course again.
        context.gameStart();
        assert.equal(game.stage, 'course');
        assert.equal(game.hits, 0);
    });

    it('freezes the run until a silent or reconnecting sensor is steady again', () => {
        const loaded = startLevel();
        const { context, conn, game, advance, frames, $ } = loaded;
        const report = (count, every = 250) => {
            for (let reading = 0; reading < count; reading++) {
                context.gameOnTelemetry();
                for (let elapsed = 0; elapsed < every; elapsed += 50) advance(50);
            }
        };
        for (let step = 0; step < 40 && game.phase === 'running'; step++) advance(50);
        assert.equal(game.phase, 'paused');
        assert.equal(frames.size, 0);
        assert.ok($('.js-game-start').hidden);
        const { distance } = game;
        // Sparse readings must neither move the course nor protect the player.
        report(10, 1600);
        assert.equal(game.phase, 'paused');
        assert.equal(game.distance, distance);
        report(6);
        assert.equal(game.phase, 'running');
        assert.equal(game.safeTime, 0);
        assert.ok(game.distance > distance);

        conn.status = 'connecting';
        advance(50);
        assert.equal(game.phase, 'paused');
        report(8);
        assert.equal(game.phase, 'paused');
        conn.status = 'connected';
        // Readings from before the reconnect finished do not count.
        report(1);
        assert.equal(game.phase, 'paused');
        report(5);
        assert.equal(game.phase, 'running');
        const demo = startLevel({ input: 'demo' });
        for (let step = 0; step < 40; step++) demo.advance(50);
        assert.equal(demo.game.phase, 'running');
    });

    it('pauses when a late sensor reading arrives before the next animation frame', () => {
        const { context, game, advance, frames } = startLevel();
        context.gameOnTelemetry();
        const { distance } = game;
        context.setTimeout(context.gameOnTelemetry, 1512);
        advance(1512);
        assert.equal(game.phase, 'paused');
        assert.equal(game.distance, distance);
        assert.equal(frames.size, 0);
        advance(1000);
        context.gameOnTelemetry();
        assert.equal(game.phase, 'running');
        assert.equal(frames.size, 1);
    });

    it('uses the sensor cadence to detect silence and recover from it', () => {
        const { context, conn, game, advance } = startLevel();
        const interval = 2000;
        conn.evaluationIntervalMs = interval;
        context.gameOnTelemetry();
        advance(interval);
        assert.equal(game.phase, 'running');
        context.gameOnTelemetry();
        advance(2 * interval + 1);
        assert.equal(game.phase, 'paused');
        context.gameOnTelemetry();
        advance(2 * interval + 1);
        context.gameOnTelemetry();
        assert.equal(game.phase, 'paused');
        advance(interval);
        context.gameOnTelemetry();
        assert.equal(game.phase, 'running');
    });

    it('learns a slow Direct cadence from motion timestamps only for the current connection', () => {
        const { context, game, advance } = startLevel();
        runSiteScript('docs/web/assets/js/direct-discovery.js', context);
        const client = vm.runInContext('directClient = { connected: true }', context);
        context.window.gameOnTelemetry = context.gameOnTelemetry;
        Object.assign(context, {
            syncDiagnosticsPolling() {}, markToolReady() {}, renderTelemetry() {},
            monitorFeed() {}, monitorResizeChart() {},
        });
        const report = timestamp => context.ingestDirectEvent('motion', {
            timestamp_ms: timestamp, state: 'idle', score: 0.02,
        });
        report(5000);
        advance(2000);
        report(7000);
        assert.equal(game.phase, 'paused');
        advance(2000);
        report(9010);
        assert.equal(game.phase, 'running');
        advance(2000);
        assert.equal(game.phase, 'running');

        context.forgetDirectResources(client);
        report(40000);
        advance(1550);
        assert.equal(game.phase, 'paused');
    });

    function bindGameConnection(context) {
        context.window.gamePause = context.gamePause;
        context.clearDirectConnectionCallout = () => {};
        context.showDirectConnectionCallout = () => {};
        context.renderConnection = () => {};
    }

    it('does not start a course on the stale preview reading after a reconnect', () => {
        const { context, conn, game, advance, delay } = loadGame();
        bindGameConnection(context);
        conn.mode = 'direct';
        context.gameOnTelemetry();
        context.setStatus('connecting');
        context.setStatus('connected');
        context.gameStart();
        advance(delay);
        assert.equal(game.phase, 'paused');
        conn.movement = 0;
        context.gameOnTelemetry();
        advance(1000);
        context.gameOnTelemetry();
        assert.equal(game.phase, 'running');
        assert.equal(game.flightActive, false);
    });

    for (const retry of [false, true]) {
        it(`requires steady readings after a short disconnect during the ${retry ? 'boss retry' : 'course'} countdown`, () => {
            const { context, conn, game, advance, delay, frames } = retry ? startFight(2) : loadGame();
            bindGameConnection(context);
            conn.mode = 'direct';
            if (retry) context.gameFinish();
            context.gameStart();
            assert.equal(game.phase, 'ready');
            const { distance } = game;
            advance(50);
            context.setStatus('connecting');
            advance(100);
            context.setStatus('connected');
            context.gameOnTelemetry();
            advance(delay);
            context.gameOnTelemetry();
            assert.equal(game.phase, 'paused');
            assert.equal(game.distance, distance);
            assert.equal(frames.size, 0);
            advance(1000 - delay);
            context.gameOnTelemetry();
            assert.equal(game.phase, 'running');
            assert.equal(game.stage, retry ? 'boss' : 'course');
            assert.equal(frames.size, 1);
        });
    }

    it('starts recovery over if the sensor disconnects again without sending readings', () => {
        const { context, game, advance, frames } = startLevel();
        bindGameConnection(context);
        context.setStatus('connecting');
        advance(50);
        assert.equal(game.phase, 'paused');
        assert.equal(frames.size, 0);
        context.setStatus('connected');
        context.gameOnTelemetry();
        advance(500);
        context.gameOnTelemetry();
        context.setStatus('connecting');
        advance(550);
        context.setStatus('connected');
        context.gameOnTelemetry();
        assert.equal(game.phase, 'paused');
        advance(1000);
        context.gameOnTelemetry();
        assert.equal(game.phase, 'running');
        assert.equal(frames.size, 1);
    });

    it('restores the current instruction and flight sound after a pause', () => {
        const loaded = loadGame();
        const { context, conn, game, $, advance, delay } = loaded;
        const { voices } = installGameAudio(context);
        const sound = $('.js-game-sound');
        sound.dispatchEvent(new Event('click'));
        conn.mode = 'direct';
        conn.movement = 0;
        context.gameStart();
        advance(delay);
        playLevel(loaded, { until: () => Boolean(game.cue) });
        const { cue } = game;
        const { action } = $('.js-game-cue').dataset;
        for (let step = 0; step < 40 && game.phase === 'running'; step++) advance(50);
        assert.equal(game.phase, 'paused');
        assert.notEqual(game.cue, cue);
        assert.equal($('.js-game-cue').dataset.action, '');
        sound.dispatchEvent(new Event('click'));
        for (let step = 0; step < 30 && game.phase === 'paused'; step++) {
            context.gameOnTelemetry();
            advance(50);
        }
        assert.equal(game.phase, 'running');
        assert.equal(game.cue, cue);
        assert.equal($('.js-game-cue').dataset.action, action);
        assert.ok(voices.some(voice => voice.stopAt === undefined));
    });

    it('keeps the threshold fixed during a level even if a drag is still active', () => {
        const { context, game, fullscreen, slider, $ } = startLevel();
        const drag = (type, clientY) => fullscreen.dispatchEvent(Object.assign(
            new Event(type, { cancelable: true }), { pointerId: 7, clientY }));
        fullscreen.capture = 7;
        drag('pointermove', 130);
        assert.equal(context.gameThreshold(), 0.5);
        slider.value = '0.2';
        slider.dispatchEvent(new Event('change'));
        assert.equal(context.gameThreshold(), 0.5);
        context.gameReset();
        assert.equal(game.phase, 'idle');
        assert.equal($('.js-game-threshold').disabled, false);
        drag('pointermove', 130);
        assert.equal(context.gameThreshold(), 0.7);
    });

    it('leaves unchanged scores, lives, and level controls alone during flight', () => {
        const { game, $, advance, context, levels } = startLevel({ input: 'demo' });
        const writes = new Set();
        function observe(node, property, name) {
            let value = node[property];
            Object.defineProperty(node, property, {
                get() { return value; },
                set(next) { writes.add(name); value = next; },
            });
        }
        for (const name of ['score', 'lives', 'lives-label', 'chain', 'best']) {
            observe($('.js-game-' + name), 'textContent', name);
        }
        observe($('.game-screen').dataset, 'hurt', 'hurt');
        levels.forEach((level, index) => {
            const selector = '.js-game-level' + (index + 1);
            observe($(selector), 'aria-label', selector);
            observe($(selector + '-stars'), 'textContent', selector + '-stars');
        });

        context.gameSetFlight(true);
        for (let frame = 0; frame < 60; frame++) advance(1000 / 60);
        assert.deepEqual([...writes], []);
        for (let frame = 0; frame < 100 && !game.orbs; frame++) advance(50);
        assert.ok(game.score > 0);
        assert.equal(Number($('.js-game-score').textContent), game.score);
        assert.deepEqual([...writes], ['score']);
    });

    for (const operation of ['removeItem', 'clear']) {
        it(`respects localStorage.${operation} in another tab when saving the next result`, () => {
            const key = 'espectre.game.records.v1';
            const best = { score: 90000, stars: 3 };
            const saved = new Map([[key, JSON.stringify({
                'level1.demo': best, 'level2.demo': best, 'level1.sensor': best,
            })]]);
            const { context, game, $, advance } = startLevel({ saved, level: 2, input: 'demo' });
            const stars = $('.js-game-level1-stars').textContent;
            assert.equal(Number($('.js-game-best').textContent), best.score);
            if (operation === 'clear') saved.clear();
            else saved.delete(key);
            context.window.dispatchEvent(Object.assign(new Event('storage'), {
                key: operation === 'clear' ? null : key, newValue: null, storageArea: context.window.localStorage,
            }));
            assert.equal(Number($('.js-game-best').textContent), 0);
            assert.notEqual($('.js-game-level1-stars').textContent, stars);
            assert.equal(game.phase, 'running');
            for (let step = 0; step < 800 && game.phase !== 'done'; step++) advance(50);
            assert.equal(game.phase, 'done');
            assert.deepEqual(JSON.parse(saved.get(key)), {
                'level2.demo': { score: game.score, stars: game.stars },
            });
        });
    }

    it('does not restore a deleted record if the run finishes before the storage event arrives', () => {
        const key = 'espectre.game.records.v1';
        const saved = new Map([[key, JSON.stringify({ 'level1.demo': { score: 90000, stars: 3 } })]]);
        const { game, advance } = startLevel({ saved, input: 'demo' });
        saved.clear();
        for (let step = 0; step < 800 && game.phase !== 'done'; step++) advance(50);
        assert.deepEqual(JSON.parse(saved.get(key)), {
            'level1.demo': { score: game.score, stars: game.stars },
        });
    });

    it('retains the in-memory best when browser storage rejects writes', () => {
        const { context, game, $ } = startLevel({ input: 'demo' });
        context.window.localStorage.setItem = () => { throw new Error('Storage unavailable'); };
        game.score = 800;
        context.gameFinish();
        context.gameStart();
        context.gameFinish();
        assert.equal(Number($('.js-game-best').textContent), 800);
    });

    it('merges records saved by another tab', () => {
        const key = 'espectre.game.records.v1';
        const saved = new Map();
        const { context, game, $, advance, delay } = loadGame({ saved, level: 2 });
        const best = { score: 90000, stars: 2 };
        saved.set(key, JSON.stringify({ 'level1.demo': best }));
        context.window.dispatchEvent(Object.assign(new Event('storage'), { key }));
        const badge = $('.js-game-level1-stars').textContent;
        assert.notEqual(badge, $('.js-game-level2-stars').textContent);
        const sensor = { score: 700, stars: 1 };
        saved.set(key, JSON.stringify({ 'level2.sensor': sensor, 'level2.demo': { score: 1, stars: 1 } }));
        context.gameStart();
        advance(delay);
        for (let step = 0; step < 800 && game.phase !== 'done'; step++) advance(50);
        assert.ok(game.score > 1);
        assert.deepEqual(JSON.parse(saved.get(key)), {
            'level1.demo': best, 'level2.sensor': sensor, 'level2.demo': { score: game.score, stars: 1 },
        });
        assert.equal($('.js-game-level1-stars').textContent, badge);
    });

    // Track the sprites in field coordinates, including the scale and translation of Rose's cage.
    function observeGamePair(loaded) {
        const { context, canvas } = loaded;
        const blue = loadSheet(loaded, 'spectre');
        const rose = loadSheet(loaded, 'pink-spectre');
        const ctx = canvas.getContext('2d');
        const actors = new Map();
        const stack = [];
        let x = 0, y = 0, sx = 1, sy = 1;
        ctx.clearRect = () => actors.clear();
        ctx.save = () => stack.push([x, y, sx, sy]);
        ctx.restore = () => { [x, y, sx, sy] = stack.pop(); };
        ctx.translate = (dx, dy) => { x += sx * dx; y += sy * dy; };
        ctx.scale = (dx, dy) => { sx *= dx; sy *= dy; };
        ctx.drawImage = (image, left, top, w, h) => {
            if (image === blue || image === rose) actors.set(image, {
                x: x + sx * (left + w / 2), y: y + sy * (top + h / 2), w: sx * w, h: sy * h,
            });
        };
        const drawHeart = context.gameDrawHeart;
        context.gameDrawHeart = (drawing, left, top, size, apart = 0) => {
            actors.set('heart', { x: left, y: top, size, apart });
            drawHeart(drawing, left, top, size, apart);
        };
        return { blue, rose, actors };
    }

    it('keeps Spectre and Rose on the same field and at playing size when the Glitch arrives', () => {
        const loaded = loadGame({ intro: true, tutorial: true });
        const { context, advance, conn, game } = loaded;
        conn.movement = 0;
        context.gameResizeCanvas();
        const { blue, rose, actors } = observeGamePair(loaded);
        context.gameDraw();
        const player = actors.get(blue);
        const friend = actors.get(rose);
        assert.equal(player.w, game.player.size);
        assert.ok(friend.x > player.x + player.w * 0.9 && friend.x < player.x + player.w * 1.5);
        assert.ok(Math.abs(friend.y - player.y) < player.h / 4);
        context.gameStart();
        for (let frame = 0; frame < 24; frame++) {
            advance(50);
            assert.equal(game.phase, 'intro');
            for (const [image, before] of [[blue, player], [rose, friend]]) {
                const current = actors.get(image);
                assert.equal(current.w, before.w);
                assert.equal(current.h, before.h);
                assert.equal(current.x, before.x);
                assert.ok(Math.abs(current.y - before.y) < 4);
            }
        }
        for (let frame = 0; frame < 100 && game.phase === 'intro'; frame++) advance(50);
        context.gameDraw();
        assert.equal(game.phase, 'tutorial');
        assert.equal(actors.has(rose), false);
        assert.equal(actors.get(blue).x, player.x);
        assert.equal(actors.get(blue).w, player.w);
        assert.equal(game.levelTime, 0);
    });

    it('flies Rose back to Spectre at playing size and keeps their opening heart above the reunited pair', () => {
        const loaded = loadGame({ intro: true, level: 4 });
        const { context, game, $, advance, delay } = loaded;
        context.gameResizeCanvas();
        const { blue, rose, actors } = observeGamePair(loaded);
        context.gameDraw();
        const opening = actors.get(blue);
        const spacing = actors.get(rose).x - opening.x;
        const roseSize = actors.get(rose).w;
        const heart = actors.get('heart');

        context.gameStart();
        $('.js-game-secondary').dispatchEvent(new Event('click'));
        advance(delay);
        context.gameStartBoss();
        playLevel(loaded, { takeoff: 0, fly: () => true, until: () => game.boss.entered === 1 });
        const { x, y, size } = game.player;
        const captiveX = actors.get(rose).x;
        const targetX = x + size / 2 + spacing;
        const { dataset } = $('.game-screen');
        context.gameDefeatBoss();
        const duration = vm.runInContext('GAME_RESCUE_SECONDS', context);
        let crossed = false, reunited = false;
        for (let frame = 0; frame <= Math.ceil(duration * 1000 / 50); frame++) {
            advance(50);
            const player = actors.get(blue);
            const friend = actors.get(rose);
            assert.deepEqual(player, { x: x + size / 2, y: y + size / 2, w: size, h: size });
            assert.ok(Math.abs(friend.w - roseSize) < 0.01 && Math.abs(friend.h - roseSize) < 0.01);
            assert.ok(friend.x > player.x);
            if (friend.x < captiveX - size && friend.x > targetX + size) {
                crossed = true;
                assert.equal(actors.has('heart'), false);
            }
            if (dataset.scene === 'rescue' && actors.has('heart')) {
                assert.ok(Math.abs(friend.x - targetX) < size / 2);
                reunited = true;
            }
        }
        assert.ok(crossed && reunited);
        assert.equal(dataset.scene, '');
        context.gameDraw();
        const player = actors.get(blue);
        assert.ok(Math.abs(actors.get(rose).x - targetX) < 1);
        assert.ok(Math.abs(actors.get(rose).y - player.y) < player.h / 4);
        const restored = actors.get('heart');
        assert.ok(restored.size > 0 && restored.apart === 0);
        assert.ok(Math.abs(restored.x - player.x - (heart.x - opening.x)) < 1);
        assert.ok(Math.abs(restored.y - player.y - (heart.y - opening.y)) < 1);
    });

    it('skips the intro and tutorial independently while keeping the selected music loop', async () => {
        const { context, game, conn, $, levels, events } = loadGame({ intro: true, tutorial: true, level: 3 });
        const { tracks } = installGameAudio(context);
        const skip = $('.js-game-secondary');
        assert.equal(game.introSeen, false);
        $('.js-game-start').dispatchEvent(new Event('click'));
        await new Promise(setImmediate);
        assert.equal(game.phase, 'intro');
        assert.equal(skip.hidden, false);
        assert.equal(tracks[0].buffer.url, '/assets/audio/game/' + levels[2].theme + '.mp3');
        skip.dispatchEvent(new Event('click'));
        assert.equal(game.phase, 'tutorial');
        assert.equal(skip.hidden, false);
        assert.equal(events.length, 0);
        skip.dispatchEvent(new Event('click'));
        await new Promise(setImmediate);
        assert.equal(game.phase, 'ready');
        assert.deepEqual(events.map(entry => entry.event), ['game_start']);
        assert.equal(tracks.length, 1);
        assert.ok(!tracks[0].stopped);
        context.gameReset();
        context.gameSelectLevel(1);
        conn.mode = 'direct';
        context.gameStart();
        assert.equal(game.phase, 'tutorial', 'Changing input repeats the tutorial, but not the intro');
    });

    it('shows the abduction without a tutorial and advances only while Direct is live', () => {
        const loaded = loadGame({ intro: true });
        const { context, conn, canvas, advance, delay, game, events } = loaded;
        conn.mode = 'direct';
        context.gameStart();
        assert.equal(game.phase, 'intro');
        const pink = loadSheet(loaded, 'pink-spectre');
        let sawPink = false;
        canvas.getContext('2d').drawImage = image => { sawPink ||= image === pink; };
        context.gamePause();
        conn.status = 'connecting';
        const { elapsed } = game;
        for (let frame = 0; frame < 120; frame++) advance(50);
        assert.equal(game.phase, 'intro');
        assert.equal(game.elapsed, elapsed);
        assert.equal(events.length, 0);
        conn.status = 'connected';
        advance(50);
        assert.equal(game.elapsed, elapsed);
        context.gameOnTelemetry();
        for (let frame = 0; frame < 120 && game.phase === 'intro'; frame++) advance(50);
        assert.ok(sawPink);
        assert.equal(game.phase, 'ready');
        assert.deepEqual(events.map(entry => entry.event), ['game_start']);
        // The intro loaded the captive, but the Router must not have a prisoner.
        sawPink = false;
        advance(delay);
        context.gameStartBoss();
        playLevel(loaded, { until: () => game.boss.entered === 1 });
        assert.equal(sawPink, false);
    });

    it('stops intro music on departure without starting or abandoning a run', async () => {
        const { context, game, advance, events } = loadGame({ intro: true });
        const { tracks } = installGameAudio(context);
        context.gameStart();
        await new Promise(setImmediate);
        context.reportGameAbandon('route_change');
        for (let frame = 0; frame < 120; frame++) advance(50);
        assert.ok(tracks[0].stopped);
        assert.equal(game.phase, 'idle');
        assert.equal(events.length, 0);
    });

    it('teaches flying and landing once per input before the first level', () => {
        const { context, conn, game, $, advance, delay, events } = loadGame({ tutorial: true });
        conn.mode = 'direct';
        conn.movement = 0;
        context.gameStart();
        const [cue, skip] = [$('.js-game-cue'), $('.js-game-secondary')];
        assert.equal(game.phase, 'tutorial');
        assert.equal(skip.hidden, false);
        const first = cue.textContent;
        for (let step = 0; step < 170; step++) advance(50);
        assert.notEqual(cue.textContent, first);
        assert.equal(game.tutorial.step, 0);
        context.reportGameAbandon('navigation');
        assert.equal(game.phase, 'idle');
        assert.equal(events.length, 0);

        context.gameStart();
        for (const movement of [1, 0]) {
            assert.equal(game.phase, 'tutorial');
            conn.movement = movement;
            context.gameOnTelemetry();
            for (let step = 0; step < 30; step++) advance(50);
        }
        advance(delay);
        assert.equal(game.phase, 'running');
        context.gameStart();
        assert.equal(game.phase, 'ready');
        context.gameReset();
        conn.mode = 'demo';
        context.gameStart();
        assert.equal(game.phase, 'tutorial');
    });

    it('ignores damaged saved records', () => {
        for (const value of ['{', '[]', 'null', '{"level1.demo":{"score":"x"}}', '{"level1.demo":{"score":-4}}']) {
            const saved = new Map([['espectre.game.records.v1', value]]);
            assert.equal(Number(loadGame({ saved }).$('.js-game-best').textContent), 0);
        }
    });

    function installGameAudio(context) {
        const voices = [];
        const tracks = [];
        const requests = [];
        const resumes = [];
        context.fetch = async url => {
            requests.push(url);
            return { ok: true, arrayBuffer: async () => ({ url }) };
        };
        class Parameter {
            setTargetAtTime(value) { this.value = value; }
            setValueAtTime(value) { this.value = value; }
            exponentialRampToValueAtTime(value) { this.value = value; }
            cancelScheduledValues() {}
        }
        context.window.AudioContext = class {
            get currentTime() { return context.performance.now() / 1000; }
            async resume() {
                resumes.push(this.currentTime);
                if (!voices.length) throw new Error('Audio playback temporarily blocked');
            }
            createGain() { return { gain: new Parameter(), connect() {} }; }
            async decodeAudioData({ url }) { return { url, duration: 30 }; }
            createBufferSource() {
                return {
                    playbackRate: new Parameter(),
                    connect(output) { this.output = output; },
                    disconnect() { this.output = null; },
                    start(time, offset) {
                        this.offset = offset;
                        tracks.push(this);
                    },
                    stop() { this.stopped = true; },
                };
            }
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
        return { voices, tracks, requests, resumes };
    }

    for (const phase of ['ready', 'running']) {
        it(`keeps flight audio muted across ${phase} frames until sound is enabled again`, () => {
            const { context, advance, delay, game, $, conn } = loadGame();
            const { voices } = installGameAudio(context);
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

    it('plays one music loop, maps stronger motion to higher pitch, and stops audio after a collision', async () => {
        const { context, advance, delay, game, $, conn, timers } = loadGame();
        const sound = $('.js-game-sound');
        const { voices, tracks, requests } = installGameAudio(context);
        sound.dispatchEvent(new Event('click'));
        context.gameStart();
        advance(20);
        assert.equal(voices.length, 0);
        assert.equal(requests.length, 0);
        assert.equal(sound['aria-pressed'], 'false');
        sound.dispatchEvent(new Event('click'));
        await new Promise(setImmediate);
        advance(20);
        const motion = voices.find(voice => voice.stopAt === undefined);
        const pitch = motion.frequency.value;
        const gain = motion.output.gain.value;
        assert.equal(tracks.length, 1);
        assert.ok(tracks[0].loop);
        assert.ok(tracks[0].output.gain.value > 0 && tracks[0].output.gain.value < 1);
        assert.equal(sound['aria-pressed'], 'true');
        context.gameSetFlight(false);
        advance(50);
        assert.ok(motion.output.gain.value < gain);
        conn.movement = 1;
        context.gameOnTelemetry();
        advance(50);
        assert.ok(motion.frequency.value > pitch);
        advance(delay);
        sound.dispatchEvent(new Event('click'));
        assert.equal(timers.size, 0);
        assert.ok(tracks[0].stopped);
        assert.ok(motion.output.gain.value < gain);
        sound.dispatchEvent(new Event('click'));
        await new Promise(setImmediate);
        assert.equal(tracks.length, 2);
        assert.ok(tracks[1].offset > 0);
        context.gameStart();
        await new Promise(setImmediate);
        assert.ok(tracks[1].stopped);
        assert.equal(tracks.length, 3);
        assert.equal(tracks[2].offset, 0);
        assert.equal(requests.length, 1);
        advance(delay);
        for (let step = 0; step < 800 && game.phase === 'running'; step++) advance(50);
        assert.equal(game.phase, 'done');
        assert.ok(game.orbs > 0);
        assert.ok(tracks.every(track => track.stopped));
        assert.equal(timers.size, 0);
        assert.ok(motion.output.gain.value < gain);
        assert.equal(voices.filter(voice => voice.stopAt === undefined).length, 1);
        assert.ok(voices.some(voice => voice.type === 'sawtooth'));
        assert.ok(voices.filter(voice => voice !== motion).every(voice => voice.stopAt > voice.startAt));
    });

    it('starts music in the tutorial, keeps it playing on skip, and speeds up the loop for each boss', async () => {
        const { context, game, advance, delay, $, levels } = loadGame({ tutorial: true });
        const { tracks, requests, resumes } = installGameAudio(context);
        for (const [index, level] of levels.entries()) {
            $('.js-game-start').dispatchEvent(new Event('click'));
            if (index === 0) {
                assert.ok(resumes.length);
                await new Promise(setImmediate);
                assert.equal(game.phase, 'tutorial');
                assert.equal(tracks.length, 1);
                assert.ok(tracks[0].loop);
                $('.js-game-secondary').dispatchEvent(new Event('click'));
            }
            await new Promise(setImmediate);
            assert.equal(requests.length, index + 1);
            assert.equal(tracks.length, index + 1);
            const loop = tracks.at(-1);
            assert.ok(!loop.stopped);
            assert.equal(loop.buffer.url, '/assets/audio/game/' + level.theme + '.mp3');
            assert.equal(loop.playbackRate.value, 1);
            advance(delay);
            context.gameStartBoss();
            await new Promise(setImmediate);
            assert.equal(tracks.at(-1), loop);
            assert.ok(loop.playbackRate.value > 1);
            context.gameDefeatBoss();
            assert.ok(loop.stopped);
        }
        assert.equal(new Set(requests).size, levels.length);
    });

    it('keeps the selected theme and playback position through mute and tutorial completion', async () => {
        const { context, game, advance, delay, $, levels } = loadGame({ tutorial: true, level: 2 });
        const { tracks, requests } = installGameAudio(context);
        const toggle = () => $('.js-game-sound').dispatchEvent(new Event('click'));
        toggle();
        context.gameStart();
        await new Promise(setImmediate);
        assert.equal(requests.length, 0);
        toggle();
        await new Promise(setImmediate);
        assert.equal(game.phase, 'tutorial');
        assert.equal(tracks[0].buffer.url, '/assets/audio/game/' + levels[1].theme + '.mp3');
        advance(500);
        toggle();
        assert.ok(tracks[0].stopped);
        advance(250);
        toggle();
        await new Promise(setImmediate);
        assert.equal(tracks[1].offset, 0.5);
        for (const flying of [true, false]) {
            context.gameDemoFlight(flying);
            for (let frame = 0; frame < 30; frame++) advance(50);
        }
        advance(delay);
        await new Promise(setImmediate);
        assert.equal(game.phase, 'running');
        assert.equal(tracks.length, 2);
        assert.ok(!tracks[1].stopped);
        toggle();
        toggle();
        await new Promise(setImmediate);
        assert.ok(Math.abs(tracks[2].offset - (3.5 + delay / 1000)) < 0.001);
        assert.equal(requests.length, 1);
    });

    it('silences a hidden tutorial and resumes the same theme when sensor readings return', async () => {
        const { context, conn, advance, game } = loadGame({ tutorial: true });
        const { tracks, requests } = installGameAudio(context);
        conn.mode = 'direct';
        bindGameConnection(context);
        context.gameStart();
        await new Promise(setImmediate);
        advance(500);
        const { elapsed } = game;
        context.setStatus('connecting');
        assert.ok(tracks[0].stopped);
        for (let frame = 0; frame < 30; frame++) advance(50);
        assert.equal(game.tutorial.step, 0);
        context.setStatus('connected');
        for (let frame = 0; frame < 30; frame++) advance(50);
        assert.equal(game.elapsed, elapsed);
        assert.equal(game.tutorial.step, 0);
        conn.movement = 0;
        context.gameOnTelemetry();
        await new Promise(setImmediate);
        advance(50);
        assert.ok(game.elapsed > elapsed);
        assert.equal(game.flightActive, false);
        assert.equal(tracks[1].offset, 0.5);
        assert.equal(requests.length, 1);
        context.reportGameAbandon('route_change');
        assert.ok(tracks[1].stopped);
    });

    it('waits for the sensor even if the tutorial is skipped during reconnection', () => {
        const { context, conn, $, advance, delay, game } = loadGame({ tutorial: true });
        conn.mode = 'direct';
        bindGameConnection(context);
        context.gameStart();
        context.setStatus('connecting');
        context.setStatus('connected');
        $('.js-game-secondary').dispatchEvent(new Event('click'));
        advance(delay);
        assert.equal(game.phase, 'paused');
        context.gameOnTelemetry();
        advance(1000);
        context.gameOnTelemetry();
        assert.equal(game.phase, 'running');
    });

    it('resumes boss music at the paused position and stops it when leaving the game', async () => {
        const { context, advance, delay, conn } = loadGame();
        const { tracks, requests } = installGameAudio(context);
        conn.mode = 'direct';
        context.gameStart();
        await new Promise(setImmediate);
        advance(delay);
        context.gameStartBoss();
        const rate = tracks[0].playbackRate.value;
        advance(1000);
        assert.ok(tracks[0].stopped);
        context.gameOnTelemetry();
        advance(1000);
        context.gameOnTelemetry();
        await new Promise(setImmediate);
        assert.equal(requests.length, 1);
        assert.equal(tracks.length, 2);
        assert.equal(tracks[1].playbackRate.value, rate);
        assert.ok(Math.abs(tracks[1].offset - (delay / 1000 + rate)) < 0.001);
        context.reportGameAbandon('route_change');
        assert.ok(tracks[1].stopped);
    });

    it('ignores a previous level finishing its download while another level is playing', async () => {
        const { context, advance, delay, levels } = loadGame();
        const { tracks } = installGameAudio(context);
        const pending = Promise.withResolvers();
        const load = context.fetch;
        context.fetch = url => pending.promise.then(() => load(url));
        context.gameStart();
        advance(delay);
        context.reportGameAbandon('route_change');
        context.fetch = load;
        context.gameSelectLevel(2);
        context.gameStart();
        await new Promise(setImmediate);
        assert.equal(tracks[0].buffer.url, '/assets/audio/game/' + levels[1].theme + '.mp3');
        pending.resolve();
        await new Promise(setImmediate);
        assert.equal(tracks.length, 1);
        assert.ok(!tracks[0].stopped);
    });

    it('plays through late or failed music loads without starting stale loops', async () => {
        const { context, game, advance, delay, $ } = loadGame();
        const { tracks, voices } = installGameAudio(context);
        const first = Promise.withResolvers();
        const load = context.fetch;
        context.fetch = url => first.promise.then(() => load(url));
        context.gameStart();
        advance(delay);
        advance(50);
        assert.ok(game.distance > 0);
        const sound = $('.js-game-sound');
        sound.dispatchEvent(new Event('click'));
        first.resolve();
        await new Promise(setImmediate);
        assert.equal(tracks.length, 0);
        sound.dispatchEvent(new Event('click'));
        await new Promise(setImmediate);
        assert.equal(tracks.length, 1);
        context.reportGameAbandon('route_change');
        context.gameSelectLevel(2);
        context.fetch = async () => { throw new Error('Offline'); };
        context.gameStart();
        await new Promise(setImmediate);
        advance(delay);
        assert.equal(game.phase, 'running');
        assert.equal(tracks.length, 1);
        assert.ok(voices.some(voice => voice.stopAt === undefined));
        context.fetch = load;
        context.gameStart();
        await new Promise(setImmediate);
        assert.equal(tracks.length, 2);
        assert.notEqual(tracks[0].buffer.url, tracks[1].buffer.url);
    });

    for (const webkit of [false, true]) {
        it(`synchronizes ${webkit ? 'WebKit' : 'standard'} fullscreen state with focus and button controls`, async () => {
            const { context, $, canvas, advance } = loadGame();
            const { document } = context;
            const button = $('.js-game-fullscreen');
            assert.ok(button.hidden);
            const screen = $('.game-screen');
            const change = element => {
                document[webkit ? 'webkitFullscreenElement' : 'fullscreenElement'] = element;
                document.dispatchEvent(new Event(webkit ? 'webkitfullscreenchange' : 'fullscreenchange'));
            };
            const request = webkit ? 'webkitRequestFullscreen' : 'requestFullscreen';
            screen[request] = () => change(screen);
            document[webkit ? 'webkitExitFullscreen' : 'exitFullscreen'] = () => change(null);
            context.gameSyncFullscreenButton();
            assert.equal(button.hidden, false);
            button.dispatchEvent(new Event('click'));
            advance(20);
            assert.equal(button['aria-pressed'], 'true');
            assert.equal(document.activeElement, canvas);
            await context.gameToggleFullscreen();
            assert.equal(button['aria-pressed'], 'false');
            let warnings = 0;
            context.toast = () => warnings++;
            screen[request] = async () => { throw new Error('denied'); };
            await context.gameToggleFullscreen();
            assert.equal(warnings, 1);
            assert.equal(button['aria-pressed'], 'false');
            change(screen);
            document[webkit ? 'webkitExitFullscreen' : 'exitFullscreen'] = async () => { throw new Error('denied'); };
            await context.gameToggleFullscreen();
            assert.equal(button['aria-pressed'], 'true');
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
        $: (selector) => selector === '.device-live-diagnostics' ? panel : { hidden: false, dataset: {} },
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
                    capabilities: { protocol_version: '1.0', events: state.events, resources: state.ota ? ['ota'] : [], operations: [
                        { name: 'update_sensing', fields: ['enabled'] },
                        { name: 'update_mqtt' }
                    ] },
                    device: state.device,
                    ota: state.ota,
                    mqtt: method === 'GET' ? { configured: false, host: '' }
                        : { accepted: true, code: 'ok', message: '' },
                    sensing: method === 'GET' ? (state.sensing || { enabled: false }) : { accepted: true, code: 'ok', message: '' }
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

    for (const [source, selection] of [['address', { deviceId: '', frontend: '' }], ['discovery', {}]]) {
        it(`receives presence via SSE on an ${source} connection and invalidates on reconnect`, async () => {
            const f = connection();
            const fields = new Map();
            let signal;
            f.context.window.breathingUpdate = next => { signal = next; };
            f.context.$ = selector => {
                if (!selector.startsWith('.js-mon-presence')) return null;
                if (!fields.has(selector)) fields.set(selector, {
                    hidden: true, classList: { toggle() {} }, getBoundingClientRect: () => ({ width: 0 }),
                });
                return fields.get(selector);
            };
            f.state.events = ['motion', 'presence'];
            f.state.sensing = { enabled: true };
            await f.connect(selection);
            const panel = fields.get('.js-mon-presence');
            const warmup = fields.get('.js-mon-presence-warmup');
            assert.equal(f.conn.status, 'connected');
            assert.equal(panel.hidden, false);
            f.sendEvent('presence', { state: 'ON', score: null, timestamp_ms: 500, warmup_s: 1 });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(warmup.hidden, false);
            assert.equal(f.run('monitor.presence.state'), 'ON');
            assert.equal(signal.warmup, 1);
            assert.equal(signal.rates.length, 0);
            f.sendEvent('presence', { state: 'ON', score: 4.25, timestamp_ms: 1000, rates: [14], wave: 0.1 });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(warmup.hidden, true);
            assert.equal(f.run('monitor.presence.state'), 'ON');
            assert.deepEqual(Array.from(signal.rates), [14]);
            f.state.stream.close();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(signal.rates.length, 0);
            assert.equal(signal.points.length, 0);
            f.state.events = ['motion'];
            await f.nextTimer();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.conn.status, 'connected');
            assert.equal(panel.hidden, true);
            assert.equal(signal, null);
            f.run('directClient.close()');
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

    // The device, sensing, and capabilities resources each own one of the reported values.
    for (const [name, sensing, detector] of [
        ['reports', { enabled: true, detector: 'high_accuracy' }, 'high_accuracy'],
        ['reports without a detector', { enabled: true }, 'unknown'],
    ]) {
        it(`${name} one device profile after reading every resource`, async () => {
            const f = connection();
            const profiles = [];
            f.context.track = (event, params) => {
                if (event === 'device_profile') profiles.push(params);
                return true;
            };
            f.state.device = { ...peer(), firmware: '3.2.3' };
            delete f.state.device.firmware_version;
            f.state.sensing = sensing;
            const fetch = f.context.fetch;
            f.context.fetch = async (url, options) => {
                if (options.method === 'GET' && url.endsWith('/sensing')) {
                    f.sendEvent('device', f.state.device);
                    await new Promise(resolve => setImmediate(resolve));
                    assert.ok(f.applied.length > 0);
                    assert.deepEqual(profiles, []);
                }
                return fetch(url, options);
            };
            await f.connect();
            assert.equal(f.conn.status, 'connected');
            f.sendEvent('device', f.state.device);
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(await f.context.refreshDirectDevice());
            assert.equal(profiles.length, 1);
            const { firmware_version, protocol_version, chip, frontend } = profiles[0];
            assert.deepEqual({ firmware_version, protocol_version, detector: profiles[0].detector, chip, frontend }, {
                firmware_version: '3.2.3', protocol_version: '1.0', detector,
                chip: peer().chip.toLowerCase(), frontend: peer().frontend
            });
        });
    }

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
                contains(name) { return classes.has(name); },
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

    it('consumes a device handoff once, normalizes its target, and drops invalid handoffs', () => {
        const { context, input, notices } = discovery();
        const radio = {};
        const paths = [];
        context.document.getElementById = id => id === 'monitor-transport-direct' ? radio : null;
        context.history = { replaceState: (_, __, path) => paths.push(path) };
        const { device_id: id, hostname } = peer();
        for (const [target, normalized] of [[id.toUpperCase(), id], [hostname + '.local', id],
            ['172.31.0.5', '172.31.0.5'], ['http://10.2.0.4', '10.2.0.4'], ['office.local', 'office.local'],
            ['http://[fd00::4]', '[fd00::4]']]) {
            context.location.search = '?target=' + encodeURIComponent(target);
            context.consumeDirectHandoff();
            assert.equal(input.value, normalized);
            assert.equal(radio.checked, true);
            assert.equal(paths.at(-1), context.location.pathname + '#live');
        }
        const consumed = paths.length;
        assert.deepEqual(notices, []);
        context.location.search = '';
        context.consumeDirectHandoff();
        assert.equal(paths.length, consumed);
        for (const invalid of ['172.32.0.1', '192.168.300.2', 'https://example.com', 'X'.repeat(64)]) {
            context.location.search = '?target=' + invalid;
            radio.checked = false;
            context.consumeDirectHandoff();
            assert.equal(radio.checked, false);
        }
        assert.equal(notices.length, 4);
        assert.equal(paths.length, consumed + 4);
    });

    it('replaces browser search results, exposing each identity and its validated endpoint for selection', async () => {
        const f = discovery();
        const { context, state, panel, button, events } = f;
        const second = peer({ device_id: '2222222222222222', name: '', addresses: ['10.0.0.2'] });
        state.peers = result([peer(), second], { truncated: true });
        const pending = context.discoverLocalPeers(button);
        assert.equal(button.disabled, true);
        assert.equal(button.attributes.get('aria-disabled'), 'true');
        await pending;
        assert.equal(button.disabled, false);
        assert.equal(panel.hidden, false);
        assert.deepEqual(f.choices().map(choice => choice.dataset), state.peers.devices.map(device => ({
            deviceId: device.device_id, frontend: device.frontend,
            endpoint: context.DirectProtocolClient.normalizeEndpoint(device.addresses[0])
        })));
        for (const choice of f.choices()) {
            assert.ok(choice.attributes.get('aria-label').includes(choice.dataset.deviceId.slice(-6)));
        }
        assert.equal(events.at(-1).truncated, true);
        state.peers = result([peer()]);
        await context.discoverLocalPeers(button);
        assert.equal(f.choices().length, 1);
        state.peers = result([]);
        await context.discoverLocalPeers(button);
        assert.deepEqual(f.choices(), []);
        assert.deepEqual(events.map(event => event.result), ['attempt', 'success', 'attempt', 'success', 'attempt', 'empty']);
        assert.equal(f.conn.status, 'disconnected');
    });

    it('connects to a discovered ESPHome device on its advertised HTTP port 80', async () => {
        const { state, context, button, choices, conn } = discovery();
        state.device = peer({ frontend: 'esphome', port: 80 });
        state.peers = result([state.device]);
        await context.discoverLocalPeers(button);
        const [choice] = choices();
        const origins = new Set();
        const fetchDevice = context.fetch;
        context.fetch = (url, options) => {
            origins.add(new URL(url).origin);
            return fetchDevice(url, options);
        };
        await context.connectDirect(choice.dataset);
        assert.equal(conn.status, 'connected');
        assert.equal(conn.endpoint, 'http://192.168.1.42:80/espectre/v1');
        assert.deepEqual([...origins], ['http://192.168.1.42']);
    });

    it('warns about incomplete discovery even with no visible devices and clears the warning on a complete search', async () => {
        const { state, context, button, panel, choices } = discovery();
        const hasWarning = () => panel.children[0].children.some(child => child.tagName === 'strong');
        for (const flags of [{ status: 'timeout' }, { rejected_results: 2 }, { truncated: true }]) {
            state.peers = result([], flags);
            await context.discoverLocalPeers(button);
            assert.equal(choices().length, 0);
            assert.equal(hasWarning(), true);
        }
        state.peers = result([peer()]);
        await context.discoverLocalPeers(button);
        assert.equal(hasWarning(), false);
        assert.equal(choices().length, 1);
    });

    it('requires selection for a single name or short-ID match on an incomplete search', async () => {
        const f = discovery();
        const { context, input, state } = f;
        state.peers = result([peer()], { rejected_results: 1 });
        for (const query of ['kitchen', peer().device_id.slice(-6)]) {
            input.value = query;
            await context.connectDirect();
            assert.equal(f.choices().length, 1);
            assert.equal(f.requests.length, 0);
            assert.equal(f.conn.status, 'disconnected');
        }
        await context.connectDirect(f.choices()[0].dataset);
        assert.equal(f.conn.deviceId, peer().device_id);
    });

    it('rejects ambiguous names and short IDs until a specific matching device is selected', async () => {
        const f = discovery();
        const { context, input, state, events } = f;
        const second = peer({ device_id: '2222222222abcdef', name: 'Guest', addresses: ['10.0.0.2'] });
        state.peers = result([peer(), second]);
        for (const query of ['kitchen sensor', 'abcdef']) {
            input.value = query;
            await context.connectDirect();
            assert.equal(events.at(-1).result, 'multiple');
            assert.equal(f.choices().length, 2);
            assert.equal(f.requests.length, 0);
        }
        await context.connectDirect(f.choices()[0].dataset);
        assert.equal(f.conn.status, 'connected');
        assert.equal(input.value, peer().device_id);
    });

    it('keeps invalid targets editable and clears validation after resolving a unique short ID', async () => {
        const { context, input, status, help, conn, events } = discovery();
        for (const query of ['', '203.0.113.1', 'unknown room']) {
            input.value = query;
            await context.connectDirect();
            assert.equal(input.attributes.get('aria-invalid'), 'true');
            assert.equal(help.hidden, false);
            assert.equal(status.hidden, true);
        }
        input.value = peer().device_id.slice(-6);
        await context.connectDirect();
        assert.equal(input.hasAttribute('aria-invalid'), false);
        assert.equal(help.hidden, true);
        assert.equal(conn.status, 'connected');
        assert.equal(conn.deviceId, peer().device_id);
        assert.equal(events.find(event => event.result === 'success').method, 'target');
    });

    it('falls back to the exact device ID when the canonical hostname fails', async () => {
        const { context, input, state, conn, events } = discovery();
        input.value = state.device.device_id;
        state.failLocal = true;
        await context.connectDirect();
        assert.equal(conn.status, 'connected');
        assert.equal(new URL(conn.endpoint).hostname, state.device.addresses[0]);
        assert.equal(events.filter(event => event.name === 'local_discovery').at(-1).result, 'success');
    });

    it('cancels a pending browser search without replacing a newer result or its final status', async () => {
        const { context, button, state, events, choices } = discovery();
        let finish;
        state.beforeDiscovery = () => new Promise(resolve => { finish = resolve; });
        const first = context.discoverLocalPeers(button);
        await new Promise(resolve => setImmediate(resolve));
        state.beforeDiscovery = null;
        await context.discoverLocalPeers(button);
        finish();
        await first;
        assert.deepEqual(events.map(event => event.result), ['attempt', 'cancelled', 'attempt', 'success']);
        assert.equal(choices().length, 1);
        assert.equal(button.disabled, false);
    });

    it('restores search controls on failure and keeps the reason and permission in discovery telemetry', async () => {
        const { context, button, state, events, choices, panel } = discovery();
        for (const code of ['unsupported_crypto', 'unsupported_capability', 'timeout', 'unsupported_version',
            'invalid_envelope', 'invalid_peer_result', 'frame_too_large', 'connection_failed', 'unknown', 'local_network_denied']) {
            state.permission = code === 'local_network_denied' ? 'denied' : 'granted';
            context.queryLocalPeers = async () => { throw Object.assign(new Error(), { code }); };
            await context.discoverLocalPeers(button);
            assert.equal(button.disabled, false);
            assert.equal(panel.hidden, false);
            assert.ok(panel.textContent);
            assert.deepEqual(choices(), []);
            assert.equal(events.at(-1).result, 'failure');
            assert.equal(events.at(-1).error_type, code);
            assert.equal(events.at(-1).network_permission, state.permission);
        }
    });

    it('updates browser guidance as transport support and page origins change', () => {
        const { context } = discovery();
        const note = control();
        context.$$ = selector => selector === '.js-direct-browser-note' ? [note] : [];
        for (const [protocol, hostedDirect, operatingSystem, hidden] of [
            ['https:', 'targeted', 'windows', false], ['https:', 'targeted', 'linux', false],
            ['https:', 'targeted', 'macos', true], ['https:', 'unsupported', 'macos', false],
            ['http:', 'targeted', 'macos', false]
        ]) {
            context.location.protocol = protocol;
            Object.assign(context.browserSupport, { hostedDirect, operatingSystem });
            context.renderDirectBrowserGuidance();
            assert.equal(note.hidden, hidden);
            assert.equal(Boolean(note.textContent), !hidden);
        }
    });

    it('distinguishes permission, browser, origin, compatibility, and target errors without exposing device details', () => {
        const { context } = discovery();
        const message = (code, host = '10.0.0.1', permission = 'granted') =>
            context.directConnectionErrorMessage({ code, message: 'private-value' }, 'http://' + host, permission);
        const denied = message('local_network_denied');
        assert.equal(message('closed', 'node.local', 'denied'), denied);
        const incompatible = message('invalid_capabilities');
        for (const code of ['invalid_envelope', 'subprotocol_mismatch', 'unsupported_version']) {
            assert.equal(message(code), incompatible);
        }
        const reports = [denied, incompatible, message('timeout'), message('timeout', 'node.local'),
            message('connection_failed'), message('closed', 'node.local'), message('closed', '10.0.0.1', 'prompt')];
        context.browserSupport.hostedDirect = 'unsupported';
        reports.push(message('connection_failed'));
        for (const origin of ['loopback', 'other']) {
            context.sitePolicy.directOriginKind = () => origin;
            reports.push(message('closed'));
        }
        assert.equal(new Set(reports).size, reports.length);
        for (const report of reports) assert.ok(report && !report.includes('private-value'));
    });

    it('reports a failed fallback discovery without leaving an active session or a busy prompt', async () => {
        const f = discovery();
        f.context.console = { warn() {} };
        f.state.failLocal = true;
        f.state.peers = result([]);
        f.input.value = f.state.device.device_id;
        await f.context.connectDirect();
        assert.equal(f.conn.status, 'disconnected');
        assert.equal(f.help.hidden, false);
        assert.equal(f.status.hidden, true);
        assert.equal(f.events.at(-1).result, 'failure');
        assert.equal(f.run('directClient'), null);
        assert.equal(f.timers.size, 0);
    });

    it('reconnects after three missed heartbeats and accepts the rebooted calibration counter', async () => {
        const f = connection();
        f.state.events = ['sensing'];
        f.state.sensing = sensingState(false, cycle(45, 'success'));
        await f.connect();
        const client = f.run('directClient');
        const closed = [];
        client.on('close', event => closed.push(event.expected));
        const first = f.state.stream;
        const now = f.context.Date.now;
        const start = now();
        for (let i = 1; i <= 4; i++) {
            f.context.setTimeout(() => first.enqueue(new TextEncoder().encode(': heartbeat\n\n')), 10000);
            await f.nextTimer();
            assert.equal(now() - start, i * 10000);
            assert.equal(client.connected, true);
            assert.equal(f.timers.size, 1);
        }
        f.state.sensing = sensingState(true, cycle(1, 'running', 'boot'));
        await f.nextTimer();
        assert.equal(now() - start, 70000);
        assert.deepEqual(closed, [false]);
        assert.equal(client.connected, false);
        assert.equal(f.conn.status, 'connecting');
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.notEqual(f.state.stream, first);
        assert.equal(f.requests.filter(r => r.resource === 'device').length, 2);
        assert.equal(f.conn.status, 'connected');
        assert.equal(f.context.calibrationActive(), true);
        f.sendEvent('sensing', sensingState(false, cycle(1, 'success', 'boot', 0.79)));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.context.calibrationActive(), false);
        assert.equal(f.context.directResourceSession(client).snapshots.get('sensing').threshold, 0.79);
        client.close();
        assert.deepEqual(closed, [false]);
        assert.equal(f.timers.size, 0);
    });

    it('restarts the stream after a transient outage and rechecks the verified device before accepting events', async () => {
        const f = discovery();
        await f.connect();
        const first = f.state.stream;
        first.close();
        f.state.offline = true;
        await f.nextTimer();
        assert.equal(f.conn.status, 'connecting');
        f.state.offline = false;
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'connected');
        assert.notEqual(f.state.stream, first);
        assert.equal(f.requests.filter(request => request.resource === 'device').length, 2);
        f.sendEvent('device', { ...peer(), label: 'New name' });
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.deviceName, 'New name');
        assert.deepEqual([...f.timers.values()].map(timer => timer.at - f.context.Date.now()), [30000]);
        f.run('directClient.close()');
        assert.equal(f.timers.size, 0);
    });

    for (const reason of ['local_network_denied', 'reconnect_failed']) {
        it(`stops automatic retries and releases the session on ${reason}`, async () => {
            const f = discovery();
            await f.connect();
            f.state.stream.close();
            if (reason === 'local_network_denied') f.state.permission = 'denied';
            else f.state.offline = true;
            const attempts = reason === 'local_network_denied' ? 1 : f.run('DIRECT_RECONNECT_DELAYS_MS.length');
            for (let i = 0; i < attempts; i++) await f.nextTimer();
            assert.equal(f.timers.size, 0);
            assert.equal(f.conn.status, 'disconnected');
            assert.equal(f.run('directClient'), null);
            assert.equal(f.events.at(-1).reason, reason);
            if (reason === 'local_network_denied') assert.equal(f.help.hidden, false);
        });
    }

    it('reconnects to a device that needs most of a minute to come back', async () => {
        const f = discovery();
        await f.connect();
        const start = f.context.Date.now();
        f.state.offline = true;
        f.state.stream.close();
        while (f.context.Date.now() - start < 30000) await f.nextTimer();
        assert.equal(f.conn.status, 'connecting');
        f.state.offline = false;
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'connected');
        assert.equal(f.run('directReconnectAttempt'), 0);
        assert.equal(f.events.some(event => event.name === 'tool_disconnect'), false);
    });

    it('retries at once when the network or page returns, with one attempt in flight', async () => {
        const f = discovery();
        await f.connect();
        const settle = () => new Promise(resolve => setImmediate(resolve));
        const fetchDevice = f.context.fetch;
        let answer, attempts = 0;
        f.context.fetch = (url, options) => {
            if (!url.endsWith('/events')) return fetchDevice(url, options);
            attempts++;
            return new Promise((resolve, reject) => {
                answer = online => online ? resolve(fetchDevice(url, options)) : reject(new Error('Offline'));
            });
        };
        f.context.retryDirectReconnect();
        assert.equal(attempts, 0);
        f.state.stream.close();
        await settle();
        assert.equal(f.conn.status, 'connecting');
        const now = f.context.Date.now();
        for (let i = 0; i < 3; i++) {
            f.context.retryDirectReconnect();
            await settle();
        }
        assert.equal(attempts, 1);
        answer(false);
        await settle();
        // The failed attempt schedules one retry, starting from the shortest delay.
        assert.deepEqual([...f.timers.values()].map(timer => timer.at - now), [f.run('DIRECT_RECONNECT_DELAYS_MS[0]')]);
        f.context.retryDirectReconnect();
        await settle();
        assert.equal(attempts, 2);
        answer(true);
        await settle();
        await settle();
        assert.equal(f.conn.status, 'connected');
        assert.equal(f.context.Date.now(), now);
        f.context.retryDirectReconnect();
        f.state.stream.close();
        await settle();
        f.context.disconnect();
        f.context.retryDirectReconnect();
        await settle();
        assert.equal(attempts, 2);
        assert.equal(f.timers.size, 0);
        assert.equal(f.conn.status, 'disconnected');
    });

    it('does not resurrect a session stopped during a reconnect attempt', async () => {
        const f = discovery();
        await f.connect();
        const fetchDevice = f.context.fetch;
        const pending = Promise.withResolvers();
        f.context.fetch = (url, options) => url.endsWith('/events')
            ? pending.promise.then(() => fetchDevice(url, options)) : fetchDevice(url, options);
        f.state.stream.close();
        await f.nextTimer();
        f.context.disconnect();
        pending.resolve();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'disconnected');
        assert.equal(f.run('directClient'), null);
        assert.equal(f.events.at(-1).reason, 'user');
        assert.equal(f.timers.size, 0);
    });

    it('stops a search that the browser would block, and keeps local HTTP and direct addresses available', async () => {
        const f = discovery();
        const { context, button, input, help, events } = f;
        context.console = { warn() {} };
        context.browserSupport.hostedDirect = 'unsupported';
        context.renderDirectBrowserGuidance();
        assert.equal(button.disabled, true);
        await context.discoverLocalPeers(button);
        context.cancelDirectDiscovery({ clear: true });
        assert.equal(button.disabled, true);
        input.value = 'office';
        await context.connectDirect();
        assert.equal(help.hidden, false);
        assert.deepEqual(events, []);
        assert.deepEqual(f.requests, []);
        // An override in the browser settings can still allow a direct address.
        await f.connect();
        assert.equal(f.conn.status, 'connected');
        context.disconnect();
        for (const [protocol, hostedDirect] of [['http:', 'unsupported'], ['https:', 'unclaimed'], ['https:', 'targeted']]) {
            context.location.protocol = protocol;
            context.browserSupport.hostedDirect = hostedDirect;
            context.renderDirectBrowserGuidance();
            assert.equal(button.disabled, false);
            await context.discoverLocalPeers(button);
            assert.equal(events.at(-1).result, 'success');
        }
    });

    it('resumes Auto-tune through the real reconnection after a device reboot', async () => {
        const f = discovery();
        const nodes = new Map();
        const storage = new Map();
        const original = { detector: 'lightweight', threshold: 0.62,
            traffic_generator_mode: 'ping', csi_sample_spacing: 'half_slot' };
        const sensing = { enabled: true, mode: 'sensing', calibrating: false, ready: true, csi_target_pps: 100,
            calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success', ...original };
        let bootedAt = -3600000, samples = 0, backAt = 0;
        const fetchDevice = f.context.fetch;
        const { now } = f.context.Date;
        const reply = data => ({ ok: true, text: async () => JSON.stringify(data) });
        f.state.sensing = sensing;
        Object.assign(f.context, {
            $: selector => {
                if (!nodes.has(selector)) nodes.set(selector, control({ dataset: {}, removeAttribute() {} }));
                return nodes.get(selector);
            },
            syncCalibrationDialog() {}, stopDiagnosticsPolling() {}, syncDiagnosticsPolling() {},
            localStorage: { getItem: k => storage.get(k) || null, setItem: (k, v) => storage.set(k, v),
                removeItem: k => storage.delete(k) },
            async fetch(url, options) {
                f.state.offline = now() < backAt;
                if (f.state.offline) throw new Error('Offline');
                const resource = new URL(url).pathname.split('/').at(-1);
                if (resource === 'capabilities') {
                    return reply({ protocol_version: '1.0', events: [], resources: ['diagnostics'],
                        features: { csi_sample_spacing: true }, operations: [{ name: 'update_sensing' }] });
                }
                if (resource === 'health') return reply({ uptime_s: Math.floor((now() - bootedAt) / 1000) });
                if (resource === 'diagnostics') {
                    if (!new URL(url).search) return reply({ fields: [{ name: 'csi_occupancy' }] });
                    if (++samples === 40) {
                        // The device keeps its settings, but the cycle counter restarts.
                        bootedAt = now();
                        backAt = now() + 20000;
                        sensing.calibration_id = 0;
                        f.state.stream.close();
                    }
                    return reply({ timestamp_ms: now(), csi_occupancy: sensing.traffic_generator_mode === 'dns' ? 0.95 : 0.7 });
                }
                if (resource === 'sensing' && options.method === 'PATCH') {
                    const data = JSON.parse(options.body);
                    if (data.detector === 'high_accuracy') sensing.threshold = 0.5;
                    if (data.detector === 'lightweight') {
                        Object.assign(sensing, { calibration_id: sensing.calibration_id + 1,
                            calibration_reason: 'settings_change' });
                    }
                    Object.assign(sensing, data);
                }
                return fetchDevice(url, options);
            },
        });
        await f.connect();
        let run;
        const finished = f.run('occupancyComparison').start('compare').then(result => { run = result; });
        for (let i = 0; !run && i < 3000; i++) {
            // Without heartbeats the client would treat the stream as stalled.
            if (f.run('directClient').connected && now() >= backAt) {
                f.state.stream.enqueue(new TextEncoder().encode(': heartbeat\n\n'));
            }
            await f.nextTimer();
            await new Promise(resolve => setImmediate(resolve));
        }
        await finished;
        assert.equal(run.resumes, 1);
        assert.equal(run.complete, true);
        assert.equal(run.winner.traffic_generator_mode, 'dns');
        assert.equal(run.steps.recover, 'done');
        assert.ok(run.rows.every(row => row.samples >= 29));
        for (const [field, value] of Object.entries(original)) assert.equal(sensing[field], value);
        assert.equal(storage.size, 0);
        assert.equal(f.conn.status, 'connected');
    });

    it('abandons a connection when the initial resource refresh fails and lets the user retry', async () => {
        const f = discovery();
        const fetchDevice = f.context.fetch;
        f.context.fetch = (url, options) => url.endsWith('/health')
            ? { ok: false, status: 503, text: async () => '' } : fetchDevice(url, options);
        f.context.console = { warn() {} };
        await f.connect();
        assert.equal(f.conn.status, 'disconnected');
        assert.equal(f.events.at(-1).error_type, 'http_503');
        assert.equal(f.help.hidden, false);
        f.context.fetch = fetchDevice;
        f.run("route = 'tool-raw-csi'");
        let ready = false;
        f.context.window.rawCsiUseConnection = () => { ready = true; };
        await f.connect();
        assert.equal(f.conn.status, 'connected');
        assert.equal(ready, true);
        assert.equal(f.help.hidden, true);
    });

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
            'configure-workspace', 'stop-reconnect', 'monitor-onboarding', 'monitor-workspace', 'connectivity-setup', 'device-edit-connectivity',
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

    it('handles a disconnect before the Breathing fragment is available', () => {
        const { context, conn, setClient, run } = session();
        setClient({ connected: false });
        run("route = 'tool-breathing'");
        conn.status = 'connected';
        runSiteScript('docs/web/assets/js/breathing-tool.js', context);
        context.window.breathingStop = context.breathingStop;
        context.setStatus('connecting');
        assert.equal(conn.status, 'connecting');
    });

    it('stops Breathing on connection loss and refreshes it when Direct returns', () => {
        const { context, conn, setClient, run } = session();
        const changes = [];
        context.window.breathingResize = () => changes.push('refresh');
        context.window.breathingStop = () => changes.push('stop');
        const client = { connected: true };
        setClient(client);
        run("route = 'tool-breathing'");
        conn.status = 'connecting';
        context.setStatus('connected');
        client.connected = false;
        context.setStatus('connecting');
        context.setStatus('disconnected');
        client.connected = true;
        context.setStatus('connected');
        assert.deepEqual(changes, ['refresh', 'stop', 'refresh']);
    });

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
        // An automatic reconnection can be stopped. A first connection has no session to keep.
        assert.equal(element('stop-reconnect').hidden, false);
        conn.mode = null;
        context.renderConnection();
        assert.equal(element('stop-reconnect').hidden, true);
        conn.mode = 'direct';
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
        const { context, add, fields, element, setClient } = session();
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

    const sensingState = (calibrating, overrides = {}) => ({
        enabled: true, mode: 'sensing', detector: 'lightweight', traffic_generator_mode: 'ping',
        threshold: 0.32, calibrating, ready: !calibrating, ...overrides
    });

    function calibrationSession() {
        const f = session();
        const log = [];
        const client = {
            connected: true, capabilities: { events: ['sensing'] },
            async request(method, resource) {
                log.push([method, resource]);
                return method === 'get' ? sensingState(false) : { accepted: true };
            }
        };
        f.setClient(client);
        f.context.errorType = error => error.code;
        const dialog = f.fields['calibration-dialog'] = control({
            open: false, opens: 0,
            showModal() { this.open = true; this.opens++; },
            close() { this.open = false; }
        });
        const delay = f.add('.js-calibration-delay');
        const send = (active, overrides) => f.context.ingestDirectEvent('sensing', sensingState(active, overrides));
        const observed = () => f.events.filter(event => event.name === 'calibration_observed');
        return { ...f, client, log, dialog, delay, send, observed };
    }

    it('reads an active calibration on connect only with sensing events and resets it on stream loss', async () => {
        for (const events of [['motion'], ['motion', 'sensing']]) {
            const f = connection();
            f.state.events = events;
            f.state.sensing = sensingState(true);
            await f.connect();
            assert.equal(f.context.calibrationActive(), events.includes('sensing'));
            f.state.stream.close();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.context.calibrationActive(), false);
            assert.equal(f.run('monitor.calibrating'), false);
            f.state.sensing = sensingState(false);
            await f.nextTimer();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.conn.status, 'connected');
            assert.equal(f.context.calibrationActive(), false);
        }
    });

    for (const phase of ['connect', 'reconnect']) {
        it(`attributes calibration to the verified device when it ends during ${phase}`, async () => {
            const f = connection();
            const observed = [];
            f.context.track = (name, params) => {
                if (name === 'calibration_observed') observed.push({ ...params });
                return true;
            };
            f.state.events = ['sensing'];
            if (phase === 'reconnect') {
                f.state.device = peer({ firmware: '3.2.3' });
                f.state.sensing = sensingState(false);
                await f.connect();
                assert.equal(f.conn.firmwareVersion, '3.2.3');
                f.state.stream.close();
            }
            f.state.device = peer({ firmware: '3.2.4', chip: 'esp32c3' });
            f.state.sensing = sensingState(true);
            f.state.ota = { state: 'idle' };
            const fetchDevice = f.context.fetch;
            f.context.fetch = (url, options) => {
                if (url.endsWith('/ota')) {
                    f.state.sensing = sensingState(false);
                    f.sendEvent('sensing', sensingState(false, { ready: false }));
                    f.sendEvent('sensing', f.state.sensing);
                }
                return fetchDevice(url, options);
            };
            if (phase === 'connect') await f.connect();
            else {
                await f.nextTimer();
                await new Promise(resolve => setImmediate(resolve));
            }
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.conn.status, 'connected');
            assert.deepEqual(observed, [{ threshold: 0.32, detector: 'lightweight', traffic_generator_mode: 'ping',
                firmware_version: '3.2.4', chip: 'esp32c3' }]);
        });
    }

    for (const phase of ['pending identity check', 'verified reconnect', 'delayed lock grant']) {
        it(`keeps Auto-tune recovery tied to its Direct session during a ${phase}`, async () => {
            const f = connection();
            const original = { detector: 'lightweight', threshold: 0.62,
                traffic_generator_mode: 'ping', csi_sample_spacing: 'half_slot' };
            f.state.events = ['sensing'];
            f.state.sensing = sensingState(true, original);
            await f.connect();
            const client = f.run('directClient');
            const api = f.run('occupancyComparison');
            const key = 'espectre.occupancy.restore.' + f.conn.deviceId;
            const storage = new Map([[key, JSON.stringify(original)]]);
            f.context.localStorage = { getItem: k => storage.get(k), removeItem: k => storage.delete(k) };
            const pending = Promise.withResolvers();
            const waitingForLock = phase === 'delayed lock grant';
            const verifying = phase === 'pending identity check';
            if (waitingForLock) {
                f.context.navigator = { locks: { request: (_key, _options, grant) => pending.promise.then(() => grant({})) } };
            }
            const restore = api.start('restore');
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(api.restoring(), !waitingForLock);
            // The first reconnect can finish before the next calibration check.
            f.state.stream.close();
            f.state.sensing = sensingState(false, original);
            if (verifying) {
                f.state.beforeDevice = () => pending.promise;
                f.state.device = peer({ device_id: 'abcdef0123456789' });
            }
            await f.nextTimer();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.run('directClient'), client);
            assert.equal(client.connected, true);
            assert.equal(client.compatible, !verifying);
            const count = f.requests.length;
            if (waitingForLock) pending.resolve();
            else await f.nextTimer();
            const result = await restore;
            if (waitingForLock) assert.equal(result, undefined);
            assert.equal(api.busy(), false);
            assert.equal(storage.get(key), JSON.stringify(original));
            assert.equal(f.requests.length, count);
            if (verifying) {
                const panel = control();
                f.context.$ = selector => selector === '.js-occ-panel' ? panel : control();
                api.sync();
                assert.equal(panel.hidden, true);
                assert.equal(await api.start('restore'), undefined);
                assert.equal(f.requests.length, count);
                pending.resolve();
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(f.conn.status, 'disconnected');
                assert.equal(storage.get(key), JSON.stringify(original));
            } else {
                await api.start('restore');
                assert.equal(storage.has(key), false);
            }
        });
    }

    it('clears calibration state when reconnect fails after reading sensing but before loading OTA', async () => {
        const f = discovery();
        f.state.events = ['sensing'];
        f.state.sensing = sensingState(false);
        await f.connect();
        const fetchDevice = f.context.fetch;
        f.context.fetch = (url, options) => url.endsWith('/ota')
            ? { ok: false, status: 503, text: async () => '' } : fetchDevice(url, options);
        f.state.sensing = sensingState(true);
        f.state.ota = { state: 'idle' };
        f.state.stream.close();
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'connecting');
        assert.equal(f.run('monitor.calibrating'), false);
        assert.equal(f.run('monitor.calibrationTimer'), null);
        f.state.events = ['motion'];
        f.state.ota = null;
        await f.nextTimer();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.conn.status, 'connected');
        assert.equal(f.run('monitor.calibrating'), false);
        assert.deepEqual([...f.timers.values()].map(timer => timer.at - f.context.Date.now()), [30000]);
        f.run('directClient.close()');
        assert.equal(f.timers.size, 0);
    });

    it('shares external and automatic calibration across routes, allows hiding, and observes each end once', async () => {
        const { send, dialog, context, conn, observed, run, timers, client } = calibrationSession();
        Object.assign(conn, { firmwareVersion: '3.2.3', chip: 'ESP32S3' });
        send(false);
        send(true);
        assert.ok(dialog.open);
        context.hideCalibrationDialog(true);
        run("route = 'tool-monitor'");
        send(true);
        assert.equal(dialog.open, false);
        assert.equal(dialog.opens, 1);
        assert.equal(timers.size, 1);
        context.hideCalibrationDialog(false);
        assert.ok(dialog.open);
        const earlier = Promise.withResolvers();
        client.request = () => earlier.promise;
        const read = context.readSensing(client);
        send(false, { threshold: 0.42 });
        earlier.resolve(sensingState(true));
        assert.equal((await read).threshold, 0.42);
        send(false, { threshold: 0.55 });
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        assert.deepEqual(observed(), [{ name: 'calibration_observed', threshold: 0.42,
            detector: 'lightweight', traffic_generator_mode: 'ping', firmware_version: '3.2.3', chip: 'esp32s3' }]);
        send(true);
        assert.ok(dialog.open);
        send(false);
        assert.equal(observed().length, 2);
    });

    function sensingEditor() {
        const f = calibrationSession();
        const { fields, context, client, send } = f;
        const initial = { threshold: 0.32, motion_on_hits: 4, motion_off_hits: 3 };
        const latest = { threshold: 0.53, motion_on_hits: 7, motion_off_hits: 6 };
        const writes = [];
        for (const id of ['sense-raw-target', 'sense-raw-target-manual', 'sense-raw-target-refresh']) {
            fields[id] = control();
        }
        for (const id of ['sense-threshold', 'sense-motion-on', 'sense-motion-off']) {
            const input = fields[id];
            input.tagName = 'INPUT';
            Object.defineProperty(input, 'valueAsNumber', {
                get() { return this.value === '' ? NaN : Number(this.value); }
            });
        }
        context.window.addEventListener = () => {};
        context.monitorInit();
        client.request = async (method, resource, data) => {
            if (method === 'get') return sensingState(false, latest);
            writes.push({ ...data });
            return { accepted: true };
        };
        send(false, initial);
        const focus = input => {
            context.document.activeElement = input;
            input.dispatchEvent(new Event('focus'));
        };
        const blur = input => {
            context.document.activeElement = null;
            input.dispatchEvent(new Event('blur'));
        };
        return { ...f, initial, latest, writes, focus, blur };
    }

    for (const [id, field, draft] of [
        ['sense-threshold', 'threshold', 0.76], ['sense-motion-on', 'motion_on_hits', 9], ['sense-motion-off', 'motion_off_hits', 8]
    ]) {
        it(`keeps ${field} focused through sensing events and both calibration timers, then applies the latest valid value on blur`, async () => {
            for (const source of ['event', 'recheck', 'readiness']) {
                const { fields, context, initial, latest, writes, focus, blur, send, nextTimer, conn } = sensingEditor();
                const input = fields[id];
                focus(input);
                send(true, { threshold: 0.46, motion_on_hits: 5, motion_off_hits: 5 });
                if (source === 'readiness') send(false, { ...initial, ready: false });
                if (source === 'event') send(false, latest);
                else await nextTimer();
                send(false, { threshold: -1, motion_on_hits: 0, motion_off_hits: 0 });
                context.ingestDirectEvent('motion', { score: 0.1, state: 'idle' });
                assert.equal(Number(input.value), initial[field]);
                blur(input);
                assert.equal(Number(input.value), latest[field]);
                assert.equal(conn.threshold, latest.threshold);
                assert.deepEqual(writes, []);
            }
        });

        it(`preserves a ${field} draft and commits it once across a calibration update`, async () => {
            for (const source of ['event', 'recheck', 'readiness']) {
                const { fields, latest, writes, focus, blur, send, nextTimer, conn } = sensingEditor();
                const input = fields[id];
                focus(input);
                input.value = String(draft);
                input.dispatchEvent(new Event('input'));
                send(true);
                if (source === 'readiness') send(false, { ready: false });
                if (source === 'event') send(false, latest);
                else await nextTimer();
                assert.equal(Number(input.value), draft);
                input.dispatchEvent(new Event('change'));
                input.dispatchEvent(new Event('change'));
                blur(input);
                assert.equal(Number(input.value), draft);
                assert.equal(conn.threshold, field === 'threshold' ? draft : latest.threshold);
                assert.deepEqual(writes, [field === 'threshold' ? { threshold: draft } : {
                    motion_on_hits: latest.motion_on_hits, motion_off_hits: latest.motion_off_hits, [field]: draft
                }]);
            }
        });
    }

    it('keeps the other motion count draft out of a rapid pair of changes', async () => {
        const { fields, writes, focus, blur, send, latest } = sensingEditor();
        const on = fields['sense-motion-on'];
        const off = fields['sense-motion-off'];
        focus(on);
        on.value = '9';
        send(false, { motion_on_hits: 5, motion_off_hits: 3 });
        blur(on);
        focus(off);
        off.value = '8';
        on.dispatchEvent(new Event('change'));
        send(false, { ...latest, motion_on_hits: 9 });
        off.dispatchEvent(new Event('change'));
        blur(off);
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(writes, [{ motion_on_hits: 9, motion_off_hits: 3 }, { motion_on_hits: 9, motion_off_hits: 8 }]);
        assert.equal(Number(off.value), 8);
    });

    it('preserves a number returned to its original value by a second explicit change before blur', async () => {
        const { fields, writes, focus, blur, send, initial, latest } = sensingEditor();
        const on = fields['sense-motion-on'];
        focus(on);
        on.value = '9';
        on.dispatchEvent(new Event('change'));
        send(false, latest);
        on.value = initial.motion_on_hits;
        on.dispatchEvent(new Event('change'));
        blur(on);
        assert.equal(Number(on.value), initial.motion_on_hits);
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(writes, [{ motion_on_hits: 9, motion_off_hits: 3 }, { motion_on_hits: 4, motion_off_hits: 6 }]);
    });

    function pendingMotionCounts({ delayReads = false } = {}) {
        const f = sensingEditor();
        const pending = [];
        const reads = [];
        const methods = [];
        const pair = () => ['on', 'off'].map(key => Number(f.fields['sense-motion-' + key].value));
        const edit = (key, value) => {
            const input = f.fields['sense-motion-' + key];
            f.focus(input);
            input.value = String(value);
            input.dispatchEvent(new Event('input'));
            return () => {
                input.dispatchEvent(new Event('change'));
                f.blur(input);
            };
        };
        f.client.request = async (method, resource, data) => {
            methods.push(method);
            if (method === 'get') {
                if (!delayReads) return sensingState(false, f.latest);
                const read = Promise.withResolvers();
                reads.push(read);
                return read.promise;
            }
            f.writes.push({ ...data });
            const ack = Promise.withResolvers();
            pending.push(ack);
            return ack.promise;
        };
        const settle = async (index, error) => {
            if (error) pending[index].reject(error);
            else pending[index].resolve({ accepted: true });
            await new Promise(resolve => setImmediate(resolve));
        };
        return { ...f, edit, pair, settle, methods, reads };
    }

    for (const first of ['on', 'off']) {
        it('serializes paired writes despite late motion events after editing ' + first + ' first', async () => {
            const { edit, pair, send, writes, initial, settle, latest } = pendingMotionCounts();
            const partial = { motion_on_hits: first === 'on' ? 9 : 4, motion_off_hits: first === 'on' ? 3 : 8 };
            const final = { motion_on_hits: 9, motion_off_hits: 8 };
            edit(first, first === 'on' ? 9 : 8)();
            const commit = first === 'on' ? edit('off', 8) : edit('on', 9);
            send(false, initial);
            assert.deepEqual(pair(), [9, 8]);
            commit();
            assert.deepEqual(writes, [partial]);
            await settle(0);
            assert.deepEqual(writes, [partial, final]);
            send(false, partial);
            assert.deepEqual(pair(), [9, 8]);
            send(false, final);
            await settle(1);
            send(false, latest);
            assert.deepEqual(pair(), [7, 6]);
        });
    }

    it('keeps the last explicit count when more edits arrive before the first write finishes', async () => {
        const { edit, pair, send, writes, initial, settle } = pendingMotionCounts();
        edit('on', 9)();
        edit('off', 8)();
        edit('on', 12)();
        send(false, initial);
        assert.deepEqual(pair(), [12, 8]);
        await settle(0);
        assert.deepEqual(writes, [{ motion_on_hits: 9, motion_off_hits: 3 }, { motion_on_hits: 12, motion_off_hits: 8 }]);
        send(false, writes[1]);
        await settle(1);
        assert.deepEqual(pair(), [12, 8]);
    });

    for (const timing of ['before conflict', 'before acknowledgement', 'after acknowledgement']) {
        it('merges a motion edit made ' + timing + ' when another controller overtakes the save', async () => {
            for (const first of ['on', 'off']) {
                for (const echo of [false, true]) {
                    const { edit, pair, send, writes, reads, latest, settle } = pendingMotionCounts({ delayReads: true });
                    const next = () => edit(first === 'on' ? 'off' : 'on', 8)();
                    edit(first, 9)();
                    if (echo) send(false, writes[0]);
                    if (timing === 'before conflict') next();
                    send(false, { motion_on_hits: 5, motion_off_hits: 5 });
                    if (timing === 'before acknowledgement') next();
                    assert.equal(reads.length, 0);
                    await settle(0);
                    if (timing === 'after acknowledgement') next();
                    assert.equal(reads.length, 1);
                    assert.equal(writes.length, 1);
                    reads[0].resolve(sensingState(false, latest));
                    await new Promise(resolve => setImmediate(resolve));
                    const [on, off] = first === 'on' ? [7, 8] : [8, 6];
                    assert.deepEqual(pair(), [on, off]);
                    assert.deepEqual(writes.slice(1), [{ motion_on_hits: on, motion_off_hits: off }]);
                    await settle(1);
                }
            }
        });
    }

    it('merges queued intent with the verified pair for every ordering of edit, echo, and conflict', async () => {
        for (const first of ['on', 'off']) {
            for (const second of ['on', 'off']) {
                for (const when of ['before event', 'before ACK', 'after ACK']) {
                    for (const echo of [false, true]) {
                        for (const external of [false, true]) {
                            const f = pendingMotionCounts({ delayReads: true });
                            f.edit(first, 9)();
                            const saved = f.writes[0];
                            const device = external ? f.latest : saved;
                            const next = () => f.edit(second, 12)();
                            if (echo) f.send(false, saved);
                            if (when === 'before event') next();
                            f.send(false, { motion_on_hits: 5, motion_off_hits: 5 });
                            if (when === 'before ACK') next();
                            await f.settle(0);
                            if (when === 'after ACK') next();

                            const trace = JSON.stringify({ first, second, when, echo, external });
                            assert.equal(f.writes.length, 1, trace);
                            assert.equal(f.reads.length, 1, trace);
                            f.reads[0].resolve(sensingState(false, device));
                            await new Promise(resolve => setImmediate(resolve));
                            const expected = { motion_on_hits: device.motion_on_hits, motion_off_hits: device.motion_off_hits };
                            expected['motion_' + second + '_hits'] = 12;
                            assert.deepEqual(f.writes.slice(1), [expected], trace);
                            f.send(false, expected);
                            await f.settle(1);
                            assert.deepEqual(f.pair(), [expected.motion_on_hits, expected.motion_off_hits], trace);
                        }
                    }
                }
            }
        }
    });

    it('checks a return to the original counts after seeing the pending pair on the stream', async () => {
        const { edit, pair, send, writes, reads, initial, settle } = pendingMotionCounts({ delayReads: true });
        edit('on', 9)();
        send(false, writes[0]);
        send(false, initial);
        await settle(0);
        assert.equal(reads.length, 1);
        reads[0].resolve(sensingState(false, initial));
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(pair(), [4, 3]);
        edit('off', 8)();
        assert.deepEqual(writes[1], { motion_on_hits: 4, motion_off_hits: 8 });
        await settle(1);
    });

    it('checks a conflicting live pair received after acknowledgement before reusing a count', async () => {
        const { edit, pair, send, writes, initial, settle, latest, methods } = pendingMotionCounts();
        edit('on', 9)();
        await settle(0);
        const commit = edit('off', 8);
        Object.assign(latest, writes[0]);
        send(false, initial);
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(methods, ['patch', 'get']);
        assert.deepEqual(pair(), [9, 8]);
        commit();
        assert.deepEqual(writes[1], { motion_on_hits: 9, motion_off_hits: 8 });
        await settle(1);
        send(false, writes[1]);
        assert.deepEqual(methods, ['patch', 'get', 'patch']);
    });

    it('submits the next motion count even if the previous write event never arrives', async () => {
        const { edit, pair, send, writes, settle } = pendingMotionCounts();
        edit('off', 8)();
        await settle(0);
        edit('on', 9)();
        assert.deepEqual(writes, [{ motion_on_hits: 4, motion_off_hits: 8 }, { motion_on_hits: 9, motion_off_hits: 8 }]);
        send(false, writes[0]);
        assert.deepEqual(pair(), [9, 8]);
        await settle(1);
        send(false, writes[1]);
        assert.deepEqual(pair(), [9, 8]);
    });

    it('accepts a confirmed external change if the motion write event never arrived', async () => {
        const { edit, pair, send, writes, settle, latest } = pendingMotionCounts();
        edit('on', 9)();
        await settle(0);
        send(false, latest);
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(pair(), [7, 6]);
        edit('off', 8)();
        assert.deepEqual(writes[1], { motion_on_hits: 7, motion_off_hits: 8 });
        await settle(1);
    });

    it('reloads motion counts on a rejected write without replaying it in a queued change', async () => {
        const { edit, pair, methods, writes, settle, send, latest } = pendingMotionCounts();
        edit('on', 9)();
        edit('off', 8)();
        await settle(0, new Error('Rejected'));
        assert.deepEqual(methods, ['patch', 'get']);
        assert.deepEqual(pair(), [7, 6]);
        edit('off', 5)();
        assert.deepEqual(writes[1], { motion_on_hits: 7, motion_off_hits: 5 });
        send(false, { ...latest, motion_off_hits: 5 });
        await settle(1);
    });

    for (const reason of ['rejection', 'conflicting event']) {
        it('merges only later motion edits with the verified counts after a ' + reason, async () => {
            for (const first of ['on', 'off']) {
                const { edit, pair, send, writes, initial, settle, latest, reads } = pendingMotionCounts({ delayReads: true });
                edit(first, 9)();
                const commit = edit(first === 'on' ? 'off' : 'on', 8);
                await settle(0, reason === 'rejection' ? new Error('Rejected') : undefined);
                if (reason === 'conflicting event') send(false, initial);
                assert.equal(reads.length, 1);
                commit();
                assert.equal(writes.length, 1);
                reads[0].resolve(sensingState(false, latest));
                await new Promise(resolve => setImmediate(resolve));
                const [on, off] = first === 'on' ? [7, 8] : [8, 6];
                assert.deepEqual(pair(), [on, off]);
                assert.deepEqual(writes.slice(1), [{ motion_on_hits: on, motion_off_hits: off }]);
                await settle(1);
            }
        });
    }

    it('keeps a second late motion event out of the next write while confirming the counts', async () => {
        const { edit, pair, reads, send, writes, initial, settle } = pendingMotionCounts({ delayReads: true });
        edit('on', 9)();
        await settle(0);
        send(false, initial);
        const commit = edit('off', 8);
        send(false, initial);
        assert.deepEqual(pair(), [9, 8]);
        commit();
        reads[0].resolve(sensingState(false, initial));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(reads.length, 2);
        assert.equal(writes.length, 1);
        reads[1].resolve(sensingState(false, writes[0]));
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(writes[1], { motion_on_hits: 9, motion_off_hits: 8 });
        await settle(1);
    });

    it('discards pending motion edits if the client reconnects during the confirmation read', async () => {
        const { context, client, edit, pair, reads, send, initial, latest, methods, settle } = pendingMotionCounts({ delayReads: true });
        edit('on', 9)();
        await settle(0, new Error('Rejected'));
        edit('off', 8)();
        context.forgetDirectResources(client);
        send(false, latest);
        reads[0].resolve(sensingState(false, initial));
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(pair(), [7, 6]);
        assert.deepEqual(methods, ['patch', 'get']);
    });

    it('uses the verified partner for motion edits even if the rejected field was cleared', async () => {
        const { reads, edit, writes, settle, latest, pair } = pendingMotionCounts({ delayReads: true });
        edit('on', 9)();
        await settle(0, new Error('Rejected'));
        edit('on', '')();
        edit('off', 8)();
        assert.equal(writes.length, 1);
        reads[0].resolve(sensingState(false, latest));
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(writes[1], { motion_on_hits: 7, motion_off_hits: 8 });
        assert.deepEqual(pair(), [7, 8]);
        await settle(1);
    });

    it('retries the motion read after a failed recovery before using the paired field again', async () => {
        for (const failure of ['offline', 'incomplete']) {
            const { reads, edit, writes, settle, latest } = pendingMotionCounts({ delayReads: true });
            edit('on', 9)();
            await settle(0, new Error('Rejected'));
            if (failure === 'offline') reads[0].reject(new Error('Offline'));
            else reads[0].resolve(sensingState(false, { motion_off_hits: 3 }));
            await new Promise(resolve => setImmediate(resolve));
            edit('off', 8)();
            assert.equal(reads.length, 2);
            assert.equal(writes.length, 1);
            reads[1].resolve(sensingState(false, latest));
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(writes[1], { motion_on_hits: 7, motion_off_hits: 8 });
            await settle(1);
        }
    });

    it('applies the verified count on blur after submitting a focused field', async () => {
        for (const rejected of [false, true]) {
            const { fields, focus, blur, edit, pair, writes, send, settle, latest } = pendingMotionCounts();
            const input = fields['sense-motion-on'];
            focus(input);
            input.value = '9';
            input.dispatchEvent(new Event('change'));
            if (!rejected) send(false, writes[0]);
            await settle(0, rejected ? new Error('Rejected') : undefined);
            if (!rejected) send(false, latest);
            assert.equal(Number(input.value), 9);
            blur(input);
            assert.deepEqual(pair(), [7, 6]);
            edit('off', 8)();
            assert.deepEqual(writes[1], { motion_on_hits: 7, motion_off_hits: 8 });
            await settle(1);
        }
    });

    for (const timing of ['before acknowledgement', 'during verification', 'after verification']) {
        it('reconciles an in-flight threshold conflict on blur ' + timing, async () => {
            for (const confirmed of [0.81, 0.74]) {
                const { fields, focus, blur, send, writes, reads, initial, settle, conn } = pendingMotionCounts({ delayReads: true });
                const input = fields['sense-threshold'];
                focus(input);
                input.value = '0.81';
                input.dispatchEvent(new Event('change'));
                send(false, initial);
                if (timing === 'before acknowledgement') blur(input);
                assert.equal(Number(input.value), 0.81);
                assert.equal(reads.length, 0);
                await settle(0);
                assert.equal(reads.length, 1);
                if (timing === 'during verification') blur(input);
                assert.equal(Number(input.value), 0.81);
                reads[0].resolve(sensingState(false, { threshold: confirmed }));
                await new Promise(resolve => setImmediate(resolve));
                if (timing === 'after verification') {
                    assert.equal(Number(input.value), 0.81);
                    blur(input);
                }
                assert.equal(Number(input.value), confirmed);
                assert.equal(conn.threshold, confirmed);
                assert.deepEqual(writes, [{ threshold: 0.81 }]);
            }
        });
    }

    for (const echo of [true, false]) {
        it('confirms a threshold after a motion count PATCH interrupts verification, echo ' + echo, async () => {
            const { fields, focus, blur, send, reads, settle, conn, edit, writes } = pendingMotionCounts({ delayReads: true });
            const input = fields['sense-threshold'];
            focus(input);
            input.value = '0.81';
            input.dispatchEvent(new Event('change'));
            blur(input);
            send(false, { threshold: 0.73, motion_on_hits: 4, motion_off_hits: 3 });
            await settle(0);
            assert.equal(reads.length, 1);
            edit('on', 8)();
            const device = sensingState(false, { threshold: 0.73, motion_on_hits: 8, motion_off_hits: 3 });
            if (echo) send(false, device);
            reads[0].resolve(sensingState(false, { threshold: 0.66 }));
            await settle(1);
            assert.equal(reads.length, 2);
            reads[1].resolve(device);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(conn.threshold, 0.73);
            assert.equal(Number(input.value), 0.73);
            assert.deepEqual(writes, [{ threshold: 0.81 }, { motion_on_hits: 8, motion_off_hits: 3 }]);
        });
    }

    it('keeps late events out of a threshold check interrupted by another update', async () => {
        for (const result of ['verified', 'failed', 'reconnected', 'new edit']) {
            const { fields, focus, blur, client, context, send, writes, reads, settle, initial, conn } = pendingMotionCounts({ delayReads: true });
            const input = fields['sense-threshold'];
            focus(input);
            input.value = '0.81';
            input.dispatchEvent(new Event('change'));
            send(false, initial);
            await settle(0);
            send(false, initial);
            blur(input);
            assert.equal(Number(input.value), 0.81);
            assert.equal(conn.threshold, 0.81);
            reads[0].resolve(sensingState(false, initial));
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(reads.length, 2);
            if (result === 'reconnected') {
                context.forgetDirectResources(client);
                send(false, { threshold: 0.53 });
            }
            if (result === 'new edit') {
                focus(input);
                input.value = '0.78';
                input.dispatchEvent(new Event('change'));
                blur(input);
                await settle(1);
            }
            if (result === 'failed') reads[1].reject(new Error('Offline'));
            else reads[1].resolve(sensingState(false, { threshold: 0.74 }));
            await new Promise(resolve => setImmediate(resolve));
            const expected = { verified: 0.74, failed: 0.81, reconnected: 0.53, 'new edit': 0.78 };
            assert.equal(Number(input.value), expected[result]);
            assert.equal(conn.threshold, expected[result]);
            assert.equal(writes.length, result === 'new edit' ? 2 : 1);
            send(false, { threshold: 0.44 });
            assert.equal(Number(input.value), 0.44);
        }
    });

    it('abandons pending threshold conflicts on a new edit, matching echo, or reconnect', async () => {
        for (const action of ['new edit', 'matching echo', 'reconnect']) {
            const { fields, focus, blur, client, context, send, reads, settle, initial } = pendingMotionCounts({ delayReads: true });
            const input = fields['sense-threshold'];
            focus(input);
            input.value = '0.81';
            input.dispatchEvent(new Event('change'));
            send(false, initial);
            if (action === 'new edit') {
                input.value = '0.78';
                input.dispatchEvent(new Event('change'));
                await settle(1);
            } else if (action === 'reconnect') {
                context.forgetDirectResources(client);
                send(false, { threshold: 0.53 });
            } else send(false, { threshold: 0.81 });
            await settle(0);
            blur(input);
            assert.equal(reads.length, 0);
            assert.equal(Number(input.value), action === 'new edit' ? 0.78 : action === 'reconnect' ? 0.53 : 0.81);
        }
    });

    it('applies a subsequent calibration on blur after a focused threshold edit', async () => {
        const { fields, focus, blur, send, conn, observed, writes } = sensingEditor();
        const input = fields['sense-threshold'];
        focus(input);
        input.value = '0.81';
        input.dispatchEvent(new Event('change'));
        send(false, { threshold: 0.81 });
        await new Promise(resolve => setImmediate(resolve));
        send(true, { threshold: 0.81 });
        send(false, { threshold: 0.74 });
        assert.equal(Number(input.value), 0.81);
        blur(input);
        assert.equal(Number(input.value), 0.74);
        assert.equal(conn.threshold, 0.74);
        assert.deepEqual(observed().map(event => event.threshold), [0.74]);
        assert.deepEqual(writes, [{ threshold: 0.81 }]);
    });

    it('discards queued motion counts and late completions after reconnecting to the same client', async () => {
        for (const error of [undefined, new Error('Disconnected')]) {
            const { edit, pair, methods, client, context, send, latest, settle } = pendingMotionCounts();
            edit('on', 9)();
            edit('off', 8)();
            context.forgetDirectResources(client);
            send(false, latest);
            await settle(0, error);
            assert.deepEqual(methods, ['patch']);
            assert.deepEqual(pair(), [7, 6]);
        }
    });

    it('defers only readings from the current device session', () => {
        const { context, client, fields, focus, blur, send, writes, initial, latest } = sensingEditor();
        const input = fields['sense-threshold'];
        focus(input);
        send(false, latest);
        context.forgetDirectResources(client);
        blur(input);
        assert.equal(Number(input.value), initial.threshold);
        assert.deepEqual(writes, []);
    });

    it('never sends a focused draft to a new device session', () => {
        const { client, context, fields, writes, send, focus, blur, latest } = sensingEditor();
        const input = fields['sense-threshold'];
        focus(input);
        input.value = '0.89';
        context.forgetDirectResources(client);
        send(false, latest);
        input.dispatchEvent(new Event('change'));
        blur(input);
        assert.deepEqual(writes, []);
        assert.equal(Number(input.value), latest.threshold);
    });

    it('keeps a threshold draft focused when calibration starts or changes traffic source', () => {
        for (const restart of [false, true]) {
            const { context, client, fields, send, dialog } = calibrationSession();
            const input = fields['sense-threshold'];
            const writes = [];
            client.request = async (method, resource, data) => {
                writes.push({ method, resource, ...data });
                return { accepted: true };
            };
            context.bindThresholdControls();
            const show = dialog.showModal.bind(dialog);
            dialog.showModal = () => {
                // Native dialog focus commits a changed number input on blur.
                const editing = context.document.activeElement === input;
                context.document.activeElement = dialog;
                if (editing) input.dispatchEvent(new Event('change'));
                show();
            };
            send(restart);
            if (restart) context.hideCalibrationDialog(true);
            Object.assign(input, { tagName: 'INPUT', type: 'number', value: '0', valueAsNumber: 0 });
            context.document.activeElement = input;
            send(true, { traffic_generator_mode: 'dns' });
            assert.deepEqual(writes, []);
            assert.equal(context.document.activeElement, input);
            assert.equal(input.value, '0');
            assert.equal(dialog.open, false);
            assert.ok(context.currentCalibration());

            input.valueAsNumber = 0.3;
            context.document.activeElement = null;
            input.dispatchEvent(new Event('change'));
            assert.deepEqual(writes, [{ method: 'patch', resource: 'sensing', threshold: 0.3 }]);
            context.hideCalibrationDialog(false);
            assert.ok(dialog.open);
        }
    });

    it('focuses the pending calibration reminder after closing the OTA dialog', () => {
        const { context, dialog, add, send } = calibrationSession();
        const { document } = context;
        const ota = add('.js-ota-modal', control({ parentElement: document.body, hidden: false }));
        const hide = add('.js-calibration-hide');
        context.HTMLElement = EventTarget;
        document.body.append(ota, dialog);
        document.querySelectorAll = selector => selector === '.modal-backdrop' ? [ota]
            : document.body.children.filter(node => node.dataset.modalInert === 'true');
        dialog.showModal = () => {
            dialog.open = true;
            if (!dialog.inert) document.activeElement = hide;
        };
        context.syncModalOpenState();
        send(true);
        assert.equal(dialog.open, false);
        context.otaClose();
        assert.ok(dialog.open);
        assert.equal(document.activeElement, hide);
    });

    it('restarts the calibration reminder, timeout, and threshold observation on an active traffic source change', async () => {
        for (const [initial, changed] of [
            [{ traffic_generator_mode: 'ping' }, { traffic_generator_mode: 'dns' }],
            [{ traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: 'auto' },
                { traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: '02:11:22:33:44:55' }]
        ]) {
            const { context, send, dialog, delay, client, nextTimer, timers, observed } = calibrationSession();
            send(true, initial);
            client.request = async method => method === 'get' ? sensingState(true, initial) : { accepted: true };
            await nextTimer();
            assert.ok(dialog.open && !delay.hidden);
            context.hideCalibrationDialog(true);
            await context.runSensingCommand({ command: 'update_sensing', threshold: 0.81 });
            const deadline = [...timers.values()][0].at;
            context.setTimeout(() => {}, 1);
            await nextTimer();
            send(true, changed);
            assert.ok(dialog.open && delay.hidden);
            assert.equal(dialog.opens, 2);
            assert.deepEqual([...timers.values()].map(timer => timer.at), [deadline + 1]);
            assert.deepEqual(observed(), []);
            send(false, { ...changed, ready: false, threshold: 0.44 });
            send(false, { ...changed, threshold: 0.44 });
            assert.deepEqual(observed().map(e => [e.traffic_generator_mode, e.threshold]),
                [[changed.traffic_generator_mode, 0.44]]);
        }
    });

    it('keeps a hidden calibration dismissed across duplicate events, readiness changes, and unused raw targets', () => {
        const { context, send, dialog, timers, observed } = calibrationSession();
        const initial = { traffic_generator_mode: 'ping', traffic_generator_target_mac: 'auto' };
        send(true, initial);
        context.hideCalibrationDialog(true);
        const [check] = timers.keys();
        send(true, initial);
        send(true, { ...initial, ready: true });
        send(true, { ...initial, traffic_generator_target_mac: '02:11:22:33:44:55' });
        assert.equal(dialog.open, false);
        assert.equal(dialog.opens, 1);
        assert.deepEqual([...timers.keys()], [check]);
        assert.deepEqual(observed(), []);
    });

    it('keeps other dialogs in front and excludes interrupted, invalid, and restoration observations', () => {
        const { send, dialog, context, add, observed, run } = calibrationSession();
        const tune = add('.js-occ-dialog', { open: true });
        run('occupancyComparison.restoring = () => true');
        send(true);
        assert.equal(dialog.open, false);
        tune.open = false;
        run('occupancyComparison.restoring = () => false');
        context.syncCalibrationDialog();
        assert.ok(dialog.open);
        send(false);
        context.document.body.classList.toggle('modal-open', true);
        for (const change of [{ enabled: false }, { mode: 'csi_collection' }, { detector: 'high_accuracy' },
            { threshold: null }, { threshold: -0.1 }, { threshold: 1.1 }]) {
            send(true);
            assert.equal(dialog.open, false);
            send(false, change);
        }
        assert.equal(observed().length, 0);
    });

    it('closes the reminder on idle and counts the same Lightweight threshold once when ready', () => {
        const { send, observed, dialog, timers, context } = calibrationSession();
        send(true);
        send(false, { ready: false, threshold: 0.39 });
        assert.equal(dialog.open, false);
        assert.equal(context.calibrationActive(), false);
        assert.equal(timers.size, 1);
        const [check] = timers.keys();
        assert.deepEqual(observed(), []);
        send(false, { ready: false, threshold: 0.39 });
        assert.deepEqual([...timers.keys()], [check]);
        send(false, { threshold: 0.39 });
        send(false, { threshold: 0.39 });
        assert.equal(timers.size, 0);
        assert.deepEqual(observed().map(e => e.threshold), [0.39]);
    });

    it('recovers a lost Lightweight ready event with one delayed sensing read and no busy state', async () => {
        const { send, observed, context, dialog, log, nextTimer, timers } = calibrationSession();
        send(true);
        send(false, { ready: false });
        assert.equal(dialog.open, false);
        assert.equal(context.calibrationActive(), false);
        assert.deepEqual(log, []);
        await nextTimer();
        assert.deepEqual(log, [['get', 'sensing']]);
        assert.deepEqual(observed().map(e => e.threshold), [0.32]);
        send(false);
        assert.equal(observed().length, 1);
        assert.equal(timers.size, 0);
    });

    it('refreshes sensing controls when the ready check discovers a missed detector change', async () => {
        for (const overlap of [false, true]) {
            const { client, context, conn, fields, send, observed, nextTimer, timers } = calibrationSession();
            send(true);
            send(false, { ready: false });
            const earlier = Promise.withResolvers();
            const methods = [];
            client.request = async method => {
                methods.push(method);
                if (overlap && methods.length === 1) return earlier.promise;
                return sensingState(false, { detector: 'high_accuracy', threshold: 0.7, traffic_generator_mode: 'dns' });
            };
            const start = overlap && context.beginCalibration();
            await nextTimer();
            earlier.resolve(sensingState(false));
            await start;
            assert.deepEqual(methods, overlap ? ['get', 'get'] : ['get']);
            assert.equal(fields['sense-detector'].value, 'high_accuracy');
            assert.equal(fields['sense-generator-mode'].value, 'dns');
            assert.equal(Number(fields['sense-threshold'].value), 0.7);
            assert.equal(conn.threshold, 0.7);
            assert.equal(context.calibrationActive(), false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed(), []);
        }
    });

    for (const [field, input, value] of [
        ['threshold', 'sense-threshold', 0.76],
        ['detector', 'sense-detector', 'high_accuracy'],
        ['traffic_generator_mode', 'sense-generator-mode', 'dns'],
        ['csi_sample_spacing', 'sense-sample-spacing', 'distinct'],
        ['motion_on_hits', 'sense-motion-on', 6]
    ]) {
        it('ignores a delayed sensing response across a write to ' + field, async () => {
            for (const active of [false, true]) {
                for (const order of ['read first', 'ack first', 'event first']) {
                    const { client, context, conn, fields, send, nextTimer, observed, timers } = calibrationSession();
                    const before = { motion_on_hits: 4, motion_off_hits: 3, csi_sample_spacing: 'half_slot' };
                    const read = Promise.withResolvers(), ack = Promise.withResolvers();
                    const methods = [];
                    client.request = async method => {
                        methods.push(method);
                        return method === 'get' ? read.promise : ack.promise;
                    };
                    send(true, before);
                    if (!active) send(false, { ...before, ready: false });
                    await nextTimer();
                    const update = field === 'motion_on_hits' ? { motion_on_hits: value, motion_off_hits: 3 } : { [field]: value };
                    fields[input].value = String(value);
                    if (field === 'threshold') context.commitThreshold({ valueAsNumber: value });
                    else void context.runSensingCommand({ command: 'update_sensing', ...update });
                    if (order === 'event first') send(active, { ...before, ...update });
                    if (order === 'ack first') ack.resolve({ accepted: true });
                    await new Promise(resolve => setImmediate(resolve));
                    read.resolve(sensingState(false, before));
                    await new Promise(resolve => setImmediate(resolve));
                    assert.equal(String(fields[input].value), String(value), order);
                    if (field === 'threshold') assert.equal(conn.threshold, value);
                    assert.deepEqual(methods, ['get', 'patch']);
                    // A valid ready event can still confirm an unchanged threshold
                    // when only spacing or motion counts were edited.
                    const confirmed = !active && order === 'event first'
                        && ['csi_sample_spacing', 'motion_on_hits'].includes(field);
                    assert.deepEqual(observed().map(event => event.threshold), confirmed ? [0.32] : []);
                    if (active && order !== 'event first') {
                        assert.ok(context.calibrationActive());
                        assert.equal(timers.size, 1);
                    }
                    ack.resolve({ accepted: true });
                }
            }
        });
    }

    for (const timing of ['during POST', 'after acceptance', 'during threshold write']) {
        it('excludes a manual threshold set before the first active snapshot ' + timing, async () => {
            const { client, context, send, nextTimer, observed, dialog, timers } = calibrationSession();
            const started = Promise.withResolvers(), accepted = Promise.withResolvers();
            let state = sensingState(false, { threshold: 0.62 });
            client.request = async (method, resource, data) => {
                if (method === 'get') return { ...state };
                if (method === 'post') {
                    state = sensingState(true, { threshold: 0.62 });
                    started.resolve();
                    return accepted.promise;
                }
                assert.equal(data.threshold, 0.81);
                if (timing === 'during threshold write') send(true, { threshold: data.threshold });
                return { accepted: true };
            };
            const start = timing === 'during threshold write' ? null : context.beginCalibration();
            if (start) await started.promise;
            if (timing === 'after acceptance') {
                accepted.resolve({ accepted: true });
                await start;
            }
            context.commitThreshold({ valueAsNumber: 0.81 });
            state = sensingState(true, { threshold: 0.81 });
            if (timing === 'during POST') {
                accepted.resolve({ accepted: true });
                await start;
            }
            if (start) await nextTimer();
            assert.ok(dialog.open);
            send(true, state);
            send(false, { threshold: 0.81, ready: false });
            send(false, { threshold: 0.81 });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(timers.size, 0);
            assert.deepEqual(observed(), []);
            send(true);
            send(false, { threshold: 0.74 });
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
        });
    }

    it('does not count a manual threshold as a new calibration after a delayed active GET', async () => {
        const { send, observed, client, context, nextTimer, dialog, timers } = calibrationSession();
        const pending = Promise.withResolvers();
        client.request = async method => method === 'get' ? pending.promise : { accepted: true };
        send(true);
        send(false, { ready: false });
        await nextTimer();
        context.commitThreshold({ valueAsNumber: 0.76 });
        pending.resolve(sensingState(true));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        send(false, { threshold: 0.76 });
        assert.deepEqual(observed(), []);
    });

    it('sends only one sensing GET when the threshold confirmation loses its transport', async () => {
        const f = connection();
        f.state.events = ['sensing'];
        f.state.sensing = sensingState(true);
        await f.connect();
        // Establish the active cycle on the stream before testing the separate readiness check.
        f.sendEvent('sensing', f.state.sensing);
        let attempts = 0;
        f.context.fetch = async () => {
            attempts++;
            throw new TypeError('Network unavailable');
        };
        f.sendEvent('sensing', sensingState(false, { ready: false }));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.context.calibrationActive(), false);
        const lastEvent = f.context.Date.now();
        await f.nextTimer();
        assert.equal(attempts, 1);
        assert.deepEqual([...f.timers.values()].map(timer => timer.at - lastEvent), [30000]);
        f.run('directClient.close()');
        assert.equal(f.timers.size, 0);
    });

    it('bounds the sensing readiness check and drops an unconfirmed or changed calibration result', async () => {
        for (const result of [null, { ready: false }, { calibrating: undefined }, { threshold: 0.51 },
            { detector: 'high_accuracy' }, { traffic_generator_mode: 'dns' }, { traffic_generator_target_mac: 'auto' }]) {
            const { client, send, observed, nextTimer, timers, context } = calibrationSession();
            const source = { traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: '02:11:22:33:44:55' };
            let reads = 0;
            client.request = async () => {
                reads++;
                if (!result) throw new Error('offline');
                return sensingState(false, { ...source, ...result });
            };
            send(true, source);
            send(false, { ...source, ready: false });
            await nextTimer();
            assert.equal(reads, 1);
            assert.equal(timers.size, 0);
            assert.equal(context.calibrationActive(), false);
            send(false, source);
            assert.deepEqual(observed(), []);
        }
    });

    it('cancels the pending threshold check on a new calibration, a manual edit, or a reconnect', async () => {
        for (const action of ['restart', 'threshold', 'detector', 'reconnect']) {
            const { send, client, context, log, observed, timers } = calibrationSession();
            send(true);
            send(false, { ready: false });
            const [check] = timers.keys();
            if (action === 'restart') send(true);
            else if (action === 'reconnect') context.forgetDirectResources(client);
            else await context.runSensingCommand({ command: 'update_sensing', [action]: action === 'threshold' ? 0.5 : 'high_accuracy' });
            assert.ok(!timers.has(check));
            send(false, { threshold: action === 'restart' ? 0.41 : 0.32 });
            assert.equal(timers.size, 0);
            assert.ok(!log.some(([method]) => method === 'get'));
            assert.deepEqual(observed().map(e => e.threshold), action === 'restart' ? [0.41] : []);
        }
    });

    it('ignores a late sensing readiness response when a new calibration has already finished', async () => {
        const { client, send, observed, nextTimer, timers } = calibrationSession();
        const earlier = Promise.withResolvers();
        client.request = () => earlier.promise;
        send(true);
        send(false, { ready: false });
        await nextTimer();
        send(true);
        send(false, { ready: false, threshold: 0.52 });
        earlier.resolve(sensingState(false));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(timers.size, 1);
        assert.deepEqual(observed(), []);
        send(false, { threshold: 0.52 });
        assert.deepEqual(observed().map(e => e.threshold), [0.52]);
        assert.equal(timers.size, 0);
    });

    it('rejects the intermediate Lightweight snapshot when a controller switches detectors or overrides the result', () => {
        for (const change of [{ detector: 'high_accuracy' }, { threshold: 0.71 },
            { enabled: false }, { traffic_generator_mode: 'dns' }]) {
            const { send, observed } = calibrationSession();
            send(true);
            send(false, { ready: false });
            send(false, change);
            send(false);
            assert.deepEqual(observed(), []);
        }
    });

    it('excludes manual writes before their acknowledgements even if the calibration end event was lost', async () => {
        for (const waitingForReady of [false, true]) {
            const { context, client, send, observed, dialog, events } = calibrationSession();
            send(true);
            context.hideCalibrationDialog(true);
            if (waitingForReady) send(false, { ready: false, threshold: 0.81 });
            client.request = async (method, resource, data) => {
                send(false, { threshold: data.threshold });
                return { accepted: true };
            };
            context.commitThreshold({ valueAsNumber: 0.81 });
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(events.some(e => e.action === 'update_sensing' && e.result === 'accepted'));
            assert.equal(dialog.open, false);
            assert.deepEqual(observed(), []);
            send(true);
            send(false, { threshold: 0.37 });
            assert.deepEqual(observed().map(e => e.threshold), [0.37]);
        }
    });

    it('excludes a detector change even if the old detector reports ready during cancellation', async () => {
        const { context, client, send, observed } = calibrationSession();
        send(true);
        client.request = async () => {
            send(false);
            send(false, { detector: 'high_accuracy' });
            return { accepted: true };
        };
        await context.runSensingCommand({ command: 'update_sensing', detector: 'high_accuracy' });
        assert.deepEqual(observed(), []);
    });

    it('does not keep polling or show a calibration reminder with sensing off', () => {
        const { context, send, dialog, timers, observed } = calibrationSession();
        send(true, { enabled: false });
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        send(true);
        assert.equal(dialog.open, true);
        send(true, { enabled: false });
        assert.equal(dialog.open, false);
        assert.equal(context.calibrationActive(), false);
        assert.equal(timers.size, 0);
        send(false);
        assert.deepEqual(observed(), []);
    });

    it('checks before starting, ignores double clicks, and waits for confirmation after acceptance', async () => {
        const { context, client, log, dialog, nextTimer, send, observed, events } = calibrationSession();
        await Promise.all([context.beginCalibration(), context.beginCalibration()]);
        assert.deepEqual(log, [['get', 'sensing'], ['post', 'sensing/calibrations']]);
        assert.ok(context.calibrationActive());
        assert.equal(dialog.open, false);
        assert.equal(events.at(-1).result, 'accepted');
        client.request = async () => sensingState(true);
        await nextTimer();
        assert.ok(dialog.open);
        client.request = async () => { throw new Error('timeout'); };
        await nextTimer();
        assert.ok(context.calibrationActive());
        client.request = async () => sensingState(false);
        await nextTimer();
        assert.equal(dialog.open, false);
        assert.equal(observed().length, 1);
        send(false);
        assert.equal(observed().length, 1);
    });

    it('requires an uninterrupted idle sensing read before calibration after a concurrent event', async () => {
        for (const [firstEvent, confirmation, expected, busy] of [
            [true, null, ['get'], true],
            [false, 'idle', ['get', 'get', 'post'], false],
            [false, 'active', ['get', 'get'], true],
            [false, 'disabled', ['get', 'get'], false],
            [false, 'conflict', ['get', 'get'], false],
            [false, 'error', ['get', 'get'], false]
        ]) {
            const { client, context, dialog, fields, notices, send, events } = calibrationSession();
            const methods = [];
            client.request = async method => {
                methods.push(method);
                if (method === 'post') return { accepted: true };
                if (methods.length === 1) {
                    send(firstEvent, { threshold: 0.46 });
                    return sensingState(!firstEvent);
                }
                if (confirmation === 'error') throw new Error('offline');
                if (confirmation === 'conflict') send(false, { threshold: 0.46 });
                return sensingState(confirmation === 'active', { enabled: confirmation !== 'disabled', threshold: 0.46 });
            };
            await context.beginCalibration();
            assert.deepEqual(methods, expected, confirmation);
            assert.equal(dialog.open, busy);
            assert.equal(Number(fields['sense-threshold'].value), 0.46);
            if (busy) assert.equal(notices.length, 0);
            assert.equal(events.filter(e => e.action === 'recalibrate').length, expected.includes('post') ? 1 : 0);
        }
    });

    it('reads the new calibration state on refresh after a settings write with no live event', async () => {
        const { context, client, dialog, log, fields, send } = calibrationSession();
        const target = '02:00:00:00:00:01';
        send(false, { traffic_generator_mode: 'wifi_raw' });
        client.request = async (method, resource, data) => {
            if (resource !== 'sensing') return {};
            log.push(method);
            if (method === 'patch') {
                assert.equal(data.traffic_generator_target_mac, target);
                return { accepted: true };
            }
            return sensingState(true, { traffic_generator_mode: 'wifi_raw',
                traffic_generator_target_mac: target, threshold: 0.74 });
        };
        assert.ok(await context.cfgApply('update_sensing', '', 'patch', 'sensing', { traffic_generator_target_mac: target }));
        assert.ok(await context.refreshDirectDevice());
        assert.deepEqual(log, ['patch', 'get']);
        assert.equal(Number(fields['sense-threshold'].value), 0.74);
        assert.ok(dialog.open);
    });

    it('waits for all pending sensing writes before checking whether calibration can start', async () => {
        for (const first of [0, 1]) {
            for (const failed of [false, true]) {
                const { context, client, dialog } = calibrationSession();
                const requests = [Promise.withResolvers(), Promise.withResolvers()];
                const methods = [];
                client.request = async method => {
                    methods.push(method);
                    if (method === 'patch') return requests[methods.length - 1].promise;
                    return sensingState(true);
                };
                const writes = [
                    context.writeSensing(client, { motion_on_hits: 6 }),
                    context.writeSensing(client, { motion_off_hits: 3 })
                ];
                const start = context.beginCalibration();
                if (failed) requests[first].reject(new Error('offline'));
                else requests[first].resolve({ accepted: true });
                if (failed) await assert.rejects(writes[first]);
                else await writes[first];
                await new Promise(resolve => setImmediate(resolve));
                assert.deepEqual(methods, ['patch', 'patch']);
                requests[1 - first].resolve({ accepted: true });
                await Promise.all([start, writes[1 - first]]);
                assert.deepEqual(methods, ['patch', 'patch', 'get']);
                assert.ok(dialog.open);
            }
        }
    });

    it('abandons a queued sensing check when the session or settings change again', async () => {
        for (const change of ['session', 'settings']) {
            const { client, context, log } = calibrationSession();
            const ack = Promise.withResolvers();
            client.request = async method => {
                log.push(method);
                return method === 'patch' ? ack.promise : sensingState(false);
            };
            const writes = [context.writeSensing(client, { motion_on_hits: 2 })];
            const read = context.readSensing(client, { requireResponse: true });
            if (change === 'session') context.forgetDirectResources(client);
            else writes.push(context.writeSensing(client, { motion_off_hits: 6 }));
            ack.resolve({ accepted: true });
            await assert.rejects(read, { code: change === 'session' ? 'disconnected' : 'settings_changed' });
            await Promise.all(writes);
            assert.deepEqual(log, writes.map(() => 'patch'));
        }
    });

    it('rechecks a missed calibration start if a settings write interrupts confirmation', async () => {
        const { context, client, log, nextTimer, timers, dialog } = calibrationSession();
        const pending = Promise.withResolvers();
        client.request = async method => {
            log.push(method);
            if (method !== 'get') return { accepted: true };
            if (!log.includes('post')) return sensingState(false);
            return log.includes('patch') ? sensingState(true) : pending.promise;
        };
        await context.beginCalibration();
        await nextTimer();
        await context.writeSensing(client, { motion_off_hits: 6 });
        pending.resolve(sensingState(false));
        await new Promise(resolve => setImmediate(resolve));
        assert.ok(context.calibrationActive());
        assert.equal(timers.size, 1);
        await nextTimer();
        assert.ok(dialog.open);
        assert.deepEqual(log, ['get', 'post', 'get', 'patch', 'get']);
    });

    it('does not retry a displaced confirmation on a reconnected stream of the same client', async () => {
        const { client, context, log, send } = calibrationSession();
        const read = context.readSensing;
        const request = client.request;
        client.request = (...args) => {
            send(false);
            return request(...args);
        };
        context.readSensing = async (...args) => {
            const result = await read(...args);
            // Reconnection reuses the client between completion and the retry.
            context.forgetDirectResources(client);
            return result;
        };
        await assert.rejects(context.readConfirmedSensing(client), { code: 'disconnected' });
        assert.deepEqual(log, [['get', 'sensing']]);
    });

    it('settles both readers once the newest sensing GET completes, without another event', async () => {
        for (const newestFirst of [true, false]) {
            const { client, context } = calibrationSession();
            const reads = [Promise.withResolvers(), Promise.withResolvers()];
            let count = 0;
            client.request = () => reads[count++].promise;
            const seen = [];
            const first = context.readSensing(client).then(state => seen.push(state.threshold));
            const second = context.readSensing(client, { requireResponse: true }).then(state => seen.push(state.threshold));
            const finish = i => reads[i].resolve(sensingState(false, { threshold: i ? 0.79 : 0.62 }));
            finish(newestFirst ? 1 : 0);
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(seen, newestFirst ? [0.79] : []);
            finish(newestFirst ? 0 : 1);
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(seen, [0.79, 0.79]);
            await Promise.all([first, second]);
            assert.equal(count, 2);
        }
    });

    it('rejects sensing reads and writes outside a verified Direct session without touching the device', async () => {
        for (const state of ['unverified', 'offline', 'replaced']) {
            const { client, context, setClient, log } = calibrationSession();
            if (state === 'unverified') client.compatible = false;
            if (state === 'offline') client.connected = false;
            if (state === 'replaced') setClient({ ...client });
            await assert.rejects(context.readSensing(client), { code: 'disconnected' });
            await assert.rejects(context.writeSensing(client, { enabled: true }), { code: 'disconnected' });
            assert.deepEqual(log, []);
        }
    });

    it('cancels the calibration check if the connection changes during the read', async () => {
        const { client, context, fields, setClient, log, send } = calibrationSession();
        const replacement = { ...client };
        client.request = async () => {
            setClient(replacement);
            send(false, { threshold: 0.41 });
            return sensingState(false);
        };
        await context.beginCalibration();
        assert.deepEqual(log, []);
        assert.equal(Number(fields['sense-threshold'].value), 0.41);
    });

    it('checks for a missed calibration start after an idle event during the POST', async () => {
        const { context, client, send, nextTimer, dialog, timers, observed } = calibrationSession();
        const methods = [];
        client.request = async method => {
            methods.push(method);
            if (method === 'get') return sensingState(methods.includes('post'));
            send(false);
            return { accepted: true };
        };
        await context.beginCalibration();
        assert.ok(context.calibrationActive());
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 1);
        await nextTimer();
        assert.deepEqual(methods, ['get', 'post', 'get']);
        assert.ok(dialog.open);
        assert.equal(observed().length, 0);
    });

    it('keeps the first calibration confirmation authoritative across a delayed idle event', async () => {
        for (const ready of [true, false]) {
            const { context, client, log, send, nextTimer, dialog, timers, observed, fields } = calibrationSession();
            await context.beginCalibration();
            client.request = async method => {
                log.push([method, 'sensing']);
                send(false, { ready, threshold: 0.62 });
                return sensingState(true, { threshold: 0.74 });
            };
            await nextTimer();
            assert.ok(context.calibrationActive());
            assert.ok(dialog.open);
            assert.equal(timers.size, 1);
            assert.equal(Number(fields['sense-threshold'].value), 0.74);
            await context.beginCalibration();
            assert.deepEqual(log.map(([method]) => method), ['get', 'post', 'get']);
            assert.deepEqual(observed(), []);
            send(true, { threshold: 0.74 });
            send(false, { threshold: 0.78 });
            assert.deepEqual(observed().map(event => event.threshold), [0.78]);
        }
    });

    for (const outcome of ['active', 'finished', 'offline', 'stream catches up', 'session changed']) {
        it('checks an idle event after a GET-only calibration start: ' + outcome, async () => {
            const { context, client, send, dialog, timers, observed, setClient, fields } = calibrationSession();
            const verify = Promise.withResolvers();
            let gets = 0;
            client.request = async method => {
                assert.equal(method, 'get');
                if (++gets === 1) return sensingState(true, { threshold: 0.62 });
                return verify.promise;
            };
            await context.beginCalibration();
            assert.ok(dialog.open);
            send(false, { threshold: 0.62 });
            send(false, { threshold: 0.62 });
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(dialog.open && context.calibrationActive());
            assert.equal(gets, 2);
            assert.deepEqual(observed(), []);
            if (outcome === 'session changed') {
                setClient({ ...client });
                send(true, { threshold: 0.92 });
            } else if (outcome === 'stream catches up') {
                send(true);
                send(false, { threshold: 0.74 });
            }
            if (outcome === 'offline') verify.reject(new Error('offline'));
            else verify.resolve(sensingState(outcome === 'active', {
                threshold: outcome === 'finished' ? 0.74 : 0.62
            }));
            await new Promise(resolve => setImmediate(resolve));
            if (outcome === 'session changed') {
                assert.equal(Number(fields['sense-threshold'].value), 0.92);
                assert.ok(dialog.open);
                assert.deepEqual(observed(), []);
                return;
            }
            if (outcome === 'active' || outcome === 'offline') {
                assert.ok(dialog.open && context.calibrationActive());
                assert.equal(timers.size, 1);
                assert.deepEqual(observed(), []);
                send(true);
                send(false, { threshold: 0.74 });
            }
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
        });
    }

    for (const alreadyActive of [true, false]) {
        const timing = alreadyActive ? 'during an unseen calibration' : 'before a new calibration';
        it('attributes the threshold correctly when a manual edit is acknowledged ' + timing, async () => {
            const { client, fields, focus, blur, send, dialog, observed, events } = sensingEditor();
            const input = fields['sense-threshold'];
            const writes = [];
            send(false, { threshold: 0.62 });
            let device = sensingState(alreadyActive, { threshold: 0.62 });
            client.request = async (method, resource, data) => {
                if (method === 'get') return { ...device };
                writes.push([method, resource, { ...data }]);
                device = { ...device, ...data };
                return { accepted: true };
            };
            focus(input);
            input.value = '0.81';
            input.dispatchEvent(new Event('input'));
            input.dispatchEvent(new Event('change'));
            blur(input);
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(writes, [['patch', 'sensing', { threshold: 0.81 }]]);
            assert.ok(events.some(e => e.action === 'update_sensing' && e.result === 'accepted'));

            // The HTTP acknowledgement overtakes the stream. The device may
            // already have started calibration when the edit was made.
            if (alreadyActive) send(true, { threshold: 0.62 });
            send(alreadyActive, device);
            await new Promise(resolve => setImmediate(resolve));
            if (!alreadyActive) {
                assert.equal(dialog.open, false);
                device = sensingState(true, { threshold: 0.81 });
                send(true, device);
                await new Promise(resolve => setImmediate(resolve));
            }
            assert.ok(dialog.open);
            device = sensingState(false, { threshold: 0.81 });
            send(false, { ...device, ready: false });
            send(false, device);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.deepEqual(observed().map(event => event.threshold), alreadyActive ? [] : [0.81]);
        });
    }

    it('does not count a manual threshold when the GET after a write overtakes the entire cycle', async () => {
        const { client, context, dialog, send, timers, observed } = calibrationSession();
        const edited = sensingState(false, { threshold: 0.81 });
        client.request = async method => method === 'patch' ? { accepted: true } : { ...edited };
        send(false, { threshold: 0.62 });
        await context.writeSensing(client, { threshold: 0.81 });
        await context.readSensing(client);
        send(true, { threshold: 0.62 });
        send(true, { threshold: 0.81 });
        send(false, edited);
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(dialog.opens, 0);
        assert.equal(timers.size, 0);
        assert.deepEqual(observed(), []);
    });

    for (const delivery of ['together', 'separately']) {
        it('counts a GET-only calibration once when its delayed events arrive ' + delivery, async () => {
            const { context, client, dialog, send, timers, observed } = calibrationSession();
            let device = sensingState(true, { threshold: 0.62 });
            client.request = async method => {
                assert.equal(method, 'get');
                return { ...device };
            };
            await context.beginCalibration();
            assert.ok(dialog.open);
            device = sensingState(false, { threshold: 0.74 });
            send(false, { threshold: 0.62 });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);

            // A delayed stream delivers the same start and end in order.
            send(true, { threshold: 0.62 });
            if (delivery === 'separately') await new Promise(resolve => setImmediate(resolve));
            send(false, { threshold: 0.74, ready: false });
            send(false, device);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);

            // A genuine new cycle can produce the same threshold.
            device = sensingState(true, { threshold: 0.74 });
            send(true, device);
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(dialog.open);
            device = sensingState(false, { threshold: 0.74 });
            send(false, device);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => event.threshold), [0.74, 0.74]);
        });
    }

    for (const inFlight of [true, false]) {
        const timing = inFlight ? 'before' : 'during';
        it('recognizes a new DNS calibration when a GET starts ' + timing + ' a replay of the Ping cycle', async () => {
            const { context, client, dialog, fields, send, timers, observed } = calibrationSession();
            const pending = Promise.withResolvers();
            let device = sensingState(true, { threshold: 0.62 });
            let reads = 0;
            client.request = async method => {
                assert.equal(method, 'get');
                if (++reads === 3) return pending.promise;
                return { ...device };
            };
            await context.beginCalibration();
            const ping = sensingState(false, { threshold: 0.74 });
            device = ping;
            send(false, { threshold: 0.62 });
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);

            // The oldest possible GET sampled Ping before the switch to DNS.
            const earlier = inFlight ? context.readSensing(client, { refreshControls: true }) : null;
            device = sensingState(true, { threshold: 0.74, traffic_generator_mode: 'dns' });
            send(true, { threshold: 0.62 });
            send(false, ping);
            assert.equal(reads, 3);
            pending.resolve(inFlight ? ping : { ...device });
            await earlier;
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(dialog.open && context.calibrationActive());
            assert.equal(fields['sense-generator-mode'].value, 'dns');
            assert.equal(timers.size, 1);
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);

            send(true, device);
            device = sensingState(false, { threshold: 0.83, traffic_generator_mode: 'dns' });
            send(false, device);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => [event.traffic_generator_mode, event.threshold]), [
                ['ping', 0.74], ['dns', 0.83]
            ]);
        });
    }

    it('reconciles an end received during a periodic GET before the next calibration timer', async () => {
        const { context, client, send, dialog, fields, observed, timers, nextTimer } = calibrationSession();
        const pending = Promise.withResolvers();
        const active = sensingState(true, { threshold: 0.62 });
        const finished = sensingState(false, { threshold: 0.74 });
        let reads = 0;
        client.request = async method => {
            assert.equal(method, 'get');
            reads++;
            if (reads === 1) return active;
            if (reads === 2) return pending.promise;
            return finished;
        };
        await context.beginCalibration();
        await nextTimer();
        assert.equal(reads, 2);
        send(false, { ...finished, ready: false });
        send(false, finished);
        pending.resolve({ ...active });
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(dialog.open, false);
        assert.equal(context.calibrationActive(), false);
        assert.equal(timers.size, 0);
        assert.equal(reads, 3);
        assert.equal(Number(fields['sense-threshold'].value), 0.74);
        assert.deepEqual(observed().map(event => event.threshold), [0.74]);
    });

    for (const outcome of ['confirmed', 'still offline', 'ended', 'reconnected']) {
        it('bounds recovery when a possible replay cannot be checked: ' + outcome, async () => {
            const { context, client, dialog, send, nextTimer, timers, observed } = calibrationSession();
            let reads = 0;
            client.request = async () => {
                reads++;
                if (reads === 1) return sensingState(true);
                if (reads === 2) return sensingState(false, { threshold: 0.74 });
                if (reads === 3 || outcome === 'still offline') throw new Error('offline');
                if (reads === 5) return sensingState(false, { threshold: 0.78 });
                return sensingState(true, { threshold: 0.74 });
            };
            await context.beginCalibration();
            await nextTimer();
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
            send(true, { threshold: 0.74 });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 1);
            if (outcome === 'ended') send(false, { threshold: 0.74 });
            else if (outcome === 'reconnected') context.forgetDirectResources(client);
            else await nextTimer();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(reads, ['ended', 'reconnected'].includes(outcome) ? 3 : 4);
            assert.equal(dialog.open, outcome === 'confirmed');
            assert.equal(timers.size, outcome === 'confirmed' ? 1 : 0);
            if (outcome === 'confirmed') {
                send(false, { threshold: 0.78 });
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(reads, 5);
            }
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => event.threshold), outcome === 'confirmed' ? [0.74, 0.78] : [0.74]);
        });
    }

    const cycle = (id, result, reason = 'manual', threshold = 0.62) => ({
        calibration_id: id, calibration_reason: reason, calibration_result: result, threshold
    });

    it('reopens on a new ID from the same source and ignores old, inconsistent, and incomplete events', () => {
        const { send, dialog, context, observed, log, fields, timers } = calibrationSession();
        send(false, cycle(0, 'none', 'none'));
        send(true, cycle(1, 'running', 'boot'));
        context.hideCalibrationDialog(true);
        send(true, cycle(1, 'running', 'boot'));
        assert.equal(dialog.open, false);
        send(true, cycle(2, 'running', 'settings_change', 0.73));
        assert.equal(dialog.opens, 2);
        for (const invalid of [
            {}, { calibration_id: 3 }, cycle(1, 'success', 'boot'), cycle(0, 'none', 'none'),
            cycle(2, 'success', 'manual'), cycle(3, 'running'), cycle(3, 'maybe'),
            cycle(3, 'failure', 'other'), cycle(-1, 'failure'), cycle(1.5, 'success'),
            cycle(0x100000000, 'success'), cycle(0, 'success'), cycle(0, 'none')
        ]) {
            send(false, invalid);
            assert.ok(dialog.open);
            assert.equal(Number(fields['sense-threshold'].value), 0.73);
        }
        send(false, { ...cycle(2, 'success', 'settings_change', 0.75), ready: false });
        assert.equal(dialog.open, false);
        assert.deepEqual(observed(), []);
        send(false, cycle(2, 'success', 'settings_change', 0.75));
        send(true, cycle(2, 'running', 'settings_change'));
        send(false, cycle(2, 'failure', 'settings_change'));
        send(false, cycle(2, 'success', 'settings_change', 0.75));
        assert.equal(dialog.opens, 2);
        assert.equal(timers.size, 0);
        assert.deepEqual(observed().map(event => event.threshold), [0.75]);
        assert.equal('calibration_id' in observed()[0], false);
        assert.deepEqual(log, []);
    });

    for (const numbered of [false, true]) {
        it('protects verified counts from a second delayed event after recovery, IDs ' + numbered, async () => {
            for (const first of ['on', 'off']) {
                for (const external of [false, true]) {
                    const f = pendingMotionCounts({ delayReads: true });
                    const version = numbered ? cycle(7, 'success') : {};
                    const event = data => f.send(false, { ...version, ...f.initial, ...data });
                    const get = async (index, pair) => {
                        f.reads[index].resolve(sensingState(false, { ...version, ...pair }));
                        await new Promise(resolve => setImmediate(resolve));
                    };
                    event({});
                    f.edit(first, 9)();
                    await f.settle(0);
                    event({ threshold: 0.51 });
                    await get(0, f.writes[0]);
                    // A second old event, or an external change after the GET.
                    event({ threshold: 0.52 });
                    f.edit(first === 'on' ? 'off' : 'on', 8)();
                    assert.equal(f.writes.length, 1);
                    assert.equal(f.reads.length, 2);
                    const current = external ? f.latest : f.writes[0];
                    await get(1, current);
                    const expected = { motion_on_hits: current.motion_on_hits, motion_off_hits: current.motion_off_hits };
                    expected[first === 'on' ? 'motion_off_hits' : 'motion_on_hits'] = 8;
                    assert.deepEqual(f.writes[1], expected);
                    event(expected);
                    await f.settle(1);
                    assert.deepEqual(f.pair(), [expected.motion_on_hits, expected.motion_off_hits]);
                }
            }
        });

        it('carries unresolved writes across a replacement cycle, IDs ' + numbered, async () => {
            for (const field of ['threshold', 'detector']) {
                for (const outcome of ['accepted', 'http_409', 'timeout']) {
                    const f = calibrationSession();
                    const ack = Promise.withResolvers();
                    f.client.request = () => ack.promise;
                    f.send(true, numbered ? cycle(7, 'running') : {});
                    const edit = f.context.writeSensing(f.client, field === 'threshold'
                        ? { threshold: 0.81 } : { detector: 'high_accuracy' });
                    const change = { traffic_generator_mode: 'dns', threshold: 0.81 };
                    const stage = result => ({ ...change, ...(numbered ? cycle(8, result, 'settings_change', 0.81) : {}) });
                    f.send(true, stage('running'));
                    f.send(false, stage('success'));
                    assert.deepEqual(f.observed(), []);
                    if (outcome === 'accepted') {
                        ack.resolve({ accepted: true });
                        await edit;
                    } else {
                        ack.reject(Object.assign(new Error(outcome), { code: outcome }));
                        await assert.rejects(edit, { code: outcome });
                    }
                    assert.deepEqual(f.observed().map(e => e.threshold), outcome === 'http_409' ? [0.81] : []);
                    f.send(true, numbered ? cycle(9, 'running') : {});
                    f.send(false, numbered ? cycle(9, 'success', 'manual', 0.72) : { threshold: 0.72 });
                    assert.equal(f.observed().at(-1).threshold, 0.72);
                }
            }
        });
    }

    it('confirms a conflicting legacy start when a GET first discovered the active cycle', async () => {
        for (const [old, current] of [
            [{ traffic_generator_mode: 'ping' }, { traffic_generator_mode: 'dns' }],
            [{ traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: 'auto' },
                { traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: '02:00:00:00:00:01' }]
        ]) {
            for (const switched of [true, false]) {
                const f = calibrationSession();
                let device = sensingState(true, current);
                f.client.request = async () => ({ ...device });
                await f.context.readSensing(f.client);
                f.context.hideCalibrationDialog(true);
                if (switched) device = sensingState(true, old);
                f.send(true, old);
                if (!switched) f.send(false, { ...old, threshold: 0.74 });
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(f.dialog.opens, switched ? 2 : 1);
                assert.equal(f.dialog.open, switched);
                assert.ok(f.context.calibrationActive());
                assert.deepEqual(f.observed(), []);
                device = sensingState(false, { ...(switched ? old : current), threshold: 0.56 });
                f.send(false, device);
                await new Promise(resolve => setImmediate(resolve));
                assert.deepEqual(f.observed().map(e => e.threshold), [0.56]);
                assert.equal(f.timers.size, 0);
            }
        }
    });

    it('matches echoed thresholds at device precision without accepting a nearby float', async () => {
        for (const beforeAck of [true, false]) {
            for (const [value, echo, accepted] of [
                [0.6870636343955994, 0.687063634, true], [0.6870636343955994, 0.687063575, false],
                [4e-7, 4.00000005e-7, true], [4e-7, 0, false]
            ]) {
                const f = pendingMotionCounts({ delayReads: true });
                f.send(false, cycle(6, 'success'));
                const input = f.fields['sense-threshold'];
                f.focus(input);
                input.value = String(value);
                input.dispatchEvent(new Event('change'));
                f.blur(input);
                const idle = cycle(6, 'success', 'manual', echo);
                if (beforeAck) f.send(false, idle);
                await f.settle(0);
                if (!beforeAck) f.send(false, idle);
                if (beforeAck && !accepted) {
                    assert.equal(f.reads.length, 1);
                    f.reads[0].resolve(sensingState(false, idle));
                    await new Promise(resolve => setImmediate(resolve));
                } else assert.equal(f.reads.length, 0);
                f.send(true, cycle(7, 'running'));
                f.send(false, cycle(7, 'success', 'manual', 0.74));
                assert.deepEqual(f.observed().map(e => e.threshold), accepted || beforeAck ? [0.74] : []);
            }
        }
    });

    it('waits for both detector responses before attributing an idle switch and return', async () => {
        for (const first of ['http_409', 'accepted', 'timeout']) {
            for (const order of [[0, 1], [1, 0]]) {
                for (const stage of ['before', 'during', 'after']) {
                    const f = calibrationSession();
                    const acks = [Promise.withResolvers(), Promise.withResolvers()];
                    f.client.request = (method, resource, data) => acks[data.detector === 'high_accuracy' ? 0 : 1].promise;
                    const writes = ['high_accuracy', 'lightweight'].map(detector => f.context.writeSensing(f.client, { detector }));
                    const start = () => f.send(true, cycle(7, 'running'));
                    const end = () => f.send(false, cycle(7, 'success', 'manual', 0.72));
                    if (stage !== 'before') start();
                    if (stage === 'after') end();
                    for (const i of order) {
                        assert.deepEqual(f.observed(), []);
                        const outcome = i === 0 ? first : 'http_409';
                        if (outcome === 'accepted') {
                            acks[i].resolve({ accepted: true });
                            await writes[i];
                        } else {
                            acks[i].reject(Object.assign(new Error(outcome), { code: outcome }));
                            await assert.rejects(writes[i], { code: outcome });
                        }
                    }
                    if (stage === 'before') start();
                    if (stage !== 'after') end();
                    assert.deepEqual(f.observed().map(e => e.threshold), first === 'http_409' ? [0.72] : []);
                }
            }
        }
    });

    it('trusts a fresh stream start after a legacy replay ended during a failed check', async () => {
        const { context, client, send, nextTimer, dialog, timers, observed } = calibrationSession();
        let device = sensingState(true);
        client.request = async () => device;
        await context.beginCalibration();
        device = sensingState(false, { threshold: 0.74 });
        await nextTimer();
        const check = Promise.withResolvers();
        client.request = () => check.promise;
        send(true);
        await new Promise(resolve => setImmediate(resolve));
        send(false, device);
        check.reject(new Error('Offline'));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(timers.size, 0);
        send(true);
        assert.ok(dialog.open);
        send(false, { threshold: 0.83 });
        assert.deepEqual(observed().map(e => e.threshold), [0.74, 0.83]);
    });

    it('releases only the last echoed edit for each idle setting', async () => {
        for (const interleave of [false, true]) {
            const { context, client, send, observed } = calibrationSession();
            await context.writeSensing(client, { threshold: 0.72 });
            if (interleave) {
                await context.writeSensing(client, { detector: 'high_accuracy' });
                await context.writeSensing(client, { detector: 'lightweight' });
            } else {
                await context.writeSensing(client, { threshold: 0.81 });
                send(false, { threshold: 0.81 });
            }
            send(true);
            send(false, { threshold: 0.74 });
            assert.deepEqual(observed().map(e => e.threshold), interleave ? [] : [0.74]);
        }
    });

    it('only releases an idle detector write when the stream echoes that detector', async () => {
        for (const detector of ['lightweight', 'high_accuracy']) {
            const { context, client, send, observed } = calibrationSession();
            await context.writeSensing(client, { detector: 'high_accuracy' });
            send(false, { detector });
            send(true);
            send(false, { threshold: 0.74 });
            assert.deepEqual(observed().map(e => e.threshold), detector === 'high_accuracy' ? [0.74] : []);
        }
    });

    it('keeps the previous detector guard if returning to Lightweight was not confirmed', async () => {
        for (const code of ['http_409', 'timeout']) {
            const { context, client, send, observed } = calibrationSession();
            await context.writeSensing(client, { detector: 'high_accuracy' });
            client.request = async () => { throw Object.assign(new Error(code), { code }); };
            await assert.rejects(context.writeSensing(client, { detector: 'lightweight' }), { code });
            send(true);
            send(false, { threshold: 0.72 });
            assert.deepEqual(observed(), []);
        }
    });

    it('keeps the calibration button label and busy state in sync for external cycles', () => {
        const { send, add, context } = calibrationSession();
        const button = add('.js-sense-recalibrate');
        button.textContent = '<idle>';
        button.dataset = monitorLabels('.js-sense-recalibrate');
        context.setCalibrationBusy(false);
        assert.equal(button.textContent, '<idle>');
        send(true);
        assert.equal(button.textContent, '<busy>');
        assert.equal(button.attributes.get('aria-busy'), 'true');
        send(false);
        assert.equal(button.textContent, '<idle>');
        assert.equal(button.attributes.get('aria-busy'), 'false');
    });

    it('confirms a new source during a legacy replay even without an intervening idle event', async () => {
        const { context, client, send, dialog, nextTimer, observed } = calibrationSession();
        let device = sensingState(true);
        client.request = async () => ({ ...device });
        await context.beginCalibration();
        device = sensingState(false, { threshold: 0.74 });
        await nextTimer();
        device = sensingState(true);
        send(true);
        await new Promise(resolve => setImmediate(resolve));
        context.hideCalibrationDialog(true);
        device = sensingState(true, { traffic_generator_mode: 'dns' });
        send(true, device);
        await new Promise(resolve => setImmediate(resolve));
        assert.ok(dialog.open);
        assert.equal(dialog.opens, 3);
        device = sensingState(false, { traffic_generator_mode: 'dns', threshold: 0.51 });
        send(false, device);
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(observed().map(e => e.threshold), [0.74, 0.51]);
    });

    it('warns only when a failed motion verification would discard an unsaved edit', async () => {
        for (const queued of [true, false]) {
            const { context, reads, edit, writes, settle } = pendingMotionCounts({ delayReads: true });
            const notices = [];
            context.toast = message => notices.push(message);
            edit('on', 8)();
            await settle(0, new Error('Rejected'));
            if (queued) edit('off', 7)();
            notices.length = 0;
            reads[0].reject(new Error('Offline'));
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(notices.length, queued ? 1 : 0);
            assert.equal(writes.length, 1);
        }
    });

    it('keeps the reminder tied to the cycle ID while a source switch is pending', () => {
        const { send, dialog, context, observed } = calibrationSession();
        send(true, cycle(8, 'running'));
        context.hideCalibrationDialog(true);
        // The traffic setting changes before the previous worker stops.
        send(true, { ...cycle(8, 'running'), traffic_generator_mode: 'dns' });
        assert.equal(dialog.open, false);
        send(true, { ...cycle(9, 'running', 'settings_change'), traffic_generator_mode: 'dns' });
        assert.ok(dialog.open);
        assert.equal(dialog.opens, 2);
        send(false, { ...cycle(9, 'success', 'settings_change', 0.57), traffic_generator_mode: 'dns' });
        assert.deepEqual(observed().map(e => e.threshold), [0.57]);
    });

    it('checks numbered calibration traces against the device history across sessions', async () => {
        // Generate the device's history first. Delivery can then omit events,
        // repeat them, or interleave older cycles with fresh GET responses.
        let seed = 0x5eed1234;
        const pick = choices => {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            return choices[(seed >>> 8) % choices.length];
        };
        for (let session = 0; session < 32; session++) {
            const f = calibrationSession();
            const history = [];
            const expected = [];
            let opens = 0;
            let id = session % 2 ? 0xfffffff0 : 1;
            const deliver = async snapshot => {
                if (pick([false, false, true])) {
                    f.client.request = async () => snapshot;
                    await f.context.readSensing(f.client);
                } else f.send(snapshot.calibrating, snapshot);
            };
            for (let i = 0; i < 64; i++) {
                const trace = 'session ' + session + ', cycle ' + id + ', seed ' + seed;
                const reason = pick(['settings_change', 'manual', 'automatic']);
                const source = pick(['ping', 'dns', 'wifi_raw']);
                const value = pick([0, 0.42, 0.73, 1]);
                const result = pick(['success', 'success', 'failure', 'cancelled']);
                const start = sensingState(true, { ...cycle(id, 'running', reason), traffic_generator_mode: source });
                const end = sensingState(false, { ...cycle(id, result, reason, value), traffic_generator_mode: source });
                const seen = pick([true, true, false]);
                if (seen) {
                    await deliver(start);
                    opens++;
                    const hide = pick([true, false]);
                    if (hide) f.context.hideCalibrationDialog(true);
                    if (history.length) f.send(false, pick(history));
                    if (pick([true, false])) await deliver(start);
                    assert.equal(f.dialog.open, !hide, trace);
                    assert.ok(f.context.calibrationActive(), trace);
                }
                if (pick([true, false])) await deliver({ ...end, ready: false });
                await deliver(end);
                if (seen && result === 'success') expected.push(value);
                f.send(true, start);
                f.send(false, end);
                history.push(end);
                assert.equal(f.dialog.opens, opens, trace);
                assert.equal(f.context.calibrationActive(), false, trace);
                assert.equal(f.timers.size, 0, trace);
                assert.equal(f.observed().length, expected.length, trace);
                id = id === 0xffffffff ? 1 : id + 1;
            }
            assert.deepEqual(f.observed().map(e => e.threshold), expected);
        }
    });

    for (const numbered of [false, true]) {
        it('counts a Lightweight restart after a missing detector echo, IDs ' + numbered, async () => {
            for (const timing of ['before ACK', 'after ACK', 'ACK after end']) {
                const f = sensingEditor();
                const select = f.fields['sense-detector'];
                const ack = Promise.withResolvers();
                const change = value => {
                    select.value = value;
                    select.dispatchEvent(new Event('change'));
                };
                if (numbered) f.send(false, cycle(6, 'success'));
                change('high_accuracy');
                await new Promise(resolve => setImmediate(resolve));
                assert.deepEqual(f.writes, [{ detector: 'high_accuracy' }]);
                f.client.request = () => ack.promise;
                change('lightweight');
                const accept = async () => {
                    ack.resolve({ accepted: true });
                    await new Promise(resolve => setImmediate(resolve));
                };
                if (timing === 'after ACK') await accept();
                f.send(true, numbered ? cycle(7, 'running', 'settings_change') : {});
                if (timing === 'before ACK') await accept();
                const end = numbered ? cycle(7, 'success', 'settings_change', 0.84) : { threshold: 0.84 };
                f.send(false, { ...end, ready: false });
                f.send(false, end);
                if (timing === 'ACK after end') {
                    assert.deepEqual(f.observed(), []);
                    await accept();
                }
                assert.deepEqual(f.observed().map(e => e.threshold), [0.84]);
            }
        });
    }

    it('never pairs a running ID with the result of a cycle whose start was lost', () => {
        const { send, dialog, observed, timers } = calibrationSession();
        send(true, cycle(3, 'running'));
        send(false, cycle(4, 'success', 'manual', 0.79));
        send(false, cycle(3, 'success', 'manual', 0.61));
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        assert.deepEqual(observed(), []);
    });

    it('keeps the confirmed threshold through a late terminal event while a new POST is pending', async () => {
        const { context, send, fields, client, observed } = calibrationSession();
        const previous = cycle(3, 'success', 'manual', 0.72);
        const accepted = Promise.withResolvers();
        const posted = Promise.withResolvers();
        client.request = async method => {
            if (method === 'get') return sensingState(false, previous);
            posted.resolve();
            return accepted.promise;
        };
        const starting = context.beginCalibration();
        await posted.promise;
        send(false, { ...previous, threshold: 0.27 });
        assert.equal(Number(fields['sense-threshold'].value), 0.72);
        send(true, cycle(4, 'running'));
        accepted.resolve({ accepted: true });
        await starting;
        send(false, cycle(4, 'success', 'manual', 0.74));
        assert.deepEqual(observed().map(event => event.threshold), [0.74]);
    });

    it('accepts a wrapped ID and resets the cycle history on reconnect or firmware downgrade', () => {
        const { context, client, send, dialog, observed } = calibrationSession();
        send(true, cycle(0xffffffff, 'running', 'automatic'));
        send(false, { ...cycle(0xffffffff, 'success', 'automatic'), ready: false });
        send(false, cycle(1, 'success'));
        send(true, cycle(0xffffffff, 'running', 'automatic'));
        assert.equal(dialog.open, false);
        assert.deepEqual(observed(), []);
        context.forgetDirectResources(client);
        send(true, cycle(1, 'running', 'boot'));
        assert.ok(dialog.open);
        send(false, cycle(1, 'success', 'boot', 0.84));
        context.forgetDirectResources(client);
        send(true);
        send(false, { threshold: 0.76 });
        assert.deepEqual(observed().map(event => event.threshold), [0.84, 0.76]);
    });

    for (const result of ['success', 'failure', 'cancelled']) {
        it('matches a GET start with the correct terminal event without polling: ' + result, async () => {
            const { client, context, send, dialog, timers, observed, notices } = calibrationSession();
            let reads = 0;
            client.request = async () => {
                reads++;
                return sensingState(true, cycle(21, 'running'));
            };
            await context.beginCalibration();
            send(false, cycle(20, 'success'));
            assert.ok(dialog.open);
            assert.equal(notices.length, 0);
            send(false, { ...cycle(21, result, 'manual', 0.74), ready: false });
            assert.equal(notices.length, result === 'failure' ? 1 : 0);
            send(false, cycle(21, result, 'manual', 0.74));
            send(false, cycle(21, 'success', 'manual', 0.74));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.equal(reads, 1);
            assert.equal(notices.length, result === 'failure' ? 1 : 0);
            assert.deepEqual(observed().map(event => event.threshold), result === 'success' ? [0.74] : []);
        });
    }

    it('does not notify historical failures on connect or when the stream skips to another ID', () => {
        const { send, notices, observed } = calibrationSession();
        send(false, cycle(2, 'failure'));
        send(true, cycle(3, 'running'));
        send(false, cycle(4, 'failure'));
        assert.deepEqual(notices, []);
        assert.deepEqual(observed(), []);
    });

    async function completedLegacyCycle() {
        const f = calibrationSession();
        f.client.request = async () => sensingState(true, { threshold: 0.62 });
        await f.context.beginCalibration();
        f.client.request = async () => sensingState(false, { threshold: 0.74 });
        await f.nextTimer();
        assert.deepEqual(f.observed().map(event => event.threshold), [0.74]);
        return f;
    }

    it('isolates a legacy replay across traffic sources and Wi-Fi raw destinations', async () => {
        for (const [first, second] of [
            [{ traffic_generator_mode: 'ping' }, { traffic_generator_mode: 'dns' }],
            [{ traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: 'auto' },
                { traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: '02:00:00:00:00:01' }]
        ]) {
            for (const repeats of [0, 1, 3]) {
                const { context, client, dialog, send, observed, timers, nextTimer } = calibrationSession();
                let device = sensingState(true, first);
                client.request = async () => ({ ...device });
                await context.beginCalibration();
                device = sensingState(false, { ...first, threshold: 0.74 });
                await nextTimer();
                device = sensingState(true, { ...second, threshold: 0.74 });
                send(true, first);
                await new Promise(resolve => setImmediate(resolve));
                context.hideCalibrationDialog(true);
                for (let n = 0; n < repeats; n++) send(true, first);
                send(false, { ...first, ready: false, threshold: 0.74 });
                send(false, { ...first, threshold: 0.74 });
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(dialog.opens, 2);
                assert.equal(dialog.open, false);
                assert.equal(timers.size, 1);
                assert.ok(context.calibrationActive());
                assert.deepEqual(observed().map(e => e.threshold), [0.74]);
                send(true, device);
                send(false, { ...first, threshold: 0.74 });
                await new Promise(resolve => setImmediate(resolve));
                assert.ok(context.calibrationActive());
                device = sensingState(false, { ...second, threshold: 0.81 });
                send(false, device);
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(timers.size, 0);
                assert.deepEqual(observed().map(e => e.threshold), [0.74, 0.81]);
            }
        }
    });

    for (const timing of ['during verification', 'after verification']) {
        it('ignores repeated legacy starts until the replay reaches its idle boundary ' + timing, async () => {
            const { context, client, dialog, send, observed, timers } = await completedLegacyCycle();
            const check = Promise.withResolvers();
            let reads = 0;
            client.request = async () => ++reads === 1 ? check.promise : sensingState(true, { threshold: 0.74 });
            send(true, { threshold: 0.62 });
            if (timing === 'during verification') send(true, { threshold: 0.62 });
            check.resolve(sensingState(true, { threshold: 0.74 }));
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(dialog.open);
            context.hideCalibrationDialog(true);
            send(true, { threshold: 0.62 });
            send(false, { threshold: 0.74, ready: false });
            send(false, { threshold: 0.74 });
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(context.calibrationActive());
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 1);
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
            send(true, { threshold: 0.74 });
            send(false, { threshold: 0.86 });
            assert.deepEqual(observed().map(event => event.threshold), [0.74, 0.86]);
            assert.equal(timers.size, 0);
        });
    }

    for (const outcome of ['idle', 'offline', 'active']) {
        it('keeps a second legacy start arriving during a replay check returning ' + outcome, async () => {
            const { context, client, dialog, send, observed, timers } = await completedLegacyCycle();
            const check = Promise.withResolvers();
            let reads = 0;
            client.request = async () => ++reads === 1 ? check.promise : sensingState(true, { threshold: 0.74 });
            send(true, { threshold: 0.62 });
            send(false, { threshold: 0.74 });
            send(true, { threshold: 0.74 });
            if (outcome === 'offline') check.reject(new Error('offline'));
            else check.resolve(sensingState(outcome === 'active', { threshold: 0.74 }));
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(dialog.open && context.calibrationActive());
            assert.equal(timers.size, 1);
            assert.ok(reads <= 2);
            client.request = async () => sensingState(false, { threshold: 0.86 });
            send(false, { threshold: 0.86 });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => event.threshold), [0.74, 0.86]);
        });
    }

    for (const count of [1, 2]) {
        it('does not authorize a POST from an interrupted GET after cancelling ' + count + ' diagnostic reads', async () => {
            const { context, client, dialog, send } = await completedLegacyCycle();
            const old = Promise.withResolvers();
            const current = Promise.withResolvers();
            const methods = [];
            client.request = async (method, resource, data, { signal }) => {
                methods.push(method);
                if (method === 'post') return { accepted: true };
                if (methods.length === 1) return old.promise;
                if (signal) return new Promise((resolve, reject) => {
                    signal.addEventListener('abort', () => reject(signal.reason));
                });
                return current.promise;
            };
            const starting = context.beginCalibration();
            const checks = Array.from({ length: count }, () => {
                const controller = new AbortController();
                const read = context.readSensing(client, { signal: controller.signal, refreshControls: true });
                return { controller, cancelled: assert.rejects(read, { name: 'AbortError' }) };
            });
            send(true, { threshold: 0.74 });
            for (const check of checks.reverse()) check.controller.abort();
            old.resolve(sensingState(false, { threshold: 0.74 }));
            await new Promise(resolve => setImmediate(resolve));
            current.resolve(sensingState(true, { threshold: 0.74 }));
            await Promise.all([starting, ...checks.map(check => check.cancelled)]);
            assert.ok(methods.every(method => method === 'get'));
            assert.ok(dialog.open && context.calibrationActive());
        });
    }

    it('checks a legacy start arriving during preflight before sending a second command', async () => {
        const { context, client, send, dialog, nextTimer, events } = calibrationSession();
        const pending = Promise.withResolvers();
        const methods = [];
        client.request = async method => {
            methods.push(method);
            if (methods.length === 2) return sensingState(false, { threshold: 0.74 });
            if (methods.length === 3) return pending.promise;
            return sensingState(true, { threshold: 0.74 });
        };
        await context.beginCalibration();
        await nextTimer();
        const starting = context.beginCalibration();
        send(true, { threshold: 0.74 });
        pending.resolve(sensingState(false, { threshold: 0.74 }));
        await starting;
        await new Promise(resolve => setImmediate(resolve));
        assert.ok(dialog.open);
        assert.ok(methods.length >= 4 && methods.length <= 5);
        assert.ok(methods.every(method => method === 'get'));
        assert.ok(!events.some(event => event.name === 'sensing_change'));
    });

    for (const threshold of [0.62, 0.74]) {
        it('keeps the next legacy cycle active through a delayed same-source replay at ' + threshold, async () => {
            const { context, client, send, dialog, nextTimer, observed } = calibrationSession();
            let device = sensingState(true, { threshold });
            client.request = async () => ({ ...device });
            await context.beginCalibration();
            device = sensingState(false, { threshold: 0.74 });
            await nextTimer();
            device = sensingState(true, { threshold: 0.74 });
            send(true, { threshold });
            await new Promise(resolve => setImmediate(resolve));
            send(false, { threshold: 0.74, ready: false });
            send(false, { threshold: 0.74 });
            await new Promise(resolve => setImmediate(resolve));
            assert.ok(dialog.open && context.calibrationActive());
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
            send(true, { threshold: 0.74 });
            send(false, { threshold: 0.87 });
            assert.deepEqual(observed().map(event => event.threshold), [0.74, 0.87]);
        });
    }

    it('schedules a bounded check when another legacy start interrupts both GETs', async () => {
        const { context, client, dialog, send, observed, timers, nextTimer } = await completedLegacyCycle();
        const checks = [Promise.withResolvers(), Promise.withResolvers()];
        let reads = 0;
        client.request = async () => checks[reads++]?.promise || sensingState(true, { threshold: 0.74 });
        send(true, { threshold: 0.62 });
        for (const check of checks) {
            send(false, { threshold: 0.74 });
            send(true, { threshold: 0.74 });
            check.resolve(sensingState(false, { threshold: 0.74 }));
            await new Promise(resolve => setImmediate(resolve));
        }
        assert.equal(reads, 2);
        assert.equal(timers.size, 1);
        await nextTimer();
        assert.ok(dialog.open && context.calibrationActive());
        assert.equal(reads, 3);
        assert.deepEqual(observed().map(event => event.threshold), [0.74]);
    });

    it('coalesces repeated legacy starts until the scheduled retry after a lost response', async () => {
        const { client, dialog, send, timers, nextTimer } = await completedLegacyCycle();
        let reads = 0;
        client.request = async () => {
            if (++reads === 1) throw new Error('offline');
            return sensingState(true, { threshold: 0.74 });
        };
        send(true, { threshold: 0.62 });
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(timers.size, 1);
        for (let i = 0; i < 4; i++) send(true, { threshold: 0.62 });
        assert.equal(reads, 1);
        assert.equal(timers.size, 1);
        await nextTimer();
        assert.equal(reads, 2);
        assert.equal(dialog.open, true);
    });

    it('keeps an earlier manual threshold out of an unseen calibration after a rejected edit', async () => {
        const { context, client, send, observed } = calibrationSession();
        client.request = async (method, resource, fields) => {
            if (fields.threshold === 0.81) return { accepted: true };
            throw Object.assign(new Error('Busy'), { code: 'http_409' });
        };
        await context.writeSensing(client, { threshold: 0.81 });
        await assert.rejects(context.writeSensing(client, { threshold: 0.72 }), { code: 'http_409' });
        // The start preceded both edits, and its event arrived after the HTTP responses.
        send(true, { threshold: 0.62 });
        send(false, { threshold: 0.81 });
        assert.deepEqual(observed(), []);
    });

    for (const echo of ['before rejection', 'after rejection']) {
        it('remembers the last successful idle edit when its echo arrives ' + echo, async () => {
            const { context, client, send, observed } = calibrationSession();
            const ack = Promise.withResolvers();
            client.request = async (method, resource, fields) => fields.threshold === 0.81
                ? { accepted: true } : ack.promise;
            await context.writeSensing(client, { threshold: 0.81 });
            const pending = context.writeSensing(client, { threshold: 0.72 });
            if (echo === 'before rejection') send(false, { threshold: 0.81 });
            ack.reject(Object.assign(new Error('Busy'), { code: 'http_409' }));
            await assert.rejects(pending, { code: 'http_409' });
            if (echo === 'after rejection') send(false, { threshold: 0.81 });
            send(true, { threshold: 0.81 });
            send(false, { threshold: 0.74 });
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
        });
    }

    it('restores a rejected threshold without waiting for a device echo', async () => {
        const { fields, focus, blur, reads, settle, conn, writes } = pendingMotionCounts({ delayReads: true });
        const input = fields['sense-threshold'];
        focus(input);
        input.value = '0.81';
        input.dispatchEvent(new Event('change'));
        blur(input);
        await settle(0, Object.assign(new Error('Busy'), { code: 'http_429' }));
        assert.equal(reads.length, 1);
        reads[0].resolve(sensingState(false, { threshold: 0.32 }));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(Number(input.value), 0.32);
        assert.equal(conn.threshold, 0.32);
        assert.deepEqual(writes, [{ threshold: 0.81 }]);
    });

    it('never reports a superseded observation on a late rejection', async () => {
        const { context, client, send, observed } = calibrationSession();
        const ack = Promise.withResolvers();
        client.request = () => ack.promise;
        send(true, cycle(15, 'running'));
        send(false, { ...cycle(15, 'success'), ready: false });
        const pending = context.writeSensing(client, { threshold: 0.81 });
        send(false, cycle(15, 'success'));
        send(true, cycle(16, 'running'));
        ack.reject(Object.assign(new Error('Busy'), { code: 'http_409' }));
        await assert.rejects(pending, { code: 'http_409' });
        assert.deepEqual(observed(), []);
        send(false, cycle(16, 'success', 'manual', 0.77));
        assert.deepEqual(observed().map(event => event.threshold), [0.77]);
    });

    for (const code of ['http_409', 'http_422', 'busy', 'timeout']) {
        it('distinguishes rejected and uncertain manual threshold writes: ' + code, async () => {
            const { context, client, send, observed } = calibrationSession();
            client.request = async () => { throw Object.assign(new Error(code), { code }); };
            await assert.rejects(context.writeSensing(client, { threshold: 0.81 }), { code });
            send(false, { threshold: 0.62 });
            send(true, { threshold: 0.62 });
            send(false, { threshold: 0.74, ready: false });
            send(false, { threshold: 0.74 });
            assert.deepEqual(observed().map(event => event.threshold), code === 'timeout' ? [] : [0.74]);
        });
    }

    for (const when of ['before readiness', 'after readiness', 'during calibration']) {
        it('preserves the observed threshold when the edit is rejected ' + when, async () => {
            for (const fields of [{ threshold: 0.81 }, { detector: 'high_accuracy' }]) {
                const { context, client, send, observed, timers } = calibrationSession();
                const ack = Promise.withResolvers();
                client.request = () => ack.promise;
                send(true, cycle(15, 'running'));
                const end = { ...cycle(15, 'success', 'manual', 0.71), ready: false };
                if (when !== 'during calibration') send(false, end);
                const write = context.writeSensing(client, fields);
                if (when === 'during calibration') send(false, end);
                if (when !== 'before readiness') send(false, { ...end, ready: true });
                assert.deepEqual(observed(), []);
                ack.reject(Object.assign(new Error('Busy'), { code: 'http_429' }));
                await assert.rejects(write, { code: 'http_429' });
                if (when === 'before readiness') send(false, { ...end, ready: true });
                assert.deepEqual(observed().map(event => event.threshold), [0.71]);
                assert.equal(timers.size, 0);
                send(false, { ...end, ready: true });
                assert.equal(observed().length, 1);
            }
        });
    }

    for (const first of ['accepted', 'pending', 'uncertain', 'rejected']) {
        it('does not undo a previous edit after another rejection: first write ' + first, async () => {
            const { context, client, send, observed } = calibrationSession();
            const ack = Promise.withResolvers();
            client.request = async (method, resource, fields) => {
                if (fields.threshold === 0.81) {
                    if (first === 'pending') return ack.promise;
                    if (first === 'accepted') return { accepted: true };
                    if (first === 'uncertain') throw Object.assign(new Error('offline'), { code: 'timeout' });
                }
                throw Object.assign(new Error('Busy'), { code: 'http_409' });
            };
            send(true, cycle(16, 'running'));
            const write = context.writeSensing(client, { threshold: 0.81 });
            if (first === 'accepted') await write;
            else if (first !== 'pending') await assert.rejects(write);
            await assert.rejects(context.writeSensing(client, { threshold: 0.72 }), { code: 'http_409' });
            send(false, cycle(16, 'success', 'manual', 0.81));
            if (first === 'pending') {
                assert.deepEqual(observed(), []);
                ack.resolve({ accepted: true });
                await write;
            }
            assert.deepEqual(observed().map(event => event.threshold), first === 'rejected' ? [0.81] : []);
        });
    }

    it('does not count the idle snapshot during a detector change with an unseen start', async () => {
        const { context, client, send, observed } = calibrationSession();
        await context.writeSensing(client, { detector: 'high_accuracy' });
        send(true, { threshold: 0.62 });
        send(false, { threshold: 0.62 });
        send(false, { detector: 'high_accuracy', threshold: 0.50 });
        assert.deepEqual(observed(), []);
    });

    for (const response of ['still active', 'offline']) {
        it('rechecks once if the real end arrives during idle verification: ' + response, async () => {
            const { context, client, send, dialog, timers, observed } = calibrationSession();
            const pending = Promise.withResolvers();
            let reads = 0;
            client.request = async () => {
                if (++reads === 1) return sensingState(true, { threshold: 0.62 });
                if (reads === 2) return pending.promise;
                return sensingState(false, { threshold: 0.74 });
            };
            await context.beginCalibration();
            send(false, { threshold: 0.62 });
            send(false, { threshold: 0.74, ready: false });
            send(false, { threshold: 0.74 });
            if (response === 'offline') pending.reject(new Error('offline'));
            else pending.resolve(sensingState(true, { threshold: 0.62 }));
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(reads, 3);
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
        });
    }

    it('can confirm a real end after an earlier idle event failed verification', async () => {
        const { context, client, dialog, send, timers, observed } = calibrationSession();
        let gets = 0;
        client.request = async () => {
            gets++;
            if (gets === 1) return sensingState(true);
            if (gets === 2) throw new Error('offline');
            return sensingState(false, { threshold: 0.74 });
        };
        await context.beginCalibration();
        send(false);
        await new Promise(resolve => setImmediate(resolve));
        assert.ok(dialog.open);
        assert.deepEqual(observed(), []);
        send(false, { threshold: 0.74 });
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(gets, 3);
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        assert.deepEqual(observed().map(event => event.threshold), [0.74]);
    });

    it('keeps the confirmation check when an idle event follows the acknowledgement', async () => {
        const { context, client, send, nextTimer, dialog, timers } = calibrationSession();
        await context.beginCalibration();
        send(false);
        assert.equal(timers.size, 1);
        assert.equal(context.calibrationActive(), true);
        client.request = async () => sensingState(true);
        await nextTimer();
        assert.equal(dialog.open, true);
    });

    it('releases the controls if both sensing events precede the command acknowledgement', async () => {
        const { client, context, send, timers, observed } = calibrationSession();
        client.request = async method => {
            if (method === 'get') return sensingState(false);
            send(true);
            send(false);
            return { accepted: true };
        };
        await context.beginCalibration();
        assert.equal(context.calibrationActive(), false);
        assert.equal(timers.size, 0);
        assert.equal(observed().length, 1);
    });

    it('does not request calibration during raw collection or after a session change', async () => {
        const { context, client, setClient, observed, notices } = calibrationSession();
        const methods = [];
        client.request = async method => {
            methods.push(method);
            return sensingState(false, { mode: 'csi_collection' });
        };
        await context.beginCalibration();
        assert.deepEqual(methods, ['get']);
        assert.equal(notices.length, 1);
        assert.equal(context.calibrationActive(), false);
        const earlier = Promise.withResolvers();
        client.request = () => earlier.promise;
        const read = context.readSensing(client);
        setClient({ connected: true, capabilities: client.capabilities });
        earlier.resolve(sensingState(true));
        await assert.rejects(read, { code: 'disconnected' });
        assert.equal(context.calibrationActive(), false);
        assert.equal(observed().length, 0);
    });

    it('explains why manual calibration cannot start when sensing is disabled, incompatible, or incomplete', async () => {
        for (const state of [{ enabled: false }, { enabled: false, calibrating: true },
            { detector: 'high_accuracy' }, { mode: undefined }, { calibrating: undefined }]) {
            const { context, client, events, notices, send } = calibrationSession();
            send(false);
            const methods = [];
            client.request = async method => {
                methods.push(method);
                return sensingState(false, state);
            };
            await context.beginCalibration();
            assert.deepEqual(methods, ['get']);
            assert.equal(context.calibrationActive(), false);
            assert.equal(notices.length, 1);
            assert.equal(events.length, 0);
        }
    });

    for (const [scenario, outcome] of [
        ['applied', 'success'],
        ['replaced', 'unconfirmed'],
        ['interrupted twice', 'unconfirmed'],
        ['missing target', 'unconfirmed']
    ]) {
        it('verifies the raw Wi-Fi target independently of matching sensing events when ' + scenario, async () => {
            const { client, context, fields, send, events, dialog, nextTimer, timers, run, notices } = sensingEditor();
            const select = fields['sense-raw-target'];
            select.options = [];
            const desired = '02:00:00:00:00:01';
            const reported = scenario === 'replaced' ? '02:00:00:00:00:02' : desired;
            const raw = { traffic_generator_mode: 'wifi_raw' };
            const stale = { ...raw, traffic_generator_target_mac: desired };
            send(false, { ...raw, traffic_generator_target_mac: 'auto' });
            let writes = 0, reads = 0;
            client.request = async (method, resource, data) => {
                assert.equal(resource, 'sensing');
                if (method === 'patch') {
                    writes++;
                    assert.equal(data.traffic_generator_target_mac, desired);
                    return { accepted: true };
                }
                reads++;
                if (scenario === 'missing target') return sensingState(false, raw);
                if (reads === 1 || scenario === 'interrupted twice') send(false, stale);
                return sensingState(true, { ...raw, traffic_generator_target_mac: reported });
            };
            select.value = desired;
            assert.ok(await context.monitorChangeRawTarget());
            const accepted = notices.length;
            send(false, stale);
            context.applySysinfo(stale);
            const results = () => events.filter(event => event.name === 'configure_change').map(event => event.result);
            assert.deepEqual(results(), ['accepted']);
            const attempts = run('CONFIG_VERIFICATION_MAX_ATTEMPTS');
            for (let attempt = 0; attempt < attempts && run('pendingConfigVerification'); attempt++) {
                assert.ok(timers.size, 'An unfinished verification must have a retry scheduled');
                await nextTimer();
            }
            assert.deepEqual(results(), ['accepted', outcome]);
            assert.equal(writes, 1);
            const expectedReads = scenario === 'replaced' ? attempts + 1 : scenario === 'missing target' ? attempts : 2;
            assert.equal(reads, expectedReads);
            assert.equal(run('pendingConfigVerification'), null);
            if (outcome === 'unconfirmed') assert.equal(notices.length, accepted + 1);
            if (scenario === 'replaced' || scenario === 'applied') {
                assert.equal(select.value, reported);
                assert.ok(dialog.open);
            }
        });
    }

    it('shares the diagnostic report sensing read with calibration controls and later events', async () => {
        for (const event of [false, true]) {
            const { context, client, dialog, fields, send, nextTimer, timers } = calibrationSession();
            send(false);
            let reads = 0;
            client.request = async (method, resource, params, options) => {
                if (resource !== 'sensing') return {};
                reads++;
                assert.equal(options.timeoutMs, 5000);
                assert.ok(options.signal instanceof AbortSignal);
                if (event) send(true, { threshold: 0.81 });
                return sensingState(!event, { threshold: 0.74 });
            };
            const pending = context.monitorStartDiagnosticReport({ sampleDurationSec: 1 });
            await nextTimer();
            const report = await pending;
            assert.equal(reads, 1);
            assert.equal(report.sensing.calibrating, true);
            assert.equal(report.sensing.threshold, event ? 0.81 : 0.74);
            assert.equal(Number(fields['sense-threshold'].value), report.sensing.threshold);
            assert.ok(dialog.open && context.calibrationActive());
            assert.equal(timers.size, 1);
            client.request = async () => sensingState(false);
            send(false);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(timers.size, 0);
        }
    });

    for (const order of ['confirmation first', 'cancellation first']) {
        it('keeps the calibration confirmation when cancelling a newer diagnostic GET: ' + order, async () => {
            const { client, context, nextTimer, dialog, timers, send, fields, observed } = calibrationSession();
            const confirmed = Promise.withResolvers(), sampling = Promise.withResolvers();
            const report = context.monitorStartDiagnosticReport({ sampleDurationSec: 2, sampleIntervalMs: 2000 });
            await context.beginCalibration();
            let reads = 0;
            client.request = async (method, resource, data, options) => {
                if (resource !== 'sensing') return {};
                assert.equal(method, 'get');
                reads++;
                if (!options.signal) return confirmed.promise;
                sampling.resolve(options.signal);
                return new Promise((resolve, reject) => {
                    options.signal.addEventListener('abort', () => reject(options.signal.reason), { once: true });
                });
            };
            await nextTimer();
            await nextTimer();
            const signal = await sampling.promise;
            const active = sensingState(true, { threshold: 0.62 });
            if (order === 'confirmation first') confirmed.resolve(active);
            await new Promise(resolve => setImmediate(resolve));
            context.monitorCancelDiagnosticReport();
            assert.equal(await report, null);
            assert.ok(signal.aborted);
            await new Promise(resolve => setImmediate(resolve));
            if (order === 'cancellation first') confirmed.resolve(active);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(reads, 2);
            assert.ok(dialog.open && context.calibrationActive());
            assert.equal(Number(fields['sense-threshold'].value), 0.62);
            assert.equal(timers.size, 1);
            send(true, active);
            send(false, { threshold: 0.74 });
            assert.deepEqual(observed().map(event => event.threshold), [0.74]);
            assert.equal(timers.size, 0);
        });
    }

    it('withdraws cancelled reads without undoing a newer event or a settings write', async () => {
        for (const change of ['event', 'write', 'another GET']) {
            const { client, context, send, dialog, fields } = calibrationSession();
            const controller = new AbortController();
            const first = Promise.withResolvers(), second = Promise.withResolvers();
            let gets = 0;
            client.request = async method => {
                if (method === 'patch') return { accepted: true };
                gets++;
                if (gets === 1) return first.promise;
                if (gets === 2) return second.promise;
                return sensingState(true, { threshold: 0.76 });
            };
            const read = context.readSensing(client, { refreshControls: true });
            const cancelled = context.readSensing(client, { signal: controller.signal, refreshControls: true });
            first.resolve(sensingState(false));
            await new Promise(resolve => setImmediate(resolve));
            if (change === 'event') send(true, { threshold: 0.76 });
            if (change === 'write') await context.writeSensing(client, { threshold: 0.81 });
            if (change === 'another GET') await context.readSensing(client, { refreshControls: true });
            controller.abort();
            second.resolve(sensingState(false));
            await assert.rejects(cancelled, { name: 'AbortError' });
            if (change === 'write') {
                await assert.rejects(read, { code: 'settings_changed' });
                assert.equal(dialog.open, false);
            } else {
                assert.equal((await read).threshold, 0.76);
                assert.equal(Number(fields['sense-threshold'].value), 0.76);
                assert.ok(dialog.open);
            }
        }
    });

    it('does not send a cancelled sensing GET queued behind a write', async () => {
        const { client, context, dialog, timers } = calibrationSession();
        const ack = Promise.withResolvers();
        const controller = new AbortController();
        const methods = [];
        client.request = async method => {
            methods.push(method);
            return method === 'patch' ? ack.promise : sensingState(true);
        };
        const write = context.writeSensing(client, { motion_on_hits: 6, motion_off_hits: 4 });
        const read = context.readSensing(client, { signal: controller.signal });
        controller.abort();
        ack.resolve({ accepted: true });
        await write;
        await assert.rejects(read, { name: 'AbortError' });
        assert.deepEqual(methods, ['patch']);
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
    });

    it('aborts the diagnostic sensing read on cancellation and keeps subsequent calibration events live', async () => {
        const { context, client, dialog, send, nextTimer, timers } = calibrationSession();
        const started = Promise.withResolvers();
        client.request = async (method, resource, params, options) => {
            if (resource !== 'sensing') return {};
            started.resolve(options.signal);
            return new Promise((resolve, reject) => {
                options.signal.addEventListener('abort', () => reject(options.signal.reason), { once: true });
            });
        };
        const pending = context.monitorStartDiagnosticReport({ sampleDurationSec: 1 });
        await nextTimer();
        const signal = await started.promise;
        context.monitorCancelDiagnosticReport();
        assert.equal(await pending, null);
        assert.ok(signal.aborted);
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        send(true);
        assert.ok(dialog.open);
        assert.equal(timers.size, 1);
    });

    it('observes calibration in a settings verification read without overriding a newer event', async () => {
        for (const newer of [false, true]) {
            const { client, context, dialog, send, nextTimer, run } = calibrationSession();
            client.request = async () => {
                if (newer) send(false, { traffic_generator_target_mac: 'auto' });
                return sensingState(true, { traffic_generator_target_mac: 'auto' });
            };
            context.beginConfigVerification('update_sensing', state => state.traffic_generator_target_mac === 'auto', {}, 'sensing');
            await nextTimer();
            assert.equal(dialog.open, !newer);
            assert.equal(run('pendingConfigVerification'), null);
        }
    });

    it('blocks a duplicate start before POST and reconciles a racing 409 without a second POST', async () => {
        for (const busy of [true, false]) {
            const { context, client, events, dialog, send, observed } = calibrationSession();
            let posts = 0;
            client.request = async method => {
                if (method === 'get') return sensingState(busy || posts > 0);
                posts++;
                throw Object.assign(new Error('Busy'), { code: 'http_409' });
            };
            await context.beginCalibration();
            assert.ok(dialog.open);
            await context.beginCalibration();
            assert.equal(posts, busy ? 0 : 1);
            assert.deepEqual(events.filter(e => e.name === 'sensing_change').map(e => e.error_type), busy ? [] : ['http_409']);
            client.request = async method => {
                assert.equal(method, 'get');
                return sensingState(false);
            };
            send(false);
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(observed().length, 1);
        }
    });

    it('refreshes sensing controls after a 409 and preserves newer events during recovery', async () => {
        for (const newer of [false, true]) {
            const { client, context, send, fields, dialog } = calibrationSession();
            const methods = [];
            client.request = async method => {
                methods.push(method);
                if (method === 'post') throw Object.assign(new Error('Busy'), { code: 'http_409' });
                if (methods.length === 1) return sensingState(false);
                if (newer) send(true, { threshold: 0.59 });
                return sensingState(true, { threshold: 0.47 });
            };
            await context.beginCalibration();
            assert.deepEqual(methods, ['get', 'post', 'get']);
            assert.ok(dialog.open);
            assert.equal(Number(fields['sense-threshold'].value), newer ? 0.59 : 0.47);
        }
    });

    for (const verificationFirst of [true, false]) {
        const order = verificationFirst ? 'before' : 'after';
        it(`uses the latest sensing read when settings verification starts ${order} the manual check`, async () => {
            for (const state of [sensingState(true), sensingState(false, { detector: 'high_accuracy' }),
                sensingState(false, { enabled: false })]) {
                for (const latestRespondsFirst of [false, true]) {
                    const { client, context, dialog, fields, nextTimer, send } = calibrationSession();
                    send(false);
                    const reads = [Promise.withResolvers(), Promise.withResolvers()];
                    const methods = [];
                    client.request = async method => {
                        methods.push(method);
                        if (methods.length === 3 && method === 'get') {
                            return { ...state, threshold: 0.59, traffic_generator_target_mac: 'auto' };
                        }
                        return method === 'post' ? { accepted: true } : reads[methods.length - 1].promise;
                    };
                    context.beginConfigVerification('update_sensing', s => s.traffic_generator_target_mac === 'auto', {}, 'sensing');
                    if (verificationFirst) await nextTimer();
                    const start = context.beginCalibration();
                    if (!verificationFirst) await nextTimer();
                    assert.deepEqual(methods, ['get', 'get']);

                    const snapshots = [sensingState(false), { ...state, threshold: 0.59 }];
                    for (const index of latestRespondsFirst ? [1, 0] : [0, 1]) {
                        reads[index].resolve({ ...snapshots[index], traffic_generator_target_mac: 'auto' });
                        await new Promise(resolve => setImmediate(resolve));
                    }
                    await start;
                    assert.deepEqual(methods, verificationFirst ? ['get', 'get', 'get'] : ['get', 'get']);
                    assert.equal(dialog.open, state.calibrating);
                    assert.equal(context.calibrationActive(), state.calibrating);
                    assert.equal(fields['sense-detector'].value, state.detector);
                    assert.equal(Number(fields['sense-threshold'].value), 0.59);
                }
            }
        });
    }

    it('never starts calibration from a cached idle state if the latest sensing request fails', async () => {
        for (const failFirst of [true, false]) {
            const { context, client, send, dialog } = calibrationSession();
            send(false);
            const earlier = Promise.withResolvers();
            const latest = Promise.withResolvers();
            const methods = [];
            client.request = async method => {
                methods.push(method);
                return methods.length === 1 ? earlier.promise : latest.promise;
            };
            const start = context.beginCalibration();
            const verify = assert.rejects(context.readSensing(client), { message: 'Network unavailable' });
            if (failFirst) latest.reject(new Error('Network unavailable'));
            else earlier.resolve(sensingState(false));
            await new Promise(resolve => setImmediate(resolve));
            if (failFirst) earlier.resolve(sensingState(false));
            else latest.reject(new Error('Network unavailable'));
            await Promise.all([start, verify]);
            assert.deepEqual(methods, ['get', 'get']);
            assert.equal(dialog.open, false);
            assert.equal(context.calibrationActive(), false);
        }
    });

    it('keeps the new calibration confirmation when an earlier recheck fails late', async () => {
        const { send, context, client, nextTimer, dialog, log, timers } = calibrationSession();
        const earlier = Promise.withResolvers();
        const request = client.request;
        send(true);
        client.request = () => earlier.promise;
        await nextTimer();
        send(false);
        client.request = request;
        await context.beginCalibration();
        earlier.reject(new Error('offline'));
        await new Promise(resolve => setImmediate(resolve));
        assert.ok(context.calibrationActive());
        assert.equal(timers.size, 1);
        await context.beginCalibration();
        assert.deepEqual(log, [['get', 'sensing'], ['post', 'sensing/calibrations']]);
        client.request = async () => sensingState(true);
        await nextTimer();
        assert.ok(dialog.open);
    });

    it('recovers from an incomplete sensing recheck for both active and unconfirmed calibrations', async () => {
        for (const active of [true, false]) {
            const { send, context, client, nextTimer, dialog, observed, timers } = calibrationSession();
            if (active) send(true);
            else await context.beginCalibration();
            client.request = async () => sensingState(false, { calibrating: undefined });
            await nextTimer();
            assert.equal(observed().length, 0);
            if (active) {
                assert.ok(dialog.open && context.calibrationActive());
                assert.equal(timers.size, 1);
                client.request = async () => sensingState(false);
                await nextTimer();
            }
            assert.equal(dialog.open, false);
            assert.equal(context.calibrationActive(), false);
            assert.equal(timers.size, 0);
            assert.equal(observed().length, active ? 1 : 0);
        }
    });

    it('retries a failed calibration recheck while the manual sensing check is still pending', async () => {
        const { send, context, client, nextTimer, dialog, timers, observed } = calibrationSession();
        const initial = Promise.withResolvers();
        const methods = [];
        client.request = async method => {
            methods.push(method);
            if (methods.length === 1) return initial.promise;
            if (methods.length === 2) throw new Error('offline');
            return sensingState(false, { threshold: 0.48 });
        };
        const start = context.beginCalibration();
        send(true);
        await nextTimer();
        initial.resolve(sensingState(false));
        await start;
        assert.deepEqual(methods, ['get', 'get']);
        assert.ok(dialog.open && context.calibrationActive());
        assert.equal(timers.size, 1);
        await nextTimer();
        assert.deepEqual(methods, ['get', 'get', 'get']);
        assert.equal(dialog.open, false);
        assert.equal(context.calibrationActive(), false);
        assert.equal(timers.size, 0);
        assert.deepEqual(observed().map(event => event.threshold), [0.48]);
    });

    it('ignores sensing events with missing or non-boolean calibration state during a recheck', async () => {
        for (const invalid of [{}, { calibrating: 'false' }]) {
            const { send, context, client, fields, nextTimer, dialog, timers, observed } = calibrationSession();
            const pending = Promise.withResolvers();
            client.request = () => pending.promise;
            send(true, { threshold: 0.43 });
            const snapshots = context.directResourceSession(client).snapshots;
            const active = snapshots.get('sensing');
            await nextTimer();
            context.ingestDirectEvent('sensing', { detector: 'high_accuracy', threshold: 0.88, ...invalid });
            assert.ok(dialog.open && context.calibrationActive());
            assert.equal(fields['sense-detector'].value, 'lightweight');
            assert.equal(Number(fields['sense-threshold'].value), 0.43);
            assert.equal(snapshots.get('sensing'), active);
            assert.deepEqual(observed(), []);
            pending.resolve(sensingState(false, { threshold: 0.53 }));
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(dialog.open, false);
            assert.equal(context.calibrationActive(), false);
            assert.equal(timers.size, 0);
            assert.equal(snapshots.get('sensing').threshold, 0.53);
            assert.equal(Number(fields['sense-threshold'].value), 0.53);
            assert.deepEqual(observed().map(event => event.threshold), [0.53]);
        }
    });

    it('rechecks slow calibrations until idle and ignores outdated reads and unconfirmed starts', async () => {
        const { send, context, dialog, delay, client, nextTimer, observed, timers } = calibrationSession();
        send(true);
        client.request = async () => sensingState(true);
        await nextTimer();
        assert.ok(dialog.open && !delay.hidden);
        client.request = async () => { send(false); return sensingState(true); };
        await nextTimer();
        assert.equal(dialog.open, false);
        assert.equal(timers.size, 0);
        client.request = async method => method === 'get' ? sensingState(false) : { accepted: true };
        await context.beginCalibration();
        client.request = async () => { throw new Error('offline'); };
        await nextTimer();
        assert.equal(context.calibrationActive(), false);
        assert.equal(observed().length, 1);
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

    it('uses the reported motion state, updates the energy gauge, and records readiness only once', () => {
        const { context, conn, setClient, element, notices, events } = session();
        setClient({ connected: true });
        let reported = 0;
        context.window.gameOnTelemetry = () => reported++;
        context.ingestDirectEvent('motion', { score: 0.8, state: 'idle', evaluation_interval_ms: 200, timestamp_ms: 40 });
        assert.equal(conn.motion, false);
        assert.equal(element('energy-fill').style.width, '80%');
        assert.equal(element('game-motion-fill').style.transitionDuration, '0.2s');
        context.ingestDirectEvent('motion', { score: 0.1, state: 'motion' });
        assert.equal(conn.motion, true);
        assert.equal(element('motion-label').classes.has('motion'), true);
        context.ingestDirectEvent('motion', { score: 1.1 });
        assert.equal(element('energy-fill').style.width, '100%');
        assert.equal(reported, 3);
        assert.equal(events.filter(event => event.name === 'tool_ready').length, 1);
        context.ingestDirectEvent('fault', { message: 'Runtime fault' });
        assert.equal(notices.at(-1), 'Runtime fault');
        context.ingestDirectEvent('fault', { code: 'internal_error' });
        assert.equal(notices.length, 2);
    });

    it('opens the requested live tool after connection and focuses the Monitor on an ordinary start', async () => {
        const { context, setClient, run, add, destinations, panel } = session();
        const picker = add('espectre-connection-picker[data-surface="monitor"]', { select(mode) { this.mode = mode; } });
        run("route = 'tool-theremin'");
        await context.startDetection('direct');
        assert.equal(picker.mode, 'direct');
        assert.deepEqual(destinations, ['tool-monitor']);
        run("route = 'tool-monitor'");
        context.rememberConnectionOrigin();
        assert.equal(context.connectionParams().entry_point, 'theremin');
        const changes = [];
        setClient({ connected: true, capabilities: { operations: [{ name: 'update_sensing' }] },
            async request(method, resource, data) { changes.push({ method, resource, ...data }); } });
        run("route = 'tool-monitor'");
        await context.startDetection();
        assert.deepEqual(changes, [{ method: 'patch', resource: 'sensing', enabled: true }]);
        assert.equal(destinations.at(-1), 'tool-theremin');
        await context.startDetection();
        assert.equal(panel.focused, true);
        assert.equal(panel.attributes.get('tabindex'), '-1');
        context.setDeviceView('connectivity');
        assert.equal(destinations.at(-1), 'tool-configure');
    });

    it('keeps the active view and reports an error if starting sensing fails', async () => {
        const { context, destinations, notices, setClient, conn } = session();
        context.console = { warn() {} };
        await context.startDetection();
        assert.deepEqual(destinations, ['tool-monitor']);
        setClient({ connected: true, capabilities: { operations: [{ name: 'update_sensing' }] },
            request: async () => { throw new Error('Rejected'); } });
        await context.startDetection();
        assert.deepEqual(destinations, ['tool-monitor']);
        assert.equal(notices.length, 1);
        assert.equal(conn.status, 'connected');
    });

    it('restores a rejected device name and suppresses duplicate or unchanged submissions', async () => {
        const { context, conn, setClient, element } = session();
        setClient({ connected: true });
        context.applySysinfo({ name: 'Kitchen', label: 'Desk', supports_device_config: true });
        const editor = element('configure-name-editor');
        const input = element('configure-name-input');
        let rejectChange;
        const saved = [];
        context.cfgSaveDeviceLabel = label => {
            saved.push(label);
            return new Promise(resolve => { rejectChange = () => resolve(false); });
        };
        context.startDeviceNameEdit('configure');
        input.value = '  Desk ';
        await context.saveDeviceNameOnBlur('configure');
        assert.deepEqual(saved, []);
        context.startDeviceNameEdit('configure');
        input.value = '';
        const pending = context.saveDeviceNameOnBlur('configure');
        assert.equal(editor.attributes.get('aria-busy'), 'true');
        assert.equal(conn.deviceName, 'Kitchen');
        await context.saveDeviceNameOnBlur('configure');
        rejectChange();
        await pending;
        assert.deepEqual(saved, ['']);
        assert.equal(editor.attributes.get('aria-busy'), 'false');
        assert.equal(conn.deviceName, 'Desk');
        assert.equal(element('monitor-name-display').textContent, 'Desk');
    });

    it('updates Demo state after motion bursts and restores Direct selection on disconnect', async () => {
        const { context, run, element, conn, nextTimer, events, add, timers } = session();
        const picker = add('espectre-connection-picker', { select(value) { this.mode = value; } });
        context.connectDemo('live');
        await nextTimer();
        assert.equal(conn.status, 'connected');
        assert.equal(element('demo-tag').hidden, false);
        assert.equal(element('transport-tag').hidden, true);
        context.connectDemo();
        assert.equal(events.filter(event => event.name === 'tool_demo_start').length, 1);
        assert.equal(context.connectionTransport(), 'simulation');
        await context.startDetection();
        context.setDemoMotionHits(2, 1);
        context.simulateDemoMotion();
        for (let i = 0; i < 4; i++) await nextTimer();
        assert.equal(conn.motion, true);
        for (let i = 0; i < 10; i++) await nextTimer();
        assert.equal(conn.motion, false);
        run("route = 'tool-game'");
        context.game = { phase: 'playing', manualFlight: true };
        let resizes = 0;
        context.window.gameResizeCanvas = () => resizes++;
        context.renderConnection();
        await nextTimer();
        assert.ok(resizes > 0);
        assert.ok(conn.movement > conn.threshold);
        assert.equal(events.some(event => event.name === 'device_profile'), false);
        context.disconnect();
        assert.equal(conn.motion, false);
        assert.equal(picker.mode, 'direct');
        assert.equal(timers.size, 0);
    });

    it('binds each connection picker to its own form controls and preserves the selected panel on reattachment', () => {
        const registry = new Map();
        const modes = [...index.matchAll(/data-connection-mode="([^"]+)"/g)].map(match => match[1]);
        class Element {
            dataset = {};
            replaceChildren(fragment) { this.fragment = fragment; }
            querySelector(selector) { return this.fragment.querySelector(selector); }
            querySelectorAll(selector) { return this.fragment.querySelectorAll(selector); }
        }
        const templates = {
            'direct-connect-template'() {
                const controls = { '.js-direct-endpoint': {}, '.js-direct-endpoint-label': {} };
                return { querySelector: key => controls[key] };
            },
            'connection-picker-template'() {
                const controls = { '.transport-choice': control() };
                const radios = [];
                const panels = [];
                for (const mode of modes) {
                    const radio = control({ value: mode, dataset: { connectionMode: mode } });
                    controls[`input[data-connection-mode="${mode}"]`] = radio;
                    controls[`label[data-connection-label="${mode}"]`] = {};
                    const panel = mode === 'direct' ? new (registry.get('espectre-direct-connect'))() : control();
                    panel.dataset.connectionPanel = mode;
                    if (mode === 'direct') controls['espectre-direct-connect'] = panel;
                    radios.push(radio);
                    panels.push(panel);
                }
                return { querySelector: key => controls[key],
                    querySelectorAll: key => key === 'input[data-connection-mode]' ? radios : panels };
            }
        };
        runSiteScript('docs/web/assets/js/device-session.js', vm.createContext({
            HTMLElement: Element, customElements: { get: key => registry.get(key), define: (key, cls) => registry.set(key, cls) },
            document: { getElementById: id => ({ content: { cloneNode: templates[id] } }) }
        }));
        const names = new Set();
        for (const surface of ['monitor', 'configure']) {
            const picker = new (registry.get('espectre-connection-picker'))();
            if (surface === 'configure') picker.dataset = { surface, openView: 'connectivity' };
            picker.connectedCallback();
            const direct = picker.querySelector('espectre-direct-connect');
            direct.connectedCallback();
            const input = direct.querySelector('.js-direct-endpoint');
            assert.equal(input.id, surface + '-direct-endpoint');
            assert.equal(direct.querySelector('.js-direct-endpoint-label').htmlFor, input.id);
            assert.equal(direct.dataset.openView, picker.dataset.openView);
            const radios = picker.querySelectorAll('input[data-connection-mode]');
            for (const radio of radios) {
                assert.equal(picker.querySelector(`label[data-connection-label="${radio.value}"]`).htmlFor, radio.id);
                names.add(radio.name);
                radio.checked = true;
                radio.dispatchEvent(new Event('change'));
                const visible = picker.querySelectorAll('[data-connection-panel]').filter(panel => !panel.hidden);
                assert.deepEqual(visible.map(panel => panel.dataset.connectionPanel), [radio.value]);
            }
            picker.connectedCallback();
            direct.connectedCallback();
            assert.equal(picker.querySelector('espectre-direct-connect'), direct);
            assert.equal(direct.querySelector('.js-direct-endpoint'), input);
            picker.select('unknown');
            assert.equal(direct.hidden, false);
        }
        assert.equal(names.size, 2);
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

    it('ignores a malformed event without losing the next reading or starting a second connection', async () => {
        const f = discovery();
        const warnings = [];
        f.context.console = { warn: (...args) => warnings.push(args) };
        f.context.requestAnimationFrame = () => 1;
        await f.connect();
        await f.connect();
        f.state.stream.enqueue(new TextEncoder().encode('event: motion\ndata: [\n\n'));
        f.sendEvent('motion', { score: 0.6, state: 'motion' });
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(warnings.length, 1);
        assert.equal(f.conn.motion, true);
        assert.equal(f.conn.status, 'connected');
        assert.equal(f.requests.filter(request => request.resource === 'events').length, 1);
    });

    it('discards late search and permission answers after cancellation', async () => {
        for (const phase of ['response', 'permission']) {
            const { context, events, button, panel, choices } = discovery();
            let finish;
            const pending = new Promise(resolve => { finish = resolve; });
            context.queryLocalPeers = async () => {
                if (phase === 'response') return pending;
                throw new Error('Offline');
            };
            context.window.ESPectreBrowserSupport.localNetworkAccessState = () => pending;
            const search = context.discoverLocalPeers(button);
            await Promise.resolve();
            context.cancelDirectDiscovery({ clear: true });
            finish(phase === 'response' ? result([]) : 'denied');
            await search;
            assert.equal(button.disabled, false);
            assert.equal(panel.hidden, true);
            assert.deepEqual(choices(), []);
            assert.deepEqual(events.map(event => event.result), ['attempt', 'cancelled']);
        }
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

    async function otaConnection(otaFields = {}) {
        const f = connection({ renderSettings: true });
        const current = {};
        const target = {};
        const update = {};
        const retry = {};
        const status = {};
        const message = {};
        const channel = { value: 'release' };
        const beta = { hidden: true, disabled: true };
        const results = [];
        f.context.track = (name, data) => {
            if (name === 'ota_update_result') results.push(data.result);
        };
        f.context.document.getElementById = id => ({
            'ota-channel': channel, 'ota-beta': beta, 'cfg-ota-current': current, 'cfg-ota-target': target,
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
            current_version: '3.2.2', target_version: '', message: '', update_available: false, ...otaFields };
        await f.connect();
        await new Promise(resolve => setImmediate(resolve));
        assertState('checking');
        await available('3.2.3');
        assert.equal(update.disabled, false);
        return { ...f, update, retry, target, channel, beta, message, results, posts, assertState, sendOta, available, reconnect };
    }

    it('only offers Beta OTA when the device explicitly supports it', async () => {
        for (const fields of [{}, { beta_channel: false }, { beta_channel: 'true' }]) {
            const f = await otaConnection(fields);
            assert.deepEqual(f.beta, { hidden: true, disabled: true });
            f.channel.value = 'beta';
            f.context.startManualOtaCheck();
            await f.context.cfgOtaStart();
            assert.deepEqual(f.posts(), [['checks', 'release']]);
        }
    });

    it('checks Beta OTA only on request and requires a fresh offer before installing', async () => {
        const f = await otaConnection({ beta_channel: true });
        assert.deepEqual(f.beta, { hidden: false, disabled: false });
        assert.equal(f.channel.value, 'release');
        assert.deepEqual(f.posts(), [['checks', 'release']]);
        f.run('otaChannelChanged = true');
        f.channel.value = 'beta';
        f.context.startManualOtaCheck();
        assert.equal(f.update.disabled, true);
        await f.context.cfgOtaStart();
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'beta']]);
        await f.sendOta({ state: 'update_available', channel: 'beta', update_available: true,
            target_version: '3.2.3-86-g5ada150' });
        assert.equal(f.update.disabled, false);
        assert.equal(f.target.textContent, '3.2.3-86-g5ada150');
        await f.context.cfgOtaStart();
        assert.deepEqual(f.posts().at(-1), ['updates', 'beta']);
    });

    it('drops a Beta OTA selection after reconnecting to firmware without the channel', async () => {
        const f = await otaConnection({ beta_channel: true });
        f.run('otaChannelChanged = true');
        f.channel.value = 'beta';
        f.context.startManualOtaCheck();
        await f.sendOta({ state: 'update_available', channel: 'beta', update_available: true,
            target_version: '3.2.3-86-g5ada150' });
        await f.reconnect('3.2.4', { beta_channel: undefined, default_channel: 'preview', channel: 'preview' });
        assert.deepEqual(f.beta, { hidden: true, disabled: true });
        assert.equal(f.channel.value, 'preview');
        assert.equal(f.update.disabled, true);
        await f.context.cfgOtaStart();
        assert.deepEqual(f.posts(), [['checks', 'release'], ['checks', 'beta'], ['checks', 'preview']]);
    });

    it('keeps Beta OTA available for retry after a network error', async () => {
        const { runtime, context, channel, update, requests } = otaClient();
        context.applyOtaStatus({ state: 'up_to_date', channel: 'release', busy: false, beta_channel: true });
        runtime.run('otaChannelChanged = true');
        channel.value = 'beta';
        context.console = { warn() {} };
        const request = context.testClient.request;
        context.testClient.request = async () => { throw new Error('offline'); };
        context.startManualOtaCheck();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(channel.value, 'beta');
        assert.equal(update.disabled, true);
        context.testClient.request = request;
        context.startManualOtaCheck();
        assert.deepEqual(requests.at(-1), ['post', 'ota/checks', 'beta']);
    });

    it('resets Beta OTA on a device switch', async () => {
        const f = await otaConnection({ beta_channel: true });
        f.run('otaChannelChanged = true');
        f.channel.value = 'beta';
        f.context.adoptDeviceId('aa00bb11cc22dd33');
        assert.deepEqual(f.beta, { hidden: true, disabled: true });
        assert.equal(f.channel.value, 'release');
        await f.context.cfgOtaStart();
        assert.deepEqual(f.posts(), [['checks', 'release']]);
    });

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
            // The stream is still healthy, but no OTA result arrives.
            const stream = f.state.stream;
            const timeout = f.run('OTA_TRACKING_TIMEOUT_MS');
            for (let elapsed = 10000; elapsed < timeout; elapsed += 10000) {
                f.context.setTimeout(() => stream.enqueue(new TextEncoder().encode(': heartbeat\n\n')), 10000);
                await f.nextTimer();
                assert.deepEqual(f.results, []);
            }
            await f.nextTimer();
            assert.equal(f.state.stream, stream);
            assert.equal(f.conn.status, 'connected');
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
        let configuredTarget = 'auto';
        runtime.setClient({ connected: true, request: async (method, resource, params) => {
            calls.push({ method, resource, params });
            if (method === 'patch') configuredTarget = params.traffic_generator_target_mac;
            return { traffic_generator_target_mac: configuredTarget };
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
        assert.ok(runtime.run('pendingConfigVerification'));
        await runtime.nextTimer();
        assert.equal(calls[1].method, 'get');
        assert.equal(runtime.run('pendingConfigVerification'), null);
        select.value = 'auto';
        assert.equal(await runtime.context.monitorChangeRawTarget(), true);
        assert.equal(calls[2].params.traffic_generator_target_mac, 'auto');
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

    function breathingBandSession({ wifi = {}, events = ['presence'], operations = ['set_wifi_band'], readError, writeError } = {}) {
        const runtime = loadDeviceHttpRuntime();
        const { context, run } = runtime;
        const nodes = new Map();
        const node = name => {
            if (!nodes.has(name)) nodes.set(name, { dataset: {}, hidden: true });
            return nodes.get(name);
        };
        const policy = node('policy');
        policy.options = ['auto', '2g', '5g'].map(value => ({ value }));
        const calls = [], results = [];
        const device = {
            connected: true, band: '2g', channel: 3, band_policy: 'auto', band_change_id: 7,
            band_change_result: 'applied', band_rollback: true, band_rollback_seconds: 60, ...wifi
        };
        const client = {
            connected: true,
            capabilities: { events, resources: ['wifi', 'mqtt'], operations: operations.map(name => ({ name })) },
            request: async (method, path, body) => {
                calls.push([method, path, body?.band_policy]);
                if (method === 'put') {
                    if (writeError) throw Object.assign(new Error(), { code: writeError });
                    return { accepted: true };
                }
                if (path !== 'wifi') return {};
                if (readError) throw new Error();
                return { ...device };
            },
        };
        runtime.setClient(client);
        run("route = 'tool-breathing'");
        context.$ = selector => selector.startsWith('.js-breathing-') ? node(selector.slice('.js-breathing-'.length)) : null;
        context.track = (name, data) => { if (name === 'configure_change') results.push(data); };
        context.errorType = error => error.code;
        context.console = { warn() {} };
        runSiteScript('docs/web/assets/js/breathing-tool.js', context);
        Object.assign(context.window, {
            breathingSupportsBand: context.breathingSupportsBand, breathingRenderBand: context.breathingRenderBand,
        });
        const select = value => { policy.value = value; context.breathingRenderBand(); };
        return { ...runtime, node, policy, device, calls, results, select, apply: context.breathingApplyBand };
    }

    it('skips Wi-Fi reads and writes in Breathing on devices without the presence event', async () => {
        for (const events of [[], ['motion']]) {
            const f = breathingBandSession({ events });
            assert.equal(await f.context.refreshDirectDevice(), true);
            f.select('5g');
            await f.apply();
            assert.equal(f.node('band').hidden, true);
            assert.ok(f.calls.every(([method, path]) => method === 'get' && path !== 'wifi'));
        }
    });

    it('loads only the optional Wi-Fi resource for capable Breathing sessions', async () => {
        for (const options of [{}, { operations: [] }, { readError: true }, { wifi: { band_policy: null } }]) {
            const f = breathingBandSession(options);
            assert.equal(await f.context.refreshDirectDevice(), true);
            f.context.breathingRenderBand();
            assert.equal(f.calls.some(([, path]) => path === 'wifi'), !options.operations);
            assert.equal(f.calls.some(([, path]) => path === 'mqtt'), false);
            assert.equal(f.node('band').hidden, !!(options.operations || options.readError || options.wifi));
            f.run("conn.mode = 'demo'");
            f.context.breathingRenderBand();
            assert.equal(f.node('band').hidden, true);
        }
    });

    function openSettingsFromBreathing(f) {
        const app = runAppShell({
            route: 'tool-breathing', deviceToolsReady: true, directClient: f.context.testClient,
            directResourceSessions: f.run('directResourceSessions'), pendingLiveDestination: '', dropdownOpen: false,
            cancelDirectDiscovery() {}, renderConnection() {},
            applyRoute() { f.run("route = 'tool-configure'"); },
        });
        app.setRoute('tool-configure');
    }

    it('refreshes only stale Wi-Fi data when opening settings from Breathing', async () => {
        for (const live of [false, true]) {
            const f = breathingBandSession({ events: live ? ['presence', 'wifi'] : ['presence'] });
            await f.context.refreshDirectDevice();
            const { snapshots } = f.context.directResourceSession(f.context.testClient);
            assert.equal(snapshots.get('wifi').channel, 3);
            f.device.channel = 11;
            if (live) snapshots.set('wifi', { ...f.device });
            openSettingsFromBreathing(f);
            await f.context.refreshDirectDevice();
            assert.equal(snapshots.get('wifi').channel, 11);
            assert.equal(f.calls.filter(([, path]) => path === 'wifi').length, live ? 1 : 2);
            assert.equal(f.calls.filter(([, path]) => path === 'sensing').length, 1);
        }
    });

    it('does not reuse a pending Breathing Wi-Fi read or let it overwrite the settings read', async () => {
        const f = breathingBandSession();
        const client = f.context.testClient;
        const started = Promise.withResolvers(), earlier = Promise.withResolvers();
        const request = client.request;
        client.request = (method, path, body) => {
            if (path !== 'wifi') return request(method, path, body);
            client.request = request;
            started.resolve();
            return earlier.promise;
        };
        const first = f.context.refreshDirectDevice();
        await started.promise;
        openSettingsFromBreathing(f);
        f.device.channel = 11;
        const settings = f.context.refreshDirectDevice();
        earlier.resolve({ ...f.device, channel: 3 });
        await Promise.all([first, settings]);
        assert.equal(f.context.directResourceSession(client).snapshots.get('wifi').channel, 11);
    });

    it('preserves a pinned access point and rejects incompatible or redundant Breathing changes', async () => {
        const f = breathingBandSession({ wifi: { pinned_bssid: '02:00:00:00:00:01' } });
        await f.context.refreshDirectDevice();
        assert.equal(f.policy.value, 'auto');
        assert.deepEqual(f.policy.options.map(o => o.disabled), [false, false, true]);
        for (const value of ['auto', '5g', 'invalid']) {
            f.policy.value = value;
            await f.apply();
        }
        assert.equal(f.calls.some(([method]) => method === 'put'), false);
        f.select('2g');
        assert.equal(f.node('apply').disabled, false);
    });

    it('verifies a Breathing band change using a fresh attempt and the actual association', async () => {
        const f = breathingBandSession();
        await f.context.refreshDirectDevice();
        const presenceTimer = f.run('monitor.presence.expiry');
        assert.equal(f.policy.value, 'auto');
        f.select('5g');
        await Promise.all([f.apply(), f.apply()]);
        assert.equal(f.policy.disabled, true);
        assert.deepEqual(f.calls.filter(([method]) => method === 'put'), [['put', 'wifi/band', '5g']]);
        f.context.applyDirectConfig({ wifi: { ...f.device, band_change_id: 8, band_policy: '5g', band: '5g' } });
        for (const update of [
            { band_policy: '5g', band: '5g' }, // old attempt
            { band_change_id: 8, band_change_result: 'pending' },
            { band_change_result: 'applied', connected: false },
            { connected: true, band: '2g' },
        ]) {
            Object.assign(f.device, update);
            await f.nextTimer();
            assert.deepEqual(f.results.map(e => e.result), ['accepted']);
        }
        Object.assign(f.device, { band: '5g', channel: 36 });
        await f.nextTimer();
        assert.deepEqual(f.results.map(e => e.result), ['accepted', 'success']);
        assert.equal(f.policy.disabled, false);
        assert.equal(f.policy.value, '5g');
        assert.deepEqual([...f.timers.keys()], [presenceTimer]);
    });

    it('rechecks the Wi-Fi band if the Direct session changes during verification', async () => {
        const f = breathingBandSession();
        await f.context.refreshDirectDevice();
        f.select('5g');
        await f.apply();
        const client = f.context.testClient;
        const request = client.request;
        const stale = Promise.withResolvers();
        client.request = () => stale.promise;
        const verifying = f.context.requestConfigVerification();
        f.context.forgetDirectResources(client);
        client.request = request;
        stale.resolve({ ...f.device, band_change_id: 8, band_change_result: 'rolled_back' });
        await verifying;
        assert.deepEqual(f.results.map(e => e.result), ['accepted']);
        Object.assign(f.device, { band_change_id: 8, band_policy: '5g', band: '5g', channel: 36 });
        await f.nextTimer();
        assert.deepEqual(f.results.map(e => e.result), ['accepted', 'success']);
        assert.equal(f.calls.filter(([method]) => method === 'put').length, 1);
    });

    it('never infers a Breathing rollback from a timeout, failed attempt, or rejected command', async () => {
        for (const [mode, error] of [['offline', 'VerificationTimeout'], ['failed', 'WifiRecoveryRequired'], ['blocked', 'busy']]) {
            const f = breathingBandSession({ writeError: mode === 'blocked' ? 'busy' : null });
            await f.context.refreshDirectDevice();
            f.select('5g');
            await f.apply();
            if (mode === 'offline') f.run("conn.status = 'connecting'");
            if (mode === 'failed') Object.assign(f.device, { band_change_id: 8, band_change_result: 'failed' });
            for (let i = 0; i < 60 && f.run('pendingConfigVerification'); ++i) await f.nextTimer();
            assert.equal(f.results.at(-1).error_type, error);
            assert.equal(f.run('pendingConfigVerification'), null);
            assert.equal(f.calls.filter(([method]) => method === 'put').length, 1);
        }
    });

    it('verifies Breathing rollback after a lost response without resending the band command', async () => {
        const f = breathingBandSession({ writeError: 'not_connected' });
        await f.context.refreshDirectDevice();
        f.select('5g');
        await f.apply();
        f.run("conn.status = 'connecting'");
        for (let i = 0; i < 41; ++i) await f.nextTimer();
        assert.equal(f.results.length, 0);
        f.run("conn.status = 'connected'");
        Object.assign(f.device, { band_change_id: 8, band_change_result: 'rolled_back' });
        await f.nextTimer();
        assert.equal(f.results.at(-1).error_type, 'WifiRolledBack');
        assert.equal(f.policy.value, 'auto');
        assert.equal(f.calls.filter(([method]) => method === 'put').length, 1);
        assert.equal(f.timers.size, 0);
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
        const wifiStarted = Promise.withResolvers();
        const wifi = Promise.withResolvers();
        runtime.setClient({ connected: true, capabilities: {
            resources: ['mqtt'], operations: [{ name: 'read_diagnostics' }],
        }, request: async (_method, resource) => {
            reads.push(resource);
            if (resource === 'wifi') {
                wifiStarted.resolve();
                return wifi.promise;
            }
            return {};
        } });
        const refresh = runtime.context.refreshDirectDevice();
        await wifiStarted.promise;
        runtime.run("route = 'tool-monitor'");
        wifi.resolve({});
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
        const device = { bootedAt: -3600000 };
        const client = {
            connected: true, compatible: true,
            capabilities: { features: { csi_sample_spacing: true }, operations: [{ name: 'update_sensing' }],
                resources: ['diagnostics'], events: ['sensing'] },
            async request(method, resource, data) {
                if (method === 'patch') {
                    writes.push({ ...data });
                    if (data.detector) state.threshold = 0.5;
                    Object.assign(state, data);
                    return { accepted: true };
                }
                if (resource === 'sensing') return { ...state };
                if (resource === 'health') return { uptime_s: Math.floor((now - device.bootedAt) / 1000) };
                if (!data.fields) return { fields: [{ name: 'csi_occupancy' }] };
                assert.equal(state.detector, 'high_accuracy');
                const occupancy = onSample ? onSample(state, context) :
                    (state.traffic_generator_mode === 'dns' && state.csi_sample_spacing === 'distinct' ? 0.95 : 0.72);
                return { timestamp_ms: now, csi_occupancy: occupancy };
            }
        };
        const session = { sensing: {} };
        const context = vm.createContext({
            directClient: client, conn: { deviceId: 'device-A', chip, mode: 'direct', status: 'connected' },
            track: (name, params) => events.push([name, { ...params }]),
            errorType: error => error.code || error.name,
            calibrationActive: () => false,
            directResourceSession: () => session,
            writeSensing: (current, data, options) => current.request('patch', 'sensing', data, options),
            async readSensing(current, options) {
                assert.equal(current, client);
                const snapshot = await current.request('get', 'sensing', {}, options);
                if (current.capabilities.events?.includes('sensing')) {
                    context.calibrationActive = () => snapshot.calibrating;
                }
                return snapshot;
            },
            syncCalibrationDialog() {},
            monitorReportSampling: null, stopDiagnosticsPolling() {}, syncDiagnosticsPolling() {},
            Date: { now: () => now }, setTimeout: (fn, ms) => { now += ms; queueMicrotask(fn); },
            localStorage: { getItem: k => storage.get(k) || null, setItem: (k, v) => storage.set(k, v),
                removeItem: k => storage.delete(k) },
            $: sel => {
                if (!elements.has(sel)) elements.set(sel, {
                    dataset: monitorLabels(sel), textContent: sel === '.js-occ-start' ? '<start>' : '',
                    addEventListener(type, fn) { this[type === 'close' ? 'onclose' : type] = fn; },
                    removeAttribute(name) { delete this[name]; },
                    showModal() { this.open = true; }, close() { this.open = false; this.onclose?.(); }
                });
                return elements.get(sel);
            }
        });
        runSiteScript('docs/web/assets/js/occupancy-comparison.js', context);
        const api = vm.runInContext('occupancyComparison', context);
        api.init();
        return { client, api, writes, storage, before, state, elements, context, events, device };
    }

    // Lose the connection for a while, then come back as a new session of the same client.
    function outage(f, { seconds = 10, back = () => {}, during = () => {} } = {}) {
        const { context, client } = f;
        const start = context.Date.now();
        const schedule = context.setTimeout;
        Object.assign(client, { connected: false, compatible: false });
        context.conn.status = 'connecting';
        context.setTimeout = (fn, ms) => schedule(() => {
            if (!client.connected) {
                during();
                if (context.Date.now() - start >= seconds * 1000 && context.directClient) {
                    const session = { sensing: {} };
                    context.directResourceSession = () => session;
                    context.setTimeout = schedule;
                    Object.assign(client, { connected: true, compatible: true });
                    context.conn.status = 'connected';
                    back();
                    f.api.sync();
                }
            }
            fn();
        }, ms);
        f.api.sync();
    }

    const isTrial = state => state.traffic_generator_mode === 'dns' && state.csi_sample_spacing === 'distinct';

    for (const [scenario, back] of [
        ['a short network loss', () => {}],
        ['a reboot that keeps the trial settings', f => {
            f.device.bootedAt = f.context.Date.now() - 5000;
            f.state.calibration_id = 0;
        }],
        ['a reboot that loses the trial settings', f => {
            f.device.bootedAt = f.context.Date.now() - 5000;
            Object.assign(f.state, f.before, { calibration_id: 1, calibration_reason: 'boot',
                calibration_result: 'running', calibrating: true, threshold: 0.31 });
        }],
    ]) {
        it('repeats only the interrupted measurement after ' + scenario, async () => {
            let trial = 0;
            const f = fixture({ initial: { calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success' },
                onSample(state) {
                    if (!isTrial(state)) return 0.72;
                    if (++trial === 10) outage(f, { back: () => back(f) });
                    // The partial sample must not reach the score.
                    return trial <= 10 ? 0.1 : 0.95;
                } });
            const request = f.client.request;
            f.client.request = async (method, resource, data, options) => {
                const result = await request(method, resource, data, options);
                if (method === 'patch' && data.detector) {
                    Object.assign(f.state, { calibrating: false, calibration_result: 'cancelled' });
                    if (data.detector === 'lightweight') Object.assign(f.state, { calibration_id: f.state.calibration_id + 1,
                        calibration_reason: 'settings_change', calibration_result: 'success' });
                }
                return result;
            };
            const run = await f.api.start('compare');
            assert.equal(run.resumes, 1);
            assert.equal(run.complete, true);
            assert.ok(isTrial(run.winner));
            assert.equal(run.rows.filter(row => isTrial(row) && !row.repeat).length, 1);
            assert.equal(run.rows.find(row => isTrial(row)).median, 0.95);
            assert.equal(run.steps.recover, 'done');
            for (const field of ['detector', 'threshold', 'traffic_generator_mode', 'csi_sample_spacing']) {
                assert.equal(f.state[field], f.before[field]);
            }
            assert.equal(f.storage.size, 0);
            assert.equal(f.events.at(-1)[1].result, 'success');
        });
    }

    for (const [scenario, back] of [
        ['a new threshold', f => { f.state.threshold = 0.8; }],
        ['another source', f => { f.state.traffic_generator_mode = 'dns_tcp'; }],
        ['the original settings without a reboot', f => { Object.assign(f.state, f.before); }],
        ['a boot calibration but no reboot', f => {
            Object.assign(f.state, f.before, { calibration_id: 0, calibration_reason: 'boot' });
        }],
        ['a detector change that already reverted', f => { f.state.calibration_id = 7; }],
        ['a new threshold after a reboot', f => {
            Object.assign(f.state, { threshold: 0.8, calibration_id: 0 });
            f.device.bootedAt = f.context.Date.now() - 5000;
        }],
        ['a manual calibration after a reboot', f => {
            Object.assign(f.state, f.before, { calibration_id: 2, calibration_reason: 'manual' });
            f.device.bootedAt = f.context.Date.now() - 5000;
        }],
    ]) {
        it('stops without writing when the device comes back with ' + scenario, async () => {
            let count, lost = false;
            const f = fixture({ initial: { calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success' },
                onSample(state) {
                    if (isTrial(state) && !lost) {
                        lost = true;
                        outage(f, { back() { back(f); count = f.writes.length; } });
                    }
                    return 0.72;
                } });
            const run = await f.api.start('compare');
            assert.equal(f.writes.length, count);
            assert.equal(run.steps.recover, 'pending');
            assert.equal(f.storage.size, 1);
            assert.deepEqual(f.events.at(-1), ['autotune_end', { result: 'failure', stage: 'test', error_type: 'settings_changed' }]);
        });
    }

    for (const outcome of ['another device', 'a stopped connection', 'no answer']) {
        it('ends the wait and keeps the checkpoint after ' + outcome, async () => {
            let count, lostAt;
            const f = fixture({ onSample() {
                count = f.writes.length;
                lostAt = f.context.Date.now();
                outage(f, { seconds: outcome === 'no answer' ? Infinity : 10, during() {
                    if (outcome === 'another device') f.context.conn.deviceId = 'device-B';
                    if (outcome === 'a stopped connection') f.context.directClient = null;
                } });
            } });
            const run = await f.api.start('compare');
            assert.equal(f.api.busy(), false);
            assert.equal(f.writes.length, count);
            assert.equal(run.steps.recover, 'pending');
            assert.ok(f.storage.has('espectre.occupancy.restore.device-A'));
            const waited = f.context.Date.now() - lostAt;
            assert.ok(outcome === 'no answer' ? waited > 60000 && waited < 180000 : waited < 5000);
        });
    }

    it('cancels while waiting and restores the original settings once the device returns', async () => {
        const cancel = () => f.context.$('.js-occ-cancel');
        const element = name => f.context.$('.js-occ-' + name);
        let cancelled = 0;
        const f = fixture({ onSample() {
            outage(f, { during() {
                // The run notices the loss at its next sample.
                if (cancelled || !element('status').textContent.startsWith('Connection lost')) return;
                cancelled++;
                assert.equal(element('panel').hidden, false);
                assert.equal(element('start').disabled, false);
                assert.equal(cancel().hidden, false);
                assert.equal(f.context.$('.live-sensing-controls').inert, true);
                cancel().click();
            } });
        } });
        const run = await f.api.start('compare');
        assert.equal(cancelled, 1);
        assert.equal(run.rows.length, 0);
        assert.equal(run.steps.recover, 'done');
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
        assert.deepEqual(f.events.at(-1), ['autotune_end', { result: 'cancelled' }]);
    });

    it('keeps the dialog and its progress when the device returns before the run notices', async () => {
        let lost = false;
        const f = fixture({ onSample(state) {
            if (!lost && isTrial(state)) {
                lost = true;
                outage(f, { seconds: 0 });
            }
            assert.equal(f.context.$('.js-occ-dialog').open, true);
            return isTrial(state) ? 0.95 : 0.72;
        } });
        f.context.$('.js-occ-dialog').showModal();
        const run = await f.api.start('compare');
        assert.equal(run.resumes, 1);
        assert.equal(run.complete, true);
        assert.equal(f.context.$('.js-occ-dialog').open, true);
        assert.equal(f.context.$('.js-occ-status').textContent, run.status);
        assert.equal(f.context.$('.js-occ-apply').hidden, false);
    });

    // Read the interface as soon as the connection drops, before the next sample fails.
    function dropped(f) {
        outage(f);
        const element = name => f.context.$('.js-occ-' + name);
        return { status: element('status').textContent, opener: element('start').textContent,
            cancelHidden: element('cancel').hidden, inert: f.context.$('.live-sensing-controls').inert };
    }

    it('announces the reconnection as soon as the connection drops', async () => {
        let first, waiting;
        const f = fixture({ onSample() {
            if (first) return 0.72;
            first = dropped(f);
            const { setTimeout } = f.context;
            f.context.setTimeout = (fn, ms) => {
                if (f.context.conn.status === 'connecting') waiting = f.context.$('.js-occ-status').textContent;
                return setTimeout(fn, ms);
            };
        } });
        f.context.$('.js-occ-dialog').showModal();
        const run = await f.api.start('compare');
        assert.equal(run.resumes, 1);
        assert.equal(run.complete, true);
        // The message does not change when the run notices the loss.
        assert.deepEqual(first, { status: waiting, opener: '<progress>', cancelHidden: false, inert: true });
        assert.notEqual(f.context.$('.js-occ-status').textContent, waiting);
    });

    for (const reason of ['cancelled', 'conflict', 'resumes exhausted', 'connection stopped', 'recovery']) {
        it('asks for a manual recovery when a dropped run cannot resume (' + reason + ')', async () => {
            let shown;
            const f = fixture({ onSample() {
                if (reason === 'recovery') return 0.72;
                if (reason === 'cancelled') f.context.$('.js-occ-cancel').click();
                if (reason === 'conflict') {
                    f.context.directResourceSession().sensing.onSnapshot({ ...f.state, threshold: 0.8 }, { event: true });
                }
                if (reason === 'connection stopped') f.context.directClient = null;
                shown = dropped(f);
            } });
            if (reason === 'recovery') {
                const { request } = f.client;
                f.client.request = async (method, resource, data, options) => {
                    // The last write restores the detector.
                    if (method === 'patch' && data.detector === 'lightweight') shown = dropped(f);
                    return request(method, resource, data, options);
                };
            }
            f.context.$('.js-occ-dialog').showModal();
            const run = await f.api.start('compare');
            assert.equal(shown.status, '<reconnect>');
            assert.notEqual(shown.opener, '<progress>');
            assert.equal(shown.inert, false);
            assert.equal(run.steps.recover, 'pending');
        });
    }

    it('gives up after repeated connection losses', async () => {
        let losses = 0;
        const f = fixture({ onSample() { losses++; outage(f); } });
        const run = await f.api.start('compare');
        assert.equal(losses, run.resumes + 1);
        assert.equal(run.rows.length, 0);
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
    });

    it('does not resume a measurement that saw a conflict before the connection dropped', async () => {
        const f = fixture({ onSample() {
            f.context.directResourceSession().sensing.onSnapshot({ ...f.state, threshold: 0.8 }, { event: true });
            outage(f);
        } });
        const run = await f.api.start('compare');
        assert.equal(run.resumes, 0);
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
    });

    it('asks before closing the page only while a run is active', async () => {
        const listeners = new Set();
        const f = fixture({ onSample() {
            assert.equal(listeners.size, 1);
            const event = new Event('beforeunload', { cancelable: true });
            for (const listener of listeners) listener(event);
            assert.equal(event.defaultPrevented, true);
            return 0.72;
        } });
        f.context.addEventListener = (type, listener) => { if (type === 'beforeunload') listeners.add(listener); };
        f.context.removeEventListener = (type, listener) => { if (type === 'beforeunload') listeners.delete(listener); };
        await f.api.start('compare');
        assert.equal(listeners.size, 0);
        f.context.calibrationActive = () => true;
        await f.api.start('compare');
        assert.equal(listeners.size, 0);
    });

    function connectSensingReader(f) {
        const runtime = loadDeviceHttpRuntime();
        runtime.setClient(f.client);
        Object.assign(runtime.context, { $: () => null, $$: () => [] });
        f.context.calibrationActive = runtime.context.calibrationActive;
        f.context.readSensing = runtime.context.readSensing;
        f.context.writeSensing = runtime.context.writeSensing;
        return runtime.context;
    }

    function watchSensing(f) {
        const reader = connectSensingReader(f);
        f.context.directResourceSession = reader.directResourceSession;
        return fields => {
            Object.assign(f.state, fields);
            reader.ingestDirectEvent('sensing', { ...f.state });
        };
    }

    it('shows the correct phase, sample units, and time range through confirmation', async () => {
        const readings = [];
        const f = fixture({ chip: 'ESP32-C5', onSample(state, context) {
            const read = name => context.$('.js-occ-' + name).textContent;
            readings.push({ status: read('status'), count: read('sample-count'), eta: read('eta'), clock: read('clock'),
                confirming: context.$('.js-occ-confirm').dataset.state === 'active' });
            return state.traffic_generator_mode === 'dns' && state.csi_sample_spacing === 'distinct' ? 0.96 : 0.72;
        } });
        const get = name => f.context.$('.js-occ-' + name);
        assert.equal(get('start').textContent, '<start>');
        await get('start').click();
        const report = f.api.report();
        const firstRepeat = readings.findIndex(sample => sample.confirming);
        const seconds = report.sample_duration_seconds;
        assert.ok(firstRepeat > seconds);
        assert.ok(readings[0].status.includes('<original>'));
        assert.ok(readings[seconds].status.includes('<trial>'));
        assert.ok(readings[0].count.includes('<many>'));
        assert.ok(readings[1].count.includes('<one>'));
        assert.ok(readings[2].count.includes('<many>'));
        // 8 pairs, plus up to 2 confirmations. The current pair has already settled.
        assert.ok(readings[0].eta.includes('4<minutes> 21<seconds>'));
        assert.ok(readings[0].eta.includes('5<minutes> 27<seconds>'));
        assert.ok(readings[0].clock.includes(seconds + '<seconds>'));
        assert.ok(!readings[0].clock.includes('<minutes>'));
        assert.ok(readings[firstRepeat].eta.includes('1<minutes> 3<seconds>'));
        const countdown = readings.slice(firstRepeat).map(sample => sample.eta);
        const minute = countdown.findIndex(eta => eta.includes('1<minutes> 0<seconds>'));
        assert.ok(minute >= 0);
        assert.ok(countdown[minute + 1].includes('59<seconds>'));
        assert.ok(!countdown[minute + 1].includes('<minutes>'));
        assert.equal(readings[firstRepeat].eta.split('<seconds>').length, 2);
        assert.equal(get('start').textContent, '<results>');
        const rows = get('results').textContent.split('\n');
        assert.equal(rows.length, report.measurements.length);
        for (const [index, row] of report.measurements.entries()) {
            assert.ok(rows[index].includes(row.csi_sample_spacing === 'half_slot' ? '<half-slot>' : '<distinct>'));
            assert.equal(rows[index].includes('<confirmation>'), !!row.repeat);
            assert.ok(rows[index].includes((row.median * 100).toFixed(1) + '%'));
        }
        assert.ok(get('status').textContent.includes('<recommended>'));
        assert.ok(get('status').textContent.includes('<distinct>'));
        const applying = get('apply').click();
        assert.equal(get('status').textContent, '<applying>');
        await applying;
        assert.equal(f.state.csi_sample_spacing, 'distinct');
    });

    for (const [outcome, sample] of [
        ['keep', () => 0.72],
        ['unavailable', () => undefined],
        ['preferred', state => state.traffic_generator_mode === 'wifi_raw' ? 0.89 : 0.9]
    ]) {
        it('distinguishes the Auto-tune outcome ' + outcome, async () => {
            const f = fixture({ chip: outcome === 'preferred' ? 'ESP32-C5' : 'ESP32-C6', onSample: sample });
            await f.api.start('compare');
            assert.ok(f.context.$('.js-occ-status').textContent.includes('<' + outcome + '>'));
            assert.equal(f.context.$('.js-occ-apply').hidden, outcome !== 'preferred');
            if (outcome === 'unavailable') {
                const rows = f.context.$('.js-occ-results').textContent.split('\n');
                for (const [index, row] of f.api.report().measurements.entries()) {
                    assert.ok(row.reason && rows[index].includes(row.reason));
                }
            }
        });
    }

    it('directs a disconnected user to restore only when this device has a checkpoint', async () => {
        const f = fixture();
        const get = name => f.context.$('.js-occ-' + name);
        await get('start').click();
        f.client.connected = false;
        f.api.sync();
        assert.equal(get('status').textContent, '<disconnected>');
        f.storage.set('espectre.occupancy.restore.device-A', JSON.stringify(f.before));
        f.api.sync();
        assert.equal(get('status').textContent, '<reconnect>');
        f.client.connected = true;
        f.api.sync();
        assert.equal(get('start').textContent, '<recovery>');
        const restoring = get('restore').click();
        assert.equal(get('status').textContent, '<restoring>');
        await restoring;
        assert.equal(f.storage.size, 0);
    });

    // The device model advances independently of which snapshots reach the
    // browser. Only the settings change belongs to this recovery transaction.
    for (const [before, own, next] of [[0, 1, 2], [6, 7, 8], [0xffffffff, 1, 2]]) {
        for (const seenStart of [false, true]) {
            it('ties recovery to the settings change after cycle ' + before + ', observed start ' + seenStart, async () => {
                for (const [id, reason, result, restore] of [
                    [own, 'settings_change', 'success', true],
                    [own, 'settings_change', 'failure', true],
                    [own, 'settings_change', 'cancelled', false],
                    [next, 'manual', 'success', false],
                    [next, 'settings_change', 'success', false],
                    ...(!seenStart ? [[own, 'manual', 'success', false], [own, 'automatic', 'success', false]] : [])
                ]) {
                    const initial = { calibration_id: before, calibration_reason: before ? 'manual' : 'none',
                        calibration_result: before ? 'success' : 'none' };
                    const f = fixture({ initial, onSample() { f.context.$('.js-occ-cancel').click(); } });
                    const publish = watchSensing(f);
                    const request = f.client.request;
                    let polls = 0;
                    f.client.request = async (method, resource, data, options) => {
                        if (method === 'get' && resource === 'sensing' && f.api.restoring() && f.state.detector === 'lightweight') {
                            polls++;
                            if (polls === 1 && seenStart) publish({ calibration_id: own, calibration_reason: 'settings_change',
                                calibration_result: 'running', calibrating: true, ready: false });
                            if (polls === 2 && seenStart && id !== own) {
                                Object.assign(f.state, { calibration_id: id, calibration_reason: reason });
                            }
                            if (polls === (seenStart ? 3 : 1)) Object.assign(f.state, { calibration_id: id,
                                calibration_reason: reason, calibration_result: result, calibrating: false, ready: true, threshold: 0.79 });
                        }
                        return request(method, resource, data, options);
                    };
                    const run = await f.api.start('compare');
                    const label = [before, seenStart, id, reason, result].join(' ');
                    assert.ok(polls, label);
                    assert.equal(run.steps.recover, restore ? 'done' : 'pending', label);
                    assert.equal(f.writes.filter(data => 'threshold' in data).length, restore ? 1 : 0, label);
                    assert.equal(f.storage.size, restore ? 0 : 1, label);
                    if (restore || !f.state.calibrating) assert.equal(f.state.threshold, restore ? f.before.threshold : 0.79, label);
                }
            });
        }
    }

    it('preserves a user edit following an unobserved, failed Lightweight calibration before readiness', async () => {
        const f = fixture({ initial: { calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success' } });
        const publish = watchSensing(f);
        const request = f.client.request;
        f.client.request = async (method, resource, data, options) => {
            const response = await request(method, resource, data, options);
            if (method === 'patch' && data.detector === 'lightweight') {
                publish({ calibration_id: 7, calibration_reason: 'settings_change', calibration_result: 'failure',
                    ready: false, threshold: 0.48 });
                publish({ ready: true, threshold: 0.79 });
            }
            return response;
        };
        const run = await f.api.start('compare');
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.state.threshold, 0.79);
        assert.equal(f.writes.some(data => 'threshold' in data), false);
        assert.equal(f.storage.size, 1);
        await f.api.start('restore');
        assert.equal(f.state.threshold, f.before.threshold);
        assert.equal(f.storage.size, 0);
    });

    it('isolates sensing reads and locks controls during comparison, recovery, and Apply', async () => {
        const f = fixture();
        watchSensing(f);
        const session = f.context.directResourceSession(f.client);
        const get = f.context.$;
        const request = f.client.request;
        const writes = [];
        f.client.request = async (method, resource, data, options) => {
            const response = await request(method, resource, data, options);
            if (method === 'patch') {
                writes.push({
                    pending: session.sensing.writes.size, cached: session.snapshots.has('sensing'),
                    locked: get('.live-sensing-controls').inert, cancellable: !get('.js-occ-cancel').hidden,
                    restoring: f.api.restoring()
                });
            }
            return response;
        };
        const compare = await f.api.start('compare');
        assert.equal(get('.live-sensing-controls').inert, false);
        assert.ok(compare.winner);
        const apply = await get('.js-occ-apply').click();
        assert.deepEqual(apply.applied, compare.winner);
        assert.equal(get('.live-sensing-controls').inert, false);
        assert.equal(session.sensing.writes.size, 0);
        assert.ok(writes.some(write => write.restoring));
        assert.equal(writes.length, f.writes.length);
        for (const [index, write] of writes.entries()) {
            assert.equal(write.pending, 1);
            assert.equal(write.cached, false);
            assert.equal(write.locked, true);
            assert.equal(write.cancellable, !write.restoring && index !== writes.length - 1);
        }
    });

    for (const code of ['timeout', 'http_429', 'http_503', 'connection_failed', 'invalid_envelope']) {
        it('recovers the original settings after a diagnostic sample error, ' + code, async () => {
            let samples = 0;
            const f = fixture({ onSample() {
                if (++samples === 2) throw Object.assign(new Error(code), { code });
                return 0.8;
            } });
            const run = await f.api.start('compare');
            assert.equal(run.steps.recover, 'done');
            assert.deepEqual(f.state, f.before);
            assert.equal(f.storage.size, 0);
            if (code === 'invalid_envelope') {
                assert.equal(samples, 2);
                assert.equal(run.rows.length, 0);
                assert.deepEqual(f.events.at(-1), ['autotune_end', { result: 'failure', stage: 'test', error_type: code }]);
            } else {
                assert.equal(run.complete, true);
                assert.equal(run.rows[0].samples, 29);
                assert.equal(run.rows[1].samples, 30);
                assert.equal(run.rows[0].median, 0.8);
            }
        });
    }

    for (const loss of ['cleared', 'unreadable']) {
        for (const outcome of ['complete', 'cancel']) {
            it('restores from memory when storage becomes ' + loss + ' during Auto-tune, ' + outcome, async () => {
                let lost = false;
                const f = fixture({ onSample(state) {
                    if (!lost && state.traffic_generator_mode === 'dns') {
                        assert.equal(f.storage.size, 1);
                        lost = true;
                        if (loss === 'cleared') f.storage.clear();
                        else {
                            const denied = () => { throw new Error('Storage unavailable'); };
                            Object.assign(f.context.localStorage, { getItem: denied, removeItem: denied });
                        }
                        if (outcome === 'cancel') f.context.$('.js-occ-cancel').click();
                    }
                    return state.traffic_generator_mode === 'dns' ? 0.96 : 0.72;
                } });
                const run = await f.api.start('compare');
                assert.equal(lost, true);
                assert.deepEqual(f.state, f.before);
                assert.equal(run.steps.recover, 'done');
                assert.equal(f.events.at(-1)[1].result, outcome === 'complete' ? 'success' : 'cancelled');
            });
        }
    }

    it('keeps a verified Apply when storage refuses to remove the checkpoint', async () => {
        const f = fixture();
        const { winner } = await f.api.start('compare');
        const count = f.writes.length;
        f.context.localStorage.removeItem = () => { throw new Error('Storage unavailable'); };
        const run = await f.api.start('apply');
        assert.deepEqual(run.applied, winner);
        assert.deepEqual(f.writes.slice(count), [{ ...winner }]);
        assert.deepEqual(f.state, { ...f.before, ...winner });
    });

    for (const conflict of ['another tab', 'different device', 'external edit']) {
        it('stops automatic recovery after losing the checkpoint and encountering ' + conflict, async () => {
            const key = 'espectre.occupancy.restore.device-A';
            const other = JSON.stringify({ detector: 'lightweight', threshold: 0.81,
                traffic_generator_mode: 'dns_tcp', csi_sample_spacing: 'distinct' });
            const f = fixture({ onSample(state) {
                f.storage.clear();
                if (conflict === 'another tab') f.storage.set(key, other);
                if (conflict === 'different device') f.context.conn.deviceId = 'device-B';
                if (conflict === 'external edit') state.threshold = 0.81;
                f.context.$('.js-occ-cancel').click();
            } });
            const run = await f.api.start('compare');
            assert.deepEqual(f.writes, [{ detector: 'high_accuracy' }]);
            assert.equal(run.steps.recover, 'pending');
            if (conflict === 'another tab') assert.equal(f.storage.get(key), other);
        });
    }

    for (const stop of ['cancel', 'disconnect']) {
        it('hides live measurements immediately on ' + stop + ' and releases controls', async () => {
            const observations = [];
            const capture = () => observations.push({
                visible: !get('.js-occ-measure').hidden, locked: get('.live-sensing-controls').inert
            });
            const f = fixture({ onSample() {
                capture();
                if (stop === 'cancel') get('.js-occ-cancel').click();
                else {
                    f.client.connected = false;
                    f.api.sync();
                }
                capture();
            } });
            const get = f.context.$;
            const run = await get('.js-occ-start').click();
            assert.deepEqual(observations, [{ visible: true, locked: true }, { visible: false, locked: stop === 'cancel' }]);
            assert.equal(run.steps.test, 'stopped');
            assert.equal(run.steps.recover, stop === 'cancel' ? 'done' : 'pending');
            assert.equal(get('.live-sensing-controls').inert, false);
            if (stop === 'disconnect') {
                f.client.connected = true;
                f.api.sync();
                assert.equal(get('.js-occ-restore').hidden, false);
                await get('.js-occ-restore').click();
            }
            assert.deepEqual(f.state, f.before);
            assert.equal(f.storage.size, 0);
        });
    }

    it('keeps recovery visible through a calibration and distinguishes it from a new comparison', async () => {
        const f = fixture();
        const get = f.context.$;
        const opener = get('.js-occ-start');
        const status = get('.js-occ-status');
        const initial = opener.textContent;
        f.context.calibrationActive = () => true;
        f.api.sync();
        assert.equal(opener.disabled, true);
        const calibration = status.textContent;
        assert.ok(calibration);
        f.storage.set('espectre.occupancy.restore.device-A', JSON.stringify(f.before));
        f.api.sync();
        assert.equal(opener.disabled, false);
        await opener.click();
        assert.notEqual(opener.textContent, initial);
        assert.equal(get('.js-occ-restore').hidden, false);
        const waiting = status.textContent;
        assert.notEqual(waiting, calibration);
        assert.ok(waiting.includes(calibration));
        f.context.calibrationActive = () => false;
        f.api.sync();
        assert.ok(status.textContent);
        assert.notEqual(status.textContent, waiting);
        assert.ok(waiting.includes(status.textContent));
        assert.equal(get('.js-occ-restore').disabled, false);
        assert.deepEqual(f.writes, []);
        await get('.js-occ-restore').click();
        assert.equal(f.storage.size, 0);
        assert.equal(get('.js-occ-restore').hidden, true);
    });

    it('distinguishes a new comparison, results, and recovery after losing the device', async () => {
        const f = fixture();
        const opener = f.context.$('.js-occ-start');
        const status = f.context.$('.js-occ-status');
        f.api.sync();
        const initial = opener.textContent;
        await opener.click();
        assert.equal(f.storage.size, 0);
        assert.notEqual(opener.textContent, initial);
        f.client.connected = false;
        f.api.sync();
        const disconnected = status.textContent;
        f.storage.set('espectre.occupancy.restore.device-A', JSON.stringify(f.before));
        f.api.sync();
        assert.notEqual(status.textContent, disconnected);
        f.client.connected = true;
        f.api.sync();
        assert.equal(f.context.$('.js-occ-restore').hidden, false);
    });

    for (const outcome of ['same cycle', 'next cycle', 'external edit']) {
        it('recovers after reconnecting during an active calibration, ' + outcome, async () => {
            const f = fixture({ onSample() { f.client.connected = false; } });
            await f.api.start('compare');
            assert.equal(f.storage.size, 1);
            f.client.connected = true;
            const publish = watchSensing(f);
            Object.assign(f.state, { detector: 'lightweight', calibration_id: 6, calibration_reason: 'manual',
                calibration_result: 'running', calibrating: true, ready: false });
            const request = f.client.request;
            let polls = 0;
            f.client.request = async (method, resource, data, options) => {
                if (method === 'get' && resource === 'sensing' && ++polls === 3) {
                    publish({ calibration_id: outcome === 'next cycle' ? 7 : 6,
                        calibration_result: 'success', threshold: 0.48, calibrating: false, ready: true });
                    if (outcome === 'external edit') publish({ threshold: 0.79 });
                }
                return request(method, resource, data, options);
            };
            await f.api.start('restore');
            const restore = outcome === 'same cycle';
            assert.equal(f.writes.filter(data => 'threshold' in data).length, restore ? 1 : 0);
            assert.equal(f.storage.size, restore ? 0 : 1);
            assert.equal(f.state.threshold, restore ? f.before.threshold : outcome === 'external edit' ? 0.79 : 0.48);
        });
    }

    it('retains the checkpoint if a new cycle overtakes final threshold verification', async () => {
        const f = fixture({ initial: { calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success' } });
        const publish = watchSensing(f);
        const request = f.client.request;
        f.client.request = async (method, resource, data, options) => {
            const response = await request(method, resource, data, options);
            if (method === 'patch' && data.detector === 'lightweight')
                publish({ calibration_id: 7, calibration_reason: 'settings_change', threshold: 0.42 });
            if (method === 'patch' && data.threshold !== undefined)
                publish({ calibration_id: 8, calibration_reason: 'manual' });
            return response;
        };
        const run = await f.api.start('compare');
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
    });

    for (const numbered of [false, true]) {
        for (const first of ['stale event', 'external event', 'external GET']) {
            it('checks the detector reset independently of its first ' + first + ', IDs ' + numbered, async () => {
                const initial = numbered ? { calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success' } : {};
                const f = fixture({ initial });
                const publish = watchSensing(f);
                const request = f.client.request;
                f.client.request = async (method, resource, data, options) => {
                    const response = await request(method, resource, data, options);
                    if (method === 'patch' && data.detector === 'high_accuracy') {
                        // The switch's own notification never arrived.
                        const reset = f.state.threshold;
                        if (first === 'external GET') f.state.threshold = 0.79;
                        else publish({ threshold: 0.79 });
                        if (first === 'stale event') f.state.threshold = reset;
                    }
                    if (numbered && method === 'patch' && data.detector === 'lightweight') {
                        publish({ calibration_id: 7, calibration_reason: 'settings_change', threshold: 0.45 });
                    }
                    return response;
                };
                const run = await f.api.start('compare');
                if (first === 'stale event') {
                    assert.equal(run.steps.recover, 'done');
                    assert.equal(f.state.detector, f.before.detector);
                    assert.equal(f.state.threshold, f.before.threshold);
                    assert.equal(f.storage.size, 0);
                    assert.equal(f.events.at(-1)[1].result, 'success');
                } else {
                    assert.deepEqual(f.writes, [{ detector: 'high_accuracy' }]);
                    assert.equal(f.state.threshold, 0.79);
                    assert.equal(f.storage.size, 1);
                    assert.equal(run.steps.recover, 'pending');
                    assert.equal(f.events.at(-1)[1].error_type, 'settings_changed');
                }
            });
        }
    }

    for (const update of ['event', 'verification GET']) {
        it('preserves a concurrent High Accuracy threshold from a second ' + update, async () => {
            const f = fixture();
            const publish = watchSensing(f);
            const request = f.client.request;
            f.client.request = async (method, resource, data, options) => {
                const response = await request(method, resource, data, options);
                if (method === 'patch' && data.detector === 'high_accuracy') {
                    publish({});
                    if (update === 'event') publish({ threshold: 0.79 });
                    else f.state.threshold = 0.79;
                }
                return response;
            };
            const run = await f.api.start('compare');
            assert.equal(run.steps.recover, 'pending');
            assert.deepEqual(f.writes, [{ detector: 'high_accuracy' }]);
            assert.equal(f.state.threshold, 0.79);
            assert.equal(f.storage.size, 1);
        });
    }

    for (const [saved, reported, matches] of [
        [4e-7, 0, false], [0, 4e-7, false], [4e-7, Math.fround(4e-7), true],
        [0.123456, Math.fround(0.123456), true], [0.620001, 0.62, false]
    ]) {
        it('checks a restored threshold of ' + saved + ' reported as ' + reported, async () => {
            const f = fixture({ initial: { threshold: saved } });
            const request = f.client.request;
            f.client.request = async (method, resource, data, options) => {
                const response = await request(method, resource, data, options);
                if (method === 'patch' && data.threshold !== undefined) f.state.threshold = reported;
                return response;
            };
            const run = await f.api.start('compare');
            assert.equal(run.steps.recover, matches ? 'done' : 'pending');
            assert.equal(f.storage.size, matches ? 0 : 1);
            assert.equal(f.writes.filter(data => data.threshold === saved).length, 1);
        });
    }

    for (const phase of ['test', 'confirm']) {
        for (const outcome of ['delayed event', 'changed target', 'lost verification']) {
            it('requires a current GET at the readiness deadline during ' + phase + ' after ' + outcome, async () => {
                const f = fixture({ chip: 'ESP32-C5', initial: { traffic_generator_target_mac: 'auto' },
                    onSample: s => s.traffic_generator_mode === 'wifi_raw' && s.csi_sample_spacing === 'distinct' ? 0.97 : 0.61 });
                f.client.capabilities.features.traffic_generator_target_mac = true;
                const publish = watchSensing(f);
                const request = f.client.request;
                let reads = 0, samples = 0, testingRaw = false, confirmed = false;
                f.client.request = async (method, resource, data, options) => {
                    if (method === 'patch' && data.traffic_generator_mode === 'wifi_raw'
                            && data.csi_sample_spacing === 'distinct' && f.context.$('.js-occ-' + phase).dataset.state === 'active') {
                        testingRaw = true;
                    }
                    if (testingRaw && !f.api.restoring() && !samples) {
                        if (method === 'get' && resource === 'sensing') {
                            // First read verifies the write. A live update displaces
                            // the final readiness poll after fifteen seconds.
                            if (++reads > 1) {
                                if (reads === 17 || (reads > 17 && outcome === 'lost verification')) {
                                    if (outcome === 'changed target') publish({ traffic_generator_target_mac: '02:00:00:00:00:02' });
                                    else publish({});
                                } else if (reads > 17) confirmed = true;
                                return { ...f.state, ready: false };
                            }
                        }
                    }
                    if (testingRaw && resource === 'diagnostics' && ++samples === 30) {
                        publish({ traffic_generator_target_mac: 'auto' });
                    }
                    return request(method, resource, data, options);
                };
                const run = await f.api.start('compare');
                assert.ok(reads >= 17);
                assert.equal(confirmed, outcome !== 'lost verification');
                assert.equal(!!run.winner, outcome === 'delayed event');
                if (outcome !== 'delayed event') {
                    assert.equal(await f.api.start('apply'), undefined);
                    assert.equal(f.events.at(-1)[1].error_type, 'settings_changed');
                    assert.equal(samples, 0);
                }
            });
        }
    }

    for (const ready of [true, false]) {
        it('stops before requesting diagnostics on a conflicting readiness GET, ready ' + ready, async () => {
            for (const changed of [{ enabled: false }, { detector: 'lightweight' }, { calibration_id: 7 },
                { traffic_generator_mode: 'dns' }, { csi_sample_spacing: 'distinct' }, { threshold: 0.79 }]) {
                const f = fixture({ initial: { detector: 'high_accuracy', calibration_id: 6,
                    calibration_reason: 'manual', calibration_result: 'success' } });
                watchSensing(f);
                const request = f.client.request;
                let samples = 0, checks = 0;
                f.client.request = async (method, resource, data, options) => {
                    if (resource === 'sensing' && method === 'get' && f.context.$('.js-occ-measure').hidden === false) {
                        assert.ok(++checks <= 3, 'Readiness polling continued after a conflict');
                        if (checks === 2) Object.assign(f.state, changed, { ready });
                    }
                    if (resource === 'diagnostics' && data.fields) samples++;
                    return request(method, resource, data, options);
                };
                const run = await f.api.start('compare');
                const label = JSON.stringify(changed);
                assert.equal(samples, 0, label);
                assert.ok(checks >= 2 && checks <= 3, label);
                assert.deepEqual(f.writes, [], label);
                assert.equal(f.storage.size, 0, label);
                assert.equal(run.steps.recover, 'skipped', label);
                assert.equal(f.context.$('.js-occ-restore').hidden, true, label);
                assert.equal(f.context.$('.js-occ-again').hidden, false, label);
                assert.equal(f.events.at(-1)[1].error_type, 'settings_changed', label);
            }
        });
    }

    it('lets a source change and readiness events drain before retrying a displaced verification', async () => {
        for (const external of [false, true]) {
            const f = fixture({ chip: 'ESP32-C5', initial: { traffic_generator_mode: 'wifi_raw', csi_sample_spacing: 'distinct' } });
            const publish = watchSensing(f);
            const request = f.client.request;
            let changedAt, checks = 0;
            const now = f.context.Date.now;
            f.client.request = async (method, resource, data) => {
                const state = await request(method, resource, data);
                if (method === 'patch' && data.traffic_generator_mode === 'ping' && changedAt === undefined) {
                    changedAt = now();
                } else if (method === 'get' && resource === 'sensing' && changedAt !== undefined && checks < 2) {
                    // The configuration and subsequent readiness change can
                    // each displace a fast GET on the same connection.
                    if (++checks === 1 || now() - changedAt < 200) publish({ ready: checks === 1 });
                    if (checks === 2 && external) {
                        f.state.threshold = 0.79;
                        return { ...f.state };
                    }
                }
                return state;
            };
            const run = await f.api.start('compare');
            assert.equal(checks, 2);
            assert.equal(!!run.complete, !external);
            assert.equal(f.storage.size, external ? 1 : 0);
            if (external) {
                assert.equal(f.state.threshold, 0.79);
                assert.equal(f.writes.length, 2);
            } else assert.deepEqual(f.state, f.before);
        }
    });

    it('preserves a checkpoint created by another tab before the first write', async () => {
        const key = 'espectre.occupancy.restore.device-A';
        const other = JSON.stringify({ detector: 'lightweight', threshold: 0.78,
            traffic_generator_mode: 'dns', csi_sample_spacing: 'distinct' });
        const f = fixture({ initial: { detector: 'high_accuracy' }, onSample() {
            if (!f.storage.size) f.storage.set(key, other);
            return 0.65;
        } });
        await f.api.start('compare');
        assert.deepEqual(f.writes, []);
        assert.equal(f.storage.get(key), other);
        assert.equal(f.events.at(-1)[1].error_type, 'settings_changed');
    });

    it('rejects measurements spanning a hidden detector change even if the original settings return', async () => {
        const f = fixture({ initial: { detector: 'high_accuracy', calibration_id: 6,
            calibration_reason: 'manual', calibration_result: 'success' }, onSample(state) {
            if (state.traffic_generator_mode !== 'dns' || state.csi_sample_spacing !== 'distinct') return 0.61;
            // Another controller switched to Lightweight and back. The
            // intermediate events were lost but the next GET carries a new ID.
            Object.assign(state, { calibration_id: 7, calibration_reason: 'settings_change', calibration_result: 'cancelled' });
            return 0.97;
        } });
        watchSensing(f);
        const run = await f.api.start('compare');
        assert.equal(run.winner, null);
        assert.equal(f.events.at(-1)[1].error_type, 'settings_changed');
        assert.equal(await f.api.start('apply'), undefined);
    });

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

    for (const reconnect of ['same device', 'same device with recovery', 'another device']) {
        it('discards the previous Auto-tune results on reconnect to ' + reconnect, async () => {
            const f = fixture();
            const reader = connectSensingReader(f);
            f.context.directResourceSession = reader.directResourceSession;
            const get = f.context.$;
            const dialog = get('.js-occ-dialog');
            await get('.js-occ-start').click();
            assert.ok(f.api.report().recommended);
            assert.ok(dialog.open);
            const count = f.writes.length;
            const recover = reconnect === 'same device with recovery';
            if (recover) f.storage.set('espectre.occupancy.restore.device-A', JSON.stringify(f.before));
            f.client.compatible = false;
            reader.forgetDirectResources(f.client);
            f.api.sync();
            assert.equal(f.api.report(), null);
            if (reconnect === 'another device') f.context.conn.deviceId = 'device-B';
            f.client.compatible = true;
            f.api.sync();
            assert.equal(dialog.open, recover);
            assert.equal(get('.js-occ-restore').hidden, !recover);
            assert.equal(get('.js-occ-apply').hidden, true);
            assert.equal(get('.js-occ-detail').hidden, true);
            assert.equal(f.api.report(), null);
            await f.api.start('apply');
            assert.equal(f.writes.length, count);
            assert.equal(f.storage.size, recover ? 1 : 0);
        });
    }

    it('recovers from a lost acknowledgement and waits for calibration before restoring the threshold', async () => {
        const f = fixture();
        const request = f.client.request;
        let transientRead = true, lostAck = true, calibrationReads = 0;
        f.client.request = async (method, resource, data) => {
            if (method === 'get' && resource === 'sensing' && transientRead) {
                transientRead = false;
                throw Object.assign(new Error(), { code: 'http_503' });
            }
            if (method === 'patch' && data.threshold !== undefined) assert.equal(calibrationReads, 0);
            const result = await request(method, resource, data);
            if (method === 'patch' && data.detector === 'high_accuracy' && lostAck) {
                lostAck = false;
                throw Object.assign(new Error(), { code: 'timeout' });
            }
            if (method === 'patch' && data.detector === f.before.detector) calibrationReads = 3;
            if (resource === 'sensing' && method === 'get' && calibrationReads) {
                assert.equal(f.api.restoring(), true);
                calibrationReads--;
                result.calibrating = true;
            }
            return result;
        };
        const result = await f.api.start('compare');
        assert.ok(result.winner);
        assert.equal(lostAck, false);
        assert.equal(f.writes.filter(data => data.detector === 'high_accuracy').length, 1);
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
        assert.equal(f.api.restoring(), false);
    });

    it('keeps diagnostics and results available but blocks new comparisons and Apply during calibration', async () => {
        const f = fixture();
        const get = f.context.$;
        f.context.calibrationActive = () => true;
        f.api.sync();
        assert.equal(get('.js-occ-start').disabled, true);
        assert.equal(get('.js-mon-report-start').disabled, false);
        await f.api.start('compare');
        assert.deepEqual(f.events, []);
        f.context.calibrationActive = () => false;
        const result = await f.api.start('compare');
        const count = f.writes.length;
        f.context.calibrationActive = () => true;
        f.api.sync();
        assert.equal(get('.js-occ-start').disabled, false);
        assert.equal(get('.js-occ-again').disabled, true);
        assert.equal(get('.js-occ-apply').disabled, true);
        await f.api.start('compare');
        await f.api.start('apply');
        assert.equal(f.writes.length, count);
        assert.equal(f.events.length, 2);
        assert.deepEqual(f.api.report().recommended, result.winner);
    });

    it('announces an external calibration while measuring and restores the progress status when it ends', async () => {
        const f = fixture();
        const request = f.client.request;
        const dialog = f.context.$('.js-occ-dialog');
        const status = f.context.$('.js-occ-status');
        let samples = 0, progress, reminder, resumed;
        f.client.request = async (method, resource, data) => {
            if (resource !== 'diagnostics' || !data.fields) return request(method, resource, data);
            if (++samples === 1) {
                progress = status.textContent;
                f.state.detector = 'lightweight';
                f.state.calibrating = true;
                f.context.calibrationActive = () => f.state.calibrating;
                f.api.sync();
                reminder = status.textContent;
            } else if (samples === 12) {
                f.state.calibrating = false;
                f.api.sync();
                resumed = status.textContent;
            }
            return { timestamp_ms: samples * 1000, csi_occupancy: 0.7 };
        };
        await f.context.$('.js-occ-start').click();
        assert.ok(dialog.open && progress && reminder);
        assert.notEqual(reminder, progress);
        assert.equal(resumed, progress);
        assert.deepEqual(f.events.at(-1), ['autotune_end', {
            result: 'failure', stage: 'test', error_type: 'settings_changed'
        }]);
    });

    it('keeps a retry action when calibration starts before the comparison lock is granted', async () => {
        const f = fixture();
        const get = f.context.$;
        let grant;
        f.context.navigator = { locks: { request(_key, _options, callback) { grant = callback; } } };
        await get('.js-occ-start').click();
        f.context.calibrationActive = () => true;
        f.api.sync();
        await grant({});
        assert.equal(get('.js-occ-dialog').open, true);
        assert.equal(get('.js-occ-again').hidden, false);
        assert.equal(get('.js-occ-again').disabled, true);
        const waitingStatus = get('.js-occ-status').textContent;
        assert.ok(waitingStatus);
        assert.deepEqual(f.writes, []);
        assert.deepEqual(f.events, []);
        f.context.calibrationActive = () => false;
        f.api.sync();
        assert.equal(get('.js-occ-again').disabled, false);
        assert.ok(get('.js-occ-status').textContent);
        assert.notEqual(get('.js-occ-status').textContent, waitingStatus);
        await get('.js-occ-again').click();
        await grant({});
        assert.deepEqual(f.events.map(([name]) => name), ['autotune_start', 'autotune_end']);
        assert.equal(f.events.at(-1)[1].result, 'success');
    });

    it('starts fresh if the dialog closed before the lock or the first sensing read resolved', async () => {
        for (const phase of ['lock', 'read']) {
            const f = fixture();
            const get = f.context.$;
            const pending = Promise.withResolvers();
            if (phase === 'lock') {
                f.context.navigator = { locks: { request: (_key, _options, grant) => pending.promise.then(() => grant({})) } };
            } else {
                const read = f.context.readSensing;
                f.context.readSensing = (...args) => pending.promise.then(() => read(...args));
            }
            const start = get('.js-occ-start').click();
            get('.js-occ-dialog').close();
            f.state.calibrating = true;
            f.context.calibrationActive = () => true;
            pending.resolve();
            await start;
            assert.deepEqual(f.events, []);
            assert.deepEqual(f.writes, []);
            assert.equal(get('.js-occ-dialog').open, false);
            assert.equal(get('.js-occ-start').disabled, true);
            f.state.calibrating = false;
            f.context.calibrationActive = () => false;
            f.api.sync();
            await get('.js-occ-start').click();
            assert.deepEqual(f.events.map(([name]) => name), ['autotune_start', 'autotune_end']);
            assert.equal(f.events.at(-1)[1].result, 'success');
        }
    });

    it('starts fresh after closing the reminder before the first comparison', async () => {
        const f = fixture();
        const get = f.context.$;
        f.state.calibrating = true;
        await get('.js-occ-start').click();
        assert.equal(get('.js-occ-again').disabled, true);
        assert.equal(get('.js-occ-start').disabled, true);
        get('.js-occ-dialog').close();
        assert.equal(get('.js-occ-start').disabled, true);
        f.state.calibrating = false;
        f.context.calibrationActive = () => false;
        f.api.sync();
        assert.equal(get('.js-occ-start').disabled, false);
        await get('.js-occ-start').click();
        assert.deepEqual(f.events.map(([name]) => name), ['autotune_start', 'autotune_end']);
    });

    for (const action of ['apply', 'compare']) {
        it('rechecks an ambiguous legacy event during ' + action + ' before writing', async () => {
            const f = fixture();
            const reader = connectSensingReader(f);
            f.context.directResourceSession = reader.directResourceSession;
            if (action === 'apply') await f.api.start('compare');
            f.writes.length = 0;
            f.events.length = 0;
            Object.assign(f.state, { calibrating: true, ready: false });
            await reader.readSensing(f.client);
            Object.assign(f.state, { calibrating: false, ready: true });
            await reader.readSensing(f.client);
            const pending = Promise.withResolvers();
            const waiting = Promise.withResolvers();
            const request = f.client.request;
            let reads = 0;
            f.client.request = async (method, resource, data, options) => {
                if (resource === 'sensing' && method === 'get' && ++reads === (action === 'apply' ? 1 : 2)) {
                    waiting.resolve();
                    return pending.promise;
                }
                return request(method, resource, data, options);
            };
            const starting = f.api.start(action);
            await waiting.promise;
            const idle = { ...f.state };
            Object.assign(f.state, { calibrating: true, ready: false });
            reader.ingestDirectEvent('sensing', { ...f.state });
            pending.resolve(idle);
            await starting;
            await new Promise(resolve => setImmediate(resolve));
            assert.deepEqual(f.writes, []);
            assert.ok(reader.calibrationActive());
            assert.ok(!f.events.some(event => event.result === 'applied'));
        });
    }

    it('uses the newer sensing event when another controller starts calibration during a read', async () => {
        const f = fixture();
        const reader = connectSensingReader(f);
        const observations = [];
        const request = f.client.request;
        f.client.request = async (...args) => {
            const stale = await request(...args);
            observations.push(stale.calibrating);
            f.state.calibrating = true;
            reader.ingestDirectEvent('sensing', { ...f.state });
            return stale;
        };
        f.context.readSensing = async (...args) => {
            const current = await reader.readSensing(...args);
            observations.push(current.calibrating);
            return current;
        };
        await f.context.$('.js-occ-start').click();
        assert.deepEqual(observations, [false, true]);
        assert.deepEqual(f.writes, []);
        assert.deepEqual(f.events, []);
        assert.equal(f.api.busy(), false);
        assert.equal(f.context.$('.js-occ-again').disabled, true);
    });

    it('does not switch detectors when calibration starts during the diagnostic catalog request', async () => {
        const f = fixture();
        const request = f.client.request;
        f.client.request = async (method, resource, data) => {
            if (resource === 'diagnostics') f.state.calibrating = true;
            return request(method, resource, data);
        };
        await f.api.start('compare');
        assert.deepEqual(f.writes, []);
        assert.equal(f.storage.size, 0);
        assert.deepEqual(f.events, []);
    });

    it('checks calibration again between the final read and the first comparison or Apply write', async () => {
        for (const action of ['compare', 'apply']) {
            const f = fixture();
            const winner = action === 'apply' ? (await f.api.start('compare')).winner : null;
            const writes = f.writes.length;
            const events = f.events.length;
            const read = f.context.readSensing;
            let reads = 0;
            f.context.readSensing = (...args) => {
                if (++reads !== (winner ? 1 : 2)) return read(...args);
                // Finish the read, then deliver a concurrent event as preparation resolves.
                return { then(resolve) {
                    resolve({ ...f.state });
                    queueMicrotask(() => queueMicrotask(() => { f.context.calibrationActive = () => true; }));
                } };
            };
            await f.api.start(action);
            assert.equal(f.context.calibrationActive(), true);
            assert.equal(f.writes.length, writes);
            assert.equal(f.events.length, events);
            assert.equal(f.storage.size, 0);
            if (winner) assert.deepEqual(f.api.report().recommended, winner);
        }
    });

    it('defers a failed preparation read when another controller has already started calibration', async () => {
        for (const failedResource of ['sensing', 'diagnostics']) {
            const f = fixture();
            const request = f.client.request;
            f.client.request = async (method, resource, data) => {
                if (resource !== failedResource) return request(method, resource, data);
                f.context.calibrationActive = () => true;
                throw Object.assign(new Error('Timed out'), { code: 'timeout' });
            };
            await f.context.$('.js-occ-start').click();
            assert.deepEqual(f.events, []);
            assert.deepEqual(f.writes, []);
            assert.equal(f.context.$('.js-occ-again').disabled, true);
            assert.equal(f.api.busy(), false);
        }
    });

    it('preserves Auto-tune on clients without sensing events', async () => {
        const f = fixture();
        delete f.client.capabilities.events;
        const reader = connectSensingReader(f);
        reader.observeCalibration = () => assert.fail('Unexpected calibration observation');
        const notices = [];
        f.context.toast = message => notices.push(message);
        f.state.calibrating = true;
        await f.context.$('.js-occ-start').click();
        assert.deepEqual(f.writes, []);
        assert.deepEqual(f.events, []);
        assert.equal(notices.length, 1);
        assert.equal(f.context.$('.js-occ-again').disabled, false);
        f.state.calibrating = false;
        await f.api.start('compare');
        assert.equal(f.events.at(-1)[1].result, 'success');
        assert.deepEqual(f.state, f.before);
    });

    it('keeps the previous recommendation when the Apply preflight encounters calibration', async () => {
        const f = fixture();
        const { winner } = await f.api.start('compare');
        const count = f.writes.length;
        f.state.calibrating = true;
        await f.api.start('apply');
        assert.equal(f.writes.length, count);
        assert.equal(f.storage.size, 0);
        assert.deepEqual(f.api.report().recommended, winner);
        assert.equal(f.events.length, 2);
    });

    for (const action of ['compare', 'apply']) {
        it('requires a fresh threshold before ' + action + ' even when delayed events match the old settings', async () => {
            for (const interruptions of [1, 2]) {
                const f = fixture();
                if (action === 'apply') await f.api.start('compare');
                const reader = connectSensingReader(f);
                const request = f.client.request;
                const writes = f.writes.length;
                const savedThresholds = [];
                const save = f.context.localStorage.setItem;
                f.context.localStorage.setItem = (key, value) => {
                    savedThresholds.push(JSON.parse(value).threshold);
                    save(key, value);
                };
                f.state.threshold = 0.74;
                let deciding = action === 'apply', reads = 0;
                f.client.request = async (method, resource, data) => {
                    if (resource === 'diagnostics') deciding = true;
                    if (method === 'get' && resource === 'sensing' && deciding && f.writes.length === writes
                            && ++reads <= interruptions) reader.ingestDirectEvent('sensing', { ...f.before });
                    return request(method, resource, data);
                };
                await f.api.start(action);
                assert.equal(reads, 2);
                const compared = action === 'compare' && interruptions === 1;
                assert.deepEqual(savedThresholds, compared ? [0.74] : []);
                if (!compared) assert.equal(f.writes.length, writes);
                assert.equal(f.state.threshold, 0.74);
                assert.equal(f.storage.size, 0);
                assert.ok(!f.events.some(([name]) => name === 'autotune_applied'));
            }
        });

        it('defers ' + action + ' if a late idle event masked a running calibration', async () => {
            const f = fixture();
            if (action === 'apply') await f.api.start('compare');
            const reader = connectSensingReader(f);
            const request = f.client.request;
            const writes = f.writes.length, events = f.events.length;
            let deciding = action === 'apply', interrupted = false;
            f.client.request = async (method, resource, data) => {
                if (resource === 'diagnostics') deciding = true;
                if (deciding && resource === 'sensing' && !interrupted) {
                    interrupted = true;
                    Object.assign(f.state, { calibrating: true, ready: false });
                    reader.ingestDirectEvent('sensing', { ...f.before });
                }
                return request(method, resource, data);
            };
            await f.api.start(action);
            assert.ok(interrupted && f.context.calibrationActive());
            assert.equal(f.writes.length, writes);
            assert.equal(f.events.length, events);
            assert.equal(f.storage.size, 0);
        });

        it('leaves concurrent changes untouched when the first ' + action + ' write is rejected', async () => {
            const f = fixture();
            if (action === 'apply') await f.api.start('compare');
            connectSensingReader(f);
            const request = f.client.request;
            let patches = 0;
            f.client.request = async (method, resource, data) => {
                if (method === 'patch' && ++patches === 1) {
                    f.state.threshold = 0.74;
                    throw Object.assign(new Error('Busy'), { code: 'http_409' });
                }
                return request(method, resource, data);
            };
            await f.api.start(action);
            assert.equal(patches, 1);
            assert.equal(f.state.threshold, 0.74);
            assert.equal(f.storage.size, 0);
        });
    }

    it('restores High Accuracy despite a delayed Lightweight idle event during detector verification', async () => {
        const f = fixture({ initial: { detector: 'high_accuracy' }, onSample() {
            if (f.writes.length) f.client.connected = false;
            return 0.75;
        } });
        await f.api.start('compare');
        const writes = f.writes.length;
        assert.equal(writes, 1);
        assert.equal(f.storage.size, 1);
        f.client.connected = true;
        Object.assign(f.state, f.before, { detector: 'lightweight', calibrating: true, ready: false, threshold: 0.31 });
        const reader = connectSensingReader(f);
        const request = f.client.request;
        const idle = { ...f.state, calibrating: false };
        let delayed = true;
        f.client.request = async (method, resource, data) => {
            const result = await request(method, resource, data);
            if (method === 'patch' && data.detector) Object.assign(f.state, { calibrating: false, ready: true });
            if (method === 'get' && result.detector === 'high_accuracy' && delayed) {
                delayed = false;
                reader.ingestDirectEvent('sensing', idle);
            }
            return result;
        };
        await f.api.start('restore');
        assert.equal(delayed, false);
        assert.deepEqual(f.writes.slice(writes), [{ detector: 'high_accuracy' }, { threshold: f.before.threshold }]);
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
    });

    it('waits for Lightweight calibration when both detector and threshold events report idle', async () => {
        const f = fixture();
        const reader = connectSensingReader(f);
        const request = f.client.request;
        let reads = 0, earlyWrite = false, verified = false;
        f.client.request = async (method, resource, data) => {
            if (method === 'patch' && data.threshold !== undefined && f.state.calibrating) earlyWrite = true;
            if (method === 'get' && resource === 'sensing' && f.state.calibrating && ++reads === 4) {
                Object.assign(f.state, { calibrating: false, ready: true, threshold: 0.42 });
            }
            const result = await request(method, resource, data);
            if (method === 'patch' && data.detector === 'lightweight') {
                Object.assign(f.state, { calibrating: true, ready: false });
            }
            // ESPHome can publish both changes before the calibration-start event.
            if (result.calibrating && (reads === 2 || reads === 3)) {
                reader.ingestDirectEvent('sensing', { ...result, calibrating: false });
            }
            if (reads && result.calibrating === false && result.threshold === f.before.threshold) {
                verified = f.storage.size === 1;
            }
            return result;
        };
        await f.api.start('compare');
        assert.equal(earlyWrite, false);
        assert.ok(verified);
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
    });

    for (const boundary of ['GET', 'stream between polls', 'stream before acknowledgement']) {
        for (const withResult of [false, true]) {
            it('protects edits after Lightweight calibration ends via ' + boundary
                    + (withResult ? ' with an explicit result' : ' on older devices'), async () => {
                for (const outcome of ['unchanged', 'edit', ...(boundary === 'GET' || withResult ? [] : ['edit before ready'])]) {
                    const edit = outcome !== 'unchanged';
                    const f = fixture();
                    const reader = connectSensingReader(f);
                    f.context.directResourceSession = reader.directResourceSession;
                    const request = f.client.request;
                    const publish = fields => {
                        Object.assign(f.state, fields);
                        reader.ingestDirectEvent('sensing', { ...f.state });
                    };
                    const finished = { calibrating: false, ready: !withResult && outcome !== 'edit before ready', threshold: 0.42,
                        ...(withResult && { calibration_id: 7, calibration_reason: 'settings_change', calibration_result: 'success' }) };
                    const finish = () => {
                        publish(finished);
                        if (edit) publish({ threshold: 0.79 });
                        if (outcome === 'edit before ready') publish({ ready: true });
                    };
                    let reads = 0;
                    f.client.request = async (method, resource, data) => {
                        if (resource === 'sensing' && method === 'get' && f.api.restoring() && f.state.detector === 'lightweight') {
                            reads++;
                            if (boundary === 'GET') {
                                if (reads === 1) Object.assign(f.state, finished);
                                if (reads === 2 && edit) f.state.threshold = 0.79;
                            } else if (boundary === 'stream between polls' && reads === 2) {
                                // Deliver both changes between two restore polls.
                                const timer = f.context.setTimeout;
                                f.context.setTimeout = (fn, ms) => {
                                    f.context.setTimeout = timer;
                                    finish();
                                    timer(fn, ms);
                                };
                            }
                        }
                        const reply = await request(method, resource, data);
                        if (method === 'patch' && data.detector === 'lightweight' && boundary !== 'GET') {
                            publish({ calibrating: true, ready: false, ...(withResult && {
                                calibration_id: 7, calibration_reason: 'settings_change', calibration_result: 'running'
                            }) });
                            if (boundary === 'stream before acknowledgement') finish();
                        }
                        return reply;
                    };
                    const run = await f.api.start('compare');
                    assert.ok(reads >= 2);
                    assert.equal(f.state.threshold, edit ? 0.79 : f.before.threshold);
                    assert.equal(f.writes.filter(data => 'threshold' in data).length, edit ? 0 : 1);
                    assert.equal(f.storage.size, edit ? 1 : 0);
                    assert.equal(run.steps.recover, edit ? 'pending' : 'done');
                    if (edit) {
                        assert.deepEqual(f.events.at(-1), ['autotune_end', {
                            result: 'failure', stage: 'restore', error_type: 'settings_changed'
                        }]);
                        await f.api.start('restore');
                        assert.equal(f.state.threshold, f.before.threshold);
                        assert.equal(f.storage.size, 0);
                    }
                }
            });
        }
    }

    for (const priorResult of ['success', 'failure']) {
        for (const edited of [false, true]) {
            it('ignores historical ' + priorResult + ' before Lightweight restarts'
                    + (edited ? ' and preserves a later edit' : ' after verification timeouts'), async () => {
                const f = fixture({ initial: { calibration_id: 6, calibration_reason: 'manual', calibration_result: priorResult } });
                const reader = connectSensingReader(f);
                f.context.directResourceSession = reader.directResourceSession;
                const request = f.client.request;
                const publish = fields => {
                    Object.assign(f.state, fields);
                    reader.ingestDirectEvent('sensing', { ...f.state });
                };
                let reads = 0;
                f.client.request = async (method, resource, data, options) => {
                    if (resource === 'sensing' && method === 'get' && f.api.restoring() && f.state.detector === 'lightweight') {
                        if (++reads <= 2) throw Object.assign(new Error('offline'), { code: 'timeout' });
                        if (reads === 3) {
                            publish({ calibrating: false, calibration_result: 'success', threshold: 0.42 });
                            if (edited) publish({ threshold: 0.79 });
                            publish({ ready: true });
                        }
                    }
                    const response = await request(method, resource, data, options);
                    if (method === 'patch' && data.detector === 'lightweight') {
                        // ESPHome and Matter publish detector and threshold before the new cycle starts.
                        publish({ ready: false });
                        publish({ ready: false });
                        publish({ calibrating: true, calibration_id: 7, calibration_reason: 'settings_change',
                            calibration_result: 'running' });
                    }
                    return response;
                };
                const run = await f.api.start('compare');
                assert.ok(reads >= 3);
                assert.equal(run.steps.recover, edited ? 'pending' : 'done');
                assert.equal(f.state.threshold, edited ? 0.79 : f.before.threshold);
                assert.equal(f.writes.filter(data => 'threshold' in data).length, edited ? 0 : 1);
                assert.equal(f.storage.size, edited ? 1 : 0);
                assert.equal(f.events.at(-1)[1].result, edited ? 'failure' : 'success');
            });
        }
    }

    it('waits for the new cycle when a verified detector read still has the previous calibration ID', async () => {
        const f = fixture({ initial: { calibration_id: 9, calibration_reason: 'manual', calibration_result: 'success' } });
        const request = f.client.request;
        let reads = 0, early = false;
        f.client.request = async (method, resource, data, options) => {
            if (method === 'patch' && data.threshold !== undefined && reads < 4) early = true;
            if (resource === 'sensing' && method === 'get' && f.api.restoring() && f.state.detector === 'lightweight') {
                if (++reads === 3) Object.assign(f.state, { calibrating: true, calibration_id: 10,
                    calibration_reason: 'settings_change', calibration_result: 'running' });
                if (reads === 4) Object.assign(f.state, { calibrating: false, ready: true,
                    calibration_result: 'success', threshold: 0.42 });
            }
            const result = await request(method, resource, data, options);
            if (method === 'patch' && data.detector === 'lightweight') f.state.ready = false;
            return result;
        };
        const run = await f.api.start('compare');
        assert.ok(reads >= 4 && !early);
        assert.equal(run.steps.recover, 'done');
        assert.equal(f.state.threshold, f.before.threshold);
        assert.equal(f.storage.size, 0);
    });

    it('keeps recovery available if calibration restarts with a matching threshold during verification', async () => {
        const f = fixture();
        const request = f.client.request;
        f.client.request = async (method, resource, data) => {
            const result = await request(method, resource, data);
            if (method === 'patch' && data.threshold !== undefined) {
                Object.assign(f.state, { calibrating: true, ready: false });
            }
            return result;
        };
        const run = await f.api.start('compare');
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
        assert.equal(f.writes.filter(data => data.threshold !== undefined).length, 1);
        assert.equal(f.events.at(-1)[1].error_type, 'calibration_timeout');
    });

    it('allows recovery when the original detector is still calibrating after the restore deadline', async () => {
        const f = fixture();
        const request = f.client.request;
        f.client.request = async (method, resource, data) => {
            const response = await request(method, resource, data);
            if (method === 'patch' && data.detector === 'lightweight') f.state.calibrating = true;
            return response;
        };
        const run = await f.api.start('compare');
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
        assert.equal(f.api.restoring(), false);
        assert.equal(f.context.$('.js-occ-start').disabled, false);
        assert.equal(f.context.$('.js-occ-restore').disabled, false);
        assert.equal(f.context.$('.js-occ-restore').hidden, false);
        assert.deepEqual(f.events.at(-1), ['autotune_end', {
            result: 'failure', stage: 'restore', error_type: 'calibration_timeout'
        }]);
        f.state.calibrating = false;
        await f.api.start('restore');
        assert.equal(f.storage.size, 0);
        assert.deepEqual(f.state, f.before);
        assert.equal(f.events.length, 2);
    });

    it('records a preparation error when the first sensing read fails', async () => {
        const f = fixture();
        f.client.request = async () => { throw Object.assign(new Error('device details'), { code: 'timeout' }); };
        await f.api.start('compare');
        assert.deepEqual(f.events, [
            ['autotune_start', {}],
            ['autotune_end', { result: 'failure', stage: 'prepare', error_type: 'timeout' }]
        ]);
    });

    for (const stage of ['test', 'confirm']) {
        it('reports the ' + stage + ' stage for a conflicting write without sending device details', async () => {
            const f = fixture();
            const request = f.client.request;
            let conflict = true;
            f.client.request = async (method, resource, data) => {
                if (conflict && method === 'patch' && f.context.$('.js-occ-' + stage).dataset.state === 'active') {
                    conflict = false;
                    throw Object.assign(new Error('device details'), { code: 'http_409' });
                }
                return request(method, resource, data);
            };
            await f.api.start('compare');
            assert.deepEqual(f.events.at(-1), ['autotune_end', { result: 'failure', stage, error_type: 'http_409' }]);
            assert.deepEqual(f.state, f.before);
        });
    }

    it('leaves settings untouched when another tab holds the comparison lock or the device changes', async () => {
        const { api, context, writes, storage } = fixture();
        const alerts = [];
        context.toast = message => alerts.push(message);
        const dialog = context.$('.js-occ-dialog');
        dialog.showModal();
        let acquire;
        context.navigator = {
            locks: { request(_key, options, callback) {
                assert.equal(options.ifAvailable, true);
                acquire = callback;
            } },
        };
        await api.start('compare');
        await acquire(null);
        assert.equal(dialog.open, false);
        assert.equal(alerts.length, 1);
        await api.start('compare');
        context.conn.deviceId = 'device-B';
        await acquire({});
        assert.equal(writes.length, 0);
        assert.equal(storage.size, 0);
        assert.equal(api.busy(), false);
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
            ['autotune_end', {
                result: 'success', recommendation: 'change', ...result.winner,
                original_traffic_generator_mode: 'ping', original_csi_sample_spacing: 'half_slot',
                occupancy_median_delta: 23, occupancy_p10_delta: 23
            }]
        ]);
        const count = f.writes.length;
        await f.api.start('apply');
        assert.deepEqual(f.events.slice(2), [['autotune_applied', { ...result.winner }]]);
        assert.deepEqual(f.writes.slice(count), [{ ...result.winner }]);
        assert.equal(f.state.detector, 'lightweight');
        assert.equal(f.state.threshold, 0.62);
    });

    for (const [scenario, lostAck, reverted] of [
        ['after an accepted write', false, false],
        ['after a lost acknowledgement', true, false],
        ['when the device reverted the change', false, true]
    ]) {
        it('rechecks Apply once if calibration reports the old source ' + scenario, async () => {
            const f = fixture({ initial: { traffic_generator_mode: 'external' } });
            const { winner } = await f.api.start('compare');
            const reader = connectSensingReader(f);
            let displayed;
            reader.applySensingSnapshot = snapshot => {
                if (snapshot.traffic_generator_mode) displayed = snapshot.traffic_generator_mode;
            };
            const request = f.client.request;
            const count = f.writes.length;
            let checks = 0;
            f.client.request = async (method, resource, data) => {
                const result = await request(method, resource, data);
                if (f.api.restoring()) return result;
                if (method === 'patch') {
                    Object.assign(f.state, { calibrating: true, ready: false });
                    if (lostAck) throw Object.assign(new Error(), { code: 'timeout' });
                } else if (resource === 'sensing' && f.writes.length > count && ++checks === 1) {
                    assert.equal(result.traffic_generator_mode, winner.traffic_generator_mode);
                    reader.ingestDirectEvent('sensing', { ...f.before, calibrating: true, ready: false });
                    if (reverted) Object.assign(f.state, f.before);
                }
                return result;
            };
            const run = await f.api.start('apply');
            assert.equal(checks, 2);
            assert.deepEqual(f.writes.slice(count), [{ ...winner }]);
            assert.equal(f.storage.size, 0);
            assert.deepEqual(run.applied, reverted ? undefined : winner);
            assert.equal(displayed, f.state.traffic_generator_mode);
            assert.deepEqual(f.events.slice(2), reverted ? [] : [['autotune_applied', { ...winner }]]);
        });
    }

    for (const scenario of ['kept', 'reverted', 'changed by another controller', 'new High Accuracy threshold',
        'interrupted twice', 'lost acknowledgement']) {
        it('checks Apply against the device after a delayed matching event, ' + scenario, async () => {
            const thresholdChange = scenario === 'new High Accuracy threshold';
            const f = fixture({ initial: { detector: thresholdChange ? 'high_accuracy' : 'lightweight' } });
            const { winner } = await f.api.start('compare');
            const reader = connectSensingReader(f);
            const request = f.client.request;
            const count = f.writes.length;
            let checks = 0;
            f.client.request = async (method, resource, data) => {
                const response = await request(method, resource, data);
                if (method === 'patch') {
                    if (scenario === 'reverted') Object.assign(f.state, f.before);
                    if (scenario === 'changed by another controller') f.state.traffic_generator_mode = 'dns_tcp';
                    if (thresholdChange) f.state.threshold = 0.79;
                    if (scenario === 'lost acknowledgement') throw Object.assign(new Error(), { code: 'timeout' });
                } else if (resource === 'sensing' && f.writes.length > count) {
                    checks++;
                    if (scenario === 'interrupted twice' || checks === (scenario === 'lost acknowledgement' ? 2 : 1)) {
                        reader.ingestDirectEvent('sensing', { ...f.before, ...winner });
                    }
                }
                return response;
            };
            const run = await f.api.start('apply');
            assert.equal(checks, 2);
            assert.deepEqual(f.writes.slice(count), [{ ...winner }]);
            assert.deepEqual(run.applied, scenario === 'kept' ? winner : undefined);
            assert.deepEqual(f.events.slice(2), scenario === 'kept' ? [['autotune_applied', { ...winner }]] : []);
            assert.equal(f.storage.size, ['kept', 'reverted'].includes(scenario) ? 0 : 1);
            if (scenario === 'changed by another controller') assert.equal(f.state.traffic_generator_mode, 'dns_tcp');
            if (thresholdChange) assert.equal(f.state.threshold, 0.79);
        });
    }

    it('preserves a third configuration and offers explicit recovery after a conflicting comparison write', async () => {
        const f = fixture();
        connectSensingReader(f);
        const request = f.client.request;
        let changed = false;
        f.client.request = async (method, resource, data) => {
            const response = await request(method, resource, data);
            if (!changed && method === 'patch' && data.traffic_generator_mode) {
                changed = true;
                f.state.traffic_generator_mode = 'external';
            }
            return response;
        };
        const run = await f.api.start('compare');
        assert.equal(f.state.traffic_generator_mode, 'external');
        assert.equal(run.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
        assert.equal(f.events.at(-1)[1].result, 'failure');
        await f.api.start('restore');
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
    });

    it('confirms the final measurement before scoring and avoids overwriting an external change', async () => {
        let measuring = false;
        const f = fixture({ onSample() { measuring = true; return 0.75; } });
        const reader = connectSensingReader(f);
        const request = f.client.request;
        let interrupted = false;
        f.client.request = async (method, resource, data) => {
            if (measuring && !interrupted && resource === 'sensing' && method === 'get') {
                interrupted = true;
                reader.ingestDirectEvent('sensing', { ...f.state });
                f.state.traffic_generator_mode = 'external';
            }
            return request(method, resource, data);
        };
        const run = await f.api.start('compare');
        assert.ok(interrupted);
        assert.equal(run.rows.length, 0);
        assert.equal(f.state.traffic_generator_mode, 'external');
        assert.equal(f.storage.size, 1);
        assert.deepEqual(f.events.at(-1), ['autotune_end', {
            result: 'failure', stage: 'test', error_type: 'settings_changed'
        }]);
    });

    for (const [phase, update, detector] of [
        ['while measuring', { threshold: 0.79 }, 'high_accuracy'],
        ['while measuring', { threshold: 0.79 }, 'lightweight'],
        ['between measurements', { traffic_generator_mode: 'external' }, 'lightweight'],
        ['between measurements', { threshold: 0.79 }, 'lightweight'],
        ['between measurements', { detector: 'lightweight', calibrating: true }, 'lightweight'],
        ['between measurements', { enabled: false }, 'lightweight'],
        ['between measurements', { mode: 'csi_collection' }, 'high_accuracy'],
        ['at automatic recovery', { traffic_generator_mode: 'external' }, 'lightweight'],
        ['at automatic recovery', { csi_sample_spacing: 'half_slot' }, 'lightweight']
    ]) {
        it('preserves a concurrent change to ' + Object.keys(update)[0] + ' ' + phase + ' from ' + detector, async () => {
            let measuring = false;
            const f = fixture({ initial: { detector }, onSample() { measuring = true; return 0.75; } });
            const reader = connectSensingReader(f);
            const request = f.client.request;
            let reads = 0, writes, external;
            const due = () => phase === 'at automatic recovery' ? f.api.restoring()
                : ++reads === (phase === 'while measuring' ? 1 : 2);
            f.client.request = async (method, resource, data) => {
                if (!external && measuring && method === 'get' && resource === 'sensing' && due()) {
                    writes = f.writes.length;
                    Object.assign(f.state, update);
                    external = { ...f.state };
                    reader.ingestDirectEvent('sensing', external);
                }
                return request(method, resource, data);
            };
            const run = await f.api.start('compare');
            assert.ok(external);
            assert.deepEqual(f.state, external);
            assert.equal(f.writes.length, writes);
            if (phase === 'while measuring') assert.equal(run.rows.length, 0);
            assert.equal(writes === 0, detector === 'high_accuracy');
            assert.equal(run.steps.recover, writes ? 'pending' : 'skipped');
            assert.equal(f.storage.size, writes ? 1 : 0);
            assert.deepEqual(f.events.at(-1), ['autotune_end', {
                result: 'failure', stage: phase === 'at automatic recovery' ? 'restore' : 'test',
                error_type: 'settings_changed'
            }]);
            if (!writes) {
                assert.equal(await f.api.start('restore'), undefined);
                assert.deepEqual(f.state, external);
                assert.deepEqual(f.writes, []);
            } else if (update.threshold !== undefined) {
                await f.api.start('restore');
                assert.deepEqual(f.state, f.before);
                assert.equal(f.storage.size, 0);
            }
        });
    }

    for (const failure of ['none', 'http_503', 'invalid_envelope']) {
        const verification = failure === 'none' ? 'a direct read' : 'a failed read (' + failure + ')';
        it('protects the Lightweight threshold on a spacing-only Apply after ' + verification, async () => {
            const f = fixture({ onSample: state => state.traffic_generator_mode === 'ping'
                && state.csi_sample_spacing === 'distinct' ? 0.96 : 0.61 });
            const reader = connectSensingReader(f);
            const { winner } = await f.api.start('compare');
            assert.deepEqual({ ...winner }, { traffic_generator_mode: 'ping', csi_sample_spacing: 'distinct' });
            const writes = f.writes.length;
            const request = f.client.request;
            f.client.request = async (method, resource, data) => {
                const response = await request(method, resource, data);
                if (f.api.restoring()) return response;
                if (method === 'patch') {
                    f.state.threshold = 0.79;
                    reader.ingestDirectEvent('sensing', { ...f.state });
                } else if (failure !== 'none' && resource === 'sensing' && f.writes.length > writes) {
                    throw Object.assign(new Error(), { code: failure });
                }
                return response;
            };
            const run = await f.api.start('apply');
            assert.equal(run.applied, undefined);
            assert.equal(f.state.threshold, 0.79);
            assert.deepEqual(f.writes.slice(writes), [{ ...winner }]);
            assert.equal(f.storage.size, 1);
            assert.deepEqual(f.events.slice(2), []);
            await f.api.start('restore');
            assert.deepEqual(f.state, f.before);
            assert.equal(f.storage.size, 0);
        });
    }

    it('allows a new Lightweight threshold when Apply changes the traffic source', async () => {
        const f = fixture();
        connectSensingReader(f);
        const { winner } = await f.api.start('compare');
        assert.notEqual(winner.traffic_generator_mode, f.before.traffic_generator_mode);
        const request = f.client.request;
        f.client.request = async (method, resource, data) => {
            const response = await request(method, resource, data);
            if (method === 'patch') f.state.threshold = 0.79;
            return response;
        };
        const run = await f.api.start('apply');
        assert.deepEqual(run.applied, winner);
        assert.equal(f.state.threshold, 0.79);
        assert.equal(f.storage.size, 0);
    });

    for (const outcome of ['new source', 'new threshold', 'accepted', 'reverted']) {
        it('checks the current settings before automatic recovery after a failed Apply read, ' + outcome, async () => {
            for (const code of ['http_503', 'invalid_envelope']) {
                const f = fixture({ initial: { detector: 'high_accuracy' } });
                const { winner } = await f.api.start('compare');
                const reader = connectSensingReader(f);
                const request = f.client.request;
                const count = f.writes.length;
                let failed = 0;
                f.client.request = async (method, resource, data) => {
                    const response = await request(method, resource, data);
                    if (f.api.restoring()) return response;
                    if (method === 'patch') {
                        if (outcome === 'new source') f.state.traffic_generator_mode = 'external';
                        if (outcome === 'new threshold') f.state.threshold = 0.79;
                        if (outcome === 'reverted') Object.assign(f.state, f.before);
                        reader.ingestDirectEvent('sensing', { ...f.state });
                    } else if (resource === 'sensing' && f.writes.length > count) {
                        failed++;
                        throw Object.assign(new Error(), { code });
                    }
                    return response;
                };
                const run = await f.api.start('apply');
                const conflict = outcome === 'new source' || outcome === 'new threshold';
                assert.ok(failed);
                assert.equal(run.applied, undefined);
                assert.deepEqual(f.events.slice(2), []);
                assert.deepEqual(f.writes[count], { ...winner });
                assert.equal(f.writes.length - count, outcome === 'accepted' ? 2 : 1);
                assert.equal(f.storage.size, conflict ? 1 : 0);
                if (conflict) {
                    if (outcome === 'new source') assert.equal(f.state.traffic_generator_mode, 'external');
                    else assert.equal(f.state.threshold, 0.79);
                    assert.equal(f.context.$('.js-occ-restore').hidden, false);
                    await f.api.start('restore');
                }
                assert.deepEqual(f.state, f.before);
                assert.equal(f.storage.size, 0);
            }
        });
    }

    it('does not wait for a new ID when an unverified Apply already reverted to the original source', async () => {
        const f = fixture({ initial: { calibration_id: 6, calibration_reason: 'manual', calibration_result: 'success' } });
        const request = f.client.request;
        let applying = false, writes = 0;
        f.client.request = async (method, resource, data, options) => {
            if (applying && method === 'patch') {
                writes++;
                throw Object.assign(new Error('offline'), { code: 'timeout' });
            }
            if (applying && writes && resource === 'sensing' && !f.api.restoring()) {
                throw Object.assign(new Error('offline'), { code: 'http_503' });
            }
            const result = await request(method, resource, data, options);
            if (method === 'patch' && data.detector === 'lightweight') {
                Object.assign(f.state, { calibration_id: 7, calibration_reason: 'settings_change', threshold: 0.42 });
            }
            return result;
        };
        const comparison = await f.api.start('compare');
        assert.equal(comparison.steps.recover, 'done');
        applying = true;
        await f.api.start('apply');
        assert.equal(writes, 1);
        assert.equal(f.storage.size, 0);
        assert.equal(f.state.threshold, f.before.threshold);
    });

    it('keeps recovery available when delayed events displace both final restoration reads', async () => {
        const f = fixture();
        const reader = connectSensingReader(f);
        const request = f.client.request;
        let restored = false, checks = 0;
        f.client.request = async (method, resource, data) => {
            if (method === 'patch' && data.threshold !== undefined) restored = true;
            if (restored && method === 'get' && resource === 'sensing' && ++checks > 1 && checks <= 3) {
                f.state.threshold = 0.74;
                reader.ingestDirectEvent('sensing', { ...f.before });
            }
            return request(method, resource, data);
        };
        const run = await f.api.start('compare');
        assert.equal(checks, 3);
        assert.equal(f.state.threshold, 0.74);
        assert.equal(f.writes.filter(data => data.threshold !== undefined).length, 1);
        assert.equal(f.storage.size, 1);
        assert.equal(run.steps.recover, 'pending');
        assert.deepEqual(f.events.at(-1), ['autotune_end', {
            result: 'failure', stage: 'restore', error_type: 'settings_changed'
        }]);
        await f.api.start('restore');
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);
    });

    it('uses the repeated measurements for signed occupancy differences in percentage points', async () => {
        let samples = 0;
        const f = fixture({ chip: 'ESP32-C5', onSample: state => {
            const repeated = samples >= 8 * 30;
            const lowerTail = samples++ % 30 < 5;
            if (state.traffic_generator_mode === 'ping') return repeated ? (lowerTail ? 0.93 : 0.96) : 0.72;
            if (state.traffic_generator_mode === 'wifi_raw' && state.csi_sample_spacing === 'half_slot')
                return repeated ? (lowerTail ? 0.89 : 0.955) : 0.99;
            return 0.70;
        } });
        await f.api.start('compare');
        const [, end] = f.events.at(-1);
        assert.equal(end.recommendation, 'change');
        assert.equal(end.occupancy_median_delta, -0.5);
        assert.equal(end.occupancy_p10_delta, -4);
    });

    it('opens live progress, resumes the same run after closing, and keeps its result available', async () => {
        const progress = [];
        const estimates = new Set();
        const clocks = new Set();
        const counts = new Set();
        const progressActions = new Set();
        const f = fixture({ onSample() {
            const get = f.context.$;
            const dialog = get('.js-occ-dialog');
            assert.ok(dialog.open);
            assert.equal(get('.js-occ-test').dataset.state, 'active');
            progress.push(get('.js-occ-progress').value);
            estimates.add(get('.js-occ-eta').textContent);
            clocks.add(get('.js-occ-clock').textContent);
            counts.add(get('.js-occ-sample-count').textContent);
            progressActions.add(get('.js-occ-start').textContent);
            if (progress.length === 2) {
                dialog.close();
                assert.equal(dialog.open, false);
                get('.js-occ-start').click();
                assert.ok(dialog.open);
            }
            return 0.8;
        } });
        const get = f.context.$;
        const initialAction = get('.js-occ-start').textContent;
        await get('.js-occ-start').click();
        assert.ok(progress.some(value => value > 0 && value < get('.js-occ-progress').max));
        assert.equal(progressActions.size, 1);
        assert.equal(new Set([initialAction, ...progressActions, get('.js-occ-start').textContent]).size, 3);
        assert.ok(estimates.size > clocks.size);
        assert.equal(clocks.size, new Set(progress).size);
        assert.equal(counts.size, 30);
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
        ['keeps original raw despite a P10 gain within the preference limits', 'wifi_raw', 0.98, 0.92, null],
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

    it('keeps sending to a fixed Wi-Fi raw destination while comparing, confirming, restoring, and applying spacing', async () => {
        const target = '02:00:00:00:00:01';
        const f = fixture({ chip: 'ESP32-C3',
            initial: { traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: target },
            onSample: state => {
                if (state.traffic_generator_mode !== 'wifi_raw') return 0.99;
                return state.csi_sample_spacing === 'distinct' ? 0.85 : 0.65;
            } });
        f.client.capabilities.features.traffic_generator_target_mac = true;
        connectSensingReader(f);
        await f.api.start('compare');
        const report = f.api.report();
        const winner = { traffic_generator_mode: 'wifi_raw', csi_sample_spacing: 'distinct' };
        assert.deepEqual({ ...report.recommended }, winner);
        assert.deepEqual(Array.from(report.measurements, row => [row.csi_sample_spacing, !!row.repeat]), [
            ['half_slot', false], ['distinct', false], ['half_slot', true], ['distinct', true]
        ]);
        assert.ok(report.measurements.every(row => row.traffic_generator_mode === 'wifi_raw'));
        assert.deepEqual(f.state, f.before);
        assert.equal(f.storage.size, 0);

        const writes = f.writes.length;
        await f.api.start('apply');
        assert.deepEqual(f.writes.slice(writes), [{ csi_sample_spacing: 'distinct' }]);
        assert.ok(f.writes.every(write => !('traffic_generator_mode' in write) && !('traffic_generator_target_mac' in write)));
        assert.deepEqual(f.state, { ...f.before, csi_sample_spacing: 'distinct' });
        assert.deepEqual({ ...f.api.report().applied }, winner);
        assert.equal(JSON.stringify([f.api.report(), f.events]).includes(target), false);
        assert.equal(f.storage.size, 0);
    });

    it('rejects a spacing-only Apply after the fixed Wi-Fi raw destination changes', async () => {
        const f = fixture({ chip: 'ESP32-C3',
            initial: { traffic_generator_mode: 'wifi_raw', traffic_generator_target_mac: '02:00:00:00:00:01',
                csi_sample_spacing: 'distinct' },
            onSample: state => state.csi_sample_spacing === 'half_slot' ? 0.95 : 0.65 });
        f.client.capabilities.features.traffic_generator_target_mac = true;
        connectSensingReader(f);
        const { winner } = await f.api.start('compare');
        assert.deepEqual({ ...winner }, { traffic_generator_mode: 'wifi_raw', csi_sample_spacing: 'half_slot' });
        const writes = f.writes.length;
        f.state.traffic_generator_target_mac = '02:00:00:00:00:02';
        const run = await f.api.start('apply');
        assert.equal(run.applied, undefined);
        assert.equal(f.writes.length, writes);
        assert.equal(f.storage.size, 0);
    });

    for (const phase of ['measurement', 'confirmation', 'restoration', 'before Apply', 'during Apply', 'unchanged']) {
        it('binds a raw recommendation to the measured destination, ' + phase, async () => {
            const first = '02:00:00:00:00:01';
            const second = '02:00:00:00:00:02';
            const stored = [];
            const f = fixture({ chip: 'ESP32-C3', initial: { traffic_generator_target_mac: first }, onSample: state => {
                if (state.traffic_generator_mode !== 'wifi_raw') return 0.65;
                const confirming = f.context.$('.js-occ-confirm').dataset.state === 'active';
                if (phase === (confirming ? 'confirmation' : 'measurement')) replaceDestination();
                return state.csi_sample_spacing === 'half_slot' ? 0.95 : 0.84;
            } });
            f.client.capabilities.features.traffic_generator_target_mac = true;
            const reader = connectSensingReader(f);
            function replaceDestination() {
                if (f.state.traffic_generator_target_mac === second) return;
                f.state.traffic_generator_target_mac = second;
                reader.ingestDirectEvent('sensing', { ...f.state });
            }
            const save = f.context.localStorage.setItem;
            f.context.localStorage.setItem = (key, value) => {
                stored.push(value);
                save(key, value);
            };
            const request = f.client.request;
            f.client.request = async (method, resource, data) => {
                if (phase === 'restoration' && f.api.restoring() && method === 'patch') replaceDestination();
                return request(method, resource, data);
            };
            const result = await f.api.start('compare');
            const stage = { measurement: 'test', confirmation: 'confirm', restoration: 'restore' }[phase];
            if (stage) {
                assert.equal(result.steps.recover, 'done');
                assert.equal(result.winner, null);
                assert.equal(f.api.report().complete, false);
                assert.deepEqual(f.events.at(-1), ['autotune_end', {
                    result: 'failure', stage, error_type: 'settings_changed'
                }]);
            } else {
                assert.equal(result.winner.traffic_generator_mode, 'wifi_raw');
                if (phase === 'before Apply') replaceDestination();
                f.client.request = async (method, resource, data) => {
                    const response = await request(method, resource, data);
                    if (phase === 'during Apply' && method === 'patch') replaceDestination();
                    return response;
                };
                const writes = f.writes.length;
                const run = await f.api.start('apply');
                assert.equal(f.writes.length - writes, phase === 'before Apply' ? 0 : phase === 'during Apply' ? 2 : 1);
                assert.deepEqual(run.applied, phase === 'unchanged' ? result.winner : undefined);
                assert.equal(f.events.some(([name]) => name === 'autotune_applied'), phase === 'unchanged');
            }
            if (phase !== 'unchanged') assert.deepEqual(f.state, { ...f.before, traffic_generator_target_mac: second });
            assert.equal(f.storage.size, 0);
            for (const mac of [first, second]) {
                assert.equal(JSON.stringify([stored, f.api.report(), f.events, f.writes]).includes(mac), false);
            }
        });
    }

    for (const [phase, atSample] of [['test', 1], ['test', 30], ['confirm', 1], ['confirm', 30]]) {
        it('discards raw data when the destination changes and returns during ' + phase + ' sample ' + atSample, async () => {
            const first = '02:00:00:00:00:01', second = '02:00:00:00:00:02';
            let samples = 0;
            const f = fixture({ chip: 'ESP32-C3', initial: { traffic_generator_target_mac: first }, onSample: state => {
                if (state.traffic_generator_mode !== 'wifi_raw' || state.csi_sample_spacing !== 'distinct') return 0.65;
                if (f.context.$('.js-occ-' + phase).dataset.state !== 'active') return 0.96;
                if (++samples === atSample) {
                    for (const target of [second, first]) {
                        state.traffic_generator_target_mac = target;
                        reader.ingestDirectEvent('sensing', { ...state });
                    }
                }
                return 0.98;
            } });
            f.client.capabilities.features.traffic_generator_target_mac = true;
            const reader = connectSensingReader(f);
            f.context.directResourceSession = reader.directResourceSession;
            const run = await f.api.start('compare');
            assert.equal(samples, atSample);
            assert.equal(run.steps.recover, 'done');
            assert.equal(f.api.report().recommended, null);
            assert.equal(f.api.report().complete, false);
            assert.deepEqual(f.events.at(-1), ['autotune_end', {
                result: 'failure', stage: phase, error_type: 'settings_changed'
            }]);
            assert.equal(await f.api.start('apply'), undefined);
            assert.deepEqual(f.state, f.before);
            assert.equal(f.storage.size, 0);
            assert.ok(!JSON.stringify([f.api.report(), f.events, f.writes]).includes(second));
        });
    }

    for (const original of ['wifi_raw', 'ping']) {
        for (const timing of ['before', 'during']) {
            it('checks a changed raw destination ' + timing + ' Apply from ' + original + ' to DNS only for a raw baseline', async () => {
                const f = fixture({ chip: 'ESP32-C3', initial: { traffic_generator_mode: original, traffic_generator_target_mac: 'auto' } });
                f.client.capabilities.features.traffic_generator_target_mac = true;
                connectSensingReader(f);
                const { winner } = await f.api.start('compare');
                assert.equal(winner.traffic_generator_mode, 'dns');
                const mac = '02:00:00:00:00:01';
                if (timing === 'before') f.state.traffic_generator_target_mac = mac;
                const request = f.client.request;
                f.client.request = async (method, resource, data) => {
                    if (method === 'patch') f.state.traffic_generator_target_mac = mac;
                    return request(method, resource, data);
                };
                const writes = f.writes.length;
                const run = await f.api.start('apply');
                const rawBaseline = original === 'wifi_raw';
                assert.deepEqual(run.applied, rawBaseline ? undefined : winner);
                assert.equal(f.writes.length - writes, rawBaseline ? (timing === 'before' ? 0 : 2) : 1);
                assert.equal(f.state.traffic_generator_mode, rawBaseline ? original : 'dns');
                assert.equal(f.state.traffic_generator_target_mac, mac);
                assert.equal(f.storage.size, 0);
            });
        }
    }

    for (const [field, other] of [
        ['traffic_generator_target_mac', '02:00:00:00:00:02'],
        ['traffic_generator_mode', 'ping'],
        ['csi_sample_spacing', 'half_slot']
    ]) {
        for (const source of ['readiness', 'readiness without events', 'shared GET', 'event']) {
            it('discards a mixed measurement when ' + source + ' reveals temporary ' + field, async () => {
                const f = fixture({ chip: 'ESP32-C5', initial: { traffic_generator_target_mac: 'auto' },
                    onSample: state => state[field] === other ? 0.98 : 0.61 });
                f.client.capabilities.features.traffic_generator_target_mac = true;
                const readiness = source.startsWith('readiness');
                const reader = source === 'readiness without events' ? null : connectSensingReader(f);
                if (reader) f.context.directResourceSession = reader.directResourceSession;
                else f.client.capabilities.events = [];
                const request = f.client.request;
                let reads = 0, samples = 0, measured;
                f.client.request = async (method, resource, data, options) => {
                    if (method === 'patch' && data.traffic_generator_mode === 'wifi_raw'
                            && data.csi_sample_spacing === 'distinct' && !measured) {
                        measured = { ...f.state, ...data };
                    }
                    if (measured && !f.api.restoring()) {
                        // The first GET verifies the PATCH. The next one checks readiness.
                        if (resource === 'sensing' && method === 'get' && ++reads === 2 && readiness) {
                            f.state[field] = other;
                            const snapshot = await request(method, resource, data, options);
                            f.state[field] = measured[field];
                            return snapshot;
                        }
                        if (resource === 'diagnostics' && ++samples === 1 && !readiness) {
                            f.state[field] = other;
                            if (source === 'event') reader.ingestDirectEvent('sensing', { ...f.state });
                            else await reader.readSensing(f.client);
                            f.state[field] = measured[field];
                            if (source === 'event') reader.ingestDirectEvent('sensing', { ...f.state });
                        }
                    }
                    return request(method, resource, data, options);
                };
                const run = await f.api.start('compare');
                assert.ok(measured && reads >= 2);
                assert.equal(samples, readiness ? 0 : 1);
                assert.equal(run.steps.recover, 'done');
                assert.equal(f.api.report().complete, false);
                assert.equal(f.api.report().recommended, null);
                assert.equal(await f.api.start('apply'), undefined);
                assert.deepEqual(f.events.at(-1), ['autotune_end', {
                    result: 'failure', stage: 'test', error_type: 'settings_changed'
                }]);
                assert.deepEqual(f.state, f.before);
                assert.equal(f.storage.size, 0);
            });
        }
    }

    it('does not count delayed events from the previous pair while settling or checking readiness', async () => {
        const f = fixture();
        const reader = connectSensingReader(f);
        f.context.directResourceSession = reader.directResourceSession;
        const request = f.client.request;
        const schedule = f.context.setTimeout;
        let old, delayed, delivered = 0, interrupted = 0;
        f.client.request = async (method, resource, data, options) => {
            if (method === 'patch' && data.csi_sample_spacing && !f.api.restoring()) old = { ...f.state };
            const response = await request(method, resource, data, options);
            if (delayed && resource === 'sensing' && method === 'get') {
                interrupted++;
                reader.ingestDirectEvent('sensing', delayed);
                delayed = null;
            }
            return response;
        };
        f.context.setTimeout = (fn, delay) => {
            if (old) {
                delivered++;
                reader.ingestDirectEvent('sensing', old);
                delayed = old;
                old = null;
            }
            schedule(fn, delay);
        };
        const run = await f.api.start('compare');
        assert.ok(delivered > 0 && interrupted > 0);
        assert.equal(run.complete, true);
        assert.equal(run.winner.traffic_generator_mode, 'dns');
        assert.deepEqual(f.state, f.before);
    });

    it('does not undo a concurrent threshold edit while recovering from a changed raw destination', async () => {
        const f = fixture({ chip: 'ESP32-C3', initial: { traffic_generator_target_mac: 'auto' }, onSample: state => {
            if (state.traffic_generator_mode === 'wifi_raw') {
                state.traffic_generator_target_mac = '02:00:00:00:00:01';
                state.threshold = 0.79;
            }
            return 0.91;
        } });
        f.client.capabilities.features.traffic_generator_target_mac = true;
        connectSensingReader(f);
        const result = await f.api.start('compare');
        assert.equal(result.steps.recover, 'pending');
        assert.equal(f.storage.size, 1);
        assert.equal(f.state.threshold, 0.79);
        await f.api.start('restore');
        assert.deepEqual(f.state, { ...f.before, traffic_generator_target_mac: '02:00:00:00:00:01' });
        assert.equal(f.storage.size, 0);
    });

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
            ['autotune_start', {}], ['autotune_end', { result: 'failure', stage: 'restore', error_type: 'disconnected' }]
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
    it('cancels the sampling window if the connected device changes and blocks offline exports', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { context } = runtime;
        const alerts = [];
        context.toast = message => alerts.push(message);
        context.$ = () => null;
        assert.equal(await context.monitorStartDiagnosticReport(), null);
        const client = { connected: false, request: async () => ({}) };
        runtime.setClient(client);
        assert.equal(await context.monitorStartDiagnosticReport(), null);
        client.connected = true;
        const sample = context.monitorStartDiagnosticReport({ sampleDurationSec: 2 });
        assert.equal(await context.monitorStartDiagnosticReport(), null);
        runtime.setClient({ ...client });
        assert.equal(await sample, null);
        await context.monitorCopyDiagnosticReport();
        context.monitorDownloadDiagnosticReport();
        assert.equal(alerts.length, 5);
        assert.equal(runtime.timers.size, 0);
    });

    it('removes temporary clipboard controls after both acceptance and denial and releases download URLs', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { context, timers } = runtime;
        const button = { textContent: 'test label' };
        const inserted = new Set();
        const copied = [], clicked = [], revoked = [];
        const warnings = [];
        context.console = { warn: (_message, error) => warnings.push(error) };
        context.$ = selector => selector === '.js-mon-report-copy' ? button : null;
        context.window.location = new URL('https://test.espectre.dev/');
        const revision = 'b'.repeat(40);
        const asset = revision.slice(0, 12);
        Object.assign(context.document, {
            querySelector: selector => selector.startsWith('meta') ? { content: revision } : { src: '/monitor.js?v=' + asset },
            createElement: tag => ({
                tag, style: {}, select() { copied.push(this.value); }, click() { clicked.push(this.href); },
            }),
            body: { appendChild: node => inserted.add(node), removeChild: node => inserted.delete(node) },
            execCommand: () => false,
        });
        runtime.setClient({ connected: true, request: async () => ({ csi_accepted_pps: 15 }) });
        const sample = context.monitorStartDiagnosticReport({ sampleDurationSec: 1 });
        await runtime.nextTimer();
        const report = await sample;
        assert.equal(report.client.site_revision, revision);
        assert.equal(report.client.monitor_revision, asset);
        await context.monitorCopyDiagnosticReport();
        assert.equal(inserted.size, 0);
        assert.equal(timers.size, 0);
        assert.equal(warnings.length, 1);
        context.document.execCommand = command => command === 'copy';
        await context.monitorCopyDiagnosticReport();
        assert.equal(inserted.size, 0);
        assert.equal(copied.length, 2);
        assert.deepEqual(JSON.parse(copied[1].split('\n').slice(1, -1).join('\n')), JSON.parse(JSON.stringify(report)));
        assert.notEqual(button.textContent, 'test label');
        await runtime.nextTimer();
        assert.equal(button.textContent, 'test label');
        context.Blob = Blob;
        context.URL = { createObjectURL: blob => blob, revokeObjectURL: blob => revoked.push(blob) };
        context.monitorDownloadDiagnosticReport();
        assert.equal(inserted.size, 0);
        assert.equal(clicked[0].type, 'application/json');
        assert.equal(revoked.length, 0);
        await runtime.nextTimer();
        assert.deepEqual(revoked, clicked);
        const unavailable = new Error('unavailable');
        context.URL.createObjectURL = () => { throw unavailable; };
        context.monitorDownloadDiagnosticReport();
        assert.equal(warnings.at(-1), unavailable);
        assert.equal(clicked.length, 1);
    });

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
            connected: true, compatible: true,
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

const flashS3Rom = { BOOTLOADER_FLASH_OFFSET: 0, IMAGE_CHIP_ID: 9 };

function flashFactoryImage(bootloaderOffset = 0, imageChipId = flashS3Rom.IMAGE_CHIP_ID) {
    const factory = new Uint8Array(0x50000).fill(0xFF);
    const partition = (offset, type, subtype, address, size) => {
        factory[offset] = 0xAA;
        factory[offset + 1] = 0x50;
        factory[offset + 2] = type;
        factory[offset + 3] = subtype;
        new DataView(factory.buffer).setUint32(offset + 4, address, true);
        new DataView(factory.buffer).setUint32(offset + 8, size, true);
    };
    factory[bootloaderOffset] = 0xE9;
    factory[bootloaderOffset + 1] = 0;
    new DataView(factory.buffer).setUint16(bootloaderOffset + 12, imageChipId, true);
    factory[bootloaderOffset + 23] = 0;
    partition(0x8000, 0x01, 0x02, 0x9000, 0x5000);
    partition(0x8020, 0x01, 0x00, 0xE000, 0x2000);
    partition(0x8040, 0x01, 0x04, 0x10000, 0x1000);
    partition(0x8060, 0x00, 0x10, 0x20000, 0x10000);
    partition(0x8080, 0x00, 0x11, 0x30000, 0x10000);
    factory[0x20000] = 0xE9;
    factory[0x20001] = 0;
    new DataView(factory.buffer).setUint16(0x2000C, imageChipId, true);
    factory[0x20017] = 0;
    return factory;
}

let ImprovSerial;
let ESPLoader;
let Transport;
before(async () => {
    const { outputFiles } = await build({ ...serialConfig, write: false });
    ({ ImprovSerial, ESPLoader, Transport } = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].contents).toString('base64')}`));
});

describe('USB firmware installer', () => {
    const settle = () => new Promise(resolve => setImmediate(resolve));

    // Bind event handlers to the controls in the shipping fragment. The dynamic
    // menus and select options are built by the installer itself.
    function controls() {
        const document = new EventTarget();
        const matches = new Map();
        class Control extends EventTarget {
            constructor(tag) {
                super();
                this.tag = tag;
                this.children = [];
                this.dataset = {};
                this.attributes = new Map();
                this.value = '';
                this.isConnected = true;
            }
            setAttribute(key, value) { this.attributes.set(key, String(value)); }
            getAttribute(key) { return this.attributes.get(key); }
            append(...items) { this.children.push(...items); }
            replaceChildren(...items) {
                this.children = items;
                if (this.tag === 'select') this.value = '';
            }
            appendChild(item) {
                if (this.tag === 'select' && !this.children.length) this.value = item.value;
                this.append(item);
            }
            get options() { return this.children; }
            set innerHTML(html) {
                // Collect text nodes from the ANSI renderer's escaped output.
                const textNodes = html.match(/(?<=^|>)[^<>]+/g) ?? [];
                this.content = { textContent: textNodes.join('') };
            }
            querySelector(selector) {
                return this.children.find(node => '.' + node.className === selector)
                    || matches.get(selector)?.[0];
            }
            focus() { document.activeElement = this; }
            click() {
                if (!this.disabled) return this.dispatchEvent(new Event('click', { cancelable: true }));
            }
            requestFullscreen() {
                document.fullscreenElement = this;
                document.dispatchEvent(new Event('fullscreenchange'));
            }
        }
        document.createElement = tag => new Control(tag);
        document.exitFullscreen = () => {
            document.fullscreenElement = null;
            document.dispatchEvent(new Event('fullscreenchange'));
        };
        for (const [, tag, attrs] of toolContent.flash.matchAll(/<(\w+)\b([^>]*)>/g)) {
            const node = new Control(tag);
            const id = attrs.match(/\bid="([^"]+)"/)?.[1];
            const classes = attrs.match(/class="([^"]+)"/)?.[1]?.split(/\s+/) || [];
            const step = attrs.match(/data-flash-step="([^"]+)"/)?.[1];
            const selectors = classes.map(name => '.' + name);
            if (id) selectors.push('#' + id);
            if (step) {
                node.dataset.flashStep = step;
                selectors.push('[data-flash-step="' + step + '"]');
            }
            if (tag === 'option') selectors.push('option[value="' + attrs.match(/value="([^"]+)"/)[1] + '"]');
            node.hidden = /\bhidden\b/.test(attrs);
            for (const selector of selectors) {
                if (!matches.has(selector)) matches.set(selector, []);
                matches.get(selector).push(node);
            }
        }
        const $$ = selector => selector === '.flash-frontend-choice'
            ? $('.js-flash-frontend-switch').children.filter(node => node.tag === 'button')
            : matches.get(selector) || [];
        const $ = selector => $$(selector)[0];
        document.getElementById = id => $('#' + id);
        $('#flash-channel').value = 'release';
        return { document, $, $$ };
    }

    function catalog(channel) {
        const artifact = (chip, build_type = 'factory') => ({
            chip, chip_family: chip.toUpperCase().replace(/^ESP32(?=\w)/, 'ESP32-'),
            chip_label: chip, build_type, url: '/' + chip + '-' + build_type + '.bin',
        });
        return {
            channel, version: channel === 'release' ? '3.2.3' : '3.3.0-rc.1',
            frontends: {
                matter: { label: 'Matter', artifacts: [artifact('esp32s3')] },
                native: { label: 'Native', artifacts: [artifact('esp32s3'), artifact('esp32s3', 'ota'),
                    artifact('esp32c3'), artifact('esp32'), artifact('esp32s2'),
                    artifact('esp32c5'), artifact('esp32c6')] },
                esphome: { label: 'ESPHome', artifacts: [artifact('esp32c3')] },
            }
        };
    }

    function installer() {
        const { document, $, $$ } = controls();
        const events = [], calls = [], downloads = [], warnings = [], notices = [], catalogs = {};
        const location = new URL('http://localhost/tools/flash/');
        const window = Object.assign(new EventTarget(), {
            location,
            confirm: () => { calls.push('confirm'); return true; },
            QRCode: class {
                static CorrectLevel = { M: 0 };
                constructor(canvas, options) { canvas.append(options.text); }
            },
        });
        const board = {
            chip: 'ESP32-S3',
            rom: flashS3Rom,
            installed: flashFactoryImage(),
            info: { chipFamily: 'ESP32-S3', firmware: 'ESPectre Native', version: '3.2.2' },
            state: ImprovSerialCurrentState.READY, chunks: [], writes: [], writeStarted: Promise.withResolvers(),
        };
        const reader = {
            async read() {
                const text = board.chunks.shift();
                if (text instanceof Error) throw text;
                return text === undefined ? { done: true } : { value: new TextEncoder().encode(text) };
            },
            async cancel() { calls.push('cancel'); },
            releaseLock() { calls.push('release'); },
        };
        const port = {
            getInfo: () => ({ usbVendorId: 0x303a, usbProductId: 1 }),
            async setSignals({ requestToSend }) { calls.push(requestToSend ? 'reset' : 'resume'); },
            async open() { this.readable = { getReader: () => reader }; calls.push('open'); },
            async close() { this.readable = null; calls.push('close'); },
        };
        const serial = {
            addEventListener(type, listener) { this[type] = listener; },
            async requestPort() { calls.push('select'); return port; },
        };
        const api = {
            ImprovSerialCurrentState,
            ImprovSerial: class {
                async initialize() {
                    if (!board.info) throw new Error('No response');
                    await this.requestCurrentState();
                    await this.requestInfo();
                    this.nextUrl = board.nextUrl;
                }
                async requestCurrentState() { this.state = board.state; }
                async requestInfo() { this.info = board.info; }
                async close() { calls.push('close-improv'); }
                async provision() { calls.push('provision'); this.nextUrl = board.nextUrl; }
                async requestMatterOnboarding() { return board.codes; }
            },
            Transport: class {
                setDeviceLostCallback(callback) { board.lost = callback; }
                async setRTS() { calls.push('rts'); }
                async disconnect() { calls.push('disconnect'); }
            },
            ESPLoader: class extends ESPLoader {
                constructor({ terminal }) {
                    const { transport, reads } = flashReadFixture((address, size) =>
                        board.installed.slice(address, address + size));
                    super({ terminal, transport, baudrate: 115200 });
                    board.reads = reads;
                }
                async _connectAttempt() { calls.push('bootloader'); }
                async connect() { await this._connectAttempt(); }
                async main() {
                    await this.connect();
                    this.chip = board.rom;
                    this.terminal.write('Board: ');
                    this.terminal.writeLine(board.chip);
                    return board.chip;
                }
                async eraseFlash() { calls.push('erase'); }
                async writeFlash({ fileArray, reportProgress }) {
                    calls.push('write');
                    board.writes.push(fileArray);
                    fileArray.forEach((part, i) => reportProgress(i, part.data.byteLength));
                    board.writeStarted.resolve();
                    await board.writing;
                }
                async after() { calls.push('restart'); }
            },
        };
        const runtime = loadFlashRuntime({
            window, document, $, $$, location, navigator: { serial }, DOMException,
            browserSupport: { flash: true }, dropdownOpen: false, route: 'tool-flash',
            renderConnection() {}, syncFirmwareUpdateNotice() {}, syncModalOpenState() {},
            setInterval: callback => callback, clearInterval() {},
            flashUnsupportedMessage: () => 'unsupported', toast: message => notices.push(message),
            loadScriptOnce: async () => {}, errorType: error => error.name,
            track(name, fields) { events.push({ name, ...fields }); return true; },
            console: { warn(...args) { warnings.push(args); } },
            async fetch(url) {
                const channel = url.match(/firmware-manifest-(\w+)\.json$/)?.[1];
                if (channel) return { ok: true, json: () => structuredClone(catalogs[channel] || catalog(channel)) };
                downloads.push(url);
                const image = board.factory || flashFactoryImage();
                return { ok: true, arrayBuffer: () => url.endsWith('-ota.bin')
                    ? image.slice(0x20000, 0x22000).buffer : image.buffer };
            }
        });
        runtime.flashDelay = async () => {};
        const flash = runtime.flashState;
        flash.dependency = Promise.resolve(api);
        flash.ansiDependency = Promise.resolve({ AnsiUp });
        runtime.flashInit();
        const menu = (kind, channel) => flash.installMenus[kind].buttons.find(
            button => button.dataset.flashChannel === channel);
        const choice = frontend => $$('.flash-frontend-choice').find(
            button => button.dataset.frontend === frontend);
        const connect = async () => {
            assert.equal(await runtime.flashRefresh(), true);
            await runtime.flashDetect();
            await flash.channelVersionsPromise;
        };
        return { runtime, flash, document, window, $, $$, port, api, serial, reader, board, events, calls,
            downloads, warnings, notices, catalogs, menu, choice, connect };
    }

    it('binds the catalog once and enables only matching boards and available channels', async () => {
        const { runtime, flash, $, choice, menu, events, calls } = installer();
        runtime.flashInit();
        const fetch = runtime.fetch;
        runtime.fetch = async url => url.includes('/preview/') ? { ok: false, status: 503 } : fetch(url);
        assert.equal(flash.installMenus.current.toggle.click(), false);
        assert.equal($('.js-flash-connect').disabled, true);
        await runtime.flashRefresh();
        assert.equal($('.js-flash-connect').disabled, false);
        $('.js-flash-connect').click();
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(flash.selectedArtifact.chip_family, 'ESP32-S3');
        assert.equal(flash.selectedUpdateArtifact.build_type, 'ota');
        assert.equal(runtime.flashUsbIdentity().deviceId, '303A:0001');
        assert.equal($('.js-flash-console').hidden, false);
        assert.equal($('.js-flash-stage').hidden, true);
        assert.equal($('.js-flash-connect').getAttribute('aria-busy'), 'false');
        assert.equal(menu('current', 'release').disabled, false);
        assert.equal(menu('current', 'preview').disabled, true);
        assert.equal(menu('change', 'release').disabled, true);
        assert.equal(choice('esphome').disabled, true);
        assert.equal(choice('matter').disabled, false);
        choice('matter').click();
        await settle();
        assert.equal(choice('matter').getAttribute('aria-pressed'), 'true');
        assert.equal(menu('change', 'release').disabled, false);
        assert.equal(flash.requiresErase, true);
        assert.equal(flash.selectedUpdateArtifact, null);
        assert.equal(flash.installMenus.current.toggle.click(), true);
        $('#flash-frontend').value = 'native';
        $('#flash-frontend').dispatchEvent(new Event('change'));
        await settle();
        assert.equal(menu('change', 'release').disabled, true);
        assert.equal(flash.requiresErase, false);
        $('.js-firmware-releases').click();
        assert.equal(events.at(-1).name, 'firmware_releases_open');
        assert.equal(events.filter(e => e.name === 'firmware_catalog').length, 1);
        assert.equal(calls.filter(action => action === 'select').length, 1);
        await runtime.flashInstallCurrent('preview');
        await runtime.flashInstallChange('preview');
        assert.equal(flash.attempt, null);
    });

    it('blames the connection only when the catalog request fails on the network', async () => {
        const network = async () => { throw new TypeError('Failed to fetch'); };
        const answers = {
            network,
            interrupted: async () => ({ ok: true, json: async () => { throw new TypeError('network error'); } }),
            missing: async () => ({ ok: false, status: 404 }),
            server: async () => ({ ok: false, status: 503 }),
            malformed: async () => ({ ok: true, json: async () => JSON.parse('<!doctype html>') }),
            empty: async () => ({ ok: true, json: async () => null }),
            invalid: async () => ({ ok: true, json: async () => ({ frontends: [] }) }),
        };
        const shown = {}, reported = {};
        for (const [name, answer] of Object.entries(answers)) {
            const { runtime, $, flash, notices, events } = installer();
            runtime.fetch = answer;
            assert.equal(await runtime.flashRefresh(), false);
            const [first] = notices.splice(0);
            $('#flash-channel').value = 'preview';
            $('#flash-channel').dispatchEvent(new Event('change'));
            await settle();
            // Startup and channel changes explain the same failure in the same way.
            assert.deepEqual(notices, [first]);
            assert.equal(flash.state, 'error');
            shown[name] = first;
            reported[name] = events[0].error_type;
        }
        assert.equal(shown.interrupted, shown.network);
        const unavailable = ['missing', 'server', 'malformed', 'empty', 'invalid'];
        for (const name of unavailable) {
            assert.equal(shown[name], shown.missing);
            assert.notEqual(shown[name], shown.network);
            assert.doesNotMatch(shown[name], /404|503|connection|network/i);
        }
        assert.deepEqual(reported, { network: 'TypeError', interrupted: 'TypeError', missing: 'Error',
            server: 'Error', malformed: 'SyntaxError', empty: 'FirmwareCatalogFormatError',
            invalid: 'FirmwareCatalogFormatError' });
    });

    it('rejects invalid and empty catalogs and isolates failed channel changes', async () => {
        const { runtime, $, flash, events } = installer();
        const select = $('#flash-channel');
        runtime.fetch = async () => ({ ok: false, status: 503 });
        assert.equal(await runtime.flashRefresh(), false);
        assert.equal(flash.state, 'error');
        assert.equal(await runtime.flashRefresh(), false);
        assert.equal(events.length, 1);
        select.value = 'develop';
        runtime.fetch = async () => ({ ok: true, json: () => ({ frontends: [] }) });
        assert.equal(await runtime.flashRefresh(), false);
        assert.equal(events.at(-1).error_type, 'FirmwareCatalogFormatError');
        select.value = 'preview';
        runtime.fetch = async () => ({ ok: true, json: () => ({ frontends: { native: {} } }) });
        assert.equal(await runtime.flashRefresh(), true);
        assert.equal(flash.state, 'error');
        assert.equal($('.js-flash-connect').disabled, true);
    });

    for (const ok of [true, false]) {
        it('ignores a stale catalog ' + (ok ? 'response' : 'error') + ' after switching channels', async () => {
            const { runtime, $, flash, events } = installer();
            const fetch = runtime.fetch;
            const pending = Promise.withResolvers();
            runtime.fetch = () => pending.promise;
            const first = runtime.flashRefresh();
            runtime.fetch = fetch;
            $('#flash-channel').value = 'preview';
            $('#flash-channel').dispatchEvent(new Event('change'));
            await settle();
            pending.resolve({ ok, json: () => catalog('release') });
            assert.equal(await first, false);
            assert.equal(flash.loadedChannel, 'preview');
            assert.equal(flash.targetVersion, catalog('preview').version);
            assert.equal(flash.state, 'ready');
            assert.equal(events.filter(e => e.name === 'firmware_catalog').length, 1);
        });
    }

    it('disables installation without Web Serial and allows a dependency retry', async () => {
        const { runtime, $, flash, calls, events } = installer();
        runtime.browserSupport.flash = false;
        await runtime.flashRefresh();
        await runtime.flashDetect();
        assert.equal($('.js-flash-connect').disabled, true);
        assert.equal(calls.length, 0);
        runtime.browserSupport.flash = true;
        await runtime.flashRefresh();
        const api = flash.dependency;
        flash.ansiDependency = Promise.resolve({});
        await runtime.flashDetect();
        assert.equal(flash.step, 'error');
        assert.equal(events.find(e => e.name === 'tool_load_error').error_type, 'WebSerialBundleError');
        assert.equal(calls.length, 0);
        flash.dependency = api;
        flash.ansiDependency = Promise.resolve({ AnsiUp });
        $('.js-flash-retry').click();
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(calls.filter(action => action === 'select').length, 1);
    });

    // Fail in the shipped loader, after every attempt to reach the bootloader.
    function silentBootloader({ api, board }) {
        const { main } = api.ESPLoader.prototype;
        board.info = null;
        api.ESPLoader.prototype.main = async function () {
            Object.assign(this.transport, { async connect() {}, readLoop() {} });
            this._connectAttempt = async () => 'error';
            await this.openAndSync('no_reset', 7);
        };
        return () => { api.ESPLoader.prototype.main = main; };
    }

    it('shows the boot mode steps only when the bootloader does not respond', async () => {
        const fixture = installer();
        const { runtime, flash, $, api, board, calls, events, connect } = fixture;
        const steps = $('.js-flash-boot-steps');
        assert.equal(steps.hidden, true);
        const answer = silentBootloader(fixture);
        await connect();
        assert.equal(flash.step, 'error');
        assert.equal(events.at(-1).error_type, 'BootloaderNotRespondingError');
        assert.equal(steps.hidden, false);
        assert.ok($('.js-flash-error-detail').textContent);
        answer();
        $('.js-flash-retry').click();
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(calls.filter(action => action === 'select').length, 1);
        const failure = Object.assign(new Error('Unexpected chip'), { name: 'UnexpectedChipIdError' });
        api.ESPLoader.prototype.main = async () => { throw failure; };
        board.info = null;
        await runtime.flashDetect(true);
        assert.equal(steps.hidden, true);
        assert.equal($('.js-flash-error-detail').textContent, failure.message);
    });

    it('keeps the boot mode steps when the port drops and then asks for the new port', async () => {
        const fixture = installer();
        const { runtime, flash, $, api, port, serial, calls, events, connect } = fixture;
        const answer = silentBootloader(fixture);
        await connect();
        const reported = events.length;
        serial.disconnect({ target: port });
        await settle();
        assert.equal(flash.port, null);
        assert.equal(flash.step, 'error');
        assert.equal($('.js-flash-flow-modal').hidden, false);
        assert.equal($('.js-flash-boot-steps').hidden, false);
        assert.equal(events.length, reported);
        // The port can also drop while a new attempt is running.
        flash.port = port;
        const probe = Promise.withResolvers();
        api.ImprovSerial.prototype.initialize = () => probe.promise;
        const retry = runtime.flashDetect(true);
        await settle();
        assert.equal(flash.state, 'detecting');
        serial.disconnect({ target: port });
        assert.equal(flash.state, 'error');
        assert.equal($('.js-flash-boot-steps').hidden, false);
        assert.equal(events.at(-1).error_type, 'UsbPortLostError');
        probe.reject(new Error('No response'));
        await retry;
        assert.equal(flash.state, 'error');
        answer();
        const renamed = { ...port };
        serial.requestPort = async () => { calls.push('select'); return renamed; };
        $('.js-flash-retry').click();
        await settle();
        assert.equal(flash.port, renamed);
        assert.equal(flash.step, 'review');
        assert.equal(calls.filter(action => action === 'select').length, 2);
    });

    // Drive the shipped loader and transport against a simulated board.
    async function simulated(options) {
        const fixture = installer();
        const { runtime, api, serial, board: { installed } } = fixture;
        // Describe the installed application, so detection can read it from flash.
        new DataView(installed.buffer).setUint32(0x20020, 0xABCD5432, true);
        for (const [offset, text] of [[0x20030, '3.2.2'], [0x20050, 'espectre-native']]) {
            installed.fill(0, offset, offset + 32).set(new TextEncoder().encode(text), offset);
        }
        const board = simulatedBoard({ installed, chipId: flashS3Rom.IMAGE_CHIP_ID, ...options });
        serial.requestPort = async () => board.port;
        api.ESPLoader = class extends ESPLoader {
            async eraseFlash() { board.log.push('erase'); }
            async writeFlash() { board.log.push('write'); }
        };
        // Only a board in its bootloader answers, so silence needs no long wait.
        api.Transport = class extends Transport {
            read(timeout) { return super.read(board.mode === 'boot' ? timeout : Math.min(timeout, 5)); }
        };
        api.ImprovSerial.prototype.initialize = async () => { throw new Error('No response'); };
        assert.equal(await runtime.flashRefresh(), true);
        await runtime.flashDetect();
        const until = async (done) => {
            while (!done()) await new Promise(resolve => setTimeout(resolve, 5));
        };
        const retry = async () => {
            board.log.length = 0;
            const reported = fixture.events.length;
            fixture.$('.js-flash-retry').click();
            await until(() => fixture.events.slice(reported).some(e => e.name === 'firmware_usb_result')
                && !fixture.flash.closePromise);
        };
        const unplug = () => {
            board.port.readable = board.port.writable = null;
            serial.disconnect({ target: board.port });
        };
        return { ...fixture, board, retry, unplug };
    }
    const probeReset = ['open', 'close', 'open', 'DTR0 RTS1', 'DTR0 RTS0', 'close'];
    const automaticBoot = ['open', 'DTR0 RTS1', 'DTR1 RTS0', 'DTR0 RTS0', 'sync'];

    it('resets a board into the bootloader on the first connection', async () => {
        const { flash, board } = await simulated({ autoBoot: true });
        assert.equal(flash.step, 'review');
        assert.equal(flash.detectedChip, 'ESP32-S3');
        assert.deepEqual(board.log, [...probeReset, ...automaticBoot]);
    });

    it('keeps manual boot mode when retrying, then installs and restarts the board', async () => {
        const { flash, $, board, retry, choice, runtime, events } = await simulated();
        assert.equal($('.js-flash-boot-steps').hidden, false);
        board.mode = 'boot';
        // A second click must not restart an attempt that already reached the board.
        board.onSync = () => {
            board.onSync = null;
            $('.js-flash-retry').click();
        };
        await retry();
        assert.deepEqual(board.log, ['open', 'sync']);
        assert.equal(flash.step, 'review');
        assert.equal(flash.detectedChip, 'ESP32-S3');
        assert.equal(flash.detectedFrontend, 'native');
        choice('matter').click();
        await settle();
        const install = runtime.flashInstallChange('release');
        await settle();
        $('.js-flash-erase-confirm').click();
        await install;
        assert.equal(events.find(e => e.name === 'firmware_install_result').result, 'success');
        const writes = board.log.indexOf('write');
        assert.deepEqual(board.log.slice(0, writes + 1), ['open', 'sync', 'erase', 'write']);
        const restart = board.log.indexOf('DTR0 RTS1');
        assert.ok(restart > writes && restart < board.log.indexOf('close'));
        assert.equal(board.mode, 'app');
        await runtime.flashStartOver();
    });

    it('falls back to the normal connection when the board is not in boot mode', async () => {
        const { flash, $, board, retry, events } = await simulated();
        await retry();
        assert.equal(flash.step, 'error');
        assert.equal(events.at(-1).error_type, 'BootloaderNotRespondingError');
        assert.equal($('.js-flash-boot-steps').hidden, false);
        assert.equal(board.port.readable, null);
        board.autoBoot = true;
        await retry();
        assert.equal(flash.step, 'review');
        assert.equal(flash.detectedChip, 'ESP32-S3');
        // The first look sends no reset. Closing it restarts the board as usual.
        const fallback = board.log.length - probeReset.length - automaticBoot.length;
        assert.deepEqual(board.log.slice(0, 2), ['open', 'sync']);
        assert.equal(board.log[fallback - 1], 'close');
        assert.deepEqual(board.log.slice(fallback), [...probeReset, ...automaticBoot]);
    });

    it('keeps the boot mode steps when no usable port is chosen', async () => {
        const { flash, $, serial, board, port, events, retry } = await simulated();
        const steps = () => [flash.step, flash.state, $('.js-flash-flow-modal').hidden, $('.js-flash-boot-steps').hidden];
        const kept = ['error', 'error', false, false];
        serial.disconnect({ target: board.port });
        serial.requestPort = async () => { throw new DOMException('Dismissed', 'NotFoundError'); };
        await retry();
        assert.equal(events.at(-1).result, 'cancelled');
        assert.deepEqual(steps(), kept);

        const busy = { ...port, async open() { throw new DOMException('Busy', 'NetworkError'); } };
        serial.requestPort = async () => busy;
        await retry();
        assert.equal(events.at(-1).error_type, 'UsbPortOpenError');
        assert.deepEqual(steps(), kept);
        // The next attempt offers the ports again and still sends no reset.
        assert.equal(flash.port, null);
        serial.requestPort = async () => board.port;
        board.mode = 'boot';
        await retry();
        assert.equal(flash.step, 'review');
        assert.deepEqual(board.log, ['open', 'sync']);
    });

    it('lets the user leave the boot mode steps', async () => {
        const { flash, $, serial, board, retry } = await simulated();
        serial.disconnect({ target: board.port });
        serial.requestPort = async () => { throw new DOMException('Dismissed', 'NotFoundError'); };
        await retry();
        $('.js-flash-flow-close').click();
        await settle();
        assert.equal(flash.step, 'select');
        assert.equal(flash.state, 'ready');
        assert.equal($('.js-flash-flow-modal').hidden, true);
    });

    for (const frontend of ['native', 'matter']) {
        it('asks for RESET when ' + frontend + ' stays in the bootloader after installation', async () => {
            const { flash, $, serial, api, board, port, runtime, retry } = await simulated({ latched: true });
            const note = $('.js-flash-install-note');
            board.mode = 'boot';
            await retry();
            assert.equal(note.hidden, true);
            await runtime.flashPostInstall(frontend);
            assert.equal(flash.step, 'review');
            assert.equal(flash.state, 'complete');
            assert.equal(note.hidden, false);
            assert.match(note.textContent, /RESET/);
            const request = note.textContent;

            // RESET drops a native USB port. The note stays, and the device can be connected again.
            serial.disconnect({ target: board.port });
            assert.equal(flash.step, 'select');
            assert.equal(note.hidden, false);
            assert.notEqual(note.textContent, request);
            serial.requestPort = async () => port;
            api.ImprovSerial.prototype.initialize = async function () {
                this.state = ImprovSerialCurrentState.READY;
                this.info = { chipFamily: 'ESP32-S3', firmware: 'ESPectre Native', version: '3.2.3' };
            };
            await runtime.flashDetect();
            assert.equal(flash.step, 'review');
            assert.equal(note.hidden, true);
            await runtime.flashConfigureWifi(true);
            assert.equal(flash.state, 'provisioning');
        });
    }

    it('tells a board left in the bootloader apart, whichever connection reached it', async () => {
        const notes = {};
        let request;
        for (const latched of [false, true]) {
            const { flash, $, board, runtime, retry } = await simulated();
            // The first look fails, and the automatic reset then reaches the board.
            board.autoBoot = true;
            await retry();
            assert.equal(flash.step, 'review');
            assert.ok(board.log.includes('DTR1 RTS0'));
            board.latched = latched;
            await runtime.flashPostInstall('native');
            assert.equal(board.mode, latched ? 'boot' : 'app');
            assert.equal(board.port.readable, null);
            notes[latched] = $('.js-flash-install-note').textContent;
            request = vm.runInContext('FLASH_RESET_NOTE', runtime);
        }
        assert.ok(notes.true.startsWith(request));
        assert.ok(!notes.false.includes(request));
    });

    it('reads the Matter codes from the log after an automatic connection from the boot steps', async () => {
        const { flash, $, board, runtime, retry } = await simulated();
        board.autoBoot = true;
        await retry();
        runtime.flashReadSerial = async (_timeout, match) =>
            match('MATTER_QR=MT:SERIAL\nMATTER_MANUAL_CODE=12345678901\n');
        await runtime.flashPostInstall('matter');
        assert.equal(flash.step, 'onboarding');
        assert.equal($('.js-matter-manual').textContent, '12345678901');
        assert.equal($('.js-flash-install-note').hidden, true);
    });

    it('keeps the installation reason until the same kind of board answers', async () => {
        const { flash, $, unplug, runtime, retry } = await simulated({ autoBoot: true });
        const note = $('.js-flash-install-note');
        await retry();
        await runtime.flashPostInstall('native');
        const reason = note.textContent;
        unplug();
        await runtime.flashDetect();
        assert.equal(flash.step, 'review');
        assert.equal(note.hidden, false);
        assert.equal(note.textContent, reason);
        // The line describes the installed board, not a different one.
        unplug();
        flash.installChip = 'ESP32-C3';
        await runtime.flashDetect();
        assert.equal(flash.step, 'review');
        assert.equal(note.hidden, true);
    });

    it('closes the port when the user leaves a retry that is still running', async () => {
        for (const stage of ['opening', 'syncing']) {
            const { flash, $, board, runtime } = await simulated();
            const opening = Promise.withResolvers();
            const reached = Promise.withResolvers();
            if (stage === 'opening') {
                board.opening = opening.promise;
                const { open } = board.port;
                board.port.open = function () { reached.resolve(); return open.call(this); };
            } else board.onSync = () => { board.onSync = null; reached.resolve(); };
            $('.js-flash-retry').click();
            await reached.promise;
            $('.js-flash-flow-close').click();
            // The port opens only after the user has left.
            await new Promise(resolve => setTimeout(resolve, 20));
            opening.resolve();
            while (flash.closePromise) await flash.closePromise;
            // The abandoned attempt must not touch the port again.
            board.opening = null;
            await new Promise(resolve => setTimeout(resolve, 60));
            assert.equal(flash.state, 'ready', stage);
            assert.equal(board.port.readable, null, stage);
            board.mode = 'boot';
            $('.js-flash-boot-steps').hidden = false;
            await runtime.flashDetect(true, true);
            assert.equal(flash.step, 'review', stage);
        }
    });

    it('accepts Try again while the previous attempt is still closing the port', async () => {
        const { flash, $, serial, board, events } = await simulated();
        serial.disconnect({ target: board.port });
        const closing = Promise.withResolvers();
        const { close } = board.port;
        board.port.close = async function () { await closing.promise; return close.call(this); };
        const failures = () => events.filter(e => e.name === 'firmware_usb_result' && e.result === 'failure');
        const reported = failures().length;
        // The first look and the fallback also close the port, so wait for the error.
        const release = setInterval(() => { if (flash.state !== 'error') closing.resolve(); }, 1);
        $('.js-flash-retry').click();
        while (failures().length === reported) await new Promise(resolve => setTimeout(resolve, 1));
        clearInterval(release);
        board.mode = 'boot';
        $('.js-flash-retry').click();
        while (flash.step !== 'review' && failures().length === reported + 1) {
            await new Promise(resolve => setTimeout(resolve, 5));
        }
        assert.equal(flash.step, 'review');
        assert.equal(failures().at(-1).error_type, 'BootloaderNotRespondingError');
    });

    // Reach the wait for the new firmware, which lasts until `answer` settles.
    async function waitingForFirmware(frontend = 'native') {
        const fixture = installer();
        const { runtime, flash, api, calls, choice, $, connect } = fixture;
        await connect();
        const answer = Promise.withResolvers();
        const { initialize } = api.ImprovSerial.prototype;
        const started = Promise.withResolvers();
        api.ImprovSerial.prototype.initialize = function () { started.resolve(); return answer.promise; };
        if (frontend === 'matter') choice('matter').click();
        await settle();
        const install = frontend === 'matter'
            ? runtime.flashInstallChange('release') : runtime.flashInstallCurrent('release');
        await settle();
        if (frontend === 'matter') $('.js-flash-erase-confirm').click();
        await started.promise;
        api.ImprovSerial.prototype.initialize = initialize;
        assert.equal(flash.attempt, null);
        calls.length = 0;
        return { ...fixture, answer, install };
    }

    for (const frontend of ['native', 'matter']) {
        it('expects RESET while waiting for ' + frontend + ' to start', async () => {
            const fixture = await waitingForFirmware(frontend);
            const { flash, $, serial, port, calls, events, runtime, answer, install } = fixture;
            const note = $('.js-flash-install-note');
            serial.disconnect({ target: port });
            assert.equal(flash.step, 'select');
            assert.equal(flash.state, 'ready');
            assert.equal(note.hidden, false);
            const shown = note.textContent;
            // Connect the restarted board before the first check has ended.
            const restarted = { ...port, readable: null };
            serial.requestPort = async () => restarted;
            await runtime.flashDetect();
            assert.equal(flash.step, 'review');
            assert.equal(note.hidden, true);
            assert.notEqual(shown, '');
            const session = flash.improv;
            calls.length = 0;
            answer.reject(new Error('No response'));
            await install;
            assert.equal(flash.improv, session);
            assert.deepEqual(calls, []);
            assert.equal(flash.step, 'review');
            assert.equal(note.hidden, true);
            const results = events.filter(e => e.name === 'firmware_install_result');
            assert.deepEqual(results.map(e => e.result), ['success']);
        });
    }

    it('does not let the wait for new firmware interrupt a second installation', async () => {
        const { flash, board, calls, events, runtime, answer, install } = await waitingForFirmware();
        const writing = Promise.withResolvers();
        board.writing = writing.promise;
        board.writeStarted = Promise.withResolvers();
        const second = runtime.flashInstallCurrent('release');
        await board.writeStarted.promise;
        const { loader, attempt } = flash;
        calls.length = 0;
        answer.reject(new Error('No response'));
        await install;
        await settle();
        assert.deepEqual(calls, []);
        assert.equal(flash.loader, loader);
        assert.equal(flash.attempt, attempt);
        assert.equal(flash.state, 'write');
        writing.resolve();
        await second;
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result').map(e => e.result),
            ['success', 'success']);
    });

    it('keeps the console open while the new firmware has not answered', async () => {
        const { flash, calls, $, runtime, answer, install } = await waitingForFirmware();
        const reading = Promise.withResolvers();
        const getReader = () => ({
            read: () => reading.promise, async cancel() {}, releaseLock() {},
        });
        const { open: openPort } = flash.port;
        flash.port.open = async function () { await openPort.call(this); this.readable = { getReader }; };
        $('.js-flash-console').open = true;
        const streaming = runtime.flashToggleConsole(true);
        await settle();
        assert.equal(flash.mode, 'console');
        calls.length = 0;
        answer.reject(new Error('No response'));
        await install;
        assert.equal(flash.mode, 'console');
        assert.deepEqual(calls, []);
        reading.resolve({ done: true });
        await streaming;
    });

    for (const order of ['before', 'after']) {
        it('reports a finished installation when the port drops during the restart, ' + order + ' the browser event', async () => {
            const { runtime, flash, $, api, serial, port, events, connect } = installer();
            await connect();
            const drop = () => serial.disconnect({ target: port });
            api.ESPLoader.prototype.after = async () => {
                if (order === 'after') drop();
                else runtime.flashDelay = async () => { drop(); };
                throw new DOMException('The device has been lost.', 'NetworkError');
            };
            await runtime.flashInstallCurrent('release');
            assert.equal(events.find(e => e.name === 'firmware_install_result').result, 'success');
            assert.equal(flash.attempt, null);
            assert.equal(flash.step, 'select');
            assert.equal(flash.state, 'ready');
            assert.equal($('.js-flash-install-note').hidden, false);
        });
    }

    it('keeps a finished installation when the new firmware cannot be reached', async () => {
        const { runtime, flash, $, port, events, connect } = installer();
        await connect();
        port.open = async () => { throw new DOMException('The device has been lost.', 'NetworkError'); };
        await runtime.flashPostInstall('native');
        assert.equal(flash.step, 'review');
        assert.equal(flash.state, 'complete');
        assert.equal($('.js-flash-install-note').hidden, false);
        assert.equal(events.at(-1).result, 'unavailable');
    });

    it('looks for the bootloader again when an update fails after Wi-Fi setup', async () => {
        const fixture = installer();
        const { flash, $, events, connect, runtime } = fixture;
        await connect();
        await runtime.flashConfigureWifi(true);
        $('.js-flash-flow-close').click();
        await settle();
        const answer = silentBootloader(fixture);
        await runtime.flashInstallCurrent('release');
        const result = events.find(e => e.name === 'firmware_install_result');
        assert.equal(result.error_type, 'BootloaderNotRespondingError');
        assert.equal($('.js-flash-boot-steps').hidden, false);
        answer();
        events.length = 0;
        $('.js-flash-retry').click();
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(events.find(e => e.name === 'firmware_usb_result').flow, 'flash');
    });

    it('keeps the boot mode steps when the port drops while a failed installation closes', async () => {
        const fixture = installer();
        const { flash, $, api, port, serial, connect, runtime } = fixture;
        await connect();
        silentBootloader(fixture);
        const closing = Promise.withResolvers();
        const failed = Promise.withResolvers();
        api.Transport.prototype.disconnect = () => { failed.resolve(); return closing.promise; };
        const install = runtime.flashInstallCurrent('release');
        await failed.promise;
        assert.equal(flash.step, 'error');
        serial.disconnect({ target: port });
        assert.equal(flash.step, 'error');
        assert.equal($('.js-flash-boot-steps').hidden, false);
        closing.resolve();
        await install;
        assert.equal($('.js-flash-boot-steps').hidden, false);
    });

    it('shows the Matter manual code when the QR code cannot be drawn', async () => {
        const { runtime, flash, $, window, board, events, connect } = installer();
        board.info.firmware = 'ESPectre Matter';
        board.codes = { qr: 'MT:SERIAL', manual: '12345678901' };
        await connect();
        window.QRCode = class { static CorrectLevel = {}; constructor() { throw new Error('Too long'); } };
        await runtime.flashPostInstall('matter');
        assert.equal(flash.step, 'onboarding');
        assert.equal($('.js-matter-result').hidden, false);
        assert.equal($('.js-matter-manual').textContent, '12345678901');
        assert.equal($('.js-flash-install-note').hidden, true);
        assert.equal(events.at(-1).result, 'failure');
    });

    it('keeps the reason on the page when an installed device does not answer', async () => {
        const { runtime, flash, $, board, connect } = installer();
        const { info } = board;
        const note = $('.js-flash-install-note');
        await connect();
        board.info = null;
        await runtime.flashPostInstall('native');
        assert.equal(flash.state, 'complete');
        assert.equal(note.hidden, false);
        const native = note.textContent;
        await runtime.flashPostInstall('matter');
        assert.equal(flash.step, 'review');
        assert.equal(note.hidden, false);
        assert.notEqual(note.textContent, native);
        // Setup can continue without a new installation once the device answers.
        board.info = info;
        await runtime.flashConfigureWifi(true);
        assert.equal(flash.step, 'onboarding');
        assert.equal(note.hidden, true);
    });

    it('closes other USB errors when the port drops', async () => {
        const { flash, $, port, serial, api, board, connect } = installer();
        board.info = null;
        api.ESPLoader.prototype.main = async () => { throw new Error('Unreadable board'); };
        await connect();
        assert.equal(flash.step, 'error');
        serial.disconnect({ target: port });
        assert.equal(flash.step, 'select');
        assert.equal($('.js-flash-flow-modal').hidden, true);
    });

    it('shows the boot mode steps when installation cannot reach the bootloader', async () => {
        const fixture = installer();
        const { flash, $, port, serial, board, events, connect, choice, runtime } = fixture;
        await connect();
        choice('matter').click();
        await settle();
        const { info } = board;
        const answer = silentBootloader(fixture);
        const install = runtime.flashInstallChange('release');
        await settle();
        $('.js-flash-erase-confirm').click();
        await install;
        const result = events.find(e => e.name === 'firmware_install_result');
        assert.equal(result.error_type, 'BootloaderNotRespondingError');
        assert.equal(board.writes.length, 0);
        assert.equal($('.js-flash-boot-steps').hidden, false);
        serial.disconnect({ target: port });
        assert.equal(flash.step, 'error');
        assert.equal($('.js-flash-boot-steps').hidden, false);
        answer();
        board.info = info;
        $('.js-flash-retry').click();
        await settle();
        assert.equal(flash.step, 'review');
    });

    it('identifies firmware from split startup logs and closes the reader before another probe', async () => {
        const { runtime, flash, board, calls, port, connect } = installer();
        board.info = null;
        board.chunks = ['ESP-ROM:esp32s3\nProject name: espectre-', 'native\nApp version: 3.2.3\n'];
        await connect();
        assert.equal(flash.sameFirmware, true);
        assert.equal(flash.detectedFrontend, 'native');
        assert.equal(flash.currentInfo.version, '3.2.3');
        assert.deepEqual(calls.slice(-3), ['cancel', 'release', 'close']);
        assert.equal(port.readable, null);
        assert.equal(await runtime.flashProbeFirmware(), null);
        assert.equal(port.readable, null);
        await runtime.flashStartOver();
        assert.equal(flash.port, null);
        await assert.rejects(runtime.flashOpenPort('console'), { name: 'UsbPortLostError' });
        await assert.rejects(runtime.flashEnterLoader({}), { name: 'UsbPortLostError' });
    });

    const readError = name => Object.assign(new Error('test'), { name });
    const recoverableReads = ['BufferOverrunError', 'FramingError', 'BreakError', 'ParityError'];

    it('resumes startup logs after lost bytes without joining the lines around the gap', async () => {
        for (const name of recoverableReads) {
            const { flash, board, connect } = installer();
            board.info = null;
            // Joined fragments, or a line cut by the gap, would give a wrong version.
            board.chunks = ['ESP-ROM:esp32s3\nProject name: espectre-native\nApp version: 9.', readError(name),
                '9.9\nApp ver', 'sion: 3.2.3\n'];
            await connect();
            assert.equal(flash.step, 'review', name);
            assert.equal(flash.currentInfo.version, '3.2.3', name);
            assert.equal(flash.detectedChip, 'ESP32-S3');
        }
    });

    it('continues to the bootloader when startup logs never recover', async () => {
        const { runtime, flash, board, reader, calls, events, connect } = installer();
        board.info = null;
        let now = 0, reads = 0;
        runtime.Date = class extends Date { static now() { return now; } };
        // Only the short waits pass on their own. The read deadline follows this clock.
        runtime.flashDelay = ms => {
            if (ms > 1000) return new Promise(() => {});
            now += ms;
            return Promise.resolve();
        };
        reader.read = async () => { reads += 1; throw readError('BufferOverrunError'); };
        await connect();
        assert.ok(reads > 1);
        assert.ok(now < 20000);
        assert.ok(calls.includes('bootloader'));
        assert.equal(flash.step, 'review');
        assert.equal(flash.detectedChip, 'ESP32-S3');
        assert.equal(events.at(-1).result, 'identified');
    });

    it('stops at a read error that the browser cannot recover from', async () => {
        const { flash, board, calls, events, connect } = installer();
        board.info = null;
        board.chunks = [readError('UnknownError')];
        await connect();
        assert.equal(flash.step, 'error');
        assert.equal(events.at(-1).error_type, 'UnknownError');
        assert.equal(calls.includes('bootloader'), false);
    });

    it('keeps the console open after lost bytes', async () => {
        const { runtime, flash, $, board, port } = installer();
        runtime.flashActivateUsb(port);
        board.chunks = ['before\n', readError('BufferOverrunError'), 'after\n'];
        await runtime.flashToggleConsole(true);
        assert.match($('.js-flash-console-output').textContent, /^before\n[^]*lost[^]*after\n$/);
        assert.equal(flash.reader, null);
        assert.equal(port.readable, null);
    });

    it('tells a port that did not open from a disconnected board', async () => {
        for (const [connected, name] of [[undefined, 'UsbPortOpenError'], [true, 'UsbPortOpenError'], [false, 'UsbPortLostError']]) {
            const { flash, $, port, events, connect } = installer();
            port.connected = connected;
            port.open = async () => { throw new DOMException('Failed to open serial port.', 'NetworkError'); };
            await connect();
            assert.equal(flash.step, 'error');
            assert.equal(events.at(-1).error_type, name);
            assert.equal(/other programs/.test($('.js-flash-error-detail').textContent), name === 'UsbPortOpenError');
            // The board was never reached, so boot mode would not help.
            assert.equal($('.js-flash-boot-steps').hidden, true);
        }
    });

    // Some chips drop their USB port when the installer restarts them. The browser
    // can report it before it rejects the pending request, soon after, or much later.
    const dropOrders = ['before', 'after', 'long after'];
    const deviceLost = () => new DOMException('The device has been lost.', 'NetworkError');
    async function drop({ serial, port }, order) {
        const disconnect = () => { port.readable = null; serial.disconnect({ target: port }); };
        if (order === 'before') disconnect();
        else setTimeout(disconnect, order === 'after' ? 1 : 60);
        throw deviceLost();
    }
    function restarting(order) {
        const fixture = installer();
        fixture.board.info = null;
        fixture.reader.read = () => drop(fixture, order);
        fixture.runtime.flashDelay = ms => new Promise(resolve => setTimeout(resolve, ms > 1000 ? 1000 : ms && 10));
        return fixture;
    }
    const usbErrors = events => events.filter(e => e.name === 'firmware_usb_result').map(e => e.error_type);

    for (const order of dropOrders) {
        it('asks for the port again when it drops in a restart, reported ' + order + ' the read fails', async () => {
            const { runtime, flash, $, port, serial, calls, events, connect } = restarting(order);
            await connect();
            if (order === 'long after') await new Promise(resolve => setTimeout(resolve, 80));
            await settle();
            assert.equal(flash.step, 'error');
            assert.equal(flash.port, null);
            assert.equal(flash.boardRestart, null);
            assert.equal($('.js-flash-boot-steps').hidden, false);
            assert.match($('.js-flash-error-detail').textContent, /restarted the board/);
            assert.deepEqual(usbErrors(events), ['UsbResetLostError']);
            // Another board of the same model must not be adopted without asking.
            serial.connect?.({ target: { ...port } });
            assert.equal(flash.port, null);
            // Try again asks for the port, and looks for the bootloader first.
            runtime.flashDelay = async () => {};
            calls.length = 0;
            $('.js-flash-retry').click();
            await settle();
            assert.equal(flash.step, 'review');
            assert.equal(calls.includes('select'), true);
            assert.equal(calls.includes('reset'), false);
        });

        it('shows the boot mode steps when the port drops before installation, reported ' + order + ' the failure', async () => {
            const fixture = installer();
            const { runtime, flash, $, api, board, calls, events, connect } = fixture;
            await connect();
            assert.equal(flash.step, 'review');
            runtime.flashDelay = ms => new Promise(resolve => setTimeout(resolve, ms && 10));
            const { _connectAttempt } = api.ESPLoader.prototype;
            api.ESPLoader.prototype._connectAttempt = () => drop(fixture, order);
            await runtime.flashInstallCurrent('release');
            if (order === 'long after') await new Promise(resolve => setTimeout(resolve, 80));
            await settle();
            assert.equal(flash.step, 'error');
            assert.equal(flash.attempt, null);
            assert.equal(board.writes.length, 0);
            assert.equal($('.js-flash-boot-steps').hidden, false);
            assert.deepEqual(events.filter(e => e.name === 'firmware_install_result')
                .map(e => [e.result, e.error_type]), [['failure', 'UsbResetLostError']]);
            api.ESPLoader.prototype._connectAttempt = _connectAttempt;
            runtime.flashDelay = async () => {};
            calls.length = 0;
            $('.js-flash-retry').click();
            await settle();
            assert.equal(flash.step, 'review');
            assert.equal(calls.includes('reset'), false);
        });
    }

    it('does not identify a board that disconnects while its startup logs close', async () => {
        const { flash, board, port, serial, reader, events, connect } = installer();
        board.info = null;
        board.chunks = ['ESP-ROM:esp32s3\nProject name: espectre-native\nApp version: 3.2.3\n'];
        reader.cancel = async () => { serial.disconnect({ target: port }); };
        await connect();
        assert.equal(flash.step, 'error');
        assert.equal(flash.port, null);
        assert.equal(flash.boardRestart, null);
        assert.deepEqual(usbErrors(events), ['UsbResetLostError']);
    });

    it('stops when the port drops between the two reset signals', async () => {
        const { flash, board, port, serial, events, warnings, connect } = installer();
        board.info = null;
        port.setSignals = async ({ requestToSend }) => {
            if (requestToSend) serial.disconnect({ target: port });
            else throw new DOMException('The port is closed.', 'InvalidStateError');
        };
        await connect();
        assert.equal(flash.step, 'error');
        assert.equal(flash.boardRestart, null);
        assert.deepEqual(usbErrors(events), ['UsbResetLostError']);
        assert.equal(warnings.some(([, error]) => error instanceof TypeError), false);
    });

    it('reports a disconnection long after the restart as an unplugged board', async () => {
        const fixture = restarting('before');
        const { runtime, flash, reader, events, connect } = fixture;
        let now = 0;
        runtime.Date = class extends Date { static now() { return now; } };
        reader.read = async () => { now += 8000; return drop(fixture, 'before'); };
        await connect();
        assert.equal(flash.step, 'select');
        assert.equal(flash.port, null);
        assert.deepEqual(usbErrors(events), ['UsbPortLostError']);
    });

    it('names a port that does not open after installation, and keeps the installation', async () => {
        const { runtime, flash, $, port, events, connect } = installer();
        await connect();
        const failing = async () => { throw new DOMException('Failed to open serial port.', 'NetworkError'); };
        const { track } = runtime;
        runtime.track = (name, fields) => {
            if (name === 'firmware_install_result') port.open = failing;
            return track(name, fields);
        };
        await runtime.flashInstallCurrent('release');
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result').map(e => e.result), ['success']);
        assert.equal(events.findLast(e => e.name === 'wifi_provision_result').error_type, 'UsbPortOpenError');
        assert.match($('.js-flash-install-note').textContent, /^Firmware installed\..*could not be opened/);
    });

    it('waits for the end of a Matter code that arrives in parts', async () => {
        const { runtime, flash, board, port } = installer();
        runtime.flashActivateUsb(port);
        board.info = null;
        board.chunks = ['MATTER_QR=MT:EXAMPLE\nMATTER_MANUAL_CODE=123', '45678901', '\u001b[0m\n'];
        const codes = await runtime.flashReadMatterInput(20000);
        assert.equal(codes.manual, '12345678901');
        assert.equal(flash.boardRestart, null);
        for (const cut of ['123\ufffd45678901\n', '123\r45678901\n']) {
            assert.equal(runtime.flashMatterCodes('MATTER_QR=MT:EXAMPLE\nMATTER_MANUAL_CODE=' + cut), null);
        }
    });

    it('keeps reading a new board when the open of a lost one fails late', async () => {
        const { runtime, flash, port, serial, reader } = installer();
        const opening = Promise.withResolvers();
        port.open = () => opening.promise;
        runtime.flashActivateUsb(port);
        const lost = runtime.flashOpenPort('probe').catch(() => {});
        await settle();
        const cleanup = runtime.flashCleanup();
        serial.disconnect({ target: port });
        let cancelled = false;
        flash.reader = { ...reader, cancel: async () => { cancelled = true; } };
        const next = flash.reader;
        opening.reject(deviceLost());
        await Promise.all([lost, cleanup]);
        assert.equal(cancelled, false);
        assert.equal(flash.reader, next);
    });

    it('does not reset a newly chosen board when the final restart of the lost one ends late', async () => {
        const { runtime, flash, api, board, port, serial, events, calls, connect } = installer();
        await connect();
        const restarting = Promise.withResolvers(), restarted = Promise.withResolvers();
        api.ESPLoader.prototype.after = async function () {
            if (flash.attempt?.stage !== 'reset') { calls.push('restart'); return; }
            restarting.resolve();
            await restarted.promise;
        };
        const installation = runtime.flashInstallCurrent('release');
        await restarting.promise;
        serial.disconnect({ target: port });
        const next = { ...port, readable: null };
        serial.requestPort = async () => next;
        board.info = null;
        await runtime.flashDetect();
        const { loader } = flash;
        assert.ok(loader);
        calls.length = 0;
        restarted.resolve();
        await installation;
        assert.equal(flash.loader, loader);
        assert.equal(calls.includes('disconnect'), false);
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result').map(e => e.result), ['success']);
    });

    it('does not change a new installation when an earlier session finishes closing', async () => {
        const { runtime, flash, connect } = installer();
        await connect();
        const closing = Promise.withResolvers();
        flash.improv.close = () => closing.promise;
        const restart = runtime.flashStartOver();
        flash.operation += 1;
        runtime.flashSetState('write');
        closing.resolve();
        await restart;
        assert.equal(flash.state, 'write');
    });

    it('keeps Matter codes unavailable while firmware is written', async () => {
        const { runtime, flash, $, connect } = installer();
        await connect();
        const request = Promise.withResolvers();
        runtime.flashReadMatterInput = () => request.promise;
        const reading = runtime.flashShowMatterCodes();
        flash.operation += 1;
        flash.attempt = { stage: 'write' };
        runtime.flashSetState('write');
        request.reject(new Error('late'));
        await reading;
        assert.equal($('.js-flash-show-matter').disabled, true);
        const { operation } = flash;
        await runtime.flashShowMatterCodes();
        assert.equal(flash.operation, operation);
        assert.equal(flash.state, 'write');
    });

    it('ends the Improv session of a board that disconnects', async () => {
        const { flash, port, serial, calls, connect } = installer();
        await connect();
        assert.ok(flash.improv);
        calls.length = 0;
        serial.disconnect({ target: port });
        assert.deepEqual(calls, ['close-improv']);
        assert.equal(flash.improv, null);
    });

    it('reports a failed write once when the user tries again before it settles', async () => {
        const { runtime, flash, $, board, port, events, connect } = installer();
        await connect();
        const writing = Promise.withResolvers();
        board.writing = writing.promise;
        const installation = runtime.flashInstallCurrent('release');
        await board.writeStarted.promise;
        board.lost(readError('UnknownError'));
        port.open = async () => { throw new DOMException('Failed to open serial port.', 'NetworkError'); };
        $('.js-flash-retry').click();
        await settle();
        writing.reject(new Error('late'));
        await installation;
        assert.equal(flash.step, 'error');
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result')
            .map(e => [e.stage, e.error_type]), [['write', 'UnknownError']]);
    });

    it('does not report a lost port when only a reset signal fails', async () => {
        const { flash, $, board, port, events, connect } = installer();
        board.info = null;
        port.connected = true;
        port.setSignals = async () => { throw new DOMException('Failed to set control signals.', 'NetworkError'); };
        await connect();
        assert.equal(flash.port, port);
        assert.equal($('.js-flash-boot-steps').hidden, true);
        assert.deepEqual(usbErrors(events), ['NetworkError']);
    });

    it('keeps a newly chosen board when the lost one closes late', async () => {
        const { flash, $, board, port, serial, reader, calls, connect } = installer();
        const { info } = board;
        board.info = null;
        board.chunks = ['ESP-ROM:esp32s3\nProject name: espectre-native\nApp version: 3.2.3\n'];
        const cancelling = Promise.withResolvers(), cancelled = Promise.withResolvers();
        reader.cancel = () => { cancelling.resolve(); return cancelled.promise; };
        const lost = connect();
        await cancelling.promise;
        serial.disconnect({ target: port });
        const next = { ...port, readable: null };
        serial.requestPort = async () => next;
        board.info = info;
        $('.js-flash-retry').click();
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(flash.port, next);
        const { loader, transport } = flash;
        assert.ok(loader);
        calls.length = 0;
        cancelled.resolve();
        await lost;
        await settle();
        assert.equal(flash.loader, loader);
        assert.equal(flash.transport, transport);
        assert.equal(calls.some(action => ['rts', 'restart', 'disconnect'].includes(action)), false);
    });

    it('keeps a newly chosen console open when the lost one ends late', async () => {
        const { runtime, flash, port, serial, reader } = installer();
        const reads = [];
        reader.read = () => { const read = Promise.withResolvers(); reads.push(read); return read.promise; };
        runtime.flashActivateUsb(port);
        const first = runtime.flashToggleConsole(true);
        await settle();
        serial.disconnect({ target: port });
        const next = { ...port, readable: null };
        runtime.flashActivateUsb(next);
        const second = runtime.flashToggleConsole(true);
        await settle();
        reads[0].reject(deviceLost());
        await first;
        assert.equal(flash.mode, 'console');
        assert.equal(flash.consoleOpen, true);
        assert.ok(next.readable);
        reads[1].resolve({ done: true });
        await second;
        assert.equal(next.readable, null);
    });

    it('does not blame a restart when the port drops while the bootloader connection opens', async () => {
        const { flash, $, api, board, port, serial, events, connect } = installer();
        board.info = null;
        api.ESPLoader.prototype.connect = async () => { serial.disconnect({ target: port }); throw deviceLost(); };
        await connect();
        assert.equal(flash.port, null);
        assert.equal($('.js-flash-boot-steps').hidden, true);
        assert.deepEqual(usbErrors(events), ['UsbPortLostError']);
    });

    it('does not write after the board disconnects during the erase', async () => {
        const { runtime, flash, $, api, board, port, serial, events, connect } = installer();
        await connect();
        $('.js-flash-force-erase').checked = true;
        runtime.flashConfirmEraseDialog = async () => true;
        api.ESPLoader.prototype.eraseFlash = async () => { serial.disconnect({ target: port }); };
        await runtime.flashInstallCurrent('release');
        assert.equal(board.writes.length, 0);
        assert.equal(flash.step, 'error');
        assert.equal(flash.state, 'error');
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result')
            .map(e => [e.stage, e.error_type]), [['erase', 'UsbPortLostError']]);
    });

    it('names a lost port when the write fails before the browser reports it', async () => {
        const fixture = installer();
        const { runtime, flash, api, serial, port, events, connect } = fixture;
        await connect();
        api.ESPLoader.prototype.writeFlash = async () => { throw deviceLost(); };
        await runtime.flashInstallCurrent('release');
        assert.equal(flash.step, 'error');
        serial.disconnect({ target: port });
        assert.equal(flash.step, 'error');
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result')
            .map(e => [e.stage, e.error_type]), [['write', 'UsbPortLostError']]);
    });

    it('completes the installation when the port closes before the final restart', async () => {
        const { runtime, flash, api, serial, port, events, connect } = installer();
        await connect();
        runtime.flashDelay = ms => new Promise(resolve => setTimeout(resolve, ms && 10));
        api.ESPLoader.prototype.after = async () => {
            if (flash.attempt?.stage !== 'reset') return;
            setTimeout(() => serial.disconnect({ target: port }), 1);
            throw new DOMException('The port is closed.', 'InvalidStateError');
        };
        await runtime.flashInstallCurrent('release');
        assert.deepEqual(events.filter(e => e.name === 'firmware_install_result').map(e => e.result), ['success']);
        assert.match(flash.installNote, /^Firmware installed\./);
    });

    it('keeps the Matter controls busy for a request that replaces another', async () => {
        const { runtime, $ } = installer();
        const requests = [];
        runtime.flashReadMatterInput = () => {
            const request = Promise.withResolvers();
            requests.push(request);
            return request.promise;
        };
        const first = runtime.flashShowMatterCodes(), second = runtime.flashShowMatterCodes();
        requests[0].reject(new Error('late'));
        await first;
        assert.equal($('.js-matter-loading').hidden, false);
        requests[1].reject(new Error('failed'));
        await second;
        assert.equal($('.js-matter-loading').hidden, true);
    });

    it('shows the boot mode steps when the port drops on the way to the bootloader', async () => {
        const { flash, $, api, board, serial, port, events, connect } = installer();
        board.info = null;
        api.ESPLoader.prototype._connectAttempt = async () => {
            serial.disconnect({ target: port });
            throw new DOMException('The device has been lost.', 'NetworkError');
        };
        await connect();
        assert.equal(flash.step, 'error');
        assert.equal($('.js-flash-boot-steps').hidden, false);
        assert.deepEqual(events.filter(e => e.name === 'firmware_usb_result').map(e => e.error_type), ['UsbResetLostError']);
        // Unplugging the cable later is an ordinary disconnection.
        assert.equal(flash.boardRestart, null);
    });

    it('rejects boards with no firmware for their detected chip and resets on a new session', async () => {
        const { flash, $, board, calls, events, connect } = installer();
        board.chip = 'ESP32-P4';
        board.info.chipFamily = board.chip;
        await connect();
        assert.equal(flash.step, 'error');
        assert.equal(events.at(-1).result, 'unsupported');
        assert.equal(events.at(-1).error_type, 'UnsupportedChipError');
        assert.ok(calls.includes('restart'));
        assert.equal(board.writes.length, 0);
        $('.js-flash-new-session').click();
        await settle();
        assert.equal(flash.step, 'select');
        assert.equal(flash.port, null);
        assert.equal($('.js-flash-console').hidden, true);
    });

    it('ignores a late USB selection after leaving the installer', async () => {
        const { runtime, serial, flash, $, port, calls, events } = installer();
        const chooser = Promise.withResolvers();
        serial.requestPort = () => chooser.promise;
        const detecting = runtime.flashDetect();
        await settle();
        assert.equal($('.js-flash-connect').getAttribute('aria-busy'), 'true');
        assert.equal(runtime.window.flashRouteLeave(), true);
        chooser.resolve(port);
        await detecting;
        assert.equal(flash.port, null);
        assert.equal(calls.length, 0);
        assert.equal(events.at(-1).result, 'cancelled');
    });

    it('updates via the selected channel, preserving settings and guarding navigation during writing', async () => {
        const { runtime, flash, $, board, calls, downloads, window, events, connect } = installer();
        await connect();
        board.info = { ...board.info, version: catalog('preview').version };
        board.state = ImprovSerialCurrentState.PROVISIONED;
        board.nextUrl = '/?target=192.0.2.1';
        const writing = Promise.withResolvers();
        board.writing = writing.promise;
        const installation = runtime.flashInstallCurrent('preview');
        await Promise.race([board.writeStarted.promise, installation]);
        assert.equal(flash.state, 'write');
        assert.equal($('.js-flash-progress-card').hidden, false);
        assert.equal($('.js-flash-progress').value, 95);
        assert.equal($('#flash-channel').disabled, true);
        assert.equal(window.flashRouteLeave(), false);
        const leave = new Event('beforeunload', { cancelable: true });
        Object.defineProperty(leave, 'returnValue', { writable: true });
        assert.equal(window.dispatchEvent(leave), false);
        assert.equal(leave.returnValue, '');
        await runtime.flashInstall();
        assert.equal(board.writes.length, 1);
        assert.deepEqual(Array.from(board.writes[0], part => part.address), [0, 0x8000, 0xe000, 0x20000]);
        assert.equal(board.writes[0].at(-1).data.length, 0x2000);
        assert.equal(calls.includes('erase'), false);
        assert.deepEqual(downloads, ['/esp32s3-factory.bin', '/esp32s3-ota.bin']);
        writing.resolve();
        await installation;
        await flash.closePromise;
        assert.equal(flash.state, 'complete');
        assert.equal(flash.currentInfo.version, board.info.version);
        assert.equal($('.js-flash-progress-card').hidden, true);
        assert.equal($('.js-flash-progress').value, 100);
        assert.equal($('.js-flash-device-settings').hidden, false);
        assert.equal(events.at(-1).result, 'already_configured');
        assert.equal(window.dispatchEvent(new Event('beforeunload', { cancelable: true })), true);
        assert.equal(window.flashRouteLeave(), true);
    });

    it('confirms a firmware change before erasing and obtains pairing codes from the new board', async () => {
        const { runtime, flash, document, $, menu, choice, board, calls, downloads, events, connect } = installer();
        await connect();
        choice('matter').click();
        await settle();
        board.info = { firmware: 'ESPectre Matter', chipFamily: board.chip, version: catalog('develop').version };
        board.codes = { qr: 'MT:EXAMPLE', manual: '12345678901' };
        const target = menu('change', 'develop');
        target.focus();
        const installation = runtime.flashInstallChange('develop');
        await settle();
        assert.equal(document.activeElement, $('#flash-erase-cancel'));
        assert.equal($('.js-flash-ha-warning').hidden, true);
        assert.equal($('.js-flash-erase-warning').hidden, false);
        assert.equal(calls.includes('erase'), false);
        assert.equal(downloads.length, 0);
        $('.js-flash-erase-confirm').click();
        await installation;
        await flash.closePromise;
        assert.deepEqual(calls.filter(action => ['confirm', 'erase', 'write', 'restart'].includes(action)),
            ['confirm', 'erase', 'write', 'restart']);
        assert.deepEqual(downloads, ['/esp32s3-factory.bin']);
        assert.equal(board.writes[0].length, 1);
        assert.equal(board.writes[0][0].address, 0);
        assert.equal(flash.detectedFrontend, 'matter');
        assert.equal(flash.step, 'onboarding');
        assert.equal(flash.state, 'complete');
        assert.equal($('.js-flash-configure-wifi').hidden, true);
        assert.equal($('.js-flash-show-matter').hidden, false);
        assert.equal($('.js-matter-result').hidden, false);
        assert.equal($('.js-matter-manual').textContent, board.codes.manual);
        assert.equal($('.js-matter-payload').textContent, board.codes.qr);
        assert.equal($('.js-matter-canvas').children[0], board.codes.qr);
        assert.equal(events.at(-1).result, 'success');
        $('.js-flash-flow-close').click();
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(document.activeElement, target);
        await runtime.flashConfigureWifi(true);
        assert.equal(flash.step, 'review');
    });

    for (const erase of [false, true]) {
        it('requires Home Assistant confirmation before an ESPHome ' + (erase ? 'reinstall with erase' : 'update'), async () => {
            const { runtime, board, $, document, flash, calls, downloads, connect } = installer();
            const { ESP32C3ROM } = await import('../../docs/web/node_modules/esptool-js/lib/targets/esp32c3.js');
            board.rom = new ESP32C3ROM();
            board.chip = board.rom.CHIP_NAME;
            board.info = { chipFamily: board.chip, firmware: 'francescopace.espectre',
                version: erase ? catalog('release').version : '3.2.2' };
            board.factory = flashFactoryImage(0, board.rom.IMAGE_CHIP_ID);
            await connect();
            $('.js-flash-force-erase').checked = erase;
            const cancelled = runtime.flashInstallCurrent('release');
            await settle();
            assert.equal($('.js-flash-erase-modal').hidden, false);
            assert.equal($('.js-flash-ha-warning').hidden, false);
            assert.equal($('.js-flash-erase-warning').hidden, !erase);
            assert.equal(document.activeElement, $('#flash-erase-cancel'));
            $('#flash-erase-cancel').click();
            await cancelled;
            assert.equal(flash.step, 'review');
            assert.equal(downloads.length, 0);
            assert.equal(calls.includes('bootloader'), false);
            assert.equal(calls.includes('erase'), false);
            assert.equal(board.writes.length, 0);

            const accepted = runtime.flashInstallCurrent('release');
            await settle();
            assert.equal($('.js-flash-erase-modal').hidden, false);
            $('.js-flash-erase-confirm').click();
            await accepted;
            assert.equal(calls.includes('erase'), erase);
            assert.deepEqual(board.reads, erase ? [] : [[0x8000, 0xC00]]);
            assert.equal(board.writes.length, 1);
        });
    }

    it('blocks an ESPHome update when the new OTA data would overwrite the installed NVS', async () => {
        const { runtime, board, $, flash, calls, events, connect } = installer();
        const { ESP32C3ROM } = await import('../../docs/web/node_modules/esptool-js/lib/targets/esp32c3.js');
        board.rom = new ESP32C3ROM();
        board.chip = board.rom.CHIP_NAME;
        board.info = { chipFamily: board.chip, firmware: 'francescopace.espectre', version: '2.8.0' };
        // The installed NVS spans 0x9000–0xe000. The new image puts OTA data first.
        board.installed = flashFactoryImage(0, board.rom.IMAGE_CHIP_ID);
        board.factory = board.installed.slice();
        const table = new DataView(board.factory.buffer, 0x8000);
        table.setUint32(4, 0xB000, true);
        table.setUint32(0x24, 0x9000, true);
        await connect();
        assert.equal(flash.mode, 'improv');
        const installation = runtime.flashInstallCurrent('release');
        await settle();
        assert.equal($('.js-flash-ha-warning').hidden, false);
        $('.js-flash-erase-confirm').click();
        await installation;
        assert.equal(calls.includes('erase'), false);
        assert.equal(board.writes.length, 0);
        assert.deepEqual(board.reads, [[0x8000, 0xC00]]);
        assert.equal(flash.step, 'error');
        assert.equal(events.at(-1).error_type, 'FirmwareLayoutError');
    });

    it('rechecks the partition table when reusing the loader that identified the application', async () => {
        const { runtime, board, flash, calls, events, connect } = installer();
        board.info = null;
        const header = board.installed.subarray(0x20000, 0x20100);
        new DataView(header.buffer, header.byteOffset).setUint32(0x20, 0xABCD5432, true);
        header.set(new TextEncoder().encode('3.2.2\0'), 0x30);
        header.set(new TextEncoder().encode('espectre-native\0'), 0x50);
        await connect();
        assert.equal(flash.mode, 'loader');
        assert.equal(flash.requiresErase, false);
        board.installed[0x8083] ^= 1;
        await runtime.flashInstallCurrent('release');
        assert.equal(calls.includes('erase'), false);
        assert.equal(board.writes.length, 0);
        assert.equal(events.at(-1).error_type, 'FirmwareLayoutError');
    });

    for (const failure of ['truncated', 'unreadable']) {
        it('blocks in-place installation when the device partition table is ' + failure, async () => {
            const { runtime, board, flash, calls, events, connect } = installer();
            board.installed = failure === 'truncated' ? board.installed.slice(0, 0x8BFF)
                : { slice() { throw new Error('USB read failed'); } };
            await connect();
            await runtime.flashInstallCurrent('release');
            assert.equal(calls.includes('erase'), false);
            assert.equal(board.writes.length, 0);
            assert.equal(flash.step, 'error');
            assert.equal(events.at(-1).error_type, 'UsbFlashReadError');
        });
    }

    it('cancels forced erasure by keyboard, backdrop, or button without starting a download', async () => {
        const { flash, $, menu, document, calls, downloads, connect } = installer();
        await connect();
        const force = $('.js-flash-force-erase');
        force.checked = true;
        force.dispatchEvent(new Event('change'));
        const install = menu('current', 'release');
        const modal = $('.js-flash-erase-modal');
        install.focus();
        for (const dismiss of [
            () => document.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' })),
            () => modal.click(),
            () => $('#flash-erase-cancel').click(),
        ]) {
            install.click();
            await settle();
            assert.equal(modal.hidden, false);
            dismiss();
            await settle();
            assert.equal(modal.hidden, true);
            assert.equal(document.activeElement, install);
            assert.equal(flash.state, 'review');
        }
        assert.equal(downloads.length, 0);
        assert.equal(calls.includes('erase'), false);
    });

    it('does not install a target absent from the newly selected catalog', async () => {
        const { runtime, flash, choice, calls, catalogs, connect } = installer();
        await connect();
        choice('matter').click();
        await settle();
        catalogs.preview = catalog('preview');
        delete catalogs.preview.frontends.matter;
        await runtime.flashInstallChange('preview');
        assert.equal(flash.loadedChannel, 'preview');
        assert.equal(flash.attempt, null);
        assert.equal(calls.includes('bootloader'), false);
        catalogs.develop = catalog('develop');
        delete catalogs.develop.frontends.native;
        await runtime.flashInstallCurrent('develop');
        assert.equal(flash.loadedChannel, 'develop');
        assert.equal(flash.installChoice, 'change');
        assert.equal(choice('matter').disabled, false);
        choice('matter').click();
        await settle();
        assert.equal(flash.selectedArtifact.chip_family, flash.detectedChip);
        assert.equal(calls.includes('bootloader'), false);
    });

    // What a page opened before a release sees afterwards: new image names, and no old ones.
    function nextRelease() {
        const next = catalog('release');
        next.version = '3.2.4';
        for (const { artifacts } of Object.values(next.frontends)) {
            for (const artifact of artifacts) artifact.url = '/3.2.4' + artifact.url;
        }
        return next;
    }

    it('shows a release published after the page was opened before installing it', async () => {
        const { runtime, flash, board, menu, downloads, events, notices, catalogs, connect } = installer();
        board.info.version = '3.2.3';
        await connect();
        assert.equal(flash.sameFirmware, true);
        catalogs.release = nextRelease();
        await runtime.flashInstallCurrent('release');
        assert.equal(flash.attempt, null);
        assert.equal(runtime.flashIsBusy(), false);
        assert.equal(flash.sameFirmware, false);
        assert.equal(downloads.length, 0);
        assert.equal(menu('current', 'release').disabled, false);
        assert.equal(menu('current', 'release').querySelector('.sdk-download-version').textContent, 'Version 3.2.4');
        assert.ok(notices.at(-1).includes('3.2.4'));
        await runtime.flashInstallCurrent('release');
        assert.deepEqual(downloads, ['/3.2.4/esp32s3-factory.bin', '/3.2.4/esp32s3-ota.bin']);
        assert.equal(board.writes.length, 1);
        assert.deepEqual(events.filter(e => e.name === 'firmware_catalog').map(e => [e.result, e.firmware_version]),
            [['success', '3.2.3'], ['success', '3.2.4']]);
        assert.deepEqual(events.filter(e => /^firmware_(install_start|install_result|selection)$/.test(e.name))
            .map(e => [e.name, e.firmware_version, e.result]),
        [['firmware_install_start', '3.2.4', undefined], ['firmware_install_result', '3.2.4', 'success']]);
    });

    it('shows a new version of another channel before installing it', async () => {
        const { runtime, flash, board, downloads, events, notices, catalogs, connect } = installer();
        await connect();
        catalogs.preview = { ...catalog('preview'), version: '3.3.0-rc.2' };
        await runtime.flashInstallCurrent('preview');
        assert.equal(flash.loadedChannel, 'preview');
        assert.equal(flash.targetVersion, '3.3.0-rc.2');
        assert.ok(notices.at(-1).includes('3.3.0-rc.2'));
        assert.equal(downloads.length, 0);
        assert.equal(events.some(e => e.name === 'firmware_install_start'), false);
        await runtime.flashInstallCurrent('preview');
        assert.equal(board.writes.length, 1);
        assert.equal(events.find(e => e.name === 'firmware_install_start').firmware_version, '3.3.0-rc.2');
    });

    it('keeps the chosen firmware type and confirms the erase only after checking the catalog', async () => {
        const { runtime, flash, $, choice, downloads, events, catalogs, connect } = installer();
        await connect();
        choice('matter').click();
        await settle();
        catalogs.release = nextRelease();
        const fetch = runtime.fetch;
        const pending = Promise.withResolvers();
        runtime.fetch = async url => { await pending.promise; return fetch(url); };
        const check = runtime.flashInstallChange('release');
        await settle();
        assert.equal($('.js-flash-erase-modal').hidden, true);
        pending.resolve();
        await check;
        assert.equal($('.js-flash-erase-modal').hidden, true);
        assert.equal(flash.targetVersion, '3.2.4');
        const installation = runtime.flashInstallChange('release');
        await settle();
        assert.equal($('.js-flash-erase-modal').hidden, false);
        assert.equal(flash.installChoice, 'change');
        assert.equal($('#flash-frontend').value, 'matter');
        $('.js-flash-erase-confirm').click();
        await installation;
        assert.deepEqual(downloads, ['/3.2.4/esp32s3-factory.bin']);
        const start = events.find(e => e.name === 'firmware_install_start');
        assert.deepEqual([start.frontend, start.firmware_version], ['matter', '3.2.4']);
    });

    it('installs once and reports no version change when the catalog is current', async () => {
        const { runtime, board, menu, events, notices, connect } = installer();
        await connect();
        const fetch = runtime.fetch;
        const requests = [];
        runtime.fetch = (url, options) => { requests.push([url, options?.cache]); return fetch(url); };
        const installation = runtime.flashInstallCurrent('release');
        assert.equal(menu('current', 'release').disabled, true);
        await Promise.all([installation, runtime.flashInstallCurrent('release'), runtime.flashInstallCurrent('preview')]);
        assert.deepEqual(requests.filter(([url]) => url.endsWith('.json')),
            [['/artifacts/firmware/release/firmware-manifest-release.json', 'no-store']]);
        assert.equal(board.writes.length, 1);
        assert.equal(events.filter(e => e.name === 'firmware_install_start').length, 1);
        assert.equal(notices.some(message => message.includes('3.2.3')), false);
    });

    for (const failure of ['offline', 'http', 'invalid', 'timeout']) {
        it('keeps the review and allows a retry when the catalog check fails (' + failure + ')', async () => {
            const { runtime, flash, $, board, choice, menu, calls, downloads, events, connect } = installer();
            await connect();
            choice('matter').click();
            await settle();
            const before = calls.length;
            const label = flash.installMenus.change.label.textContent;
            const { fetch, setTimeout } = runtime;
            runtime.fetch = async () => {
                if (failure === 'offline') throw new TypeError('Failed to fetch');
                if (failure === 'timeout') return new Promise(() => {});
                return failure === 'http' ? { ok: false, status: 503 } : { ok: true, json: () => ({ frontends: [] }) };
            };
            if (failure === 'timeout') runtime.setTimeout = callback => setTimeout(callback, 0);
            await runtime.flashInstallChange('preview');
            assert.equal(flash.step, 'review');
            assert.equal(flash.state, 'review');
            assert.equal(flash.loadedChannel, 'release');
            assert.equal(flash.targetVersion, catalog('release').version);
            assert.equal($('#flash-frontend').value, 'matter');
            assert.equal($('.js-flash-erase-modal').hidden, true);
            assert.equal(menu('change', 'preview').disabled, false);
            assert.equal(flash.installMenus.change.label.textContent, label);
            assert.equal(calls.length, before);
            assert.equal(downloads.length, 0);
            assert.equal(events.some(e => e.name === 'firmware_install_start'), false);
            assert.deepEqual(events.filter(e => e.name === 'firmware_catalog' && e.result === 'failure')
                .map(e => e.channel), ['preview']);
            Object.assign(runtime, { fetch, setTimeout });
            const retry = runtime.flashInstallChange('preview');
            await settle();
            $('.js-flash-erase-confirm').click();
            await retry;
            assert.equal(board.writes.length, 1);
        });
    }

    for (const ending of ['disconnect', 'start over', 'route change']) {
        it('abandons the installation when the session ends during the catalog check (' + ending + ')', async () => {
            const { runtime, flash, serial, port, board, window, events, connect } = installer();
            await connect();
            const fetch = runtime.fetch;
            const pending = Promise.withResolvers();
            runtime.fetch = () => pending.promise;
            const installation = runtime.flashInstallCurrent('release');
            runtime.fetch = fetch;
            if (ending === 'disconnect') serial.disconnect({ target: port });
            if (ending === 'start over') await runtime.flashStartOver();
            if (ending === 'route change') assert.equal(window.flashRouteLeave(), true);
            await settle();
            const { state } = flash;
            pending.resolve({ ok: true, json: nextRelease });
            await installation;
            assert.equal(flash.step, 'select');
            assert.equal(flash.state, state);
            assert.equal(flash.targetVersion, catalog('release').version);
            assert.equal(board.writes.length, 0);
            assert.equal(events.some(e => e.name === 'firmware_install_start'), false);
        });
    }

    function assertReviewUsable({ flash, $, runtime, menu, choice }, choices) {
        assert.equal(runtime.flashIsBusy(), false);
        assert.equal(flash.step, 'review');
        assert.equal(flash.attempt, null);
        assert.equal($('#flash-channel').disabled, false);
        assert.equal($('.js-flash-force-erase').disabled, false);
        assert.equal(menu('current', 'release').disabled, false);
        assert.equal(menu('current', 'preview').disabled, false);
        for (const [frontend, enabled] of Object.entries(choices)) {
            assert.equal(choice(frontend).disabled, !enabled);
        }
    }

    for (const kind of ['current', 'change']) {
        it('restores the review after cancelling the confirmation (' + kind + ')', async () => {
            const f = installer();
            const { runtime, flash, $, choice, menu, calls, notices } = f;
            await f.connect();
            if (kind === 'change') {
                choice('matter').click();
                await settle();
            } else {
                $('.js-flash-force-erase').checked = true;
            }
            const label = flash.installMenus[kind].label.textContent;
            const before = notices.length;
            const installation = runtime[kind === 'change' ? 'flashInstallChange' : 'flashInstallCurrent']('release');
            assert.equal(runtime.flashIsBusy(), true);
            assert.notEqual(flash.installMenus[kind].label.textContent, label);
            await settle();
            assert.equal($('.js-flash-erase-modal').hidden, false);
            assert.equal(runtime.flashIsBusy(), false);
            $('#flash-erase-cancel').click();
            await installation;
            assertReviewUsable(f, { matter: true });
            assert.equal(menu('change', 'release').disabled, kind !== 'change');
            assert.equal(flash.installMenus[kind].label.textContent, label);
            // A toast would outlast the check and still cover the dialog.
            assert.equal(notices.length, before);
            assert.equal(calls.includes('bootloader'), false);
        });
    }

    // The catalog published after detection can drop the firmware under review.
    for (const [removed, kind, choices] of [
        [['native'], 'current', { matter: true }],
        [['matter'], 'change', {}],
        [['native', 'matter'], 'current', {}],
        [['native', 'matter'], 'change', {}],
    ]) {
        for (const drop of ['board', 'frontend']) {
            it(`explains a ${kind} install dropped from the catalog and stays usable (${removed} ${drop})`, async () => {
                const f = installer();
                const { runtime, flash, $, choice, calls, notices, catalogs, connect } = f;
                await connect();
                if (kind === 'change') {
                    choice('matter').click();
                    await settle();
                }
                catalogs.release = nextRelease();
                for (const name of removed) {
                    if (drop === 'frontend') delete catalogs.release.frontends[name];
                    else catalogs.release.frontends[name].artifacts = catalogs.release.frontends[name].artifacts
                        .filter(artifact => artifact.chip !== 'esp32s3');
                }
                const install = kind === 'change' ? 'flashInstallChange' : 'flashInstallCurrent';
                await runtime[install]('release');
                assertReviewUsable(f, choices);
                assert.equal($('.js-flash-erase-modal').hidden, true);
                assert.equal(calls.includes('bootloader'), false);
                assert.match(notices.at(-1), /board/);
                // Another channel can still update the installed firmware.
                await runtime.flashInstallCurrent('preview');
                assert.equal(f.board.writes.length, 1);
                assert.equal(flash.loadedChannel, 'preview');
            });
        }
    }

    for (const ok of [true, false]) {
        it('keeps a loaded catalog when an older request for it ' + (ok ? 'finishes' : 'fails') + ' late', async () => {
            const { runtime, flash, $, board, menu, catalogs } = installer();
            const fetch = runtime.fetch;
            const late = Promise.withResolvers();
            runtime.fetch = async url => url.includes('/preview/') ? late.promise : fetch(url);
            await runtime.flashRefresh();
            await runtime.flashDetect();
            assert.equal(menu('current', 'preview').disabled, true);
            runtime.fetch = fetch;
            catalogs.preview = { ...catalog('preview'), version: '3.3.0-rc.2' };
            await runtime.flashStartOver();
            $('#flash-channel').value = 'preview';
            await runtime.flashRefresh();
            await runtime.flashDetect();
            if (ok) late.resolve({ ok: true, json: () => catalog('preview') });
            else late.reject(new TypeError('Failed to fetch'));
            await flash.channelVersionsPromise;
            const button = menu('current', 'preview');
            assert.equal(button.disabled, false);
            assert.equal(button.querySelector('.sdk-download-version').textContent, 'Version 3.3.0-rc.2');
            await runtime.flashInstallCurrent('preview');
            assert.equal(board.writes.length, 1);
        });
    }

    it('identifies the board again right after starting over, without waiting for the network', async () => {
        const { runtime, flash, $, board, menu, connect } = installer();
        board.info.version = '3.2.3';
        await connect();
        const label = flash.installMenus.current.label.textContent;
        const fetch = runtime.fetch;
        runtime.fetch = () => new Promise(() => {});
        void runtime.flashStartOver();
        await settle();
        assert.equal(flash.state, 'ready');
        $('.js-flash-connect').click();
        assert.equal($('.js-flash-connect').disabled, true);
        await settle();
        assert.equal(flash.step, 'review');
        assert.equal(flash.sameFirmware, true);
        assert.equal(flash.installMenus.current.label.textContent, label);
        for (const channel of ['release', 'preview', 'develop']) assert.equal(menu('current', channel).disabled, false);
        runtime.fetch = fetch;
        await runtime.flashInstallCurrent('release');
        assert.equal(board.writes.length, 1);
    });

    it('stops before download when the bootloader reports a different board', async () => {
        const { runtime, board, flash, downloads, events, connect } = installer();
        await connect();
        board.chip = 'ESP32-C3';
        await runtime.flashInstallCurrent('release');
        assert.equal(flash.step, 'error');
        assert.equal(events.at(-1).error_type, 'SerialDeviceChangedError');
        assert.equal(downloads.length, 0);
        assert.equal(board.writes.length, 0);
    });

    for (const failure of ['http', 'empty', 'wrong-channel', 'verification', 'lost-session']) {
        it('blocks a firmware write on ' + failure + ' failure', async () => {
            const { runtime, board, window, flash, calls, events, catalogs, connect } = installer();
            await connect();
            const fetch = runtime.fetch;
            const serveImage = response => {
                runtime.fetch = async url => url.endsWith('.bin') ? response : fetch(url);
            };
            if (failure === 'http') serveImage({ ok: false, status: 404 });
            if (failure === 'empty') serveImage({ ok: true, arrayBuffer: () => new ArrayBuffer(0) });
            if (failure === 'wrong-channel') catalogs.release = { ...catalog('release'), channel: 'develop' };
            if (failure === 'verification') window.confirm = () => false;
            if (failure === 'lost-session') window.confirm = () => { flash.loader = null; return true; };
            await runtime.flashInstallCurrent('release');
            assert.equal(flash.step, 'error');
            assert.equal(flash.attempt, null);
            assert.equal(calls.includes('erase'), false);
            assert.equal(board.writes.length, 0);
            const result = events.find(event => event.name === 'firmware_install_result');
            assert.equal(result.result, 'failure');
            assert.equal(result.stage, 'download');
            if (failure === 'lost-session') assert.equal(result.error_type, 'SerialSessionError');
            if (failure === 'verification') assert.equal(result.error_type, 'FirmwareSignatureError');
            if (failure === 'http' || failure === 'empty') assert.equal(result.error_type, 'FirmwareDownloadError');
        });
    }

    it('refuses to start an installation without an active serial session', async () => {
        const { runtime, flash, board, calls, warnings } = installer();
        flash.requiresErase = false;
        await runtime.flashInstall();
        assert.equal(flash.step, 'error');
        assert.equal(warnings.at(-1)[1].name, 'SerialSessionError');
        assert.equal(calls.length, 0);
        assert.equal(board.writes.length, 0);
    });

    for (const [chip, offset] of [
        ['esp32', 0x1000], ['esp32s2', 0x1000], ['esp32c5', 0x2000],
        ['esp32s3', 0], ['esp32c3', 0], ['esp32c6', 0],
    ]) {
        it('updates ' + chip + ' at its ROM bootloader address without writing the padding', async () => {
            const { runtime, board, calls, connect } = installer();
            const targets = await import('../../docs/web/node_modules/esptool-js/lib/targets/' + chip + '.js');
            board.rom = new targets[chip.toUpperCase() + 'ROM']();
            board.info.chipFamily = board.chip = board.rom.CHIP_NAME;
            board.factory = flashFactoryImage(offset, board.rom.IMAGE_CHIP_ID);
            // A single segment, its padded checksum, and the appended SHA-256 digest.
            board.factory[offset + 1] = 1;
            board.factory[offset + 23] = 1;
            new DataView(board.factory.buffer).setUint32(offset + 28, 4, true);
            await connect();
            await runtime.flashInstallCurrent('release');
            assert.equal(calls.includes('erase'), false);
            assert.equal(board.writes.length, 1);
            assert.deepEqual(Array.from(board.writes[0], part => part.address), [offset, 0x8000, 0xe000, 0x20000]);
            assert.deepEqual(board.writes[0][0].data, board.factory.slice(offset, offset + 80));
        });
    }

    it('rejects a bootloader at the wrong offset or for another chip before writing', async () => {
        for (const factory of [flashFactoryImage(0x1000), flashFactoryImage(0, 5)]) {
            const { runtime, board, calls, events, connect } = installer();
            board.factory = factory;
            await connect();
            await runtime.flashInstallCurrent('release');
            assert.equal(events.at(-1).error_type, 'FirmwareLayoutError');
            assert.equal(calls.includes('erase'), false);
            assert.equal(board.writes.length, 0);
        }
    });

    it('validates image segments, checksums, and partition boundaries before preserving data', () => {
        const { espImageLength, preservedParts } = loadFlashCore();
        const image = new Uint8Array(80);
        image.set([0xe9, 1]);
        image[23] = 1;
        image[28] = 4;
        assert.equal(espImageLength(image), image.length);
        for (const size of [10, 25, 34, 79]) assert.throws(() => espImageLength(image.slice(0, size)));
        assert.throws(() => preservedParts({ factory: image }, flashS3Rom), { name: 'FirmwareLayoutError' });
        const crossing = flashFactoryImage();
        crossing[1] = 1;
        new DataView(crossing.buffer).setUint32(28, 0x8000, true);
        assert.throws(() => preservedParts({ factory: crossing }, flashS3Rom));
        const oversize = new Uint8Array(0x10001);
        oversize.set(image);
        assert.throws(() => preservedParts({ factory: flashFactoryImage(), update: oversize }, flashS3Rom),
            { name: 'FirmwareLayoutError' });
    });

    it('reuses the selected USB session for Wi-Fi and clears the fields on success', async () => {
        const { runtime, flash, $, board, calls, events, connect } = installer();
        await connect();
        $('.js-flash-configure-wifi').click();
        await settle();
        assert.equal(flash.step, 'onboarding');
        assert.equal($('.js-flash-improv-onboarding').hidden, false);
        assert.equal($('.js-flash-matter-onboarding').hidden, true);
        assert.equal(calls.filter(action => action === 'select').length, 1);
        const form = $('.js-flash-wifi-form');
        const submit = () => form.dispatchEvent(new Event('submit', { cancelable: true }));
        submit();
        assert.equal(calls.includes('provision'), false);
        $('.js-flash-wifi-ssid').value = crypto.randomUUID();
        $('.js-flash-wifi-password').value = crypto.randomUUID();
        board.nextUrl = '/?target=192.0.2.3';
        submit();
        submit();
        assert.equal($('.js-flash-provision').disabled, true);
        await settle();
        assert.equal(calls.filter(action => action === 'provision').length, 1);
        assert.equal($('.js-flash-wifi-ssid').value, '');
        assert.equal($('.js-flash-wifi-password').value, '');
        assert.equal($('.js-flash-provision').disabled, false);
        assert.equal(flash.state, 'complete');
        assert.equal(new URL($('.js-flash-device-settings').href).searchParams.get('target'), '192.0.2.3');
        assert.equal(events.at(-1).result, 'success');
        await runtime.flashProvision({ preventDefault() {} });
        assert.equal(calls.filter(action => action === 'provision').length, 1);
    });

    for (const firmware of ['ESPectre Native', 'ESPectre ESPHome']) {
        it(`allows two minutes for a Wi-Fi network change on ${firmware}`, async () => {
            const { runtime, flash, $, board, connect } = installer();
            board.info.firmware = firmware;
            board.state = ImprovSerialCurrentState.PROVISIONED;
            await connect();
            await runtime.flashConfigureWifi(true);
            $('.js-flash-wifi-ssid').value = crypto.randomUUID();
            let timeoutMs;
            flash.improv.provision = async (_ssid, _password, timeout) => { timeoutMs = timeout; };
            await runtime.flashProvision({ preventDefault() {} });
            assert.equal(timeoutMs, 120_000);
            assert.equal(flash.state, 'complete');
        });
    }

    it('returns to review after a failed Wi-Fi attempt without retaining a password', async () => {
        const { runtime, flash, $, document, events, connect } = installer();
        await connect();
        await runtime.flashConfigureWifi(true);
        const network = crypto.randomUUID();
        $('.js-flash-wifi-ssid').value = network;
        for (const error of ['INVALID_RPC_PACKET', 'UNABLE_TO_CONNECT']) {
            flash.improv.provision = async () => { throw error; };
            $('.js-flash-wifi-password').value = crypto.randomUUID();
            await runtime.flashProvision({ preventDefault() {} });
            assert.equal($('.js-flash-wifi-password').value, '');
            assert.equal($('.js-flash-wifi-ssid').value, network);
            assert.equal($('.js-flash-provision').disabled, false);
            assert.equal(events.at(-1).result, 'failure');
        }
        document.dispatchEvent(Object.assign(new Event('keydown'), { key: 'Escape' }));
        await settle();
        assert.equal($('.js-flash-wifi-ssid').value, '');
        assert.equal(flash.state, 'review');
        assert.equal($('.js-flash-flow-modal').hidden, true);
    });

    for (const unavailable of ['ImprovWifiStoppedError', 'ImprovUnavailableError']) {
        it('recovers from ' + unavailable + ' without asking for the same port twice', async () => {
            const { runtime, flash, $, calls, board, events } = installer();
            const info = board.info;
            if (unavailable === 'ImprovWifiStoppedError') board.state = ImprovSerialCurrentState.STOPPED;
            else board.info = null;
            await runtime.flashConfigureWifi();
            assert.equal(flash.step, 'error');
            assert.equal(events.at(-1).error_type, unavailable);
            board.info = info;
            board.state = ImprovSerialCurrentState.READY;
            $('.js-flash-retry').click();
            await settle();
            assert.equal(flash.state, 'provisioning');
            assert.equal(calls.filter(action => action === 'select').length, 1);
            $('.js-flash-wifi-password').value = crypto.randomUUID();
            $('.js-flash-skip-onboarding').click();
            await settle();
            assert.equal($('.js-flash-wifi-password').value, '');
            assert.equal(events.at(-1).result, 'skipped');
            assert.equal(flash.state, 'complete');
        });
    }

    for (const [chip, vendorId, answered, expected] of [
        ['ESP32-S3', 0x1a86, false, 'ImprovWrongPortError'],
        ['ESP32-S3', 0x303a, false, 'ImprovUnavailableError'],
        ['ESP32-S3', 0x1a86, true, 'ImprovIncompleteError'],
        ['ESP32', 0x1a86, false, 'ImprovUnavailableError'],
    ]) {
        it(`explains why ${chip} on USB vendor ${vendorId.toString(16)} is not ready for Wi-Fi setup, answered ${answered}`, async () => {
            const { runtime, flash, api, $, port, board, events, connect } = installer();
            port.getInfo = () => ({ usbVendorId: vendorId, usbProductId: 1 });
            await connect();
            flash.detectedChip = chip;
            await runtime.flashCloseMode();
            board.info = null;
            if (answered) {
                api.ImprovSerial.prototype.initialize = async function () {
                    await this.requestCurrentState();
                    throw 'TIMEOUT';
                };
            }
            await runtime.flashConfigureWifi(true);
            assert.equal(flash.step, 'error');
            assert.ok($('.js-flash-error-detail').textContent);
            assert.equal(events.at(-1).error_type, expected);
            assert.equal(events.at(-1).frontend, 'native');
            await runtime.flashPostInstall('native');
            assert.equal(events.at(-1).result, 'unavailable');
            assert.equal(events.at(-1).error_type, expected);
        });
    }

    it('restarts the detected bootloader before Wi-Fi setup and accepts cancellation', async () => {
        const { runtime, flash, $, calls, events, connect } = installer();
        await connect();
        await runtime.flashEnterLoader(await runtime.flashLoadHeadless());
        await runtime.flashConfigureWifi(true);
        assert.deepEqual(calls.slice(-4), ['rts', 'restart', 'disconnect', 'open']);
        assert.equal(flash.step, 'onboarding');
        $('.js-flash-flow-modal').click();
        await settle();
        assert.equal(flash.state, 'review');
        assert.equal(events.at(-1).result, 'cancelled');
    });

    it('leaves the installer ready when the Wi-Fi port chooser is dismissed', async () => {
        const { runtime, flash, serial, events } = installer();
        serial.requestPort = async () => { throw new DOMException('Dismissed', 'NotFoundError'); };
        await runtime.flashConfigureWifi();
        assert.equal(flash.step, 'select');
        assert.equal(flash.flow, 'flash');
        assert.equal(flash.state, 'ready');
        assert.equal(flash.port, null);
        assert.deepEqual(events.map(event => event.result), ['cancelled', 'cancelled']);
    });

    it('distinguishes post-install setup from a board without Improv', async () => {
        const { runtime, flash, $, board, events, connect } = installer();
        await connect();
        await runtime.flashPostInstall('native');
        assert.equal(flash.state, 'provisioning');
        assert.equal(flash.step, 'onboarding');
        assert.equal($('.js-flash-improv-onboarding').hidden, false);
        $('.js-flash-skip-onboarding').click();
        await settle();
        assert.equal(events.at(-1).result, 'skipped');
        board.info = null;
        await runtime.flashPostInstall('native');
        assert.equal(events.at(-1).result, 'unavailable');
        assert.equal(flash.state, 'complete');
        assert.equal(flash.step, 'review');
    });

    it('falls back to serial Matter codes when Improv does not return the full pair', async () => {
        const { flash, $, board, events, connect } = installer();
        board.info.firmware = 'ESPectre Matter';
        board.codes = { qr: 'MT:PARTIAL' };
        board.chunks = ['MATTER_QR=MT:SERIAL\n', 'MATTER_MANUAL_CODE=12345678901\n'];
        await connect();
        $('.js-flash-show-matter').click();
        await settle();
        assert.equal(flash.state, 'complete');
        assert.equal($('.js-matter-loading').hidden, true);
        assert.equal($('.js-matter-payload').textContent, 'MT:SERIAL');
        assert.equal($('.js-matter-manual').textContent, '12345678901');
        assert.equal(events.at(-1).result, 'success');
        $('.js-flash-show-matter').click();
        await settle();
        assert.equal(events.at(-1).error_type, 'MatterCodeTimeoutError');
        assert.equal($('.js-matter-result').hidden, true);
        assert.equal($('.js-flash-show-matter').disabled, false);
    });

    it('discards late pairing codes after a USB disconnect', async () => {
        const { runtime, flash, $, board, serial, port, events, connect } = installer();
        board.info.firmware = 'ESPectre Matter';
        const pairing = Promise.withResolvers();
        board.codes = pairing.promise;
        await connect();
        const showing = runtime.flashShowMatterCodes();
        await settle();
        assert.equal($('.js-matter-loading').hidden, false);
        serial.disconnect({ target: {} });
        assert.equal(flash.port, port);
        serial.disconnect({ target: port });
        pairing.resolve({ qr: 'MT:STALE', manual: '12345678901' });
        await showing;
        assert.equal(flash.port, null);
        assert.equal(flash.step, 'select');
        assert.equal($('.js-matter-result').hidden, true);
        assert.equal(events.some(event => event.name === 'matter_qr_read'), false);
    });

    it('streams, redacts, downloads, and clears serial output without leaving the port open', async () => {
        const { runtime, flash, $, document, board, calls, connect } = installer();
        await connect();
        board.chunks = ['\x1b[32mboot\x1b[0m\n[[secret:start]]\n', 'private\n', '[[secret:end]]\nready\n'];
        const details = $('.js-flash-console');
        details.open = true;
        details.dispatchEvent(new Event('toggle'));
        await settle();
        assert.equal(flash.mode, null);
        assert.equal($('.js-flash-console-reset').disabled, true);
        assert.deepEqual(calls.slice(-2), ['release', 'close']);
        const output = $('.js-flash-console-output');
        const displayed = output.children.map(node => node.textContent).join('');
        assert.match(displayed, /^boot\n[\s\S]+ready/);
        assert.doesNotMatch(displayed, /private|\x1b/);
        let downloaded, revoked, filename;
        runtime.URL = class extends URL {
            static createObjectURL(blob) { downloaded = blob; return 'blob:fixture'; }
            static revokeObjectURL(url) { revoked = url; }
        };
        const create = document.createElement;
        document.createElement = tag => {
            const node = create(tag);
            if (tag === 'a') node.addEventListener('click', () => { filename = node.download; });
            return node;
        };
        runtime.setTimeout = callback => callback();
        $('.js-flash-console-download').click();
        assert.equal(filename, 'espectre-serial.log');
        assert.equal(await downloaded.text(), displayed);
        assert.equal(revoked, 'blob:fixture');
        const limit = runtime.window.ESPectreFlashCore.consoleLimit;
        runtime.flashAppendConsole('x'.repeat(limit) + '\n');
        assert.equal(output.children.length, 1);
        assert.equal(output.children[0].textContent.length, limit);
        assert.equal(flash.consoleText.length, limit);
        $('.js-flash-console-clear').click();
        assert.equal(output.children.length, 0);
        assert.equal(flash.consoleText, '');
        assert.equal(flash.consoleAnsiText, '');
    });

    it('syncs the full-screen toggle with browser changes and recovers from rejection', async () => {
        const { runtime, $, document, warnings } = installer();
        const button = $('.js-flash-console-fullscreen');
        const body = $('.flash-console-body');
        button.click();
        assert.equal(document.fullscreenElement, body);
        assert.equal(button.getAttribute('aria-pressed'), 'true');
        button.click();
        assert.equal(button.getAttribute('aria-pressed'), 'false');
        body.requestFullscreen = async () => { throw new Error('Rejected'); };
        await runtime.flashToggleConsoleFullscreen();
        assert.equal(button.getAttribute('aria-pressed'), 'false');
        assert.equal(warnings.length, 1);
        document.exitFullscreen = undefined;
        await runtime.flashToggleConsoleFullscreen();
        assert.equal(warnings.length, 1);
    });

    it('closes a live console before detecting the same board again', async () => {
        const { runtime, $, flash, reader, calls, connect } = installer();
        await connect();
        const reading = Promise.withResolvers();
        reader.read = () => reading.promise;
        reader.cancel = async () => { reading.resolve({ done: true }); };
        const stream = runtime.flashToggleConsole(true);
        await settle();
        assert.equal($('.js-flash-console-reset').disabled, false);
        $('.js-flash-console-reset').click();
        await settle();
        assert.deepEqual(calls.slice(-2), ['reset', 'resume']);
        await runtime.flashToggleConsole(true);
        const selecting = runtime.flashContinueToDetection();
        await Promise.all([stream, selecting]);
        assert.equal($('.js-flash-console-reset').disabled, true);
        assert.equal(flash.mode, 'improv');
        assert.equal(flash.step, 'review');
        assert.equal(calls.filter(action => action === 'select').length, 1);
    });

    it('bounds plain console output and cleans up interrupted stream and open attempts', async () => {
        const { runtime, $, board, flash, port, calls } = installer();
        await runtime.flashToggleConsole(true);
        assert.equal(calls.length, 0);
        runtime.flashActivateUsb(port);
        board.chunks = ['\x1b[34mboot\x1b[0m\n', new Error('Interrupted')];
        await runtime.flashToggleConsole(true);
        assert.match($('.js-flash-console-output').textContent, /^boot\n/);
        assert.equal(flash.reader, null);
        assert.equal(flash.mode, null);
        assert.equal($('.js-flash-console-reset').disabled, true);
        port.open = async () => { throw new DOMException('Unavailable', 'NetworkError'); };
        await runtime.flashToggleConsole(true);
        assert.equal($('.js-flash-console').open, false);
        assert.equal(flash.step, 'error');
    });

    it('shares in-flight cleanup and releases the port if a disconnect follows a console close', async () => {
        const { runtime, port, flash, calls, $ } = installer();
        runtime.flashActivateUsb(port);
        await runtime.flashOpenPort('console');
        const closing = Promise.withResolvers();
        port.close = () => { calls.push('close'); return closing.promise; };
        const first = runtime.flashToggleConsole(false);
        const second = runtime.flashCleanup();
        await settle();
        assert.equal(flash.port, port);
        assert.equal(calls.filter(action => action === 'close').length, 1);
        closing.resolve();
        await Promise.all([first, second]);
        assert.equal(flash.port, null);
        assert.equal(flash.closePromise, null);
        assert.equal($('.js-flash-console').hidden, true);
    });

    it('can review an unknown board application without offering an in-place update', async () => {
        const { flash, $, choice, menu, board, port, runtime, connect } = installer();
        board.info = null;
        port.getInfo = () => { throw new Error('No USB descriptor'); };
        const { loader } = flashReadFixture((_address, size) => new Uint8Array(size).fill(0xff));
        const api = await flash.dependency;
        loader.main = async () => board.chip;
        loader.after = async () => {};
        api.ESPLoader = class { constructor() { return loader; } };
        await connect();
        assert.equal(flash.step, 'review');
        assert.equal(flash.currentInfo, null);
        assert.equal(runtime.flashUsbIdentity().deviceId, '');
        assert.equal(runtime.flashUsbIdentity().deviceName, board.chip);
        assert.equal(menu('current', 'release').disabled, true);
        assert.equal($('.js-flash-configure-wifi').disabled, true);
        assert.equal(choice('native').disabled, false);
        assert.equal(flash.requiresErase, true);
        await runtime.flashCleanup();
    });

    it('keeps USB setup disabled for a MicroPython board identified from its boot banner', async () => {
        const { runtime, flash, $, board, calls, connect } = installer();
        board.info = null;
        board.chunks = ['MicroPython v1.25.0 on 2026-03-01; ESPectre ESP32-S3\n'];
        await connect();
        assert.equal(flash.currentInfo.inferred, true);
        assert.equal(flash.currentInfo.runtimeVersion, 'v1.25.0');
        assert.equal($('.js-flash-configure-wifi').hidden, true);
        assert.equal(flash.requiresErase, true);
        await runtime.flashConfigureWifi(true);
        assert.equal(calls.filter(action => action === 'select').length, 1);
        assert.equal(flash.step, 'review');
    });

    it('keeps the only published frontend updatable without offering a switch', async () => {
        const { runtime, flash, menu, $$, connect } = installer();
        const manifest = catalog('release');
        manifest.frontends = { native: manifest.frontends.native };
        manifest.release_tag = 'v3.3.0-rc.1';
        runtime.fetch = async () => ({ ok: true, json: () => manifest });
        await connect();
        assert.equal(flash.installChoice, 'update');
        assert.equal(menu('current', 'release').disabled, false);
        assert.equal(menu('change', 'release').disabled, true);
        assert.equal($$('.flash-frontend-choice').length, 0);
    });

    it('releases all USB references when a lost device also fails to close', async () => {
        const { runtime, flash, port, reader, connect } = installer();
        const failed = async () => { throw new DOMException('Detached', 'NetworkError'); };
        await connect();
        flash.improv.close = failed;
        port.close = failed;
        await runtime.flashOpenPort('console');
        assert.equal(flash.improv, null);
        flash.reader = reader;
        reader.cancel = failed;
        reader.releaseLock = () => { throw new Error('Already released'); };
        await runtime.flashEnterLoader(await runtime.flashLoadHeadless());
        assert.equal(flash.reader, null);
        flash.loader.after = failed;
        flash.transport.disconnect = failed;
        await runtime.flashCleanup();
        assert.equal(flash.mode, null);
        assert.equal(flash.transport, null);
        assert.equal(flash.loader, null);
        assert.equal(flash.port, null);
        assert.equal(flash.closePromise, null);
    });

    for (const source of ['transport', 'browser']) {
        it('reports a single install failure when the ' + source + ' disconnects while writing', async () => {
            const { runtime, flash, board, events, serial, port, connect } = installer();
            await connect();
            const pending = Promise.withResolvers();
            board.writing = pending.promise;
            const installation = runtime.flashInstallCurrent('release');
            await Promise.race([board.writeStarted.promise, installation]);
            assert.equal(flash.state, 'write');
            if (source === 'transport') board.lost();
            else serial.disconnect({ target: port });
            pending.reject(new Error('Lost writer'));
            await installation;
            assert.equal(flash.step, 'error');
            assert.equal(flash.attempt, null);
            assert.equal(flash.loader, null);
            assert.deepEqual(events.filter(e => e.name === 'firmware_install_result')
                .map(e => [e.stage, e.result]), [['write', 'failure']]);
        });
    }

    it('cancels selection when the page changes while a serial session is closing', async () => {
        const { runtime, flash, calls, connect } = installer();
        await connect();
        const closing = Promise.withResolvers();
        flash.improv.close = () => closing.promise;
        const previous = runtime.flashCloseMode();
        const detection = runtime.flashContinueToDetection();
        runtime.route = 'tool-monitor';
        closing.resolve();
        await Promise.all([previous, detection]);
        assert.equal(calls.filter(action => action === 'open').length, 1);
        assert.equal(flash.mode, null);
    });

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
                    return onCommand(packet[9], reply, commands);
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
        port.overrun = async (partial = '') => {
            const failed = input;
            const next = new ReadableStream({ start(controller) { input = controller; } });
            if (partial) failed.enqueue(new TextEncoder().encode(partial));
            // An error discards queued bytes, so let the client read them first.
            await new Promise(resolve => setTimeout(resolve, partial ? 5 : 0));
            port.readable = next;
            failed.error(Object.assign(new Error('test'), { name: 'BufferOverrunError' }));
        };
        const serial = new ImprovSerial(port, { log() {}, debug() {}, error() {} });
        return { serial, port, commands };
    }

    it('keeps a probe running when the browser replaces an overrun stream', async () => {
        const { serial, port, commands } = device((command, reply, sent) => {
            if (sent.length === 1) port.overrun();
            if (command === 2) reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
            else {
                const data = ['ESPectre', '3.2.3', 'ESP32-S3', 'test'].flatMap(
                    value => [value.length, ...new TextEncoder().encode(value)]);
                reply(ImprovSerialMessageType.RPC_RESULT, [command, data.length, ...data]);
            }
        });
        const info = await serial.initialize(1000);
        assert.equal(info.version, '3.2.3');
        assert.deepEqual([...new Set(commands)], [2, 3]);
        await serial.close();
        assert.equal(port.readable.locked, false);
    });

    it('asks again when an overrun loses the firmware information', async () => {
        const { serial, port, commands } = device((command, reply, sent) => {
            if (command === 2) reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
            else if (sent.length === 2) port.overrun();
            else {
                const data = ['ESPectre', '3.2.3', 'ESP32-S3', 'test'].flatMap(
                    value => [value.length, ...new TextEncoder().encode(value)]);
                reply(ImprovSerialMessageType.RPC_RESULT, [command, data.length, ...data]);
            }
        });
        const info = await serial.initialize(1500);
        assert.equal(info.version, '3.2.3');
        assert.deepEqual(commands, [2, 3, 3]);
        await serial.close();
    });

    it('sends the Matter request after a late information reply overlaps its retry', async () => {
        const retry = Promise.withResolvers();
        const { serial, commands } = device((command, reply, sent) => {
            if (command === 2) return reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
            if (command === 3 && sent.length === 2) return;
            const fields = command === 3 ? ['ESPectre Matter', '3.2.3', 'ESP32-S3', 'test'] : ['MT:EXAMPLE', '12345678901'];
            const data = fields.flatMap(value => [value.length, ...new TextEncoder().encode(value)]);
            reply(ImprovSerialMessageType.RPC_RESULT, [command, data.length, ...data]);
            if (command === 3) return retry.promise;
        });
        try {
            await serial.initialize();
            const codes = serial.requestMatterOnboarding(1000);
            await new Promise(setImmediate);
            retry.resolve();
            assert.deepEqual(await codes, { qr: 'MT:EXAMPLE', manual: '12345678901' });
            assert.deepEqual(commands, [2, 3, 3, 0x80]);
        } finally {
            retry.resolve();
            await serial.close();
        }
    });

    for (const reason of ['timeout', 'disconnect']) {
        it('discards a queued Matter request after ' + reason, async () => {
            const writing = Promise.withResolvers();
            const { serial, commands, port } = device((command, reply) => {
                if (command === 2) return reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
                reply(ImprovSerialMessageType.RPC_RESULT, [command, 0]);
                return writing.promise;
            });
            try {
                await serial.initialize();
                const rejected = assert.rejects(serial.requestMatterOnboarding(100));
                await new Promise(setImmediate);
                if (reason === 'disconnect') await serial.close();
                else await rejected;
                writing.resolve();
                await rejected;
                await new Promise(setImmediate);
                assert.deepEqual(commands, [2, 3]);
                assert.equal(port.writable.locked, false);
            } finally {
                writing.resolve();
                await serial.close();
            }
        });
    }

    it('does not lose the information request to a slow write after an overrun', async () => {
        const { serial, port, commands } = device(async (command, reply, sent) => {
            if (command === 2 && sent.length === 1) port.overrun();
            if (command === 2) reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
            else {
                const data = ['ESPectre', '3.2.3', 'ESP32-S3', 'test'].flatMap(
                    value => [value.length, ...new TextEncoder().encode(value)]);
                reply(ImprovSerialMessageType.RPC_RESULT, [command, data.length, ...data]);
            }
            await new Promise(resolve => setTimeout(resolve, 45));
        });
        const info = await serial.initialize(500);
        assert.equal(info.version, '3.2.3');
        await serial.close();
    });

    it('writes nothing more after the session closes during a recovery', async () => {
        const { serial, port, commands } = device((command, reply, sent) => {
            if (sent.length === 1) port.overrun();
        });
        const probe = serial.initialize(500);
        await new Promise(resolve => setTimeout(resolve, 10));
        await serial.close();
        await assert.rejects(probe);
        await new Promise(resolve => setTimeout(resolve, 40));
        assert.deepEqual(commands, [2]);
        assert.equal(port.readable.locked, false);
    });

    it('leaves time for the browser to report a lost port before a failed write settles', async () => {
        const { serial } = device(() => { throw new DOMException('The device has been lost.', 'NetworkError'); });
        let settled = false;
        const probe = serial.initialize(5000).catch(() => { settled = true; });
        await new Promise(resolve => setTimeout(resolve, 50));
        assert.equal(settled, false);
        await probe;
        assert.equal(settled, true);
    });

    it('ends the probe and releases the writer when a write fails', async () => {
        const { serial, port } = device(() => { throw new DOMException('The device has been lost.', 'NetworkError'); });
        await assert.rejects(serial.initialize(5000), /device has been lost/);
        assert.equal(port.writable.locked, false);
        assert.equal(port.readable.locked, false);
    });

    it('reads the first full answer after an overrun cut a packet or a log line', async () => {
        for (const partial of ['IMPROV\u0001\u0004\u0010abc', 'IMPROV\u0001', 'I (12) wifi: conn']) {
            const { serial, port, commands } = device((command, reply, sent) => {
                if (sent.length === 1) port.overrun(partial);
                if (command === 2) reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
                else {
                    const data = ['ESPectre', '3.2.3', 'ESP32-S3', 'test'].flatMap(
                        value => [value.length, ...new TextEncoder().encode(value)]);
                    reply(ImprovSerialMessageType.RPC_RESULT, [command, data.length, ...data]);
                }
            });
            const info = await serial.initialize(500);
            assert.equal(info.version, '3.2.3', partial);
            assert.deepEqual([...new Set(commands)], [2, 3]);
            await serial.close();
            assert.equal(port.readable.locked, false);
        }
    });

    it('settles a silent probe and releases the pending RPC and serial reader', async () => {
        const { serial, port, commands } = device(() => {});
        await assert.rejects(serial.initialize(20));
        assert.deepEqual(commands, [2]);
        assert.equal(serial._rpcFeedback, undefined);
        assert.equal(port.readable.locked, false);
        assert.equal(port.writable.locked, false);
    });

    for (const answered of [false, true]) {
        it('ends the probe when its session closes ' + (answered ? 'after' : 'before') + ' an answer', async () => {
            const { serial, port, commands } = device((command, reply) => {
                if (answered && command === 2) {
                    reply(ImprovSerialMessageType.CURRENT_STATE, [ImprovSerialCurrentState.READY]);
                }
            });
            const ended = serial.initialize(3000).then(() => 'success', () => 'ended');
            const waiting = () => new Promise(resolve => setTimeout(resolve, 50, 'waiting'));
            await waiting();
            const sent = commands.length;
            await serial.close();
            assert.equal(await Promise.race([ended, waiting()]), 'ended');
            assert.equal(serial._rpcFeedback, undefined);
            assert.equal(port.writable.locked, false);
            assert.equal(commands.length, sent);
        });
    }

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
        Option: class { constructor(text, value) { this.text = text; this.value = value; this.dataset = {}; } },
        customElements: { get: () => true },
        Date: class extends Date { static now() { return now; } },
        document: { getElementById: element },
        $: element,
        $$: () => [],
        setTimeout: (callback) => { connect = callback; return 1; },
        setInterval: (callback) => { tick = callback; return 1; },
        requestAnimationFrame: () => 0, cancelAnimationFrame() {},
        toast() {}, track() {}, cancelDirectDiscovery() {},
        evaluateConfigVerification() {},
        monitorEditOrCancel() {},
        monitorPublishCommand() { assert.fail('Demo must not send device commands'); },
    });
    for (const file of ['device-session', 'occupancy-comparison', 'motion-hit-limits', 'monitor-tool', 'direct-discovery']) {
        runSiteScript(`docs/web/assets/js/${file}.js`, context);
    }
    const state = vm.runInContext('conn', context);
    Object.assign(context, {
        cancelDirectDiscovery() {}, rememberConnectionOrigin() {}, connectionParams: () => ({}),
        syncFirmwareUpdateNotice() {}, markToolReady() {}, renderTelemetry() {}, syncConnectionCallout() {},
        syncDiagnosticsPolling() {},
    });
    context.setStatus = (status) => { state.status = status; };
    context.applySysinfo = context.applySensingSnapshot;
    context.applyRemoteThreshold = (threshold) => { state.threshold = Number(threshold); };
    element('.js-mon-chart').getContext = () => null;
    element('.js-mon-chart').getBoundingClientRect = () => ({ width: 0 });
    context.monitorInit();
    vm.runInContext("route = 'tool-monitor'", context);

    const demo = {
        state, element, context,
        simulateMotion: context.simulateDemoMotion,
        presenceState: () => context.getPresenceSignal()?.state ?? null,
        rates: () => Array.from(context.getPresenceSignal()?.rates ?? []),
        chartTimes: () => Array.from(vm.runInContext('monitor.points', context), point => point.at),
        receiveMotionAt(time, stamp) {
            now = time;
            context.ingestDirectEvent('motion', { timestamp_ms: stamp, score: 0.21, state: 'idle' });
        },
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

describe('Monitor session and controls', () => {
    function recordPresenceCanvas(chart) {
        const paths = [];
        const strokes = [];
        const markers = [];
        const ticks = [];
        let dash = [];
        const ctx = {
            clearRect() { paths.length = 0; strokes.length = 0; markers.length = 0; ticks.length = 0; },
            fillRect(x, y, w, h) { markers.push({ x, y, w, h, color: this.fillStyle }); },
            fillText(_label, x, y) { ticks.push({ x, y }); },
            setLineDash(pattern) { dash = Array.from(pattern); },
            stroke() { strokes.push({ dash, path: paths.at(-1), color: this.strokeStyle }); },
            beginPath() { paths.push([]); },
            moveTo(x, y) { paths.at(-1).push([x, y, 'move']); },
            lineTo(x, y) { paths.at(-1).push([x, y, 'line']); },
        };
        Object.assign(chart, { height: 160, getContext: () => ctx, getBoundingClientRect: () => ({ width: 600 }) });
        return { chart, paths, strokes, markers, ticks };
    }

    function attachMonitorCanvas({ context, element }) {
        const canvas = recordPresenceCanvas(element('.js-mon-chart'));
        context.getComputedStyle = () => ({ getPropertyValue: name => name });
        context.requestAnimationFrame = draw => { draw(); return 0; };
        context.monitorResizeChart();
        return {
            ...canvas,
            xAtAge: ms => canvas.chart.width * (60000 - ms) / 60000,
            bands: () => canvas.markers.filter(rect => rect.color === '--ok'),
            threshold: () => canvas.strokes.find(s => s.dash.length)?.path,
            score: () => canvas.strokes.find(s => !s.dash.length && s.color === '--accent')?.path,
        };
    }

    function presenceChartSession() {
        const demo = loadDemoMonitor();
        const { context, connectDirect } = demo;
        const monitor = attachMonitorCanvas(demo);
        const breathing = recordPresenceCanvas({});
        context.window.breathingUpdate = p => context.drawBreathingTrace(breathing.chart, p);
        context.clearTimeout = () => {};
        connectDirect({ events: ['motion', 'presence'] });
        context.syncMonitorPresence();
        return {
            ...demo, ...monitor, breathing,
            filtered: () => breathing.strokes.find(s => s.color === '--ok')?.path,
            send: (stamp, wave, overrides = {}) => context.ingestDirectEvent('presence', {
                timestamp_ms: stamp >>> 0, state: 'ON', rates: [30], wave, ...overrides,
            }),
        };
    }

    function openBreathing(session, fullscreen = false) {
        const { context, element } = session;
        const node = name => element('.js-breathing-' + name);
        const stage = node('stage');
        const button = node('fullscreen');
        const doc = context.document;
        doc.addEventListener = (name, handler) => { doc[name] = handler; };
        if (fullscreen) {
            stage.requestFullscreen = () => { doc.fullscreenElement = stage; doc.fullscreenchange(); };
            doc.exitFullscreen = () => { doc.fullscreenElement = null; doc.fullscreenchange(); };
        }
        button.setAttribute = (name, value) => { button[name] = value; };
        node('orb').style = {};
        recordPresenceCanvas(node('chart'));
        context.getComputedStyle = () => ({ getPropertyValue: name => name });
        runSiteScript('docs/web/assets/js/breathing-tool.js', context);
        context.window.breathingUpdate = context.breathingUpdate;
        vm.runInContext("route = 'tool-breathing'", context);
        context.breathingInit();
        context.breathingResize();
        return node;
    }

    it('reuses the Breathing demo countdown, signal, and simulation controls across tools', () => {
        const demo = loadDemoMonitor();
        const { context } = demo;
        const node = openBreathing(demo);
        demo.nextReading();
        assert.equal(node('stage').dataset.signal, 'warming');
        assert.equal(Number(node('value').textContent), 30);
        assert.equal(node('chart').hidden, true);
        assert.equal(node('fullscreen').hidden, true);
        assert.equal(node('demo').hidden, false);
        node('demo').listeners.click();
        assert.equal(demo.presenceState(), 'ON');
        assert.equal(node('chart').hidden, false);
        assert.equal(node('stage').dataset.signal, 'live');
        assert.deepEqual(node('value').textContent.match(/[\d.]+/g).map(Number), demo.rates());
        node('demo').listeners.click();
        assert.equal(node('stage').dataset.signal, 'idle');
        assert.equal(node('orb').style.transform, '');
        context.breathingStop();
        vm.runInContext("route = 'tool-monitor'", context);
        context.updateDemoPresence(true);
        assert.equal(node('stage').hidden, true);
        vm.runInContext("route = 'tool-breathing'", context);
        context.breathingResize();
        assert.equal(node('stage').hidden, false);
        assert.equal(node('stage').dataset.signal, 'live');
    });

    it('uses only filtered samples for the Breathing sphere and respects device capabilities', () => {
        const session = presenceChartSession();
        const { context, send } = session;
        const node = openBreathing(session);
        assert.equal(node('demo').hidden, true);
        send(1000, 0.6, { score: 3, rates: [14.5] });
        assert.equal(Number(node('value').textContent), 14.5);
        assert.equal(node('orb').style.transform, '');
        assert.equal(node('chart').hidden, true);
        send(1500, 0.6, { score: 3, wave_filtered: -0.5, rates: [] });
        const first = node('orb').style.transform;
        assert.ok(first);
        assert.equal(node('chart').hidden, false);
        send(2000, 0.6, { score: 3, wave_filtered: 0.5 });
        assert.notEqual(node('orb').style.transform, first);
        send(2500, null, { state: 'OFF' });
        assert.equal(node('orb').style.transform, '');
        assert.equal(node('chart').hidden, false); // Earlier samples remain on the time axis.
        send(3000, null, { state: null, warmup_s: 1 });
        assert.equal(node('chart').hidden, true);
        assert.equal(Number(node('value').textContent), 1);
        context.resetMonitorPresence(true);
        assert.equal(node('stage').dataset.signal, 'idle');
        for (const events of [undefined, ['motion'], 'presence', {}]) {
            session.connectDirect({ events });
            context.breathingResize();
            assert.equal(node('stage').hidden, true);
            assert.equal(node('unavailable').hidden, false);
        }
    });

    it('releases Breathing full screen on exit and handles a denied request', async () => {
        const session = loadDemoMonitor();
        const { context } = session;
        const node = openBreathing(session, true);
        const button = node('fullscreen');
        assert.equal(button.hidden, false);
        await button.listeners.click();
        assert.equal(button['aria-pressed'], 'true');
        context.breathingStop();
        assert.equal(button['aria-pressed'], 'false');
        assert.equal(node('stage').hidden, true);
        context.breathingResize();
        let notices = 0;
        context.toast = () => { notices++; };
        node('stage').requestFullscreen = async () => { throw new Error('denied'); };
        await button.listeners.click();
        assert.equal(notices, 1);
        assert.equal(button['aria-pressed'], 'false');
    });

    it('shares and clears Direct measurements when the monitor page is absent', () => {
        const { context, send } = presenceChartSession();
        context.$ = () => null;
        let signal;
        context.window.breathingUpdate = next => { signal = next; };
        send(1000, 0.1, { score: 3, wave_filtered: -0.5, rates: [0, 8, 24, 36, 100] });
        assert.deepEqual(Array.from(signal.rates), [8, 24]);
        assert.equal(signal.points.at(-1).filtered, -0.5);
        assert.equal(signal.stamp, context.getPresenceSignal().stamp);
        send(500, null, { state: 'OFF' });
        assert.equal(signal.state, 'ON');
        send(1500, null, { state: null, warmup_s: 30 });
        assert.equal(signal.warmup, 30);
        assert.equal(signal.points.length, 0);
        assert.equal(signal.rates.length, 0);
        context.resetMonitorPresence();
        assert.equal(signal, null);
    });

    it('keeps motion-only charts advancing across MicroPython tick wrap and missing timestamps', () => {
        for (const capabilities of [{ events: ['motion'] }, {}]) {
            const demo = loadDemoMonitor();
            const { score, bands } = attachMonitorCanvas(demo);
            demo.connectDirect(capabilities);
            demo.context.syncMonitorPresence();
            const stamps = [2 ** 30 - 250, 0, 250, undefined];
            const times = stamps.map((_, i) => i * 250);
            stamps.forEach((stamp, i) => demo.receiveMotionAt(times[i], stamp));
            assert.deepEqual(demo.chartTimes(), times);
            assert.equal(score().length, times.length);
            assert.equal(bands().length, 0);
            assert.equal(demo.element('.js-mon-presence').hidden, true);
        }
    });

    it('shares one time axis between motion and the presence verdict across device clock wrap', () => {
        assert.equal(toolContent.monitor.match(/<canvas\b/g).length, 1);
        assert.match(toolContent.monitor, /<canvas[^>]*\bjs-mon-chart\b[^>]*aria-describedby="motion-chart-note"/);
        assert.match(toolContent.monitor, /class="js-mon-presence-details" hidden>\s*<div class="mon-legend">/);
        const { context, send, bands, ticks, threshold, score, filtered, presenceState, xAtAge } = presenceChartSession();
        const motion = (stamp, value) => context.ingestDirectEvent('motion', {
            timestamp_ms: stamp >>> 0, state: value > 0.5 ? 'motion' : 'idle', score: value,
        });
        // Events can arrive in a burst, with the presence stream lagging behind motion.
        motion(-1000, 0.1);
        motion(-500, 0.8);
        motion(0, 0.2);
        send(-1000, null, { state: 'OFF', score: 30 });
        send(-500, -1, { score: 0.1, wave_filtered: -0.5 });
        send(0, 1, { score: 0.1, wave_filtered: 0.5 });
        assert.equal(presenceState(), 'ON');
        assert.ok(filtered()[0][1] > filtered()[1][1]);
        motion(500, 0.1);
        send(500, null, { state: 'OFF', score: 30 });
        assert.equal(presenceState(), 'OFF');
        assert.deepEqual(score().map(([x]) => x), [1500, 1000, 500, 0].map(xAtAge));
        assert.deepEqual(threshold().map(([x]) => x), score().map(([x]) => x));
        assert.equal(bands().length, 1);
        const [band] = bands();
        assert.equal(band.x, score()[1][0]);
        assert.equal(band.x + band.w, score().at(-1)[0]);
        assert.ok(ticks.length && ticks.every(tick => tick.y < band.y));
        assert.ok(score().every(([, y]) => y < band.y));
        assert.equal(filtered().length, 2);
        send(61500, null, { state: 'OFF', score: 1 });
        assert.equal(bands().length, 0);
        assert.equal(filtered(), undefined);
    });

    it('marks isolated presence reports without bridging lost samples or drawing an extra score', () => {
        const { send, score, threshold, filtered, bands, breathing, xAtAge } = presenceChartSession();
        for (const stamp of [0, 1000, 2000, 3000]) {
            send(stamp, 0.1, { score: 3, wave_filtered: -0.2 });
        }
        assert.equal(score(), undefined);
        assert.equal(threshold(), undefined);
        assert.ok(filtered().every(([, , op]) => op === 'move'));
        for (const dots of [bands(), breathing.markers]) {
            assert.equal(dots.length, 4);
            for (const [i, dot] of dots.entries()) {
                const sampleX = xAtAge(3000 - i * 1000);
                assert.ok(dot.x <= sampleX && sampleX <= dot.x + dot.w);
                if (i) assert.ok(dots[i - 1].x + dots[i - 1].w < dot.x);
            }
        }
    });

    it('breaks the band on unknowns, replaces duplicate verdicts, and honors sparse heartbeats', () => {
        const { send, bands, presenceState, xAtAge } = presenceChartSession();
        send(0, null, { score: null });
        send(5000, null, { score: null });
        assert.equal(bands()[0].w, xAtAge(0) - xAtAge(5000));
        send(5500, null, { state: null });
        assert.equal(presenceState(), null);
        send(6500, null, { state: 'OFF', score: 5 });
        assert.equal(bands().length, 1);
        send(6500, null, { state: 'ON', score: 0 });
        send(7000, 0, { score: 0 });
        assert.equal(bands().length, 2);
        assert.equal(bands()[0].x + bands()[0].w, xAtAge(1500));
        assert.equal(bands()[1].x, xAtAge(500));
        send(7000, null, { state: 'OFF' });
        send(6500, null, { state: 'ON' });
        assert.equal(presenceState(), 'OFF');
        assert.equal(bands().length, 2);
    });

    it('plots only the filtered waveform across clock wrap and leaves missing data disconnected', () => {
        const { send, breathing, filtered, bands } = presenceChartSession();
        send(2 ** 32 - 500, -1, { wave_filtered: 1 });
        send(0, 1, { wave_filtered: -1 });
        assert.ok(bands().length);
        const wave = filtered();
        assert.ok(wave[0][1] < wave[1][1]);
        assert.equal(wave[1][0] - wave[0][0], breathing.chart.width * 500 / 60000);
        send(500, 0);
        send(1000, 0.1, { wave_filtered: 1.5 });
        send(1500, 0.2, { wave_filtered: 0 });
        send(2000, 0.3, { wave_filtered: -0.5 });
        assert.deepEqual(breathing.paths.filter(path => path.length > 2), [filtered()]);
        assert.deepEqual(filtered().map(point => point[2]), ['move', 'line', 'move', 'line']);
        send(3000, 0.1, { wave_filtered: 0.2 });
        assert.ok(bands().length);
        assert.equal(filtered().at(-1)[2], 'move');
    });

    it('keeps older devices’ state and rates usable without a score or filtered waveform', () => {
        const { send, bands, filtered, presenceState, rates, xAtAge } = presenceChartSession();
        for (let i = 0; i < 61; i++) send(i * 500, Math.cos(i * Math.PI / 5));
        assert.equal(presenceState(), 'ON');
        assert.deepEqual(rates(), [30]);
        assert.equal(bands()[0].x, xAtAge(30000));
        send(30500, 0.1, { score: 3 });
        assert.equal(bands().length, 1);
        assert.equal(bands()[0].x, xAtAge(30500));
        assert.equal(filtered(), undefined);
    });

    it('shows early occupancy without reusing measurements from a previous signal window', () => {
        const { send, bands, element, presenceState, rates, filtered } = presenceChartSession();
        const warmup = element('.js-mon-presence-warmup');
        send(30000, 0.1, { score: 3, wave_filtered: 0.1 });
        assert.deepEqual(rates(), [30]);
        assert.equal(filtered().length, 1);
        assert.equal(bands().length, 1);
        send(30500, 0.1, { warmup_s: 25, score: null, wave_filtered: 0.1 });
        assert.equal(presenceState(), 'ON');
        assert.equal(warmup.hidden, false);
        assert.equal(element('.js-mon-presence-progress').value, 5);
        assert.equal(bands().length, 1);
        assert.deepEqual(rates(), []);
        assert.equal(filtered(), undefined);
        send(31000, null, { score: null });
        assert.equal(presenceState(), 'ON');
        assert.equal(warmup.hidden, true);
        assert.equal(bands().length, 1);
        assert.deepEqual(rates(), []);
        send(55500, 0.1, { score: 0.5 });
        assert.equal(presenceState(), 'ON');
        assert.equal(bands().length, 2);
        assert.deepEqual(rates(), [30]);
    });

    it('simulates motion during signal warm-up without fabricating a score or breathing rate', () => {
        const demo = loadDemoMonitor();
        const { bands } = attachMonitorCanvas(demo);
        demo.simulateMotion();
        for (let i = 0; i < 20; i++) demo.nextReading();
        assert.equal(demo.presenceState(), 'ON');
        assert.equal(demo.element('.js-mon-presence-progress').value, 5);
        assert.equal(bands().length, 1);
        assert.equal(demo.context.getPresenceSignal().points.length, 0);
        assert.deepEqual(demo.rates(), []);
    });

    it('simulates stationary presence after 30 seconds with a bounded trace independent of motion', () => {
        const demo = loadDemoMonitor();
        const { element, context, state } = demo;
        const { bands } = attachMonitorCanvas(demo);
        const progress = element('.js-mon-presence-progress');
        assert.deepEqual(demo.rates(), []);
        assert.equal(element('.js-mon-presence').hidden, false);
        assert.equal(progress.max, 30);
        assert.equal(progress.value, 0);
        for (let i = 0; i < 119; i++) demo.nextReading();
        assert.equal(progress.value, 29);
        assert.equal(bands().length, 0);
        demo.nextReading();
        assert.equal(state.motion, false);
        assert.equal(bands().length, 1);
        assert.deepEqual(demo.rates(), [12, 18]);
        assert.equal(demo.presenceState(), 'ON');
        demo.simulateMotion();
        for (let i = 0; i < 6; i++) demo.nextReading();
        assert.equal(state.motion, true);
        assert.equal(demo.presenceState(), 'ON');
        assert.equal(bands().length, 1);
        vm.runInContext("route = 'tool-theremin'", context);
        for (let i = 0; i < 260; i++) demo.nextReading();
        vm.runInContext("route = 'tool-monitor'", context);
        demo.nextReading();
        const { points } = context.getPresenceSignal();
        assert.equal(points.length, 121);
        assert.equal(points.at(-1).stamp - points[0].stamp, 60000);
        assert.ok(points.every((p, i) => i === 0 || p.stamp - points[i - 1].stamp === 500));
        assert.ok(points.every(p => Number.isFinite(p.filtered) && Math.abs(p.filtered) <= 1));
        assert.ok(points.some(p => p.filtered !== points[0].filtered));
        assert.equal(bands().length, 1);
        element('.js-simulate-presence').listeners.click();
        assert.equal(bands().length, 0);
        const latest = context.getPresenceSignal().points.at(-1);
        assert.equal(demo.presenceState(), 'OFF');
        assert.equal(latest.filtered, null);
    });

    it('skips demo warm-up, switches room state, and isolates the next session', () => {
        const demo = loadDemoMonitor();
        const { context, element, connect, connectDirect, nextReading, presenceState, rates } = demo;
        const toggle = element('.js-simulate-presence').listeners.click;
        const { chart, bands, xAtAge } = attachMonitorCanvas(demo);
        assert.deepEqual(rates(), []);
        toggle();
        assert.equal(bands().length, 1);
        assert.ok(bands()[0].x >= chart.width - 2, 'Seeding Breathing must not backfill presence');
        assert.deepEqual(rates(), [12, 18]);
        context.ingestDirectEvent('presence', { state: 'OFF', score: 0, timestamp_ms: 500 });
        assert.equal(bands().length, 1);
        assert.equal(presenceState(), 'ON');
        toggle();
        assert.equal(bands().length, 0);
        assert.deepEqual(rates(), []);
        assert.equal(presenceState(), 'OFF');
        toggle();
        nextReading();
        nextReading();
        assert.equal(bands().length, 1);
        demo.feedAt(905, 0.1);
        toggle();
        assert.equal(presenceState(), 'OFF');
        assert.ok(Math.abs(bands()[0].x + bands()[0].w - xAtAge(405)) < 1e-9);
        connect();
        assert.equal(presenceState(), null);
        assert.equal(bands().length, 0);
        assert.deepEqual(rates(), []);
        assert.equal(element('.js-mon-presence-progress').value, 0);
        connectDirect({ events: ['motion'] });
        context.syncMonitorPresence();
        toggle();
        assert.equal(element('.js-mon-presence').hidden, true);
    });

    it('gates experimental presence on Direct events and draws timestamped samples independently of motion', () => {
        const { context, element, chart, bands, connectDirect, chartTimes, presenceState, rates, filtered } = presenceChartSession();
        const panel = element('.js-mon-presence');
        const state = element('.js-mon-presence-state');
        const send = (timestamp_ms, wave, overrides = {}) => context.ingestDirectEvent('presence', {
            timestamp_ms, state: 'ON', score: 3.25, rates: [12, 17.5], wave, wave_filtered: wave, ...overrides
        });
        panel.hidden = true;
        connectDirect({ events: ['motion'], features: { presence: true } });
        send(1000, 0.1);
        assert.equal(panel.hidden, true);
        assert.equal(element('.js-mon-presence-details').hidden, true);
        assert.equal(element('.js-mon-presence-caption').hidden, true);
        assert.equal(element('.js-simulate-presence').hidden, true);
        connectDirect({ events: ['motion', 'presence'] });
        context.syncMonitorPresence();
        const unknown = state.textContent;
        assert.deepEqual(rates(), []);
        assert.equal(panel.hidden, false);
        assert.equal(element('.js-mon-presence-details').hidden, false);
        assert.equal(element('.js-mon-presence-caption').hidden, false);
        assert.equal(bands().length, 0);
        send(0xffffffff - 249, -1);
        assert.notEqual(state.textContent, unknown);
        assert.equal(presenceState(), 'ON');
        assert.deepEqual(rates(), [12, 17.5]);
        send(250, 1);
        const trace = filtered();
        assert.equal(bands().length, 1);
        assert.equal(trace.length, 2);
        assert.equal(trace[1][0] - trace[0][0], chart.width * 500 / 60000);
        assert.ok(trace[0][1] > trace[1][1]);
        assert.deepEqual(chartTimes(), []);
        send(250, 0, { rates: [] });
        assert.equal(filtered().length, 2);
        assert.deepEqual(rates(), []);
        send(200, 1, { state: 'OFF' });
        assert.equal(bands().length, 1);
        chart.getBoundingClientRect = () => ({ width: 300 });
        context.monitorResizeChart();
        assert.equal(chart.width, 300);
        assert.equal(bands()[0].w, 300 * 500 / 60000);
        send(1250, 0);
        assert.equal(bands().length, 2);
        send(1750, 0.5);
        assert.deepEqual(filtered().map(point => point[2]), ['move', 'line', 'move', 'line']);
        send(2250, null, { state: 'OFF', score: 0 });
        assert.equal(bands().length, 2);
        assert.equal(filtered().length, 4);
        assert.deepEqual(rates(), []);
        assert.equal(presenceState(), 'OFF');
        assert.notEqual(state.textContent, unknown);
        send(2750, null, { state: null, score: null });
        assert.equal(bands().length, 2);
        assert.equal(filtered(), undefined);
        assert.equal(state.textContent, unknown);
        assert.equal(presenceState(), null);
        assert.deepEqual(rates(), []);
        context.resetMonitorLiveView();
        assert.equal(panel.hidden, true);
    });

    it('shows only device-reported seconds while collecting a new presence window', () => {
        const { context, element, connectDirect } = loadDemoMonitor();
        const warmup = element('.js-mon-presence-warmup');
        const remaining = element('.js-mon-presence-countdown');
        const progress = element('.js-mon-presence-progress');
        const note = element('.js-mon-presence-note');
        let expire;
        context.setTimeout = callback => { expire = callback; return 1; };
        context.clearTimeout = () => {};
        connectDirect({ events: ['presence'] });
        context.syncMonitorPresence();
        assert.equal(warmup.hidden, true);
        const send = (timestamp_ms, warmup_s, state = null) =>
            context.ingestDirectEvent('presence', { timestamp_ms, state, warmup_s });
        for (const [stamp, seconds] of [[1000, 30], [2000, 29], [5000, 26], [6000, 30]]) {
            send(stamp, seconds);
            assert.equal(warmup.hidden, false);
            assert.equal(Number.parseInt(remaining.textContent, 10), seconds);
            assert.equal(progress.max, 30);
            assert.equal(progress.value, 30 - seconds);
            assert.equal(note.hidden, true);
        }
        send(5500, 25);
        assert.equal(progress.value, 0);
        for (const value of [undefined, null, 0, -1, 31, 1.5, '20']) {
            send(7000, 15);
            send(7000, value);
            assert.equal(warmup.hidden, true);
            assert.equal(remaining.textContent, '');
            assert.equal(note.hidden, false);
        }
        send(8000, 1, 'OFF');
        assert.equal(warmup.hidden, true);
        send(9000, 20);
        expire();
        assert.equal(warmup.hidden, true);
        assert.equal(note.hidden, true);
        assert.equal(context.getPresenceSignal().warmup, undefined);
        send(10000, 25);
        context.resetMonitorPresence(true);
        assert.equal(warmup.hidden, true);
        assert.equal(progress.value, 0);
    });

    it('clears stale presence on silence, disconnect, replacement, and unsupported clients', () => {
        const demo = loadDemoMonitor();
        const { context, element, connectDirect, presenceState, rates } = demo;
        const panel = element('.js-mon-presence');
        const { bands } = attachMonitorCanvas(demo);
        const state = element('.js-mon-presence-state');
        let expire;
        context.setTimeout = callback => { expire = callback; return 1; };
        context.clearTimeout = () => {};
        const capabilities = { events: ['presence'] };
        const frame = { timestamp_ms: 500, state: 'ON', score: 7.89, rates: [17.3], wave: 0.1 };
        connectDirect(capabilities);
        context.syncMonitorPresence();
        assert.deepEqual(rates(), []);
        const warmingUp = state.textContent;
        context.ingestDirectEvent('presence', frame);
        assert.deepEqual(rates(), [17.3]);
        assert.equal(bands().length, 1);
        expire();
        assert.equal(bands().length, 0);
        assert.equal(presenceState(), null);
        assert.deepEqual(rates(), []);
        assert.notEqual(state.textContent, warmingUp);
        context.ingestDirectEvent('presence', frame);
        const old = expire;
        context.resetMonitorPresence(true);
        assert.equal(presenceState(), null);
        assert.deepEqual(rates(), []);
        assert.equal(bands().length, 0);
        assert.notEqual(state.textContent, warmingUp);
        connectDirect(capabilities);
        context.ingestDirectEvent('presence', { ...frame, rates: [-1, null, 36.1], wave: 2, score: null });
        old();
        assert.equal(presenceState(), 'ON');
        assert.deepEqual(rates(), []);
        assert.equal(bands().length, 1);
        connectDirect({ events: [] });
        context.syncMonitorPresence();
        assert.equal(panel.hidden, true);
        assert.equal(presenceState(), null);
    });

    it('shows the latest motion score, plots its threshold, and clears both on reset', () => {
        const { context, element, feedAt, state, chartTimes } = loadDemoMonitor();
        const score = element('.js-mon-move');
        context.resetMonitorLiveView();
        const missing = score.textContent;
        for (const [time, value, limit] of [[0, 0.75, 0.5], [1000, 0, 0.25]]) {
            state.threshold = limit;
            const point = feedAt(time, value);
            assert.equal(Number(score.textContent), point.m);
            assert.equal(point.t, limit);
        }
        context.resetMonitorLiveView();
        assert.equal(score.textContent, missing);
        assert.deepEqual(chartTimes(), []);
    });

    it('coalesces repaints, plots motion bands with the threshold, and clears all traces on reset', () => {
        const { context, feedAt, state, chartTimes } = loadDemoMonitor();
        const calls = [], paths = [], labels = [], frames = new Map();
        const ctx = {
            clearRect(...bounds) { calls.push(bounds); },
            fillRect(...bounds) { calls.push(bounds); },
            fillText(_text, x, y) { labels.push([x, y]); },
            beginPath() { paths.push([]); },
            moveTo(x, y) { paths.at(-1).push([x, y]); },
            lineTo(x, y) { paths.at(-1).push([x, y]); },
            stroke() {}, setLineDash() {},
        };
        let width = 300;
        const canvas = { width: 0, height: 100, tabIndex: -1, getContext: () => ctx, getBoundingClientRect: () => ({ width }) };
        const lookup = context.$;
        context.$ = selector => selector === '.js-mon-chart' ? canvas : lookup(selector);
        context.getComputedStyle = () => ({ getPropertyValue: () => '' });
        context.requestAnimationFrame = fn => { frames.set(1, fn); return 1; };
        context.cancelAnimationFrame = id => frames.delete(id);
        context.monitorResetChart();
        context.monitorResizeChart();
        state.threshold = 0.5;
        for (const [time, score] of [[0, 0.1], [10000, 0.6], [20000, 0.8], [30000, 0.1], [60000, 1]]) {
            feedAt(time, score);
        }
        assert.equal(frames.size, 1);
        calls.length = 0;
        frames.get(1)();
        frames.clear();
        const [, completed, ongoing] = calls;
        assert.equal(completed[0], canvas.width / 6);
        assert.equal(completed[2], canvas.width / 3);
        assert.equal(ongoing[0], canvas.width);
        assert.ok(ongoing[2] > 0);
        const [threshold, values] = paths.slice(-2);
        assert.equal(new Set(threshold.map(([, y]) => y)).size, 1);
        assert.deepEqual(values.map(([x]) => x), threshold.map(([x]) => x));
        assert.ok(values[0][1] > threshold[0][1] && values[1][1] < threshold[1][1]);
        const narrow = labels.length;
        labels.length = 0;
        width = 700.4;
        context.monitorResizeChart();
        assert.equal(canvas.width, 700);
        assert.ok(labels.length > narrow);
        assert.ok(labels.flat().every(Number.isFinite));
        const count = calls.length;
        context.monitorResizeChart();
        assert.equal(calls.length, count);
        feedAt(61000, 0.1);
        assert.equal(chartTimes()[0], 10000);
        context.resetMonitorLiveView();
        assert.equal(frames.size, 0);
        assert.deepEqual(chartTimes(), []);
        assert.deepEqual(calls.at(-1), [0, 0, canvas.width, canvas.height]);
        assert.equal(state.motion, false);
        assert.equal(state.movement, 0);
    });

    it('tracks readiness once, resets the session, and stops publishing diagnostics after disconnect', () => {
        const { context, feedAt } = loadDemoMonitor();
        const events = [];
        Object.assign(context, {
            track(name, data) { events.push([name, data]); return true; },
            renderConnection() {}, clearInterval() {}, clearTimeout() {}, syncSensingControls() {},
        });
        vm.runInContext("Object.assign(monitor, { inputMode: 'demo', connectedAt: 100, readyState: '', readyTracked: false })", context);
        feedAt(300, 0.5);
        context.markMonitorReady('telemetry');
        context.markMonitorReady('diagnostics');
        feedAt(2100, 0.5);
        context.monitorStopAll('page_exit');
        context.markMonitorReady('diagnostics');
        context.monitorStopAll();
        assert.deepEqual(events.map(([name]) => name), ['tool_ready', 'tool_disconnect']);
        assert.equal(events[0][1].latency_ms, 200);
        assert.equal(events[1][1].duration_seconds, 2);
        assert.equal(events[1][1].reason, 'page_exit');
    });

    it('routes transport choices, demo traffic, and detector updates through the active connection', async () => {
        const { context, element, connectDirect } = loadDemoMonitor();
        const actions = [];
        context.document.querySelector = () => ({ select: mode => actions.push(mode) });
        context.setDeviceView = view => actions.push(view);
        context.renderConnection = () => actions.push('render');
        context.selectMonitorTransport('direct');
        element('.js-device-edit-connectivity').listeners.click();
        assert.deepEqual(actions, ['direct', 'connectivity', 'render']);
        const change = (id, value) => {
            element(id).value = value;
            element(id).listeners.change();
        };
        change('sense-generator-mode', 'ping');
        assert.equal(vm.runInContext('demoSysinfoSnapshot.traffic_mode', context), 'ping');
        change('sense-sample-spacing', 'distinct');
        assert.equal(vm.runInContext('demoSysinfoSnapshot.csi_sample_spacing', context), 'distinct');
        context.setTimeout = callback => { callback(); return 1; };
        await element('sense-raw-target-refresh').listeners.click();
        const options = element('sense-raw-target').options;
        assert.ok(options.some(option => option.dataset.discovered === 'true'));
        connectDirect({});
        const requests = [];
        context.testClient.request = async (method, resource, fields) => {
            requests.push([method, resource, { ...fields }]);
            return {};
        };
        change('sense-detector', 'mvs');
        change('sense-generator-mode', 'dns');
        assert.deepEqual(requests, [
            ['patch', 'sensing', { detector: 'mvs' }],
            ['patch', 'sensing', { traffic_generator_mode: 'dns' }],
        ]);
    });

    it('routes each diagnostic report button to its own action', () => {
        const { context, element } = loadDemoMonitor();
        const actions = [];
        for (const action of ['Start', 'Copy', 'Download', 'Cancel']) {
            context['monitor' + action + 'DiagnosticReport'] = () => actions.push(action);
        }
        for (const control of ['start', 'cancel', 'start', 'copy', 'download']) {
            element('.js-mon-report-' + control).listeners.click();
        }
        assert.deepEqual(actions, ['Start', 'Cancel', 'Start', 'Copy', 'Download']);
    });

    it('prevents overlapping calibrations, clears busy state on timeout, and reports write failures', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { context, run } = runtime;
        const actions = [], requests = [];
        const button = { dataset: {}, setAttribute(key, value) { this[key] = value; } };
        const errors = [];
        context.console = { warn: (_message, error) => errors.push(error) };
        context.$ = selector => selector === '.js-sense-recalibrate' ? button : null;
        context.syncSensingControls = () => {};
        context.track = (name, data) => actions.push([name, data.result, data.error_type]);
        context.errorType = error => error.name;
        const client = { connected: true, request: async (method, resource) => {
            requests.push([method, resource]);
            return {};
        } };
        run("conn.mode = 'demo'");
        await context.beginCalibration();
        assert.equal(button['aria-busy'], undefined);
        runtime.setClient(client);
        await Promise.all([context.beginCalibration(), context.beginCalibration()]);
        assert.deepEqual(requests, [['post', 'sensing/calibrations']]);
        assert.equal(button['aria-busy'], 'true');
        await runtime.nextTimer();
        assert.equal(button['aria-busy'], 'false');
        client.request = async () => { throw new RangeError(); };
        await context.beginCalibration();
        assert.equal(button['aria-busy'], 'false');
        await context.runSensingCommand({ command: 'update_sensing', detector: 'mvs' });
        assert.deepEqual(errors.map(error => error.name), ['RangeError', 'RangeError']);
        assert.deepEqual(actions, [
            ['sensing_change', 'accepted', undefined],
            ['sensing_change', 'failure', 'RangeError'],
            ['sensing_change', 'failure', 'RangeError'],
        ]);
    });

    it('serializes diagnostics polling and recovers after a failed read without creating extra timers', async () => {
        const runtime = loadDeviceHttpRuntime();
        const { context, panel, run, timers } = runtime;
        const status = {};
        const lookup = context.$;
        context.$ = selector => selector === '.js-mon-diag-status' ? status : lookup(selector);
        let reject, requests = 0;
        const client = { connected: true, request: () => {
            requests++;
            return new Promise((_resolve, fail) => { reject = fail; });
        } };
        runtime.setClient(client);
        run("route = 'tool-monitor'");
        context.syncDiagnosticsPolling();
        context.syncDiagnosticsPolling();
        await context.monitorRequestStats();
        assert.equal(requests, 1);
        assert.equal(timers.size, 1);
        reject(new Error('offline'));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(status.hidden, false);
        client.request = async () => ({ csi_occupancy: 0.81 });
        await runtime.nextTimer();
        assert.equal(status.hidden, true);
        client.connected = false;
        await context.monitorRequestStats();
        await assert.rejects(context.monitorPublishCommand({ command: 'read_diagnostics' }));
        panel.open = false;
        await runtime.nextTimer();
        assert.equal(timers.size, 0);
    });
});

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

    it('supports pointer input on both demo surfaces and a motion button in Theremin', () => {
        assert.match(toolContent.monitor, /<canvas\b[^>]*\bdata-demo-motion\b/);
        assert.match(toolContent.theremin, /<button\b[^>]*type="button"[^>]*\bjs-simulate-motion\b[^>]*>/);
        assert.match(toolContent.theremin, /<div\b[^>]*\bdata-demo-motion\b/);
    });

    it('simulates a finite pulse from the focused demo chart using the normal threshold and reading counts', () => {
        const demo = loadDemoMonitor();
        const chart = demo.element('.js-mon-chart');
        assert.equal(chart.tabIndex, 0);
        const keydown = (key, repeat = false) => {
            let prevented = false;
            chart.listeners.keydown({ key, repeat, preventDefault() { prevented = true; } });
            return prevented;
        };
        assert.equal(keydown('Tab'), false);
        assert.equal(keydown('Enter', true), true);
        assert.equal(demo.nextReading().on, false);
        const onHits = 12;
        const offHits = 2;
        demo.setHits(onHits, offHits);
        assert.equal(keydown(' '), true);
        const readings = Array.from({ length: 32 }, () => demo.nextReading());
        const rise = readings.findIndex(p => p.m >= p.t);
        const fall = readings.findIndex((p, i) => i > rise && p.m < p.t);
        assert.ok(rise >= 0 && fall >= rise + onHits);
        assert.equal(readings.findIndex(p => p.on), rise + onHits - 1);
        assert.equal(readings.findIndex((p, i) => i >= fall && !p.on), fall + offHits - 1);
        assert.equal(demo.state.motion, false);

        assert.equal(keydown('Enter'), true);
        assert.ok(demo.nextReading().m > 0.1);
        demo.connect();
        assert.ok(Array.from({ length: onHits }, () => demo.nextReading()).every(p => p.m < p.t));
        demo.connectDirect({ events: ['motion'] });
        demo.context.syncMonitorPresence();
        assert.equal(chart.tabIndex, -1);
        assert.equal(keydown(' '), false);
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
                $$: () => [], monitor: {}, browserSupport: {},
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
                applySysinfo() {}, monitorResetChart() {}, updateDemoPresence() {},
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
            getElementById: () => null,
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

    it('reads erased flash over a USB link that loses bytes in larger blocks', async () => {
        const context = loadFlashRuntime({ console: { info() {}, warn() {} } });
        const fixture = flashReadFixture((_address, length) => new Uint8Array(length).fill(0xff));
        const readPacket = fixture.transport.read;
        // Native USB in Chrome on macOS lost bytes in 1024-byte blocks, and none in 128-byte blocks.
        fixture.transport.read = async () => {
            const packet = await readPacket();
            return packet.length > 128 ? packet.slice(1) : packet;
        };
        const bytes = await context.flashReadFirmwareBytes(fixture.loader, 0x8000, 0xC00, 'test');
        assert.equal(bytes.length, 0xC00);
        assert.ok(bytes.every(byte => byte === 0xff));
    });

    it('reads metadata in bounded blocks with cumulative ACKs and rejects truncated frames before ACK', async () => {
        const context = loadFlashRuntime({ console: { info() {}, warn() {} } });
        const blockSize = vm.runInContext('FLASH_METADATA_BLOCK_SIZE', context);
        const size = blockSize * 2 + blockSize / 4;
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
        const factory = flashFactoryImage();
        const parts = core.preservedParts({ factory, update: null }, flashS3Rom);
        assert.deepEqual(Array.from(parts, (part) => part.address), [0, 0x8000, 0xE000, 0x20000]);
        assert.deepEqual(Array.from(parts, (part) => part.data.length), [32, 0xC00, 0x2000, 0x10000]);
        // A signed app has padding and a signature after the ESP image checksum.
        // Both factory-only and application-only updates must preserve that tail.
        factory[0x21000] = 0xE7;
        factory[0x21FFF] = 0x42;
        assert.equal(core.preservedParts({ factory, update: null }, flashS3Rom).at(-1).data[0x1000], 0xE7);
        const signedApp = factory.slice(0x20000, 0x22000);
        const signedPart = core.preservedParts({ factory, update: signedApp }, flashS3Rom).at(-1);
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
