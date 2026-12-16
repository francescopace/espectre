/*
 * ESPectre - Home Assistant traffic generator panel contracts
 *
 * Copyright 2026 Francesco Pace <francescopace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = readFileSync(new URL('../../tools/home_assistant_addon/static/panel.js', import.meta.url), 'utf8');

class Element {
    listeners = {};
    textContent = '';
    classList = { toggle() {} };
    addEventListener(name, callback) { this.listeners[name] = callback; }
    dispatch(name) { this.listeners[name]?.({ target: this }); }
}

function fixture() {
    const elements = new Map();
    const document = Object.assign(new Element(), {
        hidden: false,
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, new Element());
            return elements.get(id);
        },
    });
    const window = new Element(), timers = new Map(), calls = [], sockets = [];
    const devices = [{id: 'sensor-a', fields: {accepted: {value: 99.5}}}];
    const samples = [];
    window.espectreManager = {samples: rows => samples.push(rows), offline: () => samples.push([])};
    let now = 0, timerId = 0, hold = null, fail = false;
    const generator = () => ({running: true, has_recipients: true});
    class Socket {
        constructor(url) {
            assert.equal(url.href, 'ws://test/ingress/api/stream');
            sockets.push(this);
            setImmediate(() => { if (!this.closed) this.onopen?.(); });
        }
        send(data) {
            assert.deepEqual(JSON.parse(data), { csrf: 'test-csrf' });
            this.push();
        }
        push(payload = { devices }) {
            if (!this.closed) this.onmessage?.({ data: JSON.stringify({ generator: generator(), ...payload }) });
        }
        close() { this.closed = true; this.onclose?.(); }
    }
    const context = vm.createContext({
        document, window, URL, AbortSignal, WebSocket: Socket, location: { pathname: '/ingress/', origin: 'http://test' },
        performance: { now: () => now },
        setTimeout(callback, delay) { timers.set(++timerId, { callback, at: now + delay }); return timerId; },
        clearTimeout: id => timers.delete(id),
        async fetch(url, options) {
            const body = options.body && JSON.parse(options.body);
            calls.push({ path: url.pathname, body, headers: options.headers });
            if (hold) { const wait = hold; hold = null; await wait; }
            if (fail === true || (body && body.action === fail)) { fail = false; throw new Error('offline'); }
            if (typeof fail === 'number') { const status = fail; fail = false; return { ok: false, status, headers: new Map() }; }
            assert.equal(url.pathname, '/ingress/api/status');
            return {ok: true, json: async () => ({csrf: 'test-csrf', generator: generator()})};
        },
    });
    vm.runInContext(source, context);
    const flush = () => new Promise(resolve => setImmediate(resolve));
    return {
        document, window, calls, devices, samples, timers, flush, sockets,
        get: id => document.getElementById(id),
        failNext(action = true) { fail = action; },
        holdNext() { let release; hold = new Promise(resolve => { release = resolve; }); return release; },
        async tick(milliseconds = 0) {
            const end = now + milliseconds;
            for (;;) {
                const next = [...timers].filter(([, timer]) => timer.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
                if (!next) break;
                now = next[1].at;
                timers.delete(next[0]);
                next[1].callback();
                await flush();
            }
            now = end;
            await flush();
        },
    };
}

it('forwards live readings to the map without polling or writing device modes', async () => {
    const f = fixture();
    await f.tick();
    f.devices[0].fields.accepted.value = 100.5;
    f.sockets[0].push();
    assert.equal(f.samples.at(-1)[0].fields.accepted.value, 100.5);
    assert.deepEqual(f.calls.map(c => c.path), ['/ingress/api/status']);
});

it('keeps generator errors visible alongside live readings until recovery', async () => {
    const f = fixture();
    await f.tick();
    const generator = {running: false, has_recipients: true, error: 'ICMP unavailable'};
    f.sockets[0].push({generator, devices: f.devices, error: 'Sensor offline'});
    assert.equal(f.get('generator-error').textContent, generator.error);
    assert.equal(f.get('generator-error').hidden, false);
    assert.equal(f.get('notice').textContent, 'Sensor offline');
    f.sockets[0].push({generator, devices: f.devices});
    assert.equal(f.get('generator-error').textContent, generator.error);
    f.sockets[0].push({});
    assert.equal(f.get('generator-error').textContent, '');
    assert.equal(f.get('generator-error').hidden, true);
});

it('pauses while hidden or unloaded and resumes when visible', async () => {
    const f = fixture();
    await f.tick();
    f.document.hidden = true;
    f.document.dispatch('visibilitychange');
    assert.equal(f.sockets[0].closed, true);
    const count = f.calls.length;
    await f.tick(10000);
    assert.equal(f.calls.length, count);
    f.document.hidden = false;
    f.document.dispatch('visibilitychange');
    await f.tick();
    assert.equal(f.sockets.length, 2);
    f.window.dispatch('pagehide');
    const after = f.calls.length;
    await f.tick(10000);
    assert.equal(f.calls.length, after);
    f.window.dispatch('pageshow');
    await f.tick();
    assert.equal(f.sockets.length, 3);
});

it('does not open a stream when hidden during slow connection setup', async () => {
    const f = fixture();
    const release = f.holdNext();
    await f.tick();
    const count = f.calls.length;
    await f.tick(5000);
    assert.equal(f.calls.length, count);
    f.window.dispatch('pagehide');
    release();
    await f.flush();
    await f.tick(10000);
    assert.equal(f.calls.length, count);
    assert.equal(f.timers.size, 0);
    assert.equal(f.sockets.length, 0);
});

it('recovers automatically after a connection failure', async () => {
    const f = fixture();
    await f.tick();
    f.sockets[0].close();
    assert.equal(f.samples.at(-1).length, 0);
    await f.tick(2000);
    assert.equal(f.samples.at(-1).length, 1);
    assert.equal(f.get('notice').textContent, '');
});

it('reports an expired ingress session apart from a lost connection and keeps retrying', async () => {
    const f = fixture();
    await f.tick();
    f.sockets[0].close();
    const lost = f.get('notice').textContent;
    f.failNext(401);
    await f.tick(2000);
    assert.equal(f.sockets.length, 1);
    assert.equal(f.get('notice').textContent, 'Home Assistant session expired. Reload the page.');
    assert.notEqual(lost, f.get('notice').textContent);
    await f.tick(2000);
    assert.equal(f.samples.at(-1).length, 1);
    assert.equal(f.get('notice').textContent, '');
});

async function managerFixture(topology, onChange = () => topology) {
    const script = readFileSync(new URL('../../tools/home_assistant_addon/static/manager.js', import.meta.url), 'utf8');
    class Node extends Element {
        dataset = {};
        children = [];
        pathname = '/config/apps';
        constructor(tag) { super(); this.tag = tag; }
        append(...items) { this.children.push(...items); }
        replaceChildren(...items) { this.children = items; }
        replaceWith(node) { Object.assign(this, node); }
        add(option) { this.append(option); }
        setAttribute(name, value) { this[name] = value; }
        querySelector(selector) {
            return this.find(node => selector.startsWith('.') ? node.className === selector.slice(1) :
                selector.startsWith('[data-') && selector.slice(6, -1) in node.dataset);
        }
        find(match) {
            if (match(this)) return this;
            for (const child of this.children) {
                const found = child.find(match);
                if (found) return found;
            }
        }
    }
    const elements = new Map(), writes = [];
    function get(id) {
        if (!elements.has(id)) elements.set(id, new Node());
        return elements.get(id);
    }
    let now = 0, poll;
    const window = {setInterval(fn) { poll = fn; }};
    vm.runInNewContext(script, {
        document: Object.assign(new Node(), {createElement: tag => new Node(tag), querySelector: get}),
        window, Date: {now: () => now}, $: get, matchMedia: () => ({matches: false, addEventListener() {}}),
        requestAnimationFrame() {}, cancelAnimationFrame() {}, performance, csrf: 'demo',
        ResizeObserver: class { observe() {} },
        Option: class extends Node { constructor(text, value) { super(); this.value = value; } },
        async api(path, payload) {
            if (path === 'topology') return topology;
            writes.push(JSON.parse(JSON.stringify(payload)));
            return {topology: onChange(payload)};
        },
    });
    await new Promise(resolve => setImmediate(resolve));
    const open = id => get('map-nodes').find(n => n.dataset.id === id).dispatch('click');
    return {open, body: get('inspector-body'), writes, manager: window.espectreManager,
        tick(ms) { now += ms; poll(); }};
}

it('updates calibration availability from live samples without waiting for a map refresh', async () => {
    const sensor = {id: 'room', kind: 'sensor', mode: 'ping', can_control: true,
        sensing_controls: {calibrate: true, calibrating: false}};
    const f = await managerFixture({nodes: [sensor], inventory: [], choices: {}, edges: []});
    f.open(sensor.id);
    const button = f.body.find(n => n.tag === 'button');
    assert.equal(button.disabled, false);
    for (const [calibrate, calibrating, disabled] of [[true, true, true], [true, false, false], [false, false, true]]) {
        f.manager.samples([{...sensor, sensing_controls: {calibrate, calibrating}}]);
        assert.equal(button.disabled, disabled);
    }
    assert.deepEqual(f.writes, []);
});

it('does not re-enable a requested calibration from a stale sample', async () => {
    const sensor = {id: 'room', kind: 'sensor', mode: 'ping', can_control: true,
        sensing_controls: {calibrate: true, calibrating: false}};
    const topology = {nodes: [sensor], inventory: [], choices: {}, edges: []};
    const active = {...sensor, sensing_controls: {calibrate: true, calibrating: true}};
    const f = await managerFixture(topology, () => ({...topology, nodes: [active]}));
    f.open(sensor.id);
    f.manager.samples([sensor]);
    const button = () => f.body.querySelector('[data-calibrate]');
    button().dispatch('click');
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(f.writes, [{action: 'sensing', id: sensor.id, setting: 'calibrate'}]);
    assert.equal(button().disabled, true);
    f.manager.samples([active]);
    f.manager.samples([sensor]);
    assert.equal(button().disabled, false);
});

it('shows a channel conflict at both ends and lets a compatible sender return to its AP', async () => {
    const sender = {id: 'sender', kind: 'sensor', mode: 'wifi_raw', can_control: true, ap: 'ap',
        raw_target: '02:00:00:00:00:01', name: 'Sender'};
    const peer = {id: 'peer', kind: 'sensor', mode: 'external', can_control: true, mac: sender.raw_target, name: 'Peer'};
    const edge = {from: sender.id, to: peer.id, mode: 'wifi_raw', channel_mismatch: true};
    const f = await managerFixture({nodes: [sender, peer], inventory: [], choices: {sender: {ap: ['wifi_raw']}}, edges: [edge]});
    for (const id of [sender.id, peer.id]) {
        f.open(id);
        assert.ok(f.body.querySelector('.csi-warning'));
    }
    edge.channel_mismatch = false;
    f.open(sender.id);
    assert.deepEqual(f.writes, []);
    f.body.find(n => n.tag === 'button').dispatch('click');
    assert.deepEqual(f.writes, [{action: 'path', id: 'sender', peer: 'ap', mode: 'wifi_raw'}]);
});

it('previews Wi-Fi Raw band conflicts before changing one sensor and locks only that sensor', async () => {
    const band = {value: 'Auto', options: ['Auto', '2.4 GHz', '5 GHz']};
    const sender = {id: 'sender', kind: 'sensor', mode: 'wifi_raw', can_control: true, platform: 'mqtt',
        band_control: band, raw_target: '02:00:00:00:00:01', name: 'Sender'};
    const peer = {id: 'peer', kind: 'sensor', mode: 'external', can_control: true, platform: 'esphome',
        band_control: band, mac: sender.raw_target, channel: 6, name: 'Peer'};
    const topology = {nodes: [sender, peer], inventory: [], choices: {sender: {peer: ['wifi_raw']}},
        edges: [{from: 'sender', to: 'peer', mode: 'wifi_raw'}]};
    const {open, body, writes, tick} = await managerFixture(topology, payload => ({
        ...topology, nodes: [{...sender, can_control: false,
            band_change: {status: 'reconnecting', requested: payload.value}}, peer],
    }));
    const select = () => body.find(n => n.children.some(option => option.value === '5 GHz') && n.children.some(option => option.value === 'Auto'));
    open('sender');
    select().value = '5 GHz';
    select().dispatch('change');
    assert.ok(body.find(n => n.className === 'csi-warning'));
    const warning = () => body.children[body.children.findIndex(n => n.className === 'band-actions') - 1].textContent;
    const message = warning();
    assert.ok(message);
    assert.equal(writes.length, 0);
    body.find(n => n.className === 'band-actions').children[0].dispatch('click');
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual(writes, [{action: 'sensing', id: 'sender', setting: 'wifi_band_mode', value: '5 GHz'}]);
    assert.ok(select().disabled);
    const status = () => body.find(n => n.role === 'status').textContent;
    assert.equal(status(), 'Reconnecting…');
    open('peer');
    assert.equal(select().disabled, false);
    select().value = '2.4 GHz';
    select().dispatch('change');
    assert.equal(warning(), message);
    body.find(n => n.className === 'band-actions').children[1].dispatch('click');
    assert.equal(select().value, 'Auto');

    // The device rejoined with another selection. Report both values without another write.
    topology.nodes = [{...sender, band_change: {status: 'reconnected', requested: '5 GHz', selected: 'Auto'}}, peer];
    tick(1000);
    await new Promise(resolve => setImmediate(resolve));
    open('sender');
    assert.equal(select().value, 'Auto');
    assert.match(status(), /Auto/);
    assert.match(status(), /5 GHz/);
    assert.equal(writes.length, 1);
});
