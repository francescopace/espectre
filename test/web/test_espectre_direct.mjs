/*
 * ESPectre - Browser Direct HTTP client unit tests
 *
 * Copyright 2026 Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { afterEach, describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { DIRECT_PORT, peer, result, peerDiscoveryScenarios } from './fixtures/peer_discovery_fixture.mjs';
import { rawFrame } from './fixtures/raw_csi_fixture.mjs';

globalThis.window = globalThis.window ?? {};
createRequire(import.meta.url)('../../docs/web/assets/js/espectre-direct.js');

const Client = window.ESPectreDirectClient;
const DirectError = window.ESPectreDirectError;
const RawParser = window.ESPectreRawCsiParser;

function pendingBody(chunks = []) {
    let index = 0;
    return {
        getReader() {
            return {
                async read() {
                    if (index < chunks.length) return { value: new TextEncoder().encode(chunks[index++]), done: false };
                    return new Promise(() => {});
                },
                releaseLock() {}
            };
        }
    };
}

function installHttpFixture({ eventChunks = [], resultFor = () => ({}) } = {}) {
    const calls = [];
    globalThis.fetch = async (url, options) => {
        calls.push({ url, options });
        if (url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody(eventChunks) };
        const marker = '/espectre/v1/';
        const resource = url.slice(url.indexOf(marker) + marker.length);
        const data = options.body ? JSON.parse(options.body) : {};
        const result = resultFor(options.method.toLowerCase(), resource, data);
        const payload = options.method === 'GET'
            ? result
            : { accepted: true, code: 'ok', message: 'completed', ...result };
        return { ok: true, status: options.method === 'GET' ? 200 : 202, text: async () => JSON.stringify(payload) };
    };
    return calls;
}

async function connectedClient(fixture = {}) {
    const calls = installHttpFixture(fixture);
    const client = new Client('192.168.1.42');
    await client.connect();
    return { client, calls };
}

afterEach(() => {
    delete globalThis.fetch;
    delete window.ESPectreBrowserSupport;
});

describe('Direct HTTP endpoint policy', () => {
    it('normalizes private IPv4, .local, HTTPS, and local IPv6 endpoints', () => {
        assert.equal(Client.DEFAULT_PORT, DIRECT_PORT);
        assert.equal(Client.normalizeEndpoint('192.168.1.42'), `http://192.168.1.42:${DIRECT_PORT}/espectre/v1`);
        assert.equal(Client.normalizeEndpoint('espectre-a1.local'), `http://espectre-a1.local:${DIRECT_PORT}/espectre/v1`);
        assert.equal(Client.normalizeEndpoint('https://espectre-a1.local/espectre/v1'), `https://espectre-a1.local:${DIRECT_PORT}/espectre/v1`);
        assert.equal(Client.normalizeEndpoint('http://[fd12:3456:789a::42]:61443/espectre/v1'), 'http://[fd12:3456:789a::42]:61443/espectre/v1');
    });

    it('preserves explicit HTTP and HTTPS default ports through repeated normalization', () => {
        for (const [input, expected] of [
            ['192.168.1.42:80', 'http://192.168.1.42:80/espectre/v1'],
            ['http://[fd12::42]:80/', 'http://[fd12::42]:80/espectre/v1'],
            ['https://sensor.local:443', 'https://sensor.local:443/espectre/v1']
        ]) {
            assert.equal(Client.normalizeEndpoint(input), expected);
            assert.equal(new Client(expected).endpoint, expected);
        }
    });

    it('rejects WebSocket, public, credentialed, queried, and unrelated endpoints', () => {
        for (const endpoint of [
            'ws://192.168.1.2/espectre/v1/ws', 'wss://espectre-a.local/espectre/v1/ws',
            '8.8.8.8', 'http://user:pass@192.168.1.2', 'http://192.168.1.2/?token=x',
            'http://192.168.1.2/admin'
        ]) assert.throws(() => Client.normalizeEndpoint(endpoint), DirectError);
    });

    it('creates a distinct lowercase 96-bit bootstrap hostname from injected entropy', () => {
        let invocation = 0;
        const randomSource = { getRandomValues(bytes) { bytes.fill(invocation++); return bytes; } };
        assert.equal(Client.createDiscoveryEndpoint(randomSource), `http://espectre-devices-000000000000000000000000.local:${DIRECT_PORT}/espectre/v1`);
        assert.equal(Client.createDiscoveryEndpoint(randomSource), `http://espectre-devices-010101010101010101010101.local:${DIRECT_PORT}/espectre/v1`);
        assert.throws(() => Client.createDiscoveryEndpoint(null), (error) => error.code === 'unsupported_crypto');
    });
});

describe('Raw CSI HTTP parser', () => {
    it('accepts large aggregates with an incomplete frame at either boundary', () => {
        const frames = Array.from({ length: 220 }, (_, index) => rawFrame({
            sequence: BigInt(index + 1),
            fresh: BigInt(index + 1),
            payload: new Uint8Array(512)
        }));
        const bytes = Buffer.concat(frames);
        const expected = new RawParser();
        const expectedRecords = frames.flatMap((frame) => expected.append(frame));
        for (const splitAt of [17, frames[0].length - 1]) {
            const parser = new RawParser();
            assert.equal(parser.append(bytes.subarray(0, splitAt)).length, 0);
            const records = parser.append(bytes.subarray(splitAt, bytes.length - 19));
            assert.equal(records.length, frames.length - 1);
            assert.equal(parser.bufferedBytes, frames.at(-1).length - 19);
            records.push(...parser.append(bytes.subarray(bytes.length - 19)));
            assert.deepEqual(records, expectedRecords);
            assert.equal(parser.bufferedBytes, 0);
        }
    });

    it('reconstructs split and aggregated frames and exposes counters', () => {
        const parser = new RawParser('00112233445566778899aabbccddeeff');
        const first = rawFrame();
        const second = rawFrame({ sequence: 3n, fresh: 2n, dropped: 1n });
        assert.deepEqual(parser.append(first.subarray(0, 17)), []);
        const records = parser.append(new Uint8Array([
            ...first.subarray(17),
            ...second
        ]));
        assert.equal(records.length, 2);
        assert.deepEqual(records.map((record) => record.streamSequence), [1n, 3n]);
        assert.equal(parser.freshRecordTotal, 2n);
        assert.equal(parser.rawDropTotal, 1n);
        assert.equal(parser.sendBackpressureTotal, 0n);
        assert.equal(parser.bufferedBytes, 0);
    });

    it('fails closed on session, flags, counter, and V8 sequence mismatches', () => {
        const wrongSession = rawFrame({ sessionId: '10112233445566778899aabbccddeeff' });
        assert.throws(
            () => new RawParser('00112233445566778899aabbccddeeff').append(wrongSession),
            (error) => error.code === 'invalid_raw_frame'
        );

        const wrongFlags = rawFrame();
        new DataView(wrongFlags.buffer, wrongFlags.byteOffset).setUint16(34, 1, true);
        assert.throws(() => new RawParser('00112233445566778899aabbccddeeff').append(wrongFlags));

        const skippedFresh = rawFrame({ fresh: 2n });
        assert.throws(() => new RawParser('00112233445566778899aabbccddeeff').append(skippedFresh));

        const wrongRecordSequence = rawFrame();
        new DataView(wrongRecordSequence.buffer, wrongRecordSequence.byteOffset)
            .setUint32(60 + 6, 2, true);
        assert.throws(
            () => new RawParser('00112233445566778899aabbccddeeff').append(wrongRecordSequence),
            (error) => error.code === 'invalid_raw_record'
        );
    });
});

describe('Raw CSI session binding', () => {
    const sessionId = '00112233445566778899aabbccddeeff';
    const sessionBytes = Uint8Array.from(Buffer.from(sessionId, 'hex'));

    it('accepts a session as lowercase hex or as 16 bytes', () => {
        for (const session of [sessionId, sessionBytes]) {
            const parser = new RawParser(session);
            const [record] = parser.append(rawFrame({ sequence: 5n }));
            assert.equal(record.streamSequence, 5n);
            assert.equal(parser.streamSequence, 5n);
        }
    });

    it('adopts the session announced by the first frame when none is given', () => {
        const parser = new RawParser();
        assert.equal(parser.append(rawFrame()).length, 1);
        assert.throws(
            () => parser.append(rawFrame({ sessionId: '10112233445566778899aabbccddeeff', sequence: 2n, fresh: 2n })),
            (error) => error.code === 'invalid_raw_frame'
        );
    });

    it('rejects malformed session identifiers and non-byte input', () => {
        for (const session of ['0011', sessionId.toUpperCase(), new Uint8Array(8), 7]) {
            assert.throws(() => new RawParser(session), (error) => error.code === 'invalid_raw_session');
        }
        assert.throws(
            () => new RawParser(sessionId).append('not bytes'),
            (error) => error.code === 'invalid_raw_frame'
        );
    });

    it('rejects a stream that loses frame alignment or declares an impossible record', () => {
        const misaligned = rawFrame();
        misaligned[0] ^= 0xff;
        assert.throws(
            () => new RawParser(sessionId).append(misaligned),
            (error) => error.code === 'invalid_raw_frame'
        );
        const oversized = rawFrame();
        new DataView(oversized.buffer, oversized.byteOffset).setUint16(32, 0xffff, true);
        assert.throws(
            () => new RawParser(sessionId).append(oversized),
            (error) => error.code === 'invalid_raw_frame'
        );
    });
});

describe('Direct HTTP client endpoints', () => {
    it('derives the event and raw endpoints from the documented base path', () => {
        const client = new Client('http://192.168.1.42:62587/espectre/v1');
        const origin = new URL(client.endpoint).origin;

        assert.equal(client.endpoint, `${origin}${Client.ENDPOINT_PATH}`);
        assert.equal(client.eventsEndpoint, `${origin}${Client.EVENTS_PATH}`);
        assert.equal(client.rawEndpoint, `${origin}${Client.RAW_PATH}`);
        assert.equal(Client.EVENTS_PATH.startsWith(Client.ENDPOINT_PATH), true);
        assert.equal(Client.RAW_PATH.startsWith(Client.ENDPOINT_PATH), true);
        assert.equal(Client.MAX_FRAME_BYTES, Client.MAX_REQUEST_FRAME_BYTES);
    });

    it('publishes the protocol identity documented in the API reference', () => {
        const api = readFileSync(new URL('../../docs/API.md', import.meta.url), 'utf8');

        assert.ok(api.includes(`The protocol version is \`${Client.PROTOCOL_VERSION}\``));
        assert.ok(api.includes(`\`${Client.ENDPOINT_PATH}\``));
        assert.ok(api.includes(`\`${Client.DEFAULT_PORT}\``));
        assert.ok(Object.keys(Client.EVENTS).length > 0);
        assert.match(Client.VERSION, /^\d+\.\d+\.\d+$/);
    });
});

describe('Direct HTTP connection failures', () => {
    it('rejects endpoints that are empty, malformed, or not HTTP', () => {
        for (const [value, code] of [
            ['', 'invalid_endpoint'],
            ['   ', 'invalid_endpoint'],
            [null, 'invalid_endpoint'],
            ['http://', 'invalid_endpoint'],
            ['ws://192.168.1.42', 'invalid_scheme'],
        ]) {
            assert.throws(() => new Client(value), (error) => error.code === code);
        }
    });

    it('reports an unavailable streaming fetch before opening anything', async () => {
        delete globalThis.fetch;
        await assert.rejects(new Client('192.168.1.42').connect(), (error) => error.code === 'unsupported');
    });

    it('classifies connection failures and timeouts separately', async () => {
        globalThis.fetch = async () => { throw new Error('refused'); };
        await assert.rejects(
            new Client('192.168.1.42').connect(),
            (error) => error.code === 'connection_failed' && /refused/.test(error.message)
        );

        globalThis.fetch = (_url, { signal }) => new Promise((_resolve, reject) => {
            signal.addEventListener('abort', () => reject(new Error('aborted')));
        });
        await assert.rejects(
            new Client('192.168.1.42').connect({ timeoutMs: 5 }),
            (error) => error.code === 'timeout'
        );
    });

    it('rejects an event stream that is not readable and permits a later retry', async () => {
        for (const response of [
            { ok: false, status: 503, body: pendingBody() },
            { ok: true, status: 200, body: null },
            { ok: true, status: 200, body: {} },
        ]) {
            globalThis.fetch = async () => response;
            const client = new Client('192.168.1.42');
            await assert.rejects(client.connect(), (error) => error.code === 'connection_failed');
            globalThis.fetch = async () => ({ ok: true, status: 200, body: pendingBody() });
            await client.connect();
            client.close();
        }
    });

    it('refuses a second connection while one is active', async () => {
        const { client } = await connectedClient();
        await assert.rejects(client.connect(), /already active/);
        client.close();
    });

    it('treats a response body that is not a byte stream as an invalid envelope', async () => {
        const { client } = await connectedClient();
        globalThis.fetch = async () => ({
            ok: true,
            status: 200,
            body: { getReader: () => ({ read: async () => ({ value: 'text', done: false }), releaseLock() {} }) },
            text: undefined
        });
        await assert.rejects(client.request('get', 'sensing'), (error) => error.code === 'invalid_envelope');
        client.close();
    });
});

describe('Peer discovery schema v2', () => {
    async function discover(first, second) {
        const responses = [first, second];
        const calls = installHttpFixture({ resultFor: () => responses.shift() });
        const client = new Client(Client.createDiscoveryEndpoint());
        try {
            const snapshot = await client.discoverPeersBootstrap();
            assert.equal(calls.length, 2);
            return snapshot;
        } finally {
            client.close();
        }
    }

    it('normalizes optional station MACs and ignores missing or unusable metadata', () => {
        for (const mac of [undefined, '', null, 42, 'bad', '00:00:00:00:00:00', 'ff:ff:ff:ff:ff:ff', '01:22:33:44:55:66']) {
            const snapshot = Client.validatePeerDiscoveryResult(result([peer({ mac_address: mac })]));
            assert.equal(snapshot.devices.length, 1);
            assert.equal(snapshot.devices[0].mac_address, undefined);
        }
        const snapshot = Client.validatePeerDiscoveryResult(result([peer({ mac_address: '02:AA:BB:CC:DD:EE' })]));
        assert.equal(snapshot.devices[0].mac_address, '02:aa:bb:cc:dd:ee');
    });

    it('runs two independent bootstrap GETs without Promise.withResolvers and lists each device once', async (context) => {
        const withResolvers = Promise.withResolvers;
        context.after(() => { Promise.withResolvers = withResolvers; });
        Promise.withResolvers = undefined;
        const calls = installHttpFixture({ resultFor: (_method, resource) => {
            assert.equal(resource, 'devices');
            return peerDiscoveryScenarios.multiFrontend;
        } });
        const client = new Client(Client.createDiscoveryEndpoint({
            getRandomValues(bytes) { bytes.fill(0xab); return bytes; }
        }));
        const result = await client.discoverPeersBootstrap();
        assert.equal(result.devices.length, 3);
        assert.equal(client.connected, false);
        assert.equal(calls.length, 2);
        assert.notEqual(new URL(calls[0].url).hostname, new URL(calls[1].url).hostname);
        for (const { options } of calls) {
            assert.equal(options.method, 'GET');
            assert.equal(options.body, null);
        }
        client.close();
    });

    it('combines complementary scans, enriches matching devices, and preserves signs of incomplete results', async () => {
        const [kitchen, office, guest] = peerDiscoveryScenarios.multiFrontend.devices;
        const snapshot = await discover(
            result([guest, kitchen], { rejected_results: 2, truncated: true }),
            result([office, peer({ hostname: kitchen.hostname.toUpperCase(), mac_address: '02:AA:BB:CC:DD:EE',
                addresses: [kitchen.addresses[0], '192.168.1.50'] })], { rejected_results: 1, status: 'timeout' })
        );
        assert.deepEqual(snapshot.devices.map(p => p.device_id), [kitchen, office, guest].map(p => p.device_id));
        const [merged] = snapshot.devices;
        assert.equal(merged.hostname, kitchen.hostname);
        assert.equal(merged.mac_address, '02:aa:bb:cc:dd:ee');
        assert.deepEqual(merged.addresses, [kitchen.addresses[0], '192.168.1.50']);
        assert.deepEqual(merged.endpoints, merged.addresses.map(address => Client.normalizeEndpoint(address)));
        assert.equal(snapshot.status, 'timeout');
        assert.equal(snapshot.truncated, true);
        assert.equal(snapshot.rejected_results, 3);
    });

    it('keeps the per-scan device bound while displaying all unique devices across scans', async () => {
        const peers = Array.from({ length: 16 }, (_, index) => peer({
            device_id: (index + 1).toString(16).padStart(16, '0'),
            hostname: 'sensor-' + index, addresses: ['192.168.1.' + (index + 1)]
        }));
        const snapshot = await discover(result(peers.slice(0, 8)), result(peers.slice(8)));
        assert.deepEqual(snapshot.devices.map(p => p.device_id), peers.map(p => p.device_id));
        assert.equal(snapshot.truncated, false);
        await assert.rejects(discover(result(peers.slice(0, 8)), result(peers.slice(7))),
            error => error.code === 'invalid_peer_result');
    });

    it('bounds merged addresses and rejects only conflicting identities across scans', async () => {
        const conflicts = [
            { hostname: 'different' }, { frontend: 'matter' }, { port: 62800 }, { mac_address: '02:aa:bb:cc:dd:ee' }
        ];
        const original = conflicts.map((_, index) => peer({
            device_id: (index + 1).toString().repeat(16), mac_address: '02:aa:bb:cc:dd:ef',
            hostname: 'sensor-' + index, addresses: ['192.168.1.' + (index + 1)]
        }));
        const modified = original.map((item, index) => ({ ...item, ...conflicts[index] }));
        const snapshot = await discover(result([...original, peer()]),
            result([...modified, peer({ addresses: ['192.168.1.43', '192.168.1.44'] })]));
        assert.equal(snapshot.rejected_results, conflicts.length);
        assert.deepEqual(snapshot.devices.map(p => p.device_id), [peer().device_id]);
        assert.deepEqual(snapshot.devices[0].addresses, ['192.168.1.42', '192.168.1.43']);
        assert.equal(snapshot.devices[0].endpoints.length, 2);
        assert.equal(snapshot.truncated, true);
    });

    it('keeps the second scan eligible after the first returns a valid partial result', async () => {
        let finishFirst;
        const calls = [];
        globalThis.fetch = async (_url, { signal }) => {
            calls.push(signal);
            if (calls.length === 1) return new Promise(resolve => { finishFirst = resolve; });
            finishFirst({ ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.partial) });
            await new Promise(resolve => setImmediate(resolve));
            return { ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.multiFrontend) };
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        const snapshot = await client.discoverPeersBootstrap({ timeoutMs: 200 });
        assert.equal(snapshot.devices.length, 3);
        assert.equal(snapshot.rejected_results, peerDiscoveryScenarios.partial.rejected_results);
        assert.equal(calls[1].aborted, false);
        client.close();
    });

    it('recovers a stalled bootstrap lookup with one fresh nonce and aborts it at the deadline', async () => {
        const calls = [];
        globalThis.fetch = async (url, options) => {
            calls.push({ url: new URL(url), signal: options.signal });
            if (calls.length === 1) return new Promise((_resolve, reject) => {
                options.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
            });
            return { ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.multiFrontend) };
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        const result = await client.discoverPeersBootstrap({ timeoutMs: 100 });
        assert.equal(result.devices.length, 3);
        assert.equal(result.status, 'timeout');
        assert.equal(calls.length, 2);
        assert.notEqual(calls[0].url.hostname, calls[1].url.hostname);
        for (const call of calls) {
            assert.equal(call.url.port, String(DIRECT_PORT));
            assert.equal(call.url.pathname, '/espectre/v1/devices');
        }
        assert.equal(calls[0].signal.aborted, true);
        // Let the stalled fetch reject, including any unhandled-rejection event.
        await new Promise((resolve) => setTimeout(resolve, 0));
        client.close();
    });

    it('retries a failed lookup immediately with a fresh nonce and preserves the endpoint settings', async () => {
        const calls = [];
        globalThis.fetch = async (url) => {
            calls.push(new URL(url));
            if (calls.length === 1) throw new TypeError('Failed to fetch');
            return { ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.multiFrontend) };
        };
        const endpoint = new URL(Client.createDiscoveryEndpoint());
        endpoint.protocol = 'https:';
        endpoint.port = '61443';
        const client = new Client(endpoint.href);
        await client.discoverPeersBootstrap();
        assert.equal(calls.length, 2);
        assert.notEqual(calls[0].hostname, calls[1].hostname);
        assert.equal(calls[1].protocol, endpoint.protocol);
        assert.equal(calls[1].port, endpoint.port);
        client.close();
    });

    it('keeps the first response when the second scan stalls', async () => {
        let finishFirst;
        const calls = [];
        globalThis.fetch = async (_url, options) => {
            calls.push(options.signal);
            if (calls.length === 1) return new Promise((resolve) => { finishFirst = resolve; });
            finishFirst({ ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.multiFrontend) });
            return new Promise((_resolve, reject) => {
                options.signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
            });
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        assert.equal((await client.discoverPeersBootstrap({ timeoutMs: 100 })).devices.length, 3);
        assert.equal(calls.length, 2);
        assert.equal(calls[1].aborted, true);
        await new Promise((resolve) => setTimeout(resolve, 0));
        client.close();
    });

    it('keeps a valid scan on transport failure, but never accepts a malformed second scan', async () => {
        let calls = 0;
        globalThis.fetch = async () => {
            if (++calls === 2) throw new TypeError('Failed to fetch');
            return { ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.multiFrontend) };
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        const snapshot = await client.discoverPeersBootstrap();
        assert.equal(snapshot.devices.length, 3);
        assert.equal(snapshot.scanFailed, true);
        assert.equal(calls, 2);
        client.close();
        await assert.rejects(discover(peerDiscoveryScenarios.multiFrontend, peerDiscoveryScenarios.malformed),
            error => error.code === 'invalid_peer_result');
    });

    it('keeps the successful bootstrap scan when either responder cannot start discovery', async () => {
        const unavailable = { accepted: false, code: 'unavailable', message: 'peer discovery could not be started' };
        const valid = result([peer()]);
        for (const scans of [[unavailable, valid], [valid, unavailable]]) {
            const snapshot = await discover(...scans);
            assert.deepEqual(snapshot.devices.map(p => p.device_id), [peer().device_id]);
            assert.equal(snapshot.scanFailed, true);
        }
        await assert.rejects(discover(unavailable, unavailable), error => error.code === 'unavailable');
    });

    it('rejects malformed or denied discovery replies even after a successful scan', async () => {
        for (const reply of [
            { accepted: false, code: 'unavailable' },
            { accepted: true, code: 'unavailable', message: 'unexpected' },
            { accepted: false, code: 'unavailable', message: 'unexpected', devices: [] },
            { accepted: false, code: 'denied', message: 'denied' }
        ]) {
            await assert.rejects(discover(result([peer()]), reply), error => error.code === 'invalid_peer_result');
        }
    });

    it('waits for the active discovery when the fallback reaches the same busy device', async () => {
        let finishFirst;
        let calls = 0;
        globalThis.fetch = async () => {
            calls += 1;
            if (calls === 1) return new Promise((resolve) => { finishFirst = resolve; });
            setTimeout(() => finishFirst({ ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.multiFrontend) }), 5);
            return { ok: false, status: 409, text: async () => 'a peer discovery request is already active' };
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        const snapshot = await client.discoverPeersBootstrap({ timeoutMs: 100 });
        assert.equal(snapshot.devices.length, 3);
        assert.equal(snapshot.scanFailed, true);
        assert.equal(calls, 2);
        client.close();
    });

    it('does not send a cancelled request after a delayed permission check completes', async () => {
        let resolvePermission;
        window.ESPectreBrowserSupport = {
            localNetworkAccessState: () => new Promise((resolve) => { resolvePermission = resolve; })
        };
        let calls = 0;
        globalThis.fetch = async () => { calls += 1; };
        const client = new Client(Client.createDiscoveryEndpoint());
        const pending = client.discoverPeersBootstrap();
        client.close();
        await assert.rejects(pending, (error) => error.code === 'not_connected');
        resolvePermission('granted');
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(calls, 0);
    });

    it('bounds two stalled requests, including response bodies, by one deadline', async () => {
        const signals = [];
        globalThis.fetch = async (_url, options) => {
            signals.push(options.signal);
            return { ok: true, text: () => new Promise(() => {}) };
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        await assert.rejects(client.discoverPeersBootstrap({ timeoutMs: 60 }), (error) => error.code === 'timeout');
        assert.equal(signals.length, 2);
        assert.ok(signals.every((signal) => signal.aborted));
        client.close();
    });

    it('cancels bootstrap requests without starting a delayed retry', async () => {
        for (const closeAfter of [1, 2]) {
            const signals = [];
            const client = new Client(Client.createDiscoveryEndpoint());
            globalThis.fetch = async (_url, options) => {
                signals.push(options.signal);
                if (signals.length === closeAfter) queueMicrotask(() => client.close());
                return new Promise(() => {});
            };
            await assert.rejects(client.discoverPeersBootstrap({ timeoutMs: 60 }), (error) => error.code === 'not_connected');
            await new Promise((resolve) => setTimeout(resolve, 40));
            assert.equal(signals.length, closeAfter);
            assert.ok(signals.every((signal) => signal.aborted));
        }
    });

    it('returns a transport error after at most two distinct bootstrap attempts', async () => {
        const urls = [];
        globalThis.fetch = async (url) => { urls.push(url); throw new TypeError('Failed to fetch'); };
        const client = new Client(Client.createDiscoveryEndpoint());
        await assert.rejects(client.discoverPeersBootstrap(), (error) => error.code === 'connection_failed');
        assert.equal(urls.length, 2);
        assert.equal(new Set(urls).size, 2);
        client.close();
    });

    it('does not retry invalid discovery responses or denied local-network permission', async () => {
        let calls = 0;
        globalThis.fetch = async () => {
            calls += 1;
            return { ok: true, text: async () => JSON.stringify(peerDiscoveryScenarios.malformed) };
        };
        const client = new Client(Client.createDiscoveryEndpoint());
        await assert.rejects(client.discoverPeersBootstrap(), (error) => error.code === 'invalid_peer_result');
        assert.equal(calls, 1);
        window.ESPectreBrowserSupport = { localNetworkAccessState: async () => 'denied' };
        await assert.rejects(client.discoverPeersBootstrap(), (error) => error.code === 'local_network_denied');
        assert.equal(calls, 1);
        client.close();
    });

    it('reports entropy failures from the delayed fallback without leaving a request pending', async (context) => {
        const client = new Client(Client.createDiscoveryEndpoint());
        let signal;
        globalThis.fetch = async (_url, options) => { signal = options.signal; return new Promise(() => {}); };
        context.mock.method(globalThis.crypto, 'getRandomValues', () => { throw new Error('entropy unavailable'); });
        await assert.rejects(client.discoverPeersBootstrap({ timeoutMs: 60 }), /entropy unavailable/);
        assert.equal(signal.aborted, true);
        client.close();
    });

    it('keeps requests to an explicit device on that same endpoint', async () => {
        const urls = [];
        globalThis.fetch = async (url) => { urls.push(url); throw new TypeError('Failed to fetch'); };
        const client = new Client('192.168.1.42');
        await assert.rejects(client.discoverPeersBootstrap(), (error) => error.code === 'connection_failed');
        assert.equal(urls.length, 2);
        assert.equal(new Set(urls).size, 1);
        assert.equal(new URL(urls[0]).hostname, '192.168.1.42');
        client.close();
    });

    it('runs one successful scan on an explicit device without invoking browser bootstrap', async () => {
        const calls = installHttpFixture({ resultFor: () => peerDiscoveryScenarios.partial });
        const client = new Client('192.168.1.42');
        const snapshot = await client.discoverPeersBootstrap();
        assert.equal(snapshot.devices.length, 1);
        assert.equal(calls.length, 1);
        assert.equal(new URL(calls[0].url).hostname, '192.168.1.42');
        client.close();
    });

    it('accepts HTTP peers and constructs request endpoints', () => {
        const result = Client.validatePeerDiscoveryResult(peerDiscoveryScenarios.multiFrontend);
        assert.equal(result.devices.length, 3);
        assert.equal(result.devices[0].endpoints[0], `http://192.168.1.42:${DIRECT_PORT}/espectre/v1`);
        const esphome = result.devices.find((device) => device.frontend === 'esphome');
        assert.equal(esphome.endpoints[0], `http://192.168.1.44:${DIRECT_PORT}/espectre/v1`);
    });

    it('accepts partial results, and rejects hostile or old-schema peers', () => {
        for (const name of ['partial', 'truncated', 'timeout', 'mixedAddresses']) {
            assert.doesNotThrow(() => Client.validatePeerDiscoveryResult(peerDiscoveryScenarios[name]));
        }
        for (const name of ['duplicateIdentity', 'malformed', 'oversized', 'nonLocal', 'malformedAddress', 'websocket']) {
            assert.throws(() => Client.validatePeerDiscoveryResult(peerDiscoveryScenarios[name]), DirectError);
        }
        assert.throws(() => Client.validatePeerDiscoveryResult(result([peer({ device_id: [peer().device_id] })])), DirectError);
    });
});

describe('Direct HTTP request and SSE lifecycle', () => {
    it('does not issue a local request when browser permission is denied', async () => {
        let fetchCalls = 0;
        globalThis.fetch = async () => { fetchCalls += 1; };
        window.ESPectreBrowserSupport = {
            localNetworkAccessState: async () => 'denied'
        };
        const client = new Client('192.168.1.42');
        await assert.rejects(client.connect(), (error) => error.code === 'local_network_denied');
        assert.equal(fetchCalls, 0);
    });

    it('opens SSE and reads resource snapshots without caching', async () => {
        const capabilities = { protocol_version: '1.0', operations: [], resources: ['capabilities', 'device'], features: { csi: false } };
        const { client, calls } = await connectedClient({
            resultFor: (_method, resource) => resource === 'capabilities' ? capabilities : { firmware: '4.0.0' }
        });
        await client.handshake();
        assert.deepEqual(await client.request('get', 'device'), { firmware: '4.0.0' });
        assert.equal(calls[0].url, `http://192.168.1.42:${DIRECT_PORT}/espectre/v1/events`);
        assert.equal(calls[0].options.targetAddressSpace, 'local');
        assert.equal(calls[0].options.cache, 'no-store');
        assert.equal(calls[1].options.method, 'GET');
        assert.equal(calls[1].options.body, null);
        assert.equal(calls[2].url, `http://192.168.1.42:${DIRECT_PORT}/espectre/v1/device`);
        client.close();
    });

    it('targets loopback for local emulator streams and requests', async () => {
        for (const host of ['localhost', '[::1]']) {
            const calls = installHttpFixture();
            const client = new Client(`http://${host}:18690`);
            await client.connect();
            await client.request('get', 'device');
            assert.deepEqual(calls.map(call => call.options.targetAddressSpace), ['loopback', 'loopback']);
            client.close();
        }
    });

    it('parses SSE events split across fetch chunks', async () => {
        const envelope = JSON.stringify({ timestamp_ms: 1000, state: 'motion', score: 0.42 });
        const midpoint = Math.floor(envelope.length / 2);
        installHttpFixture({
            eventChunks: [`event: motion\ndata: ${envelope.slice(0, midpoint)}`, `${envelope.slice(midpoint)}\n\n`]
        });
        const client = new Client('192.168.1.42');
        const eventPromise = new Promise((resolve) => client.on('event', (name, data) => resolve({ name, data })));
        await client.connect();
        const event = await eventPromise;
        assert.deepEqual(event, { name: 'motion', data: { timestamp_ms: 1000, state: 'motion', score: 0.42 } });
        client.close();
    });

    it('parses an SSE delimiter split between CR and LF chunks', async () => {
        const envelope = JSON.stringify({ status: 'ok', online: true, uptime_s: 1, timestamp_ms: 1000 });
        installHttpFixture({ eventChunks: [`event: health\r\ndata: ${envelope}\r`, '\n\r\n'] });
        const client = new Client('192.168.1.42');
        const eventPromise = new Promise((resolve) => client.on('event', (name, data) => resolve({ name, data })));
        await client.connect();
        assert.deepEqual(await eventPromise, { name: 'health', data: { status: 'ok', online: true, uptime_s: 1, timestamp_ms: 1000 } });
        client.close();
    });

    it('rejects an unterminated SSE event before its buffer grows without bound', async () => {
        installHttpFixture({ eventChunks: [`event: motion\ndata: ${'x'.repeat(8192)}`] });
        const client = new Client('192.168.1.42');
        const errorPromise = new Promise((resolve) => client.on('protocol-error', resolve));
        await client.connect();
        const error = await errorPromise;
        assert.equal(error.code, 'frame_too_large');
        client.close();
    });

    it('keeps the request timeout active while reading the response body', async () => {
        globalThis.fetch = async (_url, options) => {
            if (_url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody() };
            return {
                ok: true,
                status: 200,
                body: {
                    getReader() {
                        return {
                            read() {
                                return new Promise((_resolve, reject) => {
                                    options.signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
                                });
                            },
                            releaseLock() {}
                        };
                    }
                }
            };
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        await assert.rejects(
            client.request('get', 'capabilities', {}, { allowBeforeHandshake: true, timeoutMs: 10 }),
            (error) => error.code === 'timeout'
        );
        client.close();
    });

    it('aborts pending HTTP reads when SSE ends and permits a clean reconnect', async () => {
        let endStream;
        let requestSignal;
        let reads = 0;
        globalThis.fetch = async (url, options) => {
            if (url.endsWith('/events')) {
                return { ok: true, status: 200, body: {
                    getReader: () => ({
                        read: () => new Promise((resolve) => { endStream = () => resolve({ done: true }); }),
                        releaseLock() {},
                    }),
                } };
            }
            reads += 1;
            if (reads > 1) return { ok: true, status: 200, text: async () => '{"healthy":true}' };
            requestSignal = options.signal;
            return new Promise((_resolve, reject) => {
                options.signal.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
            });
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        const pending = assert.rejects(client.request('get', 'health'), (error) => error.code === 'not_connected');
        endStream();
        await pending;
        assert.equal(requestSignal.aborted, true);
        assert.equal(reads, 1);
        await client.connect();
        assert.deepEqual(await client.request('get', 'health'), { healthy: true });
        assert.equal(reads, 2);
        client.close();
    });

    it('retries a read-only request once after a transport failure', async () => {
        let getCalls = 0;
        const requestUrls = [];
        globalThis.fetch = async (url, options) => {
            if (url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody() };
            getCalls += 1;
            requestUrls.push(url);
            if (getCalls === 1) throw new TypeError('stale persistent connection');
            return { ok: true, status: 200, text: async () => JSON.stringify({ healthy: true }) };
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        assert.deepEqual(await client.request('get', 'diagnostics'), { healthy: true });
        assert.equal(getCalls, 2);
        assert.equal(requestUrls[0], requestUrls[1]);
        client.close();
    });

    it('sends diagnostic selections as a GET query without a body', async () => {
        const calls = [];
        globalThis.fetch = async (url, options) => {
            calls.push({ url, options });
            if (url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody() };
            assert.equal(options.body, null);
            const selected = JSON.parse(new URL(url).searchParams.get('fields'));
            assert.deepEqual(selected, ['csi_hw_error_total', 'direct_http.send_failures']);
            return { ok: true, status: 200, text: async () => JSON.stringify({ csi_hw_error_total: 7 }) };
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        assert.deepEqual(await client.request('get', 'diagnostics', {
            fields: ['csi_hw_error_total', 'direct_http.send_failures']
        }), { csi_hw_error_total: 7 });
        assert.equal(calls.filter(call => !call.url.endsWith('/events')).length, 1);
        client.close();
    });

    it('does not retry a mutating request after a transport failure', async () => {
        let mutationCalls = 0;
        globalThis.fetch = async (_url, options) => {
            if (_url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody() };
            if (options.method === 'GET') {
                return {
                    ok: true,
                    status: 200,
                    text: async () => JSON.stringify({
                        protocol_version: '1.0', operations: [{ name: 'update_sensing' }], resources: ['capabilities']
                    })
                };
            }
            mutationCalls += 1;
            throw new TypeError('connection lost after send');
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        await client.handshake();
        await assert.rejects(client.request('patch', 'sensing', { enabled: true }), (error) => error.code === 'connection_failed');
        assert.equal(mutationCalls, 1);
        client.close();
    });

    it('rejects an oversized response while streaming it', async () => {
        globalThis.fetch = async (_url, options) => {
            if (_url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody() };
            let read = false;
            return {
                ok: true,
                status: 200,
                body: {
                    getReader() {
                        return {
                            async read() {
                                if (read) return { done: true };
                                read = true;
                                return { value: new Uint8Array(8193), done: false };
                            },
                            async cancel() {},
                            releaseLock() {}
                        };
                    }
                }
            };
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        await assert.rejects(
            client.request('get', 'capabilities', {}, { allowBeforeHandshake: true }),
            (error) => error.code === 'frame_too_large'
        );
        client.close();
    });

    it('blocks mutations before handshake and sends resource mutations after it', async () => {
        const { client, calls } = await connectedClient({
            resultFor: (method, resource, data) => {
                if (resource === 'capabilities') {
                    return { protocol_version: '1.0', operations: [{ name: 'update_sensing' }], resources: ['capabilities', 'sensing'], features: { csi: true } };
                }
                assert.deepEqual({ method, resource, data }, { method: 'patch', resource: 'sensing', data: { enabled: true } });
                return { data: { enabled: true } };
            }
        });
        await assert.rejects(client.request('patch', 'sensing', { enabled: true }), (error) => error.code === 'handshake_required');
        await client.handshake();
        const result = await client.request('patch', 'sensing', { enabled: true });
        assert.equal(result.accepted, true);
        assert.equal(calls.at(-1).options.headers.Authorization, undefined);
        client.close();
    });

    it('reports HTTP rate limits explicitly', async () => {
        globalThis.fetch = async (_url, options) => {
            if (_url.endsWith('/events')) return { ok: true, status: 200, body: pendingBody() };
            return { ok: false, status: 429, text: async () => 'rate limited' };
        };
        const client = new Client('192.168.1.42');
        await client.connect();
        await assert.rejects(client.request('get', 'capabilities', {}, { allowBeforeHandshake: true }), (error) => error.code === 'http_429');
        client.close();
    });

    it('rejects invalid requests before sending HTTP traffic', async () => {
        const { client, calls } = await connectedClient();
        for (const [method, resource, data, code] of [
            ['trace', 'health', {}, 'invalid_method'],
            ['get', '../health', {}, 'invalid_resource'],
            ['get', 'health', null, 'invalid_params'],
            ['get', 'health', [], 'invalid_params'],
            ['get', 'health', { value: 'é'.repeat(Client.MAX_REQUEST_FRAME_BYTES / 2) }, 'frame_too_large']
        ]) {
            await assert.rejects(client.request(method, resource, data), (error) => error.code === code);
        }
        assert.equal(calls.length, 1);
        client.close();
        await assert.rejects(client.request('get', 'health'), (error) => error.code === 'not_connected');
    });

    it('keeps mutations blocked after an incompatible capability handshake', async () => {
        for (const capabilities of [
            { protocol_version: 'unsupported', operations: [] },
            { protocol_version: Client.PROTOCOL_VERSION },
            { protocol_version: Client.PROTOCOL_VERSION, operations: [null] },
            { protocol_version: Client.PROTOCOL_VERSION, operations: [{ name: '../sensing' }] }
        ]) {
            const { client, calls } = await connectedClient({ resultFor: () => capabilities });
            await assert.rejects(client.handshake(), (error) => error.code === 'invalid_capabilities');
            assert.equal(client.compatible, false);
            assert.equal(client.capabilities, null);
            await assert.rejects(client.request('patch', 'sensing', { enabled: true }),
                (error) => error.code === 'handshake_required');
            assert.equal(calls.length, 2);
            client.close();
        }
    });

    it('distinguishes malformed responses from device command rejections', async () => {
        const { client } = await connectedClient({ resultFor: () => ({
            protocol_version: Client.PROTOCOL_VERSION, operations: [{ name: 'update_sensing' }]
        }) });
        const capabilities = await client.handshake();
        assert.equal(client.compatible, true);
        assert.deepEqual(client.capabilities, capabilities);
        for (const [payload, code] of [
            ['{', 'invalid_json'],
            ['null', 'invalid_envelope'],
            ['[]', 'invalid_envelope'],
            ['{}', 'invalid_envelope'],
            [JSON.stringify({ accepted: false, code: 'busy', message: 'busy' }), 'busy']
        ]) {
            let requests = 0;
            globalThis.fetch = async () => {
                requests += 1;
                return { ok: true, status: 202, text: async () => payload };
            };
            await assert.rejects(client.request('patch', 'sensing', { enabled: true }),
                (error) => error.code === code);
            assert.equal(requests, 1);
        }
        client.close();
        assert.equal(client.compatible, false);
        assert.equal(client.capabilities, null);
    });

    it('decodes response text with UTF-8 characters split across stream chunks', async () => {
        const { client } = await connectedClient();
        const payload = new TextEncoder().encode(JSON.stringify({ name: 'café' }));
        const split = payload.indexOf(0xc3) + 1;
        let released = false;
        globalThis.fetch = async () => {
            const chunks = [payload.subarray(0, split), payload.subarray(split)];
            return { ok: true, status: 200, body: { getReader: () => ({
                read: async () => chunks.length ? { value: chunks.shift(), done: false } : { done: true },
                releaseLock() { released = true; }
            }) } };
        };
        assert.deepEqual(await client.request('get', 'info'), { name: 'café' });
        assert.equal(released, true);
        client.close();
    });

    it('enforces the response byte limit when streaming is unavailable', async () => {
        const { client } = await connectedClient();
        globalThis.fetch = async () => ({ ok: true, status: 200,
            text: async () => JSON.stringify({ value: 'é'.repeat(Client.MAX_RESPONSE_FRAME_BYTES / 2) }) });
        await assert.rejects(client.request('get', 'info'), (error) => error.code === 'frame_too_large');
        client.close();
    });

    it('supports removing event listeners across reconnects', async () => {
        installHttpFixture();
        const client = new Client('192.168.1.42');
        let opens = 0;
        const unsubscribe = client.on('open', () => { opens += 1; });
        await client.connect();
        assert.equal(opens, 1);
        client.close();
        unsubscribe();
        await client.connect();
        assert.equal(opens, 1);
        assert.equal(client.connected, true);
        client.close();
    });
});
