/*!
 * Browser-only dependency boundary for the ESPectre Web Serial wizard.
 * The bundled output contains protocol and flashing code, but no third-party UI.
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { ImprovSerial as BaseImprovSerial } from '@improv-wifi/serial-sdk/dist/serial.js';
import { PortNotReady } from '@improv-wifi/serial-sdk/dist/const.js';
import { ESPError, ESPLoader as BaseESPLoader, Transport as BaseTransport } from 'esptool-js';

export { ImprovSerialCurrentState } from '@improv-wifi/serial-sdk/dist/const.js';

const ESPECTRE_IMPROV_GET_MATTER_ONBOARDING = 0x80;

// The browser replaces port.readable after these errors, so reading can continue.
const RECOVERABLE_READ_ERRORS = new Set(['BufferOverrunError', 'FramingError', 'BreakError', 'ParityError']);

// esptool-js reports most failures as a plain ESPError. Name the ones that need
// a different explanation, and leave browser errors such as NetworkError alone.
async function nameEspErrors(name, operation) {
    try {
        return await operation();
    } catch (error) {
        if (error instanceof ESPError) error.name = name;
        throw error;
    }
}

export class ESPLoader extends BaseESPLoader {
    // The only ESPError raised here means that every sync attempt failed.
    openAndSync(...args) {
        return nameEspErrors('BootloaderNotRespondingError', () => super.openAndSync(...args));
    }
}

export class Transport extends BaseTransport {
    read(timeout) {
        return nameEspErrors('SerialDataError', () => super.read(timeout));
    }

    trace(message) {
        if (this.tracing) super.trace(message);
    }

    async readLoop() {
        while (this.device.readable) {
            const reader = this.device.readable.getReader();
            this.reader = reader;
            try {
                while (true) {
                    const { value, done } = await reader.read();
                    if (done) return;
                    if (value?.length) {
                        this.buffer = this.appendArray(this.buffer, Uint8Array.from(value));
                    }
                }
            } catch (error) {
                if (!RECOVERABLE_READ_ERRORS.has(error?.name)) {
                    this.onDeviceLostCallback?.(error);
                    return;
                }
            } finally {
                reader.releaseLock();
                if (this.reader === reader) this.reader = undefined;
            }
        }
    }
}

// The Improv client ends its session on the first read error. Give it a reader that
// moves to the new stream instead. The client keeps a partial packet between reads,
// so end that packet with enough newlines, and drop what it then decodes.
const IMPROV_RESYNC = new Uint8Array(9 + 255 + 1).fill(10);

function resumingReader(port) {
    let reader = port.readable.getReader();
    let cancelled = false;
    return {
        resyncing: false,
        async read() {
            this.resyncing = false;
            try {
                return await reader.read();
            } catch (error) {
                if (cancelled || !RECOVERABLE_READ_ERRORS.has(error?.name)) throw error;
                // Leave time for cancellation if every new stream fails at once.
                await new Promise((resolve) => { setTimeout(resolve, 20); });
                if (cancelled || !port.readable) return { done: true };
                reader.releaseLock();
                reader = port.readable.getReader();
                this.resyncing = true;
                return { value: IMPROV_RESYNC, done: false };
            }
        },
        cancel() {
            cancelled = true;
            return reader.cancel().catch(() => {});
        },
        releaseLock() { reader.releaseLock(); },
    };
}

// The SDK serializes RPCs by reply, but a reply can arrive before the USB write
// finishes. Skip only a duplicate retry. Let the next RPC wait for the writer.
function improvWritable(port, currentRequest) {
    let active;
    async function send(request, data) {
        if (active) await active.done;
        // The RPC can time out or the session can close while waiting.
        if (request !== currentRequest()) return;
        let writer;
        try {
            writer = port.writable.getWriter();
            await writer.write(data);
        } catch (error) {
            // Give the browser time to report a lost port before rejecting the original RPC.
            setTimeout(() => request.reject(error), 250);
        } finally {
            writer?.releaseLock();
        }
    }

    function write(data) {
        const request = currentRequest();
        if (!request || active?.request === request) return;
        const done = send(request, data).finally(() => {
            if (active?.request === request) active = null;
        });
        active = { request, done };
        return done;
    }
    return { getWriter: () => ({ write, releaseLock() {} }) };
}

export class ImprovSerial extends BaseImprovSerial {
    constructor(port, logger) {
        super({
            get readable() { return port.readable && { getReader: () => resumingReader(port) }; },
            writable: port.writable && improvWritable(port, () => this._reader && this._rpcFeedback),
        }, logger);
    }

    _handleIncomingPacket(packet) {
        if (!this._reader?.resyncing) super._handleIncomingPacket(packet);
    }

    async initialize(timeout = 1000) {
        // A timed-out probe must settle the pending RPC before releasing the serial reader.
        const input = this._processInput();
        await Promise.resolve();
        if (this._reader === undefined) {
            await input;
            throw new PortNotReady();
        }

        let timer;
        let retryInterval;
        // Closing this session or losing the port must also end the retries below.
        // They would otherwise write to the next session on the same port.
        const ended = new Promise((_resolve, reject) => {
            this.addEventListener('disconnect', () => {
                reject(new Error('The serial session ended.'));
            }, { once: true });
        });
        ended.catch(() => {});
        const state = this.requestCurrentState();
        try {
            await Promise.race([
                state,
                ended,
                new Promise((resolve, reject) => {
                    timer = setTimeout(() => reject(new Error('Improv Wi-Fi Serial not detected')), timeout);
                    retryInterval = setInterval(() => this._sendRPC(2, []), 1000);
                }),
            ]);
            clearInterval(retryInterval);
            clearTimeout(timer);
            const info = this.requestInfo();
            info.catch(() => {});
            // Lost serial data can include the answer. Repeating this request is safe.
            retryInterval = setInterval(() => this._sendRPC(3, []), 1000);
            await Promise.race([info, ended]);
            return this.info;
        } catch (error) {
            clearInterval(retryInterval);
            clearTimeout(timer);
            // Settle the SDK command before closing, releasing its timer and listener.
            this._rpcFeedback?.reject(error);
            await state.catch(() => {});
            await this._rpcLock;
            await this.close();
            throw error;
        } finally {
            clearInterval(retryInterval);
            clearTimeout(timer);
        }
    }

    async requestMatterOnboarding(timeout) {
        const response = await this._sendRPCWithResponse(
            ESPECTRE_IMPROV_GET_MATTER_ONBOARDING, [], timeout
        );
        return {
            qr: response[0] || '',
            manual: response[1] || '',
        };
    }
}
