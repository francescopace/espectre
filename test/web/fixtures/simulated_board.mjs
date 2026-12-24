/*
 * ESPectre - Simulated ESP32-S3 behind a USB-to-serial adapter
 *
 * Copyright 2026 Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

const END = 0xc0, ESC = 0xdb;
const SYNC = 0x08, MEM_END = 0x06, READ_FLASH = 0xd2, SECURITY_INFO = 0x14;

function encode(payload) {
    const escaped = [...payload].flatMap(byte =>
        byte === END ? [ESC, 0xdc] : byte === ESC ? [ESC, 0xdd] : [byte]);
    return new Uint8Array([END, ...escaped, END]);
}

/**
 * RTS drives reset. DTR drives the boot pin only if `autoBoot` is set.
 * A `latched` board stays in the bootloader after a restart, as some chips do
 * after manual boot mode over native USB.
 * `log` lists the signal levels and the first sync of each series.
 */
export function simulatedBoard({ installed, chipId, autoBoot = false, latched = false }) {
    const board = { mode: 'app', autoBoot, latched, log: [], port: null };
    const levels = { dataTerminalReady: false, requestToSend: false };
    let input, frame = [], escaping = false, inReset = false;
    const send = payload => input.enqueue(encode(payload));
    // The ROM answers sync with a nonzero value. Zero would mean a running flasher stub.
    const respond = (op, data = [0, 0]) =>
        send([1, op, data.length, 0, op === SYNC ? 7 : 0, 0, 0, 0, ...data]);

    function receive(packet) {
        if (packet[0] !== 0 || packet.length < 8) return;
        const op = packet[1];
        if (op === SYNC && board.log.at(-1) !== 'sync') {
            board.log.push('sync');
            board.onSync?.();
        }
        if (board.mode !== 'boot') return;
        if (op === SYNC) for (let i = 0; i < 8; i++) respond(op);
        else if (op === SECURITY_INFO) respond(op, [...new Uint8Array(12), chipId, ...new Uint8Array(9)]);
        else if (op === READ_FLASH) {
            const view = new DataView(Uint8Array.from(packet).buffer);
            const [address, size, block] = [8, 12, 16].map(offset => view.getUint32(offset, true));
            respond(op);
            for (let at = 0; at < size; at += block) {
                send(installed.slice(address + at, address + Math.min(size, at + block)));
            }
            send(new Uint8Array(16));
        } else {
            respond(op);
            if (op === MEM_END) send(new TextEncoder().encode('OHAI'));
        }
    }

    function decode(chunk) {
        for (const byte of chunk) {
            if (byte === END) {
                if (frame.length) receive(frame);
                frame = [];
            } else if (byte === ESC) escaping = true;
            else {
                frame.push(escaping ? (byte === 0xdc ? END : ESC) : byte);
                escaping = false;
            }
        }
    }

    board.port = {
        readable: null, writable: null,
        getInfo: () => ({ usbVendorId: 0x1a86, usbProductId: 0x7523 }),
        async open() {
            await board.opening;
            if (this.readable) throw new DOMException('The port is already open.', 'InvalidStateError');
            board.log.push('open');
            // Operating systems usually assert both lines on open, which resets nothing.
            levels.dataTerminalReady = levels.requestToSend = true;
            this.readable = new ReadableStream({ start(controller) { input = controller; } });
            this.writable = new WritableStream({ write: decode });
        },
        async close() {
            if (!this.readable) throw new DOMException('The port is already closed.', 'InvalidStateError');
            if (this.readable?.locked || this.writable?.locked) throw new TypeError('The port is locked.');
            board.log.push('close');
            this.readable = this.writable = null;
        },
        async setSignals(changes) {
            if (!this.readable) throw new DOMException('The port is closed.', 'InvalidStateError');
            for (const name of Object.keys(levels)) if (name in changes) levels[name] = Boolean(changes[name]);
            const { dataTerminalReady: dtr, requestToSend: rts } = levels;
            board.log.push('DTR' + Number(dtr) + ' RTS' + Number(rts));
            const reset = rts && !dtr;
            if (inReset && !reset) {
                const boot = (board.autoBoot && dtr && !rts) || (board.latched && board.mode === 'boot');
                board.mode = boot ? 'boot' : 'app';
            }
            inReset = reset;
        },
    };
    return board;
}
