/*
 * ESPectre - Raw CSI HTTP frame fixture
 *
 * Copyright 2026 Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

export function rawFrame({
    sessionId = '00112233445566778899aabbccddeeff',
    sequence = 1n,
    fresh = 1n,
    dropped = 0n,
    backpressure = 0n,
    captureUs = 0n,
    rssi = 0,
    noiseFloor = 0,
    payload = new Uint8Array([1, 2, 3, 4])
} = {}) {
    const record = Buffer.alloc(64 + payload.length);
    record.writeUInt16LE(0x4353, 0);
    record.writeUInt8(8, 2);
    record.writeUInt8(64, 3);
    record.writeUInt8(4, 4);
    record.writeUInt8(1 << 3, 5);
    const saturatedSequence = sequence > 0xFFFFFFFFn ? 0xFFFFFFFF : Number(sequence);
    const saturatedFresh = fresh > 0xFFFFFFFFn ? 0xFFFFFFFF : Number(fresh);
    record.writeUInt32LE(saturatedSequence, 6);
    record.writeUInt16LE(payload.length / 2, 10);
    record.writeUInt16LE(payload.length, 12);
    record.writeBigUInt64LE(captureUs, 22);
    record.writeInt8(rssi, 43);
    record.writeInt8(noiseFloor, 44);
    record.writeBigUInt64LE(backpressure, 45);
    record.writeUInt32LE(saturatedFresh, 53);
    record.writeUInt32LE(saturatedSequence, 57);
    Buffer.from(payload).copy(record, 64);

    const prefix = Buffer.alloc(60);
    prefix.writeUInt32LE(0x52505345, 0);
    prefix.writeUInt8(1, 4);
    prefix.writeUInt8(8, 5);
    prefix.writeUInt16LE(60, 6);
    Buffer.from(sessionId, 'hex').copy(prefix, 8);
    prefix.writeBigUInt64LE(sequence, 24);
    prefix.writeUInt16LE(record.length, 32);
    prefix.writeUInt16LE(0, 34);
    prefix.writeBigUInt64LE(fresh, 36);
    prefix.writeBigUInt64LE(dropped, 44);
    prefix.writeBigUInt64LE(backpressure, 52);
    return new Uint8Array(Buffer.concat([prefix, record]));
}
