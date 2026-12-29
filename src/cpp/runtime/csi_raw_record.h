/*
 * ESPectre - Raw CSI Record Format
 *
 * Transport-neutral raw CSI record definitions.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace espectre {

/** Chip that captured a raw record. */
enum class RawCsiChipType : uint8_t {
  UNKNOWN = 0,
  ESP32 = 1,
  S2 = 2,
  /** Older name for `S2`. */
  RESERVED_LEGACY_S2 = S2,
  S3 = 3,
  C3 = 4,
  C5 = 5,
  C6 = 6,
};

/** Bits of `RawCsiPacketView::record_flags` and `RawCsiRecordHeaderV8::flags`. */
enum RawCsiRecordFlags : uint8_t {
  /** The hardware marked the first four source bytes invalid. */
  RAW_CSI_FLAG_FIRST_WORD_INVALID = 1u << 0,
  /** `wifi_rx_ts_us` holds a driver timestamp. */
  RAW_CSI_FLAG_WIFI_RX_TS_VALID = 1u << 1,
  /** `wifi_rx_start_ts_ns` holds a receive start time. */
  RAW_CSI_FLAG_WIFI_RX_START_TS_NS_VALID = 1u << 2,
  /** Set on every emitted raw CSI record. */
  RAW_CSI_FLAG_FRESH = 1u << 3,
  /** V9 only. The HT20 or HT40 smoothing recommendation is available. */
  RAW_CSI_FLAG_HT_SMOOTHING_VALID = 1u << 4,
  /** V9 only. HT smoothing is recommended when set. Requires RAW_CSI_FLAG_HT_SMOOTHING_VALID. */
  RAW_CSI_FLAG_HT_SMOOTHING = 1u << 5,
};

/** PHY of the frame that produced the CSI. */
enum class RawCsiPhyMode : uint8_t {
  UNKNOWN = 0,
  LEGACY = 1,
  HT = 2,
  VHT = 3,
  HE_SU = 4,
  HE_MU = 5,
  HE_ERSU = 6,
  HE_TB = 7,
};

/** Training field the CSI was estimated from. */
enum class RawCsiLtfType : uint8_t {
  UNKNOWN = 0,
  LLTF = 1,
  HT_LTF = 2,
  VHT_LTF = 3,
  HE_LTF = 4,
};

/** Channel width of the frame that produced the CSI. */
enum class RawCsiChannelWidth : uint8_t {
  UNKNOWN = 0,
  MHZ_20 = 1,
  MHZ_40 = 2,
  MHZ_80 = 3,
  MHZ_160 = 4,
  MHZ_80_80 = 5,
};

/** Value of `RawCsiRecordHeaderV8::magic`, the bytes `SC` on the wire. */
static constexpr uint16_t RAW_CSI_RECORD_MAGIC = 0x4353U;
static constexpr uint8_t RAW_CSI_RECORD_VERSION_V8 = 8U;
/** Opt-in record containing the original driver payload. */
static constexpr uint8_t RAW_CSI_RECORD_VERSION_V9 = 9U;
/** Default record version. */
static constexpr uint8_t RAW_CSI_RECORD_VERSION = RAW_CSI_RECORD_VERSION_V8;

/** V9 HT40 layout IDs. Layout 7 is reserved for HE20 SU. */
static constexpr uint8_t RAW_CSI_LAYOUT_HT40_COMPACT = 6U;       // -58 through +58
static constexpr uint8_t RAW_CSI_LAYOUT_HT40_CLASSIC = 8U;       // 128, DC first
static constexpr uint8_t RAW_CSI_LAYOUT_HT40_CENTERED = 9U;      // 128, -64 first
static constexpr uint8_t RAW_CSI_LAYOUT_HT40_CLASSIC_STBC = 10U; // 121 plus two padding bytes

/**
 * Little-endian, 64-byte header of one raw CSI record, followed by
 * `csi_len_bytes` of interleaved I/Q payload.
 *
 * Transport-neutral: Direct raw collection sends it after a
 * `RawCsiHttpFramePrefix`. The capture fields mirror `RawCsiPacketView`.
 */
#pragma pack(push, 1)
struct RawCsiRecordHeaderV8 {
  /** `RAW_CSI_RECORD_MAGIC`. */
  uint16_t magic;
  /** `RAW_CSI_RECORD_VERSION_V8`. */
  uint8_t version;
  /** Size of this header in bytes. */
  uint8_t header_len;

  /** `RawCsiChipType` value. */
  uint8_t chip;
  /** Bit set of `RawCsiRecordFlags`. V8 omits the V9-only bits. */
  uint8_t flags;
  /** Stream sequence, saturated at `UINT32_MAX`. */
  uint32_t seq_num;
  /** Complex subcarriers in the payload: `csi_len_bytes / 2`. */
  uint16_t num_subcarriers;
  /** Payload size in bytes, at most `RAW_CSI_MAX_PAYLOAD_BYTES`. */
  uint16_t csi_len_bytes;

  uint64_t device_id;
  /** Monotonic device time captured with the CSI sample, in microseconds. */
  uint64_t device_ticks_us;
  /** See `RawCsiPacketView::wifi_rx_ts_us`. */
  uint32_t wifi_rx_ts_us;
  /** Receive start time in nanoseconds, valid with `RAW_CSI_FLAG_WIFI_RX_START_TS_NS_VALID`; the SDK writes zero. */
  uint64_t wifi_rx_start_ts_ns;

  uint8_t channel;
  int8_t rssi_dbm;
  int8_t noise_floor_dbm;
  /** Copy of `RawCsiHttpFramePrefix::raw_send_backpressure_total`. */
  uint64_t transport_backpressure_total;
  /** Records sent including this one, saturated at `UINT32_MAX`. */
  uint32_t fresh_record_total;
  /** Packets offered to the stream up to this one, saturated at `UINT32_MAX`. */
  uint32_t request_accepted_total;

  /** `RawCsiPhyMode` value. */
  uint8_t phy_mode;
  /** `RawCsiLtfType` value. */
  uint8_t ltf_type;
  /** `RawCsiChannelWidth` value. */
  uint8_t channel_width;
};

/** Per-packet driver evidence in the V9 record, before layout normalization. */
struct RawCsiMetadataV9 {
  /** Radio band in GHz, 2 for 2.4 GHz or 5 for 5 GHz. */
  uint8_t band;
  /** Signed bits per real or imaginary component, 8 or 12. */
  uint8_t precision;
  /** 1 for signed bytes, 2 for signed low 12 bits of little-endian 16-bit words. */
  uint8_t packing;
  /** 1 centered 64, 2 classic 64, 3 compact 57, 4 compact 53, 5 even 26,
   * 7 HE20 SU, or HT40 with layout 6, 8, 9, or 10. */
  uint8_t layout;
  /** Number of consecutive estimates, 1 or 2. */
  uint8_t estimate_count;
  /** Space-time block coding (STBC) evidence, 0 unknown, 1 absent, or 2 present. */
  uint8_t stbc;
  /** 0 unknown, 1 AP downlink unicast, 2 direct peer, 3 ACK, or 4 other. */
  uint8_t source;
  /** Modulation and coding scheme, or 255 when unavailable. */
  uint8_t mcs;
  /** Bits 0–3 indicate available SIG, valid estimate, checked RX end, and classic STBC field. */
  uint8_t rx_flags;
  /** Uninterpreted STBC field, or 255 when unavailable. */
  uint8_t stbc_raw;
  /** Raw driver rate field. */
  uint8_t rate;
  /** Always zero. */
  uint8_t reserved;
  /** Bytes in one estimate, excluding any trailing padding. */
  uint16_t estimate_bytes;
  /** Byte offset of the second estimate from the payload start, or zero. */
  uint16_t estimate2_offset;
  /** First received SIG word, zero when unavailable. */
  uint32_t sig1;
  /** Second received SIG word, zero when unavailable. */
  uint16_t sig2;
  /** Driver RX channel estimate length, zero when unavailable. */
  uint16_t rx_estimate_len;
};

/** Little-endian header followed by the unmodified driver buffer. */
struct RawCsiRecordHeaderV9 {
  /**
   * V9 uses version 9 and header length 88. The subcarrier count is the
   * number of complex pairs per estimate, including DC when present.
   * The byte count covers the entire driver payload, including any padding.
   */
  RawCsiRecordHeaderV8 base;
  /** Layout and receive metadata for the driver payload. */
  RawCsiMetadataV9 metadata;
};
#pragma pack(pop)

static_assert(sizeof(RawCsiRecordHeaderV8) == 64U, "CSI V8 raw record header size must remain stable");
static_assert(sizeof(RawCsiMetadataV9) == 24U, "CSI V9 metadata size must remain stable");
static_assert(sizeof(RawCsiRecordHeaderV9) == 88U, "CSI V9 raw record header size must remain stable");

/** Largest payload a record may carry. */
static constexpr size_t RAW_CSI_MAX_PAYLOAD_BYTES = 512U;
/** Largest V8 record, including the header. */
static constexpr size_t RAW_CSI_MAX_RECORD_BYTES =
    sizeof(RawCsiRecordHeaderV8) + RAW_CSI_MAX_PAYLOAD_BYTES;
/** Largest V9 record, including the header. */
static constexpr size_t RAW_CSI_MAX_RECORD_BYTES_V9 =
    sizeof(RawCsiRecordHeaderV9) + RAW_CSI_MAX_PAYLOAD_BYTES;

}  // namespace espectre
