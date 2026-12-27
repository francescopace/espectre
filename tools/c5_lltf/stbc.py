# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Audit C5 AP downlinks in V9 captures and decode supplied association IEs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from tools.lib.csi_io import iter_v9_packets


def capability(text):
    """Decode one complete HT or VHT capabilities element, including ID and length."""
    data = bytes.fromhex(text)
    if (
        len(data) < 2
        or (data[0], data[1]) not in {(45, 26), (191, 12)}
        or len(data) != data[1] + 2
    ):
        raise ValueError("Expected a complete HT or VHT capabilities IE")
    ht = data[0] == 45
    caps = int.from_bytes(data[2 : 4 if ht else 6], "little")
    result = dict(
        phy="ht" if ht else "vht",
        tx_stbc=bool(caps & 128),
        rx_stbc=(caps >> 8) & (3 if ht else 7),
    )
    if ht:
        bitmap = int.from_bytes(data[5:15], "little")
        result["rx_mcs"] = [i for i in range(77) if bitmap & (1 << i)]
    else:
        mask = int.from_bytes(data[6:8], "little")
        result["rx_max_mcs_by_nss"] = [
            (7, 8, 9, None)[(mask >> (2 * i)) & 3] for i in range(8)
        ]
    return result


def checked_state(packet):
    """Corroborate a known firmware decision. Never promote unknown from SIG alone."""
    m = packet.v9
    s = m.sig1
    if m.stbc == 0:
        return "unknown", "driver_unknown"
    if packet.channel_width != "20" or packet.phy_mode not in ("ht", "vht"):
        return "unknown", "unsupported_phy"
    if not packet.csi_fresh or m.rx_flags & 7 != 7 or not s:
        return "unknown", "missing_evidence"
    if packet.phy_mode == "ht":
        flag, mcs = (s >> 28) & 3, s & 127
        valid = (s & 255) <= 7 and (s & 0xFFFF00) and (s & (1 << 26)) and flag <= 1
    else:
        flag, mcs = (s >> 3) & 1, s >> 28
        valid = (
            (s & 7) == 4
            and s & (1 << 23)
            and (s >> 4) & 63 in (0, 63)
            and (s >> 10) & 7 == flag
            and mcs <= 8
        )
    if not valid or (flag, mcs, flag + 1) != (m.stbc_raw, m.mcs, m.stbc):
        return "unknown", "sig_conflict"
    # The legacy field of an HT/VHT PPDU has only one estimate even with STBC.
    legacy = packet.ltf_type == "lltf"
    layout_ok = (
        m.layout in (1, 2, 4, 5)
        if legacy
        else m.layout in (1, 2, 3) and packet.ltf_type == packet.phy_mode + "-ltf"
    )
    if not layout_ok or m.estimate_count != (1 if legacy else flag + 1):
        return "unknown", "layout_conflict"
    return m.stbc_name, "consistent"


def audit(files):
    groups = defaultdict(
        lambda: {
            key: Counter() for key in ("stbc", "checks", "mcs", "estimates", "bytes")
        }
    )
    excluded = Counter()
    seen = set()
    for path in files:
        if path.resolve() in seen:
            raise ValueError("Duplicate input capture")
        seen.add(path.resolve())
        for packet in iter_v9_packets(path):
            m = packet.v9
            if m.source_name != "ap_unicast":
                excluded[m.source_name] += 1
                continue
            key = (
                m.band,
                packet.channel,
                packet.phy_mode,
                packet.channel_width,
                packet.ltf_type,
            )
            g = groups[key]
            state, reason = checked_state(packet)
            g["stbc"][state] += 1
            g["checks"][reason] += 1
            g["mcs"][str(m.mcs) if m.mcs != 255 else "unknown"] += 1
            g["estimates"][m.estimate_count] += 1
            g["bytes"][len(packet.raw_payload)] += 1
    rows = []
    for (band, channel, phy, width, ltf), g in sorted(groups.items()):
        g["stbc"].update(dict(yes=0, no=0, unknown=0))
        rows.append(
            dict(
                band=band,
                channel=channel,
                phy=phy,
                width=width,
                ltf=ltf,
                total=sum(g["stbc"].values()),
                **g,
            )
        )
    return dict(ap_unicast=rows, excluded=excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="*", help="C5 V9 Parquet files")
    for role in ("ap", "station"):
        parser.add_argument(
            f"--{role}-ie", action="append", type=capability, default=[], metavar="HEX"
        )
    args = parser.parse_args()
    if not (args.captures or args.ap_ie or args.station_ie):
        parser.error("Supply at least one capture or capability element")
    print(
        json.dumps(
            dict(ap=args.ap_ie, station=args.station_ie, **audit(args.captures)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
