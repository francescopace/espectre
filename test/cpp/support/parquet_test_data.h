// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace csi_test_data {

struct CsiData {
    std::vector<std::vector<int8_t>> packets;
    std::vector<int8_t> rssi_dbm;
    std::vector<uint32_t> stream_seq_num;
    std::vector<uint64_t> device_ticks_us;
    std::vector<uint32_t> wifi_rx_ts_us;
    uint32_t csi_target_pps{0};
    int num_packets{0};
    int packet_size{0};
    int num_subcarriers{0};
};

struct MlTestData {
    std::vector<std::vector<float>> features;  // [feature][sample]
    std::vector<float> expected_outputs;
    std::vector<int32_t> labels;
};

CsiData load_parquet(const std::string& path);
MlTestData load_ml_test_data(const std::string& path);

}  // namespace csi_test_data
