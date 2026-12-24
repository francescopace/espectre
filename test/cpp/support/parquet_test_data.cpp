// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
#include "parquet_test_data.h"

#include "csi_format.h"
#include <carquet/carquet.h>

#include <array>
#include <charconv>
#include <climits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace csi_test_data {
namespace {

using CsiRow = std::array<int8_t, espectre::HT20_CSI_LEN>;
using Bytes = carquet_byte_array_t;

// Each fixture is a flat table of non-null columns in one row group.
class ParquetFile {
public:
    explicit ParquetFile(const std::string& path) : path_(path) {
        carquet_error_t error{};
        reader_.reset(carquet_reader_open(path.c_str(), nullptr, &error));
        if (!reader_) fail(error.message);
        schema_ = carquet_reader_schema(reader_.get());
        const int64_t rows = carquet_reader_num_rows(reader_.get());
        carquet_row_group_metadata_t group{};
        if (!schema_ || carquet_schema_num_elements(schema_) != column_count() + 1 ||
            carquet_reader_num_row_groups(reader_.get()) != 1 ||
            carquet_reader_row_group_metadata(reader_.get(), 0, &group) != CARQUET_OK ||
            group.num_rows != rows || rows <= 0 || rows > INT_MAX) {
            fail("expected one nonempty row group with a flat schema");
        }
        rows_ = static_cast<size_t>(rows);
    }

    int column_count() const { return carquet_schema_num_columns(schema_); }

    uint32_t target_pps() const {
        const char* text = carquet_reader_find_metadata(reader_.get(), "csi_target_pps");
        if (!text) return 0;
        uint32_t value{};
        const char* end = text + std::char_traits<char>::length(text);
        const auto conversion = std::from_chars(text, end, value);
        if (conversion.ec != std::errc{} || conversion.ptr != end) fail("invalid csi_target_pps");
        return value;
    }

    template <typename T>
    std::vector<T> read(const std::string& key, bool optional = false) {
        const int index = carquet_schema_find_column(schema_, key.c_str());
        if (index < 0 && optional) return {};
        if (index < 0 || carquet_schema_column_type(schema_, index) != physical_type(T{}) ||
            carquet_schema_max_def_level(schema_, index) != 0 ||
            carquet_schema_max_rep_level(schema_, index) != 0) {
            fail("missing or incompatible column " + key);
        }
        if constexpr (std::is_same_v<T, CsiRow>) {
            const auto* node = carquet_schema_get_element(schema_, index + 1);
            if (!node || carquet_schema_node_type_length(node) != espectre::HT20_CSI_LEN) {
                fail("unexpected CSI width");
            }
        }
        carquet_error_t error{};
        Column column(carquet_reader_get_column(reader_.get(), 0, index, &error),
                      carquet_column_reader_free);
        if (!column) fail(key + ": " + error.message);
        std::vector<T> values(rows_);
        const auto count = carquet_column_read_batch_ex(
            column.get(), values.data(), static_cast<int64_t>(rows_), nullptr, nullptr, &error);
        if (count != static_cast<int64_t>(rows_) || error.code != CARQUET_OK) {
            fail("incomplete column " + key + ": " + error.message);
        }
        // Byte arrays point into the column reader's storage.
        if constexpr (std::is_same_v<T, Bytes>) strings_.push_back(std::move(column));
        return values;
    }

private:
    [[noreturn]] void fail(const std::string& message) const {
        throw std::runtime_error(path_ + ": " + message);
    }

    static auto physical_type(const CsiRow&) { return CARQUET_PHYSICAL_FIXED_LEN_BYTE_ARRAY; }
    static auto physical_type(const Bytes&) { return CARQUET_PHYSICAL_BYTE_ARRAY; }
    static auto physical_type(int32_t) { return CARQUET_PHYSICAL_INT32; }
    static auto physical_type(int64_t) { return CARQUET_PHYSICAL_INT64; }
    static auto physical_type(float) { return CARQUET_PHYSICAL_FLOAT; }

    using Column = std::unique_ptr<carquet_column_reader_t, decltype(&carquet_column_reader_free)>;
    std::string path_;
    std::unique_ptr<carquet_reader_t, decltype(&carquet_reader_close)> reader_{nullptr, carquet_reader_close};
    const carquet_schema_t* schema_{nullptr};
    size_t rows_{0};
    std::vector<Column> strings_;
};

std::string_view text(const Bytes& bytes) {
    if (bytes.length <= 0) return {};
    return {reinterpret_cast<const char*>(bytes.data), static_cast<size_t>(bytes.length)};
}

}  // namespace

CsiData load_parquet(const std::string& path) {
    ParquetFile file(path);
    const auto csi = file.read<CsiRow>("csi_data");
    const auto seq = file.read<int32_t>("stream_seq_num");
    const auto ticks = file.read<int64_t>("device_ticks_us", true);
    const auto rx = file.read<int32_t>("wifi_rx_ts_us", true);
    const auto rssi = file.read<int32_t>("rssi_dbm", true);
    const auto phy = file.read<Bytes>("phy_mode", true);
    const auto width = file.read<Bytes>("channel_width", true);
    const auto ltf = file.read<Bytes>("ltf_type", true);
    if (phy.empty() != width.empty() || phy.empty() != ltf.empty()) {
        throw std::runtime_error(path + ": incomplete PHY metadata");
    }

    CsiData result;
    result.packet_size = espectre::HT20_CSI_LEN;
    result.num_subcarriers = espectre::HT20_NUM_SUBCARRIERS;
    result.csi_target_pps = file.target_pps();
    result.packets.reserve(csi.size());
    result.rssi_dbm.reserve(rssi.size());
    result.stream_seq_num.reserve(seq.size());
    result.device_ticks_us.reserve(ticks.size());
    result.wifi_rx_ts_us.reserve(rx.size());

    size_t classic_layout_votes = 0;
    for (size_t i = 0; i < csi.size(); ++i) {
        // Historical captures without PHY fields contain HT20 data.
        if (!phy.empty() && (text(phy[i]) != "ht" || text(width[i]) != "20" ||
                             text(ltf[i]) != "ht-ltf")) continue;
        const auto& packet = csi[i];
        result.packets.emplace_back(packet.begin(), packet.end());
        if (!rssi.empty()) result.rssi_dbm.push_back(static_cast<int8_t>(rssi[i]));
        result.stream_seq_num.push_back(static_cast<uint32_t>(seq[i]));
        if (!ticks.empty()) result.device_ticks_us.push_back(static_cast<uint64_t>(ticks[i]));
        if (!rx.empty()) result.wifi_rx_ts_us.push_back(static_cast<uint32_t>(rx[i]));
        if (espectre::detect_ht20_bin_layout(packet.data(), packet.size()) ==
            espectre::Ht20BinLayout::CLASSIC) {
            ++classic_layout_votes;
        }
    }
    if (result.packets.empty()) throw std::runtime_error(path + ": no HT20 packets");
    result.num_packets = static_cast<int>(result.packets.size());
    // Older classic-MAC captures predate the firmware's bin rotation.
    if (classic_layout_votes * 2 > result.packets.size()) {
        std::vector<int8_t> rotated(espectre::HT20_CSI_LEN);
        for (auto& packet : result.packets) {
            espectre::rotate_ht20_classic_to_centered(packet.data(), rotated.data());
            packet.swap(rotated);
        }
    }
    return result;
}

MlTestData load_ml_test_data(const std::string& path) {
    ParquetFile file(path);
    MlTestData result;
    result.expected_outputs = file.read<float>("expected_outputs");
    result.labels = file.read<int32_t>("labels");
    for (int i = 0; i < file.column_count() - 2; ++i) {
        result.features.push_back(file.read<float>("features_" + std::to_string(i)));
    }
    return result;
}

}  // namespace csi_test_data
