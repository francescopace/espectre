/*
 * ESPectre - ESP-Matter DNS-SD startup
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */
#include "matter_dnssd_startup.h"

#include "matter_discovery_startup.h"
#include <app/server/Dnssd.h>
#include <app/server/Server.h>
#include <esp_log.h>
#include <esp_netif.h>
#include <lib/dnssd/Advertiser.h>
#include <lib/dnssd/Resolver.h>
#include <platform/CHIPDeviceLayer.h>

namespace espectre {

#if CHIP_DNSSD_DEFAULT_PLATFORM && CHIP_DEVICE_CONFIG_ENABLE_WIFI
namespace {

using namespace chip::Dnssd;
using Address = MatterDiscoveryStartup::Address;
using Action = MatterDiscoveryStartup::Action;
constexpr const char *TAG = "espectre.matter.dnssd";
constexpr chip::System::Clock::Seconds32 kIpv6Wait{5};
constexpr chip::System::Clock::Seconds32 kRetryDelay{1};

Address station_address() {
  esp_netif_t *station = esp_netif_get_handle_from_ifkey("WIFI_STA_DEF");
  if (station == nullptr || !esp_netif_is_netif_up(station)) return Address::NONE;
  esp_ip6_addr_t ipv6{};
  if (esp_netif_get_ip6_linklocal(station, &ipv6) == ESP_OK) return Address::IPV6;
  esp_netif_ip_info_t ipv4{};
  return esp_netif_get_ip_info(station, &ipv4) == ESP_OK && ipv4.ip.addr != 0
             ? Address::IPV4_ONLY
             : Address::NONE;
}

// ESP-IDF uses one backend for both interfaces. Server::Init calls the resolver
// before Wi-Fi is ready. ESP-Matter calls the advertiser again on each IP event.
// Delay both entry points so CHIP itself emits kDnssdInitialized and resumes
// subscriptions exactly once. Never block the CHIP task that brings up Wi-Fi.
class MatterDnssdStartup final : public Resolver, public ServiceAdvertiser {
 public:
  CHIP_ERROR Init(chip::Inet::EndPointManager<chip::Inet::UDPEndPoint> *endpoints) override {
    const bool commissioned = chip::Server::GetInstance().GetFabricTable().FabricCount() != 0;
    const Address address = commissioned ? station_address() : Address::NONE;
    switch (startup_.on_init(commissioned, address)) {
      case Action::WAIT:
        return CHIP_NO_ERROR;
      case Action::ARM_TIMEOUT:
        // Keep Direct discoverable even if IPv6 never becomes usable.
        if (chip::DeviceLayer::SystemLayer().StartTimer(kIpv6Wait, on_timeout, this) == CHIP_NO_ERROR) {
          return CHIP_NO_ERROR;
        }
        ESP_LOGW(TAG, "Cannot schedule IPv6 wait, using the connected IPv4 station");
        (void) startup_.on_timeout(commissioned, address);
        break;
      case Action::START:
        if (commissioned) ESP_LOGI(TAG, "Wi-Fi IPv6 ready, starting Matter DNS-SD");
        break;
    }
    return start_backend_(endpoints);
  }

  bool IsInitialized() override { return false; }
  void Shutdown() override {
    chip::DeviceLayer::SystemLayer().CancelTimer(on_timeout, this);
    startup_.disconnected();
  }

  // CASE installs its delegate before the first operational lookup.
  void SetOperationalDelegate(OperationalResolveDelegate *delegate) override {
    GetDefaultResolver().SetOperationalDelegate(delegate);
  }
  CHIP_ERROR ResolveNodeId(const chip::PeerId &) override { return CHIP_ERROR_INCORRECT_STATE; }
  void NodeIdResolutionNoLongerNeeded(const chip::PeerId &) override {}
  CHIP_ERROR StartDiscovery(DiscoveryType, DiscoveryFilter, DiscoveryContext &) override {
    return CHIP_ERROR_INCORRECT_STATE;
  }
  CHIP_ERROR StopDiscovery(DiscoveryContext &) override { return CHIP_NO_ERROR; }
  CHIP_ERROR ReconfirmRecord(const char *, chip::Inet::IPAddress, chip::Inet::InterfaceId) override {
    return CHIP_ERROR_INCORRECT_STATE;
  }

  // StartServer rebuilds all records on the next IP event. Never retain spans
  // from a publication attempted while the station is still coming up.
  CHIP_ERROR RemoveServices() override { return CHIP_NO_ERROR; }
  CHIP_ERROR Advertise(const OperationalAdvertisingParameters &) override { return CHIP_NO_ERROR; }
  CHIP_ERROR Advertise(const CommissionAdvertisingParameters &) override { return CHIP_NO_ERROR; }
  CHIP_ERROR FinalizeServiceUpdate() override { return CHIP_NO_ERROR; }
  CHIP_ERROR GetCommissionableInstanceName(char *name, size_t size) const override {
    return GetDefaultAdvertiser().GetCommissionableInstanceName(name, size);
  }
  CHIP_ERROR UpdateCommissionableInstanceName() override {
    return GetDefaultAdvertiser().UpdateCommissionableInstanceName();
  }

 private:
  CHIP_ERROR start_backend_(chip::Inet::EndPointManager<chip::Inet::UDPEndPoint> *endpoints) {
    // IPv6 may have arrived while the IPv4 fallback timer was still armed.
    chip::DeviceLayer::SystemLayer().CancelTimer(on_timeout, this);
    CHIP_ERROR result = CHIP_ERROR_INCORRECT_STATE;
    startup_.try_start(
        [&]() {
          result = GetDefaultResolver().Init(endpoints);
          return result == CHIP_NO_ERROR;
        },
        []() {
          Resolver::SetInstance(GetDefaultResolver());
          ServiceAdvertiser::SetInstance(GetDefaultAdvertiser());
        },
        [this]() {
          return chip::DeviceLayer::SystemLayer().StartTimer(kRetryDelay, on_timeout, this) == CHIP_NO_ERROR;
        });
    if (result != CHIP_NO_ERROR) {
      ESP_LOGW(TAG, "DNS-SD initialization failed, %s",
               startup_.retry_pending() ? "retrying in one second" : "waiting for a new IP event");
    }
    return result;
  }

  static void on_timeout(chip::System::Layer *, void *context) {
    auto *self = static_cast<MatterDnssdStartup *>(context);
    const bool commissioned = chip::Server::GetInstance().GetFabricTable().FabricCount() != 0;
    const Address address = commissioned ? station_address() : Address::NONE;
    const bool retry = self->startup_.retry_pending();
    if (self->startup_.on_timeout(commissioned, address) != Action::START) return;
    if (!retry && address == Address::IPV4_ONLY) {
      ESP_LOGW(TAG, "IPv6 wait expired, starting Matter DNS-SD on the connected station");
    }
    if (self->start_backend_(chip::DeviceLayer::UDPEndPointManager()) == CHIP_NO_ERROR) {
      chip::app::DnssdServer::Instance().StartServer();
    }
  }

  MatterDiscoveryStartup startup_;
};

MatterDnssdStartup startup;

}  // namespace
#endif

void install_matter_dnssd_startup() {
#if CHIP_DNSSD_DEFAULT_PLATFORM && CHIP_DEVICE_CONFIG_ENABLE_WIFI
  chip::Dnssd::Resolver::SetInstance(startup);
  chip::Dnssd::ServiceAdvertiser::SetInstance(startup);
#endif
}

void matter_dnssd_station_disconnected() {
#if CHIP_DNSSD_DEFAULT_PLATFORM && CHIP_DEVICE_CONFIG_ENABLE_WIFI
  if (&chip::Dnssd::Resolver::Instance() == &startup) startup.Shutdown();
#endif
}

}  // namespace espectre
