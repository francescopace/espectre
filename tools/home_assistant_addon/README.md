# ESPectre Manager

[![SoC](https://img.shields.io/badge/SoC-ESP32-orange.svg)](https://www.espressif.com/en/products/socs)
[![License](https://img.shields.io/badge/license-GPLv3-blue.svg)](https://github.com/francescopace/espectre/blob/main/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/francescopace/espectre.svg?style=social&label=Star)](https://github.com/francescopace/espectre)
[![GitHub forks](https://img.shields.io/github/forks/francescopace/espectre.svg?style=social&label=Forks)](https://github.com/francescopace/espectre)

[Home](https://espectre.dev/) · [Tools](https://espectre.dev/tools/) · [Guides](https://espectre.dev/guides/) · [SDK](https://espectre.dev/sdk/) · [Roadmap](https://espectre.dev/roadmap/) · [Media](https://espectre.dev/media/) · [GitHub](https://github.com/francescopace/espectre) · [Report an issue](https://github.com/francescopace/espectre/issues)

## About

ESPectre is a motion detection platform based on Wi-Fi signal analysis.
ESPectre Manager maps sensing paths between Home Assistant, access points, ESPectre sensors, and other Wi-Fi devices. Drag between devices to configure a path, or select a sensor to choose a protocol and inspect live diagnostics. The add-on can generate unicast or multicast ping and UDP traffic. See the [operator guide](DOCS.md) for discovery, firmware support, and upgrades.

Select a sensor on the map and choose **Create dashboard** to add its motion history, controls, and diagnostics to Home Assistant. The manager uses built-in cards and keeps your edits. See the [dashboard walkthrough](https://espectre.dev/guides/home-assistant/#ha-dashboard) or [set up the same cards manually](https://espectre.dev/guides/home-assistant/#ha-manual).

On an ESP32-C5, use **Wi-Fi Band** below **Protocol** to select **Auto**, **2.4 GHz**, or **5 GHz** until the device restarts. After the sensor reconnects, check the selection, connected band, and channel. See [changing the Wi-Fi band](DOCS.md#changing-the-wi-fi-band) for recovery options and Wi-Fi Raw compatibility.

## Firmware compatibility

| Feature | ESPectre Native with MQTT Discovery | Built-in ESPHome component |
| --- | --- | --- |
| Multicast ping | ESPectre 3.1.0 or later | ESPHome 2026.11 or later |
| [Fixed Wi-Fi Raw destinations](DOCS.md#fixed-wi-fi-raw-destinations) | ESPectre 3.2.3 or later | ESPHome 2026.12 or later |
| Wi-Fi band selection on ESP32-C5 | ESPectre 3.3.0 or later | ESPHome 2027.1 or later with the Wi-Fi band select |

## Buy me a coffee

Enjoying ESPectre? You can buy me a coffee to say thanks and help me keep improving the project and testing new hardware. Thank you for your support!

<a href="https://buymeacoffee.com/francescopace"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy me a coffee" height="45" /></a>
