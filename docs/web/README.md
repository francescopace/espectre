# Website

[espectre.dev](https://espectre.dev) is published through GitHub Pages. Public routes have generated static pages for direct access and indexing; a single-page app (SPA) handles navigation and browser tools.

## Local preview

From the repository root, install and stage the browser dependencies, generate the pages, and start a local server:

```bash
npm --prefix docs/web ci --ignore-scripts
npm --prefix docs/web run stage:vendor
.venv/bin/python .github/scripts/build_static_pages.py
.venv/bin/python -m http.server 8090 --directory docs/web
```

Open `http://localhost:8090`. Dependencies are pinned in `package-lock.json` and served locally, with no remote fallback. The generated `build/`, `vendor/`, and `node_modules/` directories are not committed.

USB tools require a desktop Chromium browser with Web Serial. Hosted Direct access has been tested with Chrome on macOS; check [browser-support.js](assets/js/browser-support.js) for the current capability policy. Windows and Linux have not been tested on hardware, and a local preview does not validate hosted access.

To connect from localhost, build firmware with `CONFIG_ESPECTRE_DIRECT_DEV_ORIGINS_ENABLED=y`. Published firmware keeps local development origins disabled.

For an [end-to-end Monitor check](../../tools/README.md#firmware-integration-checks) against an emulated S3, the page uses the test origin and the device endpoint uses `localhost`. Direct requests to `localhost` and `[::1]` select the browser’s loopback address space. LAN endpoints use the local address space.

## Sources and generated pages

| Source | Purpose |
|---|---|
| `content/` | Shared page fragments |
| `content/sdk/detectors.template.html` | SDK detector comparison, rendered with measurements from the per-chip firmware reports |
| `../CHANGELOG.md` | Release notes rendered into `/changelog/` during the static-page build |
| `assets/` | Styles, images, and browser code |
| `routes.json` | Public routes, metadata, content groups, SDK channels, and legacy redirects |
| `index.html`, `404.html` | SPA entry point and fallback page |
| [web_page_shell.py](../../.github/scripts/web_page_shell.py) | Shared layout for generated pages |

Edit fragments and shared sources, not the generated `index.html` files in route directories. The SPA and static-page builder use the same route manifest. Keep `app.js` last among the core deferred scripts. In `index.html`, the `device-tool-scripts` template lists the settings and telemetry scripts shared by the interactive tools. Each tool can add its own script with `data-script-src`. The SPA fetches the required scripts alongside the HTML fragment on first use and reuses them across visits.

The changelog build uses Python Markdown from `requirements.txt` and writes both `content/changelog.html` and `/changelog/index.html`. Edit `docs/CHANGELOG.md`; both generated files stay untracked. Release headings have stable `release-<version>` anchors, with dots replaced by hyphens, and work in progress is labelled Unreleased. Relative documentation links resolve against their release tag, or `develop` for unreleased notes. The roadmap links to this page. The authored `/guides/ml-data-collection/` guide covers recording and contributing datasets; `docs/ML_DATA_COLLECTION.md` remains the detailed reference.

The same build renders `content/sdk/detectors.html` and the static SDK detector page. Edit the template for copy changes. After updating the per-chip reports in `docs/performance/`, rebuild to refresh each profile’s run count, mean detection time, and mean runtime CPU load. The means include passing Native, ESPHome, and Matter runs. The table rounds the means to the nearest microsecond and hundredth of a percentage point, respectively, with ties rounded up.

CI checks the committed HTML with `python3 .github/scripts/web_asset_versions.py --check-current`. After changing first-party assets, refresh their cache hashes and rebuild the pages:

```bash
.venv/bin/python .github/scripts/web_asset_versions.py
.venv/bin/python .github/scripts/build_static_pages.py
```

Generated pages include section indexes and related-page navigation in their initial HTML. JavaScript enhances these controls without inserting navigation after first paint. Keep section IDs stable so inbound links and generated indexes remain valid.

Internal navigation keeps the current page visible while the destination fragment loads, then switches to the populated page. While it waits, the previous page is inert and a fixed progress bar shows that navigation has started. At startup a fixed loading status appears while the destination loads, and the footer stays hidden until the populated page is revealed. This also applies when refreshing a page reached through the SPA. If a fragment or script fails to load, the recovery link opens the standalone page directly in the browser. Only the latest navigation may reveal a destination or move focus. Keep loading states and asynchronously updated release badges from shifting visible content.

Routes use canonical paths; legacy hash links remain supported. The deployment build generates the sitemap from the route manifest and staged SDK channels.

`legacyRedirects` in `routes.json` maps retired paths and legacy `doc` identifiers to current routes on the same site. Each entry has a root-relative `href`, a `title`, and a `path`, a `doc`, or both. Destinations must be canonical site routes; an optional fragment selects a section. External destinations are rejected by both the build and the browser registry, so redirects stay on the current host, including the test host. The static-page build generates an immediate meta refresh, a canonical link, and a visible destination link for each retired path. These pages remain outside the sitemap. The router handles known `doc` parameters on `/` and `/index.html` before initializing the app or measurement; incoming query parameters and fragments are not forwarded. Unknown or repeated `doc` values do not redirect. Unknown paths show the 404 page with links to the main site sections.

For a local Caddy preview, use `handle_errors 404` with `rewrite * /404.html` and `file_server` to serve the custom error page while preserving HTTP 404. Keep `X-Robots-Tag: noindex` on the test host. Production GitHub Pages serves `404.html` for unknown paths; known retired paths have their own generated redirect pages.

`legacyNotFound` lists removed documents that have no replacement page. Each entry pairs a legacy `doc` identifier with its missing path. The build removes any old generated redirect at that path, and verification requires the path to remain absent. Legacy query links navigate to that missing path so the server returns HTTP 404; visiting `/404.html` directly would return 200. Contributing and Testing use this policy. Changelog and ML data collection instead redirect to their new pages on the site.

## Browser tools

The main implementation entry points are:

- [flash-tool.js](assets/js/flash-tool.js): USB identification, firmware installation, and Improv setup.
- [firmware-auth.mjs](assets/js/firmware-auth.mjs): firmware catalog signatures and artifact verification.
- [espectre-direct.js](assets/js/espectre-direct.js) and [device-session.js](assets/js/device-session.js): Direct HTTP, SSE, and the device session shared by the live tools.
- [app.js](assets/js/app.js): routing, tool initialization, and interface behavior.

In the Monitor and Device settings, select the device name to edit it. Press Enter or leave the field to save, or press Escape to cancel. While an input method editor is composing text, Enter and Escape control composition.

When you select a discovered device, the browser checks its ID and frontend before enabling controls or displaying live events. It checks the same identity after a connection loss, including when you first connected by IP address. If another device answers at that address, search again and select the intended device. Disconnecting discards unsaved MQTT settings, including credentials.

After a connection loss, the browser retries for about a minute, which covers a reboot or a short Wi-Fi outage. It retries at once when the network returns or the page becomes visible again. Select **Stop** in the header to end the retries.

Safari, Firefox, and every iOS browser block requests from the hosted HTTPS site to devices on the local network. In those browsers, device search is disabled and the connection panel explains which browser to use. A local HTTP portal is not affected.

If Wi-Fi setup over USB fails, the installer tells apart a device that never answered, a device that answered but did not finish, and a board connected through its USB-to-serial adapter. Except on the original ESP32, the published firmware normally accepts Wi-Fi settings only through the native USB port.

On Native 3.2.3 or later, leave an MQTT credential blank in Device settings to keep it for the same broker. Changing the scheme, host, or port clears any credential you leave blank. Flespi uses the token as the username and always clears the saved password, including when you enter its host manually.

If Device settings detects an older firmware version or cannot verify the version, it asks before clearing blank credentials. Select **Cancel** to enter the credentials you want to keep, or **Clear and save** to clear the blank fields.

You can keep editing MQTT settings while a save or removal is pending. When the device confirms a change, Device settings clears each credential field unless you edited it after submitting. Those fields stay cleared even if a later request fails. If you queue a save for another broker, enter the credentials for that broker. The queued save keeps the new address and sends only credentials you entered again.

If you save new settings while a confirmed removal is pending, Device settings waits for the removal to succeed. If it fails, retry the removal before saving again.

Device settings shows **Beta — selected builds** only when the connected Native device reports `beta_channel: true` in its OTA status. The user must select Beta explicitly. Switching devices clears that selection. The USB installer and default channels are unchanged. See [testing a Native beta](../SETUP.md#official-images-and-personal-builds) for the upgrade path.

After you change the OTA channel or reconnect to the device, Device settings checks the selected channel again before allowing installation. If an installation fails, the firmware dialog keeps the device’s error visible. If another channel replaces the installation check or the check times out before download, the dialog reports that it could not confirm the update. Verify the installed version, then select **Check again** to check the same channel, or choose another channel.

In Demo mode, move the pointer or drag on the Monitor chart or Theremin pitch display to simulate motion. For a short burst, focus the Monitor chart and press Space or Enter, or select **Simulate motion** in Theremin.

The Monitor applies the configured motion-on and motion-off reading counts to Demo state transitions and chart highlighting. The counts do not change the movement score. These settings remain active while navigating between tools and reset when a new demo session starts.

### Spectre & Rose

Rose, the pink ghost, starts beside Spectre. The first time you press **Start game** on the page, the Glitch swoops in and carries Rose away. Choose **Skip intro** to go straight to the flying lesson. You can also choose **Skip tutorial** to start the level.

Move to make Spectre fly and stay still to land. In Demo mode, press and hold the game, or focus the canvas and hold Space or Up Arrow to fly. Releasing the key or moving focus away stops manual flight. The sound control mutes both music and movement sounds.

All four levels are open from the start. When you defeat the Glitch in the fourth level, Rose flies out of the cage to Spectre's right and the heart reappears above them. Your score and stars appear without covering the pair. The browser saves your result immediately, so you can select **Results** to skip the flight.

Each level gives you three lives and up to three stars on a fixed course that ends with a boss. The browser saves the best score and stars for each level and keeps Demo and sensor records separate. Clearing the site's data also clears the records in other open tabs.

Each level has its own pixel art backdrop and instrumental loop. The selected level's music starts when you press **Start game** and continues without restarting when you finish or skip the tutorial. When the boss arrives, the scenery stops scrolling and the music speeds up. Pausing or muting the game preserves your place in the track. The browser loads the selected backdrop on demand and requests the music only when sound is on. If a download fails, the game can continue with simpler graphics or without music.

The movement threshold stays fixed during a level. If a sensor reports movement less often than every 300 ms, the course and boss attacks slow down to give you time to react. The game pauses during reconnection or when the sensor stops sending readings. The timeout is 1.5 seconds or two sensor evaluation intervals, whichever is longer. If the device omits the interval, the browser estimates it from consecutive motion timestamps on the current connection. Play resumes after at least one second of steady readings since the last interruption.

| Level | Setting | How to play | Boss | Hits to win |
| --- | --- | --- | --- | --- |
| 1. The factory | Foundry at sunset | Fly over spikes and gates, and stay below hanging spikes | The Router sends high and low waves, and Spectre throws back each one you dodge | 4 |
| 2. The patrol | City at night | Land when a drone's lens turns red, and wait below its beam | The Guardian sends waves while its eye is closed, then searches with its light | 6 |
| 3. The storm | Mountain power lines | Keep flying over a live floor, and stay down under a storm cloud | The Microwave fills up as you move, then releases discharges to dodge and throw back | 8 |
| 4. The lost signal | Digital ruins | Watch for all three hazards, one at a time | The Glitch copies the other three bosses | 12 (5 + 4 + 3) |

The bar above each boss shows its remaining health. Each red cell represents one hit point. A returned wave takes one point from the Router or the Guardian when it lands. Dodge all four waves in the Router's opening volley to beat it in a single round. The Microwave absorbs returned waves as heat and takes damage only from its own discharges. The Glitch shares one continuous health bar across all three forms.

Level hazards and boss attacks are scheduled in seconds, so every screen size gives the same warning. The movement score needs about a second to notice that a person stopped. No hazard may require flight during a watch or shortly before it. When you change a level in [game-tool.js](assets/js/game-tool.js), leave more time before a descent than before a climb. The site tests play every level with a slow sensor on narrow, portrait, and wide screens.

### Presence and breathing in the browser

For live presence detection and breathing estimates, use [Native firmware for ESP32-C5](../SETUP.md#official-images-and-personal-builds) that advertises the `presence` event. Connect over Direct, or choose **Demo** to try both tools without a device.

[Motion & presence](https://espectre.dev/tools/monitor/) plots the motion score and threshold over the last 60 seconds. In Demo or when a Direct device advertises the `presence` event, the Monitor shows separate **Motion** and **Presence** states. A green band below the time axis marks intervals when the detector reported `ON`. Gaps can mean missing data, so they do not establish that the room was empty. The presence `score` remains available over Direct. The Monitor draws the band from `state` alone.

The Breathing and Gesture detection cards link to the [research plan](https://espectre.dev/roadmap/#roadmap-research-title). For local testing, open the experimental Breathing tool directly at `/tools/breathing/`. Breathing and the Monitor share the connection, signal history, and warm-up countdown when available. Motion can trigger presence during warm-up. In Demo, wait 30 seconds or select **Skip warm-up**. **Simulate empty room** and **Simulate presence** change the simulated signal independently of motion.

On compatible Direct devices, **Wi-Fi band** shows the confirmed selection alongside the actual band and channel. If the device is on 2.4 GHz, try 5 GHz where coverage allows. Results depend on the radio path. **Apply** requests a temporary band change and interrupts sensing while Wi-Fi reconnects. The browser checks the result on the device. Native restores the previous selection if it cannot reconnect within 60 seconds. A reboot restores the configured startup policy. A pinned access point can restrict the choices. Keep any Wi-Fi Raw peer on the same channel.

The sphere follows the latest filtered sample. The chart shows 60 seconds of CSI filtered at 8–36 cycles/min. It preserves gaps and marks isolated samples. If the device omits `wave_filtered`, the tool can display candidate rates without drawing a waveform. A stale stream, an unknown verdict, or a disconnect clears the readings. **Full screen** is available in supported browsers. Reduced motion keeps the sphere still.

The C5 can report up to two candidate rates. Neither the sign of a sample nor the direction of the sphere indicates inhalation or exhalation. Other movement can produce similar oscillations, and multiple peaks can come from the same source. The tool cannot count people or measure vital signs.

### Device settings and live connections

The confirmation dialogs for clearing Wi-Fi settings, removing MQTT settings, and erasing device data focus **Cancel** when they open. Select the destructive action explicitly to proceed.

The Monitor's Destination MAC menu offers Automatic (AP) and discovered ESPectre sensors, with no manual address entry. A configured MAC remains selected even when its sensor has not been discovered. The menu searches only when its refresh button is clicked. Every click starts a fresh discovery through the connected device, without caching or reusing Find devices results. Search progress appears only on the refresh button, as with the BSSID refresh in Device settings. A failed search, or one that finds no other sensor, shows a short notice. Leaving the Monitor or changing the connection discards the results while preserving the configured MAC, or `auto` when none is configured. The discovery contract and receiver requirements are described in the [discovery reference](../DISCOVERY.md#client-validation-and-fallback).

Live tools share a Local or Demo connection. Remote access is planned and has no relay implementation. The canonical device contract is in the [API reference](../API.md), with discovery rules in the [discovery reference](../DISCOVERY.md).

On devices that advertise `sensing` events, the browser checks calibration when it connects and follows live updates across tools. The same reminder appears for calibration started in Monitor, by another controller such as Home Assistant, or automatically after a settings change. If you are editing a field, the reminder stays in the connection bar so you can finish typing. Select **Show details** to open the reminder or **Hide** to keep working. If Auto-tune is already open, its dialog displays the reminder.

If the Direct event stream receives no data for 30 seconds, the browser treats the connection as lost. This allows for three missed heartbeats. After a reboot, the browser verifies the device again and reads its current settings and calibration cycle.

Connection setup, settings verification, Monitor, diagnostic reports, and Auto-tune share the latest `sensing` state for each connection. When reads overlap, the most recently started read takes precedence. Cancelling a diagnostic report withdraws its pending read and preserves any earlier calibration check.

When `sensing` includes the calibration fields, the browser matches reads and events by cycle ID. A new ID reopens the reminder even if the traffic source stays the same. Late events cannot reopen a finished cycle, replace its result, or close a newer one. If the observed cycle fails, the browser shows one notice when the reminder closes. Cancelled cycles and failures that predate the connection do not trigger notices. A new connection starts with no remembered ID.

On older firmware, an idle event can predate a calibration request or a start detected by a direct read. Until the stream shows the start, the browser checks the device directly before closing the reminder or reporting a threshold. If a read was already in progress when the idle event arrived, the browser checks again if the first response still shows calibration in progress. When reads capture an entire cycle ahead of the stream, the browser verifies the next apparent start. Until the stream first returns to idle, repeated starts can belong to the earlier cycle even if a direct read already shows another source. If the first streamed start disagrees with the source or Wi-Fi raw destination seen in a direct read, the browser checks the device again before trusting the stream. A newer start during verification prompts another check. Cancelling diagnostics cannot make a read that predates the start valid again.

A settings write invalidates older reads, and new reads wait for outstanding writes to finish. Monitor verifies the Wi-Fi raw destination with a direct read. Live updates and background checks preserve the threshold and motion counts while you type. After a failed threshold save or a conflicting update, Monitor reads the threshold again. If another save interrupts that read, Monitor waits for the save and retries the read. Monitor saves both motion counts together and waits for each save before sending the next pair. If the device rejects a save, Monitor discards edits queued during that save and reads both counts again. Edits made during the new read are merged with the confirmed values. If a save succeeds but a different pair arrives, Monitor also preserves edits queued during the save. Until the stream echoes the confirmed pair, Monitor checks conflicting events with another read before using either count. If verification fails, Monitor asks you to retry.

While calibration is active, Monitor prevents another calibration and pauses new Auto-tune comparisons and applications. Diagnostics and traffic settings remain available. After a traffic source or Wi-Fi raw destination change, the reminder reopens when a new cycle ID appears. On older firmware, a change of source or destination can signal a new calibration even without an idle interval.

Monitor requires a direct read confirming that calibration is idle before starting it on a device with `sensing` events. Auto-tune also requires direct reads to save the original settings, check for changes between measurements and before Apply, and verify writes. Auto-tune saves a recovery copy just before the first write. A conflict before that point leaves the other controller’s settings in place without prompting for recovery. Switching from Lightweight to High Accuracy resets the threshold to `0.5`. Auto-tune verifies that value directly. If an event interrupts the first check after a write, Auto-tune waits half a second for further updates and checks again without repeating the write.

Before automatic recovery, Auto-tune checks that the current settings match the last verified configuration or the expected result of an unconfirmed write. If another controller has changed those settings, Auto-tune stops and keeps the saved copy for explicit recovery. After a reconnect, recovery waits for the browser to verify the device again. When switching back to Lightweight triggers calibration, Auto-tune waits for it to finish before restoring the threshold. On firmware with cycle IDs, the next cycle must be a settings change and must finish with success or failure. If another cycle intervenes, Auto-tune keeps the saved settings for explicit recovery. Auto-tune verifies all original settings before clearing the saved copy.

Changing only the sample spacing preserves the Lightweight threshold. If another controller changes that threshold, automatic recovery leaves it in place. Auto-tune checks the device configuration before sampling. A change to the traffic source, sample spacing, or active Wi-Fi raw destination during sampling invalidates the measurement, even if the original value returns before the final check. A new calibration ID during High Accuracy sampling also invalidates the measurement because it indicates an intervening detector change. Auto-tune stops collecting samples as soon as it detects a conflict and checks the current settings before recovery. Auto-tune keeps the destination in memory for comparison and omits it from saved settings, reports, and analytics.

If the connection drops during a measurement, Auto-tune waits up to two minutes for the same device, discards the partial sample, and repeats only that measurement. It resumes up to three times per run. Before resuming, it checks that the device kept the last verified settings, or returned to the original ones after a reboot. Any other change stops the run and keeps the saved copy. If you select **Cancel** while Auto-tune is waiting, it restores the original settings when the device returns. If the connection drops during recovery or Apply, select **Restore settings** after reconnecting. The browser asks for confirmation before closing the page during a run.

### Firmware signature verification

Each installation starts by reloading the selected channel’s catalog, because a deployment removes the images listed by an older one. If the version changed, the installer shows the new one and waits for the user to start again. If the reload fails, nothing is written and the user can try again.

Before erasing or writing flash, the installer authenticates the catalog and checks each downloaded image. [firmware-auth.mjs](assets/js/firmware-auth.mjs) owns the browser verification:

- `verifyCatalog()` verifies the original signed payload bytes with Web Crypto before parsing the payload as JSON. It uses RSA-3072/PSS with SHA-256 and trusted public keys from [firmware-signing-keys.json](assets/firmware-signing-keys.json).
- The signed payload binds the channel, version, release tag, source commit, and artifact identities to their sizes and SHA-256 hashes. Download URLs are excluded so deployment can relocate files without signing them again.
- `verifyArtifact()` checks each image against that signed inventory. Factory images are checked in full, including the bootloader and partition table. `authenticateDownload()` returns the verified bytes to the installer without downloading them again.

In production, unsigned catalogs, unknown keys, unavailable verification keys, invalid signatures, and size or hash mismatches block installation. On `localhost`, `127.0.0.1`, `[::1]`, and `test.espectre.dev`, a failed check offers a one-time confirmation override after all downloads finish. The override is never remembered; download failures always block installation.

These checks trust the website code and public-key registry, and do not prevent replay of an older signed catalog. They are separate from device-side OTA verification; Matter relies on the browser check and has no OTA update path. See [firmware signing](../RELEASING.md#firmware-signing) for key management and [official images and personal builds](../SETUP.md#official-images-and-personal-builds) for installation rules.

## Measurement and consent

[analytics.js](assets/js/analytics.js) manages separate opt-in preferences for website statistics and campaign measurement. Both default to denied and can be changed through Cookie settings. Remarketing and advertising personalization remain disabled; debug hosts never send Ads conversions.

Keep tracking changes within this module's event and parameter allowlists. Never send credentials, device identifiers, network details, pairing codes, raw CSI, or free-form error messages. Analytics sends the initial page view after consent, before tool events; the router reports subsequent route changes and deduplicates its startup view. Legacy hash entries use their destination route. GA4's automatic history-based page views must remain disabled to avoid duplicates.

Interpret firmware installation events as completed operations, not unique people or devices. Separate installation, real-device readiness, SDK link clicks, commercial email clicks, and accepted licensing inquiries when evaluating acquisition. Consent-based collection does not measure every visit. Investigate missing landing pages against session timing and consent before treating them as lost traffic; these client-side ordering guarantees do not reconstruct historical data or control GA4 session expiration.

With website statistics enabled, GA4 records Licensing page prompts (`licensing_cta_click`), plan selections (`licensing_plan_select`), and the first form edit (`commercial_form_start`). Topic values are limited to predefined options. A direct email link click triggers `click_commercial_contact`. Only a Worker response of HTTP 202 with `accepted: true` triggers `generate_lead`. This confirms acceptance for sending. It does not confirm inbox delivery.

With campaign measurement enabled, the site sends each conversion directly to its own Google Ads destination. Under the Contact goal, `Licensing form submitted` is the primary action and fires only after Worker acceptance. `Commercial contact click` measures direct email clicks as a secondary action. `SDK download click` remains secondary. Keep the corresponding GA4 events out of Ads imports to avoid duplicate counts. See the [privacy notice](content/privacy.html).

With consent to website statistics, a Direct session that supports `sensing` events can emit `calibration_observed` once per observed Lightweight calibration. The reminder closes when calibration ends. The browser waits for `ready=true` with the same threshold, detector, and traffic source before reporting. If the ready event has not arrived after three seconds, the browser reads `sensing` once more and discards the observation if it cannot confirm readiness. The browser compares threshold values at the device’s single precision. A pending threshold or detector edit in that tab follows any new cycle that starts before the device responds. The browser keeps an overlapping observation only if the device explicitly rejects every such edit. A disconnect, another calibration, or Auto-tune restoration in the same session discards a pending observation. Demo sessions never report calibration thresholds.

The event includes `detector=lightweight`, the reported `threshold` from 0 to 1, and, when available, `traffic_generator_mode`, `firmware_version`, and the lowercase `chip` identifier used by `device_profile`. The browser uses the ID, reason, and result locally and excludes them from analytics. When the firmware reports a result, only `success` for the observed ID qualifies. Multiple connected tabs can report the same transition. With older firmware a failed calibration can retain the previous threshold and still contribute an observation. An average across these observations describes the thresholds in effect when calibration ended. It cannot establish how often calibration succeeded or how many devices took part.

Monitor Auto-tune emits `autotune_start` once per comparison and `autotune_end` after any required restoration attempt. The end event reports `result` as `success`, `cancelled`, or `failure`. Failures include a `stage` of `prepare`, `test`, `confirm`, or `restore` and a normalized `error_type`. An unsuccessful restoration counts as a failure even after cancellation.

A successful comparison reports a `recommendation` of `change`, `keep`, or `none`. For `change` and `keep`, it includes the recommended `traffic_generator_mode` and `csi_sample_spacing`. Only `change` includes the original pair (`original_traffic_generator_mode` and `original_csi_sample_spacing`) and the differences in median and 10th percentile CSI occupancy (`occupancy_median_delta` and `occupancy_p10_delta`). Each difference uses the confirmation measurements for the recommended settings minus those for the original settings, in percentage points. Individual samples stay local.

The separate `autotune_applied` event carries the pair after the user applies a change and the device settings are verified. Closing or reopening the results leaves the choice open. To measure uptake, compare applied events with end events filtered to `recommendation = change`.

## Licensing email

GitHub Pages serves the [licensing form](https://espectre.dev/licensing/#licensing-contact-title). Only the production site can submit inquiries. Local and validation previews disable sending. The form loads Turnstile on submission using the public **ESPectre Licensing** site key and the action `licensing`.

The shared Cloudflare Worker, its tests, and deployment instructions live in `mercurius-platform/workers/contact/`. This site sends JSON to `/licensing` with `topic`, `email`, optional `company`, `message`, and a single-use `token`. Coordinate topic and endpoint changes with Mercurius Platform. Only HTTP 202 with `accepted: true` confirms acceptance. Keep secrets out of the website and exclude form data from logs and analytics.

## Artifacts and publication

Firmware, SDK archives, and the generated API reference are staged under the ignored `artifacts/` directory. To preview local firmware builds:

```bash
./test/web/generate_firmware_manifest.sh
```

This preserves already staged images; use `--replace` to replace them. SDK distribution and channel details belong in the [SDK guide](../SDK.md#source-bundles).

CI tests and builds the website. Publication workflows stage the firmware and SDK channels, verify the complete site, and pass the resulting archive to GitHub Pages. Deployment and retry instructions are in [website deployment](../RELEASING.md#website-deployment).

## Tests

Run the web tests from the repository root with Node.js 22. The coverage check also uses Python 3 and Git. Both commands run without hardware.

```bash
./test/web/run_tests.sh
./test/web/run_coverage.sh
```

To include the game layout check, set `ESPECTRE_TEST_CHROME` to the path of a Chrome or Chromium executable. The check renders the game fragment and stylesheet offline with a temporary browser profile.

The web badge reports line coverage across every JavaScript module under `docs/web/assets/js/`. The coverage check fails if any module is missing from the report or has no executed lines. When loading scripts in a test VM, run the full source with its real filename so Node can attribute coverage to the correct file.

The same [coverage thresholds](../../test/web/coverage-thresholds.json) apply to the whole site and to each of three modules individually (Direct, firmware verification, and Device settings). CI also checks line coverage across all changes. Locally, the comparison includes staged, unstaged, and new scripts relative to `HEAD`. Set `WEB_COVERAGE_BASE` to compare against another revision. CI uses the pull request base or the previous push tip. For new or rewritten feature branches, it uses the common ancestor with `origin/develop` when available. Deleting a branch or tag introduces no changed lines, so CI compares against `HEAD`. Other runs fall back to the parent commit.

For visual changes, rebuild the affected pages and check them in a browser. Firmware staging is separate from the test run.
