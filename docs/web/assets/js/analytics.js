/*
 * ESPectre - Privacy-conscious analytics
 *
 * Google Analytics is enabled only on production and allowlisted debug hosts
 * after explicit consent. Initial views precede tool events; the SPA router
 * reports subsequent views, and static pages report their canonical path.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

const GA_MEASUREMENT_ID = 'G-S0NQNG0V11';
const ANALYTICS_CONSENT_KEY = 'espectre.analytics.consent.v1';
const CONSENT_KEY = 'espectre.consent.v2';
const CONSENT_MAX_AGE = 180 * 24 * 60 * 60 * 1000;
const ADS_ID = 'AW-18265531777';
const ADS_CONVERSIONS = Object.freeze({
    click_commercial_contact: `${ADS_ID}/fzhQCNPViZ0dEIHL14VE`,
    generate_lead: `${ADS_ID}/WccfCLmrh9AdEIHL14VE`,
    sdk_download: `${ADS_ID}/tIafCOz4jp0dEIHL14VE`
});
const SITE_POLICY = window.ESPectreSite;
if (!SITE_POLICY) throw new Error('ESPectre site policy is unavailable');
const IS_STATIC_PAGE = document.documentElement.hasAttribute('data-static-page');
const STATIC_PAGE_SECTION = document.documentElement.dataset.siteSection || 'documentation';
const ANALYTICS_VERSION = '2';

// Keep only public campaign slugs in memory while the visitor decides on consent.
const landingCampaign = (() => {
    const query = new URLSearchParams(window.location.search || '');
    const campaign = {};
    for (const [utm, field] of Object.entries({
        utm_source: 'campaign_source', utm_medium: 'campaign_medium',
        utm_campaign: 'campaign_name', utm_id: 'campaign_id', utm_content: 'campaign_content'
    })) {
        const value = query.get(utm);
        if (value && /^[a-zA-Z][a-zA-Z0-9_-]{0,63}$/.test(value)) campaign[field] = value;
    }
    return campaign;
})();

// Keep click IDs in page memory only until an explicit campaign choice.
// The Google tag can read these from the URL after consent, including after SPA navigation.
let landingClickIds = (() => {
    const input = new URLSearchParams(window.location.search || '');
    const output = new URLSearchParams();
    for (const key of ['gclid', 'gbraid', 'wbraid']) {
        const value = input.get(key);
        if (value && /^[A-Za-z0-9_-]{1,512}$/.test(value)) output.set(key, value);
    }
    return output.toString();
})();

const CAPABILITY_BY_ROUTE = {
    'tool-flash': ['web_serial', 'serial']
};

const ANALYTICS_EVENT_PARAMETERS = Object.freeze({
    autotune_start: [],
    autotune_end: [
        'result', 'recommendation', 'traffic_generator_mode', 'csi_sample_spacing',
        'original_traffic_generator_mode', 'original_csi_sample_spacing',
        'occupancy_median_delta', 'occupancy_p10_delta', 'stage', 'error_type'
    ],
    autotune_applied: ['traffic_generator_mode', 'csi_sample_spacing'],
    calibration_observed: ['threshold', 'detector', 'traffic_generator_mode', 'firmware_version', 'chip'],
    click_commercial_contact: [],
    commercial_form_start: [],
    generate_lead: [],
    licensing_cta_click: ['licensing_topic'],
    licensing_plan_select: ['licensing_topic'],
    click_contact: [],
    click_security: [],
    configure_change: ['action', 'result', 'error_type'],
    device_profile: [
        'tool_name', 'entry_point', 'frontend', 'chip', 'detector', 'protocol_version',
        'firmware_version'
    ],
    firmware_catalog: ['channel', 'result', 'frontend_count', 'artifact_count', 'error_type', 'firmware_version'],
    firmware_install_result: [
        'frontend', 'channel', 'chip', 'result', 'stage', 'duration_ms', 'error_type', 'firmware_version'
    ],
    firmware_install_start: ['frontend', 'channel', 'chip', 'firmware_version'],
    firmware_installer_open: ['frontend', 'channel', 'chip'],
    firmware_usb_result: ['frontend', 'channel', 'chip', 'flow', 'result', 'stage', 'duration_ms', 'error_type'],
    wifi_provision_result: ['frontend', 'chip', 'flow', 'result', 'stage', 'duration_ms', 'error_type'],
    firmware_releases_open: ['frontend', 'channel', 'entry_point'],
    firmware_selection: ['selection_type', 'frontend', 'channel'],
    game_abandon: ['input_mode', 'score', 'distance', 'reason'],
    game_over: ['input_mode', 'score', 'orbs', 'distance'],
    game_start: ['input_mode'],
    local_discovery: [
        'tool_name', 'result', 'method', 'duration_ms', 'network_permission',
        'device_count', 'truncated', 'error_type'
    ],
    matter_qr_read: ['result', 'error_type'],
    ota_update_attempt: ['channel', 'transport', 'input_mode', 'result', 'error_type'],
    ota_update_result: ['result', 'ota_state', 'duration_ms', 'channel', 'error_type'],
    csi_stream: [
        'tool_name', 'entry_point', 'transport', 'input_mode', 'result', 'latency_ms',
        'duration_seconds', 'error_type', 'reason'
    ],
    sdk_download: ['channel', 'format', 'link_text'],
    select_documentation: ['document_name', 'link_text'],
    select_guide: ['guide_name', 'link_text'],
    select_tool: ['tool_name', 'link_text'],
    sensing_change: [
        'tool_name', 'entry_point', 'transport', 'input_mode', 'action', 'result', 'error_type'
    ],
    theremin_configuration: ['control', 'setting_value'],
    tool_capability: ['tool_name', 'capability', 'result'],
    tool_connection: ['tool_name', 'entry_point', 'transport', 'result', 'error_type'],
    tool_demo_start: ['tool_name', 'entry_point'],
    tool_load_error: ['tool_name', 'stage', 'error_type'],
    tool_disconnect: [
        'tool_name', 'entry_point', 'transport', 'input_mode', 'reason', 'duration_seconds'
    ],
    tool_ready: [
        'tool_name', 'entry_point', 'transport', 'input_mode', 'readiness', 'latency_ms'
    ]
});

const ANALYTICS_SAMPLE_SPACING = new Set(['half_slot', 'distinct']);
const ANALYTICS_TRAFFIC_MODES = new Set(['ping', 'dns', 'dns_tcp', 'wifi_raw', 'external']);
const ANALYTICS_CATEGORY_VALUES = Object.freeze({
    action: new Set([
        'clear_mqtt', 'clear_wifi', 'clear_wifi_bssid', 'recalibrate',
        'update_device', 'update_sensing', 'update_mqtt',
        'set_traffic_generator_mode', 'set_wifi_bssid'
    ]),
    licensing_topic: new Set([
        'project', 'feasibility', 'evaluation', 'integration', 'startup', 'product', 'family', 'enterprise'
    ]),
    capability: new Set(['web_serial']),
    channel: new Set(['develop', 'preview', 'release']),
    chip: new Set([
        'c3', 'c5', 'c6', 'esp32', 'esp32-c3', 'esp32-c5', 'esp32-c6', 'esp32-s2',
        'esp32-s3', 'esp32c3', 'esp32c5', 'esp32c6', 'esp32s2', 'esp32s3', 's2', 's3'
    ]),
    control: new Set(['playback', 'waveform']),
    csi_sample_spacing: ANALYTICS_SAMPLE_SPACING,
    detector: new Set(['high_accuracy', 'lightweight', 'unknown']),
    entry_point: new Set(['configure', 'flash', 'game', 'monitor', 'raw-csi', 'theremin']),
    format: new Set(['tar.gz', 'zip']),
    flow: new Set(['flash', 'wifi']),
    frontend: new Set(['custom', 'esphome', 'matter', 'micro', 'native']),
    input_mode: new Set(['demo', 'direct']),
    method: new Set(['browse', 'target']),
    network_permission: new Set(['granted', 'denied', 'prompt', 'unavailable']),
    original_csi_sample_spacing: ANALYTICS_SAMPLE_SPACING,
    original_traffic_generator_mode: ANALYTICS_TRAFFIC_MODES,
    ota_state: new Set([
        'applying', 'checking', 'downloading', 'error', 'idle', 'reboot_scheduled',
        'reconnected', 'starting', 'unknown', 'up_to_date', 'update_available'
    ]),
    protocol_version: new Set(['1', '1.0', 'unknown']),
    readiness: new Set(['csi', 'info', 'motion']),
    recommendation: new Set(['change', 'keep', 'none']),
    reason: new Set([
        'disconnect', 'local_network_denied', 'page_exit', 'reconnect_failed', 'replaced',
        'restart', 'route_change', 'stream_error', 'user', 'wifi_cleared'
    ]),
    result: new Set([
        'accepted', 'already_configured', 'attempt', 'available', 'cancelled', 'empty',
        'failure', 'identified', 'multiple', 'skipped',
        'stopped', 'success', 'unavailable', 'unconfirmed', 'unsupported',
        'validation_failure'
    ]),
    selection_type: new Set(['channel', 'frontend']),
    setting_value: new Set(['sawtooth', 'sine', 'square', 'start', 'stop', 'triangle']),
    stage: new Set([
        'dependency', 'port_selection', 'detection', 'prepare', 'download',
        'erase', 'write', 'reset', 'provision', 'script', 'content', 'initialization',
        'test', 'confirm', 'restore'
    ]),
    tool_name: new Set(['configure', 'flash', 'game', 'monitor', 'raw-csi', 'theremin']),
    traffic_generator_mode: ANALYTICS_TRAFFIC_MODES,
    transport: new Set(['direct_http', 'simulation', 'serial'])
});

const ANALYTICS_ERROR_TYPES = new Set([
    'FirmwareCatalogFormatError', 'FirmwareDownloadError', 'FirmwareLayoutError',
    'FirmwareSignatureError', 'ImprovIncompleteError', 'ImprovUnavailableError',
    'ImprovWifiStoppedError', 'ImprovWrongPortError', 'MatterCodeTimeoutError',
    'SerialDeviceChangedError', 'SerialSessionError', 'UnsupportedChipError', 'UsbFlashReadError', 'UsbPortLostError', 'UsbPortOpenError',
    'UsbResetLostError', 'WebSerialBundleError',
    'BootloaderNotRespondingError', 'ESPError', 'SerialDataError', 'UnexpectedChipIdError',
    'UnexpectedChipMagicError', 'UnsupportedCommandError',
    'improv_bad_hostname', 'improv_invalid_rpc_packet', 'improv_timeout',
    'improv_unable_to_connect', 'improv_unknown_error', 'improv_unknown_rpc_command',
    'AbortError', 'BreakError', 'BufferOverrunError', 'ClientDisconnected', 'DataError',
    'DeviceReportedError', 'Error', 'FramingError', 'InvalidAccessError', 'InvalidStateError',
    'NetworkError', 'NotAllowedError', 'NotConnected', 'NotFoundError', 'NotReadableError',
    'NotSupportedError', 'OperationError', 'ParityError', 'QrRendererMissing', 'QuotaExceededError',
    'RangeError', 'ReferenceError', 'SecurityError', 'StatusTimeout', 'Superseded', 'SyntaxError', 'TimeoutError', 'TypeError', 'UnknownError',
    'VerificationMismatch', 'VerificationRequestFailed', 'VerificationTimeout', 'VerificationUnavailable',
    'WifiRecoveryRequired', 'WifiRolledBack', 'busy', 'busy_raw_collection', 'client_error',
    'conflict', 'connection_failed', 'device_mismatch', 'forbidden', 'frame_too_large', 'handshake_required',
    'internal_error', 'invalid_capabilities', 'invalid_endpoint', 'invalid_envelope',
    'invalid_json', 'invalid_method', 'invalid_params', 'invalid_path', 'invalid_peer_result',
    'invalid_raw_frame', 'invalid_raw_record', 'invalid_raw_session', 'invalid_request_id',
    'invalid_scheme', 'local_network_denied', 'non_local_endpoint', 'not_connected',
    'not_raw_session_owner', 'timeout', 'unavailable', 'unknown', 'unsupported',
    'unsupported_capability', 'unsupported_crypto', 'unsupported_version',
    'settings_changed', 'verification_failed', 'calibration_timeout', 'occupancy_unavailable',
    'sensing_unavailable', 'disconnected'
]);

const ANALYTICS_NUMBER_LIMITS = Object.freeze({
    artifact_count: [0, 1000],
    device_count: [0, 16], // Two browser scans can each return eight distinct devices.
    distance: [0, 1000000000],
    duration_ms: [0, 86400000],
    duration_seconds: [0, 604800],
    frontend_count: [0, 16],
    latency_ms: [0, 86400000],
    occupancy_median_delta: [-100, 100],
    occupancy_p10_delta: [-100, 100],
    orbs: [0, 1000000000],
    score: [0, 1000000000],
    threshold: [0, 1]
});

function normalizeFirmwareVersion(value) {
    if (typeof value !== 'string' || value.length > 48) return 'unknown';
    const match = value.match(/^v?([0-9]{1,2})\.([0-9]{1,3})\.([0-9]{1,3})(?:-(.+))?$/i);
    if (!match) return 'unknown';
    const [, major, minor, patch, suffix = ''] = match;
    if (Number(minor) > 999 || Number(patch) > 999) return 'unknown';
    const core = `${Number(major)}.${Number(minor)}.${Number(patch)}`;
    // Keep the release family without sending the CI run number or commit hash.
    const snapshot = suffix.match(/^(dev|preview)\.[1-9][0-9]{0,4}\+g[0-9a-f]{7}$/);
    if (snapshot) return `${core}-${snapshot[1]}`;
    if (/^(?:(?:alpha|beta|rc)[0-9]*-)?[0-9]{1,6}-g[0-9a-f]{7,40}$/i.test(suffix)) {
        return `${core}-dev`;
    }
    const prerelease = suffix.match(/^(alpha|beta|rc)([0-9]*)$/i);
    if (prerelease && (!prerelease[2] || Number(prerelease[2]) <= 99)) {
        return `${core}-${prerelease[1].toLowerCase()}${prerelease[2]}`;
    }
    if (suffix === 'main' || suffix === 'develop') return `${core}-${suffix}`;
    return suffix ? 'unknown' : core;
}

function normalizeAnalyticsParameter(name, value) {
    const categories = ANALYTICS_CATEGORY_VALUES[name];
    if (categories) {
        if (typeof value !== 'string') return 'unknown';
        const comparison = name === 'chip' ? value.toLowerCase() : value;
        return categories.has(comparison) ? value : 'unknown';
    }
    if (name === 'error_type') {
        if (typeof value !== 'string') return 'unknown';
        return ANALYTICS_ERROR_TYPES.has(value) || /^http_[1-5][0-9]{2}$/.test(value)
            ? value : 'unknown';
    }
    if (name === 'firmware_version') {
        return normalizeFirmwareVersion(value);
    }
    if (name === 'guide_name' || name === 'document_name') {
        return typeof value === 'string' && /^[a-z0-9][a-z0-9_-]{0,63}$/.test(value)
            ? value : 'unknown';
    }
    if (name === 'link_text') {
        if (typeof value !== 'string') return undefined;
        const normalized = value.trim().replace(/\s+/g, ' ').substring(0, 100);
        return normalized || undefined;
    }
    if (name === 'truncated') return typeof value === 'boolean' ? value : undefined;
    const limits = ANALYTICS_NUMBER_LIMITS[name];
    if (limits) {
        return typeof value === 'number' && Number.isFinite(value)
            && value >= limits[0] && value <= limits[1] ? value : undefined;
    }
    return undefined;
}

function sanitizeAnalyticsEvent(eventName, params = {}) {
    const allowed = ANALYTICS_EVENT_PARAMETERS[eventName];
    if (!allowed) return null;
    const source = params && typeof params === 'object' && !Array.isArray(params) ? params : {};
    const sanitized = {};
    for (const name of allowed) {
        if (!Object.hasOwn(source, name)) continue;
        const value = normalizeAnalyticsParameter(name, source[name]);
        if (value !== undefined) sanitized[name] = value;
    }
    if (eventName === 'calibration_observed'
        && (sanitized.detector !== 'lightweight' || sanitized.threshold === undefined)) return null;
    if (eventName === 'autotune_end'
        && (sanitized.result !== 'success' || sanitized.recommendation !== 'change')) {
        delete sanitized.occupancy_median_delta;
        delete sanitized.occupancy_p10_delta;
    }
    return sanitized;
}

const reportedCapabilities = new Set();
let analyticsEnabled = false;
let campaignsEnabled = false;
let googleTagInitialized = false;
let googleTagLoaded = false;
let consentFocusTarget = null;
let pageOnlyConsent = false;
let lastConsent = null;
let lastPageViewPath = null;

function currentRoute() {
    const legacyRoute = window.ESPectreRoutes?.resolveRouteName((window.location.hash || '').slice(1));
    if (['/', '/index.html'].includes(window.location.pathname) && legacyRoute) return legacyRoute;
    return window.ESPectreRoutes?.routeForPath(window.location.pathname) || 'home';
}

function getRouteTitle(route = currentRoute()) {
    const registeredTitle = window.ESPectreRoutes?.title(route);
    if (registeredTitle) return registeredTitle;
    const conventionalPrefix = ['guide-', 'sdk-'].find((prefix) => route.startsWith(prefix));
    if (conventionalPrefix) {
        const slug = route.slice(conventionalPrefix.length);
        const label = slug.replace(/[-_]+/g, ' ').trim();
        if (label) return `${label.charAt(0).toUpperCase()}${label.slice(1)} | ESPectre`;
    }
    return 'ESPectre — Wi-Fi motion sensing';
}

function getSiteSection(route = currentRoute()) {
    if (IS_STATIC_PAGE) return STATIC_PAGE_SECTION;
    return window.ESPectreRoutes?.contentGroup(route) || 'other';
}

function routePath(route) {
    return window.ESPectreRoutes?.get(route)?.staticPath
        || '/';
}

function analyticsAllowedHere() {
    return !window.ESPectreRoutes?.redirecting && SITE_POLICY.analyticsAllowed(window.location);
}

function analyticsDebugEnabled() {
    return SITE_POLICY.analyticsDebug(window.location);
}

function storedConsent() {
    try {
        const raw = window.localStorage.getItem(CONSENT_KEY);
        if (raw !== null) {
            const value = JSON.parse(raw);
            const age = Date.now() - value.updatedAt;
            if (value.version === 2 && typeof value.analytics === 'boolean'
                && typeof value.campaigns === 'boolean' && Number.isFinite(age)
                && age >= 0 && age < CONSENT_MAX_AGE) return value;
            return null;
        }
        const legacy = window.localStorage.getItem(ANALYTICS_CONSENT_KEY);
        if (legacy === 'granted' || legacy === 'denied') {
            return { analytics: legacy === 'granted', campaigns: false, legacy: true };
        }
    } catch (error) {
        // Missing, expired, malformed, or inaccessible preferences never grant consent.
    }
    return null;
}

function saveConsent(preferences) {
    try {
        window.localStorage.setItem(CONSENT_KEY, JSON.stringify({
            version: 2, analytics: preferences.analytics, campaigns: preferences.campaigns,
            updatedAt: Date.now()
        }));
        window.localStorage.removeItem(ANALYTICS_CONSENT_KEY);
        pageOnlyConsent = false;
    } catch (error) {
        // Consent remains valid for the current page when storage is blocked.
        pageOnlyConsent = true;
    }
}

function ensureGtagQueue() {
    window.dataLayer = window.dataLayer || [];
    window.gtag = window.gtag || function () { window.dataLayer.push(arguments); };
}

function loadGoogleTag() {
    if (googleTagLoaded) return;
    const script = document.createElement('script');
    script.async = true;
    script.src = `https://www.googletagmanager.com/gtag/js?id=${analyticsEnabled ? GA_MEASUREMENT_ID : ADS_ID}`;
    script.referrerPolicy = 'strict-origin-when-cross-origin';
    document.head.appendChild(script);
    googleTagLoaded = true;
}

function canonicalPageLocation() {
    return window.location.origin + (IS_STATIC_PAGE ? window.location.pathname : routePath(currentRoute()));
}

function campaignPageLocation() {
    return canonicalPageLocation() + (campaignsEnabled && landingClickIds ? `?${landingClickIds}` : '');
}

function forgetCampaignClickIds() {
    landingClickIds = '';
    if (!window.history?.replaceState) return;
    const url = new URL(window.location.href);
    for (const key of ['gclid', 'gbraid', 'wbraid']) url.searchParams.delete(key);
    window.history.replaceState(window.history.state, '', url.pathname + url.search + url.hash);
}

function clearMeasurementCookies(prefix) {
    for (const entry of document.cookie.split(';')) {
        const name = entry.split('=')[0].trim();
        if (!name.startsWith(prefix)) continue;
        const expiration = `${name}=; Max-Age=0; Path=/; SameSite=Lax`;
        document.cookie = expiration;
        document.cookie = `${expiration}; Domain=${window.location.hostname}`;
        document.cookie = `${expiration}; Domain=.espectre.dev`;
    }
}

function applyConsent(preferences, { sendPageView = true } = {}) {
    if (!analyticsAllowedHere()) return;
    const wasEnabled = analyticsEnabled;
    analyticsEnabled = preferences.analytics === true;
    campaignsEnabled = preferences.campaigns === true;
    window[`ga-disable-${GA_MEASUREMENT_ID}`] = !analyticsEnabled;
    if (!analyticsEnabled) {
        lastPageViewPath = null;
        clearMeasurementCookies('_ga');
    }
    if (!campaignsEnabled) clearMeasurementCookies('_gcl');
    if (!googleTagInitialized && !analyticsEnabled && !campaignsEnabled) return;

    ensureGtagQueue();
    if (!googleTagInitialized) {
        window.gtag('consent', 'default', {
            analytics_storage: 'denied', ad_storage: 'denied',
            ad_user_data: 'denied', ad_personalization: 'denied'
        });
    }
    window.gtag('consent', 'update', {
        analytics_storage: analyticsEnabled ? 'granted' : 'denied',
        ad_storage: campaignsEnabled ? 'granted' : 'denied',
        ad_user_data: campaignsEnabled ? 'granted' : 'denied',
        ad_personalization: 'denied'
    });
    window.gtag('set', 'ads_data_redaction', !campaignsEnabled);
    window.gtag('set', 'url_passthrough', false);
    // Keep arbitrary query parameters and contact details out of shared tag context.
    window.gtag('set', 'page_location', campaignPageLocation());
    let referrer = '';
    try { referrer = new URL(document.referrer).origin; } catch (error) { /* No referrer. */ }
    window.gtag('set', 'page_referrer', referrer);
    if (!googleTagInitialized) {
        window.gtag('js', new Date());
        googleTagInitialized = true;
    }
    if (analyticsEnabled) {
        const config = {
            send_page_view: false, groups: 'analytics',
            allow_google_signals: false, allow_ad_personalization_signals: false,
            page_location: canonicalPageLocation(), ...landingCampaign
        };
        if (analyticsDebugEnabled()) config.debug_mode = true;
        window.gtag('config', GA_MEASUREMENT_ID, config);
    }
    // Debug hosts never send events to production Google Ads conversion actions.
    if (campaignsEnabled && !analyticsDebugEnabled()) {
        window.gtag('config', ADS_ID, {
            groups: 'campaigns', send_page_view: false,
            allow_ad_personalization_signals: false,
            page_location: campaignPageLocation()
        });
    }
    if (analyticsEnabled || (campaignsEnabled && !analyticsDebugEnabled())) loadGoogleTag();
    if (analyticsEnabled && !wasEnabled && sendPageView) {
        if (IS_STATIC_PAGE) sendStaticPageView();
        else sendRoutePageView();
    }
}

// These helpers keep analytics-only callers independent of campaign consent.
function enableAnalytics(options = {}) {
    applyConsent({ analytics: true, campaigns: campaignsEnabled }, options);
}

function disableAnalytics() {
    applyConsent({ analytics: false, campaigns: campaignsEnabled }, { sendPageView: false });
}

function trackCampaignConversion(eventName) {
    const destination = ADS_CONVERSIONS[eventName];
    if (!campaignsEnabled || !destination || analyticsDebugEnabled()) return false;
    window.gtag('event', 'conversion', {
        send_to: destination, page_location: campaignPageLocation(),
        allow_ad_personalization_signals: false
    });
    return true;
}

function updatePageConfig(pageLocation, pageTitle, contentGroup) {
    window.gtag('config', GA_MEASUREMENT_ID, {
        update: true,
        send_page_view: false,
        allow_google_signals: false,
        allow_ad_personalization_signals: false,
        page_location: pageLocation,
        page_title: pageTitle,
        content_group: contentGroup
    });
}

function sendStaticPageView() {
    lastPageViewPath = window.location.pathname;
    const pageLocation = window.location.origin + window.location.pathname;
    updatePageConfig(pageLocation, document.title, STATIC_PAGE_SECTION);
    window.gtag('event', 'page_view', {
        send_to: GA_MEASUREMENT_ID,
        page_location: pageLocation,
        page_path: window.location.pathname,
        page_title: document.title,
        content_group: STATIC_PAGE_SECTION
    });
}

function sendRoutePageView(route = currentRoute()) {
    const path = routePath(route);
    lastPageViewPath = path;
    const pageLocation = window.location.origin + path;
    const pageTitle = getRouteTitle(route);
    const contentGroup = getSiteSection(route);
    updatePageConfig(pageLocation, pageTitle, contentGroup);
    window.gtag('event', 'page_view', {
        send_to: GA_MEASUREMENT_ID,
        page_location: pageLocation,
        page_path: path,
        page_title: pageTitle,
        content_group: contentGroup
    });
}

function trackEvent(eventName, params = {}) {
    if (!analyticsEnabled) return false;
    const sanitized = sanitizeAnalyticsEvent(eventName, params);
    if (!sanitized) {
        console.warn(`Analytics event rejected: ${String(eventName)}`);
        return false;
    }
    // A tool can finish initialization before the SPA router reports its first view.
    if (lastPageViewPath === null) {
        if (IS_STATIC_PAGE) sendStaticPageView();
        else sendRoutePageView();
    }
    window.gtag('event', eventName, {
        send_to: GA_MEASUREMENT_ID,
        content_group: getSiteSection(),
        analytics_version: ANALYTICS_VERSION,
        ...sanitized
    });
    return true;
}

function trackRouteView(route = currentRoute(), { sendPageView = true } = {}) {
    if (!analyticsEnabled) return;
    if (sendPageView && lastPageViewPath !== routePath(route)) sendRoutePageView(route);

    const capability = CAPABILITY_BY_ROUTE[route];
    if (!capability || reportedCapabilities.has(route)) return;
    reportedCapabilities.add(route);
    trackEvent('tool_capability', {
        tool_name: window.ESPectreRoutes?.get(route)?.analyticsName || route,
        capability: capability[0],
        result: capability[1] in navigator ? 'available' : 'unavailable'
    });
}

function linkText(link) {
    const heading = link.querySelector('h1, h2, h3, .doc-link-title');
    return (heading || link).textContent.trim().replace(/\s+/g, ' ').substring(0, 100);
}

function showConsentBanner({ customize = false, focusTarget = null } = {}) {
    const banner = document.querySelector('.js-consent-banner');
    if (!banner) return;
    consentFocusTarget = focusTarget;
    banner.hidden = false;
    const panel = document.querySelector('.js-consent-preferences');
    if (panel) panel.hidden = !customize;
    const button = document.querySelector('.js-consent-customize');
    button?.setAttribute('aria-expanded', String(customize));
    const analytics = document.querySelector('.js-consent-analytics');
    const campaigns = document.querySelector('.js-consent-campaigns');
    if (analytics) analytics.checked = analyticsEnabled;
    if (campaigns) campaigns.checked = campaignsEnabled;
    if (customize) analytics?.focus();
}

function hideConsentBanner() {
    const banner = document.querySelector('.js-consent-banner');
    if (banner) banner.hidden = true;
    consentFocusTarget?.focus?.();
    consentFocusTarget = null;
}

function commitConsent(preferences) {
    saveConsent(preferences);
    lastConsent = preferences;
    if (!preferences.campaigns) forgetCampaignClickIds();
    applyConsent(preferences);
    hideConsentBanner();
}

function restoreConsent({ initial = false } = {}) {
    const consent = storedConsent();
    // Leave an open draft alone unless the saved choice changed, expired, or disappeared.
    if (!initial && consent?.analytics === lastConsent?.analytics
            && consent?.campaigns === lastConsent?.campaigns && consent?.legacy === lastConsent?.legacy) return;
    lastConsent = consent;
    if (consent) {
        if (!consent.campaigns && !consent.legacy) forgetCampaignClickIds();
        applyConsent(consent);
    } else if (!initial && (analyticsEnabled || campaignsEnabled)) {
        // A previously valid choice has expired, been removed, or become unreadable.
        forgetCampaignClickIds();
        applyConsent({ analytics: false, campaigns: false });
    }
    if (!consent || consent.legacy) showConsentBanner();
    else hideConsentBanner();
}

function initializeConsentControls() {
    const bind = (selector, handler) => document.querySelectorAll(selector).forEach(
        (button) => button.addEventListener('click', handler)
    );
    bind('.js-consent-accept', () => commitConsent({ analytics: true, campaigns: true }));
    bind('.js-consent-reject', () => commitConsent({ analytics: false, campaigns: false }));
    bind('.js-consent-customize', (event) => showConsentBanner({
        customize: true, focusTarget: consentFocusTarget || event.currentTarget
    }));
    bind('.js-consent-save', () => commitConsent({
        analytics: document.querySelector('.js-consent-analytics')?.checked === true,
        campaigns: document.querySelector('.js-consent-campaigns')?.checked === true
    }));
    if (!analyticsAllowedHere()) {
        hideConsentBanner();
        return;
    }
    window.addEventListener('storage', ({ key, storageArea }) => {
        if (key !== null && key !== CONSENT_KEY && key !== ANALYTICS_CONSENT_KEY) return;
        if (storageArea !== window.localStorage) return;
        pageOnlyConsent = false;
        restoreConsent();
    });
    window.addEventListener('pageshow', (event) => {
        // A page in the back-forward cache can miss changes made by another tab.
        if (event.persisted && !pageOnlyConsent) restoreConsent();
    });
    restoreConsent({ initial: true });
}

function initializeAutoTracking() {
    document.addEventListener('click', (event) => {
        if (event.target.closest('.js-cookie-settings')) {
            event.preventDefault();
            showConsentBanner({ customize: true, focusTarget: event.target.closest('.js-cookie-settings') });
            return;
        }
        const link = event.target.closest('a[href]');
        const href = link?.getAttribute('href') || '';
        if (link?.dataset.analyticsContact === 'commercial' && href.toLowerCase().startsWith('mailto:')) {
            trackCampaignConversion('click_commercial_contact');
            trackEvent('click_commercial_contact');
            return;
        }
        if (!link) return;
        if (href.toLowerCase().startsWith('mailto:contact@')) {
            trackEvent('click_contact');
            return;
        }
        if (href.toLowerCase().startsWith('mailto:security@')) {
            trackEvent('click_security');
            return;
        }

        let url;
        try {
            url = new URL(link.href, window.location.origin);
        } catch (error) {
            return;
        }

        const guideName = url.origin === window.location.origin
            ? window.ESPectreRoutes?.guideNameForPath(url.pathname)
            : '';
        if (guideName) {
            trackEvent('select_guide', {
                guide_name: guideName,
                link_text: linkText(link)
            });
            return;
        }

        const documentName = url.origin === window.location.origin
            ? window.ESPectreRoutes?.documentNameForPath(url.pathname)
            : '';
        if (documentName) {
            trackEvent('select_documentation', {
                document_name: documentName,
                link_text: linkText(link)
            });
            return;
        }

        if (ANALYTICS_CATEGORY_VALUES.channel.has(link.dataset.sdkChannel)
            && ANALYTICS_CATEGORY_VALUES.format.has(link.dataset.sdkFormat)) {
            trackCampaignConversion('sdk_download');
            trackEvent('sdk_download', {
                channel: link.dataset.sdkChannel,
                format: link.dataset.sdkFormat,
                link_text: linkText(link)
            });
            return;
        }

        const hashRoute = url.hash.replace(/^#/, '');
        const legacyRoute = url.pathname === '/' && window.ESPectreRoutes?.has(hashRoute)
            ? hashRoute
            : '';
        const route = url.origin === window.location.origin
            ? (legacyRoute || window.ESPectreRoutes?.routeForPath(url.pathname))
            : '';
        if (window.ESPectreRoutes?.groupOf(route) === 'tools') {
            const toolName = window.ESPectreRoutes.get(route)?.analyticsName || route;
            trackEvent('select_tool', { tool_name: toolName, link_text: linkText(link) });
        } else if (route === 'guides') {
            const routePath = window.ESPectreRoutes.get(route)?.staticPath || '';
            const guideName = window.ESPectreRoutes.guideNameForPath(routePath);
            if (guideName) {
                trackEvent('select_guide', { guide_name: guideName, link_text: linkText(link) });
            }
        } else if (route === 'sdk' || route.startsWith('sdk-')) {
            const routePath = window.ESPectreRoutes.get(route)?.staticPath || '';
            const documentName = window.ESPectreRoutes.documentNameForPath(routePath);
            if (documentName) {
                trackEvent('select_documentation', {
                    document_name: documentName,
                    link_text: linkText(link)
                });
            }
        }
    });
}

// The router preserves only validated click IDs in the current page URL while the
// visitor decides. They are neither written to storage nor forwarded before consent.
window.espectreCampaignSearch = () => landingClickIds;
window.trackLicensingLead = () => {
    trackEvent('generate_lead');
    trackCampaignConversion('generate_lead');
};
window.trackEvent = trackEvent;
window.trackRouteView = trackRouteView;
window.getSiteSection = getSiteSection;
window.getRouteTitle = getRouteTitle;
document.addEventListener('DOMContentLoaded', async () => {
    try {
        await window.ESPectreRoutesReady;
    } catch (error) {
        console.error('Analytics disabled because route metadata is unavailable:', error);
        return;
    }
    if (window.ESPectreRoutes?.redirecting) return;
    initializeConsentControls();
    initializeAutoTracking();
});
