/*
 * ESPectre - Breathing visualization
 *
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';

function breathingSupportsBand() {
    if (!supportsDirectPresence()) return false;
    const caps = directClient.capabilities;
    return caps.features?.wifi_band !== false && Array.isArray(caps.resources)
        && caps.resources.includes('wifi') && directSupportsCommand('set_wifi_band');
}

function breathingBandState() {
    if (route !== 'tool-breathing' || conn.status !== 'connected' || !breathingSupportsBand()) return null;
    const session = directResourceSession(directClient);
    const wifi = session.snapshots.get('wifi');
    if (wifi?.connected !== true || !['2g', '5g'].includes(wifi.band)
            || !['auto', '2g', '5g'].includes(wifi.band_policy)
            || !Number.isInteger(wifi.band_change_id) || wifi.band_change_id < 0 || wifi.band_change_id > 0xffffffff) return null;
    const pending = session.bandWriting || pendingConfigVerification?.action === 'set_wifi_band'
        || wifi.band_change_result === 'pending';
    const busy = !!(pending || pendingConfigVerification || ['verifying', 'rolling_back'].includes(wifi.apply_state));
    return { session, wifi, pending, busy };
}

function breathingBandAllowed(wifi, policy) {
    return policy === 'auto' || (['2g', '5g'].includes(policy) && (!wifi.pinned_bssid || policy === wifi.band));
}

function breathingRenderBand() {
    const panel = $('.js-breathing-band');
    if (!panel) return;
    const state = breathingBandState();
    panel.hidden = !state;
    if (!state) return;
    const { session, wifi, pending, busy } = state;
    const select = $('.js-breathing-policy');
    const pinned = !!wifi.pinned_bssid;
    for (const option of select.options) {
        option.disabled = !breathingBandAllowed(wifi, option.value);
    }
    if (busy || select.dataset.attempt !== String(wifi.band_change_id) || !breathingBandAllowed(wifi, select.value)) {
        select.value = wifi.band_policy;
        select.dataset.attempt = String(wifi.band_change_id);
    }
    select.disabled = busy;
    const changing = select.value !== wifi.band_policy;
    $('.js-breathing-apply').disabled = busy || !changing;
    const channel = wifi.channel > 0 ? ' · Channel ' + wifi.channel : '';
    $('.js-breathing-link').textContent = 'Connected on ' + (wifi.band === '5g' ? '5 GHz' : '2.4 GHz') + channel;
    $('.js-breathing-pin').hidden = !pinned;
    const note = $('.js-breathing-band-note');
    if (pending) {
        note.textContent = 'Checking the Wi-Fi connection…';
    } else if (changing) {
        const sensing = session.snapshots.get('sensing');
        const peer = sensing?.traffic_generator_mode === 'external' || (sensing?.traffic_generator_mode === 'wifi_raw'
            && sensing.traffic_generator_target_mac && sensing.traffic_generator_target_mac !== 'auto');
        const recovery = wifi.band_rollback && wifi.band_rollback_seconds > 0
            ? ' If reconnection fails, the device restores the previous setting after ' + wifi.band_rollback_seconds + ' s.' : '';
        note.textContent = 'Applying reconnects Wi-Fi and restarts sensing. The setting lasts until reboot.'
            + recovery + (peer ? ' Keep any Wi-Fi Raw peer on the same channel.' : '');
    } else if (pinned) {
        note.textContent = 'The pinned access point limits which band you can use.';
    } else {
        note.textContent = wifi.band === '2g'
            ? 'If your network supports 5 GHz, try it for a clearer signal. Results depend on placement.'
            : 'Rebooting restores the configured band setting.';
    }
}

async function breathingApplyBand() {
    const state = breathingBandState();
    if (!state || state.busy) return;
    const { session, wifi } = state;
    const policy = $('.js-breathing-policy').value;
    if (policy === wifi.band_policy || !breathingBandAllowed(wifi, policy)) return;
    session.bandWriting = true;
    breathingRenderBand();
    try {
        await cfgSetWifiBand(wifi, policy);
    } finally {
        session.bandWriting = false;
        breathingRenderBand();
    }
}

function breathingCaption(signal) {
    if (signal?.warmup) return 'Collecting signal';
    if (signal?.status) return signal.status;
    if (!signal?.state) return 'Waiting for signal';
    if (signal.state === 'OFF') return 'No presence';
    if (!signal.rates.length) return 'No steady rhythm';
    return signal.rates.length === 1 ? 'Candidate rate' : 'Candidate rates';
}

// The shared presence stream owns the sample history, expiry, and device clock.
// The sphere interpolates only between received samples. It never synthesizes
// a breathing cycle from the reported spectral peaks.
function breathingUpdate(signal) {
    if (route !== 'tool-breathing' || conn.status !== 'connected') return;
    const stage = $('.js-breathing-stage');
    if (!stage) return;
    const demo = conn.mode === 'demo';
    const unsupported = !demo && !supportsDirectPresence();
    $('.js-breathing-unavailable').hidden = !unsupported;
    stage.hidden = unsupported;
    if (unsupported) return;

    const sample = signal?.points.at(-1)?.filtered;
    const live = Number.isFinite(sample);
    const remaining = signal?.warmup;
    const rates = signal?.rates || [];
    const caption = $('.js-breathing-caption');
    const value = $('.js-breathing-value');
    const unit = $('.js-breathing-unit');
    const status = breathingCaption(signal);
    if (caption.textContent !== status) caption.textContent = status;
    value.textContent = remaining ? String(remaining) : rates.map(rate => rate.toFixed(1)).join(' · ') || '—';
    unit.textContent = remaining ? (remaining === 1 ? 'second left' : 'seconds left') : rates.length ? 'cycles/min' : '';
    stage.dataset.signal = live ? 'live' : remaining ? 'warming' : 'idle';
    $('.js-breathing-orb').style.transform = live ? `scale(${1 + sample * 0.145})` : '';
    $('.js-breathing-source').textContent = demo ? 'Demo' : 'Live Wi-Fi';
    const simulate = $('.js-breathing-demo');
    simulate.hidden = !demo;
    if (demo) simulate.textContent = presenceDemoAction(signal);

    const chart = $('.js-breathing-chart');
    const hint = $('.js-breathing-hint');
    const hasWave = signal?.points.some(point => point.filtered !== null);
    chart.hidden = !hasWave;
    hint.hidden = !!hasWave;
    if (hasWave) {
        drawBreathingTrace(chart, signal);
    } else {
        hint.textContent = remaining ? 'The first reading needs 30 seconds of usable signal.'
            : rates.length ? 'This device reported rates without a filtered waveform.' : 'Waiting for a filtered waveform.';
    }
}

function breathingResize() {
    breathingUpdate(getPresenceSignal());
    breathingRenderBand();
}

function breathingFullscreenActive(stage = $('.js-breathing-stage')) {
    return !!stage && (document.fullscreenElement || document.webkitFullscreenElement) === stage;
}

function breathingSyncFullscreen() {
    const active = breathingFullscreenActive();
    $('.js-breathing-fullscreen').setAttribute('aria-pressed', String(active));
    $('.js-breathing-fullscreen-label').textContent = active ? 'Exit full screen' : 'Full screen';
    breathingResize();
}

async function breathingToggleFullscreen() {
    const stage = $('.js-breathing-stage');
    try {
        if (breathingFullscreenActive(stage)) {
            await (document.exitFullscreen || document.webkitExitFullscreen).call(document);
        } else {
            await (stage.requestFullscreen || stage.webkitRequestFullscreen).call(stage);
        }
    } catch {
        toast('Full screen is unavailable.');
    }
}

function breathingStop() {
    // The script can finish loading before the page fragment, even if the latter fails.
    const stage = $('.js-breathing-stage');
    if (!stage) return;
    if (breathingFullscreenActive(stage)) void breathingToggleFullscreen();
    delete $('.js-breathing-policy')?.dataset.attempt;
    stage.hidden = true;
}

function breathingInit() {
    const stage = $('.js-breathing-stage');
    const fullscreen = $('.js-breathing-fullscreen');
    fullscreen.hidden = !(stage.requestFullscreen || stage.webkitRequestFullscreen)
        || !(document.exitFullscreen || document.webkitExitFullscreen);
    fullscreen.addEventListener('click', breathingToggleFullscreen);
    $('.js-breathing-policy').addEventListener('change', breathingRenderBand);
    $('.js-breathing-apply').addEventListener('click', breathingApplyBand);
    $('.js-breathing-demo').addEventListener('click', () => updateDemoPresence(true));
    document.addEventListener('fullscreenchange', breathingSyncFullscreen);
    document.addEventListener('webkitfullscreenchange', breathingSyncFullscreen);
    window.addEventListener('resize', breathingResize);
}
