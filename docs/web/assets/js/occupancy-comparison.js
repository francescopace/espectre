// SPDX-License-Identifier: GPL-3.0-only
// Commercial licensing available under separate agreement; see LICENSING.md.
'use strict';

const occupancyComparison = (() => {
    const generators = ['ping', 'dns', 'dns_tcp', 'wifi_raw'];
    const spacings = ['half_slot', 'distinct'];
    const sampleMs = 30000;
    const settleMs = 3000;
    // The connection gives up on its own before this limit.
    const reconnectWaitMs = 120000;
    const maxResumes = 3;
    const reconnectMessage = 'Connection lost. Waiting for the device to reconnect…';
    const stepLabels = { waiting: 'Waiting', active: 'In progress', done: 'Done', skipped: 'Skipped', stopped: 'Stopped', pending: 'Needs recovery' };
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const key = id => 'espectre.occupancy.restore.' + id;
    const failure = (code, message) => Object.assign(new Error(message), { code });
    const calibrationHint = 'Calibrating. Stay still and keep the room free of movement until calibration finishes.';
    let active = null;
    let view = null;
    // Keep the destination out of checkpoints, reports, analytics, and writes.
    const rawDestinations = new WeakMap();
    const destinationChanged = 'The Wi-Fi raw destination changed. Run the comparison again.';

    function supported(client) {
        const caps = client?.capabilities;
        const op = caps?.operations?.find(o => o.name === 'update_sensing');
        return !!op && caps.features?.csi_sample_spacing === true
            && caps.resources?.includes('diagnostics')
            && ['detector', 'threshold', 'traffic_generator_mode', 'csi_sample_spacing']
                .every(field => !op.fields || op.fields.includes(field));
    }

    function saved(id) {
        try { return JSON.parse(localStorage.getItem(key(id))); }
        catch { return null; }
    }

    function clearCheckpoint(run) {
        // Only discard this run's copy. Storage can disappear or become
        // read-only after the device has already confirmed a successful write.
        try {
            if (JSON.stringify(saved(run.id)) === JSON.stringify(run.original)) localStorage.removeItem(key(run.id));
        } catch { /* Cleanup cannot undo a verified Apply or restoration. */ }
    }

    function verifiedConnection() {
        return conn.mode === 'direct' && directClient?.connected && directClient.compatible === true;
    }

    function same(run) {
        // Reconnecting reuses the client, but opens a new stream and verifies the peer again.
        return verifiedConnection() && directClient === run.client && conn.deviceId === run.id
            && directResourceSession(run.client) === run.session;
    }

    // A measurement can be repeated after a connection loss, unless a conflict
    // or a cancellation already ended it.
    function canResume(run) {
        return !!run.resumable && !run.cancelled && !run.destinationChanged
            && !run.measurement?.interrupted && run.resumes < maxResumes;
    }

    // The page sees a connection loss before the run does.
    function reconnecting(run) {
        return !!run.waiting || (run === active && conn.status === 'connecting' && canResume(run));
    }

    // A run keeps the dialog, the controls lock, and Cancel while its device
    // reconnects, and if the new session starts before the run notices the loss.
    function owns(run) {
        return same(run) || ((reconnecting(run) || (run === active && verifiedConnection()))
            && directClient === run.client && conn.deviceId === run.id);
    }

    function check(run) {
        if (!same(run)) throw failure('disconnected', 'Reconnect to the original device to restore its settings.');
        if (run.cancelled && !run.restoring) throw new Error('Comparison cancelled.');
    }

    async function request(run, method, resource, data = {}) {
        check(run);
        const options = { timeoutMs: 4500 };
        const result = method === 'patch' && resource === 'sensing'
            ? await writeSensing(run.client, data, options)
            : await run.client.request(method, resource, data, options);
        check(run);
        return result;
    }

    const transient = error => ['timeout', 'connection_failed', 'http_503', 'http_429'].includes(error.code);

    async function read(run, { requireResponse = true, readiness = false } = {}) {
        for (let attempt = 0; ; attempt++) {
            check(run);
            try {
                const state = await readSensing(run.client, {
                    timeoutMs: 4500, refreshControls: run.action === 'apply' || run.restoring, requireResponse
                });
                check(run);
                if (state && (run.restoring || readiness)) observeSensing(run, state);
                if (!readiness && requireResponse && state && rawDestinations.has(run)
                        && (run.action === 'apply' || state.traffic_generator_mode === 'wifi_raw' || run.winner?.traffic_generator_mode === 'wifi_raw')) {
                    checkRawDestination(run, state);
                }
                return state;
            } catch (error) {
                if (!transient(error) || attempt >= 3 || (!run.original && calibrationActive())) throw error;
                await pause(1000);
            }
        }
    }

    // An event can arrive late on the stream. Never save or write settings
    // based on an event that displaced the GET, even if its values look right.
    async function confirmedRead(run) {
        const state = await read(run);
        if (state) return state;
        if (!run.original && calibrationActive()) return;
        const retry = await read(run);
        if (!retry) throw failure('settings_changed', 'Could not confirm the current sensing settings.');
        return retry;
    }

    function matches(state, fields) {
        // Compare the values read from the same device at its native precision.
        // An absolute tolerance could treat a small positive threshold as zero.
        return Object.entries(fields).every(([k, v]) => k === 'threshold'
            ? Number.isFinite(state[k]) && Math.fround(state[k]) === Math.fround(v) : state[k] === v);
    }

    function config(state) {
        return { detector: state.detector, threshold: state.threshold,
            traffic_generator_mode: state.traffic_generator_mode, csi_sample_spacing: state.csi_sample_spacing };
    }

    function pair(state) {
        return { traffic_generator_mode: state.traffic_generator_mode, csi_sample_spacing: state.csi_sample_spacing };
    }

    function hasFixedRawDestination(state) {
        const target = state.traffic_generator_target_mac;
        return state.traffic_generator_mode === 'wifi_raw' && !!target && target !== 'auto';
    }

    function checkRawDestination(run, state) {
        const target = state.traffic_generator_target_mac;
        if (!rawDestinations.has(run)) rawDestinations.set(run, target);
        else if (run.destinationChanged || rawDestinations.get(run) !== target) {
            // This invalidates raw measurements. Restoration does not write the
            // destination, so it can safely continue if the other fields match.
            run.destinationChanged = true;
            if (!run.restoring) throw failure('settings_changed', destinationChanged);
        }
    }

    function observeSensing(run, state, { event = false } = {}) {
        // A change can revert before the final GET. Watch every accepted
        // snapshot, allowing the preceding pair's events to drain during setup.
        const measurement = run.measurement;
        if (measurement?.expected && (!event || measurement.end !== null)) {
            if (!matches(state, measurement.expected)) measurement.interrupted = true;
            if (measurement.expected.traffic_generator_mode === 'wifi_raw' && state.traffic_generator_mode === 'wifi_raw'
                    && rawDestinations.get(run) !== state.traffic_generator_target_mac) {
                run.destinationChanged = true;
                measurement.interrupted = true;
            }
        }
        // Lightweight may publish its default before calibration starts.
        // Only accept a threshold from the expected restoration cycle.
        const expected = run.pending ?? run.verified;
        if (expected?.detector !== 'lightweight' || 'threshold' in expected || !matches(state, expected)) return;
        const cycle = run.restoreCycle;
        if (!cycle || (cycle.previous !== undefined && state.calibration_id === cycle.previous)) return;
        if (state.calibrating) {
            cycle.started = true;
            return;
        }
        if (!cycle.started && !state.ready && state.calibration_result !== 'success'
                && state.calibration_result !== 'failure') return;
        if (Number.isFinite(state.threshold)) expected.threshold = state.threshold;
    }

    function stableSettings(state, expected) {
        const settings = { ...config(state), enabled: state.enabled, mode: state.mode };
        // A detector or source switch may report idle before Lightweight recalibrates.
        if (state.detector === 'lightweight' && (state.calibrating || (expected && !('threshold' in expected)))) {
            delete settings.threshold;
        }
        return settings;
    }

    function label(fields) {
        const source = { ping: 'Ping', dns: 'DNS (UDP)', dns_tcp: 'DNS (TCP)', wifi_raw: 'Wi-Fi raw', external: 'External' };
        const labels = $('.js-occ-results').dataset;
        return source[fields.traffic_generator_mode] + ' / ' + (fields.csi_sample_spacing === 'half_slot' ? labels.halfSlot : labels.distinct);
    }

    async function change(run, fields, state) {
        const before = state ?? await confirmedRead(run);
        check(run);
        // After an inconclusive write, automatic recovery may see either side
        // of that write. A third configuration requires explicit recovery.
        const prior = run.restoring && run.pending && matches(before, run.pending) ? run.pending : run.verified;
        if (prior && !matches(before, prior)) {
            throw failure('settings_changed', 'Sensing settings changed before the write.');
        }
        if (before.traffic_generator_mode === 'wifi_raw' || fields.traffic_generator_mode === 'wifi_raw') {
            checkRawDestination(run, before);
        }
        run.verified = stableSettings(before, prior);
        run.pending = null;
        // Explicit recovery can reconnect in the middle of an existing
        // calibration. Keep its identity until a write starts a replacement.
        if (run.restoring && !run.restoreCycle && before.calibrating && run.original.detector === 'lightweight') {
            run.restoreCycle = { id: before.calibration_id, reason: before.calibration_reason, started: true };
        }
        if (matches(before, fields)) return;
        const expected = { ...run.verified, ...fields };
        if (fields.detector === 'high_accuracy') {
            // The firmware resets to HIGH_ACCURACY_DEFAULT_THRESHOLD. Its first
            // event can be stale, lost, or already include another controller's edit.
            expected.threshold = 0.5;
        } else if (fields.detector || (before.detector === 'lightweight'
                && expected.traffic_generator_mode !== before.traffic_generator_mode)) {
            delete expected.threshold;
            if (run.restoring && before.enabled && expected.detector === 'lightweight') {
                // Only the immediate successor can be our settings change,
                // including when the stream skipped the entire calibration.
                const previous = before.calibration_id;
                const id = previous === undefined ? undefined : previous === 0xffffffff ? 1 : previous + 1;
                run.restoreCycle = { previous, id, reason: 'settings_change', started: false };
            }
        }
        // A run that only observed settings has nothing to restore. Another
        // tab may have started a comparison while we measured the first pair.
        const checkpoint = saved(run.id);
        const firstWrite = !run.restoring && !run.checkpoint;
        if (checkpoint && (firstWrite || JSON.stringify(checkpoint) !== JSON.stringify(run.original))) {
            throw failure('settings_changed', 'Another comparison needs recovery.');
        }
        if (firstWrite) {
            localStorage.setItem(key(run.id), JSON.stringify(run.original));
            run.checkpoint = true;
        }
        let writeError;
        const previouslyChanged = run.changed;
        // A timeout can hide a committed write. Only a definite rejection or
        // a verified unchanged configuration can rule it out.
        run.changed = true;
        run.pending = expected;
        const patch = fields.traffic_generator_mode === 'wifi_raw' && hasFixedRawDestination(before)
            ? { csi_sample_spacing: fields.csi_sample_spacing } : fields;
        try { await request(run, 'patch', 'sensing', patch); }
        catch (error) {
            if (/^http_4\d\d$/.test(error.code)) {
                run.changed = previouslyChanged;
                run.pending = null;
            }
            if (!transient(error)) throw error;
            writeError = error;
        }
        // Repeat the GET once, never the PATCH. A second displaced GET cannot
        // verify the write or establish that a rollback would be safe.
        let actual = await read(run);
        // A source change can publish its configuration and reset readiness
        // in separate events. Let that burst drain before the independent GET.
        if (!actual) await pause(500);
        if (writeError || !actual || !matches(actual, expected)) actual = await read(run);
        if (!actual) throw failure('settings_changed', 'Could not confirm the current sensing settings.');
        run.pending = null;
        if (!matches(actual, expected)) {
            if (!matches(actual, config(before))) throw failure('settings_changed', 'Sensing settings changed during the write.');
            run.changed = previouslyChanged;
            throw writeError ?? failure('verification_failed', 'Device settings could not be verified.');
        }
        run.verified = stableSettings(actual, expected);
        run.changed = true;
    }

    function restoredIdle(run, state) {
        if (!state || state.calibrating || calibrationActive()) return false;
        const cycle = run.restoreCycle;
        if (cycle?.id === undefined) return true;
        if (state.calibration_id === cycle.previous) return false;
        if (state.calibration_id !== cycle.id || state.calibration_reason !== cycle.reason
                || !['success', 'failure'].includes(state.calibration_result)) {
            throw failure('settings_changed', 'Calibration changed during restoration.');
        }
        return true;
    }

    async function restore(run) {
        run.restoring = true;
        const original = run.original;
        await change(run, pair(original));
        await change(run, { detector: original.detector });
        // Detector and threshold events can both report idle just before Lightweight
        // starts calibrating. Only an uninterrupted GET can confirm restoration.
        const deadline = Date.now() + 90000;
        let verified;
        for (;;) {
            const state = await read(run);
            if (restoredIdle(run, state)) {
                if (!matches(state, { ...pair(original), detector: original.detector }))
                    throw failure('settings_changed', 'Sensing settings changed during restoration.');
                await change(run, { threshold: original.threshold }, state);
                verified = await confirmedRead(run);
                if (restoredIdle(run, verified)) break;
            }
            status(run, calibrationHint);
            if (Date.now() >= deadline) throw failure('calibration_timeout', 'Calibration still running. Retry restoration.');
            await pause(1000);
        }
        if (!matches(verified, original)) throw failure('verification_failed', 'Restoration could not be verified.');
        check(run);
        clearCheckpoint(run);
    }

    const percent = value => (100 * value).toFixed(1) + '%';

    function duration(ms) {
        const seconds = Math.max(0, Math.ceil(ms / 1000));
        const units = $('.js-occ-eta').dataset;
        return seconds < 60 ? seconds + units.seconds : Math.floor(seconds / 60) + units.minutes + ' ' + seconds % 60 + units.seconds;
    }

    function renderMeasurement(measurement) {
        $('.js-occ-measure').hidden = !measurement;
        if (!measurement) return;
        const { end, remainingPairs, samples, mayConfirm } = measurement;
        const progress = $('.js-occ-progress');
        const left = end == null ? sampleMs : Math.max(0, end - Date.now());
        progress.max = sampleMs;
        if (end == null) progress.removeAttribute('value');
        else progress.value = sampleMs - left;
        const count = $('.js-occ-sample-count');
        count.textContent = end == null ? 'Waiting for the device' : samples + ' ' + (samples === 1 ? count.dataset.one : count.dataset.many);
        $('.js-occ-clock').textContent = end == null ? 'Applying settings and waiting for fresh CSI.'
            : duration(left) + ' left in this 30-second measurement';
        const remaining = left + remainingPairs * (sampleMs + settleMs);
        const estimate = duration(remaining) + (mayConfirm ? '–' + duration(remaining + 2 * (sampleMs + settleMs)) : '');
        $('.js-occ-eta').textContent = 'Est. testing time left: ' + estimate;
    }

    function sync() {
        const connected = verifiedConnection();
        const busy = !!active;
        const report = $('.js-mon-report-start');
        if (report) report.disabled = !connected || busy || !!monitorReportSampling;
        const panel = $('.js-occ-panel');
        if (!panel) return;
        const live = connected && !!conn.deviceId;
        const demo = conn.mode === 'demo';
        const pending = live && saved(conn.deviceId);
        const waiting = busy && reconnecting(active) && owns(active);
        panel.hidden = !demo && !waiting && (!live || (!pending && !supported(directClient)));
        const controls = $('.live-sensing-controls');
        if (controls) controls.inert = busy && owns(active);
        const dialog = $('.js-occ-dialog');
        const opener = $('.js-occ-start');
        const actions = opener.dataset;
        actions.start ??= opener.textContent;
        if (demo) {
            if (dialog?.open) dialog.close();
            opener.textContent = actions.start;
            opener.disabled = true;
            return;
        }
        if (live && view && !owns(view)) {
            if (dialog?.open && (!pending || conn.deviceId !== view.id)) dialog.close();
            view = null;
        }
        if (dialog?.open && live && panel.hidden) dialog.close();
        if (panel.hidden && !dialog?.open) return;
        const current = view;
        const calibrating = live && calibrationActive();
        const blocked = !!monitorReportSampling || calibrating;
        const hasResults = current && !current.deferred;
        opener.textContent = busy && owns(active) ? actions.progress : pending ? actions.recovery : hasResults ? actions.results : actions.start;
        opener.disabled = (busy && !owns(active)) || (blocked && !hasResults && !pending);
        $('.js-occ-again').hidden = !live || busy || !!pending || !current;
        $('.js-occ-again').disabled = blocked;
        $('.js-occ-cancel').hidden = !busy || !owns(active) || active.restoring || active.action !== 'compare';
        $('.js-occ-cancel').disabled = !!active?.cancelled;
        $('.js-occ-restore').hidden = !pending || busy;
        $('.js-occ-apply').hidden = !live || !current?.winner || !!pending || busy;
        $('.js-occ-apply').disabled = blocked;
        $('.js-occ-restore').disabled = !!monitorReportSampling;
        let message = current?.status || (pending ? 'A previous comparison needs restoration.' : '');
        if (calibrating) message = pending && !busy ? message + ' ' + calibrationHint : calibrationHint;
        const notice = $('.js-occ-status');
        if (waiting && !active.waiting) message = reconnectMessage;
        else if (!live && !waiting) message = current && saved(current.id) ? notice.dataset.reconnect : notice.dataset.disconnected;
        if (notice.textContent !== message) notice.textContent = message;
        $('.js-occ-steps').hidden = !current?.steps;
        for (const [step, state] of Object.entries(current?.steps || {})) {
            const badge = $('.js-occ-' + step);
            badge.dataset.state = state;
            badge.textContent = stepLabels[state];
        }
        renderMeasurement(live && !current?.cancelled ? current?.measurement : null);
        $('.js-occ-detail').hidden = !current?.rows.length;
        const results = $('.js-occ-results');
        results.textContent = (current?.rows || []).map(row =>
            (row.repeat ? results.dataset.confirmation + ' · ' : '') + label(row) + (row.samples ? ' — median ' + percent(row.median) + ', P10 ' + percent(row.p10)
                + ' (' + row.samples + ' samples)' : ' — ' + row.reason)
        ).join('\n');
    }

    function status(run, message) {
        if (run.status === message) return;
        run.status = message;
        sync();
    }

    function score(values) {
        const sorted = values.toSorted((a, b) => a - b);
        const quantile = q => {
            const pos = (sorted.length - 1) * q;
            return sorted[Math.floor(pos)] + (sorted[Math.ceil(pos)] - sorted[Math.floor(pos)]) * (pos % 1);
        };
        return { samples: values.length, median: quantile(0.5), p10: quantile(0.1) };
    }

    // Require two percentage points above the baseline. Use the lower tail for near ties.
    function improves(candidate, baseline) {
        if (!candidate?.samples || candidate.ready === false || !baseline?.samples) return false;
        return candidate.median - baseline.median >= 0.02 - 1e-9
            || (Math.abs(candidate.median - baseline.median) <= 0.005 + 1e-9
                && candidate.p10 - baseline.p10 >= 0.02 - 1e-9);
    }

    function bestOccupancy(rows) {
        const highest = Math.max(...rows.map(row => row.median));
        return rows.filter(row => highest - row.median <= 0.005 + 1e-9)
            .sort((a, b) => b.p10 - a.p10 || b.median - a.median)[0];
    }

    function comparableRaw(row, reference) {
        return row.traffic_generator_mode === 'wifi_raw' && row.median > 0
            && reference.median - row.median <= 0.01 + 1e-9
            && reference.p10 - row.p10 <= 0.05 + 1e-9;
    }

    function chooseCandidate(rows) {
        const original = rows[0];
        if (!original.samples) return;
        const measured = rows.filter(row => row.ready && row.samples);
        const leader = bestOccupancy(measured);
        const gains = measured.filter(row => improves(row, original));
        const preferred = bestOccupancy(measured.filter(row => comparableRaw(row, leader)
            && (row === original || gains.includes(row)
                || (original.traffic_generator_mode !== 'wifi_raw' && comparableRaw(row, original)))));
        const best = preferred || bestOccupancy(gains);
        if (best !== original) return best;
    }

    async function measure(run, settings, phase, remainingPairs) {
        run.measurement = { remainingPairs, samples: 0, end: null, mayConfirm: run.steps.test === 'active' };
        status(run, phase + ' · ' + label(settings));
        try {
            await change(run, settings);
        } catch (error) {
            if (['unsupported', 'invalid_params', 'http_400', 'http_422'].includes(error.code))
                return { ...settings, reason: 'Unsupported on this device' };
            throw error;
        }
        // High Accuracy never starts a Lightweight cycle. A new ID exposes
        // an intervening detector switch even when the stream skipped it.
        const expected = { ...run.verified, csi_target_pps: run.target, calibration_id: run.samplingCycle };
        run.measurement.expected = expected;
        // The longest supported CSI window is 2 s. Allow one more diagnostic tick for the cache.
        await pause(settleMs);
        const readyDeadline = Date.now() + 15000;
        let state = await read(run, { readiness: true });
        while (!run.measurement.interrupted && !state?.ready && Date.now() < readyDeadline) {
            await pause(1000);
            state = await read(run, { readiness: true });
        }
        // A weak source may never be ready. A displaced GET, however, cannot
        // establish which source is about to be sampled, even at the deadline.
        if (!state && !run.measurement.interrupted) observeSensing(run, await confirmedRead(run));
        const values = [];
        let previous;
        const end = Date.now() + sampleMs;
        run.measurement.end = end;
        renderMeasurement(run.measurement);
        while (!run.measurement.interrupted && Date.now() < end) {
            const started = Date.now();
            let d = {};
            try { d = await request(run, 'get', 'diagnostics', { fields: ['csi_occupancy'] }); }
            catch (error) { if (!transient(error)) throw error; }
            if (run.measurement.interrupted) break;
            if (Number.isFinite(d.timestamp_ms) && previous !== d.timestamp_ms
                    && Number.isFinite(d.csi_occupancy) && d.csi_occupancy >= 0 && d.csi_occupancy <= 1) {
                previous = d.timestamp_ms;
                values.push(d.csi_occupancy);
            }
            run.measurement.samples = values.length;
            renderMeasurement(run.measurement);
            await pause(Math.max(0, Math.min(1000 - (Date.now() - started), end - Date.now())));
        }
        const final = await confirmedRead(run);
        const unchanged = matches(final, expected);
        if (!unchanged || run.measurement.interrupted) {
            // A transient change invalidates the score, but if the final
            // GET matches again, recovery can recheck before writing.
            const error = failure('settings_changed', 'Sensing settings changed during the measurement.');
            error.canRestore = unchanged;
            throw error;
        }
        return values.length >= 20 ? { ...settings, ...score(values), ready: final.ready } : { ...settings, reason: 'Insufficient fresh samples' };
    }

    function follow(run) {
        run.session = directResourceSession(run.client);
        run.sessionStartedAt = Date.now();
        run.session.sensing.onSnapshot = (state, options) => observeSensing(run, state, options);
    }

    // Only a lost connection can be resumed. A conflict seen before the loss
    // still ends the run, even if its error arrived second.
    async function reconnected(run, error) {
        if (same(run) || error.code === 'settings_changed' || !canResume(run)) return false;
        run.resumes += 1;
        run.measurement = null;
        run.waiting = true;
        status(run, reconnectMessage);
        // Closing or replacing the connection clears directClient and ends the wait.
        const deadline = Date.now() + reconnectWaitMs;
        while (Date.now() < deadline && directClient === run.client && conn.deviceId === run.id) {
            if (verifiedConnection() && conn.status === 'connected') {
                follow(run);
                run.waiting = false;
                sync();
                return true;
            }
            await pause(250);
        }
        run.waiting = false;
        return false;
    }

    async function readHealth(run) {
        for (let attempt = 0; ; attempt++) {
            try { return await request(run, 'get', 'health'); }
            catch (error) { if (!transient(error) || attempt >= 3) throw error; }
            await pause(1000);
        }
    }

    // Accept the settings Auto-tune left, or the original ones if the device
    // lost them in a reboot. Anything else belongs to another controller.
    async function resume(run) {
        const elapsed = Date.now() - run.lostSessionStartedAt;
        const health = await readHealth(run);
        // Whole seconds, plus the time to answer, can understate a recent boot.
        const rebooted = Number.isFinite(health.uptime_s) && health.uptime_s * 1000 + 2000 < elapsed;
        const state = await confirmedRead(run);
        const original = { ...run.original };
        delete original.threshold;
        const kept = (matches(state, run.verified) || (run.pending && matches(state, run.pending)))
            && (rebooted || state.calibration_id === run.samplingCycle);
        const reset = rebooted && state.enabled && state.mode === 'sensing' && matches(state, original)
            // A boot recalibrates Lightweight. Any other cycle has another cause.
            && (state.detector === 'lightweight' ? [undefined, 'none', 'boot'].includes(state.calibration_reason)
                : state.threshold === 0.5);
        if (!kept && !reset) throw failure('settings_changed', 'Sensing settings changed while the device was offline.');
        run.pending = null;
        run.verified = stableSettings(state);
        // Cycle IDs restart after a boot.
        run.samplingCycle = state.calibration_id;
        if (reset) await change(run, { detector: 'high_accuracy' }, state);
    }

    async function measureThroughReconnects(run, ...measurement) {
        run.resumable = true;
        try {
            for (let lost = false; ; lost = true) {
                try {
                    if (lost) await resume(run);
                    return await measure(run, ...measurement);
                } catch (error) {
                    const startedAt = run.sessionStartedAt;
                    if (!await reconnected(run, error)) throw error;
                    run.lostSessionStartedAt = startedAt;
                }
            }
        } finally {
            run.resumable = false;
        }
    }

    async function prepare(run) {
        // Calibration can start while the browser grants the comparison lock.
        if (calibrationActive()) return;
        try {
            if (run.action === 'apply') return await confirmedRead(run);
            const state = await read(run, { requireResponse: false });
            if (calibrationActive()) return;
            if (state.calibrating) return state;
            const catalog = await request(run, 'get', 'diagnostics');
            if (calibrationActive()) return;
            if (!catalog.fields?.some(field => field.name === 'csi_occupancy'))
                throw failure('occupancy_unavailable', 'Occupancy is unavailable on this device.');
            // A calibration started by another controller must not be interrupted by switching detectors.
            return await confirmedRead(run);
        } catch (error) {
            if (!same(run) || !calibrationActive()) throw error;
        }
    }

    async function compare(run, state) {
        if (!state.enabled || state.mode !== 'sensing'
            || !['lightweight', 'high_accuracy'].includes(state.detector) || !Number.isFinite(state.threshold)
            || ![...generators, 'external'].includes(state.traffic_generator_mode)
            || !spacings.includes(state.csi_sample_spacing) || !(state.csi_target_pps > 0))
            throw failure('sensing_unavailable', 'Check that sensing is enabled and supports Auto-tune.');
        run.original = config(state);
        run.samplingCycle = state.calibration_id;
        run.target = state.csi_target_pps;
        await change(run, { detector: 'high_accuracy' }, state);
        const initial = pair(state);
        // Even a temporary switch to ping or DNS would starve the external receiver.
        const modes = hasFixedRawDestination(state) ? ['wifi_raw']
            : generators.filter(mode => mode !== 'wifi_raw' || !/esp32-?c6/i.test(conn.chip));
        if (state.traffic_generator_mode === 'external') modes.push('external');
        const pairs = [initial, ...modes.flatMap(mode => spacings.map(spacing =>
            ({ traffic_generator_mode: mode, csi_sample_spacing: spacing }))).filter(item => !matches(initial, item))];
        run.steps.prepare = 'done';
        run.steps.test = 'active';
        const messages = $('.js-occ-status').dataset;
        for (const [index, settings] of pairs.entries()) {
            const phase = index === 0 ? messages.original + ' (1 of ' + pairs.length + ')'
                : messages.trial + ' ' + (index + 1) + ' of ' + pairs.length;
            run.rows.push(await measureThroughReconnects(run, settings, phase, pairs.length - index - 1));
            sync();
        }
        run.steps.test = 'done';
        const baseline = run.rows[0];
        const best = chooseCandidate(run.rows);
        run.steps.confirm = best ? 'active' : 'skipped';
        if (!best) return baseline.samples ? messages.keep : messages.unavailable;
        const repeatBase = await measureThroughReconnects(run, initial, 'Rechecking original settings (1 of 2)', 1);
        const repeatBest = await measureThroughReconnects(run, pair(best), 'Confirming candidate (2 of 2)', 0);
        run.steps.confirm = 'done';
        const confirmation = [repeatBase, repeatBest];
        if (best.traffic_generator_mode === 'wifi_raw') {
            // Retain competing sources so a weak baseline cannot hide a drop below ping or DNS.
            confirmation.push(...run.rows.filter(row => row !== baseline && row.traffic_generator_mode !== 'wifi_raw'));
        }
        run.rows.push({ ...repeatBase, repeat: true }, { ...repeatBest, repeat: true });
        if (chooseCandidate(confirmation) !== repeatBest) return 'Keep the original settings. The result did not repeat.';
        run.winner = pair(best);
        const delta = field => Number(((repeatBest[field] - repeatBase[field]) * 100).toFixed(2));
        run.gain = {
            occupancy_median_delta: delta('median'),
            occupancy_p10_delta: delta('p10'),
            original_traffic_generator_mode: initial.traffic_generator_mode,
            original_csi_sample_spacing: initial.csi_sample_spacing
        };
        const reason = comparableRaw(repeatBest, repeatBase) && !improves(repeatBest, repeatBase)
            ? messages.preferred : messages.recommended;
        return reason + ': ' + label(best) + '. Confirmed median '
            + percent(repeatBest.median) + ' vs ' + percent(repeatBase.median) + ' originally. P10 '
            + percent(repeatBest.p10) + ' vs ' + percent(repeatBase.p10) + '.';
    }

    function trackComparisonEnd(run) {
        if (!run.complete || run.steps.recover === 'pending') {
            const cancelled = run.cancelled && run.steps.recover !== 'pending';
            track('autotune_end', cancelled ? { result: 'cancelled' } : { result: 'failure', ...run.failure });
        } else if (run.winner) {
            track('autotune_end', { result: 'success', recommendation: 'change', ...run.winner, ...run.gain });
        } else if (run.rows[0].samples) {
            track('autotune_end', { result: 'success', recommendation: 'keep', ...pair(run.original) });
        } else {
            track('autotune_end', { result: 'success', recommendation: 'none' });
        }
    }

    async function start(action) {
        if (!verifiedConnection() || !conn.deviceId) return;
        const run = { client: directClient, id: conn.deviceId, session: directResourceSession(directClient),
            action, rows: [], status: '', resumes: 0 };
        if (globalThis.navigator?.locks) {
            return navigator.locks.request(key(run.id), { ifAvailable: true }, lock => {
                if (!same(run)) return;
                if (lock) return execute(run);
                if ($('.js-occ-dialog')?.open) $('.js-occ-dialog').close();
                toast('Another tab is comparing or restoring settings on this device.');
            });
        }
        return execute(run);
    }

    // Closing the page now could leave trial settings on the device.
    function warnBeforeClosing(event) {
        event.preventDefault();
        event.returnValue = true;
    }

    async function execute(run) {
        if (active || monitorReportSampling) return;
        const { action } = run;
        const previous = view;
        if (action === 'apply' && (!previous?.winner || !same(previous))) return;
        const checkpoint = saved(run.id);
        if (action !== 'restore' && (!supported(run.client) || checkpoint)) return;
        if (action === 'restore' && !checkpoint) return;
        if (action === 'compare') {
            run.steps = { prepare: 'active', test: 'waiting', confirm: 'waiting', recover: 'waiting' };
            run.status = 'Checking the device and saving your current settings.';
        } else {
            const messages = $('.js-occ-status')?.dataset || {};
            run.status = action === 'apply' ? messages.applying : messages.restoring;
        }
        active = view = run;
        follow(run);
        globalThis.addEventListener?.('beforeunload', warnBeforeClosing);
        stopDiagnosticsPolling();
        sync();
        let state;
        try {
            if (action !== 'restore') {
                state = await prepare(run);
                check(run);
                // A sensing event can arrive between resolving prepare() and this continuation.
                if (!state || state.calibrating || calibrationActive()) {
                    run.steps = null;
                    run.deferred = true;
                    run.status = 'Select Run again to start the comparison.';
                    if (previous && same(previous)) view = previous;
                    else if (!$('.js-occ-dialog')?.open) view = null;
                    if (state?.calibrating && !calibrationActive()) {
                        toast('Calibration is running. Stay still and try again when it finishes.');
                    }
                    return;
                }
            }
            if (action === 'restore') {
                run.original = checkpoint;
                await restore(run);
                run.status = 'Original settings restored.';
            } else if (action === 'apply') {
                if (!state.enabled || state.mode !== 'sensing' || !matches(state, previous.original))
                    throw new Error('Settings changed. Run the comparison again.');
                if (previous.original.traffic_generator_mode === 'wifi_raw' || previous.winner.traffic_generator_mode === 'wifi_raw') {
                    rawDestinations.set(run, rawDestinations.get(previous));
                    checkRawDestination(run, state);
                }
                run.rows = previous.rows;
                run.target = previous.target;
                run.complete = previous.complete;
                run.original = previous.original;
                await change(run, previous.winner, state);
                check(run);
                if (run.checkpoint) clearCheckpoint(run);
                run.applied = previous.winner;
                run.status = 'Applied and verified: ' + label(previous.winner) + '.';
            } else {
                track('autotune_start');
                run.status = await compare(run, state);
                run.complete = true;
            }
        } catch (error) {
            if (run.steps) {
                // Include read failures, but do not count an attempt blocked by an active calibration.
                if (!state) track('autotune_start');
                const stage = Object.keys(run.steps).find(step => run.steps[step] === 'active');
                run.failure = { stage: stage || 'prepare', error_type: errorType(error) };
            }
            run.conflict = error.code === 'settings_changed' && !run.destinationChanged && !error.canRestore;
            run.winner = null;
            run.status = error.message || 'Comparison could not finish.';
        } finally {
            run.measurement = null;
            if (run.steps) {
                for (const step of ['prepare', 'test', 'confirm']) {
                    if (run.steps[step] === 'active') run.steps[step] = 'stopped';
                    if (run.steps[step] === 'waiting') run.steps[step] = 'skipped';
                }
                run.steps.recover = 'skipped';
            }
            // The live session still has the original settings if storage was cleared.
            if (run.checkpoint && !run.applied) {
                let result = run.status;
                try {
                    if (run.conflict) {
                        if (run.steps) run.steps.recover = 'pending';
                        run.status = result + ' Select Restore settings to recover the original configuration.';
                    } else if (!run.changed && same(run)) {
                        clearCheckpoint(run);
                    } else {
                        if (run.steps) run.steps.recover = 'active';
                        run.restoring = true;
                        status(run, 'Restoring original settings…');
                        await restore(run);
                        if (run.steps && run.complete && run.destinationChanged) {
                            run.winner = null;
                            run.complete = false;
                            run.failure = { stage: 'restore', error_type: 'settings_changed' };
                            result = destinationChanged;
                        }
                        if (run.steps) run.steps.recover = 'done';
                        run.status = result + ' Original settings restored.';
                    }
                } catch (error) {
                    if (run.steps) {
                        run.steps.recover = 'pending';
                        run.failure = { stage: 'restore', error_type: errorType(error) };
                    }
                    run.winner = null;
                    run.status = 'Restoration pending. Reconnect to this device and select Restore settings.';
                }
            }
            run.session.sensing.onSnapshot = null;
            globalThis.removeEventListener?.('beforeunload', warnBeforeClosing);
            active = null;
            sync();
            syncDiagnosticsPolling();
            syncCalibrationDialog();
        }
        if (action === 'compare') trackComparisonEnd(run);
        if (run.applied) track('autotune_applied', run.applied);
        return run;
    }

    function init() {
        const dialog = $('.js-occ-dialog');
        dialog?.addEventListener('close', () => {
            // A comparison that never started has no results to reopen.
            if (view?.deferred) {
                view = null;
                sync();
            }
            syncCalibrationDialog();
        });
        $('.js-occ-start')?.addEventListener('click', () => {
            if (!dialog.open) dialog.showModal();
            if (!active && !saved(conn.deviceId) && !(view && same(view))) return start('compare');
            sync();
        });
        $('.js-occ-again')?.addEventListener('click', () => start('compare'));
        for (const action of ['restore', 'apply']) {
            $('.js-occ-' + action)?.addEventListener('click', () => start(action));
        }
        $('.js-occ-cancel')?.addEventListener('click', () => {
            if (active && !active.restoring) {
                active.cancelled = true;
                status(active, active.waiting
                    ? 'Cancelling. Your original settings will be restored when the device reconnects.'
                    : 'Cancelling the current measurement…');
            }
        });
        sync();
    }
    function report() {
        if (active || !view || !same(view) || !view.rows.length) return null;
        return { detector: 'high_accuracy', sample_duration_seconds: sampleMs / 1000, csi_target_pps: view.target,
            complete: !!view.complete, measurements: view.rows,
            recommended: view.winner || view.applied || null, applied: view.applied || null,
            original_pair: pair(view.original), restoration_pending: !!saved(view.id) };
    }

    return { init, sync, start, report, busy: () => !!active, restoring: () => !!active?.restoring && same(active) };
})();
