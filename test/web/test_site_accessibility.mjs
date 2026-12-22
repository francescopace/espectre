/*
 * ESPectre - Website accessibility contracts
 *
 * Copyright 2026 Francesco Pace <francescopace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createContext, runInContext } from 'node:vm';
import { index, routeManifest, runSiteScript, toolContent, toolFragments } from './fixtures/site_test_helpers.mjs';

describe('website accessibility and UX contracts', () => {
    it('exposes navigation controls and live status regions', () => {
        assert.match(index, /class="nav-toggle"[^>]+aria-controls="main-navigation"/);
        assert.match(index, /id="main-navigation"/);
        assert.match(index, /class="toast js-toast"[^>]+role="status"[^>]+aria-live="polite"/);
        assert.match(index, /class="connection-callout js-connection-callout"[^>]+role="status"[^>]+hidden/);
    });

    it('provides skip navigation and one heading for every tool route', () => {
        assert.match(index, /<a class="skip-link" href="#main-content"/);
        assert.match(index, /data-page="home" id="main-content" tabindex="-1"/);
        for (const tool of ['flash', 'configure', 'monitor', 'raw-csi', 'theremin', 'game']) {
            assert.ok(routeManifest.routes.some((route) => route.name === `tool-${tool}`));
            assert.match(index, new RegExp(`data-page="tool-${tool}"`));
            assert.match(toolContent[tool], /<h1 class="page-title">/);
        }
    });

    it('associates every form label with a control', () => {
        const labels = [...`${index}\n${toolFragments}`.matchAll(/<label\b([^>]*)>/g)];
        assert.ok(labels.length > 0);
        for (const [, attributes] of labels) assert.match(attributes, /\bfor="[^"]+"/);
    });

    it('focuses Cancel and resolves destructive confirmations without Promise.withResolvers', async () => {
        let focusedId;
        const context = createContext({
            window: {}, configClearResolve: null, configClearReturnFocus: null,
            document: { getElementById: (id) => ({ focus() { focusedId = id; } }) },
            $: () => ({}),
        });
        runInContext('delete Promise.withResolvers', context);
        runSiteScript('docs/web/assets/js/flash-tool.js', context);
        runSiteScript('docs/web/assets/js/configure-tool.js', context);
        context.syncModalOpenState = () => {};
        for (const [html, name, open, close] of [
            [index, 'config-clear', () => context.openConfigClearDialog('wifi'), context.closeConfigClearDialog],
            [toolContent.flash, 'flash-erase', context.flashConfirmEraseDialog, context.flashCloseEraseDialog],
        ]) {
            const dialog = html.split(`js-${name}-modal`)[1].split('</section>')[0];
            const describedBy = dialog.match(/aria-describedby="([^"]+)"/)[1].split(/\s+/);
            for (const role of ['modal-description', 'modal-warning']) {
                const element = dialog.match(new RegExp(`<[^>]*class="[^"]*\\b${role}\\b[^"]*"[^>]*>`))[0];
                assert.ok(describedBy.includes(element.match(/\bid="([^"]+)"/)[1]), `${name} ${role}`);
            }
            const actions = dialog.split('class="modal-actions"')[1];
            const cancel = actions.match(new RegExp(`<button\\b[^>]*\\bjs-${name}-cancel\\b[^>]*>`))[0];
            for (const confirmed of [false, true]) {
                focusedId = null;
                const decision = open();
                assert.equal(focusedId, cancel.match(/\bid="([^"]+)"/)[1]);
                close(confirmed);
                assert.equal(await decision, confirmed);
            }
        }
    });

    it('provides named native controls for diagnostic progress and closing Auto-tune', () => {
        const progress = toolContent.monitor.match(/<progress\b[^>]*\bjs-mon-report-track\b[^>]*>/)?.[0];
        assert.match(progress, /\bmax="100"/);
        assert.match(progress, /\baria-label="[^"]+"/);

        const dialog = toolContent.monitor.match(/<dialog\b[^>]*\bjs-occ-dialog\b[^>]*>(.*?)<\/dialog>/s)?.[1];
        const form = dialog?.match(/<form\b[^>]*method="dialog"[^>]*>(.*?)<\/form>/s)?.[1];
        const close = form?.match(/<button\b[^>]*type="submit"[^>]*>/)?.[0];
        assert.match(close, /\baria-label="[^"]+"/);
    });

    it('keeps narrative scene relationships consistent', () => {
        const sceneIds = [...index.matchAll(/class="[^"]*\bjs-scrolly-scene\b[^"]*" data-scene="(\d+)"/g)]
            .map((match) => Number(match[1]));
        const captionIds = [...index.matchAll(/class="[^"]*\bjs-scrolly-caption\b[^"]*" data-scene="(\d+)"/g)]
            .map((match) => Number(match[1]));
        const markerIds = [...index.matchAll(/class="js-scrolly-marker" data-scene="(\d+)"/g)]
            .map((match) => Number(match[1]));
        assert.ok(sceneIds.length > 0);
        assert.deepEqual(sceneIds, Array.from({ length: sceneIds.length }, (_, index) => index));
        assert.deepEqual(captionIds, sceneIds);
        assert.deepEqual(markerIds, sceneIds.slice(1));
        assert.match(index, /class="js-scrolly-current"/);
        assert.match(index, /data-scene="1" aria-hidden="true" inert/);
    });

    it('enforces the supported browser capability matrix', async () => {
        const detect = (navigator) => {
            const context = { window: { navigator } };
            runSiteScript('docs/web/assets/js/browser-support.js', createContext(context));
            return context.window.ESPectreBrowserSupport.current;
        };
        const serial = { requestPort() {} };
        const edge = detect({
            userAgent: 'Mozilla/5.0 Chrome/151.0 Safari/537.36 Edg/151.4',
            userAgentData: { platform: 'Windows', mobile: false }, serial,
        });
        assert.equal(edge.browser, 'edge');
        assert.equal(edge.browserVersion, '151.4');
        assert.equal(edge.operatingSystem, 'windows');
        assert.equal(edge.flash, true);
        assert.equal(detect({ userAgentData: { mobile: true }, serial }).flash, false);
        assert.equal(detect(undefined).flash, false);
        assert.equal(detect({ userAgent: 'Chrome', platform: 'Linux x86_64', serial }).flash, true);
        assert.equal(detect({ userAgent: 'Chrome Android Mobile', platform: 'Linux armv8', serial }).flash, false);
        assert.equal(detect({ userAgent: 'CriOS iPhone Mobile', platform: 'iPhone', serial }).flash, false);
        // iOS browsers share WebKit, including an iPad that requests desktop pages.
        for (const [userAgent, platform, maxTouchPoints] of [
            ['Mozilla/5.0 (iPhone) CriOS/151.0 Mobile Safari/604.1', 'iPhone', 5],
            ['Mozilla/5.0 (iPhone) EdgiOS/151.0 Version/18.0 Mobile Safari/604.1', 'iPhone', 5],
            ['Mozilla/5.0 (Macintosh) CriOS/151.0 Safari/604.1', 'MacIntel', 5],
        ]) assert.equal(detect({ userAgent, platform, maxTouchPoints }).hostedDirect, 'unsupported');
        for (const userAgent of ['Mozilla/5.0 (Linux; Android 16) Chrome/151.0 Mobile Safari/537.36',
            'Mozilla/5.0 (Windows) Chrome/151.0 Safari/537.36 Edg/151.0']) {
            assert.equal(detect({ userAgent, platform: 'Win32' }).hostedDirect, 'unclaimed');
        }
        assert.equal(detect({
            userAgent: 'Mozilla/5.0 Chrome/147.0.0.0 Safari/537.36',
            platform: 'Linux x86_64',
        }).hostedDirect, 'unclaimed');
        assert.equal(detect({
            userAgent: 'Mozilla/5.0 Chrome/151.0.0.0 Safari/537.36',
            platform: 'MacIntel',
        }).hostedDirect, 'targeted');
        assert.equal(detect({
            userAgent: 'Mozilla/5.0 Firefox/148.0',
            platform: 'Linux x86_64',
        }).hostedDirect, 'unsupported');

        const permissions = {
            query: async ({ name }) => ({ state: name === 'local-network' ? 'denied' : 'prompt' }),
        };
        const context = { window: { navigator: { permissions } } };
        runSiteScript('docs/web/assets/js/browser-support.js', createContext(context));
        assert.equal(
            await context.window.ESPectreBrowserSupport.localNetworkAccessState(context.window.navigator),
            'denied'
        );
        assert.equal(
            await context.window.ESPectreBrowserSupport.localNetworkAccessState({}),
            'unavailable'
        );
        const { localNetworkAccessState } = context.window.ESPectreBrowserSupport;
        const queries = [];
        assert.equal(await localNetworkAccessState({ permissions: { async query({ name }) {
            queries.push(name);
            if (name === 'local-network') throw new TypeError();
            return { state: 'prompt' };
        } } }), 'prompt');
        assert.deepEqual(queries, ['local-network', 'local-network-access']);
        assert.equal(await localNetworkAccessState({ permissions: { query: async () => ({}) } }), 'unavailable');
    });
});
