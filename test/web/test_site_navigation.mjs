/*
 * ESPectre - Website navigation contracts
 *
 * Copyright 2026 Francesco Pace <francescopace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createContext } from 'node:vm';
import { index, read, roadmapContent, routeManifest, runAppShell, runSiteScript, styles } from './fixtures/site_test_helpers.mjs';

function runRegistry(window) {
    runSiteScript('docs/web/assets/js/route-registry.js', createContext({ Map, Object, Set, URL, window }));
}

function runNavigation({ document, window = {}, ...globals }) {
    window.location ??= new URL(routeManifest.siteOrigin);
    window.matchMedia ??= () => ({ matches: false, addEventListener() {} });
    document.addEventListener ??= () => {};
    runSiteScript('docs/web/assets/js/navigation.js', createContext({ document, URL, URLSearchParams, window, ...globals }));
    return window;
}

function navigationDocument() {
    const document = new EventTarget();
    document.createElement = function (localName) {
        const attributes = new Map();
        const classes = new Set();
        return Object.assign(new EventTarget(), {
            localName, childNodes: [], dataset: {},
            classList: {
                add: name => classes.add(name),
                contains: name => classes.has(name),
                toggle: (name, value) => value ? classes.add(name) : classes.delete(name),
                remove: name => classes.delete(name),
            },
            getAttribute: name => attributes.get(name),
            hasAttribute: name => attributes.has(name),
            toggleAttribute: (name, value) => value ? attributes.set(name, '') : attributes.delete(name),
            setAttribute: (name, value) => attributes.set(name, value),
            removeAttribute: name => attributes.delete(name),
            append(...nodes) { this.childNodes.push(...nodes); },
            replaceChildren(...nodes) { this.childNodes = nodes; },
            contains(node) { return this.childNodes.includes(node); },
            querySelectorAll(selector) {
                if (selector === 'a[href]') return this.childNodes.filter(node => node instanceof URL);
                return this.childNodes.filter(node => node.localName === selector);
            },
            querySelector(selector) { return this.querySelectorAll(selector)[0]; },
            focus() { document.activeElement = this; this.dispatchEvent(new Event('focus')); },
            blur() { document.activeElement = null; },
            select() {},
        });
    };
    return document;
}

function pressKey(node, key) {
    node.dispatchEvent(Object.assign(new Event('keydown', { cancelable: true }), { key }));
}

describe('website navigation contracts', () => {
    it('loads the route map without an embedded manifest and propagates fetch failures', async () => {
        for (const ok of [true, false]) {
            const window = {};
            const requests = [];
            const fetch = async (path, { cache }) => {
                requests.push([path, cache]);
                return { ok, status: ok ? 200 : 503, json: async () => routeManifest };
            };
            runSiteScript('docs/web/assets/js/route-registry.js', createContext({ URL, window, fetch }));
            assert.deepEqual(requests, [['/routes.json', 'no-cache']]);
            if (ok) {
                const registry = await window.ESPectreRoutesReady;
                assert.equal(registry, window.ESPectreRoutes);
                assert.equal(registry.routeForPath('/'), 'home');
                assert.equal(registry.staticTargetForHref('/', 'invalid'), null);
                assert.equal(registry.staticTargetForHref('/?q=x', routeManifest.siteOrigin), null);
            } else {
                await assert.rejects(window.ESPectreRoutesReady, /503/);
                assert.equal(window.ESPectreRoutes, undefined);
            }
        }
    });

    it('rejects inconsistent routes, invalid groups, and ambiguous legacy paths before installation', () => {
        const { routes, legacyRedirects, legacyNotFound, contentGroups } = routeManifest;
        const path = legacyRedirects.find(entry => entry.path);
        const doc = legacyRedirects.find(entry => entry.doc);
        const duplicate = routes.map((route, i) => i ? route : { ...route, staticPath: routes[1].staticPath });
        for (const invalid of [
            { routes: [] }, { routes: duplicate }, { contentGroups: [] }, { contentGroups: {} },
            { contentGroups: { ...contentGroups, [routes[0].name]: '' } },
            { legacyRedirects: null }, { legacyNotFound: null }, { legacyRedirects: [null] },
            { legacyRedirects: [path, path] }, { legacyRedirects: [doc, doc] },
            { legacyRedirects: [{ ...doc, title: ' ' }] }, { legacyRedirects: [{ ...doc, href: '/?test' }] },
            { legacyRedirects: [{ ...path, path: routes.find(r => r.staticPath !== '/').staticPath }] },
            { legacyNotFound: [legacyNotFound[0], legacyNotFound[0]] },
        ]) {
            const window = { ESPectreRouteManifest: { ...routeManifest, ...invalid } };
            assert.throws(() => runRegistry(window));
            assert.equal(window.ESPectreRoutes, undefined);
        }
    });

    it('redirects legacy doc entries to their mapped destinations on the current host', () => {
        const entries = [...routeManifest.legacyRedirects.filter((entry) => entry.doc),
            ...routeManifest.legacyNotFound.map((entry) => ({ ...entry, href: entry.path }))];
        for (const entry of entries) {
            for (const origin of ['https://espectre.dev', 'https://test.espectre.dev']) {
                for (const path of ['/', '/index.html']) {
                    for (const doc of [entry.doc, entry.doc.toLowerCase()]) {
                        const destinations = [];
                        const location = new URL(`${origin}${path}?doc=${doc}&private=value#old-heading`);
                        location.replace = (href) => destinations.push(href);
                        const window = { location, ESPectreRouteManifest: routeManifest };
                        runRegistry(window);
                        assert.equal(window.ESPectreRoutes.redirecting, true);
                        assert.deepEqual(destinations, [new URL(entry.href, origin).href]);
                        assert.equal(new URL(destinations[0]).origin, origin);
                    }
                }
            }
        }
    });

    it('rejects removed documents that collide with current routes or doc identifiers', () => {
        const retired = routeManifest.legacyNotFound[0];
        const current = routeManifest.routes.find((route) => route.staticPath !== '/');
        const legacyDoc = routeManifest.legacyRedirects.find((entry) => entry.doc).doc;
        for (const entry of [{ ...retired, path: current.staticPath }, { ...retired, doc: legacyDoc }]) {
            const destinations = [];
            const location = new URL(`/?doc=${retired.doc}`, routeManifest.siteOrigin);
            location.replace = (href) => destinations.push(href);
            const window = { location, ESPectreRouteManifest: { ...routeManifest, legacyNotFound: [entry] } };
            assert.throws(() => runRegistry(window), /legacy/);
            assert.deepEqual(destinations, []);
        }
    });

    it('leaves unrelated routes and ambiguous or unknown doc parameters alone', () => {
        const doc = routeManifest.legacyRedirects.find((entry) => entry.doc).doc;
        for (const path of ['/', '/index.html', '/?doc=', '/?doc=constructor',
            '/?doc=https://example.com/', `/?doc=${doc}&doc=${doc}`, `/guides/setup/?doc=${doc}`]) {
            const destinations = [];
            const location = new URL(path, routeManifest.siteOrigin);
            location.replace = (href) => destinations.push(href);
            const window = { location, ESPectreRouteManifest: routeManifest };
            runRegistry(window);
            assert.equal(window.ESPectreRoutes.redirecting, false);
            assert.deepEqual(destinations, []);
        }
    });

    it('maps legacy redirects to existing routes on the same site', () => {
        for (const entry of routeManifest.legacyRedirects) {
            const destination = new URL(entry.href, routeManifest.siteOrigin);
            assert.equal(destination.origin, routeManifest.siteOrigin);
            assert.ok(routeManifest.routes.some((route) => route.staticPath === destination.pathname));
        }
    });

    it('rejects redirect destinations outside the current site before navigating', () => {
        const entry = routeManifest.legacyRedirects.find((redirect) => redirect.doc);
        for (const href of [
            'https://github.com/francescopace/espectre/blob/develop/CONTRIBUTING.md',
            'https://example.com/', '//example.com/', '/\t/example.com/',
            '/\\example.com/', 'javascript:alert(1)'
        ]) {
            const destinations = [];
            const location = new URL(`/?doc=${entry.doc}`, routeManifest.siteOrigin);
            location.replace = (destination) => destinations.push(destination);
            const window = { location, ESPectreRouteManifest: {
                ...routeManifest, legacyRedirects: [{ ...entry, href }]
            } };
            assert.throws(() => runRegistry(window),
                /Invalid legacy redirect destination/);
            assert.deepEqual(destinations, []);
        }
    });

    it('removes the SDK download destination only for an absent channel', async () => {
        const channel = routeManifest.sdkChannels[0];
        const responses = [[200, { version: '3.0.0' }], [200, { version: '' }], [200, null], [404], [503]];
        for (const [status, manifest] of responses) {
            const link = { href: channel.path, removeAttribute(name) { delete this[name]; } };
            const labels = Array.from({ length: 2 }, () => ({
                dataset: { sdkVersion: channel.sdkChannel }, closest: () => link,
            }));
            let requests = 0;
            const context = {
                document: { querySelectorAll: () => labels },
                fetch: async () => {
                    requests++;
                    return { status, ok: status === 200, json: async () => manifest };
                },
            };
            runNavigation(context).initSdkDownloadVersions();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(link.href, status === 404 ? undefined : channel.path);
            assert.equal(requests, 1);
            if (manifest?.version) assert.ok(labels.every(label => label.textContent.includes(manifest.version)));
            else if (status !== 404) assert.ok(labels.every(label => label.title));
        }
    });

    it('shares the published Release tag between home and roadmap badges and preserves the Flash links', async () => {
        const scenarios = [
            [{ release_tag: '3.1.0', version: '3.1.0-1-gabcdef0' }, 'v3.1.0'],
            [{ release_tag: 'v3.1.0-rc2', version: '3.1.0-rc2' }, 'v3.1.0-rc2'],
            [{ release_tag: 'v3.2.3-7-g123abcd' }, 'v3.2.3'],
            [{ version: '3.0.0-rc1-12-gabcdef0' }, 'v3.0.0-rc1'],
            [{ version: '3.1.0' }, 'v3.1.0'],
            [{ version: 'v3.1.0' }, 'v3.1.0'],
            [{ version: 'v3.12.4' }, 'v3.12.4'],
            [{}, null],
            [null, null],
            [new Error('Network unavailable'), null],
            [new SyntaxError('Invalid JSON'), null],
        ];
        for (const [manifest, expectedTag] of scenarios) {
            const badges = [{ hidden: true }, { hidden: false }];
            const labels = badges.map((badge) => ({
                dataset: {},
                textContent: '',
                closest: (selector) => {
                    assert.equal(selector, '.release-badge');
                    return badge;
                }
            }));
            const requests = [];
            const context = {
                document: {
                    querySelectorAll: (selector) => {
                        assert.equal(selector, '[data-published-release-tag]:not([data-published-release-tag-initialized])');
                        return labels.filter((label) => !label.dataset.publishedReleaseTagInitialized);
                    }
                },
                fetch: async (url, options) => {
                    requests.push(url);
                    assert.equal(url, '/artifacts/firmware/release/firmware-manifest-release.json');
                    assert.equal(options.cache, 'no-store');
                    if (manifest instanceof Error && !(manifest instanceof SyntaxError)) throw manifest;
                    return {
                        ok: manifest !== null,
                        status: manifest === null ? 404 : 200,
                        json: async () => {
                            if (manifest instanceof SyntaxError) throw manifest;
                            return manifest;
                        }
                    };
                }
            };
            const window = runNavigation(context);
            window.initPublishedReleaseTags();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(badges[0].hidden, expectedTag === null);
            assert.equal(badges[1].hidden, false);
            for (const label of labels) {
                if (expectedTag) {
                    assert.equal(label.textContent.split(' ')[0], expectedTag);
                    assert.equal(label.title, label.textContent);
                }
                else assert.equal(label.textContent, '');
            }
            window.initPublishedReleaseTags();
            assert.equal(requests.length, 1);
        }
        for (const content of [index, roadmapContent]) {
            const badge = content.match(/<a\b[^>]*class="[^"]*\brelease-badge\b[^"]*"[^>]*>[\s\S]*?<\/a>/)?.[0];
            assert.match(badge, /href="\/tools\/flash\/"/);
            assert.match(badge, /<span\b[^>]*\bdata-published-release-tag(?:\s|>)/);
        }
    });

    it('keeps one route registry aligned with the SPA pages and static paths', () => {
        const registeredRoutes = routeManifest.routes.map((route) => route.name).sort();
        const pageRoutes = [...index.matchAll(/<main\b[^>]*\bdata-page="([^"]+)"/g)]
            .map((match) => match[1])
            .sort();
        assert.deepEqual(registeredRoutes, pageRoutes);

        for (const route of routeManifest.routes.filter(({ group }) => group === 'tools')) {
            assert.match(index, new RegExp(`data-page="${route.name}"[\\s\\S]*?<div class="js-static-content">`));
            const content = read(`docs/web/content${route.staticPath.slice(0, -1)}.html`);
            assert.match(content, /class="tool-static-entry"/);
            assert.match(content, /class="tool-interactive"/);
        }
    });

    it('keeps static page browser titles aligned with the route registry', () => {
        const window = { ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        assert.equal(index.match(/<title>([^<]*)<\/title>/)?.[1], window.ESPectreRoutes.title('home'));
        assert.equal(
            index.match(/property="og:title" content="([^"]*)"/)?.[1],
            window.ESPectreRoutes.title('home')
        );
        assert.equal(
            index.match(/name="twitter:title" content="([^"]*)"/)?.[1],
            window.ESPectreRoutes.title('home')
        );
    });

    it('offers the same tools through the index and the section menu', () => {
        const window = { ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        const menuPaths = [...window.ESPectreRoutes.membersOf('tools')]
            .filter(entry => entry.name !== 'tools')
            .map(entry => entry.staticPath);
        const indexPaths = [...read('docs/web/content/tools.html')
            .matchAll(/<a\b[^>]*\bhref="(\/tools\/[^"#?]+\/)"[^>]*>/g)]
            .map(match => match[1]);
        assert.deepEqual(indexPaths.sort(), menuPaths.sort());
    });

    it('lists the guides in the section menu in the same order as the guides index', () => {
        const window = { ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        const menuPaths = [...window.ESPectreRoutes.membersOf('guides')]
            .filter((entry) => entry.name !== 'guides')
            .map((entry) => entry.staticPath);
        const indexPaths = [...read('docs/web/content/guides.html')
            .matchAll(/<a href="(\/guides\/[^"#?]+\/)" class="guide-card">/g)]
            .map((match) => match[1]);
        assert.deepEqual(menuPaths, indexPaths);
    });

    it('shows the guides menu only on the guides listed in it', () => {
        const window = { ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        const element = () => ({ dataset: {}, append() {}, setAttribute() {} });
        runNavigation({ window, document: { createElement: element } });
        for (const route of routeManifest.routes.filter(({ group }) => group === 'guides')) {
            const appended = [];
            window.initPagePaths({
                dataset: { pagePath: 'guides' },
                matches: selector => selector === '[data-page-path]',
                querySelectorAll: selector => selector.startsWith('details.page-path') ? appended : [],
                querySelector: () => null,
                closest: () => ({ dataset: { page: route.name } }),
                append: (node) => appended.push(node),
            });
            assert.equal(appended.length, route.pathLabel ? 1 : 0, route.name);
        }
    });

    it('marks the active guide on a static page and avoids duplicate or unrelated menus', () => {
        const document = navigationDocument();
        const guide = routeManifest.routes.find(entry => entry.group === 'guides' && entry.pathLabel);
        const window = { location: new URL(guide.staticPath, routeManifest.siteOrigin), ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        runNavigation({ document, window });
        const container = document.createElement('article');
        container.dataset.pagePath = guide.group;
        container.matches = selector => selector === '[data-page-path]';
        container.closest = () => null;
        container.querySelector = () => container.querySelectorAll('details')[0];
        window.initPagePaths(container);
        window.initPagePaths(container);
        assert.equal(container.childNodes.length, 1);
        const links = container.childNodes[0].querySelector('nav').querySelectorAll('a');
        assert.deepEqual(links.filter(a => a.hasAttribute('aria-current')).map(a => a.href), [guide.staticPath]);
        container.replaceChildren();
        window.location.pathname = '/missing/';
        window.initPagePaths(container);
        container.dataset.pagePath = 'empty';
        window.initPagePaths(container);
        assert.equal(container.childNodes.length, 0);
    });

    it('adds a section list to a root article only once a second heading exists', () => {
        const document = navigationDocument();
        const article = document.createElement('article');
        article.matches = selector => selector === '[data-page-toc]';
        const headings = [];
        article.querySelectorAll = selector => selector.startsWith('h2') ? headings : [];
        document.getElementById = id => headings.find(heading => heading.id === id);
        document.querySelectorAll = () => [];
        const window = runNavigation({ document, window: { requestAnimationFrame: fn => fn() } });
        const heading = textContent => ({ textContent, dataset: {}, closest: () => article, parentElement: article });
        headings.push(heading('---'));
        article.insertBefore = node => article.append(node);
        window.initPageTocs(article);
        assert.equal(article.childNodes.length, 0);
        headings.push(heading('...'));
        window.initPageTocs(article);
        assert.ok(headings[0].id && headings[1].id);
        assert.notEqual(headings[0].id, headings[1].id);
        const links = article.childNodes[0].querySelector('nav').querySelectorAll('a');
        assert.deepEqual(links.map(link => link.href), headings.map(item => '#' + item.id));
    });

    it('links distinct section anchors and updates the active section on scroll and resize', () => {
        const document = navigationDocument();
        const media = Object.assign(new EventTarget(), { matches: false });
        let frame;
        const window = Object.assign(new EventTarget(), {
            innerHeight: 700, scrollY: 0, matchMedia: () => media,
            requestAnimationFrame(fn) { frame = fn; return 1; },
        });
        let toc;
        const article = {
            getBoundingClientRect: () => ({ top: 0, bottom: 1500 }),
            querySelector: () => toc,
            querySelectorAll: () => headings,
            insertBefore(node, before) { assert.equal(before, group); toc = node; },
        };
        const headings = ['Release', 'Release', 'API'].map((textContent, i) => ({
            textContent, id: i === 2 ? 'custom-id' : '', dataset: {}, closest: () => article, parentElement: article,
            getBoundingClientRect: () => ({ top: 100 + 300 * i - window.scrollY }),
        }));
        document.getElementById = id => headings.find(heading => heading.id === id);
        document.querySelectorAll = selector => selector === '[data-page-toc]' ? [article] : [toc];
        runNavigation({ document, window, getComputedStyle: () => ({ getPropertyValue: () => '64px' }) });
        const group = { parentElement: article };
        headings[0].parentElement = group;
        window.initPageTocs();
        const links = toc.querySelector('nav').querySelectorAll('a');
        const initialToc = toc;
        window.initPageTocs();
        assert.equal(toc, initialToc);
        assert.deepEqual(links.map(link => link.href), ['#release', '#release-2', '#custom-id']);
        for (const link of links) link.hash = link.href;
        toc.querySelectorAll = () => links;
        toc.closest = () => article;
        const current = () => links.filter(link => link.getAttribute('aria-current') === 'location');
        frame();
        assert.deepEqual(current(), [links[0]]);
        window.scrollY = 350;
        window.dispatchEvent(new Event('scroll'));
        frame();
        assert.deepEqual(current(), [links[1]]);
        media.matches = true;
        media.dispatchEvent(new Event('change'));
        frame();
        assert.equal(toc.open, false);
        assert.deepEqual(current(), []);
    });

    it('keeps licensing anchors on the static page so a draft survives navigation', () => {
        const document = navigationDocument();
        document.documentElement = { dataset: { spaRoute: 'licensing' }, hasAttribute: key => key === 'data-static-page' };
        const window = { location: new URL('/licensing/', routeManifest.siteOrigin), ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        runNavigation({ document, window });
        const anchor = document.createElement('a');
        anchor.setAttribute('href', '#licensing-contact-title');
        document.closest = () => anchor;
        const click = Object.assign(new Event('click', { cancelable: true }), { button: 0 });
        document.dispatchEvent(click);
        assert.equal(click.defaultPrevented, false);
    });

    function licensingForm(respond = () => Response.json({ accepted: true }, { status: 202 })) {
        const document = navigationDocument();
        const form = Object.assign(new EventTarget(), {
            hidden: true, isConnected: true, action: 'https://worker.example/contact',
            reset() { controls['#licensing-message'].value = ''; }
        });
        const plan = Object.assign(new EventTarget(), { dataset: { licensingTopic: 'family' } });
        const controls = Object.fromEntries([
            '#licensing-topic', '#licensing-company', '#licensing-email', '#licensing-message',
            '[data-sitekey]', 'button[type="submit"]', '[role="status"]'
        ].map(key => [key, document.createElement('input')]));
        const message = 'Can we use A+B?\n&cc=other@example.com';
        controls['#licensing-company'].value = 'Test & Co';
        controls['#licensing-email'].value = 'sender@example.org';
        controls['#licensing-message'].value = message;
        controls['[role="status"]'].hidden = true;
        controls['button[type="submit"]'].disabled = false;
        form.querySelector = selector => controls[selector];
        document.querySelector = () => ({
            querySelector: key => key === '.licensing-form' ? form : null,
            querySelectorAll: () => [plan]
        });
        const events = [];
        const requests = [];
        const challenges = [];
        let leads = 0;
        const window = runNavigation({
            document, setTimeout, clearTimeout, AbortSignal,
            window: {
                trackEvent: (...args) => events.push(args),
                trackLicensingLead: () => leads++,
                ESPectreSite: { directOriginKind: () => 'production' },
                turnstile: {
                    render(container, options) {
                        challenges.push(options);
                        options.callback('token-' + challenges.length);
                        return 'widget';
                    },
                    remove() {}
                }
            },
            fetch: async (url, options) => {
                requests.push({ url, options });
                return respond(requests.length);
            }
        });
        window.initLicensing();
        const submit = () => form.dispatchEvent(new Event('submit', { cancelable: true }));
        return {
            document, window, form, plan, controls, message, events, requests, challenges, submit,
            get leads() { return leads; }
        };
    }

    it('focuses a blank licensing message before requesting a challenge or sending data', () => {
        const { document, controls, submit, challenges, requests } = licensingForm();
        const message = controls['#licensing-message'];
        message.value = '  \n ';
        assert.equal(submit(), false);
        assert.equal(document.activeElement, message);
        assert.equal(controls['[role="status"]'].hidden, false);
        assert.equal(controls['button[type="submit"]'].disabled, false);
        assert.equal(challenges.length, 0);
        assert.equal(requests.length, 0);
    });

    it('removes a failed Turnstile script and retries verification on the next submission', async () => {
        const inquiry = licensingForm();
        const { document, window, controls, submit, requests, message } = inquiry;
        const turnstile = window.turnstile;
        delete window.turnstile;
        document.head = document.createElement('head');
        submit();
        const script = document.head.querySelector('script');
        const checking = controls['[role="status"]'].textContent;
        assert.equal(new URL(script.src).origin, 'https://challenges.cloudflare.com');
        assert.equal(controls['button[type="submit"]'].disabled, true);
        script.remove = () => document.head.replaceChildren();
        script.onerror();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(document.head.querySelectorAll('script').length, 0);
        assert.equal(controls['#licensing-message'].value, message);
        assert.equal(controls['[role="status"]'].hidden, false);
        assert.notEqual(controls['[role="status"]'].textContent, checking);
        assert.equal(controls['button[type="submit"]'].disabled, false);
        assert.equal(requests.length, 0);
        assert.equal(inquiry.leads, 0);

        submit();
        const retry = document.head.querySelector('script');
        assert.equal(retry.src, script.src);
        assert.equal(requests.length, 0);
        window.turnstile = turnstile;
        retry.onload();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(requests.length, 1);
        assert.equal(JSON.parse(requests[0].options.body).token, 'token-1');
        assert.equal(inquiry.leads, 1);
    });

    it('preserves the licensing inquiry without counting a lead when the request fails', async () => {
        let sending;
        const inquiry = licensingForm(() => {
            sending = controls['[role="status"]'].textContent;
            throw new TypeError('Network unavailable');
        });
        const { controls, submit, requests, message } = inquiry;
        submit();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(requests.length, 1);
        assert.equal(inquiry.leads, 0);
        assert.equal(controls['#licensing-message'].value, message);
        assert.equal(controls['button[type="submit"]'].disabled, false);
        assert.equal(controls['[role="status"]'].hidden, false);
        assert.notEqual(controls['[role="status"]'].textContent, sending);
    });

    it('sends one verified licensing inquiry, preserves failed input, and only counts acceptance', async () => {
        const inquiry = licensingForm(attempt => Response.json({ accepted: attempt === 2 }, { status: 202 }));
        const { window, form, plan, controls, message, events, requests, challenges, submit } = inquiry;
        window.initLicensing();
        assert.equal(form.hidden, false);
        plan.dispatchEvent(new Event('click'));
        form.dispatchEvent(new Event('input'));
        form.dispatchEvent(new Event('input'));
        assert.deepEqual(events.map(([name]) => name), ['licensing_plan_select', 'commercial_form_start']);
        assert.equal(events[0][1].licensing_topic, 'family');
        assert.equal(events[1].length, 1);
        assert.equal(submit(), false);
        assert.equal(submit(), false);
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(requests.length, 1);
        assert.equal(challenges[0].action, 'licensing');
        assert.equal(requests[0].url, form.action);
        assert.equal(requests[0].options.method, 'POST');
        assert.deepEqual(JSON.parse(requests[0].options.body), {
            email: 'sender@example.org', topic: 'family', message, company: 'Test & Co', token: 'token-1'
        });
        assert.equal(inquiry.leads, 0);
        assert.equal(controls['#licensing-message'].value, message);
        assert.equal(controls['button[type="submit"]'].disabled, false);
        submit();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(JSON.parse(requests[1].options.body).token, 'token-2');
        assert.equal(inquiry.leads, 1);
        assert.equal(controls['#licensing-message'].value, '');
        assert.equal(controls['[role="status"]'].hidden, false);
        window.ESPectreSite.directOriginKind = () => 'loopback';
        form.hidden = true;
        window.initLicensing();
        assert.equal(controls['button[type="submit"]'].disabled, true);
    });

    it('keeps focus and the displayed example aligned when switching code tabs', () => {
        const document = navigationDocument();
        const panels = ['cpp', 'python', 'shell'].map(id => ({ id }));
        const tabs = panels.map(({ id }) => {
            const tab = document.createElement('button');
            tab.setAttribute('aria-controls', id);
            return tab;
        });
        const group = { dataset: {}, querySelectorAll: selector => selector === '[role="tab"]' ? tabs : panels };
        document.querySelectorAll = () => [group];
        runNavigation({ document }).initCodeTabs();
        tabs[1].dispatchEvent(new Event('click'));
        pressKey(tabs[1], 'Tab');
        assert.equal(panels[1].hidden, false);
        for (const [from, key, to] of [[1, 'Home', 0], [0, 'ArrowLeft', 2], [2, 'ArrowRight', 0], [0, 'End', 2]]) {
            pressKey(tabs[from], key);
            assert.equal(document.activeElement, tabs[to]);
            assert.deepEqual(panels.filter(panel => !panel.hidden), [panels[to]]);
            assert.deepEqual(tabs.filter(tab => tab.tabIndex === 0), [tabs[to]]);
            assert.equal(tabs[to].getAttribute('aria-selected'), 'true');
        }
    });

    it('closes the mobile menu on Escape, an outside click, or a link selection', async () => {
        const document = navigationDocument();
        const toggle = document.createElement('button');
        const label = document.createElement('span');
        toggle.querySelector = () => label;
        const nav = document.createElement('nav');
        const downloads = { open: true, contains: () => false };
        document.documentElement = { hasAttribute: () => false };
        document.querySelector = () => toggle;
        document.getElementById = () => nav;
        document.querySelectorAll = selector => selector === 'details.sdk-download[open]' ? [downloads] : [];
        runNavigation({ document, window: { requestAnimationFrame: fn => fn() } });
        document.dispatchEvent(new Event('DOMContentLoaded'));
        await new Promise(resolve => setImmediate(resolve));
        nav.closest = () => document.createElement('a');
        document.dispatchEvent(new Event('click'));
        pressKey(document, 'Escape');
        for (const close of [() => pressKey(document, 'Escape'), () => document.dispatchEvent(new Event('click')),
            () => nav.dispatchEvent(new Event('click'))]) {
            toggle.dispatchEvent(new Event('click'));
            pressKey(document, 'Tab');
            assert.equal(toggle.getAttribute('aria-expanded'), 'true');
            const openLabel = label.textContent;
            close();
            assert.equal(toggle.getAttribute('aria-expanded'), 'false');
            assert.notEqual(label.textContent, openLabel);
            assert.equal(nav.classList.contains('is-open'), false);
        }
        assert.equal(document.activeElement, toggle);
        assert.equal(downloads.open, false);
    });

    it('uses canonical paths for static pages and SPA navigation', () => {
        const mainNavigationPaths = routeManifest.navigation.main
            .map((name) => routeManifest.routes.find((route) => route.name === name)?.staticPath);
        const relativePaths = (html) => [...html.matchAll(/<a href="(\/(?:[^"]*\/)?)"/g)]
            .map((match) => match[1]);
        for (const source of [index, read('docs/web/404.html')]) {
            const mainNavigation = source.match(/<nav class="main-nav"[^>]*>([\s\S]*?)<\/nav>/)?.[1] || '';
            const exploreLinks = source.match(/<div class="home-resource-links">([\s\S]*?)<\/div>/)?.[1] || '';
            assert.deepEqual(relativePaths(mainNavigation), mainNavigationPaths);
            assert.deepEqual(relativePaths(exploreLinks), mainNavigationPaths.slice(1));
            for (const route of routeManifest.routes.filter(({ navLabel }) => navLabel)) {
                assert.match(mainNavigation, new RegExp(`<a href="${route.staticPath}"[^>]*>${route.navLabel}</a>`));
                assert.match(exploreLinks, new RegExp(`<a href="${route.staticPath}"><strong>${route.navLabel}</strong>`));
            }
        }
    });

    it('keeps the Home hero out of the first paint while a deep SPA route boots', () => {
        const attributes = new Map();
        const document = {
            documentElement: {
                dataset: {},
                setAttribute: (name, value) => attributes.set(name, value),
                removeAttribute: (name) => attributes.delete(name),
            },
        };
        const window = {
            location: { hash: '#guide-setup' },
        };
        window.self = window;
        window.top = window;
        runSiteScript('docs/web/assets/js/route-bootstrap.js', createContext({ document, URL, window }));
        assert.equal(attributes.has('data-spa-booting'), true);
        assert.match(styles, /html\[data-spa-booting\] \.js-page\[data-page="home"\] \{ display: none; \}/);
        assert.match(index, /<script src="\/assets\/js\/route-bootstrap\.js\?v=[a-f0-9]{12}"><\/script>/);
        assert.ok(
            index.indexOf('route-bootstrap.js') < index.indexOf('espectre-direct.js'),
            'the route bootstrap must run before deferred application scripts'
        );
    });

    it('keeps the interactive portal inert when embedded by another origin', () => {
        const attributes = new Map([['data-frame-guard', '']]);
        const document = {
            documentElement: {
                dataset: {},
                setAttribute: (name, value) => attributes.set(name, value),
                removeAttribute: (name) => attributes.delete(name),
            },
        };
        const window = { location: { hash: '#tool-configure' } };
        window.self = window;
        window.top = {};
        runSiteScript('docs/web/assets/js/route-bootstrap.js', createContext({ document, URL, window }));
        assert.equal(attributes.has('data-frame-guard'), true);
        assert.equal(attributes.has('data-spa-booting'), false);
        assert.match(index, /<html[^>]+data-frame-guard/);
        assert.match(index, /<style>html\[data-frame-guard\] \{ visibility: hidden; \}<\/style>/);
        assert.match(index, /<noscript><style>html\[data-frame-guard\] \{ visibility: visible; \}<\/style><\/noscript>/);
        assert.match(styles, /html\[data-frame-guard\] \{ visibility: hidden; \}/);
    });

    it('resolves canonical page anchors before entering the SPA', () => {
        const window = { ESPectreRouteManifest: routeManifest };
        runRegistry(window);
        const routes = window.ESPectreRoutes;
        assert.equal(routes.siteOrigin, routeManifest.siteOrigin);
        const target = routes.staticTargetForHref(
            '/guides/setup/#setup-native-discovery',
            'https://test.espectre.dev/'
        );

        assert.equal(target.route, 'guide-setup');
        assert.equal(target.anchor, 'setup-native-discovery');
        assert.equal(
            routes.staticTargetForHref('https://example.com/guides/setup/', 'https://test.espectre.dev/'),
            null
        );
        assert.equal(
            routes.staticTargetForHref('/guides/setup/?source=external', 'https://test.espectre.dev/'),
            null
        );
    });

    it('keeps plain Home and logo clicks in the active app session', () => {
        const routed = [];
        const app = runAppShell({
            route: 'tool-monitor',
            navigateToRoute: target => routed.push(target),
            window: { location: new URL('/tools/monitor/', routeManifest.siteOrigin) },
        });
        for (const [attrs, expected] of [[{}, true], [{ ctrlKey: true }, false], [{ metaKey: true }, false]]) {
            let prevented = false;
            app.interceptCanonicalLinks({
                button: 0, ...attrs,
                target: { closest: () => ({ getAttribute: () => '/', hasAttribute: () => false }) },
                preventDefault() { prevented = true; }
            });
            assert.equal(prevented, expected);
        }
        assert.deepEqual(routed, ['home']);
    });

    it('normalizes explicit HTML entries and static-page clicks to root SPA hashes', () => {
        const listeners = new Map();
        const replacements = [];
        const assignments = [];
        const location = {
            pathname: '/index.html',
            href: 'https://espectre.dev/index.html#contact',
            search: '',
            hash: '#contact',
            assign: (href) => assignments.push(href),
        };
        const history = {
            state: { source: 'test' },
            replaceState: (state, title, href) => replacements.push(String(href)),
        };
        const document = {
            documentElement: { hasAttribute: (name) => name === 'data-static-page' },
            addEventListener: (type, listener) => listeners.set(type, listener),
            querySelectorAll: () => [],
        };
        const window = {
            location,
            history,
            matchMedia: () => ({ matches: false, addEventListener: () => {} }),
            ESPectreRoutes: {
                staticTargetForHref: (href) => {
                    if (href === '/contact/') return { route: 'contact', anchor: '' };
                    if (href === '/privacy/#cookie-settings') return { route: 'privacy', anchor: 'cookie-settings' };
                    if (href === '/roadmap/#roadmap-research-title') {
                        return { route: 'roadmap', anchor: 'roadmap-research-title' };
                    }
                    return null;
                }
            },
        };
        runNavigation({ document, window });

        assert.deepEqual(replacements, ['https://espectre.dev/#contact']);
        for (const props of [{ ctrlKey: true }, { button: 1 }, { defaultPrevented: true },
            { target: { closest: () => ({ target: '_blank' }) } },
            { target: { closest: () => ({ getAttribute: () => '/unmapped/' }) } }]) {
            listeners.get('click')({
                button: 0, target: { closest: () => ({ getAttribute: () => '/contact/' }) }, ...props,
                preventDefault: () => assert.fail('The browser should handle this click'),
            });
        }
        listeners.get('click')({
            button: 0,
            target: { closest: () => ({
                classList: { contains: name => name === 'js-cookie-settings' },
                getAttribute: () => '/privacy/#cookie-settings',
            }) },
            preventDefault: () => assert.fail('Cookie preferences must remain on the static page'),
        });
        assert.deepEqual(assignments, []);
        let prevented = false;
        listeners.get('click')({
            defaultPrevented: false,
            button: 0,
            metaKey: false,
            ctrlKey: false,
            shiftKey: false,
            altKey: false,
            target: {
                closest: () => ({
                    target: '',
                    getAttribute: () => '/contact/',
                }),
            },
            preventDefault: () => { prevented = true; },
        });
        assert.equal(prevented, true);
        listeners.get('click')({
            defaultPrevented: false,
            button: 0,
            metaKey: false,
            ctrlKey: false,
            shiftKey: false,
            altKey: false,
            target: {
                closest: () => ({
                    target: '',
                    getAttribute: () => '/roadmap/#roadmap-research-title',
                }),
            },
            preventDefault: () => {},
        });
        location.pathname = '/tools/device-settings/';
        location.href = 'https://espectre.dev/tools/device-settings/?target=192.168.1.42';
        location.search = '?target=192.168.1.42';
        listeners.get('click')({
            defaultPrevented: false,
            button: 0,
            metaKey: false,
            ctrlKey: false,
            shiftKey: false,
            altKey: false,
            target: {
                closest: () => ({
                    target: '',
                    getAttribute: () => '/#tool-configure',
                }),
            },
            preventDefault: () => {},
        });
        assert.deepEqual(assignments, [
            '/#contact',
            '/?anchor=roadmap-research-title#roadmap',
            '/?target=192.168.1.42#tool-configure'
        ]);
    });

    it('returns a refreshed SPA route to the app shell without redirecting direct visits', () => {
        function runBootstrap({ navigationType, rememberedRoute }) {
            const replacements = [];
            const location = {
                pathname: '/tools/monitor/',
                href: 'https://espectre.dev/tools/monitor/?target=192.168.1.42#diagnostics',
                search: '?target=192.168.1.42',
                hash: '#diagnostics',
                replace: (href) => replacements.push(href),
            };
            const document = {
                documentElement: {
                    dataset: { spaRoute: 'tool-monitor' },
                    setAttribute: () => {},
                },
            };
            const window = {
                location,
                history: {
                    state: rememberedRoute ? { espectreRoute: rememberedRoute } : null,
                    replaceState: () => {},
                },
                performance: { getEntriesByType: () => [{ type: navigationType }] },
            };
            runSiteScript('docs/web/assets/js/route-bootstrap.js', createContext({ document, URL, window }));
            return replacements;
        }

        const reload = runBootstrap({
            navigationType: 'reload',
            rememberedRoute: 'tool-monitor',
        });
        assert.deepEqual(reload, [
            '/?target=192.168.1.42&anchor=diagnostics#tool-monitor'
        ]);

        const directVisit = runBootstrap({
            navigationType: 'navigate',
            rememberedRoute: 'tool-monitor',
        });
        assert.deepEqual(directVisit, []);

        const standaloneReload = runBootstrap({
            navigationType: 'reload',
            rememberedRoute: '',
        });
        assert.deepEqual(standaloneReload, []);
    });

});

describe('SDK reference navigation', () => {
    function referencePage(fetchFragment, fetchManifest = async manifest => ({ ok: true, json: async () => manifest }),
        { staticPage = false, search = '', fragmentNodes = [], indexUrl = '/api-index.json' } = {}) {
        const path = routeManifest.routes.find((route) => route.name === 'sdk-api').staticPath;
        const location = new URL(path, routeManifest.siteOrigin);
        location.search = search;
        const scrolled = [];
        const sourceHtml = read('docs/web/content/sdk/api.html');
        const overview = [...sourceHtml.matchAll(/<h2 id="([^"]+)"/g)]
            .map((match) => ({ id: match[1], scrollIntoView() {}, focus() {} }));
        const overviewHtml = sourceHtml.split('data-api-reference-overview')[1];
        for (const [, href] of overviewHtml.matchAll(/<a\b[^>]*\bhref="([^"]+)"/g)) {
            overview.push(new URL(href, location));
        }
        const document = navigationDocument();
        const element = document.createElement;
        const content = element('div');
        content.childNodes = overview;
        const filter = element('input');
        const results = element('div');
        const popover = { hidden: true };
        const label = {};
        const warnings = [];
        let click;
        const browser = {
            dataset: { apiIndex: indexUrl },
            closest: () => staticPage ? null : ({ dataset: { page: 'sdk-api' } }),
            addEventListener(name, handler) { if (name === 'click') click = handler; },
            scrollIntoView() {},
            querySelectorAll: () => [],
            querySelector: (selector) => ({
                '[data-api-reference-content]': content,
                '[data-api-reference-overview]': content,
                '[data-api-reference-version]': label,
                '[data-api-reference-filter]': filter,
                '[data-api-reference-results]': results,
                '[data-api-reference-popover]': popover,
            })[selector],
        };
        const manifest = {
            sdk_version: '3.0.0', source_commit: 'a'.repeat(40), default: 'index',
            entries: [
                { refid: 'index', name: 'Index', kind: 'index', fragment: 'index.html' },
                { refid: 'type', name: 'espectre::type', kind: 'class', fragment: 'type.html' },
                { refid: 'other', name: 'espectre::other', kind: 'class', fragment: 'other.html' },
            ],
        };
        const historyListeners = [];
        const popstate = () => Promise.all(historyListeners.map(listener => listener()));
        const context = {
            document: Object.assign(document, {
                createElement(tag) {
                    if (tag !== 'template') return element(tag);
                    // The fixture uses each response body as a section ID and supplies its parsed DOM nodes.
                    return {
                        set innerHTML(id) {
                            this.content = { id, querySelectorAll: () => fragmentNodes,
                                scrollIntoView() { scrolled.push(id); }, focus() {} };
                        },
                    };
                },
                documentElement: { hasAttribute: name => staticPage && name === 'data-static-page' },
                getElementById: name => content.childNodes.find(node => node.id === name),
                querySelector: () => browser,
                querySelectorAll: (selector) => selector.startsWith('[data-api-reference-browser]') ? [browser] : [],
            }),
            window: {
                location, ESPectreRoutes: { routeForPath: (url) => url === path ? 'sdk-api' : '' },
                addEventListener(name, listener) { if (name === 'popstate') historyListeners.push(listener); },
                history: { pushState: (_state, _title, url) => { location.href = new URL(url, location).href; } },
                requestAnimationFrame: callback => callback(),
            },
            console: { warn: (...args) => warnings.push(args) },
            fetch: (url) => url === browser.dataset.apiIndex ? fetchManifest(manifest, url) : fetchFragment(url),
        };
        runNavigation(context).initApiReferenceBrowsers();
        const sync = context.window.syncApiReference;
        function select(refid = 'type', member = '') {
            let prevented = false;
            const result = click({
                button: 0,
                target: { closest: () => ({ dataset: { apiReferenceRef: refid, apiReferenceMember: member } }) },
                preventDefault() { prevented = true; },
            });
            assert.ok(prevented, 'Symbol links must stay in the app session');
            return result;
        }
        function followAnchor(id) {
            const link = { dataset: {}, hash: '#' + id, getAttribute: () => '#' + id, hasAttribute: () => false };
            const event = {
                button: 0,
                target: { closest: selector => selector.includes('a[href') ? link : null },
                preventDefault() { this.defaultPrevented = true; },
            };
            const handled = click(event);
            if (event.defaultPrevented) return handled;
            if (staticPage) {
                // On the static page, native fragment navigation fires popstate.
                location.hash = id;
                return popstate();
            }
            const app = runAppShell({
                window: { location, history: context.window.history, syncApiReference: sync },
                route: 'sdk-api',
                loadStaticContent: async () => true, focusRouteAnchor: () => true,
                document: { getElementById: context.document.getElementById, querySelector: () => content },
            });
            app.interceptCanonicalLinks(event);
            assert.ok(event.defaultPrevented);
        }
        return { window: context.window, document: context.document, location, content, overview, sync, select,
            path, followAnchor, scrolled, popstate, filter, results, popover, browser, label, warnings };
    }

    it('loads the current SDK reference, selects symbols, and rejects invalid manifests', async () => {
        const commit = 'a'.repeat(40);
        const version = '3.0.0-rc2+build';
        const indexUrl = '/artifacts/sdk/api/api-index.json';
        const base = '/artifacts/sdk/api/';
        for (const scenario of ['selected', 'latest', 'missing', 'invalid-commit', 'incomplete', 'invalid-version',
            'missing-commit', 'missing-version']) {
            const requests = [];
            const search = scenario === 'latest' ? '' : '?api=controller&member=setup';
            const h = referencePage(async url => {
                requests.push(url);
                return { ok: true, text: async () => 'setup' };
            }, async (manifest, url) => {
                requests.push(url);
                return { ok: scenario !== 'missing', status: 404,
                    json: async () => ({
                        ...manifest,
                        source_commit: scenario === 'invalid-commit' ? 'short-sha' : scenario === 'missing-commit' ? null : commit,
                        sdk_version: scenario === 'invalid-version' ? 'unknown' : scenario === 'missing-version' ? null : version,
                        entries: scenario === 'incomplete' ? [] : [...manifest.entries,
                            { refid: 'controller', name: 'Controller', kind: 'class', fragment: 'controller.html' },
                            { refid: 'listener', name: 'Listener', kind: 'class', fragment: 'listener.html' }],
                    }) };
            }, { search, indexUrl });
            await h.sync();
            assert.equal(h.content.getAttribute('aria-busy'), undefined);
            if (['selected', 'latest'].includes(scenario)) {
                assert.equal(h.browser.apiReferenceManifest.sdk_version, version);
                assert.equal(h.filter.disabled, false);
                assert.equal(h.browser.apiReferenceBase, base);
                assert.equal(h.label.title, commit);
                if (scenario === 'selected') {
                    assert.deepEqual(requests, [indexUrl, base + 'controller.html']);
                    assert.deepEqual(h.scrolled, ['setup']);
                    await h.select('listener', 'on_ready');
                    assert.equal(h.location.searchParams.get('api'), 'listener');
                    assert.equal(h.location.searchParams.get('member'), 'on_ready');
                } else {
                    assert.deepEqual(requests, [indexUrl]);
                    assert.deepEqual(h.content.childNodes, h.overview);
                }
            } else {
                assert.equal(h.browser.apiReferenceManifest, null);
                assert.equal(h.filter.disabled, true);
                assert.deepEqual(h.content.childNodes, h.overview);
                assert.equal(h.warnings.length, 1);
                assert.deepEqual(requests, [indexUrl]);
            }
        }
    });

    it('filters SDK symbols and keeps keyboard focus and the selected symbol in sync', async () => {
        const h = referencePage(async () => ({ ok: true, text: async () => 'details' }));
        await h.sync();
        await h.select();
        const search = value => {
            h.filter.value = value;
            h.filter.dispatchEvent(new Event('input'));
        };
        h.filter.focus();
        assert.equal(h.filter.getAttribute('aria-expanded'), 'true');
        assert.equal(h.popover.hidden, false);
        search('absent');
        assert.equal(h.results.querySelectorAll('button').length, 0);
        search('CLASS');
        const options = h.results.querySelectorAll('button');
        assert.deepEqual(options.map(button => button.dataset.apiReferenceRef), ['type', 'other']);
        pressKey(h.filter, 'ArrowDown');
        assert.equal(h.document.activeElement, options[0]);
        pressKey(h.results, 'ArrowDown');
        assert.equal(h.document.activeElement, options[1]);
        pressKey(h.results, 'ArrowUp');
        assert.equal(h.document.activeElement, options[0]);
        pressKey(h.results, 'ArrowUp');
        assert.equal(h.document.activeElement, h.filter);
        pressKey(h.results, 'Escape');
        assert.equal(h.document.activeElement, h.filter);
        assert.equal(h.popover.hidden, true);
        assert.equal(h.filter.getAttribute('aria-expanded'), 'false');
        assert.ok(h.filter.value.includes('type'));
        search('other');
        assert.equal(h.popover.hidden, false);
        pressKey(h.filter, 'Escape');
        assert.equal(h.popover.hidden, true);
        assert.equal(h.document.activeElement, null);
        h.filter.focus();
        h.document.dispatchEvent(new Event('click'));
        assert.equal(h.popover.hidden, true);
    });

    it('leaves modified SDK links alone and opens explicit cross-references outside the picker', async () => {
        let requests = 0;
        const h = referencePage(async () => {
            requests++;
            return { ok: true, text: async () => 'setup' };
        }, async manifest => ({
            ok: true, json: async () => ({
                ...manifest, entries: manifest.entries.map(entry => ({ ...entry, discoverable: entry.refid !== 'type' })),
            }),
        }), { search: '?api=unknown' });
        await h.sync();
        assert.equal(h.browser.dataset.apiReferenceCurrent, 'index');
        assert.equal(h.results.querySelectorAll('button').some(item => item.dataset.apiReferenceRef === 'type'), false);
        const link = h.document.createElement('a');
        link.dataset.apiReferenceRef = 'type';
        link.closest = selector => selector === '[data-api-reference-browser]' ? null : link;
        h.window.initApiReferenceBrowsers({ querySelectorAll: s => s.startsWith('[data-api-reference-ref]') ? [link] : [] });
        const click = props => link.dispatchEvent(Object.assign(new Event('click', { cancelable: true }), { button: 0, ...props }));
        assert.ok(click({ button: 1 }));
        assert.ok(click({ metaKey: true }));
        assert.equal(requests, 0);
        assert.equal(click({}), false);
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(requests, 1);
        assert.equal(h.location.searchParams.get('api'), 'type');
        await h.select('index');
        assert.equal(h.location.searchParams.has('api'), false);
        assert.deepEqual(h.content.childNodes, h.overview);
        h.location.pathname = '/guides/';
        h.location.search = '?api=other';
        await h.sync();
        assert.equal(requests, 1);
    });

    it('renders generated SDK tables with relative, site, and external documentation links', async () => {
        const links = ['#setup', '/sdk/', './controller.html', '../api/', 'https://example.org/guide'];
        const fragmentNodes = links.map(value => ({ localName: 'a', attributes: [{ name: 'href', value }] }));
        fragmentNodes.push({
            localName: 'td', attributes: [{ name: 'style', value: 'width: 1%' }, { name: 'aria-label', value: 'type' }],
        });
        const h = referencePage(async () => ({ ok: true, text: async () => 'setup' }), undefined,
            { search: '?api=type&member=setup', fragmentNodes });
        await h.sync();
        assert.equal(h.browser.dataset.apiReferenceCurrent, 'type');
        assert.deepEqual(h.scrolled, ['setup']);
        assert.deepEqual(h.warnings, []);
    });

    it('keeps the SDK picker usable after an initial fragment failure and allows a retry', async () => {
        for (const failure of ['http', 'fragment']) {
            const fragmentNodes = failure === 'fragment' ? [{ localName: 'figure', attributes: [] }] : [];
            let requests = 0;
            const h = referencePage(async () => {
                if (++requests === 1 && failure === 'http') return { ok: false, status: 503 };
                return { ok: true, text: async () => 'details' };
            }, undefined, { search: '?api=type', fragmentNodes });
            await h.sync();
            assert.equal(h.content.getAttribute('aria-busy'), undefined);
            assert.equal(h.content.childNodes[0].localName, 'p');
            assert.equal(h.filter.disabled, false);
            const selected = () => h.results.childNodes.find(node => node.getAttribute('aria-selected') === 'true');
            assert.equal(selected()?.dataset.apiReferenceRef, 'index');
            assert.equal(h.filter.value, selected().childNodes[0].textContent);
            fragmentNodes.splice(0, fragmentNodes.length, { localName: 'a', attributes: [{ name: 'href', value: '#details' }] });
            await h.select();
            assert.equal(requests, 2);
            assert.equal(selected().dataset.apiReferenceRef, 'type');
            assert.equal(h.content.childNodes[0].id, 'details');
        }
    });

    it('fetches each SDK symbol once on history navigation across routes and within the reference', async () => {
        for (const staticPage of [false, true]) {
            const fetched = [];
            const h = referencePage(async url => {
                fetched.push(url);
                return { ok: true, text: async () => url };
            }, undefined, { staticPage });
            if (!staticPage) {
                await h.sync();
                // The SPA has previously initialized the reference and is returning from home.
                const { window } = h;
                window.ESPectreRouteManifest = routeManifest;
                window.scrollTo = () => {};
                runRegistry(window);
                const app = runAppShell({
                    window, route: 'home', dropdownOpen: false,
                    document: { documentElement: { hasAttribute: () => false, toggleAttribute() {}, removeAttribute() {} } },
                    loadStaticContent: async () => true,
                    pendingLiveDestination: '', cancelDirectDiscovery() {}, focusRouteContent() {},
                    renderBrowserSupport() {}, renderDirectBrowserGuidance() {}, renderConnection() {}, consumeDirectHandoff() {},
                });
                window.addEventListener('popstate', app.onPopState);
            }
            await new Promise(resolve => setImmediate(resolve));
            for (const symbol of ['type', 'other']) {
                h.location.search = '?api=' + symbol;
                await h.popstate();
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(h.content.childNodes[0].id, '/' + symbol + '.html');
            }
            assert.deepEqual(fetched, ['/type.html', '/other.html']);
        }
    });

    it('loads the SDK picker when a legacy hash changes on the running homepage', async () => {
        let requests = 0;
        const h = referencePage(async () => ({ ok: true, text: async () => 'symbol' }), async manifest => {
            requests++;
            return { ok: true, json: async () => manifest };
        });
        const { location } = h;
        location.href = new URL('/?gclid=Click-123#sdk-api', location).href;
        const routes = [];
        const history = { replaceState: (_state, _title, url) => { location.href = new URL(url, location).href; } };
        const app = runAppShell({
            window: { location, history }, route: 'home',
            setRoute: target => routes.push(target),
        });
        app.onPopState();
        assert.deepEqual(routes, ['sdk-api']);
        await h.sync();
        assert.equal(requests, 1);
        assert.equal(location.pathname, h.path);
        assert.equal(location.hash, '');
        assert.equal(location.search, '?gclid=Click-123');
        await h.select();
        assert.equal(location.pathname, h.path);
        assert.equal(location.searchParams.get('api'), 'type');
    });

    it('falls back to the SDK member only when the saved section is absent from the symbol', async () => {
        const h = referencePage(async () => ({ ok: true, text: async () => 'method' }));
        h.location.search = '?api=type&member=method';
        h.location.hash = h.overview[0].id;
        await h.sync();
        assert.deepEqual(h.scrolled, ['method']);

        h.content.childNodes.push({ id: 'details', scrollIntoView() { h.scrolled.push(this.id); } });
        h.location.hash = 'details';
        await h.sync();
        assert.deepEqual(h.scrolled, ['method', 'details']);
    });

    it('pins SDK guide links to the validated source commit and keeps the fallback until a successful retry', async () => {
        const commit = 'b'.repeat(40);
        const guide = 'https://github.com/francescopace/espectre/blob/main/docs/SDK.md';
        for (const failFirst of [false, true]) {
            let requests = 0;
            const h = referencePage(async () => ({ ok: true, text: async () => 'symbol' }), async manifest => {
                requests++;
                const source_commit = failFirst && requests === 1 ? 'invalid' : commit;
                return { ok: true, json: async () => ({ ...manifest, source_commit }) };
            });
            const destinations = () => h.content.querySelectorAll('a[href]').map(link => link.href);
            const original = destinations();
            assert.ok(original.includes(guide + '#optional-capability-groups'));
            assert.ok(original.includes(guide + '#versioning'));
            const pinned = original.map(href => href.replace(guide, guide.replace('/main/', '/' + commit + '/')));
            if (failFirst) {
                await h.sync();
                assert.deepEqual(destinations(), original);
            }
            await h.sync();
            assert.deepEqual(destinations(), pinned);
            await h.select();
            h.location.href = new URL(h.path + '#compatibility', h.location).href;
            await h.sync();
            assert.deepEqual(destinations(), pinned);
            assert.equal(h.location.hash, '#compatibility');
        }
    });

    it('handles overview links while the manifest is pending and retries a failed load in place', async () => {
        for (const failFirst of [false, true]) {
            let requests = 0;
            const h = referencePage(async () => ({ ok: true, text: async () => 'symbol' }), async (manifest) => {
                requests++;
                if (failFirst && requests === 1) return { ok: false, status: 503 };
                return { ok: true, json: async () => manifest };
            });
            const initial = h.sync();
            if (failFirst) await initial;
            await Promise.all([initial, h.select()]);
            assert.equal(requests, failFirst ? 2 : 1);
            assert.equal(h.location.searchParams.get('api'), 'type');
            assert.equal(h.content.childNodes[0].id, 'symbol');
        }
    });

    it('keeps linked overview headings through initialization and restores them on a cached SPA visit', async () => {
        const fetched = [];
        const h = referencePage(async (url) => {
            fetched.push(url);
            return { ok: true, text: async () => 'symbol' };
        });
        const anchors = [...read('docs/web/content/sdk.html').matchAll(/href="([^"]+#([^"]+))"/g)]
            .filter((match) => match[1].startsWith(h.path)).map((match) => match[2]);
        assert.ok(anchors.length);
        h.location.hash = anchors[0];
        await h.sync();
        for (const id of anchors) assert.ok(h.content.childNodes.some((heading) => heading.id === id));
        await h.select();
        assert.equal(h.location.hash, '');
        assert.equal(h.location.searchParams.get('api'), 'type');
        assert.equal(h.content.childNodes[0].id, 'symbol');
        h.location.href = new URL(h.path + '#' + anchors[0], h.location).href;
        const returning = h.sync();
        assert.deepEqual(h.content.childNodes, h.overview);
        await returning;
        assert.deepEqual(fetched, ['/type.html']);
    });

    it('ignores a late SDK symbol response after leaving the API route', async () => {
        let complete;
        const h = referencePage(() => new Promise((resolve) => { complete = resolve; }));
        await h.sync();
        const selecting = h.select();
        h.location.pathname = '/guides/';
        complete({ ok: true, text: async () => 'symbol' });
        await selecting;
        assert.equal(h.location.search, '');
        assert.deepEqual(h.content.childNodes, h.overview);
    });

    it('keeps the latest overview anchor when a symbol selection is still loading', async () => {
        for (const [waitingFor, search] of [['manifest', ''], ['fragment', '?gclid=Click-123']]) {
            const h = referencePage(async () => ({ ok: true, text: async () => 'symbol' }));
            const anchor = h.overview[0].id;
            h.location.search = search;
            const initial = h.sync();
            if (waitingFor === 'fragment') await initial;
            const selecting = h.select();
            h.followAnchor(anchor);
            await Promise.all([initial, selecting]);
            assert.equal(h.location.hash, '#' + anchor);
            assert.equal(h.location.search, search);
            assert.deepEqual(h.content.childNodes, h.overview);
        }
    });

    it('supersedes a pending SDK deep link when the visitor picks a visible overview section', async () => {
        for (const staticPage of [false, true]) {
            for (const waitingFor of ['manifest', 'fragment']) {
                let resume;
                const paused = new Promise(resolve => { resume = resolve; });
                const h = referencePage(async () => {
                    await paused;
                    return { ok: true, text: async () => 'symbol' };
                }, async manifest => {
                    if (waitingFor === 'manifest') await paused;
                    return { ok: true, json: async () => manifest };
                }, { staticPage, search: '?api=type&member=method&gclid=Click-123' });
                const initial = staticPage ? null : h.sync();
                await new Promise(resolve => setImmediate(resolve));
                const anchor = h.overview[0].id;
                const navigation = h.followAnchor(anchor);
                resume();
                await Promise.all([initial, navigation]);
                await new Promise(resolve => setImmediate(resolve));
                assert.equal(h.location.search, '?gclid=Click-123');
                assert.equal(h.location.hash, '#' + anchor);
                assert.deepEqual(h.content.childNodes, h.overview);
            }
        }
    });

    it('keeps a visible symbol section selected while Back loads another SDK symbol', async () => {
        for (const staticPage of [false, true]) {
            const search = '?api=other&member=method&gclid=Click-123';
            let resume;
            let pending;
            const h = referencePage(async (url) => {
                if (url === '/other.html') await pending;
                return { ok: true, text: async () => url === '/other.html' ? 'method' : 'details' };
            }, undefined, { staticPage, search });
            await h.sync();
            await h.select();
            const visible = h.content.childNodes[0];
            pending = new Promise(resolve => { resume = resolve; });
            h.location.search = search;
            const back = h.sync();
            const section = h.followAnchor(visible.id);
            resume();
            await Promise.all([back, section]);
            assert.equal(h.location.search, '?api=type&gclid=Click-123');
            assert.equal(h.location.hash, '#details');
            assert.equal(h.content.childNodes[0], visible);
        }
    });

    it('keeps the visible SDK symbol when its heading shares an ID with the overview', async () => {
        const h = referencePage(async () => ({ ok: true, text: async () => h.overview[0].id }));
        const search = '?api=type&member=method&gclid=Click-123';
        h.location.search = search;
        h.location.hash = h.overview[0].id;
        await h.sync();
        const symbol = h.content.childNodes[0];
        assert.notEqual(symbol, h.overview[0]);
        h.followAnchor(symbol.id);
        assert.equal(h.location.search, search);
        assert.equal(h.location.hash, '#' + symbol.id);
        assert.equal(h.content.childNodes[0], symbol);
    });
});

describe('website application lifecycle', () => {
    const settled = () => new Promise(resolve => setImmediate(resolve));

    function shell() {
        const document = navigationDocument();
        document.documentElement = document.createElement('html');
        const nodes = new Map();
        const get = selector => {
            if (!nodes.has(selector)) nodes.set(selector, document.createElement('div'));
            return nodes.get(selector);
        };
        document.querySelector = selector => nodes.get(selector);
        document.getElementById = id => get('#' + id);
        document.querySelectorAll = selector => nodes.has(selector) ? [get(selector)] : [];
        const location = new URL('/', routeManifest.siteOrigin);
        const update = (_state, _title, url) => { location.href = new URL(url, location).href; };
        const window = Object.assign(new EventTarget(), {
            history: { replaceState: update, pushState: update }, location, scrollTo() {},
        });
        const timers = new Set();
        const context = runAppShell({
            window, document, route: 'home', dropdownOpen: false, pendingLiveDestination: '',
            conn: { mode: null, status: 'disconnected' }, monitor: {}, directClient: null,
            deviceToolsReady: true, directCalloutVisible: false, connectionCalloutTimer: null,
            DIRECT_CALLOUT_DURATION_MS: 2000, configClearResolve: null, otaChannelChanged: false,
            renderBrowserSupport() {}, renderDirectBrowserGuidance() {}, renderConnection() {},
            cancelDirectDiscovery() {}, cancelWifiScan() {}, consumeDirectHandoff() {},
            setTimeout(callback) { timers.add(callback); return callback; },
            clearTimeout(callback) { timers.delete(callback); },
        });
        function expireTimers() {
            for (const callback of [...timers]) {
                timers.delete(callback);
                callback();
            }
        }
        return { context, document, get, window, timers, expireTimers };
    }

    it('preloads adjacent scenes, keeps only the active caption accessible, and respects reduced motion', () => {
        const { context, get, document, window, expireTimers } = shell();
        const section = get('.js-scrolly');
        const media = get('.hero-media');
        const frames = [];
        const scenes = [], captions = [], images = [];
        let reducedMotion = false;
        for (let i = 0; i < 3; i++) {
            const scene = document.createElement('section');
            const caption = document.createElement('p');
            const image = document.createElement('img');
            caption.classList.add('js-scrolly-caption');
            scene.dataset.scene = caption.dataset.scene = String(i);
            image.dataset.src = 'desktop-' + i;
            if (i === 0) image.dataset.srcMobile = 'mobile';
            image.setAttribute('data-src', image.dataset.src);
            scene.querySelector = () => image.hasAttribute('data-src') ? image : null;
            scenes.push(scene);
            captions.push(caption);
            images.push(image);
        }
        document.querySelectorAll = selector => selector === '.js-scrolly-scene' ? scenes : [...scenes, ...captions];
        get('.js-scrolly-current');
        get('.scrolly-stage');
        section.getBoundingClientRect = () => ({ top: -window.scrollY, height: 4000, bottom: 4000 - window.scrollY });
        window.innerHeight = 1000;
        window.scrollY = 0;
        window.matchMedia = query => ({ matches: query.includes('reduced-motion') ? reducedMotion : true });
        context.requestAnimationFrame = callback => frames.push(callback);
        context.scrollyInit();
        assert.equal(images[0].src, 'mobile');
        assert.equal(images[1].src, 'desktop-1');
        assert.equal(images[2].src, undefined);
        assert.equal(media.classList.contains('is-connected'), false);
        expireTimers();
        assert.ok(media.classList.contains('is-connected'));
        window.scrollY = 3200;
        window.dispatchEvent(new Event('resize'));
        window.dispatchEvent(new Event('scroll'));
        assert.equal(frames.length, 1);
        frames.shift()();
        assert.equal(images[2].src, 'desktop-2');
        assert.ok(captions[0].hasAttribute('inert'));
        assert.equal(captions[2].getAttribute('aria-hidden'), 'false');
        assert.ok(scenes[2].classList.contains('is-active'));
        reducedMotion = true;
        window.scrollY = 0;
        context.renderScrolly();
        assert.ok(media.classList.contains('is-connected'));
        assert.equal(captions[0].hasAttribute('inert'), false);
        assert.equal(captions[2].getAttribute('aria-hidden'), 'true');
        section.offsetParent = null;
        window.scrollY = 3200;
        context.renderScrolly();
        assert.ok(scenes[0].classList.contains('is-active'));
    });

    it('advances to the requested scene during smooth scrolling without intercepting text input', () => {
        const { context, get, document, window, expireTimers } = shell();
        const section = get('.js-scrolly');
        const positions = [];
        section.getBoundingClientRect = () => ({ top: -window.scrollY, height: 4000, bottom: 4000 - window.scrollY });
        document.querySelectorAll = () => [{}, {}, {}];
        window.innerHeight = 1000;
        window.scrollY = 0;
        window.scrollTo = ({ top, behavior }) => positions.push([top, behavior]);
        window.matchMedia = () => ({ matches: false });
        context.Element = class { closest() { return this; } };
        function key(key, props = {}) {
            let handled = false;
            context.scrollyHandleKeydown({ key, preventDefault() { handled = true; }, ...props });
            return handled;
        }
        assert.equal(key('Enter'), false);
        assert.equal(key('ArrowDown', { shiftKey: true }), false);
        assert.equal(key('ArrowDown', { target: new context.Element() }), false);
        assert.equal(key('ArrowUp'), false);
        assert.equal(key('ArrowDown'), true);
        assert.equal(key('ArrowDown'), true);
        assert.equal(key('ArrowDown'), false);
        expireTimers();
        window.scrollY = 1500;
        window.matchMedia = () => ({ matches: true });
        assert.equal(key('ArrowUp'), true);
        assert.deepEqual(positions, [[1500, 'smooth'], [2500, 'smooth'], [500, 'auto']]);
        window.scrollY = 4500;
        assert.equal(key('ArrowDown'), false);
        section.offsetParent = null;
        assert.equal(key('ArrowDown'), false);
    });

    it('keeps demo help visible and dismisses direct connection and error notices independently', async () => {
        const { context, get, timers, expireTimers } = shell();
        const callout = get('.js-connection-callout');
        get('.js-connection-callout-title');
        get('.js-connection-callout-message');
        const toast = get('.js-toast');
        context.conn = { mode: 'direct', status: 'connected' };
        context.showDirectConnectionCallout();
        context.showDirectConnectionCallout();
        context.syncConnectionCallout();
        assert.equal(callout.hidden, false);
        assert.equal(timers.size, 1);
        await context.runToolAction(async () => { throw new Error('offline'); }, assert.fail);
        assert.equal(toast.hidden, false);
        assert.equal(timers.size, 2);
        context.clearDirectConnectionCallout();
        context.syncConnectionCallout();
        assert.equal(callout.hidden, true);
        assert.equal(timers.size, 1);
        context.showDirectConnectionCallout();
        expireTimers();
        assert.ok(callout.hidden && toast.hidden);
        context.conn.mode = 'demo';
        for (const route of ['tool-monitor', 'tool-breathing', 'tool-theremin', 'tool-game']) {
            context.route = route;
            context.syncConnectionCallout();
            assert.equal(callout.hidden, false);
        }
        context.dropdownOpen = true;
        context.syncConnectionCallout();
        assert.ok(callout.hidden);
    });

    it('routes shared dialog, backdrop, and Escape decisions to the visible modal', async () => {
        const { context, get, window, document } = shell();
        const actions = [];
        const clear = get('.js-config-clear-modal');
        const ota = get('.js-ota-modal');
        const cancel = get('.js-config-clear-cancel');
        const confirm = get('.js-config-clear-confirm');
        const channel = get('#ota-channel');
        const close = get('.js-ota-close');
        const start = get('.js-ota-start');
        get('.js-ota-retry');
        Object.assign(window, {
            closeConfigClearDialog: decision => actions.push(decision), otaClose: () => actions.push('close'),
            cfgOtaStart: () => actions.push('start'), startManualOtaCheck: () => actions.push('check'),
        });
        context.sharedDialogsInit();
        const click = node => node.dispatchEvent(new Event('click'));
        click(confirm);
        click(cancel);
        click(clear);
        pressKey(document, 'Enter');
        pressKey(document, 'Escape');
        clear.hidden = true;
        click(start);
        channel.dispatchEvent(new Event('change'));
        await settled();
        assert.deepEqual(actions, [true, false, false, false, 'start']);
        assert.equal(context.otaChannelChanged, false);
        context.conn.mode = 'direct';
        channel.dispatchEvent(new Event('change'));
        click(close);
        click(ota);
        pressKey(document, 'Escape');
        ota.hidden = true;
        pressKey(document, 'Escape');
        await settled();
        assert.equal(context.otaChannelChanged, true);
        assert.deepEqual(actions.slice(5), ['check', 'close', 'close', 'close']);
    });

    it('forwards the selected device identity, transport, and destination from delegated controls', async () => {
        const { context, document, window } = shell();
        const actions = [];
        const input = {};
        const picker = { dataset: { openView: 'tool-monitor' } };
        class Button {
            constructor(selector, dataset = {}, inPicker = true) {
                this.selector = selector;
                this.dataset = dataset;
                this.picker = inPicker ? picker : null;
            }
            closest(selector) {
                if (selector === this.selector) return this;
                if (selector === '.device-connect-card') return { querySelector: () => input };
                if (['espectre-direct-connect', 'espectre-connection-picker'].includes(selector)) return this.picker;
            }
        }
        let click;
        document.addEventListener = (name, listener) => { if (name === 'click') click = listener; };
        Object.assign(context, {
            Element: Button, connectDirect: opts => actions.push({ ...opts }),
            discoverLocalPeers: node => actions.push(node), startDetection: transport => actions.push(transport),
            simulateDemoMotion: () => actions.push('motion'), connectDemo: view => actions.push(view),
        });
        window.otaOpen = node => actions.push(node);
        context.sharedToolControlsInit();
        const peer = { deviceId: 'desk', endpoint: 'http://desk.local', frontend: 'native' };
        const discovery = new Button('.js-direct-discover');
        const notice = new Button('.js-firmware-update-notice');
        for (const target of [
            {}, new Button('.js-connect-direct'), discovery, new Button('.direct-discovery-device', peer),
            new Button('.js-start-detection', { liveTransport: 'direct' }), new Button('.js-start-detection'),
            new Button('.js-demo'), new Button('.js-demo', {}, false), notice, new Button('.js-simulate-motion'),
        ]) {
            click({ target });
            await settled();
        }
        assert.equal(input.value, peer.deviceId);
        assert.deepEqual(actions, [
            { openView: picker.dataset.openView }, discovery, { ...peer, openView: picker.dataset.openView },
            'direct', '', 'tool-monitor', '', notice, 'motion',
        ]);
    });

    it('pauses discovery in a hidden tab and keeps a cached page session alive until a real page exit', () => {
        const { context, document, window } = shell();
        const actions = [];
        const record = key => arg => actions.push([key, arg]);
        Object.assign(context, {
            deviceToolsReady: false, syncDiagnosticsPolling: record('poll'), cancelWifiScan: record('wifi'),
            retryDirectReconnect: record('retry'),
            cancelRawTrafficDiscovery: ({ keepManual }) => actions.push(['raw', keepManual]),
            teardownConnection: record('disconnect'),
        });
        Object.assign(window, {
            flashCleanup: record('flash'), rawCsiStop: record('stop'), reportGameAbandon: record('abandon'),
            monitorStopAll: record('monitor'),
        });
        const exit = persisted => window.dispatchEvent(Object.assign(new Event('pagehide'), { persisted }));
        const visibility = () => document.dispatchEvent(new Event('visibilitychange'));
        const online = () => window.dispatchEvent(new Event('online'));
        visibility();
        online();
        exit(false);
        context.deviceToolsReady = true;
        exit(true);
        assert.deepEqual(actions, []);
        online();
        visibility();
        document.hidden = true;
        visibility();
        assert.deepEqual(actions, [['retry', undefined], ['retry', undefined], ['poll', undefined],
            ['poll', undefined], ['wifi', undefined], ['raw', true]]);
        for (const mode of [null, 'direct']) {
            context.conn.mode = mode;
            actions.length = 0;
            exit(false);
            assert.deepEqual(actions, [['flash', undefined], ['stop', 'page_exit'], ['abandon', 'page_exit'],
                [mode ? 'disconnect' : 'monitor', 'page_exit']]);
        }
    });

    it('starts on DOM ready and lets the header open, refocus, and leave the monitor', async () => {
        const { context, get, document, window } = shell();
        const header = get('.js-header-connect');
        const skip = get('.skip-link');
        const dropdown = get('.js-dropdown-toggle');
        for (const selector of ['.js-disconnect', '.js-config-clear-confirm', '.js-config-clear-modal',
            '.js-ota-start', '.js-ota-retry', '.js-ota-modal']) get(selector);
        const page = get('[data-page="tool-monitor"]');
        const clicks = [];
        Object.assign(context, {
            applyRoute: () => clicks.push(context.route), disconnect() {},
            demoStartPointer() {}, demoTrackPointer() {}, demoEndPointer() {}, Element: EventTarget,
        });
        document.closest = () => null;
        window.selectMonitorTransport = transport => clicks.push(transport);
        window.location.pathname = '/unknown/';
        document.dispatchEvent(new Event('DOMContentLoaded'));
        await settled();
        header.dispatchEvent(new Event('click'));
        header.dispatchEvent(new Event('click'));
        assert.deepEqual(clicks, ['home', 'direct', 'tool-monitor', 'direct']);
        assert.equal(document.activeElement, get('#monitor-direct-endpoint'));
        skip.dispatchEvent(new Event('click'));
        assert.equal(document.activeElement, page);
        dropdown.dispatchEvent(new Event('click'));
        assert.equal(context.dropdownOpen, true);
        document.dispatchEvent(new Event('click'));
        assert.equal(context.dropdownOpen, false);
        window.thereminStop = () => clicks.push('stop');
        context.navigateToRoute('guides');
        assert.deepEqual(clicks.slice(-2), ['stop', 'guides']);
    });

    it('leaves Breathing when its script loaded but the page fragment is missing', () => {
        const { context, document, window } = shell();
        let exits = 0;
        document.querySelector = () => null;
        document.fullscreenElement = document.webkitFullscreenElement = null;
        document.exitFullscreen = () => exits++;
        runSiteScript('docs/web/assets/js/breathing-tool.js', context);
        window.breathingStop = context.breathingStop;
        Object.assign(context, { route: 'tool-breathing', applyRoute() {} });
        context.setRoute('tool-monitor');
        assert.equal(context.route, 'tool-monitor');
        assert.equal(exits, 0);
    });

    it('drops symbol parameters and invalidates only snapshots that lack live updates on route exit', () => {
        const { context, window } = shell();
        const snapshots = new Map([['wifi', {}], ['sensing', {}]]);
        const client = { capabilities: { events: ['sensing'] } };
        Object.assign(context, {
            route: 'sdk-api', directClient: client, directResourceSessions: new Map([[client, { snapshots, pending: new Map() }]]),
            applyRoute() {},
        });
        window.location.search = '?api=controller&member=setup&ref=guide';
        context.setRoute('sdk-api');
        assert.ok(window.location.searchParams.has('api'));
        context.setRoute('tool-configure');
        assert.equal(window.location.search, '?ref=guide');
        context.setRoute('tool-monitor');
        assert.deepEqual([...snapshots.keys()], ['sensing']);
    });

    it('focuses only anchors in the active page and preserves the search for local jumps', async () => {
        const { context, get, document, window } = shell();
        const page = get('[data-page="guides"]');
        const heading = document.createElement('h1');
        const section = get('#part one');
        let scrolls = 0;
        section.scrollIntoView = () => scrolls++;
        page.append(heading, section);
        context.route = 'guides';
        window.location.href = new URL('/guides/?ref=share', window.location);
        function click(href, props = {}, target = '') {
            const link = document.createElement('a');
            link.setAttribute('href', href);
            link.target = target;
            let handled = false;
            context.interceptCanonicalLinks({
                button: 0, target: { closest: () => link }, preventDefault() { handled = true; }, ...props,
            });
            return handled;
        }
        assert.equal(click('#part%20one', { ctrlKey: true }), false);
        assert.equal(click('#part%20one', { button: 1 }), false);
        assert.equal(click('#part%20one', {}, '_blank'), false);
        for (const href of ['#absent', '#bad%zz', '/#missing-page', 'https://other.invalid/']) {
            assert.equal(click(href), false);
        }
        assert.equal(click('#part%20one'), true);
        await settled();
        assert.equal(window.location.search, '?ref=share');
        assert.equal(document.activeElement, section);
        assert.equal(section.getAttribute('tabindex'), '-1');
        assert.equal(scrolls, 1);
        window.location.hash = '#missing';
        context.onPopState();
        await settled();
        assert.equal(document.activeElement, heading);
        heading.setAttribute('tabindex', '0');
        context.navigateToRoute('guides', { anchor: 'bad%zz', replace: true });
        await settled();
        assert.equal(heading.getAttribute('tabindex'), '0');
        assert.equal(window.location.search, '');
        window.location.hash = '#part%20one';
        context.onPopState();
        await settled();
        assert.equal(scrolls, 2);
        context.route = 'home';
        const home = get('[data-page="home"]');
        context.setScrollyScene = () => {};
        assert.equal(click('/', {}, '_self'), true);
        assert.equal(window.location.hash, '');
        assert.equal(document.activeElement, home);
        context.applyRoute = () => {};
        assert.equal(click('/#device'), true);
        assert.equal(context.route, 'tool-configure');
    });

    it('loads a tool fragment once, recovers from a failed script, and initializes only on success', async () => {
        const { context, get, window } = shell();
        const container = get('[data-page="tool-monitor"] .js-static-content');
        get('[data-page="tool-monitor"]').dataset.scriptSrc = '/monitor.js';
        const failures = [], loads = [], restored = [], hydrated = [];
        let requests = 0, initialized = 0, refreshes = 0;
        const snapshot = { version: 'demo' };
        get('#device-tool-scripts').content = { querySelectorAll: () => [{ getAttribute: () => '/common.js' }] };
        Object.assign(context, {
            deviceToolsReady: false, conn: { mode: 'demo' }, demoSysinfoSnapshot: snapshot,
            applySysinfo: value => restored.push(value), cfgRefreshDevice: () => refreshes++,
            fetch: async () => ({ ok: ++requests > 1, status: 503, text: async () => '<h1></h1>' }),
            loadScriptOnce: async src => { loads.push(src); },
        });
        window.trackEvent = (name, data) => failures.push([name, data.stage]);
        const first = context.loadStaticContent('tool-monitor');
        assert.equal(first, context.loadStaticContent('tool-monitor'));
        assert.equal(await first, false);
        assert.ok(container.innerHTML.includes(window.ESPectreRoutes.get('tool-monitor').staticPath));
        context.loadScriptOnce = async () => { throw Object.assign(new Error(), { status: 502 }); };
        assert.equal(await context.loadStaticContent('tool-monitor'), false);
        assert.equal(container.dataset.loaded, undefined);
        context.loadScriptOnce = async src => { loads.push(src); };
        const hooks = ['initPageTocs', 'initPagePaths', 'initSdkDownloadVersions', 'initPublishedReleaseTags',
            'initCodeTabs', 'initApiReferenceBrowsers'];
        for (const name of hooks) window[name] = node => hydrated.push([name, node]);
        await assert.rejects(context.prepareRouteContent('tool-monitor'));
        window.monitorInit = () => initialized++;
        assert.equal(await context.prepareRouteContent('tool-monitor'), true);
        assert.equal(await context.prepareRouteContent('tool-monitor'), true);
        assert.equal(requests, 2);
        assert.deepEqual(loads, ['/common.js', '/monitor.js', '/monitor.js']);
        assert.deepEqual(hydrated.map(([name]) => name).sort(), hooks.sort());
        assert.ok(hydrated.every(([, node]) => node === container));
        assert.equal(container.dataset.loaded, 'true');
        assert.deepEqual(failures, ['content', 'script', 'initialization'].map(stage => ['tool_load_error', stage]));
        assert.deepEqual(restored, [snapshot]);
        assert.equal(initialized, 1);
        assert.equal(refreshes, 1);
    });

    it('renders each tool after its page becomes active and cleans up the previous tool', async () => {
        const { context, get, document, window } = shell();
        const actions = [];
        const links = ['tools', 'guides'].map(name => {
            const link = document.createElement('a');
            link.dataset.routeLink = name;
            return link;
        });
        document.querySelectorAll = selector => selector === '[data-route-link]' ? links : [];
        const pages = ['tool-game', 'tool-monitor', 'tool-breathing', 'tool-raw-csi', 'tool-theremin', 'tool-configure', 'tool-flash'];
        for (const name of pages) get(`[data-page="${name}"]`);
        const record = name => () => actions.push(name);
        Object.assign(context, {
            requestAnimationFrame: callback => callback(), resetGameThreshold: record('reset'),
            conn: { status: 'connected' }, cfgRefreshDevice: record('settings'), flashRefresh: record('flash'),
            LIVE_EXPERIENCE_ROUTES: new Set(['tool-game', 'tool-theremin', 'tool-raw-csi']),
            pendingLiveDestination: 'tool-theremin',
        });
        Object.assign(window, {
            gameLoadBackdrop: record('image'), gameResizeCanvas: record('resize'),
            gameSetFlight: enabled => actions.push(enabled), gameSensingActive: () => true,
            gameStartPreview: record('preview'), gameExitFullscreen: record('fullscreen exit'),
            reportGameAbandon: reason => actions.push(reason), monitorResizeChart: record('chart'),
            breathingResize: record('breathing'), breathingStop: record('stop breathing'),
            cancelRawTrafficDiscovery: record('stop discovery'), rawCsiUseConnection: record('raw'),
            rawCsiStop: reason => actions.push(reason), getRouteTitle: name => name,
        });
        const canonical = get('link[rel="canonical"]');
        canonical.href = routeManifest.siteOrigin;
        const title = get('meta[property="og:title"]');
        const url = get('meta[property="og:url"]');
        const social = get('meta[property="og:description"]');
        const twitterTitle = get('meta[name="twitter:title"]');
        const twitterDescription = get('meta[name="twitter:description"]');
        const description = get('meta[name="description"]');
        for (const name of pages) {
            context.navigateToRoute(name);
            await settled();
            assert.equal(document.activeElement, get(`[data-page="${name}"]`));
            assert.equal(links[0].getAttribute('aria-current'), 'page');
            assert.equal(links[1].hasAttribute('aria-current'), false);
            assert.equal(canonical.href, window.location.href);
            assert.equal(url.content, canonical.href);
            assert.equal(title.content, name);
            assert.equal(description.content, window.ESPectreRoutes.get(name).description || '');
            assert.equal(social.content, description.content);
            assert.equal(twitterTitle.content, title.content);
            assert.equal(twitterDescription.content, description.content);
        }
        assert.equal(context.pendingLiveDestination, '');
        assert.deepEqual(actions, ['reset', 'image', 'resize', true, 'preview', 'fullscreen exit', 'route_change',
            'chart', 'stop discovery', 'breathing', 'stop breathing', 'raw', 'route_change', 'settings', 'flash']);
    });

    it('defers navigation while a flash is active and only refreshes a live page on analytics consent', async () => {
        const { context, document, window } = shell();
        const actions = [];
        context.route = 'tool-flash';
        context.applyRoute = () => {};
        window.flashInit = () => {};
        window.flashRouteLeave = () => false;
        context.cfgRefreshDevice = () => {};
        await context.prepareRouteContent(context.route);
        context.navigateToRoute('guides');
        assert.equal(context.route, 'tool-flash');
        assert.equal(window.location.pathname, window.ESPectreRoutes.get('tool-flash').staticPath);
        Object.assign(context, {
            conn: { mode: 'direct', readyState: 'online' }, directClient: {},
            monitor: { readyState: 'running' }, markToolReady: state => actions.push(state),
            flashRefresh: () => actions.push('flash'), cfgRefreshDevice: () => actions.push('read'),
        });
        window.trackRouteView = (route, options) => actions.push([route, options.sendPageView]);
        window.cfgRefreshDevice = context.cfgRefreshDevice;
        window.markMonitorReady = state => actions.push(state);
        document.dispatchEvent(new Event('espectre:analytics-enabled'));
        await settled();
        assert.deepEqual(actions, [['tool-flash', false], 'online', 'running', 'read', 'flash']);
        window.flashRouteLeave = () => true;
        context.navigateToRoute('guides');
        assert.equal(context.route, 'guides');
    });
});

describe('asynchronous route rendering', () => {
    it('handles a legacy settings entry, OTA retry, and cancellation of an open confirmation on exit', async () => {
        const location = new URL('/?anchor=network#tool-configure', routeManifest.siteOrigin);
        const history = { replaceState(_state, _title, url) { location.href = new URL(url, location).href; } };
        const retry = new EventTarget();
        const control = Object.assign(new EventTarget(), { dataset: {} });
        const decisions = [];
        let checks = 0;
        const context = runAppShell({
            window: { location, history, startManualOtaCheck() { checks++; } },
            document: {
                querySelector: selector => selector === '.js-ota-retry' ? retry : selector.startsWith('.js-scrolly') ? null : control,
                getElementById: () => control,
            },
            route: 'home', dropdownOpen: false, pendingLiveDestination: '', deviceToolsReady: true, directClient: null,
            cancelDirectDiscovery() {}, cancelWifiScan() {}, disconnect() {}, renderConnection() {},
            demoStartPointer() {}, demoTrackPointer() {}, demoEndPointer() {}, applyRoute() {},
            renderBrowserSupport() {}, renderDirectBrowserGuidance() {},
            configClearResolve() {}, closeConfigClearDialog: confirmed => decisions.push(confirmed),
        });
        await context.init();
        assert.equal(context.route, 'tool-configure');
        assert.equal(location.pathname, context.window.ESPectreRoutes.get(context.route).staticPath);
        assert.equal(location.hash, '#network');
        assert.equal(location.search, '');
        retry.dispatchEvent(new Event('click'));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(checks, 1);
        context.setRoute('home');
        assert.deepEqual(decisions, [false]);
    });

    it('reserves the measured banner height only while consent choices are collapsed and visible', () => {
        let resize, observed, offset;
        class ResizeObserver {
            constructor(callback) { resize = callback; }
            observe(element) { observed = element; }
        }
        const preferences = { hidden: true };
        const banner = { hidden: false, offsetHeight: 140, querySelector: () => preferences };
        const intro = { style: { setProperty(key, value) { if (key === '--consent-offset') offset = value; } } };
        const context = runAppShell({
            window: { ResizeObserver }, ResizeObserver, getComputedStyle: () => ({ bottom: '12px' }),
            document: { querySelector: selector => ({ '.js-consent-banner': banner, '.scrolly-hero-content': intro })[selector] },
        });
        context.scrollyInit();
        assert.equal(observed, banner);
        resize();
        assert.equal(offset, '152px');
        preferences.hidden = false;
        resize();
        assert.equal(offset, '0px');
        preferences.hidden = true;
        banner.offsetHeight = 210;
        resize();
        assert.equal(offset, '222px');
        banner.hidden = true;
        resize();
        assert.equal(offset, '0px');
    });

    function harness({ booting = false, deferPreparation = false } = {}) {
        const pending = [];
        const preparing = [];
        const pages = ['home', 'guides', 'sdk'].map((name) => ({
            dataset: { page: name }, hidden: name !== 'home', inert: false,
            removeAttribute(name) { delete this[name]; },
        }));
        const rootAttributes = new Set(booting ? ['data-spa-booting'] : []);
        const views = [];
        const focused = [];
        const browserRenders = [];
        let preparations = 0;
        const context = runAppShell({
            route: 'guides',
            loadStaticContent: () => new Promise((resolve) => pending.push(resolve)),
            document: {
                querySelector: () => ({}),
                querySelectorAll: selector => selector === '.js-page' ? pages : [],
                documentElement: {
                    hasAttribute: (name) => rootAttributes.has(name),
                    removeAttribute: (name) => rootAttributes.delete(name),
                    toggleAttribute: (name, force) => {
                        if (force) rootAttributes.add(name);
                        else rootAttributes.delete(name);
                    },
                },
            },
            window: { scrollTo() {}, trackRouteView: (route) => views.push(route) },
            syncRouteMetadata() {},
            prepareRouteContent: (route) => {
                preparations++;
                if (!deferPreparation) return Promise.resolve(true);
                return new Promise((resolve) => preparing.push(resolve));
            },
            renderBrowserSupport: () => browserRenders.push(context.route),
            renderDirectBrowserGuidance() {},
            renderConnection() {}, consumeDirectHandoff() {},
            focusRouteContent: (route) => focused.push(route), focusRouteAnchor: () => false,
        });
        return {
            context, render: context.applyRoute, pending, preparing, pages, rootAttributes, views, focused, browserRenders,
            preparations: () => preparations,
        };
    }

    it('keeps the current page visible until the destination is populated', async () => {
        const h = harness();
        const rendering = h.render();
        assert.deepEqual(h.pages.map((page) => page.hidden), [false, true, true]);
        assert.deepEqual(h.pages.map((page) => page.inert), [true, false, false]);
        assert.ok(h.rootAttributes.has('data-route-pending'));
        assert.deepEqual(h.views, []);
        h.pending.shift()(true);
        await rendering;
        assert.deepEqual(h.pages.map((page) => page.hidden), [true, false, true]);
        assert.deepEqual(h.pages.map((page) => page.inert), [false, false, false]);
        assert.equal(h.rootAttributes.has('data-route-pending'), false);
        assert.equal(h.pages[1].id, 'main-content');
        assert.deepEqual(h.views, ['guides']);
        assert.deepEqual(h.focused, ['guides']);
    });

    it('reactivates the Home heading before focus when returning without a scroll event', async () => {
        const h = harness();
        const intro = {
            dataset: { scene: '0' },
            classList: { contains: name => name === 'js-scrolly-caption', toggle() {} },
            toggleAttribute(name, value) { this[name] = value; },
            setAttribute() {},
        };
        const { querySelectorAll } = h.context.document;
        h.context.document.querySelectorAll = selector => selector.includes('.js-scrolly-caption') ? [intro] : querySelectorAll(selector);
        h.context.document.querySelector = () => ({ classList: { toggle() {} } });
        h.context.window.matchMedia = () => ({ matches: false });
        h.context.startHeroFrameSequence = h.context.stopHeroFrameSequence = () => {};
        h.context.setScrollyScene(1);
        assert.equal(intro.inert, true);
        const leaving = h.render();
        h.pending.shift()(true);
        await leaving;
        h.context.route = 'home';
        let headingFocused = false;
        h.context.focusRouteContent = () => { headingFocused = !intro.inert; };
        const returning = h.render();
        h.pending.shift()(true);
        await returning;
        assert.equal(headingFocused, true);
    });

    it('ignores stale completions even when navigation returns to the same destination', async () => {
        const h = harness();
        const first = h.render();
        h.context.route = 'sdk';
        const second = h.render();
        h.context.route = 'guides';
        const latest = h.render();
        h.pending[0](true);
        h.pending[1](true);
        await Promise.all([first, second]);
        assert.deepEqual(h.pages.map((page) => page.hidden), [false, true, true]);
        assert.deepEqual(h.views, []);
        h.pending[2](true);
        await latest;
        assert.deepEqual(h.views, ['guides']);
        assert.deepEqual(h.focused, ['guides']);
    });

    it('reveals a failed destination without retrying or initializing its tool', async () => {
        const h = harness();
        const rendering = h.render();
        h.pending.shift()(false);
        await rendering;
        assert.equal(h.pages[1].hidden, false);
        assert.equal(h.preparations(), 0);
        assert.deepEqual(h.focused, ['guides']);
    });

    it('keeps the boot loading state until the destination is populated', async () => {
        const h = harness({ booting: true });
        const rendering = h.render({ focus: false });
        assert.equal(h.rootAttributes.has('data-spa-booting'), true);
        assert.equal(h.pages[1].hidden, true);
        assert.equal(h.rootAttributes.has('data-route-pending'), false);
        assert.deepEqual(h.views, []);
        h.pending.shift()(true);
        await rendering;
        assert.deepEqual(h.pages.map((page) => page.hidden), [true, false, true]);
        assert.equal(h.rootAttributes.has('data-spa-booting'), false);
        assert.equal(h.preparations(), 1);
        assert.deepEqual(h.browserRenders, ['guides']);
        assert.deepEqual(h.focused, []);
        assert.deepEqual(h.views, ['guides']);
    });

    it('retains the boot loading state until the latest destination succeeds or fails', async () => {
        const h = harness({ booting: true });
        const first = h.render({ focus: false });
        h.context.route = 'sdk';
        const latest = h.render();
        h.pending.shift()(true);
        await first;
        assert.equal(h.rootAttributes.has('data-spa-booting'), true);
        assert.equal(h.pages[1].hidden, true);
        assert.deepEqual(h.views, []);
        h.pending.shift()(false);
        await latest;
        assert.equal(h.rootAttributes.has('data-spa-booting'), false);
        assert.equal(h.pages[2].hidden, false);
        assert.equal(h.preparations(), 0);
        assert.deepEqual(h.focused, ['sdk']);
        assert.deepEqual(h.views, ['sdk']);
    });

    it('ignores a preparation that finishes after navigation returns to its destination', async () => {
        const h = harness({ deferPreparation: true });
        const first = h.render();
        h.pending.shift()(true);
        await first;
        h.context.route = 'sdk';
        const second = h.render();
        h.context.route = 'guides';
        const latest = h.render();
        h.preparing.shift()(true);
        await Promise.resolve();
        assert.deepEqual(h.browserRenders, []);
        assert.deepEqual(h.focused, []);
        h.pending.shift()(true);
        h.pending.shift()(true);
        await Promise.all([second, latest]);
        h.preparing.shift()(true);
        await Promise.resolve();
        assert.deepEqual(h.browserRenders, ['guides']);
        assert.deepEqual(h.focused, ['guides']);
        assert.deepEqual(h.views, ['guides', 'guides']);
    });
});

describe('consented campaign navigation', () => {
    it('preserves only the measurement owner\'s allowed click identifiers on SPA routes', () => {
        const context = runAppShell({
            location: { href: 'https://espectre.dev/sdk/?secret=private&gclid=Click-123' },
            window: { espectreCampaignSearch: () => 'gclid=Click-123' }
        });
        const route = context.routeHistoryUrl;
        assert.equal(route('licensing'), '/licensing/?gclid=Click-123');
        assert.equal(route('licensing', { anchor: 'quote' }), '/licensing/?gclid=Click-123#quote');
        context.window.espectreCampaignSearch = () => '';
        assert.equal(route('licensing'), '/licensing/');
        delete context.window.espectreCampaignSearch;
        assert.equal(route('licensing'), '/licensing/');
    });
});
