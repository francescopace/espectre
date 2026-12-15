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

describe('website navigation contracts', () => {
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
            [{ version: '3.1.0' }, 'v3.1.0'],
            [{ version: 'v3.1.0' }, 'v3.1.0'],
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
                    assert.ok(label.textContent.startsWith(expectedTag));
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
