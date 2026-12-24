/*
 * ESPectre - Website app shell
 *
 * Part of the website application shell.
 *
 * Author: Francesco Pace <francesco.pace@gmail.com>
 * SPDX-License-Identifier: GPL-3.0-only
 * Commercial licensing available under separate agreement; see LICENSING.md.
 */

'use strict';


    let routeRegistry = null;
    const sitePolicy = window.ESPectreSite;
    if (!sitePolicy) throw new Error('ESPectre site policy is unavailable');
    const browserSupport = window.ESPectreBrowserSupport && window.ESPectreBrowserSupport.current;
    if (!browserSupport) throw new Error('ESPectre browser capability policy is unavailable');
    const DirectProtocolClient = window.ESPectreDirectClient;
    if (!DirectProtocolClient) throw new Error('ESPectre Direct HTTP client is unavailable');

    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => Array.from(document.querySelectorAll(sel));

    // analytics.js is optional: the app must work with it blocked or absent.
    const track = (name, params) => window.trackEvent ? window.trackEvent(name, params) : false;
    // Improv rejects with bare protocol strings instead of Error objects.
    const IMPROV_ERROR_TYPES = Object.freeze({
        INVALID_RPC_PACKET: 'improv_invalid_rpc_packet',
        UNKNOWN_RPC_COMMAND: 'improv_unknown_rpc_command',
        UNABLE_TO_CONNECT: 'improv_unable_to_connect',
        BAD_HOSTNAME: 'improv_bad_hostname',
        TIMEOUT: 'improv_timeout',
        UNKNOWN_ERROR: 'improv_unknown_error'
    });
    const errorType = (error) => {
        if (Number.isInteger(error?.status) && error.status >= 100 && error.status <= 599) {
            return `http_${error.status}`;
        }
        if (typeof error === 'string') {
            const name = error.replace(/ \(\d+\)$/, '');
            return Object.hasOwn(IMPROV_ERROR_TYPES, name) ? IMPROV_ERROR_TYPES[name] : 'Error';
        }
        // DOMException.code is a legacy number. Only its name identifies the cause.
        const code = typeof error?.code === 'string' ? error.code : '';
        return code || error?.name || 'Error';
    };
    const toolNameForRoute = (routeName) => routeRegistry.groupOf(routeName) === 'tools'
        ? (routeRegistry.get(routeName)?.analyticsName || routeName)
        : 'monitor';
    const activeToolName = () => toolNameForRoute(route);
    const MQTT_PRESETS = Object.freeze({
        home_assistant: Object.freeze({
            configure: Object.freeze({
                scheme: 'mqtt', host: 'homeassistant.local', port: '1883',
                hostPlaceholder: 'homeassistant.local', locked: Object.freeze(['scheme'])
            })
        }),
        lan_broker: Object.freeze({
            configure: Object.freeze({
                scheme: 'mqtt', host: '', port: '1883',
                hostPlaceholder: 'broker.local or 192.168.1.20', locked: Object.freeze(['scheme'])
            })
        }),
        emqx_cloud: Object.freeze({
            configure: Object.freeze({
                scheme: 'mqtts', host: 'deployment-id.ala.region.emqxsl.com', port: '8883',
                hostPlaceholder: 'deployment-id.ala.region.emqxsl.com',
                locked: Object.freeze(['scheme', 'port'])
            })
        }),
        hivemq_cloud: Object.freeze({
            configure: Object.freeze({
                scheme: 'mqtts', host: 'cluster-id.s1.region.hivemq.cloud', port: '8883',
                hostPlaceholder: 'cluster-id.s1.region.hivemq.cloud',
                locked: Object.freeze(['scheme', 'port'])
            })
        }),
        flespi: Object.freeze({
            configure: Object.freeze({
                scheme: 'mqtts', host: 'mqtt.flespi.io', port: '8883', hostPlaceholder: 'mqtt.flespi.io',
                locked: Object.freeze(['scheme', 'host', 'port'])
            })
        }),
        cloud_broker: Object.freeze({
            configure: Object.freeze({
                scheme: 'mqtts', host: 'cluster.example.com', port: '', hostPlaceholder: 'cluster.example.com'
            })
        })
    });
    const MQTT_FORM_DEFAULTS = {
        topicPrefix: 'espectre/v1/devices'
    };

    const dependencyPromises = new Map();

    function loadScriptOnce(src, { module = false } = {}) {
        if (dependencyPromises.has(src)) return dependencyPromises.get(src);
        const promise = new Promise((resolve, reject) => {
            const existing = document.querySelector(`script[src="${src}"]`);
            if (existing && existing.dataset.loaded === 'true') {
                resolve();
                return;
            }
            const script = existing || document.createElement('script');
            if (module) script.type = 'module';
            script.src = src;
            script.addEventListener('load', () => {
                script.dataset.loaded = 'true';
                resolve();
            }, { once: true });
            script.addEventListener('error', () => {
                script.remove();
                reject(new Error(`Unable to load ${src}`));
            }, { once: true });
            if (!existing) document.head.appendChild(script);
        });
        dependencyPromises.set(src, promise);
        promise.catch(() => dependencyPromises.delete(src));
        return promise;
    }

    /* ============================================================= routing */

    function focusRouteContent(routeName = route) {
        const page = $(`[data-page="${routeName}"]`);
        if (!page) return;
        const target = page.querySelector('h1') || page;
        if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
        target.focus({ preventScroll: true });
    }

    function focusRouteAnchor(routeName, encodedTargetId) {
        let targetId;
        try {
            targetId = decodeURIComponent(encodedTargetId);
        } catch (error) {
            return false;
        }
        const page = $(`[data-page="${routeName}"]`);
        const target = page && document.getElementById(targetId);
        if (!target || !page.contains(target)) return false;
        target.scrollIntoView();
        if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
        target.focus({ preventScroll: true });
        return true;
    }

    let pendingRouteAnchor = '';

    function consumeRouteAnchorHandoff() {
        const url = new URL(location.href);
        const anchor = url.searchParams.get('anchor') || '';
        if (!anchor) return;
        pendingRouteAnchor = anchor;
        url.searchParams.delete('anchor');
        history.replaceState(null, '', url.pathname + url.search + url.hash);
    }

    function normalizedRouteName(candidate) {
        return routeRegistry.resolveRouteName(candidate) || 'home';
    }

    function routeFromLocation() {
        const hashRoute = (location.hash || '').slice(1);
        if (routeRegistry.resolveRouteName(hashRoute)) {
            return normalizedRouteName(hashRoute);
        }
        return routeRegistry.routeForPath(location.pathname) || 'home';
    }

    function routeHistoryUrl(routeName, { anchor = '', preserveSearch = false } = {}) {
        const definition = routeRegistry.get(routeName);
        const url = new URL(location.href);
        url.pathname = definition?.staticPath || '/';
        if (!preserveSearch) url.search = window.espectreCampaignSearch?.() || '';
        url.hash = anchor ? `#${anchor}` : '';
        return url.pathname + url.search + url.hash;
    }

    function syncRouteMetadata(routeName) {
        const definition = routeRegistry.get(routeName);
        const title = window.getRouteTitle
            ? window.getRouteTitle(routeName)
            : 'ESPectre — Wi-Fi motion sensing';
        const description = definition?.description || '';
        const canonicalLink = document.querySelector('link[rel="canonical"]');
        const canonicalOrigin = canonicalLink
            ? new URL(canonicalLink.href).origin
            : routeRegistry.siteOrigin;
        const canonical = new URL(definition?.staticPath || '/', canonicalOrigin).href;
        document.title = title;
        if (canonicalLink) canonicalLink.href = canonical;
        const ogUrl = document.querySelector('meta[property="og:url"]');
        const ogTitle = document.querySelector('meta[property="og:title"]');
        const ogDescription = document.querySelector('meta[property="og:description"]');
        const twitterTitle = document.querySelector('meta[name="twitter:title"]');
        const twitterDescription = document.querySelector('meta[name="twitter:description"]');
        const metaDescription = document.querySelector('meta[name="description"]');
        if (ogUrl) ogUrl.content = canonical;
        if (ogTitle) ogTitle.content = title;
        if (ogDescription) ogDescription.content = description;
        if (twitterTitle) twitterTitle.content = title;
        if (twitterDescription) twitterDescription.content = description;
        if (metaDescription) metaDescription.content = description;
    }

    function replaceLegacyRouteLocation(routeName, anchor = '') {
        const hashRoute = (location.hash || '').slice(1);
        if (!routeRegistry.resolveRouteName(hashRoute)) return;
        history.replaceState(
            { espectreRoute: routeName },
            '',
            routeHistoryUrl(routeName, { anchor, preserveSearch: true })
        );
    }

    function navigateToRoute(next, { anchor = '', focus = true, replace = false, preserveSearch = false } = {}) {
        const target = normalizedRouteName(next);
        const sameRoute = target === route;
        pendingRouteAnchor = anchor;
        history[replace ? 'replaceState' : 'pushState'](
            { espectreRoute: target },
            '',
            routeHistoryUrl(target, { anchor, preserveSearch })
        );
        if (!sameRoute) {
            setRoute(target, { focus });
            return;
        }
        // pushState does not fire popstate. Supersede any symbol request before focusing the section.
        if (target === 'sdk-api') window.syncApiReference?.();
        if (!anchor) return;
        pendingRouteAnchor = '';
        void loadStaticContent(target).then((ready) => {
            if (ready && !focusRouteAnchor(target, anchor)) focusRouteContent(target);
        });
    }

    window.navigateToRoute = navigateToRoute;

    function onPopState() {
        const target = routeFromLocation();
        // A legacy bookmark can change just the hash of an already running app.
        replaceLegacyRouteLocation(target);
        const anchor = (location.hash || '').slice(1);
        if (target === route) {
            if (target === 'sdk-api') window.syncApiReference?.();
            if (anchor) {
                void loadStaticContent(target).then((ready) => {
                    if (ready && !focusRouteAnchor(target, anchor)) focusRouteContent(target);
                });
            }
            return;
        }
        pendingRouteAnchor = anchor;
        setRoute(target);
    }

    let routeRenderSequence = 0;

    function visibleRoutePage() {
        if (document.documentElement.hasAttribute('data-spa-booting')) return null;
        return $$('.js-page').find((page) => !page.hidden) || null;
    }

    function setRoutePending(previousPage) {
        $$('.js-page').forEach((page) => { page.inert = page === previousPage; });
        document.documentElement.toggleAttribute('data-route-pending', Boolean(previousPage));
    }

    function scrollToRouteStart() {
        window.scrollTo(0, 0);
        // A return at scrollY 0 fires no scroll event. Activate the heading before focusing it.
        if (route === 'home') setScrollyScene(0);
    }

    async function applyRoute({ focus = true } = {}) {
        const renderSequence = ++routeRenderSequence;
        const routeAtStart = route;
        const anchorAtStart = pendingRouteAnchor;
        pendingRouteAnchor = '';
        // Keep the current page visible until the destination has its final layout.
        // A short loading placeholder would move the footer again after the fetch.
        // At boot a fixed loading status keeps the footer and placeholder out of view.
        const previousPage = visibleRoutePage();
        // The previous page has already been left, so it stays visible but inert.
        setRoutePending(previousPage);
        const contentReady = await loadStaticContent(routeAtStart);
        if (renderSequence !== routeRenderSequence || route !== routeAtStart) return;
        if (routeAtStart === 'sdk-api') window.syncApiReference?.();
        setRoutePending(null);
        $$('.js-page').forEach((page) => {
            const current = page.dataset.page === route;
            page.hidden = !current;
            if (current) page.id = 'main-content';
            else page.removeAttribute('id');
        });
        document.documentElement.removeAttribute('data-spa-booting');
        $$('[data-route-link]').forEach((link) => {
            const target = link.dataset.routeLink;
            const active = target === route
                || routeRegistry.groupOf(route) === target;
            link.classList.toggle('active', active);
            if (active) link.setAttribute('aria-current', 'page');
            else link.removeAttribute('aria-current');
        });
        syncRouteMetadata(route);
        scrollToRouteStart();
        const contentPromise = !contentReady ? Promise.resolve(false)
            : $(`[data-page="${routeAtStart}"] .js-static-content`)
                ? prepareRouteContent(routeAtStart)
                : Promise.resolve(true);
        contentPromise.then((ready) => {
            if (renderSequence !== routeRenderSequence || route !== routeAtStart) return;
            if (!ready) {
                if (focus) focusRouteContent(routeAtStart);
                return;
            }
            renderBrowserSupport();
            renderDirectBrowserGuidance();
            renderConnection();
            consumeDirectHandoff();
            if ((routeAtStart === 'tool-configure' || (routeAtStart === 'tool-breathing' && window.breathingSupportsBand?.()))
                    && conn.status === 'connected') {
                void cfgRefreshDevice();
            }
            if (routeAtStart === 'tool-monitor') window.monitorResizeChart();
            if (routeAtStart === 'tool-breathing') window.breathingResize();
            if (routeAtStart === 'tool-raw-csi') window.rawCsiUseConnection();
            if (routeAtStart === 'tool-game') {
                void window.gameLoadFactoryImage();
                requestAnimationFrame(() => {
                    window.gameResizeCanvas();
                    window.gameSetFlight(window.gameSensingActive());
                    window.gameStartPreview();
                });
            }
            if (routeAtStart === 'tool-flash') {
                flashRefresh();
            }
            if (focus || anchorAtStart) {
                if (!anchorAtStart || !focusRouteAnchor(routeAtStart, anchorAtStart)) {
                    focusRouteContent(routeAtStart);
                }
            }
        });
        // The router owns navigation, so it reports it.
        if (window.trackRouteView) window.trackRouteView(route);
    }

    function clearApiReferenceLocation(previousRoute, nextRoute) {
        if (previousRoute !== 'sdk-api' || nextRoute === 'sdk-api') return;
        const url = new URL(location.href);
        if (!url.searchParams.has('api') && !url.searchParams.has('member')) return;
        url.searchParams.delete('api');
        url.searchParams.delete('member');
        history.replaceState(history.state, '', url.pathname + url.search + url.hash);
    }

    function invalidateToolSnapshots(previousRoute) {
        const session = directClient && directResourceSessions.get(directClient);
        if (!session) return;
        const events = directClient.capabilities?.events;
        const live = resource => Array.isArray(events) && events.includes(resource);
        // Both pages read Wi-Fi. A late GET from the old page must not seed the next one.
        if (!live('wifi')) {
            session.snapshots.delete('wifi');
            session.pending.delete('wifi');
        }
        if (previousRoute === 'tool-configure') {
            for (const resource of session.snapshots.keys()) {
                if (!live(resource)) session.snapshots.delete(resource);
            }
        }
    }

    /**
     * Single entry point for navigation. `force` applies the current route on
     * startup; without it a repeated route is ignored so one navigation never
     * reports two page views.
     */
    function setRoute(next, { force = false, focus = true } = {}) {
        const target = normalizedRouteName(next);
        if (!force && target === route) return;
        if (route === 'tool-flash' && target !== route && initializedToolRoutes.has(route)
                && typeof window.flashRouteLeave === 'function' && !window.flashRouteLeave()) {
            history.replaceState(
                { espectreRoute: route }, '', routeHistoryUrl(route)
            );
            return;
        }
        cancelDirectDiscovery({ clear: true });
        const previousRoute = route;
        if (previousRoute === 'tool-monitor' && target !== previousRoute) window.cancelRawTrafficDiscovery?.();
        if (target !== previousRoute && (previousRoute === 'tool-breathing' || previousRoute === 'tool-configure')) {
            if (previousRoute === 'tool-breathing') window.breathingStop?.();
            if (previousRoute === 'tool-configure' && deviceToolsReady) {
                if (configClearResolve) closeConfigClearDialog(false);
                cancelWifiScan();
            }
            if (deviceToolsReady) invalidateToolSnapshots(previousRoute);
        }
        clearApiReferenceLocation(previousRoute, target);
        if (previousRoute === 'tool-raw-csi' && target !== 'tool-raw-csi'
                && typeof window.rawCsiStop === 'function') {
            void window.rawCsiStop('route_change');
        }
        if (pendingLiveDestination) {
            if (LIVE_EXPERIENCE_ROUTES.has(target)) pendingLiveDestination = target;
            else if (target !== 'tool-monitor' && target !== 'tool-configure') pendingLiveDestination = '';
        }
        if (previousRoute === 'tool-game' && target !== 'tool-game'
                && typeof window.gameExitFullscreen === 'function') {
            window.gameExitFullscreen();
            window.reportGameAbandon('route_change');
        }
        if (target === 'tool-game' && previousRoute !== 'tool-game') resetGameThreshold();
        if (target !== 'tool-theremin' && typeof window.thereminStop === 'function') {
            window.thereminStop();
        }
        route = target;
        dropdownOpen = false;
        applyRoute({ focus });
        renderConnection();
    }

    /* ======================================================= static content */

    /*
     * Tools, guides, docs, media, and the roadmap live in shared HTML
     * fragments, which also build their canonical static pages. The SPA
     * fetches each fragment on first visit so content is not duplicated and
     * the device connection survives.
    */
    const staticContentCache = new Map();
    const staticContentLoads = new Map();
    const initializedToolRoutes = new Set();
    const toolInitializers = Object.freeze({
        'tool-flash': 'flashInit',
        'tool-configure': 'configureInit',
        'tool-monitor': 'monitorInit',
        'tool-breathing': 'breathingInit',
        'tool-raw-csi': 'rawCsiInit',
        'tool-theremin': 'thereminInit',
        'tool-game': 'gameInit'
    });

    function toolScriptUrl(routeName) {
        return $(`[data-page="${routeName}"]`)?.dataset.scriptSrc || '';
    }

    async function loadToolScript(routeName) {
        if (!Object.hasOwn(toolInitializers, routeName)) return;
        // All device tools share settings, telemetry, and the active session.
        const scripts = deviceToolsReady ? [] : Array.from(
            $('#device-tool-scripts').content.querySelectorAll('script[src]'),
            script => script.getAttribute('src')
        );
        const src = toolScriptUrl(routeName);
        if (src) scripts.push(src);
        try {
            await Promise.all(scripts.map(url => loadScriptOnce(url)));
            deviceToolsReady = true;
        } catch (error) {
            track('tool_load_error', {
                tool_name: toolNameForRoute(routeName), stage: 'script', error_type: errorType(error)
            });
            throw error;
        }
    }

    async function ensureActiveToolScripts() {
        await loadToolScript(route);
    }

    async function fetchFragment(url) {
        if (!staticContentCache.has(url)) {
            const response = await fetch(url, { cache: 'no-cache' });
            if (!response.ok) throw new Error('HTTP ' + response.status);
            staticContentCache.set(url, await response.text());
        }
        return staticContentCache.get(url);
    }

    function loadStaticContent(route) {
        const container = $(`[data-page="${route}"] .js-static-content`);
        if (!container || container.dataset.loaded === 'true') return Promise.resolve(true);
        if (staticContentLoads.has(route)) return staticContentLoads.get(route);
        const definition = routeRegistry.get(route);
        const contentPath = routeRegistry.contentPath(route);
        if (!contentPath || !definition?.staticPath) return Promise.resolve(false);
        const contentUrl = `/${contentPath}`;
        const load = (async () => {
            let scriptFailed = false;
            try {
                const [html] = await Promise.all([
                    fetchFragment(contentUrl),
                    loadToolScript(route).catch(error => {
                        scriptFailed = true;
                        throw error;
                    })
                ]);
                container.innerHTML = html;
                if (route === 'licensing') window.initLicensing?.(container);
                if (window.initPageTocs) window.initPageTocs(container);
                if (window.initPagePaths) window.initPagePaths(container);
                if (window.initSdkDownloadVersions) window.initSdkDownloadVersions(container);
                if (window.initPublishedReleaseTags) window.initPublishedReleaseTags(container);
                if (window.initCodeTabs) window.initCodeTabs(container);
                if (window.initApiReferenceBrowsers) window.initApiReferenceBrowsers(container);
                container.dataset.loaded = 'true';
                return true;
            } catch (error) {
                console.warn('Page loading failed:', error);
                if (!scriptFailed && routeRegistry.groupOf(route) === 'tools') {
                    track('tool_load_error', {
                        tool_name: toolNameForRoute(route), stage: 'content', error_type: errorType(error)
                    });
                }
                container.innerHTML = '<p class="guide-loading">This page could not be loaded. '
                    + '<a href="' + definition.staticPath + '" data-standalone>Open the standalone page</a>.</p>';
                return false;
            }
        })();
        staticContentLoads.set(route, load);
        load.finally(() => staticContentLoads.delete(route));
        return load;
    }

    async function prepareRouteContent(route) {
        const ready = await loadStaticContent(route);
        const initializerName = toolInitializers[route];
        if (!ready || !initializerName || initializedToolRoutes.has(route)) return ready;
        try {
            const initializer = window[initializerName];
            if (typeof initializer !== 'function') {
                throw new Error(`Tool initializer ${initializerName} is unavailable`);
            }
            initializer();
        } catch (error) {
            track('tool_load_error', {
                tool_name: toolNameForRoute(route), stage: 'initialization', error_type: errorType(error)
            });
            throw error;
        }
        initializedToolRoutes.add(route);
        if (conn.mode === 'demo' && demoSysinfoSnapshot) {
            applySysinfo(demoSysinfoSnapshot);
        }
        // A device connected earlier applied its snapshots before this page was in the document.
        void cfgRefreshDevice();
        return true;
    }

    /*
     * Fragments and content cards link to the canonical static URLs. Inside
     * the app those clicks use the History API, so the address remains
     * shareable without reloading or dropping an active device connection.
     * Legacy root hash routes remain valid entry points. Modified clicks are
     * left to the browser, and same-page anchors stay on the active route.
     */
    function interceptCanonicalLinks(event) {
        if (event.defaultPrevented || event.button !== 0) return;
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        const link = event.target.closest('a[href]');
        if (!link || link.hasAttribute('data-standalone') || (link.target && link.target !== '_self')) return;
        const href = link.getAttribute('href');
        if (href === '/') {
            event.preventDefault();
            if (route === 'home') {
                if (location.hash) history.pushState({ espectreRoute: route }, '', routeHistoryUrl(route));
                scrollToRouteStart();
                focusRouteContent();
            } else {
                navigateToRoute('home');
            }
            return;
        }
        const staticTarget = routeRegistry.staticTargetForHref(href, location.href);
        if (staticTarget) {
            event.preventDefault();
            navigateToRoute(staticTarget.route, { anchor: staticTarget.anchor });
        } else if (href.startsWith('/#')) {
            const legacyRoute = href.slice(2).split('?')[0];
            if (!routeRegistry.resolveRouteName(legacyRoute)) return;
            event.preventDefault();
            navigateToRoute(legacyRoute);
        } else if (href.startsWith('#') && href.length > 1) {
            const page = $(`[data-page="${route}"]`);
            const targetId = href.slice(1);
            let decodedTargetId;
            try {
                decodedTargetId = decodeURIComponent(targetId);
            } catch (error) {
                return;
            }
            const target = page && document.getElementById(decodedTargetId);
            if (!target || !page.contains(target)) return;
            event.preventDefault();
            navigateToRoute(route, { anchor: targetId, preserveSearch: true });
        }
    }

    /* =============================================================== toast */

    let toastTimer = null;

    function toast(message) {
        const el = $('.js-toast');
        el.textContent = message;
        el.hidden = false;
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
    }

    function clearDirectConnectionCallout() {
        clearTimeout(connectionCalloutTimer);
        connectionCalloutTimer = null;
        directCalloutVisible = false;
    }

    function showDirectConnectionCallout() {
        clearDirectConnectionCallout();
        directCalloutVisible = true;
        connectionCalloutTimer = setTimeout(() => {
            connectionCalloutTimer = null;
            directCalloutVisible = false;
            syncConnectionCallout();
        }, DIRECT_CALLOUT_DURATION_MS);
    }

    function syncConnectionCallout() {
        const el = $('.js-connection-callout');
        if (!el) return;
        const demo = conn.mode === 'demo' && conn.status === 'connected';
        const direct = conn.mode === 'direct' && conn.status === 'connected' && directCalloutVisible;
        const title = $('.js-connection-callout-title');
        const message = $('.js-connection-callout-message');
        const details = $('.js-calibration-show');
        const calibrating = !!details && !!currentCalibration();
        if (details) details.hidden = !calibrating;
        if (title) title.textContent = calibrating ? 'Calibrating' : demo ? 'Demo mode' : 'Device connected';
        if (message) {
            message.textContent = calibrating ? 'Please stay still.' : !demo ? 'ESPectre is ready to use.'
                : route === 'tool-breathing' ? 'The waveform and rates are simulated.'
                : route === 'tool-monitor' ? 'Move the pointer or drag on the chart to simulate motion.'
                : route === 'tool-theremin' ? 'Select Simulate motion, move the pointer, or drag on the display.'
                    : 'Move the pointer to simulate motion.';
        }
        el.hidden = (!demo && !direct && !calibrating) || dropdownOpen;
    }

    /* ====================================================== scroll narrative */

    let activeScrollyScene = -1;
    let scrollyFrame = null;
    let scrollyKeyTargetScene = null;
    let scrollyKeyTargetTimer = null;
    let heroFrameTimer = null;
    const HERO_FRAME_HOLD = 2000;

    function scrollySceneFromPosition(section, sceneCount) {
        const rect = section.getBoundingClientRect();
        const travel = Math.max(1, rect.height - window.innerHeight);
        const progress = Math.min(1, Math.max(0, -rect.top / travel));
        return Math.min(sceneCount - 1, Math.floor(progress * sceneCount));
    }

    function stopHeroFrameSequence() {
        clearTimeout(heroFrameTimer);
        heroFrameTimer = null;
    }

    function startHeroFrameSequence() {
        const media = $('.hero-media');
        stopHeroFrameSequence();
        media.classList.remove('is-connected');
        if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
            media.classList.add('is-connected');
            return;
        }
        heroFrameTimer = setTimeout(() => {
            media.classList.add('is-connected');
            heroFrameTimer = null;
        }, HERO_FRAME_HOLD);
    }

    function setScrollyScene(scene) {
        if (scene === activeScrollyScene) return;
        activeScrollyScene = scene;

        const scenes = $$('.js-scrolly-scene');
        const useMobileAsset = window.matchMedia('(max-width: 720px)').matches;
        [scene, scene + 1].forEach((index) => {
            const image = scenes[index] && scenes[index].querySelector('img[data-src]');
            if (!image) return;
            image.src = useMobileAsset && image.dataset.srcMobile
                ? image.dataset.srcMobile
                : image.dataset.src;
            image.removeAttribute('data-src');
            image.removeAttribute('data-src-mobile');
        });

        $$('.js-scrolly-scene, .js-scrolly-caption, .js-scrolly-marker').forEach((el) => {
            const isActive = Number(el.dataset.scene) === scene;
            el.classList.toggle('is-active', isActive);
            if (el.classList.contains('js-scrolly-caption')) {
                el.toggleAttribute('inert', !isActive);
                el.setAttribute('aria-hidden', String(!isActive));
            }
        });
        $('.scrolly-stage').classList.toggle('is-intro', scene === 0);
        if (scene === 0) startHeroFrameSequence();
        else stopHeroFrameSequence();
        if (scene > 0) $('.js-scrolly-current').textContent = String(scene).padStart(2, '0');
    }

    function renderScrolly() {
        scrollyFrame = null;
        const section = $('.js-scrolly');
        if (!section || section.offsetParent === null) return;

        const sceneCount = $$('.js-scrolly-scene').length;
        setScrollyScene(scrollySceneFromPosition(section, sceneCount));
    }

    function queueScrollyRender() {
        if (scrollyFrame !== null) return;
        scrollyFrame = requestAnimationFrame(renderScrolly);
    }

    function scrollyHandleKeydown(event) {
        if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
        if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
        const target = event.target;
        if (target instanceof Element && target.closest('a, button, input, select, textarea, [contenteditable="true"]')) return;

        const section = $('.js-scrolly');
        if (!section || section.offsetParent === null) return;
        const rect = section.getBoundingClientRect();
        if (rect.bottom <= 0 || rect.top >= window.innerHeight) return;

        const sceneCount = $$('.js-scrolly-scene').length;
        const currentScene = scrollyKeyTargetScene === null
            ? scrollySceneFromPosition(section, sceneCount)
            : scrollyKeyTargetScene;
        const direction = event.key === 'ArrowDown' ? 1 : -1;
        const nextScene = Math.min(sceneCount - 1, Math.max(0, currentScene + direction));
        if (nextScene === currentScene) return;

        event.preventDefault();
        scrollyKeyTargetScene = nextScene;
        clearTimeout(scrollyKeyTargetTimer);
        scrollyKeyTargetTimer = setTimeout(() => { scrollyKeyTargetScene = null; }, 500);

        const travel = Math.max(1, rect.height - window.innerHeight);
        const sectionTop = window.scrollY + rect.top;
        const sceneProgress = (nextScene + 0.5) / sceneCount;
        window.scrollTo({
            top: sectionTop + (travel * sceneProgress),
            behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'
        });
    }

    function scrollyInit() {
        const banner = $('.js-consent-banner');
        const intro = $('.scrolly-hero-content');
        if (banner && intro && window.ResizeObserver) {
            // Reserve the actual height of the first-visit notice, including wrapped text.
            const observer = new ResizeObserver(() => {
                const offset = banner.hidden || !banner.querySelector('.consent-preferences').hidden
                    ? 0 : banner.offsetHeight + parseFloat(getComputedStyle(banner).bottom);
                intro.style.setProperty('--consent-offset', offset + 'px');
            });
            observer.observe(banner);
        }
        window.addEventListener('scroll', queueScrollyRender, { passive: true });
        window.addEventListener('resize', queueScrollyRender);
        document.addEventListener('keydown', scrollyHandleKeydown);
        renderScrolly();
    }

    async function runToolAction(load, action) {
        try {
            await load();
            return await action();
        } catch (error) {
            console.warn('Browser tool could not be loaded:', error);
            toast('This browser tool could not be loaded. Refresh the page and try again.');
            return undefined;
        }
    }

    function runConfigureAction(action) {
        return runToolAction(() => loadToolScript('tool-configure'), action);
    }

    function runConnectionAction(action) {
        return runToolAction(ensureActiveToolScripts, action);
    }

    function sharedDialogsInit() {
        $('.js-calibration-hide')?.addEventListener('click', () => hideCalibrationDialog(true));
        $('.js-calibration-show')?.addEventListener('click', () => hideCalibrationDialog(false));
        $('#calibration-dialog')?.addEventListener('cancel', () => hideCalibrationDialog(true));
        $$('.js-config-clear-cancel').forEach((button) => {
            button.addEventListener('click', () => {
                void runConfigureAction(() => window.closeConfigClearDialog(false));
            });
        });
        $('.js-config-clear-confirm').addEventListener('click', () => {
            void runConfigureAction(() => window.closeConfigClearDialog(true));
        });
        $('.js-config-clear-modal').addEventListener('click', (event) => {
            if (event.target === event.currentTarget) {
                void runConfigureAction(() => window.closeConfigClearDialog(false));
            }
        });
        $('.js-ota-start').addEventListener('click', () => {
            void runConfigureAction(() => window.cfgOtaStart());
        });
        $('.js-ota-retry').addEventListener('click', () => {
            void runConfigureAction(() => window.startManualOtaCheck());
        });
        document.getElementById('ota-channel').addEventListener('change', () => {
            void runConfigureAction(() => {
                if (conn.mode === null) return;
                otaChannelChanged = true;
                window.startManualOtaCheck();
            });
        });
        $$('.js-ota-close').forEach((button) => {
            button.addEventListener('click', () => {
                void runConfigureAction(() => window.otaClose());
            });
        });
        $('.js-ota-modal').addEventListener('click', (event) => {
            if (event.target === event.currentTarget) {
                void runConfigureAction(() => window.otaClose());
            }
        });
        document.addEventListener('keydown', (event) => {
            if (event.key !== 'Escape') return;
            if (!$('.js-config-clear-modal').hidden) {
                void runConfigureAction(() => window.closeConfigClearDialog(false));
            } else if (!$('.js-ota-modal').hidden) {
                void runConfigureAction(() => window.otaClose());
            }
        });
    }

    function sharedToolControlsInit() {
        document.addEventListener('click', (event) => {
            if (!(event.target instanceof Element)) return;
            const connectButton = event.target.closest('.js-connect-direct');
            if (connectButton) {
                void runConnectionAction(() => connectDirect({
                    openView: connectButton.closest('espectre-direct-connect')?.dataset.openView
                }));
                return;
            }
            const discoveryButton = event.target.closest('.js-direct-discover');
            if (discoveryButton) {
                void runConnectionAction(() => discoverLocalPeers(discoveryButton));
                return;
            }
            if (event.target.closest('.js-stop-reconnect')) {
                void runConnectionAction(() => disconnect());
                return;
            }
            const discoveredDevice = event.target.closest('.direct-discovery-device');
            if (discoveredDevice?.dataset.endpoint) {
                const input = discoveredDevice.closest('.device-connect-card')
                    ?.querySelector('.js-direct-endpoint');
                if (input) input.value = discoveredDevice.dataset.deviceId;
                void runConnectionAction(() => connectDirect({
                    endpoint: discoveredDevice.dataset.endpoint,
                    deviceId: discoveredDevice.dataset.deviceId,
                    frontend: discoveredDevice.dataset.frontend,
                    openView: discoveredDevice.closest('espectre-direct-connect')?.dataset.openView
                }));
                return;
            }
            const startButton = event.target.closest('.js-start-detection');
            if (startButton) {
                void runConnectionAction(() => startDetection(startButton.dataset.liveTransport || ''));
                return;
            }
            if (event.target.closest('.js-simulate-motion')) {
                simulateDemoMotion();
                return;
            }
            const demoButton = event.target.closest('.js-demo');
            if (demoButton) {
                void runConnectionAction(() => connectDemo(
                    demoButton.closest('espectre-connection-picker')?.dataset.openView || ''
                ));
                return;
            }
            const firmwareButton = event.target.closest('.js-firmware-update-notice');
            if (firmwareButton) {
                void runConfigureAction(() => window.otaOpen(firmwareButton));
            }
        });
    }

    /* ================================================================ init */

    async function init() {
        routeRegistry = await window.ESPectreRoutesReady;
        if (!routeRegistry) throw new Error('ESPectre route registry is unavailable');
        if (routeRegistry.redirecting) return;
        scrollyInit();

        renderBrowserSupport();
        renderDirectBrowserGuidance();
        consumeRouteAnchorHandoff();
        const initialRoute = routeFromLocation();
        replaceLegacyRouteLocation(initialRoute, pendingRouteAnchor);
        sharedDialogsInit();
        sharedToolControlsInit();
        $('.js-header-connect').addEventListener('click', () => {
            window.selectMonitorTransport?.('direct');
            if (route === 'tool-monitor') {
                document.getElementById('monitor-direct-endpoint')?.focus();
                return;
            }
            pendingLiveDestination = '';
            navigateToRoute('tool-monitor');
        });
        $('.js-disconnect').addEventListener('click', disconnect);
        $('.js-dropdown-toggle').addEventListener('click', (event) => {
            event.stopPropagation();
            dropdownOpen = !dropdownOpen;
            renderConnection();
        });
        document.addEventListener('click', (event) => {
            if (dropdownOpen && !event.target.closest('.conn')) {
                dropdownOpen = false;
                renderConnection();
            }
        });
        document.addEventListener('click', interceptCanonicalLinks);
        $('.skip-link').addEventListener('click', (event) => {
            event.preventDefault();
            focusRouteContent();
        });
        document.addEventListener('pointerdown', demoStartPointer);
        document.addEventListener('pointermove', demoTrackPointer, { passive: true });
        document.addEventListener('pointerup', demoEndPointer);
        document.addEventListener('pointercancel', demoEndPointer);
        document.addEventListener('lostpointercapture', demoEndPointer);
        window.addEventListener('popstate', onPopState);
        setRoute(initialRoute, { force: true, focus: false });
    }

    document.addEventListener('espectre:analytics-enabled', () => {
        if (window.trackRouteView) window.trackRouteView(route, { sendPageView: false });
        if (conn.readyState) markToolReady(conn.readyState);
        if (deviceToolsReady && monitor.readyState && typeof window.markMonitorReady === 'function') {
            window.markMonitorReady(monitor.readyState);
        }
        if (conn.mode === 'direct' && directClient && typeof window.cfgRefreshDevice === 'function') {
            window.cfgRefreshDevice();
        }
        if (route === 'tool-flash' && initializedToolRoutes.has(route)) {
            void prepareRouteContent(route).then((ready) => {
                if (ready && route === 'tool-flash') flashRefresh();
            });
        }
    });
    window.addEventListener('online', () => {
        if (deviceToolsReady) retryDirectReconnect();
    });
    document.addEventListener('visibilitychange', () => {
        if (!deviceToolsReady) return;
        if (!document.hidden) retryDirectReconnect();
        syncDiagnosticsPolling();
        if (document.hidden) {
            cancelWifiScan();
            cancelRawTrafficDiscovery({ keepManual: true });
        }
    });
    window.addEventListener('pagehide', (event) => {
        if (event.persisted || !deviceToolsReady) return;
        if (typeof window.flashCleanup === 'function') void window.flashCleanup();
        if (typeof window.rawCsiStop === 'function') void window.rawCsiStop('page_exit');
        if (typeof window.reportGameAbandon === 'function') {
            window.reportGameAbandon('page_exit');
        }
        if (conn.mode) teardownConnection('page_exit');
        else if (typeof window.monitorStopAll === 'function') window.monitorStopAll('page_exit');
    });
    document.addEventListener('DOMContentLoaded', () => {
        void init().catch((error) => console.error('Unable to initialize ESPectre:', error));
    });
