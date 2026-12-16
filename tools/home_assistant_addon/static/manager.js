/* SPDX-License-Identifier: GPL-3.0-only */
"use strict";

(() => {
  const canvas = $("canvas"), board = $("map-nodes"), wires = $("connections"), body = $("inspector-body");
  const ns = "http://www.w3.org/2000/svg";
  const labels = {
    wifi_raw: "Wi-Fi Raw",
    external: "External",
    ping: "Ping",
    dns: "DNS",
    dns_tcp: "DNS over TCP",
    "icmp-multicast": "Multicast ping",
    "icmp-unicast": "Unicast ping",
    "udp-multicast": "Multicast UDP",
    "udp-unicast": "Unicast UDP"
  };
  const icons = {
    ha: "M3 11 12 3l9 8 M5 10v11h14V10 M10 21v-7h4v7",
    ap: "M3 14h18v6H3z M6 14V6 M18 14V5 M7 17h1 M11 17h1",
    device: "M2 4h20v13H2z M12 17v4 M7 21h10"
  };
  let connectionWarning = false;
  let model = null, picked = null, editing = false, loading = false, drag = null, suppress = false;
  let elements = new Map(), latest = null, sequence = 0, refreshed = 0;
  const dashboards = new Map();
  const bandDrafts = new Map();
  const reconnecting = n => n?.band_change?.status === "reconnecting";
  const busy = id => reconnecting(model?.nodes.find(n => n.id === id));
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let motionWires = [], animation = 0;
  const el = (tag, text) => {
    const e = document.createElement(tag);
    if (text != null)
      e.textContent = text;
    return e;
  };
  const svg = tag => document.createElementNS(ns, tag);
  const name = id => model?.nodes.find(n => n.id === id)?.name ?? model?.inventory.find(n => n.id === id)?.name ?? id;
  const current = () =>
      model?.nodes.find(n => n.id === picked) ?? model?.inventory.find(n => n.id === picked);
  const field = (row, key) => row?.fields?.[key]?.value;
  const sample = n => latest?.get(n.id) ?? n;
  const rawCsiHint = "Check that the destination and the ESP32 are on the same Wi-Fi band and channel.";
  function rawCsiWarning(n) {
    const r = latest ? latest.get(n.id) : n;
    if (n.kind !== "sensor" || n.unavailable || model.inventory_error ||
        n.mode !== "wifi_raw" || (field(r, "source") ?? n.mode) !== "wifi_raw" || field(r, "sensing") === "off")
      return "";
    const occupancy = field(r, "occupancy");
    const low = Number.isFinite(occupancy) ? occupancy < 10 : field(r, "accepted") === 0;
    return low ? "Sensing below 10%" : "";
  }
  const say = (text, error = false) => {
    $("map-status").textContent = text;
    $("map-status").classList.toggle("error", error);
  };
  function button(text, fn) {
    const b = el("button", text);
    b.type = "button";
    b.disabled = editing;
    b.addEventListener("click", fn);
    return b;
  }
  function select(label, values, value, fn) {
    const l = el("label", label), s = el("select");
    for (const [id, title] of values) {
      const option = new Option(title, id);
      if (!id)
        option.disabled = true;
      s.add(option);
    }
    s.value = value ?? "";
    s.disabled = editing || !fn;
    l.append(s);
    body.append(l);
    if (fn)
      s.addEventListener("change", () => fn(s.value));
  }
  function facts(items) {
    const dl = el("dl");
    for (const [label, value] of items)
      if (value != null && value !== "")
        dl.append(el("dt", label), el("dd", value));
    return dl;
  }
  function readings(n) {
    const r = sample(n), uptime = r.uptime ?? n.last_reported_uptime;
    function measurement(key, unit) {
      const value = field(r, key) ?? (key === "rssi" ? n.mqtt_rssi : null);
      return value == null ? null : Math.round(value) + " " + unit;
    }
    const section = el("div");
    section.dataset.readings = "";
    section.append(facts([
      ["Firmware", n.firmware],
      [
        r.uptime == null ? "Last reported uptime" : "Uptime",
        uptime == null ? null :
                         Math.floor(uptime / 86400) + "d " + Math.floor(uptime % 86400 / 3600) + "h " +
                Math.floor(uptime % 3600 / 60) + "m"
      ],
      [n.ip_address ? "IP address" : "Last known IP address", n.ip_address || n.last_ip], ["MAC address", n.mac], ["Chip", n.chip],
      ["Wi-Fi network", n.ssid], ["Connected band", n.band], ["Wi-Fi channel", n.channel],
      ["Access point", n.bssid],
      ["Receiver multicast group", n.kind === "sensor" ? n.group ?? "Unknown" : null],
      ["Sent", measurement("traffic", "pkt/s")], ["Received", measurement("traffic_rx", "pkt/s")],
      ["Generated", measurement("generator", "pkt/s")],
      ["Movement", movement(n.id) == null ? null : Math.round(movement(n.id) * 100) + "%"],
      ["Accepted CSI", measurement("accepted", "pkt/s")],
      ["Wi-Fi signal", measurement("rssi", "dBm")]
    ]));
    const rawWarning = rawCsiWarning(n);
    const coverage = field(r, "occupancy");
    if (rawWarning || (n.band_change?.status === "reconnected" && Number.isFinite(coverage) && coverage < 70)) {
      const hint = el("p", rawWarning ? rawWarning + ". " + rawCsiHint :
          "Wi-Fi reconnected, but sensing coverage is below 70%. Check the traffic source and path.");
      hint.className = "csi-warning";
      section.append(hint);
    }
    return section;
  }
  function touches(edge, id) {
    return [edge.from, edge.to, edge.via].includes(id);
  }
  function open(id, focus = false) {
    picked = id;
    render();
    if (focus) {
      $("close-inspector").focus({preventScroll: true});
    }
    if (id && matchMedia("(max-width:720px)").matches)
      $("inspector").scrollIntoView({block: "nearest"});
  }
  function peerList(ids) {
    body.append(el("h3", "Connected devices"));
    if (!ids.length)
      body.append(el("small", "No connected devices."));
    for (const id of [...new Set(ids)].sort((a, b) => name(a).localeCompare(name(b), "en"))) {
      const b = button(name(id), () => open(id, true));
      b.className = "peer-link";
      const arrow = el("span", "›");
      arrow.setAttribute("aria-hidden", "true");
      b.append(arrow);
      body.append(b);
    }
  }
  function appendSubtitle(parent, n) {
    if (n.subtitle) {
      const subtitle = el("small", n.subtitle);
      subtitle.className = "device-subtitle";
      parent.append(subtitle);
    }
  }
  function inventory() {
    const placed = new Set(model.nodes.map(n => n.id));
    for (const [kind, title] of [["device", "Home Assistant devices"], ["mdns", "Discovered on the network (mDNS)"],
                                 ["manual", "Manual devices"]]) {
      if (kind !== "device")
        body.append(el("hr"));
      body.append(el("h3", title));
      const devices = model.inventory.filter(n => (n.origin ?? n.kind) === kind);
      if (kind === "mdns" && !devices.length)
        body.append(el("small", model.enriching ? "Looking for devices…" : "No additional devices found."));
      for (const n of devices) {
        const line = el("div");
        line.className = "inventory-row";
        const label = el("span", n.name);
        appendSubtitle(label, n);
        line.append(label);
        const active = placed.has(n.id), b = button(active ? "Remove" : "Add", () => {
                                           if (!suppress)
                                             change({action: active ? "remove" : "add", id: n.id});
                                         });
        if (!active)
          b.dataset.place = n.id;
        line.append(b);
        body.append(line);
      }
    }
    const form = el("form"), title = el("label", "Name"), address = el("label", "Wi-Fi MAC or local IPv4");
    const a = el("input"), b = el("input");
    a.required = b.required = true;
    a.maxLength = 64;
    b.maxLength = 17;
    title.append(a);
    address.append(b);
    form.append(title, address, el("button", "Add manual device"));
    form.addEventListener("submit", e => {
      e.preventDefault();
      change({action: "manual", name: a.value, address: b.value});
    });
    body.append(form);
  }
  function pathAction(from, to, mode) {
    if (busy(from) || busy(to))
      return null;
    if (model.choices[from]?.[to])
      return {action: "path", id: from, peer: to, ...(mode ? {mode} : {})};
    if (model.choices[to]?.[from])
      return {action: "path", id: to, peer: from, ...(mode ? {mode} : {})};
    return null;
  }
  function bandWarning(n, target) {
    if (target === "Auto")
      return "";
    const peers = new Set(model.edges.filter(e => e.mode === "wifi_raw" && e.to === n.id).map(e => e.from));
    const conflicts = [];
    for (const peer of [...model.nodes, ...model.inventory]) {
      const fixedTarget = n.mode === "wifi_raw" && n.raw_target && n.raw_target === peer.mac;
      if (!fixedTarget && !peers.has(peer.id))
        continue;
      const band = peer.band || (peer.channel && (peer.channel <= 14 ? "2.4 GHz" : "5 GHz"));
      if (band && target !== band && !conflicts.includes(peer.name))
        conflicts.push(peer.name);
    }
    return conflicts.length ?
        "Wi-Fi Raw will no longer share a band with " + conflicts.join(", ") + ". The destination will stay unchanged." : "";
  }
  function bandControls(n) {
    const control = n.band_control, state = n.band_change;
    const pending = reconnecting(n);
    const draft = bandDrafts.get(n.id);
    if (control) {
      const editable = n.can_control && !model.inventory_error && !pending && control.result !== "pending";
      select("Wi-Fi Band", control.options.map(v => [v, v]), pending ? state.requested : draft ?? control.value,
          editable ? value => {
            if (value === control.value)
              bandDrafts.delete(n.id);
            else
              bandDrafts.set(n.id, value);
            inspector();
          } : null);
      if (editable && draft && draft !== control.value) {
        const warning = bandWarning(n, draft);
        if (warning) {
          const note = el("p", warning);
          note.className = "csi-warning";
          body.append(note);
        }
        body.append(el("small", "Changing bands reconnects Wi-Fi. If the selected band is unavailable, you may need to restart the sensor."));
        const actions = el("div");
        actions.className = "band-actions";
        actions.append(button("Apply", () => {
          bandDrafts.delete(n.id);
          change({action: "sensing", id: n.id, setting: "wifi_band_mode", value: draft});
        }), button("Cancel", () => {
          bandDrafts.delete(n.id);
          inspector();
        }));
        body.append(actions);
        return;
      }
    }
    if (!state)
      return;
    const note = el("small");
    note.setAttribute("role", "status");
    if (pending) {
      note.textContent = "Reconnecting…";
    } else if (state.status === "reconnected") {
      note.textContent = "Reconnected with " + state.selected + " selected.";
      if (state.selected !== state.requested)
        note.textContent += " The requested setting was " + state.requested + ".";
    } else {
      note.textContent = (state.status === "timeout" ? "Reconnection timed out. " : "Band change unconfirmed. ") +
          "Check the sensor’s connection and Wi-Fi band. If it stays offline, restart it to restore its startup setting.";
    }
    body.append(note);
  }
  function dashboardControls(deviceId) {
    const group = el("div");
    group.className = "sensor-dashboard";
    const {url_path: path, error} = dashboards.get(deviceId) ?? {};
    if (path) {
      const link = el("a", "Open dashboard");
      link.href = "/" + encodeURIComponent(path);
      link.target = "_top";
      group.append(link);
    } else {
      const create = button("Create dashboard", () => change({action: "create_dashboard", id: deviceId}));
      create.disabled ||= Boolean(model.inventory_error);
      group.append(create);
    }
    const hint = el("small", error || (path ? "Edit the cards in Home Assistant." :
        "Adds an editable, admin-only dashboard. Existing dashboards stay unchanged."));
    hint.id = "dashboard-hint";
    hint.classList.toggle("error", Boolean(error));
    group.firstElementChild.setAttribute("aria-describedby", hint.id);
    group.append(hint);
    body.append(group);
  }
  function updateCalibration(n, button) {
    const reading = sample(n);
    const controls = reading.sensing_controls ?? n.sensing_controls;
    const active = reading.fields?.calibrating?.value === null ?
        n.sensing_controls.calibrating : controls.calibrating;
    button.textContent = active ? "Calibrating…" : "Calibrate";
    button.disabled = editing || !n.can_control || reading.can_control === false || !controls.calibrate || active;
  }
  function inspector() {
    body.replaceChildren();
    $("inspector").hidden = !picked;
    if (!picked)
      return;
    const n = current();
    $("inspector-title").textContent = n?.name ?? "Devices";
    if (picked === "inventory") {
      inventory();
      return;
    }
    if (!n)
      return;
    appendSubtitle(body, n);
    const slug = $("addon-settings").pathname.split("/")[3];
    const deviceId = n.ha_device_id || n.addon_devices?.[slug];
    if (deviceId) {
      const link = el("a", "Open device in Home Assistant");
      link.className = "ha-device-link";
      link.href = "/config/devices/device/" + encodeURIComponent(deviceId);
      link.target = "_top";
      body.append(link);
    }
    if (n.kind === "ha") {
      select(
          "Generator protocol", Object.entries(labels).filter(([id]) => id.includes("-")),
          model.generator_mode, v => change({action: "generator", generator_mode: v}));
      body.append(el("h3", "Recipients"));
      if (model.generator_mode.endsWith("-multicast")) {
        body.append(el("small", "Multicast traffic is sent to " + model.multicast_group + "."));
        if (model.mixed_unicast.length)
          body.append(el("p", "Also sent individually: " + model.mixed_unicast.join(", ")));
      }
      for (const recipient of model.nodes.filter(d => ["sensor", "address"].includes(d.kind))) {
        const l = el("label"), b = el("input");
        b.type = "checkbox";
        b.checked = model.members.includes(recipient.id);
        const removeOnly = b.checked && (recipient.kind === "address" ||
            recipient.mode !== "external" || !recipient.can_control);
        b.disabled = editing || busy(recipient.id) || (!removeOnly && !model.choices[recipient.id]?.ha);
        b.onchange = () => change(removeOnly
            ? {action: "remove_ip", id: recipient.id}
            : {action: b.checked ? "path" : "detach", id: recipient.id, peer: "ha"});
        l.append(b, document.createTextNode(" " + recipient.name));
        if (recipient.kind === "sensor" && model.generator_mode.endsWith("-multicast") &&
            !model.mixed_unicast.includes(recipient.ip_address) && !recipient.group)
          l.append(el("small", " (multicast group unknown)"));
        body.append(l);
      }
      const form = el("form"), label = el("label", "Recipient IPv4 address"), input = el("input");
      input.required = true;
      input.maxLength = 15;
      label.append(input);
      form.append(label, el("button", "Add recipient"));
      form.onsubmit = e => {
        e.preventDefault();
        change({action: "add_ip", address: input.value.trim()});
      };
      body.append(form);
      return;
    }
    if (n.kind === "sensor" && ["esphome", "mqtt"].includes(n.platform) && n.ha_device_id)
      dashboardControls(n.ha_device_id);
    body.append(readings(n));
    for (const edge of model.edges) {
      if (!edge.channel_mismatch || (edge.from !== n.id && edge.to !== n.id))
        continue;
      const warning = el("p", name(edge.from) + " and " + name(edge.to) +
          " are on different Wi-Fi channels or bands. Wi-Fi Raw needs both devices on the same channel.");
      warning.className = "csi-warning";
      body.append(warning);
    }
    if (n.kind !== "sensor") {
      if (n.kind === "device" && !n.mac)
        body.append(el("small", n.unavailable && n.origin !== "mdns" ? "Unavailable in Home Assistant. The manager will check for its network address again." : "A Wi-Fi MAC address is needed to use this device as a Wi-Fi Raw destination."));
      const ids = n.kind === "ap" ?
          [...model.nodes, ...model.inventory].filter(d => d.ap === n.id).map(d => d.id) :
          model.edges.filter(e => e.to === n.id).map(e => e.from);
      peerList(ids);
      return;
    }
    const flow = model.edges.find(e => e.from === n.id || e.to === n.id);
    const peer = flow && (flow.from === n.id ? flow.to : flow.from);
    const choices = model.nodes.filter(d => pathAction(n.id, d.id));
    if (n.reason)
      body.append(el("p", n.reason));
    if (!model.inventory_error && n.can_reset_raw_target && n.chip !== "ESP32-C6") {
      body.append(el("small", "The Wi-Fi Raw destination is still available. You can point it back to this sensor’s access point."));
      body.append(button("Reset Wi-Fi Raw destination to AP", () => change({action: "reset_raw_target", id: n.id})));
    } else if (!model.inventory_error && n.can_control && n.mode === "wifi_raw" && n.raw_target && n.raw_target !== "auto" &&
               model.choices[n.id]?.[n.ap]?.includes("wifi_raw")) {
      body.append(button("Use Wi-Fi Raw with AP", () => change(pathAction(n.id, n.ap, "wifi_raw"))));
    }
    select(
        "Sensing path",
        [
          ["", "Choose a path"],
          ...choices.map(
              d =>
                  [d.id,
                   "Between " + n.name + " and " +
                       (d.kind === "ha" ? name(n.ap) + " (from Home Assistant)" : d.name)])
        ],
        peer, n.can_control ? v => {
          const action = pathAction(n.id, v);
          if (action)
            change(action);
        } : null);
    if (flow)
      body.append(
          el("small",
             "Traffic: " + [flow.from, ...(flow.via ? [flow.via] : []), flow.to].map(name).join(" → ")));
    const modes = flow?.from === n.id ? model.choices[n.id]?.[peer] : null;
    const m = n.mode;
    if (m)
      select(
          "Protocol", (modes?.length ? modes : [m]).map(id => [id, labels[id] ?? id]), m,
          n.can_control && modes?.length > 1 ? v => change(pathAction(n.id, peer, v)) : null);
    bandControls(n);
    if (n.chip === "ESP32-C6")
      body.append(el("small", "ESP32-C6 supports Wi-Fi Raw in receive mode only."));
    const controls = sample(n).sensing_controls ?? n.sensing_controls;
    if (!controls)
      return;
    const settings = {detector: ["Detector", {lightweight: "Lightweight", high_accuracy: "High Accuracy"}],
      csi_sample_spacing: ["Packet spacing", {half_slot: "Half slot", distinct: "Distinct timestamps"}]};
    for (const [key, [title, names]] of Object.entries(settings)) {
      const control = controls[key];
      if (!control)
        continue;
      const options = control.options.length ? control.options : [control.value];
      select(title, options.map(v => [v, names[v]]), control.value, n.can_control && options.length > 1 ?
          value => change({action: "sensing", id: n.id, setting: key, value}) : null);
    }
    if (controls.calibrate) {
      const calibrate = button("", () => change({action: "sensing", id: n.id, setting: "calibrate"}));
      calibrate.dataset.calibrate = "";
      updateCalibration(n, calibrate);
      body.append(calibrate);
    }
  }
  function meter(n, box) {
    if (n.kind !== "sensor" && n.kind !== "ha")
      return;
    const mode = n.kind === "ha" ? model.generator_mode : n.mode, occupancy = field(sample(n), "occupancy");
    box.replaceChildren();
    function row(label, value, low = false) {
      const span = el("span", label);
      span.append(el("b", value));
      if (low)
        span.className = "low";
      box.append(span);
    }
    if (reconnecting(n)) {
      box.append(el("b", "Reconnecting…"));
      return;
    }
    if (mode)
      row("Mode", labels[mode] ?? mode);
    if (occupancy != null) {
      const percent = Math.round(occupancy);
      row("Sensing", occupancy < 10 && percent === 10 ? "<10%" : percent + "%", occupancy < 70);
    }
    if (rawCsiWarning(n)) {
      const warning = el("small", "⚠ Below 10%");
      warning.className = "csi-warning";
      warning.title = rawCsiHint;
      box.append(warning);
    } else if (occupancy != null && occupancy < 70)
      box.append(el("small", "⚠ Below 70%"));
  }
  function card(n) {
    const c = button("", () => {
      if (!suppress)
        open(n.id);
    });
    c.className = "map-node";
    c.dataset.id = n.id;
    if (n.kind === "sensor") {
      const img = el("img");
      img.src = "logo.png";
      img.alt = "";
      img.draggable = false;
      c.append(img);
    } else {
      const g = svg("svg"), path = svg("path");
      g.setAttribute("class", "node-icon");
      g.setAttribute("viewBox", "0 0 24 24");
      g.setAttribute("aria-hidden", "true");
      path.setAttribute("d", icons[n.kind] ?? icons.device);
      g.append(path);
      c.append(g);
    }
    c.append(el("strong", n.name));
    appendSubtitle(c, n);
    if (n.kind === "sensor" || n.kind === "ha") {
      const box = el("div");
      box.className = "metrics";
      c.append(box);
      meter(n, box);
    }
    return c;
  }
  function render() {
    if (!model)
      return;
    $("initial-routing").hidden = !model.routing_choice_pending;
    $("initial-group").textContent = model.multicast_group;
    const nodes = [...model.nodes];
    if (picked && picked !== "inventory" && !nodes.some(n => n.id === picked)) {
      const off = model.inventory.find(n => n.id === picked);
      if (off)
        nodes.push(off);
      else
        picked = null;
    }
    elements = new Map();
    board.replaceChildren();
    for (const kinds of [["ha", "ap"], ["sensor"], ["device", "manual", "address"]]) {
      const group = nodes.filter(n => kinds.includes(n.kind));
      if (!group.length)
        continue;
      const lane = el("div");
      lane.className = "map-lane";
      for (const n of group) {
        const c = card(n);
        lane.append(c);
        elements.set(n.id, c);
      }
      board.append(lane);
    }
    inspector();
    requestAnimationFrame(draw);
  }
  function movement(id) {
    const row = latest?.get(id), score = field(row, "movement");
    if (!Number.isFinite(score) || field(row, "calibrating") === "on" || field(row, "occupancy") === 0)
      return null;
    return Math.max(0, Math.min(1, score));
  }
  function updateMotion() {
    cancelAnimationFrame(animation);
    let active = false;
    const oscillate = !reducedMotion.matches && !document.hidden;
    const phase = oscillate ? Math.sin(performance.now() * 0.018) : 1;
    for (const wire of motionWires) {
      const level = Math.max(movement(wire.from) ?? 0, movement(wire.to) ?? 0);
      if (!level && !wire.level)
        continue;
      const {path, a, b, normalX, normalY} = wire;
      const offset = level * phase * 7;
      const cx = (a.x + b.x) / 2 + normalX * offset * 2;
      const cy = (a.y + b.y) / 2 + normalY * offset * 2;
      path.setAttribute("d", `M${a.x} ${a.y}Q${cx} ${cy} ${b.x} ${b.y}`);
      wire.level = level;
      active ||= level > 0;
    }
    animation = active && oscillate ? requestAnimationFrame(updateMotion) : 0;
  }
  reducedMotion.addEventListener("change", updateMotion);
  function draw() {
    if (!model)
      return;
    const rect = canvas.getBoundingClientRect();
    function center(id) {
      const r = elements.get(id)?.getBoundingClientRect();
      return r &&
          {x: r.x - rect.x + r.width / 2, y: r.y - rect.y + r.height / 2, w: r.width / 2, h: r.height / 2};
    }
    const active = model.edges.filter(e => touches(e, picked)),
          peers = new Set(active.flatMap(e => [e.from, e.to, e.via]));
    for (const [id, c] of elements) {
      c.classList.toggle("active", id === picked);
      c.classList.toggle("peer", id !== picked && peers.has(id));
    }
    wires.replaceChildren();
    motionWires = [];
    const defs = svg("defs"), marker = svg("marker"), triangle = svg("path");
    for (const [k, v] of Object.entries({
           id: "map-arrow",
           viewBox: "0 0 8 8",
           refX: "7",
           refY: "4",
           markerWidth: "4",
           markerHeight: "4",
           orient: "auto"
         }))
      marker.setAttribute(k, v);
    triangle.setAttribute("d", "M0 0L8 4L0 8z");
    marker.append(triangle);
    defs.append(marker);
    wires.append(defs);
    const segments = new Map();
    function segment(a, b, e) {
      const key = JSON.stringify([a, b]);
      const previous = segments.get(key);
      segments.set(key, {a, b, sensing: !e.via || a === e.via, raw: e.mode === "wifi_raw",
                         highlight: active.includes(e) || previous?.highlight});
    }
    for (const e of model.edges) {
      if (e.via) {
        segment(e.from, e.via, e);
        segment(e.via, e.to, e);
      } else
        segment(e.from, e.to, e);
    }
    function line(a, b, cls, arrow = true) {
      const path = svg("path");
      path.setAttribute("d", "M" + a.x + " " + a.y + "L" + b.x + " " + b.y);
      path.setAttribute("class", "wire " + cls);
      if (arrow)
        path.setAttribute("marker-end", "url(#map-arrow)");
      wires.append(path);
      return path;
    }
    for (const s of [...segments.values()].sort((a, b) => Number(!!a.highlight) - Number(!!b.highlight))) {
      const a = center(s.a), b = center(s.b);
      if (!a || !b)
        continue;
      const dx = b.x - a.x, dy = b.y - a.y;
      if (!dx && !dy)
        continue;
      const cut = n => Math.min(n.w / Math.abs(dx), n.h / Math.abs(dy));
      const start = {x: a.x + dx * cut(a), y: a.y + dy * cut(a)};
      const end = {x: b.x - dx * cut(b), y: b.y - dy * cut(b)};
      const path = line(start, end,
          (s.raw ? "raw " : "") +
              (s.highlight       ? "highlight" :
                   active.length ? "faded" :
                                   ""));
      if (s.sensing) {
        const length = Math.hypot(dx, dy);
        motionWires.push({path, a: start, b: end, from: s.a, to: s.b, normalX: -dy / length, normalY: dx / length});
      }
    }
    updateMotion();
    if (drag?.moved && drag.id)
      line(center(drag.id), {x: drag.x - rect.x, y: drag.y - rect.y}, "drag-wire", false);
    wires.setAttribute(
        "aria-label",
        model.edges.map(e => [e.from, ...(e.via ? [e.via] : []), e.to].map(name).join(" to ")).join(". ") ||
            "No configured paths");
  }
  async function refresh(force = false) {
    if ((loading || editing || drag || document.hidden) && !force)
      return;
    const round = ++sequence;
    loading = true;
    try {
      const data = await api("topology");
      if (round !== sequence || drag)
        return;
      const shape = m =>
          JSON.stringify(m, (key, value) => ["fields", "uptime"].includes(key) ? undefined : value);
      const redraw = !model || shape(model) !== shape(data);
      model = data;
      refreshed = Date.now();
      if (redraw || force)
        render();
      if (data.inventory_error) {
        connectionWarning = true;
        say(data.inventory_error, true);
      } else if (connectionWarning || $("map-status").textContent === "Loading the map…") {
        connectionWarning = false;
        say("");
      }
    } catch (error) {
      if (round === sequence) {
        connectionWarning = true;
        say(error.message, true);
      }
    } finally {
      if (round === sequence)
        loading = false;
    }
  }
  async function change(payload) {
    if (editing || !payload)
      return;
    editing = true;
    ++sequence;
    loading = false;
    const dashboard = payload.action === "create_dashboard";
    const previous = latest?.get(payload.id);
    say(dashboard ? "Preparing dashboard…" : "Updating…");
    if (dashboard) {
      const hint = $("dashboard-hint");
      hint.classList.remove("error");
      hint.textContent = "Preparing dashboard…";
    }
    body.inert = true;
    $("initial-routing").inert = true;
    try {
      if (!csrf)
        await loadStatus();
      let result;
      try {
        result = await api("map", payload);
      } catch (error) {
        if (error.status !== 403)
          throw error;
        await loadStatus();
        result = await api("map", payload);
      }
      if (result.error)
        throw new Error(result.error);
      if (dashboard) {
        dashboards.set(payload.id, result.dashboard);
        say(result.dashboard.created ? "Dashboard created in Home Assistant." : "Dashboard already exists. Your cards are unchanged.");
        return;
      }
      model = result.topology;
      // Do not let the pre-request sample immediately re-enable a calibration in progress.
      if (payload.setting === "calibrate" && previous && latest.get(payload.id) === previous)
        latest.set(payload.id, {...previous, sensing_controls: {...previous.sensing_controls, calibrating: true}});
      refreshed = Date.now();
      if (payload.setting === "wifi_band_mode")
        say("");
      else if (payload.action === "reset_raw_target")
        say("Wi-Fi Raw destination confirmed: auto (associated access point).");
      else
        say(payload.setting === "calibrate" ? "Calibration requested. Keep the sensing path still." : "Settings updated.");
    } catch (error) {
      if (dashboard)
        dashboards.set(payload.id, {error: error.message});
      if (payload.action === "add" && picked === payload.id)
        picked = "inventory";
      say(error.message, true);
    } finally {
      editing = false;
      body.inert = false;
      $("initial-routing").inert = false;
      render();
      if (dashboard && current()?.ha_device_id === payload.id)
        body.querySelector(".sensor-dashboard :is(a, button)")?.focus();
    }
  }
  $("restore-udp").onclick = () => change({action: "initial_routing", choice: "udp"});
  $("start-empty").onclick = () => change({action: "initial_routing", choice: "empty"});
  $("manage-devices").onclick = () => open(picked === "inventory" ? null : "inventory", true);
  $("close-inspector").onclick = () => {
    const id = picked;
    open(null);
    (elements.get(id) ?? $("manage-devices")).focus();
  };
  function down(event) {
    const handle = event.target.closest("[data-id],[data-place]");
    if (!handle || event.button !== 0 || !event.isPrimary || editing)
      return;
    event.preventDefault();
    suppress = false;
    drag = {
      id: handle.dataset.id,
      place: handle.dataset.place,
      previousSelection: picked,
      pointer: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      x: event.clientX,
      y: event.clientY,
      moved: false
    };
    handle.setPointerCapture(event.pointerId);
    document.documentElement.classList.add("map-pointer-active");
  }
  document.querySelector(".manager").addEventListener("pointerdown", down);
  document.addEventListener("selectstart", event => {
    if (drag)
      event.preventDefault();
  });
  document.addEventListener("pointermove", e => {
    if (!drag || drag.pointer !== e.pointerId)
      return;
    drag.x = e.clientX;
    drag.y = e.clientY;
    if (!drag.moved) {
      if (Math.hypot(drag.x - drag.startX, drag.y - drag.startY) < 5)
        return;
      drag.moved = true;
      const source = drag.id ?? drag.place;
      if (picked && picked !== source) {
        // The inventory button disappears when its row gives way to device details.
        if (drag.place)
          canvas.closest(".manager").setPointerCapture(e.pointerId);
        const panel = $("inspector");
        panel.style.minHeight = panel.getBoundingClientRect().height + "px";
        picked = source;
        inspector();
      }
    }
    const over = document.elementFromPoint(drag.x, drag.y)?.closest("[data-id]")?.dataset.id;
    for (const [id, c] of elements) {
      const ok = drag.id && pathAction(drag.id, id);
      c.classList.toggle("target", !!ok);
      c.classList.toggle("over", !!ok && id === over);
    }
    draw();
  });
  function finish(e) {
    if (!drag || drag.pointer !== e.pointerId)
      return;
    const d = drag;
    drag = null;
    document.documentElement.classList.remove("map-pointer-active");
    if (!d.moved)
      return;
    window.getSelection()?.removeAllRanges();
    suppress = true;
    setTimeout(() => {
      suppress = false;
    }, 0);
    for (const c of elements.values()) c.classList.remove("target", "over");
    const target = document.elementFromPoint(e.clientX, e.clientY);
    $("inspector").style.removeProperty("min-height");
    if (e.type !== "pointerup" || (d.place && !canvas.contains(target))) {
      picked = d.previousSelection;
      inspector();
      draw();
      return;
    }
    draw();
    if (d.place)
      change({action: "add", id: d.place});
    else if (d.id) {
      const id = target?.closest("[data-id]")?.dataset.id;
      if (!id || id === d.id)
        return;
      const action = pathAction(d.id, id);
      if (action)
        change(action);
      else
        say("No compatible path. Check Wi-Fi channel and sender capabilities.", true);
    }
  }
  document.addEventListener("pointerup", finish);
  document.addEventListener("pointercancel", finish);
  document.addEventListener("lostpointercapture", e => {
    if (drag && !canvas.closest(".manager").hasPointerCapture(e.pointerId))
      finish(e);
  });
  window.espectreManager = {
    samples(rows) {
      latest = new Map(rows.map(n => [n.id, n]));
      if (!model)
        return;
      if (!animation)
        updateMotion();
      for (const n of model.nodes) {
        const box = elements.get(n.id)?.querySelector(".metrics");
        if (box)
          meter(n, box);
      }
      const n = current(), section = body.querySelector("[data-readings]");
      if (n && section)
        section.replaceWith(readings(n));
      const calibrate = body.querySelector("[data-calibrate]");
      if (n && calibrate)
        updateCalibration(n, calibrate);
    },
    offline() {
      this.samples([]);
      connectionWarning = true;
      say("Connection lost. Reconnecting…", true);
      refreshed = 0;
    }
  };
  window.setInterval(() => {
    if (Date.now() - refreshed >= (model?.enriching || model?.nodes.some(reconnecting) ? 1000 : 20000))
      refresh();
  }, 1000);
  new ResizeObserver(draw).observe(canvas);
  document.addEventListener("visibilitychange", () => {
    updateMotion();
    if (!document.hidden)
      refresh();
  });
  refresh();
})();
