"use strict";

(function () {
  const VEG_NAMES = ["Water/Rock", "Grass", "Shrub", "Forest"];
  const VEG_COLORS = [
    [30, 58, 95, 165],   // 0: Water/Rock
    [101, 163, 13, 110], // 1: Grass
    [21, 128, 61, 135],  // 2: Shrub
    [6, 78, 59, 165],    // 3: Forest
  ];

  const state = {
    mode: "standard",   // "standard" | "blackout"
    grid: null,         // Response from /api/grid
    bounds: null,       // L.LatLngBounds
    ignition: [20, 20],
    simData: null,      // Response from /api/simulate
    blackoutData: null, // Response from /api/blackout/checkpoint
    frameIdx: 0,
    playing: false,
    playTimer: null,
    seed: 42,
    fireSeed: 101,
    // Blackout demo tour state
    tourRunning: false,
    tourStepIdx: 0,
    tourTimer: null,
    tourPulseTimers: [],
    tourToken: 0,
    apiReachable: true,
    // Reconstructed per-cell display state at current frameIdx
    cellState: new Uint8Array(64 * 64), // 0 unburned, 1 burning, 2 burned
    cellAge: new Uint16Array(64 * 64),
    wetSet: new Set(),
  };

  // DOM refs
  const el = {
    tabStandard: document.getElementById("tab-standard"),
    tabBlackout: document.getElementById("tab-blackout"),
    standardPanel: document.getElementById("standard-panel"),
    blackoutPanel: document.getElementById("blackout-panel"),
    dataBadge: document.getElementById("data-source-badge"),
    netBadge: document.getElementById("network-badge"),
    simStatus: document.getElementById("sim-status"),
    windIndicator: document.getElementById("wind-live-indicator"),
    statTime: document.getElementById("stat-time"),
    statBurned: document.getElementById("stat-burned"),
    statBurning: document.getElementById("stat-burning"),
    statTravel: document.getElementById("stat-travel"),
    statSuppressed: document.getElementById("stat-suppressed"),
    statIgnition: document.getElementById("stat-ignition"),
    btnRun: document.getElementById("btn-run"),
    btnPause: document.getElementById("btn-pause"),
    btnClear: document.getElementById("btn-clear"),
    scrubber: document.getElementById("scrubber"),
    scrubberLabel: document.getElementById("scrubber-label"),
    speedSlider: document.getElementById("speed-slider"),
    speedVal: document.getElementById("speed-val"),
    windDeg: document.getElementById("wind-deg"),
    windDegVal: document.getElementById("wind-deg-val"),
    windSpeed: document.getElementById("wind-speed"),
    windSpeedVal: document.getElementById("wind-speed-val"),
    dryness: document.getElementById("dryness"),
    drynessVal: document.getElementById("dryness-val"),
    windShift: document.getElementById("wind-shift"),
    unitsCount: document.getElementById("units-count"),
    unitsVal: document.getElementById("units-val"),
    strategySelect: document.getElementById("strategy-select"),
    basemapSelect: document.getElementById("basemap-select"),
    opacitySlider: document.getElementById("opacity-slider"),
    opacityVal: document.getElementById("opacity-val"),
    toggleGridlines: document.getElementById("toggle-gridlines"),
    toggleVeg: document.getElementById("toggle-veg"),
    toggleRisk: document.getElementById("toggle-risk"),
    btnBenchmark: document.getElementById("btn-benchmark"),
    benchmarkContainer: document.getElementById("benchmark-container"),
    commanderMode: document.getElementById("commander-mode"),
    commanderBox: document.getElementById("commander-box"),
    dispatchLog: document.getElementById("dispatch-log"),
    hoverHud: document.getElementById("hover-hud"),
    // Blackout refs
    boLeakageBadge: document.getElementById("bo-leakage-badge"),
    boScenario: document.getElementById("bo-scenario"),
    boCutoff: document.getElementById("bo-cutoff"),
    boLayer: document.getElementById("bo-layer"),
    boShowHatch: document.getElementById("bo-show-blackout-hatch"),
    boBasemap: document.getElementById("bo-basemap"),
    boStatBurn: document.getElementById("bo-stat-burn"),
    boStatNew60: document.getElementById("bo-stat-new60"),
    boStatBlackout: document.getElementById("bo-stat-blackout"),
    boStatConflicts: document.getElementById("bo-stat-conflicts"),
    boStatWind: document.getElementById("bo-stat-wind"),
    boStatPackets: document.getElementById("bo-stat-packets"),
    boBriefingMode: document.getElementById("bo-briefing-mode"),
    boBriefingBox: document.getElementById("bo-briefing-box"),
    boContainmentBox: document.getElementById("bo-containment-box"),
    boReliabilityBox: document.getElementById("bo-reliability-box"),
    boConflictsBox: document.getElementById("bo-conflicts-box"),
    boQualityBox: document.getElementById("bo-quality-box"),
    boPanelState: document.getElementById("bo-panel-state"),
    boPanelReliability: document.getElementById("bo-panel-reliability"),
    boPanelConflicts: document.getElementById("bo-panel-conflicts"),
    btnBoTour: document.getElementById("btn-bo-tour"),
    btnBoTourSkip: document.getElementById("btn-bo-tour-skip"),
    btnBoTourStop: document.getElementById("btn-bo-tour-stop"),
    boTourStatus: document.getElementById("bo-tour-status"),
    tourCaptionBar: document.getElementById("tour-caption-bar"),
    boWindShiftBanner: document.getElementById("bo-wind-shift-banner"),
    boWindShiftText: document.getElementById("bo-wind-shift-text"),
    boWindShiftArrows: document.getElementById("bo-wind-shift-arrows"),
    controlsDrawer: document.getElementById("controls-drawer"),
    drawerHandle: document.getElementById("drawer-handle"),
    drawerHandleLabel: document.getElementById("drawer-handle-label"),
    mapLegend: document.getElementById("map-legend"),
    legendToggle: document.getElementById("legend-toggle"),
  };

  // Offscreen 512x512 canvas (8 px per cell)
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext("2d");

  // Leaflet map objects
  let map = null;
  let activeTileLayer = null;
  let gridOverlay = null;
  let simRect = null;
  let dimMask = null;
  let areaLabelMarker = null;
  let baseMarker = null;
  let ignitionMarker = null;
  const unitMarkers = new Map();

  const BASEMAPS = {
    "sat-dark": {
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      attr: "Tiles &copy; Esri World Imagery",
      darkFilter: true,
      maxNativeZoom: 17,
    },
    "osm": {
      url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      attr: "&copy; OpenStreetMap contributors",
      darkFilter: false,
    },
    "sat-natural": {
      url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      attr: "Tiles &copy; Esri World Imagery",
      darkFilter: false,
      maxNativeZoom: 17,
    },
    "offline-osm": {
      url: "/tiles/osm/{z}/{x}/{y}.png",
      attr: "Offline Cached OSM Tiles",
      darkFilter: false,
      minNativeZoom: 12,
      maxNativeZoom: 17,
    },
    "offline-sat": {
      url: "/tiles/sat/{z}/{x}/{y}.jpg",
      attr: "Tiles &copy; Esri World Imagery",
      darkFilter: true,
      minNativeZoom: 12,
      maxNativeZoom: 17,
    },
    "grid-only": {
      url: null,
      attr: "",
      darkFilter: false,
    },
  };

  function compassLabel(deg) {
    const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    const idx = Math.round((((deg % 360) + 360) % 360) / 45) % 8;
    return dirs[idx];
  }

  function cellToLatLng(x, y) {
    const [south, north, west, east] = state.grid.bounds;
    const n = state.grid.n;
    const dlat = (north - south) / n;
    const dlon = (east - west) / n;
    return [north - (y + 0.5) * dlat, west + (x + 0.5) * dlon];
  }

  function latLngToCell(lat, lng) {
    const [south, north, west, east] = state.grid.bounds;
    if (lat < south || lat > north || lng < west || lng > east) {
      return null;
    }
    const n = state.grid.n;
    const dlat = (north - south) / n;
    const dlon = (east - west) / n;
    const x = Math.max(0, Math.min(n - 1, Math.floor((lng - west) / dlon)));
    const y = Math.max(0, Math.min(n - 1, Math.floor((north - lat) / dlat)));
    return [x, y];
  }

  function cellToLatLngBlackout(x, y) {
    const [south, north, west, east] = state.grid.bounds;
    const n = state.grid.n;
    const dlat = (north - south) / n;
    const dlon = (east - west) / n;
    return [south + (y + 0.5) * dlat, west + (x + 0.5) * dlon];
  }

  function latLngToCellBlackout(lat, lng) {
    const [south, north, west, east] = state.grid.bounds;
    if (lat < south || lat > north || lng < west || lng > east) return null;
    const n = state.grid.n;
    const dlat = (north - south) / n;
    const dlon = (east - west) / n;
    const x = Math.max(0, Math.min(n - 1, Math.floor((lng - west) / dlon)));
    const y = Math.max(0, Math.min(n - 1, Math.floor((lat - south) / dlat)));
    return [x, y];
  }

  function updateNetworkBadge() {
    const online = navigator.onLine;
    el.netBadge.textContent = online ? "Online" : "Offline Mode";
    el.netBadge.className = online ? "badge badge-info" : "badge badge-warn";
    if (!online && !el.basemapSelect.value.startsWith("offline") && el.basemapSelect.value !== "grid-only") {
      el.basemapSelect.value = "offline-sat";
      if (el.boBasemap) el.boBasemap.value = "offline-sat";
      applyBasemap("offline-sat");
    }
  }

  function applyBasemap(key) {
    if (!map) return;
    if (activeTileLayer) {
      map.removeLayer(activeTileLayer);
      activeTileLayer = null;
    }
    const tilePane = map.getPane("tilePane");
    const cfg = BASEMAPS[key] || BASEMAPS["grid-only"];
    if (tilePane) {
      tilePane.classList.toggle("sat-dark-blue", Boolean(cfg.darkFilter));
    }
    if (cfg.url) {
      const layerOpts = {
        maxZoom: 18,
        attribution: cfg.attr,
      };
      if (cfg.minZoom !== undefined) layerOpts.minZoom = cfg.minZoom;
      if (cfg.minNativeZoom !== undefined) layerOpts.minNativeZoom = cfg.minNativeZoom;
      if (cfg.maxNativeZoom !== undefined) layerOpts.maxNativeZoom = cfg.maxNativeZoom;
      activeTileLayer = L.tileLayer(cfg.url, layerOpts).addTo(map);
    }
  }

  function fitMapToAOI(animate = false) {
    if (!map || !state.bounds) return;
    map.invalidateSize({ pan: false });
    const isMobile = window.innerWidth < 700;
    map.fitBounds(state.bounds, {
      paddingTopLeft: isMobile ? [8, 96] : [26, 48],
      paddingBottomRight: isMobile ? [8, 54] : [26, 26],
      animate: Boolean(animate),
    });
  }

  function updateHudAtLatLng(latlng, showOnMobile = false) {
    if (showOnMobile && el.hoverHud) {
      el.hoverHud.classList.add("hud-visible");
    }
    if (state.mode === "blackout" && state.blackoutData) {
      const cell = latLngToCellBlackout(latlng.lat, latlng.lng);
      if (!cell) {
        el.hoverHud.innerHTML = '<span class="hud-hint">Outside Blackout area</span>';
        return;
      }
      const [cx, cy] = cell;
      const n = state.blackoutData.n;
      const idx = cy * n + cx;
      const cid = `C${String(idx).padStart(4, "0")}`;
      const pb = Math.round((state.blackoutData.p_burning_now[idx] || 0) * 100);
      const pa = Math.round((state.blackoutData.p_affected_now[idx] || 0) * 100);
      const pn3 = Math.round((state.blackoutData.p_new_30[idx] || 0) * 100);
      const pn6 = Math.round((state.blackoutData.p_new_60[idx] || 0) * 100);
      const unc = Math.round((state.blackoutData.uncertainty[idx] || 0) * 100);
      const covCode = state.blackoutData.coverage[idx];
      const covTxt = covCode === 0 ? '<span style="color:#94a3b8">BLACKOUT</span>' : covCode === 2 ? '<span style="color:#f43f5e;font-weight:700">CONFLICT</span>' : '<span style="color:#34d399">Observed</span>';
      const burnTag = state.blackoutData.burnable[idx] ? "" : " · <b>ROCK</b>";
      el.hoverHud.innerHTML =
        `<b>${cid} (${cx}, ${cy})</b>${burnTag} · P(burn)=<b>${pb}%</b> · P(aff)=<b>${pa}%</b> · ` +
        `+30m=<b>${pn3}%</b> · +60m=<b>${pn6}%</b> · Unc=<b>${unc}%</b> · ${covTxt}`;
      return;
    }

    const cell = latLngToCell(latlng.lat, latlng.lng);
    if (!cell) {
      el.hoverHud.innerHTML = '<span class="hud-hint">Outside simulation bounds · Tap/click inside cyan box</span>';
      return;
    }
    const [cx, cy] = cell;
    const idx = cy * state.grid.n + cx;
    const vegId = state.grid.veg[idx];
    const elev = state.grid.elev[idx];
    const moist = Math.round(state.grid.moist[idx] * 100);
    const risk = Math.round(state.grid.risk[idx] * 100);

    let fireStatus = "Unburned";
    if (state.cellState[idx] === 1) fireStatus = '<span style="color:#fb923c;font-weight:700">Burning</span>';
    else if (state.cellState[idx] === 2) fireStatus = '<span style="color:#94a3b8">Burned</span>';
    else if (state.wetSet.has(idx)) fireStatus = '<span style="color:#38bdf8">Wetted Firebreak</span>';

    el.hoverHud.innerHTML =
      `<b>Cell (${cx}, ${cy})</b> · ${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)} · ` +
      `Veg: <b>${VEG_NAMES[vegId]}</b> · Elev: <b>${elev.toFixed(0)} m</b> · ` +
      `Moist: <b>${moist}%</b> · Risk: <b>${risk}%</b> · ${fireStatus}`;
  }

  function initMap(grid) {
    const [south, north, west, east] = grid.bounds;
    const bounds = L.latLngBounds([[south, west], [north, east]]);
    state.bounds = bounds;

    map = L.map("map", {
      zoomControl: true,
      preferCanvas: true,
      zoomSnap: 0.25,
      minZoom: 10,
    });
    fitMapToAOI(false);

    // Default to offline basemap automatically when navigator.onLine is false
    const defaultBasemap = navigator.onLine ? "sat-dark" : "offline-sat";
    el.basemapSelect.value = defaultBasemap;
    applyBasemap(defaultBasemap);

    // Dim outside simulation bounds using polygon with inner hole
    const outerRing = [
      [85, -180],
      [85, 180],
      [-85, 180],
      [-85, -180],
    ];
    const innerHole = [
      [north, west],
      [north, east],
      [south, east],
      [south, west],
    ];
    dimMask = L.polygon([outerRing, innerHole], {
      stroke: false,
      fillColor: "#040812",
      fillOpacity: 0.62,
      interactive: false,
    }).addTo(map);

    simRect = L.rectangle(bounds, {
      color: "#22d3ee",
      weight: 2,
      fill: false,
      interactive: false,
    }).addTo(map);

    areaLabelMarker = L.marker([north, west], {
      interactive: false,
      icon: L.divIcon({
        className: "",
        html: '<div class="sim-area-label">SIMULATION AREA · 6.4 x 6.4 km · 64 x 64 cells</div>',
        iconSize: null,
        iconAnchor: [0, 22],
      }),
    }).addTo(map);

    // Georeferenced 512x512 canvas overlay
    renderCanvasOverlay();
    gridOverlay = L.imageOverlay(canvas.toDataURL(), bounds, {
      opacity: Number(el.opacitySlider.value) / 100,
      interactive: false,
      className: "pixelated-overlay",
    }).addTo(map);

    // Base station marker
    const [bx, by] = grid.base;
    baseMarker = L.marker(cellToLatLng(bx, by), {
      interactive: false,
      icon: L.divIcon({
        className: "",
        html: '<div class="base-marker">BASE (32,60)</div>',
        iconSize: null,
        iconAnchor: [34, 10],
      }),
    }).addTo(map);

    // Ignition marker
    const [ix, iy] = state.ignition;
    ignitionMarker = L.marker(cellToLatLng(ix, iy), {
      interactive: false,
      icon: L.divIcon({
        className: "",
        html: '<div class="ignition-marker"></div>',
        iconSize: [16, 16],
        iconAnchor: [8, 8],
      }),
    }).addTo(map);

    // Map click/tap -> set ignition point (standard) and show tap-to-inspect HUD
    map.on("click", function (evt) {
      if (state.mode !== "standard") {
        updateHudAtLatLng(evt.latlng, true);
        return;
      }
      const cell = latLngToCell(evt.latlng.lat, evt.latlng.lng);
      if (!cell) {
        updateHudAtLatLng(evt.latlng, true);
        return;
      }
      const [cx, cy] = cell;
      const idx = cy * state.grid.n + cx;
      if (state.grid.veg[idx] === 0) {
        el.hoverHud.classList.add("hud-visible");
        el.hoverHud.innerHTML = `<span style="color:#fbbf24">Cell (${cx}, ${cy}) is Water/Rock — select a flammable cell.</span>`;
        return;
      }
      state.ignition = [cx, cy];
      el.statIgnition.textContent = `(${cx}, ${cy})`;
      ignitionMarker.setLatLng(cellToLatLng(cx, cy));
      if (!state.playing && state.simData) {
        clearSimulation();
      }
      updateHudAtLatLng(evt.latlng, true);
    });

    // Hover telemetry readout
    map.on("mousemove", function (evt) {
      updateHudAtLatLng(evt.latlng, false);
    });
  }

  function renderBlackoutCanvas() {
    const bo = state.blackoutData;
    if (!bo) return;
    const n = bo.n;
    const cellPx = 8;
    const layer = el.boLayer.value;
    const showHatch = el.boShowHatch.checked;
    const arr = bo[layer] || bo.p_burning_now;

    ctx.clearRect(0, 0, 512, 512);

    for (let y = 0; y < n; y++) {
      // Blackout uses y=0 South -> y=63 North; canvas row 0 is North
      const canvasRow = n - 1 - y;
      const py = canvasRow * cellPx;
      for (let x = 0; x < n; x++) {
        const idx = y * n + x;
        const px = x * cellPx;
        if (!bo.burnable[idx]) {
          ctx.fillStyle = "rgba(51, 65, 85, 0.72)";
          ctx.fillRect(px, py, cellPx, cellPx);
          continue;
        }

        if (layer === "coverage") {
          const c = bo.coverage[idx];
          if (c === 0) ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
          else if (c === 2) ctx.fillStyle = "rgba(244, 63, 94, 0.85)";
          else ctx.fillStyle = "rgba(16, 185, 129, 0.55)";
          ctx.fillRect(px, py, cellPx, cellPx);
        } else {
          const p = arr[idx] || 0;
          if (layer === "uncertainty") {
            if (p > 0.02) {
              const r = Math.round(168 + 80 * p);
              const g = Math.round(85 * (1 - p * 0.5));
              ctx.fillStyle = `rgba(${r}, ${g}, 247, ${0.15 + p * 0.75})`;
              ctx.fillRect(px, py, cellPx, cellPx);
            }
          } else if (layer === "p_new_30" || layer === "p_new_60") {
            if (p > 0.015) {
              const g = Math.round(240 - 150 * Math.min(1, p * 2));
              ctx.fillStyle = `rgba(34, ${Math.max(90, g)}, 238, ${0.18 + Math.min(0.8, p * 1.4)})`;
              ctx.fillRect(px, py, cellPx, cellPx);
            }
          } else if (layer === "p_affected_now") {
            if (p > 0.02) {
              const r = Math.round(239 * p + 40 * (1 - p));
              const g = Math.round(68 * p + 40);
              ctx.fillStyle = `rgba(${r}, ${g}, 40, ${0.15 + p * 0.75})`;
              ctx.fillRect(px, py, cellPx, cellPx);
            }
          } else {
            // p_burning_now: yellow -> orange -> red
            if (p > 0.02) {
              const g = Math.round(235 - 175 * p);
              ctx.fillStyle = `rgba(250, ${Math.max(30, g)}, 20, ${0.2 + p * 0.78})`;
              ctx.fillRect(px, py, cellPx, cellPx);
            }
          }

          if (showHatch) {
            const cov = bo.coverage[idx];
            if (cov === 0) {
              ctx.fillStyle = "rgba(148, 163, 184, 0.16)";
              ctx.fillRect(px + 2, py + 2, 2, 2);
            } else if (cov === 2) {
              ctx.strokeStyle = "rgba(244, 63, 94, 0.9)";
              ctx.lineWidth = 1;
              ctx.strokeRect(px + 0.5, py + 0.5, cellPx - 1, cellPx - 1);
            }
          }
        }
      }
    }

    if (gridOverlay) gridOverlay.setUrl(canvas.toDataURL());
  }

  function renderCanvasOverlay() {
    if (state.mode === "blackout") {
      renderBlackoutCanvas();
      return;
    }
    if (!state.grid) return;
    const n = state.grid.n;
    const cellPx = 8;
    const showVeg = el.toggleVeg.checked;
    const showRisk = el.toggleRisk.checked;
    const showGrid = el.toggleGridlines.checked;

    ctx.clearRect(0, 0, 512, 512);

    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const idx = y * n + x;
        const px = x * cellPx;
        const py = y * cellPx;

        // 1. Base vegetation layer
        if (showVeg) {
          const v = state.grid.veg[idx];
          const [r, g, b, a] = VEG_COLORS[v] || VEG_COLORS[0];
          ctx.fillStyle = `rgba(${r},${g},${b},${a / 255})`;
          ctx.fillRect(px, py, cellPx, cellPx);
        }

        // 2. Optional risk heatmap overlay
        if (showRisk) {
          const rk = state.grid.risk[idx];
          if (rk > 0.02) {
            const rr = Math.round(255 * Math.min(1, rk * 1.4));
            const gg = Math.round(220 * (1 - rk));
            ctx.fillStyle = `rgba(${rr},${gg},30,${0.15 + rk * 0.55})`;
            ctx.fillRect(px, py, cellPx, cellPx);
          }
        }

        // 3. Wetted firebreak cells
        if (state.wetSet.has(idx) && state.cellState[idx] === 0) {
          ctx.fillStyle = "rgba(56, 189, 248, 0.52)";
          ctx.fillRect(px, py, cellPx, cellPx);
        }

        // 4. Burned / Burning fire cells
        const cs = state.cellState[idx];
        if (cs === 2) {
          ctx.fillStyle = "rgba(24, 24, 27, 0.86)";
          ctx.fillRect(px, py, cellPx, cellPx);
        } else if (cs === 1) {
          const age = state.cellAge[idx];
          if (age <= 0) ctx.fillStyle = "rgba(253, 224, 71, 0.96)";       // bright yellow
          else if (age <= 2) ctx.fillStyle = "rgba(251, 146, 60, 0.94)";  // orange
          else ctx.fillStyle = "rgba(220, 38, 38, 0.94)";                 // deep red
          ctx.fillRect(px, py, cellPx, cellPx);
        }
      }
    }

    // 5. Optional 100 m grid lines
    if (showGrid) {
      ctx.strokeStyle = "rgba(255, 255, 255, 0.13)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= n; i++) {
        const p = i * cellPx + 0.5;
        ctx.moveTo(p, 0);
        ctx.lineTo(p, 512);
        ctx.moveTo(0, p);
        ctx.lineTo(512, p);
      }
      ctx.stroke();
    }

    if (gridOverlay) {
      gridOverlay.setUrl(canvas.toDataURL());
    }
  }

  function updateUnitsOnMap(units) {
    const activeIds = new Set();
    for (const u of units) {
      activeIds.add(u.id);
      const latlng = cellToLatLng(u.x, u.y);
      let cls = "unit-ready";
      if (u.act === "suppress") cls = "unit-suppress";
      else if (u.cd > 0 || u.act === "cooldown") cls = "unit-cooldown";

      const icon = L.divIcon({
        className: "",
        html: `<div class="unit-marker ${cls}" title="Unit ${u.id} (${u.act}, cd=${u.cd})">${u.id}</div>`,
        iconSize: [22, 22],
        iconAnchor: [11, 11],
      });

      if (unitMarkers.has(u.id)) {
        const marker = unitMarkers.get(u.id);
        marker.setLatLng(latlng);
        marker.setIcon(icon);
      } else {
        const marker = L.marker(latlng, { icon, zIndexOffset: 500 }).addTo(map);
        unitMarkers.set(u.id, marker);
      }
    }

    for (const [id, marker] of unitMarkers.entries()) {
      if (!activeIds.has(id)) {
        map.removeLayer(marker);
        unitMarkers.delete(id);
      }
    }
  }

  function applyFrameAt(targetIdx) {
    if (!state.simData || !state.simData.frames.length) return;
    const frames = state.simData.frames;
    const idx = Math.max(0, Math.min(frames.length - 1, targetIdx));
    state.frameIdx = idx;

    // Reconstruct cellState & cellAge cleanly from frame 0..idx (supports forward/backward scrub)
    state.cellState.fill(0);
    state.cellAge.fill(0);

    for (let i = 0; i <= idx; i++) {
      const f = frames[i];
      // Increment age of existing burning cells before applying new changes
      for (let c = 0; c < state.cellState.length; c++) {
        if (state.cellState[c] === 1) {
          state.cellAge[c] += 1;
        }
      }
      for (const nIdx of f.new_burning) {
        state.cellState[nIdx] = 1;
        state.cellAge[nIdx] = 0;
      }
      for (const bIdx of f.new_burned) {
        state.cellState[bIdx] = 2;
        state.cellAge[bIdx] = 0;
      }
    }

    const frame = frames[idx];
    state.wetSet = new Set(frame.wet || []);

    renderCanvasOverlay();
    updateUnitsOnMap(frame.units || []);

    // Live telemetry
    const m = frame.metrics;
    el.statTime.textContent = `${m.time_min} min`;
    el.statBurned.textContent = `${m.burned_ha.toFixed(1)} ha`;
    el.statBurning.textContent = `${m.burning}`;
    el.statTravel.textContent = `${m.travel_km.toFixed(2)} km`;
    el.statSuppressed.textContent = `${m.suppressed} cells`;

    const wDeg = Math.round(frame.wind_deg);
    el.windIndicator.textContent = `Wind ${wDeg}° ${compassLabel(wDeg)}`;

    el.scrubber.value = idx;
    el.scrubberLabel.textContent = `${idx} / ${frames.length - 1}`;

    // Status pill
    if (m.burning === 0 && idx > 0) {
      el.simStatus.textContent = "Contained";
      el.simStatus.className = "status-pill status-contained";
    } else if (idx === frames.length - 1 && !state.simData.contained && m.burning > 0) {
      el.simStatus.textContent = "Uncontained";
      el.simStatus.className = "status-pill status-spreading";
    } else {
      el.simStatus.textContent = "Spreading";
      el.simStatus.className = "status-pill status-spreading";
    }

    // Filter AI dispatch log up to current step t
    const logs = (state.simData.decision_log || []).filter((l) => l.step <= frame.t);
    if (logs.length === 0) {
      el.dispatchLog.innerHTML = '<p class="muted">No dispatch events yet at this timestamp.</p>';
    } else {
      const recent = logs.slice(-40).reverse();
      el.dispatchLog.innerHTML = recent
        .map((l) => `<div class="log-entry"><b>t=${l.time_min}m</b> · ${l.message}</div>`)
        .join("");
    }
  }

  function stopPlayback() {
    state.playing = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    el.btnRun.disabled = false;
    el.btnPause.disabled = true;
  }

  function startPlayback() {
    if (!state.simData || !state.simData.frames.length) return;
    stopPlayback();
    state.playing = true;
    el.btnRun.disabled = true;
    el.btnPause.disabled = false;

    if (state.frameIdx >= state.simData.frames.length - 1) {
      state.frameIdx = 0;
    }

    const fps = Number(el.speedSlider.value) || 6;
    state.playTimer = setInterval(function () {
      if (state.frameIdx < state.simData.frames.length - 1) {
        applyFrameAt(state.frameIdx + 1);
      } else {
        stopPlayback();
      }
    }, Math.max(30, Math.round(1000 / fps)));
  }

  function clearSimulation() {
    stopPlayback();
    state.simData = null;
    state.frameIdx = 0;
    state.cellState.fill(0);
    state.cellAge.fill(0);
    state.wetSet.clear();
    for (const marker of unitMarkers.values()) {
      map.removeLayer(marker);
    }
    unitMarkers.clear();

    el.scrubber.min = 0;
    el.scrubber.max = 0;
    el.scrubber.value = 0;
    el.scrubber.disabled = true;
    el.scrubberLabel.textContent = "0 / 0";
    el.simStatus.textContent = "Ready";
    el.simStatus.className = "status-pill status-ready";
    el.statTime.textContent = "0 min";
    el.statBurned.textContent = "0.0 ha";
    el.statBurning.textContent = "0";
    el.statTravel.textContent = "0.00 km";
    el.statSuppressed.textContent = "0 cells";
    el.dispatchLog.innerHTML = '<p class="muted">No dispatch events yet.</p>';
    renderCanvasOverlay();
  }

  async function loadGrid() {
    const dryness = Number(el.dryness.value);
    const resp = await fetch(`/api/grid?seed=${state.seed}&dryness=${dryness}`);
    if (!resp.ok) throw new Error("Failed to load grid");
    const grid = await resp.json();
    state.grid = grid;

    // Update data source badge clearly when synthetic data is in use
    if (grid.real_data) {
      el.dataBadge.textContent = grid.real_risk ? "Real Data + ML Risk" : "Real Terrain (Heuristic Risk)";
      el.dataBadge.className = "badge badge-ok";
    } else {
      el.dataBadge.textContent = grid.real_risk ? "Synthetic Terrain + ML Risk" : "Synthetic Data";
      el.dataBadge.className = "badge badge-warn";
    }

    if (!map) {
      initMap(grid);
    } else {
      renderCanvasOverlay();
    }
  }

  async function runSimulationRequest() {
    stopPlayback();
    el.btnRun.disabled = true;
    el.simStatus.textContent = "Simulating...";

    try {
      const payload = {
        ignition: state.ignition,
        wind_deg: Number(el.windDeg.value),
        wind_speed: Number(el.windSpeed.value),
        wind_shift: el.windShift.checked,
        dryness: Number(el.dryness.value),
        units: Number(el.unitsCount.value),
        strategy: el.strategySelect.value,
        seed: state.seed,
        fire_seed: state.fireSeed,
      };
      const resp = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error("Simulation request failed");
      const data = await resp.json();
      state.simData = data;
      state.ignition = data.ignition;
      el.statIgnition.textContent = `(${data.ignition[0]}, ${data.ignition[1]})`;
      ignitionMarker.setLatLng(cellToLatLng(data.ignition[0], data.ignition[1]));

      el.scrubber.min = 0;
      el.scrubber.max = Math.max(0, data.frames.length - 1);
      el.scrubber.disabled = false;

      if (data.commander) {
        const isAdaption = data.commander.mode === "adaption_model";
        el.commanderMode.textContent = data.commander.source_label || (isAdaption ? "Adaption Model" : "Local Fallback");
        el.commanderMode.className = isAdaption ? "badge badge-ok" : "badge badge-info";
        el.commanderMode.title = data.commander.error
          ? `${data.commander.error.error_type}: ${data.commander.error.error_message}`
          : "Briefing source";
        el.commanderBox.textContent = data.commander.briefing;
      }

      applyFrameAt(0);
      startPlayback();
    } catch (err) {
      el.simStatus.textContent = "Error";
      el.btnRun.disabled = false;
      el.commanderBox.textContent = `Simulation error: ${err.message}`;
    }
  }

  async function runBenchmarkRequest() {
    el.btnBenchmark.disabled = true;
    el.btnBenchmark.textContent = "Running...";
    el.benchmarkContainer.innerHTML = '<p class="muted">Running 12 ignitions x 4 strategies (48 sims)...</p>';

    try {
      const payload = {
        wind_deg: Number(el.windDeg.value),
        wind_speed: Number(el.windSpeed.value),
        wind_shift: el.windShift.checked,
        dryness: Number(el.dryness.value),
        units: Number(el.unitsCount.value),
        seed: state.seed,
        fire_seed: state.fireSeed,
      };
      const resp = await fetch("/api/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error("Benchmark failed");
      const data = await resp.json();

      const rowsHtml = data.results
        .map((r) => {
          const isBest = r.strategy === data.best_strategy;
          return (
            `<tr class="${isBest ? "bench-best" : ""}">` +
            `<td>${r.strategy}</td>` +
            `<td>${r.mean_burned_ha.toFixed(1)}</td>` +
            `<td>${r.mean_time_min.toFixed(0)}m</td>` +
            `<td>${r.mean_travel_km.toFixed(1)}</td>` +
            `</tr>`
          );
        })
        .join("");

      el.benchmarkContainer.innerHTML =
        `<table class="bench-table">` +
        `<thead><tr><th>Strategy</th><th>Burned ha</th><th>Time</th><th>Km</th></tr></thead>` +
        `<tbody>${rowsHtml}</tbody>` +
        `</table>` +
        `<p class="bench-summary">${data.summary}</p>`;
    } catch (err) {
      el.benchmarkContainer.innerHTML = `<p class="muted">Benchmark error: ${err.message}</p>`;
    } finally {
      el.btnBenchmark.disabled = false;
      el.btnBenchmark.textContent = "Run 12 Scenarios";
    }
  }

  function updateBlackoutUnitsOnMap(plan) {
    for (const marker of unitMarkers.values()) {
      map.removeLayer(marker);
    }
    unitMarkers.clear();
    if (!plan) return;
    for (const p of plan) {
      const xy = p.target_xy || [31, 31];
      const latlng = cellToLatLngBlackout(xy[0], xy[1]);
      const icon = L.divIcon({
        className: "",
        html: `<div class="unit-marker unit-ready" title="${p.reason}">${p.unit_id}</div>`,
        iconSize: [24, 24],
        iconAnchor: [12, 12],
      });
      const marker = L.marker(latlng, { icon, zIndexOffset: 500 }).addTo(map);
      unitMarkers.set(p.unit_id, marker);
    }
  }

  const BLACKOUT_TOUR_STEPS = [
    { scenario: "CAL01", cutoff: 18 },
    { scenario: "CAL01", cutoff: 30 },
    { scenario: "CAL01", cutoff: 42 },
    { scenario: "CAL01", cutoff: 54 },
    { scenario: "CAL01", cutoff: 66 },
    { scenario: "BLIND01", cutoff: 42 },
  ];
  const TOUR_STEP_MS = 6000;

  function setTourControlsState() {
    if (!el.btnBoTour) return;
    el.btnBoTour.disabled = state.tourRunning || !state.apiReachable;
    if (el.btnBoTourSkip) el.btnBoTourSkip.disabled = !state.tourRunning;
    if (el.btnBoTourStop) el.btnBoTourStop.disabled = !state.tourRunning;
  }

  function clearTourTimers() {
    if (state.tourTimer) {
      clearTimeout(state.tourTimer);
      state.tourTimer = null;
    }
    for (const tid of state.tourPulseTimers) {
      clearTimeout(tid);
    }
    state.tourPulseTimers = [];
  }

  function pulseAndScrollPanel(panelEl) {
    if (!panelEl) return;
    [el.boPanelState, el.boPanelReliability, el.boPanelConflicts].forEach(function (p) {
      if (p) p.classList.remove("panel-pulse");
    });
    void panelEl.offsetWidth;
    panelEl.classList.add("panel-pulse");
    if (typeof panelEl.scrollIntoView === "function") {
      panelEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function hideTourCaption() {
    if (el.tourCaptionBar) {
      el.tourCaptionBar.classList.add("hidden");
      el.tourCaptionBar.textContent = "";
    }
  }

  function setTourUnavailable(reason) {
    state.apiReachable = false;
    stopBlackoutTour(false);
    if (el.boTourStatus) {
      el.boTourStatus.className = "tour-status-error";
      el.boTourStatus.textContent = `Demo tour disabled: API unreachable (${reason}).`;
      el.boTourStatus.classList.remove("hidden");
    }
    if (el.tourCaptionBar) {
      el.tourCaptionBar.classList.remove("hidden");
      el.tourCaptionBar.textContent = `Demo tour unavailable: ${reason}`;
    }
    setTourControlsState();
  }

  function stopBlackoutTour(clearCaption = true) {
    state.tourToken += 1;
    state.tourRunning = false;
    clearTourTimers();
    [el.boPanelState, el.boPanelReliability, el.boPanelConflicts].forEach(function (p) {
      if (p) p.classList.remove("panel-pulse");
    });
    if (clearCaption) hideTourCaption();
    setTourControlsState();
  }

  async function runTourStep(idx, token) {
    if (!state.tourRunning || token !== state.tourToken) return;
    if (idx >= BLACKOUT_TOUR_STEPS.length) {
      state.tourRunning = false;
      clearTourTimers();
      if (el.tourCaptionBar) {
        el.tourCaptionBar.classList.remove("hidden");
        el.tourCaptionBar.textContent = "Demo tour finished (CAL01 steps 18→66, BLIND01 step 42).";
      }
      setTourControlsState();
      return;
    }

    state.tourStepIdx = idx;
    const step = BLACKOUT_TOUR_STEPS[idx];
    const total = BLACKOUT_TOUR_STEPS.length;

    el.boScenario.value = step.scenario;
    el.boCutoff.value = String(step.cutoff);
    if (el.tourCaptionBar) {
      el.tourCaptionBar.classList.remove("hidden");
      el.tourCaptionBar.textContent = `Tour ${idx + 1}/${total}: Loading ${step.scenario} · Step ${step.cutoff}...`;
    }

    const ok = await loadBlackoutCheckpoint();
    if (!ok || !state.tourRunning || token !== state.tourToken) return;

    fitMapToAOI(true);

    const bo = state.blackoutData;
    if (bo && el.tourCaptionBar) {
      const cov = bo.coverage_counts || {};
      const blackoutCells = Number(cov.blackout ?? 0);
      const observedCells = Number(cov.observed ?? 0);
      const conflictsCnt = Array.isArray(bo.conflicts) ? bo.conflicts.length : 0;
      const expBurn = Array.isArray(bo.p_burning_now)
        ? bo.p_burning_now.reduce((a, b) => a + b, 0)
        : 0;
      const expNew60 = Array.isArray(bo.p_new_60)
        ? bo.p_new_60.reduce((a, b) => a + b, 0)
        : 0;
      const sensorSummary = observedCells > 0
        ? `sensors ${observedCells} observed`
        : "no sensor coverage";

      el.tourCaptionBar.classList.remove("hidden");
      el.tourCaptionBar.textContent = "";
      const titleEl = document.createElement("strong");
      titleEl.textContent = `${bo.scenario_id} · Step ${bo.cutoff_step}`;
      el.tourCaptionBar.appendChild(titleEl);
      el.tourCaptionBar.appendChild(
        document.createTextNode(
          ` (${idx + 1}/${total}): ${sensorSummary}, ${blackoutCells} blackout cells, ` +
          `${conflictsCnt} conflicts · E[Burn] ${expBurn.toFixed(1)} ha, +60m ${expNew60.toFixed(1)} ha`
        )
      );
    }

    clearTourTimers();
    pulseAndScrollPanel(el.boPanelState);
    state.tourPulseTimers.push(setTimeout(function () {
      if (state.tourRunning && token === state.tourToken) {
        pulseAndScrollPanel(el.boPanelReliability);
      }
    }, 1850));
    state.tourPulseTimers.push(setTimeout(function () {
      if (state.tourRunning && token === state.tourToken) {
        pulseAndScrollPanel(el.boPanelConflicts);
      }
    }, 3700));

    state.tourTimer = setTimeout(function () {
      runTourStep(idx + 1, token);
    }, TOUR_STEP_MS);
  }

  function startBlackoutTour() {
    if (!state.apiReachable) return;
    if (state.mode !== "blackout") {
      switchMode("blackout");
    }
    stopBlackoutTour(false);
    if (el.boTourStatus) {
      el.boTourStatus.classList.add("hidden");
      el.boTourStatus.textContent = "";
    }
    state.tourRunning = true;
    state.tourStepIdx = 0;
    const token = state.tourToken;
    setTourControlsState();
    runTourStep(0, token);
  }

  function skipBlackoutTourStep() {
    if (!state.tourRunning) return;
    clearTourTimers();
    state.tourToken += 1;
    const token = state.tourToken;
    runTourStep(state.tourStepIdx + 1, token);
  }

  function renderBlackoutWindShiftBanner(ws) {
    if (!el.boWindShiftBanner || !el.boWindShiftText || !el.boWindShiftArrows) return;
    if (!ws || !ws.detected) {
      el.boWindShiftBanner.classList.add("hidden");
      el.boWindShiftText.textContent = "";
      el.boWindShiftArrows.textContent = "";
      return;
    }

    const fromDeg = Math.round(Number(ws.from_deg || 0));
    const toDeg = Math.round(Number(ws.to_deg || 0));
    el.boWindShiftText.textContent =
      `Wind shift detected: ${fromDeg} deg -> ${toDeg} deg (step ${ws.step_detected})`;
    el.boWindShiftBanner.classList.remove("hidden");

    // Draw old vs new direction arrow pair cleanly using SVG DOM elements
    const svg = el.boWindShiftArrows;
    const svgNs = "http://www.w3.org/2000/svg";
    svg.textContent = "";

    function addArrowDial(cx, cy, angleDeg, color, dashed) {
      const circle = document.createElementNS(svgNs, "circle");
      circle.setAttribute("cx", String(cx));
      circle.setAttribute("cy", String(cy));
      circle.setAttribute("r", "14");
      circle.setAttribute("fill", "none");
      circle.setAttribute("stroke", color);
      circle.setAttribute("stroke-width", "1.2");
      if (dashed) circle.setAttribute("stroke-dasharray", "3 2");
      svg.appendChild(circle);

      const g = document.createElementNS(svgNs, "g");
      g.setAttribute("transform", `rotate(${angleDeg} ${cx} ${cy})`);

      const shaft = document.createElementNS(svgNs, "line");
      shaft.setAttribute("x1", String(cx));
      shaft.setAttribute("y1", String(cy + 8));
      shaft.setAttribute("x2", String(cx));
      shaft.setAttribute("y2", String(cy - 7));
      shaft.setAttribute("stroke", color);
      shaft.setAttribute("stroke-width", "2.2");
      shaft.setAttribute("stroke-linecap", "round");
      g.appendChild(shaft);

      const head = document.createElementNS(svgNs, "polygon");
      head.setAttribute("points", `${cx},${cy - 11} ${cx - 4},${cy - 5} ${cx + 4},${cy - 5}`);
      head.setAttribute("fill", color);
      g.appendChild(head);

      svg.appendChild(g);
    }

    addArrowDial(20, 20, Number(ws.from_deg || 0), "#94a3b8", true);

    const arrowLabel = document.createElementNS(svgNs, "text");
    arrowLabel.setAttribute("x", "46");
    arrowLabel.setAttribute("y", "24");
    arrowLabel.setAttribute("text-anchor", "middle");
    arrowLabel.setAttribute("fill", "#fb923c");
    arrowLabel.setAttribute("font-size", "12");
    arrowLabel.setAttribute("font-weight", "700");
    arrowLabel.textContent = "->";
    svg.appendChild(arrowLabel);

    addArrowDial(72, 20, Number(ws.to_deg || 0), "#22d3ee", false);
  }

  async function loadBlackoutCheckpoint() {
    const scen = el.boScenario.value;
    const cutoff = Number(el.boCutoff.value);
    el.boBriefingBox.textContent = `Loading ${scen} @ step ${cutoff}...`;

    try {
      const resp = await fetch(`/api/blackout/checkpoint?scenario=${encodeURIComponent(scen)}&cutoff=${cutoff}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const bo = await resp.json();
      state.blackoutData = bo;
      state.apiReachable = true;
      if (el.boTourStatus && !state.tourRunning) {
        el.boTourStatus.classList.add("hidden");
        el.boTourStatus.textContent = "";
      }
      setTourControlsState();

      // Update ignition marker to C2015 in Cartesian Y-North coordinates
      if (ignitionMarker && bo.initial_ignition_xy) {
        ignitionMarker.setLatLng(cellToLatLngBlackout(bo.initial_ignition_xy[0], bo.initial_ignition_xy[1]));
      }

      const expBurn = bo.p_burning_now.reduce((a, b) => a + b, 0);
      const expNew60 = bo.p_new_60.reduce((a, b) => a + b, 0);
      el.boStatBurn.textContent = `${expBurn.toFixed(1)} ha`;
      el.boStatNew60.textContent = `${expNew60.toFixed(1)} ha`;
      el.boStatBlackout.textContent = `${bo.coverage_counts.blackout}`;
      el.boStatConflicts.textContent = `${bo.conflicts.length}`;
      el.boStatWind.textContent = `${Math.round(bo.wind_toward_deg)}° (${bo.wind_speed_ms.toFixed(1)}m/s)`;
      el.boStatPackets.textContent = `${bo.leakage_audit.thermal.packets_used}`;
      el.boLeakageBadge.textContent = `Max Avail: ${bo.leakage_audit.thermal.max_available_step_used} <= ${cutoff}`;

      renderBlackoutWindShiftBanner(bo.wind_shift);

      // "Why this decision?" briefing
      if (bo.decision_briefing) {
        const isAd = bo.decision_briefing.mode === "adaption_model";
        el.boBriefingMode.textContent = bo.decision_briefing.source_label || "Local Fallback";
        el.boBriefingMode.className = isAd ? "badge badge-ok" : "badge badge-info";
        el.boBriefingBox.textContent = bo.decision_briefing.briefing;
      }

      // Containment table + U1-U6 dispatch
      const comp = bo.containment.strategy_comparison || {};
      const rows = Object.entries(comp).map(([s, m]) => {
        const isBest = s === "smart_uncertainty";
        return `<tr class="${isBest ? "bench-best" : ""}"><td>${s}</td><td>${m.mean_total_burned_ha.toFixed(1)}</td><td>${m.mean_additional_burned_ha.toFixed(1)}</td><td>${m.mean_travel_km.toFixed(1)}</td></tr>`;
      }).join("");
      const planHtml = (bo.containment.initial_plan || [])
        .map((p) => `<div class="log-entry">${p.reason}</div>`)
        .join("");
      el.boContainmentBox.innerHTML =
        `<table class="bench-table"><thead><tr><th>Strategy</th><th>Total ha</th><th>+New ha</th><th>Km</th></tr></thead><tbody>${rows}</tbody></table>` +
        `<div class="dispatch-log">${planHtml}</div>`;

      // Source reliability panel
      el.boReliabilityBox.innerHTML = (bo.source_reliability || [])
        .map((s) => `<div class="log-entry"><b>${s.source_id}</b> (w=${s.weight.toFixed(2)}, r=${s.corr_burning.toFixed(2)}, delay=${s.mean_delay_steps}s, pkts=${s.packets_at_cutoff})<br/><span class="muted">${s.reason}</span></div>`)
        .join("");

      // Conflicts list
      el.boConflictsBox.innerHTML = (bo.conflicts && bo.conflicts.length)
        ? bo.conflicts.slice(0, 20).map((c) => `<div class="log-entry"><b>${c.cell_id} (${c.x},${c.y})</b> step=${c.event_step} · ${c.resolution}</div>`).join("")
        : '<p class="muted">No multi-source conflicts detected up to this cutoff.</p>';

      // Data-quality audit summary
      const qr = bo.quality_report || {};
      const ter = qr.terrain || {};
      const th = qr.thermal_packets || {};
      const wp = qr.weather_packets || {};
      el.boQualityBox.innerHTML =
        `Terrain: ${ter.raw_rows}->${ter.after_rows} cells (${ter.duplicate_rows_removed} dups, ${ter.elevation_ft_converted} ft->m, ${ter.fuel_density_sentinel_neg999} -999, ${ter.rock_cells_deduped} rock)<br/>` +
        `Thermal: ${th.raw_rows}->${th.after_valid_rows} valid (${th.duplicate_key_rows_removed} dups, ${th.missing_thermal_value_raw} NaN, ${th.sentinel_neg999_raw} -999)<br/>` +
        `Weather: ${wp.raw_rows}->${wp.after_dedup_rows} (${wp.duplicate_rows_removed} dups, ${wp.wind_from_deg_outside_0_360_raw} dir wrap)`;

      renderBlackoutCanvas();
      updateBlackoutUnitsOnMap(bo.containment.initial_plan);
      return true;
    } catch (err) {
      el.boBriefingBox.textContent = `Blackout API unreachable: ${err.message}`;
      setTourUnavailable(err.message);
      return false;
    }
  }

  function switchMode(newMode) {
    state.mode = newMode;
    stopPlayback();
    stopBlackoutTour(true);
    if (el.hoverHud) el.hoverHud.classList.remove("hud-visible");
    const isBo = newMode === "blackout";
    el.tabStandard.classList.toggle("active", !isBo);
    el.tabBlackout.classList.toggle("active", isBo);
    el.standardPanel.classList.toggle("hidden", isBo);
    el.blackoutPanel.classList.toggle("hidden", !isBo);

    if (isBo) {
      if (baseMarker) map.removeLayer(baseMarker);
      loadBlackoutCheckpoint();
    } else {
      if (baseMarker && !map.hasLayer(baseMarker)) baseMarker.addTo(map);
      if (ignitionMarker) ignitionMarker.setLatLng(cellToLatLng(state.ignition[0], state.ignition[1]));
      clearSimulation();
    }
    requestAnimationFrame(function () {
      fitMapToAOI(false);
    });
  }

  function wireControls() {
    if (el.drawerHandle && el.controlsDrawer) {
      el.drawerHandle.addEventListener("click", function () {
        const isOpen = el.controlsDrawer.classList.toggle("open");
        el.drawerHandle.setAttribute("aria-expanded", String(isOpen));
        if (el.drawerHandleLabel) {
          el.drawerHandleLabel.textContent = isOpen ? "Controls ▼" : "Controls ▲";
        }
      });
    }

    if (el.legendToggle && el.mapLegend) {
      el.legendToggle.addEventListener("click", function () {
        const isOpen = el.mapLegend.classList.toggle("open");
        el.legendToggle.setAttribute("aria-expanded", String(isOpen));
      });
    }

    if (el.hoverHud) {
      el.hoverHud.addEventListener("click", function () {
        el.hoverHud.classList.remove("hud-visible");
      });
    }

    let resizeTimer = null;
    function onViewportChange() {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        fitMapToAOI(false);
      }, 120);
    }
    window.addEventListener("resize", onViewportChange);
    window.addEventListener("orientationchange", onViewportChange);
    el.tabStandard.addEventListener("click", () => switchMode("standard"));
    el.tabBlackout.addEventListener("click", () => switchMode("blackout"));
    el.boScenario.addEventListener("change", loadBlackoutCheckpoint);
    el.boCutoff.addEventListener("change", loadBlackoutCheckpoint);
    el.boLayer.addEventListener("change", renderBlackoutCanvas);
    el.boShowHatch.addEventListener("change", renderBlackoutCanvas);
    el.boBasemap.addEventListener("change", function () {
      el.basemapSelect.value = el.boBasemap.value;
      applyBasemap(el.boBasemap.value);
    });
    if (el.btnBoTour) el.btnBoTour.addEventListener("click", startBlackoutTour);
    if (el.btnBoTourSkip) el.btnBoTourSkip.addEventListener("click", skipBlackoutTourStep);
    if (el.btnBoTourStop) el.btnBoTourStop.addEventListener("click", () => stopBlackoutTour(true));

    el.btnRun.addEventListener("click", runSimulationRequest);
    el.btnPause.addEventListener("click", stopPlayback);
    el.btnClear.addEventListener("click", clearSimulation);
    el.btnBenchmark.addEventListener("click", runBenchmarkRequest);

    el.scrubber.addEventListener("input", function () {
      stopPlayback();
      applyFrameAt(Number(el.scrubber.value));
    });

    el.speedSlider.addEventListener("input", function () {
      el.speedVal.textContent = `${el.speedSlider.value} steps/s`;
      if (state.playing) startPlayback();
    });

    el.windDeg.addEventListener("input", function () {
      const deg = Number(el.windDeg.value);
      const label = `${deg}° (${compassLabel(deg)})`;
      el.windDegVal.textContent = label;
      el.windIndicator.textContent = `Wind ${deg}° ${compassLabel(deg)}`;
    });

    el.windSpeed.addEventListener("input", function () {
      el.windSpeedVal.textContent = `${el.windSpeed.value} km/h`;
    });

    el.dryness.addEventListener("input", function () {
      el.drynessVal.textContent = el.dryness.value;
    });
    el.dryness.addEventListener("change", function () {
      loadGrid();
    });

    el.unitsCount.addEventListener("input", function () {
      el.unitsVal.textContent = el.unitsCount.value;
    });

    el.basemapSelect.addEventListener("change", function () {
      if (el.boBasemap) el.boBasemap.value = el.basemapSelect.value;
      applyBasemap(el.basemapSelect.value);
    });

    el.opacitySlider.addEventListener("input", function () {
      const val = Number(el.opacitySlider.value);
      el.opacityVal.textContent = `${val}%`;
      if (gridOverlay) gridOverlay.setOpacity(val / 100);
    });

    [el.toggleGridlines, el.toggleVeg, el.toggleRisk].forEach(function (chk) {
      chk.addEventListener("change", renderCanvasOverlay);
    });

    window.addEventListener("online", updateNetworkBadge);
    window.addEventListener("offline", updateNetworkBadge);
  }

  async function boot() {
    wireControls();
    updateNetworkBadge();
    await loadGrid();
  }

  boot().catch(function (err) {
    console.error(err);
    el.commanderBox.textContent = `Startup error: ${err.message}`;
  });
})();
