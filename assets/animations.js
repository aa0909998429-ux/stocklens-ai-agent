/*
 * StockLens page behaviour. Plain JavaScript, no libraries.
 *
 * Injected into <head> by app.py. Gradio renders its components after this
 * script runs, so everything waits for the elements to exist (see boot()).
 *
 *   - views:      the nav bar switches between pages (首頁 / 流程 / 分析 /
 *                 成果 / 報告); only the chosen section is shown. The choice is
 *                 kept in the URL hash, so Back/Forward and links work.
 *   - workflow:   a click-through stepper (rail buttons, previous / next)
 *   - reveals:    [data-reveal] fades/lifts in once, via IntersectionObserver
 *   - hero line:  a decorative, seeded line (illustration, not market data)
 *   - report tabs: "查看輸出" buttons in the pipeline open the matching tab
 *
 * Without JavaScript the page stays one long document with in-page anchors.
 * prefers-reduced-motion: no transitions, reveals shown at once.
 */
(function () {
  "use strict";

  var html = document.documentElement;
  html.classList.add("js");

  // Embedded in another page (the Hugging Face Space page frames the app and
  // grows the iframe to the content height). There, layout must not depend
  // on the viewport height, or each resize grows the page again.
  var embedded = (function () {
    try { return window.self !== window.top; } catch (e) { return true; }
  })();
  if (embedded) html.classList.add("sl-embedded");

  var reducedQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  var reduced = function () { return reducedQuery.matches; };

  var clamp = function (v, a, b) { return Math.min(b, Math.max(a, v)); };

  // ----------------------------------------------------------------- views
  // View name -> id of the section that holds it. The ids are the hrefs the
  // nav links carry for the no-JavaScript long page.
  var VIEWS = {
    home: "sl-top",
    workflow: "sl-workflow",
    workspace: "sl-workspace",
    results: "sl-results",
    reports: "sl-reports"
  };
  var currentView = null;

  function viewFromHash() {
    var key = (window.location.hash || "").replace(/^#/, "");
    if (VIEWS.hasOwnProperty(key)) return key;
    for (var name in VIEWS) {
      if (VIEWS.hasOwnProperty(name) && VIEWS[name] === key) return name;
    }
    return "home";
  }

  // Hide every section but the first view before Gradio paints anything.
  html.classList.add("sl-views");
  html.setAttribute("data-sl-view", viewFromHash());

  function syncNav() {
    var view = html.getAttribute("data-sl-view");
    document.querySelectorAll(".sl-nav__links a[data-view]").forEach(function (link) {
      if (link.getAttribute("data-view") === view) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
  }

  function scrollToTop() {
    window.scrollTo(0, 0);
    // Inside the Space page the scrolling happens in the parent document;
    // bring the top of the app into view there as well.
    if (embedded && document.body && document.body.scrollIntoView) {
      try { document.body.scrollIntoView({ block: "start" }); } catch (e) { /* ignore */ }
    }
  }

  function focusView(view) {
    var target = document.getElementById(VIEWS[view]);
    if (!target) return;
    if (!target.hasAttribute("tabindex")) target.setAttribute("tabindex", "-1");
    target.focus({ preventScroll: true });
  }

  function showView(view, options) {
    options = options || {};
    if (!VIEWS.hasOwnProperty(view)) view = "home";
    var changed = view !== currentView;
    currentView = view;
    html.setAttribute("data-sl-view", view);
    syncNav();
    if (options.push && changed) {
      try { window.history.pushState({ view: view }, "", "#" + view); } catch (e) { /* ignore */ }
    }
    if (!changed) return;
    if (options.scroll !== false) scrollToTop();
    if (options.focus) focusView(view);
    // Charts drawn while their page was hidden measured no width; let Plotly
    // re-measure now that the page is visible.
    requestAnimationFrame(function () { window.dispatchEvent(new Event("resize")); });
  }

  window.addEventListener("popstate", function () { showView(viewFromHash()); });
  window.addEventListener("hashchange", function () { showView(viewFromHash()); });

  // ------------------------------------------------------------------ dark
  // The theme is dark in both Gradio modes; the class keeps third-party
  // widgets (JSON viewer, file list) on their dark styles too.
  function keepDark() {
    if (!document.body) return;
    document.body.classList.add("dark");
    new MutationObserver(function () {
      if (!document.body.classList.contains("dark")) document.body.classList.add("dark");
    }).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  }

  // --------------------------------------------------------------- reveals
  var revealObserver = null;
  function watchReveals() {
    var targets = document.querySelectorAll("[data-reveal]:not(.is-in)");
    if (!("IntersectionObserver" in window) || reduced()) {
      targets.forEach(function (el) { el.classList.add("is-in"); });
      return;
    }
    if (!revealObserver) {
      revealObserver = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-in");
          revealObserver.unobserve(entry.target);
        });
      }, { rootMargin: "0px 0px -8% 0px" });
    }
    targets.forEach(function (el) { revealObserver.observe(el); });
  }

  // ------------------------------------------------------------ hero line
  // Seeded random walk so the decoration is identical on every load.
  function drawHeroLine() {
    var path = document.querySelector(".sl-hero__path");
    var area = document.querySelector(".sl-hero__area");
    if (!path || path.getAttribute("data-drawn")) return;
    var seed = 7;
    var rand = function () { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    var points = [];
    var y = 300;
    for (var i = 0; i <= 60; i++) {
      y += (rand() - 0.46) * 34;
      y = clamp(y, 90, 360);
      points.push([i * 20, y]);
    }
    var d = points.map(function (p, i) { return (i ? "L" : "M") + p[0] + " " + p[1].toFixed(1); }).join(" ");
    path.setAttribute("d", d);
    area.setAttribute("d", d + " L1200 420 L0 420 Z");
    path.setAttribute("data-drawn", "1");
  }

  // -------------------------------------------------------------- workflow
  var flow = null;
  var flowSteps = 5;
  var currentStep = -1;

  function setStep(i) {
    i = clamp(i, 0, flowSteps - 1);
    if (i === currentStep) return;
    currentStep = i;
    flow.setAttribute("data-step", String(i));
    flow.style.setProperty("--flow-p", (i / (flowSteps - 1)).toFixed(4));
    flow.querySelectorAll("[data-step-btn]").forEach(function (btn) {
      var n = Number(btn.getAttribute("data-step-btn"));
      if (n === i) btn.setAttribute("aria-current", "step");
      else btn.removeAttribute("aria-current");
      btn.classList.toggle("is-past", n < i);
    });
    flow.querySelectorAll("[data-card]").forEach(function (card) {
      card.setAttribute("aria-hidden", Number(card.getAttribute("data-card")) === i ? "false" : "true");
    });
    flow.querySelectorAll("[data-step-move]").forEach(function (btn) {
      var dir = Number(btn.getAttribute("data-step-move"));
      btn.disabled = (dir < 0 && i === 0) || (dir > 0 && i === flowSteps - 1);
    });
    var now = flow.querySelector(".sl-flow__now");
    if (now) now.textContent = "0" + (i + 1);
  }

  function initFlow() {
    flow = document.getElementById("sl-workflow");
    if (!flow || flow.getAttribute("data-ready")) return;
    flow.setAttribute("data-ready", "1");
    flow.classList.add("is-stepper");
    flow.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-step-btn]");
      if (btn) { setStep(Number(btn.getAttribute("data-step-btn"))); return; }
      var move = event.target.closest("[data-step-move]");
      if (move) setStep(currentStep + Number(move.getAttribute("data-step-move")));
    });
    // Arrow keys move between steps while a step button has focus.
    flow.addEventListener("keydown", function (event) {
      if (!event.target.closest("[data-step-btn]")) return;
      var delta = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      if (!delta) return;
      event.preventDefault();
      setStep(currentStep + delta);
      var active = flow.querySelector('[data-step-btn="' + currentStep + '"]');
      if (active) active.focus();
    });
    currentStep = -1;
    setStep(0);
    var stepper = flow;
    requestAnimationFrame(function () {
      requestAnimationFrame(function () { stepper.classList.add("is-ready"); });
    });
  }

  // ------------------------------------------------------------ navigation
  document.addEventListener("click", function (event) {
    var link = event.target.closest("a[data-view], button[data-go-view]");
    if (link) {
      event.preventDefault();
      var view = link.getAttribute("data-view") || link.getAttribute("data-go-view");
      showView(view, { push: true, focus: true });
      return;
    }
    var opener = event.target.closest("[data-open-tab]");
    if (opener) openReportTab(opener.getAttribute("data-open-tab"));
  });

  // Pipeline "查看輸出" -> the 報告 page, on the matching tab.
  var TAB_INDEX = { planner: 0, analyst: 1, critic: 2, report: 3 };
  function openReportTab(key) {
    showView("reports", { push: true, focus: true });
    var tabs = document.querySelectorAll('#sl-report-tabs [role="tab"]');
    var tab = tabs[TAB_INDEX[key]];
    if (tab) tab.click();
  }

  var nav = null;
  function renderNav() {
    if (!nav || !nav.isConnected) nav = document.getElementById("sl-nav");
    if (nav) nav.classList.toggle("is-scrolled", window.scrollY > 24);
  }

  var ticking = false;
  window.addEventListener("scroll", function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () { ticking = false; renderNav(); });
  }, { passive: true });

  // ------------------------------------------------------------------ boot
  function boot() {
    drawHeroLine();
    initFlow();
    watchReveals();
    syncNav();
    renderNav();
  }

  function start() {
    keepDark();
    showView(viewFromHash(), { scroll: false });
    boot();
    // Gradio mounts (and sometimes re-mounts) components after load.
    var pending = false;
    new MutationObserver(function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () { pending = false; boot(); });
    }).observe(document.body, { childList: true, subtree: true });
    // Safety net: if the observer never fired (old engine, odd embed),
    // show anything on screen rather than leave it blank.
    setTimeout(function () {
      document.querySelectorAll("[data-reveal]:not(.is-in)").forEach(function (el) {
        var rect = el.getBoundingClientRect();
        if (rect.height && rect.top < window.innerHeight) el.classList.add("is-in");
      });
    }, 3000);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
