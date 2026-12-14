/*
 * StockLens page motion. Plain JavaScript, no libraries.
 *
 * Injected into <head> by app.py. Gradio renders its components after this
 * script runs, so everything waits for the elements to exist (see boot()).
 *
 *   - reveals:    [data-reveal] fades/lifts in once, via IntersectionObserver
 *   - hero line:  a decorative, seeded line (illustration, not market data)
 *   - workflow:   one rAF-throttled scroll handler maps the pinned section's
 *                 progress to the active step (engine + drawn-path patterns)
 *   - navigation: smooth in-page links that also move keyboard focus
 *   - report tabs: "查看輸出" buttons in the pipeline open the matching tab
 *
 * prefers-reduced-motion: no smooth scrolling, no ambient loops, reveals shown
 * at once. The workflow still follows the scrollbar, without transitions.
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
  var range = function (v, a, b) { return clamp((v - a) / (b - a), 0, 1); };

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
  var flowWindow = [0.04, 0.96]; // a little scroll to arrive and to leave
  var currentStep = -1;

  // Sticky stops working under an ancestor that clips or scrolls. Gradio's
  // wrappers occasionally set overflow; relax it on this section's ancestors.
  function releaseAncestors(el) {
    for (var node = el.parentElement; node && node !== document.body; node = node.parentElement) {
      var cs = getComputedStyle(node);
      if (/(hidden|auto|scroll)/.test(cs.overflow + cs.overflowX + cs.overflowY)) {
        node.style.overflow = "visible";
      }
    }
  }

  // In an iframe the host may grow to the page height, so the viewport is the
  // whole page and pinning makes no sense (and a 480svh section would feed
  // the resize loop); fall back to the static list.
  function canPin() {
    if (embedded) return false;
    var screenH = (window.screen && window.screen.height) || 1000;
    return window.innerHeight < screenH * 1.6 && CSS.supports("position", "sticky");
  }

  function setStep(i) {
    if (i === currentStep) return;
    currentStep = i;
    flow.setAttribute("data-step", String(i));
    flow.querySelectorAll("[data-step-btn]").forEach(function (btn) {
      var n = Number(btn.getAttribute("data-step-btn"));
      if (n === i) btn.setAttribute("aria-current", "step");
      else btn.removeAttribute("aria-current");
      btn.classList.toggle("is-past", n < i);
    });
    flow.querySelectorAll("[data-card]").forEach(function (card) {
      card.setAttribute("aria-hidden", Number(card.getAttribute("data-card")) === i ? "false" : "true");
    });
    var now = flow.querySelector(".sl-flow__now");
    if (now) now.textContent = "0" + (i + 1);
  }

  function flowProgress() {
    var rect = flow.getBoundingClientRect();
    var vh = window.innerHeight;
    return { p: clamp(-rect.top / Math.max(1, rect.height - vh), 0, 1), rect: rect, vh: vh };
  }

  function renderFlow() {
    if (!flow || !flow.classList.contains("is-pinned")) return;
    var st = flowProgress();
    if (st.rect.bottom < 0 || st.rect.top > st.vh) return;
    var u = range(st.p, flowWindow[0], flowWindow[1]);
    flow.style.setProperty("--flow-p", u.toFixed(4));
    setStep(Math.min(flowSteps - 1, Math.floor(u * flowSteps)));
  }

  function scrollToStep(i) {
    if (flow.classList.contains("is-pinned")) {
      var st = flowProgress();
      var span = st.rect.height - st.vh;
      var u = flowWindow[0] + ((i + 0.5) / flowSteps) * (flowWindow[1] - flowWindow[0]);
      var top = window.scrollY + st.rect.top + u * span;
      window.scrollTo({ top: top, behavior: reduced() ? "auto" : "smooth" });
    } else {
      var card = flow.querySelector('[data-card="' + i + '"]');
      if (card) card.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "center" });
    }
  }

  function initFlow() {
    flow = document.getElementById("sl-workflow");
    if (!flow || flow.getAttribute("data-ready")) return;
    flow.setAttribute("data-ready", "1");
    releaseAncestors(flow);
    if (canPin()) flow.classList.add("is-pinned");
    flow.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-step-btn]");
      if (btn) scrollToStep(Number(btn.getAttribute("data-step-btn")));
    });
    currentStep = -1;
    if (flow.classList.contains("is-pinned")) setStep(0);
    renderFlow();
  }

  // ------------------------------------------------------------ navigation
  function scrollToTarget(id) {
    var target = document.getElementById(id);
    if (!target) return;
    target.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" });
    // Move keyboard focus with the view, without a second jump.
    if (!target.hasAttribute("tabindex")) target.setAttribute("tabindex", "-1");
    target.focus({ preventScroll: true });
  }

  document.addEventListener("click", function (event) {
    var link = event.target.closest("a[data-scroll]");
    if (link) {
      var hash = link.getAttribute("href") || "";
      if (hash.charAt(0) === "#") {
        event.preventDefault();
        scrollToTarget(hash.slice(1));
      }
      return;
    }
    var opener = event.target.closest("[data-open-tab]");
    if (opener) openReportTab(opener.getAttribute("data-open-tab"));
  });

  // Pipeline "查看輸出" -> matching report tab.
  var TAB_INDEX = { planner: 0, analyst: 1, critic: 2, report: 3 };
  function openReportTab(key) {
    var tabs = document.querySelectorAll('#sl-report-tabs [role="tab"]');
    var tab = tabs[TAB_INDEX[key]];
    if (tab) tab.click();
    scrollToTarget("sl-reports");
  }

  var nav = null;
  function renderNav() {
    if (!nav) nav = document.getElementById("sl-nav");
    if (nav) nav.classList.toggle("is-scrolled", window.scrollY > 24);
  }

  // ------------------------------------------------------------------ loop
  // One rAF-throttled handler for everything the scroll drives.
  var ticking = false;
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      renderNav();
      renderFlow();
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll, { passive: true });

  // ------------------------------------------------------------------ boot
  function boot() {
    drawHeroLine();
    initFlow();
    watchReveals();
    renderNav();
  }

  function start() {
    keepDark();
    boot();
    // Gradio mounts (and sometimes re-mounts) components after load.
    var pending = false;
    new MutationObserver(function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () { pending = false; boot(); });
    }).observe(document.body, { childList: true, subtree: true });
    // Safety net: if the observer never fired (old engine, odd embed),
    // show anything already scrolled past rather than leave it blank.
    setTimeout(function () {
      document.querySelectorAll("[data-reveal]:not(.is-in)").forEach(function (el) {
        if (el.getBoundingClientRect().top < window.innerHeight) el.classList.add("is-in");
      });
    }, 3000);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
