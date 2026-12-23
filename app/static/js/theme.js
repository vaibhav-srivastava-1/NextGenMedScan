(function () {
  var KEY = "medscan-theme";

  function resolved(mode) {
    if (mode === "dark" || mode === "light") {
      return mode;
    }
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function apply(mode) {
    if (mode !== "light" && mode !== "dark" && mode !== "auto") {
      mode = "auto";
    }
    document.documentElement.setAttribute("data-bs-theme", resolved(mode));
    document.documentElement.setAttribute("data-theme-choice", mode);
    try {
      localStorage.setItem(KEY, mode);
    } catch (error) {
      /* Private browsing can block storage. The choice still applies for this page. */
    }
    document.querySelectorAll("[data-theme]").forEach(function (button) {
      var on = button.getAttribute("data-theme") === mode;
      button.setAttribute("aria-pressed", on ? "true" : "false");
      button.classList.toggle("active", on);
    });
  }

  document.querySelectorAll("[data-theme]").forEach(function (button) {
    button.addEventListener("click", function () {
      apply(button.getAttribute("data-theme"));
    });
  });

  var saved = "auto";
  try {
    saved = localStorage.getItem(KEY) || "auto";
  } catch (error) {
    saved = "auto";
  }
  apply(saved);

  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () {
    var mode = document.documentElement.getAttribute("data-theme-choice") || "auto";
    if (mode === "auto") {
      apply("auto");
    }
  });
})();

/* Success messages (signed in, signed out) close themselves */
setTimeout(function () {
  document.querySelectorAll('.alert-success[role="status"]').forEach(function (box) { box.remove(); });
}, 3000);
