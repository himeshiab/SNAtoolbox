window.addEventListener("DOMContentLoaded", () => {
  const privacyRange = document.querySelector("[data-privacy-range]");
  const privacyLabel = document.querySelector("[data-privacy-label]");
  const privacyLevels = ["Names", "Initials", "Hashed"];
  if (privacyRange && privacyLabel) {
    const updatePrivacy = () => {
      const idx = parseInt(privacyRange.value, 10) || 0;
      const label = privacyLevels[idx] ?? privacyLevels[0];
      privacyLabel.textContent = label;
      privacyLabel.dataset.level = label.toLowerCase().replace(/[^a-z0-9]+/g, "-");
    };
    privacyRange.addEventListener("input", updatePrivacy);
    updatePrivacy();
  }

  const moduleButtons = document.querySelectorAll(".admin-trigger[data-module]");
  const cliStatus = document.querySelector("[data-cli-status]");
  const cliLog = document.querySelector("[data-cli-log]");
  const cliPreview = document.querySelector("[data-cli-preview]");
  let activeModule = null;

  const setStatus = (text, state) => {
    if (!cliStatus) return;
    cliStatus.textContent = text;
    cliStatus.dataset.state = state || "";
  };

  const resetPreview = (message) => {
    if (!cliPreview) return;
    cliPreview.innerHTML = message
      ? `<p class="muted">${message}</p>`
      : "<p class=\"muted\">Select a module above to view its output.</p>";
  };

  if (moduleButtons.length) {
    moduleButtons.forEach((button) => {
      button.addEventListener("click", async () => {
        const moduleKey = button.dataset.module;
        if (!moduleKey) {
          return;
        }

        if (activeModule && activeModule !== moduleKey) {
          setStatus("Please wait for the current module to finish.", "waiting");
          return;
        }

        activeModule = moduleKey;
        const label = button.dataset.label || "Module";
        setStatus(`Running ${label} — please wait`, "running");
        if (cliLog) cliLog.textContent = "";
        resetPreview("Running module…");

        moduleButtons.forEach((btn) => {
          if (btn !== button) {
            btn.disabled = true;
            btn.classList.add("is-disabled");
          }
        });
        button.disabled = true;
        button.classList.add("is-running");

        try {
          const response = await fetch("/api/run_module", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ module: moduleKey })
          });

          if (!response.ok) {
            throw new Error(await response.text() || `Request failed (${response.status})`);
          }

          const payload = await response.json();
          const completedState = payload.ok ? "completed" : "warning";
          setStatus(payload.ok ? `Completed ${label}` : `Completed with notices`, completedState);

          if (cliPreview) {
            if (payload.preview_html) {
              cliPreview.innerHTML = payload.preview_html;
            } else {
              resetPreview(payload.ok ? "Module completed. No preview generated." : "Module not yet connected to preview output.");
            }
          }

          if (cliLog) {
            cliLog.textContent = payload.log || "Module finished without log output.";
          }
        } catch (error) {
          setStatus("Module failed", "error");
          resetPreview("Module execution failed. See log for details.");
          if (cliLog) {
            cliLog.textContent = String(error);
          }
        } finally {
          activeModule = null;
          moduleButtons.forEach((btn) => {
            btn.disabled = false;
            btn.classList.remove("is-disabled", "is-running");
          });
        }
      });
    });
  }

  const bodyEl = document.body;
  let activeModal = null;
  let activeModalTrigger = null;

  const openModal = (modal, trigger) => {
    if (!modal) return;
    if (activeModal && activeModal !== modal) {
      closeModal(activeModal);
    }
    activeModal = modal;
    activeModalTrigger = trigger || null;
    modal.classList.add("is-open");
    modal.setAttribute("aria-hidden", "false");
    if (bodyEl) {
      bodyEl.classList.add("modal-open");
    }
    const focusTarget =
      modal.querySelector("[data-modal-close]") ||
      modal.querySelector("button, [href], input, select, textarea, [tabindex]:not([tabindex='-1'])");
    if (focusTarget) {
      focusTarget.focus();
    } else {
      modal.focus();
    }
  };

  const closeModal = (modal) => {
    if (!modal) return;
    modal.classList.remove("is-open");
    modal.setAttribute("aria-hidden", "true");
    if (bodyEl) {
      bodyEl.classList.remove("modal-open");
    }
    if (activeModal === modal && activeModalTrigger) {
      activeModalTrigger.focus();
    }
    if (activeModal === modal) {
      activeModal = null;
      activeModalTrigger = null;
    }
  };

  document.querySelectorAll(".modal").forEach((modal) => {
    modal.addEventListener("click", (event) => {
      if (event.target === modal) {
        closeModal(modal);
      }
    });
    modal.querySelectorAll("[data-modal-close]").forEach((btn) => {
      btn.addEventListener("click", () => closeModal(modal));
    });
  });

  document.querySelectorAll(".modal-trigger[data-modal-target]").forEach((trigger) => {
    const targetSelector = trigger.dataset.modalTarget;
    if (!targetSelector) return;
    const modal = document.querySelector(targetSelector);
    if (!modal) return;

    const handleOpen = (event) => {
      if (event) {
        event.preventDefault();
      }
      openModal(modal, trigger);
    };

    trigger.addEventListener("click", handleOpen);
    trigger.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        handleOpen();
      }
    });
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && activeModal) {
      closeModal(activeModal);
    }
  });

});
