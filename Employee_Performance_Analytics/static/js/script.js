/**
 * Employee Performance Analytics – Frontend JavaScript
 */

document.addEventListener("DOMContentLoaded", () => {

    // ── Smooth scroll to form on hero click ───────────────────────
    const hero = document.querySelector(".hero");
    if (hero) {
        hero.style.cursor = "pointer";
        hero.addEventListener("click", () => {
            document.querySelector(".prediction-form")?.scrollIntoView({ behavior: "smooth" });
        });
    }

    // ── Form validation enhancement ───────────────────────────────
    const form = document.getElementById("predictionForm");
    if (form) {
        form.addEventListener("submit", (e) => {
            const btn = document.getElementById("predictBtn");
            btn.innerHTML = "⏳ Predicting...";
            btn.disabled = true;
            btn.style.opacity = "0.7";
        });
    }

    // ── Auto-update salary based on role & experience ─────────────
    const roleSelect = document.getElementById("job_role");
    const expInput = document.getElementById("years_experience");
    const salaryInput = document.getElementById("salary");

    function suggestSalary() {
        if (!roleSelect || !expInput || !salaryInput) return;
        const base = {
            "Junior": 40000, "Mid-Level": 65000, "Senior": 95000,
            "Lead": 120000, "Manager": 140000, "Director": 180000
        };
        const role = roleSelect.value;
        const exp = parseInt(expInput.value) || 0;
        const suggested = (base[role] || 75000) + exp * 2500;
        salaryInput.placeholder = `Suggested: ~$${suggested.toLocaleString()}`;
    }

    if (roleSelect) { roleSelect.addEventListener("change", suggestSalary); }
    if (expInput)   { expInput.addEventListener("input", suggestSalary); }
    suggestSalary();

    // ── Animate probability bars on result page ───────────────────
    const probBars = document.querySelectorAll(".prob-bar");
    probBars.forEach(bar => {
        const width = bar.style.width;
        bar.style.width = "0%";
        setTimeout(() => { bar.style.width = width; }, 200);
    });

    // ── Navbar active state sync ──────────────────────────────────
    const currentPath = window.location.pathname;
    document.querySelectorAll(".nav-links a").forEach(link => {
        const href = link.getAttribute("href");
        link.classList.toggle("active", href === currentPath);
    });
});
