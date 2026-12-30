// Exact probabilities for the four-position example in the User Guide.
document.addEventListener("DOMContentLoaded", () => {
    const demo = document.getElementById("tilt-demo");
    if (!demo) return;

    const byId = id => demo.querySelector("#tilt-" + id);
    const slider = byId("mean");
    const svg = byId("chart");
    const groups = Array.from({length: 5}, () => []);
    for (let n = 0; n < 16; n++) {
        const seq = n.toString(2).padStart(4, "0");
        const value = [...seq].reduce((sum, bit) => sum + Number(bit), 0);
        groups[value].push(seq);
    }

    // Each position has probability q of being 1, so the mean is 4q.
    // The odds q/(1-q) equal exp(beta) for this particular trait.
    function distribution(mu) {
        const q = mu / 4;
        const beta = Math.log(q / (1 - q));
        const per = groups.map((_, v) => q ** v * (1 - q) ** (4 - v));
        const mass = groups.map((seqs, v) => seqs.length * per[v]);
        // Sum -p log p over all sequences, grouping those with equal probability.
        const entropy = -mass.reduce((sum, total, v) => sum + total * Math.log(per[v]), 0);
        const mode = mass.indexOf(Math.max(...mass));
        return {mu, beta, per, mass, mode, entropy};
    }

    function percent(p) {
        return p < 0.0001 ? "<0.01%" : Number((100 * p).toFixed(2)) + "%";
    }

    let current, selected;
    let hovered = null, pinned = null;
    let followMode = true;

    function showSequence() {
        const seq = hovered || pinned;
        const marks = byId("marks");
        marks.replaceChildren();
        for (const button of byId("names").children) {
            button.classList.toggle("active", button.textContent === seq);
            button.setAttribute("aria-pressed", String(button.textContent === pinned));
        }
        if (!seq) return;
        for (const bar of svg.querySelectorAll('[data-sequence="' + seq + '"]')) {
            const box = bar.cloneNode(false);
            box.removeAttribute("data-sequence");
            box.setAttribute("class", "outline");
            marks.append(box);
        }
    }

    function sequenceButton(seq) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = seq;
        button.setAttribute("aria-label", "Locate sequence " + seq + " in both plots");
        const show = value => {
            hovered = value;
            showSequence();
        };
        button.onpointerenter = event => {
            if (event.pointerType === "mouse") show(seq);
        };
        button.onfocus = () => show(seq);
        button.onpointerleave = button.onblur = () => show(null);
        button.onclick = () => {
            pinned = pinned === seq ? null : seq;
            show(null);
        };
        return button;
    }

    function selectGroup(v) {
        if (selected !== v) {
            selected = v;
            hovered = pinned = null;
            byId("names").replaceChildren(...groups[v].map(sequenceButton));
        }
        for (const column of svg.querySelectorAll(".column")) {
            const chosen = Number(column.dataset.v) === v;
            column.setAttribute("aria-pressed", String(chosen));
            if (chosen) byId("shade").setAttribute("x", column.firstChild.getAttribute("x"));
        }
        const single = groups[v].length === 1 ? "1 sequence" : percent(current.per[v]) + " each";
        byId("totals").textContent = `φ = ${v}   ·   ${single}   ·   ${percent(current.mass[v])} total`;
        showSequence();
    }

    function draw(parent, tag, attrs) {
        const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
        parent.append(element);
        return element;
    }

    function render() {
        const w = svg.getBoundingClientRect().width;
        if (!w) return;
        current = distribution(Number(slider.value));
        const {mu, beta, per, mass, mode} = current;
        byId("target").value = mu.toFixed(2);
        byId("beta").value = beta.toFixed(2).replace("-", "−");
        byId("entropy").value = current.entropy.toFixed(2);

        // Up to six bars occupy each column. Stack them below at the same scale.
        const small = w < 520;
        const left = small ? 36 : 49, right = small ? 5 : 14;
        const dx = (w - left - right) / groups.length;
        const x = v => left + (v + 0.5) * dx;
        const gap = small ? 1.4 : 3, bw = (0.87 * dx - 5 * gap) / 6;
        const h = small ? 141 : 159, top = small ? 48 : 46;
        const bottom = top + h + (small ? 93 : 86), base = bottom + h;
        const fs = w < 350 ? 10 : small ? 11 : 13;
        svg.setAttribute("viewBox", [0, 0, w, base + 49].join(" "));
        svg.replaceChildren();

        function text(x, y, content, size, cls = "", anchor = "middle") {
            draw(svg, "text", {x, y, class: cls, "font-size": size, "text-anchor": anchor}).textContent = content;
        }
        function line(x1, y1, x2, y2, cls) {
            draw(svg, "line", {x1, y1, x2, y2, class: cls});
        }
        function axis(y, title) {
            text(small ? 9 : 14, y - 21, title, small ? 13 : 15, "heading", "start");
            for (let i = 0; i <= 4; i++) {
                const yy = y + h * (1 - i / 4);
                line(left, yy, w - right, yy, i ? "grid" : "axis");
                text(left - 5, yy + 4, i * 25 + "%", small ? 10 : 12, "tick", "end");
            }
            line(left, y, left, y + h, "axis");
        }
        draw(svg, "rect", {x: left, y: top, width: dx, height: base - top, class: "selected", id: "tilt-shade"});
        axis(top, "Probability per sequence");
        axis(bottom, small ? "Probability of trait value" : "Probability of each trait value");
        line(x(mu), bottom - 2, x(mu), base, "mean-line");
        draw(svg, "path", {d: `M${x(mu) - 4},${bottom - 9}h8l-4,7z`, fill: "#ac4b19"});
        line(w - right - (small ? 72 : 83), bottom - 25, w - right - (small ? 58 : 68), bottom - 25, "mean-line");
        text(w - right - 3, bottom - 21, "Mean " + mu.toFixed(2), small ? 11 : 13, "mean", "end");

        groups.forEach((seqs, v) => {
            const n = seqs.length, height = per[v] * h;
            const count = n === 1 ? "1 sequence" : n + " sequences";
            text(x(v), top + h + 22, small ? "×" + n : count, small ? 12 : 13, "count");
            text(x(v), base + 17, v, small ? 12 : 14);
            seqs.forEach((seq, j) => {
                const xx = x(v) + (j - (n - 1) / 2) * (bw + gap);
                const bar = {class: "bar", width: bw, height, "data-sequence": seq};
                draw(svg, "rect", {...bar, x: xx - bw / 2, y: top + h - height});
                draw(svg, "rect", {...bar, x: x(v) - bw / 2, y: base - (j + 1) * height});
                if (j && height > 1.7) {
                    line(x(v) - bw / 2, base - j * height, x(v) + bw / 2, base - j * height, "divide");
                }
            });
            text(x(v), top + h - height - 6, percent(per[v]), fs, "result");
            text(x(v), base - n * height - 6, percent(mass[v]), fs, "result");
        });

        draw(svg, "g", {id: "tilt-marks"});
        text((w + left - right) / 2, base + 37, "Trait value, φ", small ? 13 : 14, "heading");
        groups.forEach((seqs, v) => {
            const count = seqs.length === 1 ? "1 sequence" : seqs.length + " sequences";
            const probability = percent(mass[v]).replace("<", "less than ");
            const column = draw(svg, "g", {
                class: "column", "data-v": v, tabindex: 0, role: "button",
                "aria-label": `Trait ${v}, ${count}, probability ${probability}`
            });
            draw(column, "rect", {x: x(v) - dx / 2, y: top - 7, width: dx, height: base - top + 27, class: "hit"});
            column.onclick = () => {
                followMode = false;
                selectGroup(v);
            };
            column.onkeydown = event => {
                if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    column.onclick();
                }
            };
        });
        selectGroup(followMode && !pinned ? mode : selected);
    }

    slider.addEventListener("input", render);
    byId("reset").onclick = () => {
        slider.value = slider.defaultValue;
        hovered = pinned = null;
        followMode = true;
        render();
    };
    byId("interactive").hidden = false;
    render();
    byId("fallback").hidden = true;
    window.addEventListener("resize", render);
});
