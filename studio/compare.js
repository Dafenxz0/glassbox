/* A/B decisions on the symbolic program. Never runs ONNX or upgrades a proof status. */
(() => {
  "use strict";

  function validate(values, domain) {
    const { lower_bounds: lo, upper_bounds: hi, feature_names: names } = domain;
    if (!Array.isArray(values) || values.length !== lo.length) {
      throw new Error("Enter exactly " + lo.length + " input values.");
    }
    return values.map((value, i) => {
      const n = typeof value === "number" ? value : typeof value === "string" && value.trim() !== "" ? Number(value) : NaN;
      if (!Number.isFinite(n) || n < lo[i] || n > hi[i]) {
        throw new Error((names?.[i] ?? "x" + i) + " must be between " + lo[i] + " and " + hi[i] + ".");
      }
      return n;
    });
  }

  function compare(a, b) {
    const left = a.guard_trace;
    const right = b.guard_trace;
    let shared = 0;
    while (shared < Math.min(left.length, right.length)) {
      const x = left[shared];
      const y = right[shared];
      if (x.expression !== y.expression || x.satisfied !== y.satisfied) break;
      shared++;
    }
    const x = left[shared];
    const y = right[shared];
    let split = null;
    if (x && y && x.expression === y.expression && x.satisfied !== y.satisfied) {
      const scale = Math.max(Math.abs(x.margin), Math.abs(y.margin));
      const weightA = Math.abs(x.margin) / scale;
      const weightB = Math.abs(y.margin) / scale;
      const t = weightA / (weightA + weightB);
      split = {
        index: shared,
        expression: x.expression,
        a: x,
        b: y,
        t: Number.isFinite(t) ? t : null,
        point: Number.isFinite(t) ? a.x.map((value, i) => (1 - t) * value + t * b.x[i]) : null,
      };
    }
    return { shared, split };
  }

  function decode(params, domain) {
    if (!params.has("compareA") || !params.has("compareB")) return null;
    try {
      return ["compareA", "compareB"].map(key => validate(params.get(key).split(","), domain));
    } catch {
      return null;
    }
  }

  function encode(url, pair) {
    const out = new URL(url);
    out.searchParams.delete("certificate");
    out.searchParams.set("compareA", pair[0].join(","));
    out.searchParams.set("compareB", pair[1].join(","));
    out.hash = "decision-compare";
    return out.href;
  }

  function suggestedPair(result, trace) {
    const domain = result.metadata.domain;
    const lo = domain.lower_bounds;
    const hi = domain.upper_bounds;
    const mid = lo.map((n, i) => 0.5 * n + 0.5 * hi[i]);
    const pool = [
      ...(result.sample_explanations || []).slice(0, 12).map(row => row.x),
      ...(result.counterexamples || []).slice(0, 8).map(row => row.x),
      lo, hi,
    ];
    const start = trace(mid);
    for (const point of pool) {
      let valid;
      try { valid = validate(point, domain); } catch { continue; }
      const end = trace(valid);
      if (end && start && compare(start, end).split) return [mid, valid];
    }
    return [lo, hi];
  }

  const fmt = n => !Number.isFinite(n) ? "—" : String(Number(n.toPrecision(6)));
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };

  function mount({ result, trace, getPoint, share }) {
    const panel = document.getElementById("decision-compare");
    if (!panel) return;
    const domain = result.metadata.domain;
    const form = panel.querySelector("form");
    const fields = panel.querySelector(".compare-fields");
    const output = panel.querySelector(".compare-output");
    const error = panel.querySelector(".compare-error");
    const copy = panel.querySelector(".compare-copy");
    const status = panel.querySelector(".compare-share-status");
    let pair = null;

    const raw = share ? decode(new URLSearchParams(location.search), domain) : null;
    const initial = raw || suggestedPair(result, trace);
    const inputRows = initial.map((values, side) => {
      const group = el("fieldset");
      group.append(el("legend", side === 0 ? "A · BASELINE" : "B · VARIANT"));
      const use = el("button", "Use traced input", "btn btn-sm btn-secondary compare-use");
      use.type = "button";
      group.append(use);
      const inputs = values.map((value, i) => {
        const label = el("label", null, "compare-field");
        label.append(el("span", domain.feature_names?.[i] ?? "x" + i));
        const input = el("input");
        input.type = "number";
        input.step = "any";
        input.min = String(domain.lower_bounds[i]);
        input.max = String(domain.upper_bounds[i]);
        input.required = true;
        input.value = String(value);
        label.append(input);
        group.append(label);
        return input;
      });
      use.addEventListener("click", () => {
        try {
          const values = validate(getPoint(), domain);
          values.forEach((value, i) => { inputs[i].value = String(value); });
          run();
        } catch {
          error.textContent = "Select a point in the decision trace first.";
        }
      });
      fields.append(group);
      return inputs;
    });

    function run() {
      error.textContent = "";
      status.textContent = "";
      output.replaceChildren();
      copy.disabled = true;
      pair = null;
      let inputs;
      try {
        inputs = inputRows.map((row, i) => {
          try { return validate(row.map(input => input.value), domain); }
          catch (err) { throw new Error((i === 0 ? "A: " : "B: ") + err.message); }
        });
      } catch (err) {
        error.textContent = err.message;
        return;
      }

      const [a, b] = inputs.map(trace);
      if (!a || !b) {
        error.textContent = "No program trace available for this run.";
        return;
      }

      const { shared, split } = compare(a, b);
      const heading = el("div", null, "compare-regimes");
      heading.append(el("span", "A · R" + a.regime_id), el("span", "B · R" + b.regime_id));
      output.append(heading);
      const decision = el("div", null, "compare-decision");
      decision.append(el("strong", split ? "First branch change · guard " + (split.index + 1) : "No guard changed sides"));
      decision.append(el("p", shared + " shared guard decision" + (shared === 1 ? "" : "s") + "."));
      if (split) {
        decision.append(el("code", split.expression));
        decision.append(el("p", "A: " + split.a.branch + " (" + fmt(split.a.margin) + ")  ·  B: " + split.b.branch + " (" + fmt(split.b.margin) + ")"));
        if (split.point) {
          const marker = el("progress");
          marker.max = 1;
          marker.value = split.t;
          marker.setAttribute("aria-label", "Position of the first guard boundary from A to B");
          decision.append(marker);
          const point = split.point.map((value, i) => (domain.feature_names?.[i] ?? "x" + i) + "=" + fmt(value)).join(", ");
          decision.append(el("p", "Boundary ≈ " + fmt(100 * split.t) + "% from A to B: " + point));
        }
      }
      output.append(decision);

      const table = el("table", null, "compare-values");
      table.append(el("caption", "Symbolic outputs (not ONNX inference)"));
      const header = el("tr");
      for (const label of ["Output", "A", "B", "B − A"]) {
        const th = el("th", label);
        th.scope = "col";
        header.append(th);
      }
      const thead = el("thead");
      thead.append(header);
      const tbody = el("tbody");
      a.program_output.forEach((value, i) => {
        const row = el("tr");
        const label = el("th", domain.output_names?.[i] ?? "y" + i);
        label.scope = "row";
        const bValue = b.program_output[i];
        row.append(label, el("td", fmt(value)), el("td", fmt(bValue)), el("td", fmt(bValue - value)));
        tbody.append(row);
      });
      table.append(thead, tbody);
      output.append(table);
      pair = inputs;
      copy.disabled = false;
    }

    // Replacing the result may change the domain entirely. Assign handlers rather
    // than accumulating them across runs.
    form.onsubmit = event => { event.preventDefault(); run(); };
    copy.hidden = !share;
    copy.onclick = async () => {
      if (!share || !pair) return;
      try {
        await navigator.clipboard.writeText(encode(location.href, pair));
        status.textContent = "Link copied. It includes both input vectors.";
      } catch {
        status.textContent = "Clipboard not available. The comparison remains local.";
      }
    };
    panel.hidden = false;
    run();
    if (raw && location.hash === "#decision-compare") {
      requestAnimationFrame(() => panel.scrollIntoView());
    }
  }

  function load(options) {
    document.getElementById("decision-compare")?.querySelector(".compare-fields")?.replaceChildren();
    mount(options);
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { validate, compare, encode, decode, suggestedPair, load };
  } else {
    window.GlassBoxCompare = { load };
  }
})();
