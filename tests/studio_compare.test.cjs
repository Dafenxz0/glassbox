const assert = require("node:assert/strict");
const test = require("node:test");
const { validate, compare, encode, decode, suggestedPair } = require("../studio/compare.js");

const domain = { lower_bounds: [-1, -3], upper_bounds: [1, 3], feature_names: ["x", "y"] };
const guard = (expression, margin, satisfied) =>
  ({ expression, margin, satisfied, branch: satisfied ? "true" : "false" });
const trace = (x, guard_trace) => ({ x, guard_trace });

test("accepts finite numeric strings and inclusive endpoints", () => {
  assert.deepEqual(validate(["-1", "3"], domain), [-1, 3]);
});

test("rejects invalid numbers, missing coordinates and values outside the domain", () => {
  for (const invalid of [[-1.00001, 2], [0, " "], [0, "not a number"], [0, Infinity], [1], [1, 0, 0], [1, null]]) {
    assert.throws(() => validate(invalid, domain));
  }
});

test("locates the first different guard and interpolates its boundary", () => {
  const prior = guard("y <= 5", -5, true);
  const a = trace([-1, 0], [prior, guard("x + 0.5 <= 0", -0.5, true)]);
  const b = trace([1, 2], [prior, guard("x + 0.5 <= 0", 1.5, false)]);
  const diff = compare(a, b);
  assert.equal(diff.shared, 1);
  assert.equal(diff.split.index, 1);
  assert.equal(diff.split.t, 0.25);
  assert.deepEqual(diff.split.point, [-0.5, 0.5]);
});

test("handles a boundary at an endpoint, including strict guards", () => {
  const a = trace([0, 0], [guard("x < 0", 0, false)]);
  const b = trace([-1, 0], [guard("x < 0", -1, true)]);
  const { split } = compare(a, b);
  assert.equal(split.t, 0);
  assert.deepEqual(split.point, [0, 0]);
});

test("identical paths and constant programs have no boundary", () => {
  const a = trace([-1, 0], [guard("x <= 0", -1, true)]);
  const b = trace([-0.5, 0], [guard("x <= 0", -0.5, true)]);
  assert.deepEqual(compare(a, b), { shared: 1, split: null });
  assert.deepEqual(compare(trace([0, 0], []), trace([1, 2], [])), { shared: 0, split: null });
});

test("links round-trip signed and small coordinates without replacing the selected model", () => {
  const pair = [[-0.123456789, 0.00000032], [1, 3]];
  const url = new URL(encode("https://example.test/studio/?model=cartpole&certificate=1", pair));
  assert.equal(url.searchParams.get("model"), "cartpole");
  assert.equal(url.searchParams.has("certificate"), false);
  assert.equal(url.hash, "#decision-compare");
  assert.deepEqual(decode(url.searchParams, domain), pair);
  assert.equal(decode(new URLSearchParams("compareA=-1,0&compareB=2,0"), domain), null);
  assert.equal(decode(new URLSearchParams("compareA=-1,0"), domain), null);
});

test("suggestions skip bad witnesses and pick a divergent in-domain pair", () => {
  const result = { metadata: { domain }, counterexamples: [{ x: [20, 0] }, { x: [1, 0] }] };
  const getter = x => trace(x, [guard("x <= 0", x[0], x[0] <= 0)]);
  assert.deepEqual(suggestedPair(result, getter), [[0, 0], [1, 0]]);
});
