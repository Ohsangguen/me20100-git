/* Command-line entry for the JavaScript engine (used by tests/test_web_engine.py).
   stdin: JSON {"trajectory": {"kind", "speed", "duration", "seed", "min_duration"} | {"csv": "...text..."},
                "config": {strategy, dt, servoTau, perception, latency, cameraFps, ...}, "q0": [..] | null}
   stdout: JSON {"times", "error_deg", "q_act", "q_cmd", "in_view", "saturated", "lost", "acquiring", "metrics", "success"}
   Also: node engine_cli.js selftest  -> analytic vs numeric Jacobians at random q. */
"use strict";
const FT = require("./engine.js");

function selftest() {
  const robot = new FT.Robot();
  const rng = FT.makeRng(7);
  let worst = 0;
  for (let k = 0; k < 20; k++) {
    const q = robot.lower.map((lo, i) => rng.uniform(lo, robot.upper[i]));
    const p = [rng.uniform(0.35, 1.5), rng.uniform(-1, 1), rng.uniform(0.1, 0.9)];
    const A = robot.taskJacobian(q, p), N = robot.numericTaskJacobian(q, p);
    for (let r = 0; r < 2; r++) for (let i = 0; i < robot.n; i++) worst = Math.max(worst, Math.abs(A[r][i] - N[r][i]));
  }
  console.log(JSON.stringify({ max_jacobian_difference: worst }));
}

function run(input) {
  const tj = input.trajectory;
  let tr = tj.csv !== undefined ? FT.trajectories.fromCsvText(tj.csv)
    : FT.trajectories.preset(tj.kind, tj.speed, tj.duration, tj.seed);
  if (tj.min_duration) tr = FT.trajectories.extend(tr, tj.min_duration);
  const cfg = FT.makeConfig(input.config || {});
  const rec = FT.simulate(tr, cfg, null, input.q0 || null);
  const m = FT.metrics(rec);
  console.log(JSON.stringify({ times: rec.times, error_deg: rec.errorDeg, q_act: rec.qAct, q_cmd: rec.qCmd,
    in_view: rec.inView, saturated: rec.saturated, lost: rec.lost, acquiring: rec.acquiring, metrics: m,
    success: FT.isSuccess(m), duration: tr.duration, max_speed: tr.maxSpeed() }));
}

if (process.argv[2] === "selftest") selftest();
else {
  let data = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (c) => { data += c; });
  process.stdin.on("end", () => run(JSON.parse(data)));
}
