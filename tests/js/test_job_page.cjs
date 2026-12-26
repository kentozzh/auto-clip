const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

function strategyScript() {
  return fs.readFileSync(path.join(__dirname, "../../src/auto_clip/static/strategy.js"), "utf8");
}

test("strategy and delivery labels reflect the frozen pipeline rather than the request alone", () => {
  const view = vm.runInNewContext(strategyScript() + "; strategyView;");
  assert.equal(view.label({}), "原方案");
  assert.match(view.details({outcome: "enhanced", story: {motion_windows: 2, motion_releases: 1, voice_joins: 2}}),
    /核对原片运动区间 2 处.*保留动作声尾 1 处.*按原声调整对白剪口 2 处/);
  assert.match(view.details({delivered_segment_count: 12, outcome: "enhanced",
    story: {multimodal_peaks: 1, explained_reactions: 3}}), /成片共 12 段.*高潮 1 段.*反应 3 组/);
  assert.doesNotMatch(view.details({delivered_segment_count: 5, outcome: "fallback",
    story: {multimodal_peaks: 1}}), /多模态/);
  assert.equal(view.label({editing_strategy: "enhanced", pipeline: "output-first-1"}), "旧版提示词实验");
  const job = {pipeline: "enhanced-1", editing_strategy: "enhanced", status: "succeeded"};
  assert.equal(view.label(job), "新方案（实验）");
  assert.equal(view.delivery(job), "");
  job.enhancement = {outcome: "base", reason: "no_gain", mode: "model"};
  assert.match(view.delivery(job), /基础成片.*未发现/);
  job.enhancement.fallback_reason = "recovery_used";
  assert.match(view.delivery(job), /采用基础成片.*恢复机会/);
  job.enhancement = {outcome: "fallback", reason: "links", fallback_reason: "technical_failed"};
  assert.match(view.delivery(job), /回退.*技术检查/);
  assert.doesNotMatch(view.delivery(job), /因果/);
  job.enhancement.fallback_reason = "event_mismatch";
  assert.match(view.delivery(job), /回退.*与原片不符/);
  const details = view.details({excluded_visual_count: 3, event_review: "matched", event_count: 7});
  assert.match(details, /隔离.*3 条.*通过 7 处/);
  job.enhancement = {outcome: "enhanced", reason: "episode_coverage"};
  const story = {complete_chains: 3, chain_count: 4, supported_ending: true};
  assert.match(view.details({story, outcome: "enhanced"}), /关联对白 3\/4 组.*前文铺垫/);
  assert.doesNotMatch(view.details({story, outcome: "fallback"}), /关联对白|铺垫/);
  const pacing = {...story, adjusted_joins: 6, restored_lines: 4};
  assert.match(view.details({story: pacing, outcome: "enhanced"}), /原片过渡 6 处.*上下文对白 4 句/);
  assert.doesNotMatch(view.details({story: pacing, outcome: "fallback"}), /原片过渡|上下文对白/);
  assert.match(view.delivery(job), /补入跨集剧情/);
  assert.match(view.details({confirmed_dialogue_count: 15, input_episode_count: 4,
    base_episode_count: 2, delivered_episode_count: 4}), /核实对白位置 15 处.*4\/4 集.*基础剪辑 2 集/);
  job.status = "running";
  assert.equal(view.delivery(job), "");
});

test("narrative counts describe only effective changes in an enhanced delivery", () => {
  const view = vm.runInNewContext(strategyScript() + "; strategyView;");
  const details = (story, outcome = "enhanced") => view.details({outcome, story});
  const changes = {semantic_bridges: 2, state_bridges: 3, climax_joins: 4};
  assert.match(details(changes), /补接跨场景情节 2 组.*补接人物状态转折 3 组.*按高潮节奏调整剪口 4 处/);
  for (const outcome of ["base", "fallback"]) {
    assert.equal(details(changes, outcome), details(undefined, outcome));
  }
  const previous = {adjusted_joins: 1};
  assert.equal(details({...previous, semantic_bridges: 0, state_bridges: 0, climax_joins: 0}),
    details(previous));
  assert.equal(details({...previous, semantic_bridges: "2", state_bridges: -1, climax_joins: 1.5}),
    details(previous));
  assert.equal(details({semantic_bridges: 0, state_bridges: 1}), "本地规则 · 补接人物状态转折 1 组");
});

test("enhanced story details separate name cues, restored scenes and conflict peaks", () => {
  const view = vm.runInNewContext(strategyScript() + "; strategyView;");
  const details = (story, outcome = "enhanced") => view.details({outcome, story});
  const story = {completed_scenes: 1, identity_tracks: 2, peak_groups: 3};
  assert.match(details(story), /补全语音前文 1 场.*跨场景核实姓名线索 2 条.*识别冲突高潮 3 段/);
  for (const outcome of ["base", "fallback"]) {
    assert.equal(details(story, outcome), details(undefined, outcome));
  }
  for (const invalid of [0, -1, 1.5, "2", true, null]) {
    assert.equal(details({completed_scenes: invalid, identity_tracks: invalid, peak_groups: invalid}),
      details(undefined));
  }
  assert.equal(details({identity_tracks: 2}), "本地规则 · 跨场景核实姓名线索 2 条");
});

test("late queued response cannot erase a succeeded job and its downloads", async () => {
  const html = fs.readFileSync(
    path.join(__dirname, "../../src/auto_clip/templates/job.html"), "utf8"
  );
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) {
      elements.set(id, {
        textContent: "",
        children: [],
        replaceChildren() { this.children = []; },
        append(child) { this.children.push(child); }
      });
    }
    return elements.get(id);
  };
  const pending = [];
  let interval;
  let stopped = false;
  const context = vm.createContext({
    document: {
      querySelector: () => ({dataset: {jobId: "test-job"}}),
      getElementById: element,
      createElement: () => ({})
    },
    fetch: () => new Promise((resolve) => pending.push(resolve)),
    setInterval: (callback) => { interval = callback; return 1; },
    clearInterval: () => { stopped = true; },
    encodeURIComponent
  });
  vm.runInContext(strategyScript(), context);
  vm.runInContext(script, context);
  interval();
  assert.equal(pending.length, 2);
  const reply = (status, artifacts = [], actual_duration_ms = null) => ({
    ok: true,
    json: async () => ({status, current_stage: status, reason: null, artifacts, actual_duration_ms,
      ...(status === "succeeded" ? {
        pipeline: "enhanced-1", editing_strategy: "enhanced",
        enhancement: {outcome: "enhanced", reason: "links", mode: "model",
          changed_segments: [2, 3], subtitle_sources: ["asr", "local_ocr"],
          candidate_count: 2, issue_count: 1, repair_count: 1, scene_count: 8},
      } : {})})
  });
  pending[1](reply("succeeded", ["clip.mp4"], 118000));
  await new Promise(setImmediate);
  assert.equal(element("job-status").textContent, "已完成");
  assert.equal(element("job-duration").textContent, "1 分 58.000 秒");
  assert.equal(element("job-strategy").textContent, "新方案（实验）");
  assert.match(element("enhancement-result").textContent, /增强成片.*因果/);
  assert.match(element("enhancement-details").textContent, /2 个候选/);
  assert.match(element("enhancement-details").textContent, /2、3/);
  assert.match(element("enhancement-details").textContent, /OCR/);
  assert.equal(element("artifacts").children.length, 1);
  assert.equal(stopped, true);
  pending[0](reply("queued"));
  await new Promise(setImmediate);
  assert.equal(element("job-status").textContent, "已完成");
  assert.equal(element("job-duration").textContent, "1 分 58.000 秒");
  assert.equal(element("artifacts").children.length, 1);
});
