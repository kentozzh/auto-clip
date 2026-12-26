"use strict";

const number = new Intl.NumberFormat("zh-CN");
const date = new Intl.DateTimeFormat("zh-CN", {dateStyle: "medium", timeStyle: "medium"});
const statusLabels = {
  queued: "排队中", running: "处理中", paused: "已暂停", succeeded: "已完成",
  no_suitable_clip: "未生成成片", rejected_input: "输入不合格", processing_failed: "处理失败"
};
const roles = {
  asr: "语音转写 API", episode_understanding: "视觉模型 API", arc_linking: "跨集关联 API",
  edit_planning: "剪辑规划 API", clip_review: "成片审核 API"
};
const stageLabels = {
  scene_analysis: "场景理解", enhancement: "增强决策", cut_review: "剪口诊断与修复",
  event_review: "成片音画复核",
  prepare: "媒体预处理", perception: "单集感知", link: "跨集关联",
  planning: "剪辑规划", validation: "候选校验", render: "视频渲染", technical: "成片技术检查",
  review: "成片审核", subtitle: "字幕生成", delivery: "成片交付"
};
const timingLabels = {failed: "失败", interrupted: "中断", incomplete: "缺少结束记录", skipped: "无可用字幕"};
const providers = {bailian: "百炼", gemini: "Gemini", deepgram: "Deepgram", faster_whisper: "本地"};
const pageSize = 20;
const records = document.getElementById("history-records");
const template = document.getElementById("history-record");
const count = document.getElementById("history-count");
const error = document.getElementById("history-error");
const pages = document.getElementById("history-pages");
const refresh = document.getElementById("history-refresh");
const previous = document.getElementById("history-previous");
const next = document.getElementById("history-next");
let offset = 0;
let total = 0;

function duration(ms) {
  if (ms == null) return "未记录";
  if (ms < 1000) return `${ms} 毫秒`;
  const minutes = Math.floor(ms / 60000);
  const seconds = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 1, roundingMode: "trunc"})
    .format((ms % 60000) / 1000);
  return minutes ? `${minutes} 分 ${seconds} 秒` : `${seconds} 秒`;
}

function setTime(node, value) {
  node.textContent = value ? date.format(new Date(value)) : "未记录";
  if (value) node.dateTime = value;
}

function buildCall(call) {
  const row = document.createElement("tr");
  const local = call.provider === "faster_whisper";
  const episode = call.episode_index == null ? "" : `第 ${call.episode_index} 集 / `;
  const cells = [
    [local ? "本地 ASR 解析" : call.logical_call_id === "enhance:1" ? "增强决策 API" : roles[call.role] || call.role,
      `${episode}${call.logical_call_id} / 第 ${call.attempt_no} 次`],
    [call.model, providers[call.provider] || call.provider],
    [duration(call.elapsed_ms), timingLabels[call.timing_status]],
    [call.input_tokens == null ? "—" : number.format(call.input_tokens),
      call.cached_input_tokens == null ? "" : `缓存命中 ${number.format(call.cached_input_tokens)}`],
    [call.output_tokens == null ? "—" : number.format(call.output_tokens),
      call.reasoning_tokens == null ? "" : `思考 ${number.format(call.reasoning_tokens)}`],
    [call.audio_seconds == null ? "—" : duration(Math.round(call.audio_seconds * 1000))],
    [local ? "本地运行" : call.estimated_cost_cny == null ? "待核算" : `¥${call.estimated_cost_cny}`]
  ];
  for (const [value, annotation] of cells) {
    const cell = row.insertCell();
    cell.textContent = value;
    if (annotation) {
      const detail = document.createElement("small");
      detail.textContent = annotation;
      cell.append(detail);
    }
  }
  return row;
}

function buildStep(step) {
  const line = document.createElement("div");
  const label = document.createElement("dt");
  const value = document.createElement("dd");
  const qualifiers = [];
  if (step.episode_index != null) qualifiers.push(`第 ${step.episode_index} 集`);
  const attempt = /^(?:direct:)?([1-9]\d*)$/.exec(step.key);
  if (attempt && ["planning", "validation", "render", "technical", "review"].includes(step.stage)) {
    qualifiers.push(`第 ${attempt[1]} 次`);
  }
  if (step.cache_hit) qualifiers.push("使用缓存");
  if (timingLabels[step.timing_status]) qualifiers.push(timingLabels[step.timing_status]);
  label.textContent = stageLabels[step.stage];
  if (qualifiers.length) {
    const note = document.createElement("small");
    note.textContent = qualifiers.join(" / ");
    label.append(note);
  }
  value.textContent = duration(step.elapsed_ms);
  line.append(label, value);
  return line;
}

function buildRecord(job) {
  const record = template.content.cloneNode(true);
  const field = (name) => record.querySelector(`[data-field="${name}"]`);
  const put = (name, value) => { field(name).textContent = value; };
  const usage = job.usage;
  const active = ["queued", "running", "paused"].includes(job.status);
  put("episodes", job.episodes.join(" / "));
  put("strategy", [strategyView.label(job), strategyView.delivery(job)].filter(Boolean).join(" · "));
  setTime(field("submitted"), job.created_at);
  put("status", statusLabels[job.status] || job.status);
  field("status").dataset.status = job.status;
  if (active) put("elapsed-label", "已耗时");
  put("elapsed", duration(job.elapsed_ms));
  put("input", usage.input_tokens == null ? "未记录" : number.format(usage.input_tokens));
  put("output", usage.output_tokens == null ? "未记录" : number.format(usage.output_tokens));
  put("cost", !usage.api_calls ? "无 API 调用" : usage.estimated_cost_cny == null
    ? "待核算" : `¥${usage.estimated_cost_cny}${usage.unpriced_calls ? "（部分）" : ""}`);
  put("reason", job.reason || "");
  field("job-link").href = `/jobs/${encodeURIComponent(job.job_id)}/view`;
  if (job.download_url) {
    field("download").href = job.download_url;
    field("download").hidden = false;
  }
  const unpriced = usage.unpriced_calls ? `，${usage.unpriced_calls} 次待核算` : "";
  put("summary", `耗时与调用明细 · ${usage.api_calls} 次 API 调用${unpriced}`);
  put("queue", duration(job.queue_wait_ms));
  put("processing", active && job.processing_ms == null ? "尚未开始" : duration(job.processing_ms));
  if (active) {
    put("finished", "尚未完成");
  } else {
    setTime(field("finished"), job.finished_at);
  }
  put("id", job.job_id);
  field("no-stages").hidden = job.stages.length > 0;
  field("stages").append(...job.stages.map(buildStep));
  field("no-calls").hidden = job.calls.length > 0;
  field("call-table").hidden = job.calls.length === 0;
  field("calls").append(...job.calls.map(buildCall));
  return record;
}

async function loadHistory(requestedOffset) {
  refresh.disabled = previous.disabled = next.disabled = true;
  records.setAttribute("aria-busy", "true");
  error.textContent = "";
  try {
    const response = await fetch(`/api/history?limit=${pageSize}&offset=${requestedOffset}`,
      {cache: "no-store"});
    if (!response.ok) throw new Error(`读取失败（HTTP ${response.status}）`);
    const page = await response.json();
    records.replaceChildren(...page.jobs.map(buildRecord));
    total = page.total;
    offset = page.offset;
    count.textContent = total
      ? `第 ${offset + 1}–${offset + page.jobs.length} 条，共 ${total} 条`
      : "暂无提交记录";
  } catch (failure) {
    if (!records.children.length) count.textContent = "";
    error.textContent = failure.message || "读取失败，请刷新记录。";
  } finally {
    records.setAttribute("aria-busy", "false");
    refresh.disabled = false;
    previous.disabled = offset === 0;
    next.disabled = offset + pageSize >= total;
    pages.hidden = total <= pageSize;
  }
}

refresh.addEventListener("click", () => loadHistory(offset));
previous.addEventListener("click", () => loadHistory(offset - pageSize));
next.addEventListener("click", () => loadHistory(offset + pageSize));
loadHistory(0);
