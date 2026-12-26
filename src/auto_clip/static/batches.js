const batchLabels = {
  queued: "排队中",
  running: "处理中",
  paused: "已暂停",
  succeeded: "已完成",
  partial: "部分完成",
  failed: "未出片",
  no_suitable_clip: "未通过剪辑验收",
  rejected_input: "输入不合格",
  processing_failed: "处理失败",
};
const batchStatus = document.getElementById("batch-status");
const batchError = document.getElementById("batch-error");
const episodeRange = (item) => `第 ${item.first_episode}–${item.last_episode} 集`;

function batchSource(batch) {
  return `${episodeRange(batch)} · ${strategyView.label(batch)} · ${batch.first_filename}`;
}

function batchText(batch) {
  return `${batchLabels[batch.status]} · ${batch.counts.succeeded} / ${batch.total} 条出片`
    + (batch.counts.failed ? ` · ${batch.counts.failed} 个组合未出片` : "")
    + (batch.counts.paused ? ` · ${batch.counts.paused} 个组合已暂停` : "");
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function resultLink(text, href) {
  const link = element("a", "quiet-link", text);
  link.href = href;
  return link;
}

async function loadBatchJSON(url) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error(`读取失败（HTTP ${response.status}）`);
  return response.json();
}

async function showBatch(batchId) {
  const sourceRange = document.getElementById("source-range");
  const groups = new Map(
    Array.from(document.querySelectorAll("[data-width]"), (node) => [Number(node.dataset.width), node])
  );
  const rows = new Map();
  const url = `/batches/${encodeURIComponent(batchId)}`;

  async function refresh() {
    try {
      const batch = await loadBatchJSON(url);
      batchError.textContent = "";
      const status = batchText(batch);
      if (batchStatus.textContent !== status) batchStatus.textContent = status;
      sourceRange.textContent = batchSource(batch);
      for (const job of batch.jobs) {
        let row = rows.get(job.job_id);
        if (!row) {
          const group = groups.get(job.last_episode - job.first_episode + 1);
          row = element("li", "history-record batch-row", "");
          group.querySelector("ul").append(row);
          group.hidden = false;
          rows.set(job.job_id, row);
        }
        const delivery = strategyView.delivery(job);
        const version = `${job.status}|${job.reason}|${job.actual_duration_ms}|${delivery}`;
        if (row.dataset.version === version) continue;
        row.dataset.version = version;
        const info = element("div", "batch-info", "");
        const status = batchLabels[job.status] || job.status;
        const duration = job.actual_duration_ms == null ? ""
          : ` · ${(job.actual_duration_ms / 1000).toFixed(1)} 秒`;
        info.append(element("strong", "", episodeRange(job)));
        const mode = job.delivery_mode === "local_fallback" ? " · 本地兜底成片" : "";
        info.append(element("p", "helper", status + duration + mode));
        if (delivery) info.append(element("p", "helper", delivery));
        if (job.reason) info.append(element("p", "helper", job.reason));
        const actions = element("div", "history-links", "");
        if (job.download_url) actions.append(resultLink("下载 MP4", job.download_url));
        actions.append(resultLink("任务详情", `/jobs/${encodeURIComponent(job.job_id)}/view`));
        row.replaceChildren(info, actions);
      }
      if (batch.counts.queued === 0 && batch.counts.running === 0 && !batch.counts.paused) return;
    } catch (error) {
      batchError.textContent = error.message;
    }
    setTimeout(refresh, 5000);
  }
  await refresh();
}

async function showBatchHistory() {
  const pageSize = 20;
  const requested = Number(new URLSearchParams(location.search).get("offset"));
  const offset = Number.isInteger(requested) && requested >= 0 && requested <= 2 ** 31 - 1
    ? requested : 0;
  const records = document.getElementById("batch-records");
  try {
    const history = await loadBatchJSON(`/api/batches?limit=${pageSize}&offset=${offset}`);
    batchStatus.textContent = history.total ? `共 ${history.total} 次提交` : "暂无整剧提交。";
    for (const batch of history.batches) {
      const row = element("li", "history-record batch-row", "");
      const info = element("div", "batch-info", "");
      info.append(element("strong", "", batchSource(batch)));
      const created = new Date(batch.created_at).toLocaleString("zh-CN", {hour12: false});
      info.append(element("p", "helper", `${batchText(batch)} · ${created}`));
      row.append(info, resultLink("查看结果", `/batches/${encodeURIComponent(batch.batch_id)}/view`));
      records.append(row);
    }
    const previous = document.getElementById("batch-previous");
    const next = document.getElementById("batch-next");
    previous.hidden = offset === 0;
    previous.href = `/batches?offset=${Math.max(offset - pageSize, 0)}`;
    next.hidden = offset + pageSize >= history.total;
    next.href = `/batches?offset=${offset + pageSize}`;
    previous.parentElement.hidden = previous.hidden && next.hidden;
  } catch (error) {
    batchStatus.textContent = "";
    batchError.textContent = error.message;
  }
}

const batchPage = document.querySelector("main");
if (batchPage.dataset.batchId) showBatch(batchPage.dataset.batchId);
else showBatchHistory();
