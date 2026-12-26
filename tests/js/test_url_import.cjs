const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "../../src/auto_clip/templates/index.html"), "utf8");

function element() {
  return {
    children: [], events: {}, value: "", textContent: "", checked: false, dataset: {},
    addEventListener(name, handler) { this.events[name] = handler; },
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
  };
}

function page(replies = [], editingDefault = "original", enhancedPipeline = "enhanced-1") {
  const fields = new Map([...html.matchAll(/ id="([^"]+)"/g)].map(([, id]) => [id, element()]));
  const get = id => fields.get(id);
  const form = get("upload-form");
  form.dataset = {maxEpisodes: 200, maxEpisodeBytes: 500000000, maxSeriesBytes: 50000000000};
  form.dataset.editingDefault = editingDefault;
  form.dataset.enhancedPipeline = enhancedPipeline;
  form.elements = [...fields.values()];
  form.elements.editing_strategy = {value: "original"};
  get("first-index").value = "4";
  const requests = [];
  const links = [];
  vm.runInNewContext(html.match(/<script>([\s\S]+?)<\/script>/)[1], {
    document: {getElementById: get, createElement: element},
    URL, FormData, TextDecoder,
    fetch: async (url, options) => {
      requests.push({url, ...options});
      return {ok: true, json: async () => replies.shift() || ({batch_id: "abc"})};
    },
    window: {location: {assign: link => links.push(link)}},
  });
  const submit = () => form.events.submit({preventDefault() {}});
  return {get, requests, links, submit, strategy: form.elements.editing_strategy};
}

test("old servers cannot silently ignore a new strategy selection", () => {
  const {get, strategy} = page([], "{{DEFAULT_EDITING_STRATEGY}}");
  assert.equal(get("strategy-enhanced").disabled, true);
  assert.equal(strategy.value, "original");
  assert.match(get("strategy-help").textContent, /重启/);
  assert.equal(page([], "original", "{{ENHANCED_PIPELINE}}").get("strategy-enhanced").disabled, true);
  const unavailable = page([], "original", "");
  assert.equal(unavailable.get("strategy-enhanced").disabled, true);
  assert.match(unavailable.get("strategy-help").textContent, /未启用/);
});

test("editing strategies form a single radio group with the original strategy selected", () => {
  const choices = html.match(/<input\b[^>]*name="editing_strategy"[^>]*>/g);
  assert.equal(choices.length, 2);
  for (const choice of choices) assert.match(choice, /type="radio"/);
  assert.match(choices[0], /value="original".*\bchecked\b/);
  assert.match(choices[1], /value="enhanced"/);
  assert.doesNotMatch(choices[1], /\bchecked\b/);
});

test("TXT import keeps signed links and submits the edited episode order", async () => {
  const {get, requests, links, submit} = page();
  const first = "https://media.example/ep10.mp4?token=private";
  const second = "https://media.example/ep2.mov";
  assert.ok(get("url-mode"));
  get("url-mode").events.click();
  assert.equal(get("episode-files").required, false);
  const list = get("url-file");
  list.files = [new File(["\uFEFF" + first + "\r\n\r\n " + second + " "], "episodes.txt")];
  await list.events.change();
  const rows = get("selection").children;
  assert.equal(rows.length, 2);
  assert.match(rows[0].children[0].textContent, /ep10/);
  assert.doesNotMatch(rows[0].children[0].textContent, /private/);
  assert.match(get("output-count").textContent, /1 个/);
  rows[0].children[2].events.click();
  assert.equal(get("episode-urls").value, second + "\n" + first);
  get("force").checked = true;
  await submit();
  assert.equal(requests[0].url, "/batches/urls");
  assert.deepEqual(JSON.parse(requests[0].body), {urls: [second, first], first_index: 4, force: true});
  assert.deepEqual(links, ["/batches/abc/view"]);
});

test("Excel previews two series and reports partial success with a working batch link", async () => {
  const a = {title: "甲剧", count: 3, first_index: 10};
  const b = {title: "乙剧", count: 2, first_index: 1};
  const view = page([{series: [a, b]}, {series: [
    {...a, batch_id: "batch1"}, {...b, error: "第 2 集下载失败"},
  ]}]);
  const {get, requests, submit} = view;
  assert.ok(get("xlsx-mode"));
  get("xlsx-mode").events.click();
  const file = get("xlsx-file");
  file.files = [new File(["workbook"], "data.xlsx")];
  await file.events.change();
  assert.equal(requests[0].url, "/batches/xlsx");
  assert.equal(requests[0].body.get("preview"), "true");
  assert.equal(requests[0].body.has("editing_strategy"), false);
  assert.equal(get("first-index").disabled, true);
  assert.match(get("output-count").textContent, /4 个/);
  assert.match(get("selection").children[0].children[0].textContent, /甲剧.*10.*12/);
  await submit();
  assert.equal(requests[1].body.get("file").name, "data.xlsx");
  assert.equal(requests[1].body.get("preview"), "false");
  assert.equal(requests[1].body.has("editing_strategy"), false);
  const rows = get("selection").children;
  assert.equal(rows[0].children[1].href, "/batches/batch1/view");
  assert.match(rows[1].children[1].textContent, /下载失败/);
  assert.equal(get("submit-button").disabled, false);
});

test("invalid pasted links cannot submit and switching back restores local files", async () => {
  const {get, requests, submit} = page();
  const input = get("episode-files");
  input.files = [new File(["x"], "10.mp4"), new File(["y"], "2.mp4")];
  input.events.change();
  get("url-mode").events.click();
  const area = get("episode-urls");
  area.value = "https://media.example/1\ninvalid";
  area.events.input();
  await submit();
  assert.match(get("upload-error").textContent, /2/);
  assert.equal(requests.length, 0);
  get("local-mode").events.click();
  assert.equal(input.required, true);
  await submit();
  assert.equal(requests[0].url, "/batches");
  assert.equal(requests[0].body.has("editing_strategy"), false);
  assert.deepEqual(requests[0].body.getAll("files").map(file => file.name), ["2.mp4", "10.mp4"]);
});

test("local uploads send the selected strategy without changing episode metadata", async () => {
  const {get, requests, submit, strategy} = page();
  strategy.value = "enhanced";
  const input = get("episode-files");
  input.files = [new File(["x"], "1.mp4"), new File(["y"], "2.mp4")];
  input.events.change();
  get("force").checked = true;
  const pending = submit();
  assert.equal(get("strategy-enhanced").disabled, true);
  await pending;
  const {body} = requests[0];
  assert.equal(body.get("editing_strategy"), "enhanced");
  assert.equal(body.get("strategy_version"), "enhanced-1");
  assert.equal(body.get("force"), "true");
  assert.deepEqual(Object.keys(JSON.parse(body.get("metadata"))), ["episodes"]);
  assert.equal(strategy.value, "original");
});

test("the selected strategy survives switching sources and invalid URL retries", async () => {
  const {get, requests, submit, strategy} = page();
  strategy.value = "enhanced";
  get("xlsx-mode").events.click();
  get("url-mode").events.click();
  const area = get("episode-urls");
  area.value = "invalid";
  area.events.input();
  await submit();
  assert.equal(requests.length, 0);
  assert.equal(strategy.value, "enhanced");
  const urls = ["https://media.example/1", "https://media.example/2"];
  area.value = urls.join("\n");
  area.events.input();
  await submit();
  assert.deepEqual(JSON.parse(requests[0].body), {
    urls, first_index: 4, force: false, editing_strategy: "enhanced", strategy_version: "enhanced-1",
  });
  assert.equal(strategy.value, "original");
});

test("Excel uses the strategy chosen at submission and resets after a successful batch", async () => {
  const series = [{title: "甲剧", count: 2, first_index: 1}, {title: "乙剧", count: 2, first_index: 1}];
  const {get, requests, submit, strategy} = page([
    {series}, {series: series.map((entry, index) => ({...entry, batch_id: String(index)}))},
  ]);
  get("xlsx-mode").events.click();
  const file = get("xlsx-file");
  file.files = [new File(["workbook"], "data.xlsx")];
  await file.events.change();
  assert.equal(requests[0].body.has("editing_strategy"), false);
  strategy.value = "enhanced";
  const pending = submit();
  assert.equal(get("strategy-original").disabled, true);
  await pending;
  assert.equal(requests[1].body.get("editing_strategy"), "enhanced");
  assert.equal(requests[1].body.get("strategy_version"), "enhanced-1");
  assert.equal(get("strategy-original").disabled, false);
  assert.equal(strategy.value, "original");
  assert.match(get("upload-progress").textContent, /本次使用新方案/);
});

test("Excel preview and failed submissions preserve the selected strategy for retry", async () => {
  const entry = {title: "甲剧", count: 2, first_index: 1};
  const {get, requests, submit, strategy} = page([
    {series: [entry]}, {series: [{...entry, error: "下载失败"}]}, {series: [{...entry, batch_id: "abc"}]},
  ]);
  strategy.value = "enhanced";
  get("xlsx-mode").events.click();
  const file = get("xlsx-file");
  file.files = [new File(["workbook"], "data.xlsx")];
  await file.events.change();
  assert.equal(requests[0].body.get("editing_strategy"), "enhanced");
  assert.equal(strategy.value, "enhanced");
  await submit();
  assert.equal(strategy.value, "enhanced");
  assert.equal(get("strategy-enhanced").disabled, false);
  strategy.value = "original";
  await submit();
  assert.equal(requests[2].body.has("editing_strategy"), false);
});
