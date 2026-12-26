"use strict";

// A saved request, the actual pipeline, and the clip that passed delivery can all differ.
const strategyView = (() => {
  const improvements = {
    target_duration: "达到目标时长", dialogue_integrity: "减少对白截断",
    caption_confirmed: "补入字幕核实的对白",
    episode_coverage: "补入跨集剧情",
    story_scenes: "补齐主线场景", story_focus: "补足主线对白",
    identity_tracks: "保留跨场景姓名线索",
    cited_links: "补足因果衔接", dialogue_chains: "保留完整问答与事件进展", missing_setup: "补回前因",
    supported_ending: "保留有铺垫的悬念结尾",
    complete_ending: "保留完整收尾",
    required: "补足关键情节", links: "补足因果衔接", opening_and_ending: "改善首尾覆盖",
    highlights: "保留更多高光", redundancy: "减少重复内容", continuity: "减少跳剪或动作中断"
  };
  const fallback = {
    recovery_used: "已用完恢复机会", time_reserve: "剩余时间仅够交付基础成片",
    approved_repair: "保留已批准的修复", budget: "剩余预算不足",
    technical_failed: "增强成片未通过技术检查", media_failed: "增强渲染失败",
    render_failed: "增强渲染失败", candidate_invalid: "增强候选未通过校验",
    duration_regression: "增强成片时长不达标", unchanged_video: "成片相同",
    base_recovery: "已修复基础成片", review_failed: "剪口检查未完成",
    event_mismatch: "关键片段与原片不符", event_insufficient: "关键片段核验证据不足",
    render_route_conflict: "已锁定其他渲染计划", render_budget_exhausted: "已用完渲染次数",
    invalid_advice: "增强建议无效", job_deadline_exceeded: "增强处理超时"
  };
  const sourceLabels = {asr: "语音转写", local_ocr: "局部 OCR", subtitle_track: "字幕轨"};
  function label(job) {
    if (job.pipeline === "enhanced-1") return "新方案（实验）";
    return job.editing_strategy === "enhanced" ? "旧版提示词实验" : "原方案";
  }
  function delivery(job) {
    const info = job.enhancement;
    if (job.pipeline !== "enhanced-1" || job.status !== "succeeded" || !info) return "";
    if (info.outcome === "enhanced") {
      return ["采用增强成片", improvements[info.reason]].filter(Boolean).join(" · ");
    }
    const cause = fallback[info.fallback_reason] || "增强处理未完成";
    if (info.outcome === "fallback") return "回退至基础成片 · " + cause;
    if (info.outcome === "base") return "采用基础成片 · " + (info.fallback_reason ? cause : "未发现更优剪法");
    return "";
  }
  function details(info) {
    const mode = info.mode === "model" ? "模型决策" : "本地规则";
    const evidence = (info.subtitle_sources || []).map(key => sourceLabels[key]).filter(Boolean);
    const parts = [mode, evidence.join("、")];
    if (Number.isInteger(info.delivered_segment_count)) parts.push(`成片共 ${info.delivered_segment_count} 段`);
    if (Number.isInteger(info.scene_count)) parts.push(`${info.scene_count} 个场景`);
    if (Number.isInteger(info.candidate_count)) parts.push(`${info.candidate_count} 个候选`);
    if (info.excluded_visual_count > 0) parts.push(`隔离时间异常的视觉记录 ${info.excluded_visual_count} 条`);
    if (info.confirmed_dialogue_count > 0) parts.push(`字幕核实对白位置 ${info.confirmed_dialogue_count} 处`);
    if (info.outcome === "enhanced" && info.story) {
      const story = info.story;
      if (story.chain_count > 0) parts.push(`完整保留关联对白 ${story.complete_chains}/${story.chain_count} 组`);
      if (story.supported_ending) parts.push("收录悬念结尾及前文铺垫");
      if (story.adjusted_joins > 0) parts.push(`保留原片过渡 ${story.adjusted_joins} 处`);
      if (story.restored_lines > 0) parts.push(`补回上下文对白 ${story.restored_lines} 句`);
      for (const [count, label, unit] of [
        [story.semantic_bridges, "补接跨场景情节", "组"],
        [story.state_bridges, "补接人物状态转折", "组"],
        [story.climax_joins, "按高潮节奏调整剪口", "处"],
        [story.completed_scenes, "补全语音前文", "场"],
        [story.identity_tracks, "跨场景核实姓名线索", "条"],
        [story.peak_groups, "识别冲突高潮", "段"],
        [story.multimodal_peaks, "多模态线索支持高潮", "段"],
        [story.explained_reactions, "保留跨场景前因和反应", "组"],
        [story.motion_windows, "核对原片运动区间", "处"],
        [story.motion_releases, "保留动作声尾", "处"],
        [story.voice_joins, "按原声调整对白剪口", "处"]
      ]) {
        if (Number.isInteger(count) && count > 0) parts.push(`${label} ${count} ${unit}`);
      }
    }
    if (info.input_episode_count > 0 && Number.isInteger(info.delivered_episode_count)) {
      parts.push(`成片使用 ${info.delivered_episode_count}/${info.input_episode_count} 集（基础剪辑 ${info.base_episode_count} 集）`);
    }
    if (info.blocked_count > 0) parts.push(`拦截遗漏关键片段的候选 ${info.blocked_count} 个`);
    if (info.event_review === "matched") parts.push(`关键片段与原片核对通过 ${info.event_count} 处`);
    if (Number.isInteger(info.issue_count)) parts.push(`基础剪口问题 ${info.issue_count} 处`);
    if (Number.isInteger(info.repair_count)) parts.push(`生成修复候选 ${info.repair_count} 个`);
    if (info.changed_segments?.length) parts.push(`调整第 ${info.changed_segments.join("、")} 段`);
    return parts.filter(Boolean).join(" · ");
  }
  return {label, delivery, details};
})();
