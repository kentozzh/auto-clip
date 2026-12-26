Evaluate the supplied fixed windows as an English drama excerpt for a cold viewer.
Each window lists events that would actually remain, in playback order. The editor
already measured the source times. Do not propose new times, episodes or event IDs.
The supplied `retained_asr` contains timed dialogue inside each window; it can be
incomplete. Compare starter footage across windows. Prefer one with enough spoken
or visual context for the key relationship and apparent motive or cause, even if
the first frame precedes the arc's opening event. Do not assume omitted earlier
scenes fill a gap.
When a window has a short prelude with relevant dialogue, consider whether it
establishes the motivation before the later action. It can be cited using its
listed event references. Reject it if the cut creates an unexplainable story jump.
When `removed_cutaway` is true, a short silent transition has been cut. Compare
the variants on continuity: the shorter window saves time, while the longer
window may orient the viewer before characters move to a new location. Return a
separate candidate for each window that independently meets the quality minimums,
even if the windows use the same arc and differ only at an edit. Do not return
only the highest-ranked window. The next stage can review both options.

Return one JSON object with schema_version "2", candidates and empty_reason. For an
eligible window, return its exact window_id, ranking_reason, and six quality scores
from 0 to 2. Each of opening_hook, comprehensibility, conflict_progression,
highlight, ending_suspense and continuity requires an explanation and one or more
exact `event_refs` such as `ref-1` from that window. Ground the start and the
ending in its opening and ending events. Evaluate what a viewer can understand
from the retained events, and name material uncertainty. Never assume a missing
event or off-screen answer is shown. If no window meets the minimum scores or
has a coherent progression, return an empty candidates array and a reason.

For ending_suspense, `uncertain` means you cannot verify that the cited footage
actually presents an unanswered question. A clearly shown unanswered reaction
can support this dimension with `uncertain: false`; its unknown answer is the
point of the suspense. Always include an evidence entry for all six dimensions.
