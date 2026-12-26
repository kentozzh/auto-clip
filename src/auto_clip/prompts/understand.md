# Episode understanding prompt v1

Watch and listen to the supplied full episode video. Its audio and video are the
only sources for this response. Use playback milliseconds on the original episode
axis; intervals are half-open. Return the requested JSON schema and version 1.
If `video_presentation` is supplied, keep event and evidence intervals within its
measured picture range. `duration_ms` includes the audio and may end later.

For every event, describe the observable action, the resulting change, and concrete
facts. Give the event ID and its source interval once. Omit the `evidence` field;
the caller derives the observation and attaches measured shots and ASR words.
Do not invent shot, word, utterance, or character IDs. Identify characters by
appearance or voice when possible. Put unknown names, relationships, voice-to-face
matches, and uncertain observations in unknown_fields or uncertain. Identify
independently observable actions, visual changes, and nonverbal audio cues in
action, change, and facts. Leave dialogue_claims empty; separately measured ASR
will supply the dialogue. Do not paraphrase speech as a fact or put quotes in
these fields. If a cause or change depends on unclear dialogue, mark it uncertain.
If `asr_utterances` are provided, use them only to orient yourself in the timeline.
Do not transcribe quotes or on-screen subtitles into any event field. Describe
what the viewer sees or hears apart from words (for example, "the bride pulls
away and looks at the door" rather than "she asks about the payment").

Mark threat, misunderstanding, betrayal, reveal, status change, retaliation,
rescue, or other observed event types. Record a goal and obstacle only when visible
or audible. Note possible opening hooks, emotional turns or highlights, and a
genuine unresolved question. Include prerequisite event IDs needed to understand
each event. Preserve meaningful silent reactions. Report whether subtitles are
present, absent, or uncertain from the video; this does not replace ASR.
