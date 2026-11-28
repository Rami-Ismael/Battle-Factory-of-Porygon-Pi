# How to write a technical blog post: outline first or paragraphs first?

Researched 2026-11-20 from four authors' own guides. Every quote below was fetched from the linked page that day.

## Short answer

Both camps agree on one thing: drafting and editing are separate passes. They disagree on how detailed the plan before the draft should be.

1. Neel Nanda (ML papers) plans heavily before prose. Google's technical writing course also starts from an outline.
2. Paul Graham (essays) writes a fast bad draft and finds the ideas while writing. He outlines lightly or not at all.
3. Julian Shapiro sits between them: a first draft that generates ideas, then separate rewriting passes.

For a post that reports an experiment, the evidence already exists, so Nanda's order fits better: compress the claims first, then expand. Graham's advice covers the stage after the claims are fixed, when you are stuck on a single paragraph.

## What each source says

### Neel Nanda: compress, then iteratively expand

Source: [Highly Opinionated Advice on How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers), section "The Writing Process: Compress then Iteratively Expand".

1. The order: "Write abstract -> bullet point outline -> introduction -> first full draft -> repeat".
2. Start small: "You should start by compressing your work as much as possible." The compressed version holds "The 1-3 concrete claims you believe to be true", "Why these claims matter (brief motivation)" and "The crucial experimental evidence for each claim (ideally 1-3 key experiments per claim)".
3. Stop between stages: "After each step, stop, reflect, read through, and edit - rushing a step can lead to a lot of wasted time at the next step."
4. Keep the outline lean: "A good outline is tight and minimal - every part of it should have a clear role in the overall narrative."
5. Plan figures early: "Good figures are crucial to communicate results - plan these out, but leave making them to step 4".
6. Outlines are cheaper to review: "I find it way faster and easier to give feedback on a narrative or bullet point outline than being sent 8 pages of dense prose!"
7. When stuck on the first draft: "try giving an LLM your outline, some relevant papers, and asking for a first draft."

### Paul Graham: a bad version fast, then rewrite

Source: [Writing, Briefly](https://paulgraham.com/writing44.html) (2005).

1. "Write a bad version 1 as fast as you can; rewrite it over and over; cut out everything unnecessary".
2. Against heavy planning: "don't (always) make detailed outlines".
3. Ideas show up while drafting: "expect 80% of the ideas in an essay to happen after you start writing it, and 50% of those you start with to be wrong".
4. If you can't start: "tell someone what you plan to write about, then write down what you said". And: "if a deadline forces you to start before that, just say the most important sentence first".
5. Loose notes are fine: "accumulate notes for topics you plan to cover at the bottom of the file; don't feel obliged to cover any of them".
6. Find weak spots: "read your essays out loud to see (a) where you stumble over awkward phrases and (b) which bits are boring".

### Julian Shapiro: draft, then rewrite, then style

Source: [Writing Well Handbook](https://www.julian.com/guide/write/intro). The handbook's pages are ordered as stages: "First Drafts — Generate insights for your topic", then "Rewriting — Rewrite for clarity, intrigue, and succinctness", then "Style — Rewrite for style and flow". Ideas, clarity and style each get their own pass.

### Google Technical Writing: outline as the narrative

Source: [Organizing large documents](https://developers.google.com/tech-writing/two/large-docs).

1. "Starting with a structured, high-level outline can help you group topics and determine where more detail is needed. The outline helps you move topics around before you get down to writing."
2. "You might find it useful to think of an outline as the narrative for your document."
3. "Introductions should clearly state the document's scope, prerequisites, and exclusions to set reader expectations."

## Where they disagree

Graham expects half your starting ideas to be wrong, so he writes to discover what you think. Nanda assumes the research already settled what is true, so writing is about compressing it and convincing a skeptical reader. A blog post about a finished experiment is closer to Nanda's case. A post about an opinion you haven't fully formed is closer to Graham's.

## Workflow: three separate stages

Owner decision 2026-11-20: the stages never mix. Finish one before starting the next. The split follows Shapiro's three stages.

### Stage 1: rough draft (Rami writes, current stage)

1. Write the 1–3 claims, why they matter, and the evidence for each, in bullets. (Nanda)
2. Pick the 2–4 figures or tables that carry the evidence. Sketch them, but don't make them yet. (Nanda)
3. Write a tight bullet outline in which each bullet has one job in the story. Treat it as the narrative and reorder freely. (Nanda, Google)
4. Show the outline to someone, or read it aloud, before writing prose. (Nanda, Graham)
5. Draft each section fast and badly. Typos and broken grammar are fine here. When stuck, say the most important sentence first, or tell someone the point and write down what you said. (Graham)

### Stage 2: rewriting (Grammarly and the other tools)

6. Fix grammar, clarity and length with Grammarly, /technical-writing and /writing-workshop. Cut whatever doesn't serve a claim. (Shapiro's "Rewrite for clarity, intrigue, and succinctness", Graham's "cut out everything unnecessary")

### Stage 3: style (last)

7. Rewrite for voice and flow, then run /unslop, then read the post aloud to find the stumbles and the boring parts. (Shapiro's "Rewrite for style and flow", Graham)

## Example: steps 1–3 on the masking-schedule post

Step 1, the claims:

1. I spent four days and about 2.6M battles on a per-field masking schedule that measured no better than linear. Why it matters: on a laptop, each training run costs 6.7 hours per seed. Evidence: the linear vs per-field comparison.
2. The literature already capped the gain. MD4's learned per-token exponents (GenMD4) improved little over linear and overfit. Why it matters: one close read of the paper would have saved the compute. Evidence: the MD4 §6 numbers.
3. Decoding order moved what the schedule didn't: novelty and line-ups changed about 2×. Why it matters: that is where the compute should have gone. Evidence: the decoding-order trade-off table.

Step 2, the figures: a masking-schedule diagram (linear vs per-field), a results table comparing the two schedules, and the decoding-order trade-off table.

Step 3, the outline, one job per bullet:

1. Hook: four days, one change, nothing moved.
2. What Battle Factory of Porygon-Pi is and what an 84-field team is (sets up the figures).
3. How masking works and what a masking schedule controls (sets up the diagram).
4. The result: per-field schedule vs linear (the table).
5. What MD4 already said (the cap I never set).
6. What did move: decoding order (the trade-off table).
7. Research taste: set the cap before you spend the compute (Olah's definition).

The numbers in this example come from the project's experiment notes. Check them against the posted issue results before they go into the post.
