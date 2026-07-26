# PhishFusion — Gemini / NotebookLM video script (≤ 60 seconds)

**How to use:** In NotebookLM (or Gemini), add this project's report + figures as sources,
choose **Video Overview**, and paste the *Customize / prompt* block below. The narration
is written to run ~58–60 seconds at a normal speaking pace (~150 words). Scene cues tell
the video which figure to show. It covers both the baseline fusion and the v2 improvements.

---

## Paste this as the video prompt

> Create a 60-second explainer video about **PhishFusion**, a project that fuses two
> independent phishing detectors into one decision model and then improves it. Audience:
> a university lecturer. Tone: confident, clear, technical but friendly. Use the figures as
> on-screen visuals in the order given. Narrate exactly the script below.

---

## Narration + scene cues

**[0:00–0:09] — The problem**  *(show F1_architecture.png)*
> Phishing emails carry two clues: the link, and the words. Our two course projects each
> read only one of them — one detector reads the URL, the other reads the email text.

**[0:09–0:22] — The blind spots**  *(show F6_score_histograms.png)*
> Alone, each has a blind spot. Disguise a phishing link as a clean home-page and the URL
> detector goes blind. Bury the scam in innocent-looking filler text and the content
> detector goes blind. But the two blind spots don't overlap.

**[0:22–0:34] — The idea**  *(show F1_architecture.png again, zoom on fusion box)*
> So we fuse them. Both detectors already output a probability of phishing under the same
> cost model. A thin decision layer — a probabilistic OR, or a small learned model —
> combines the two scores into a single verdict. Neither original project is changed.

**[0:34–0:46] — The result**  *(show F2_per_regime_recall.png, then F5_coverage.png)*
> The payoff: when one channel is evaded, the other still fires. Recall against a disguised
> URL jumps from fifteen percent to one hundred, and zero phishing emails slip past *both*
> channels.

**[0:46–0:60] — Making it smarter, and the takeaway**  *(show F9_v1_vs_v2_stress.png)*
> We then hardened it — calibrating each channel and choosing its threshold by cost —
> cutting expected cost in half and nearly tripling recall when both channels are attacked at once.
> Two fragile detectors become one robust one. That's PhishFusion: safer than the sum of its parts.

---

## One-paragraph version (if the tool wants a single block)

> Phishing emails carry two clues — the link and the words — and our two projects each read
> only one. Alone, each has a blind spot: disguise the link as a clean home-page and the URL
> detector goes blind; bury the scam in filler text and the content detector goes blind. But
> the blind spots don't overlap, so we fuse them. Both detectors output a phishing probability
> under the same cost model, and a thin decision layer merges the two scores into one verdict,
> without changing either project. When one channel is evaded, the other still fires: recall
> against a disguised URL jumps from fifteen percent to one hundred, and zero phishing slips
> past both channels. We then hardened it — calibrating each channel and choosing its threshold
> by cost — cutting expected cost in half and nearly tripling recall when both channels are attacked
> at once. Two fragile detectors become one robust one. That's PhishFusion.

**Word count:** ~150 (single-block version). **Figures, in order:** F1 → F6 → F1 → F2 → F9.
