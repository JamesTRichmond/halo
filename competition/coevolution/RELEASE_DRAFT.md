# Hugging Face Space writeup draft

## CoEvolution Reasoning Coach

An assistant can make a task easier in the moment. I wanted to test whether it could also help someone take the next reasoning step themselves. I chose three skills that show up in ordinary decisions. Compare rates using the right denominator, ask what might confound an apparent relationship, and identify the evidence that could change your mind.

The coach asks what you've tried and gives one concrete hint. Ask for a worked answer when you want one. The demo then gives you a fresh problem to work through on your own.

### Training and evaluation

The entry uses GPT-OSS 20B and HALO supervised LoRA. The training examples are original synthetic dialogues, and the final evaluation uses separate scenario families. The evaluation compares the tuned checkpoint with the base checkpoint and with the base using the same coaching prompt. The model is also checked on a small direct-answer set.

[Insert pinned code, model and dataset links. Add measured results, paired uncertainty, direct-answer performance, and the blinded hint audit. Include human transfer results only if a pilot ran.]

The automatic score measures behavior on structured cases. A separate learner study is needed to estimate how much the coaching improves unaided reasoning.

Team lead: @JamesTRichmond

### Platforms used

[Record HALO image and recipe, actual GPU provider and runtime, and the Hugging Face artifact links.]

## X post draft

I built a reasoning coach for White Circle’s HALO competition. It helps you check a claim, then gives you a fresh problem to try on your own. The GPT-OSS 20B recipe, dataset, and evaluation are in the writeup. [Space link]
