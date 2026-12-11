# BoomEZ iPhone reference library review

The source candidate SHA-256 is `b8bcd6c08185bca9e1db87ef8c803dba29840a8b4412f3a5bd550ed0a1d4064e`. The original collection, candidate, change ledger, and review queue matched the hashes in Grok's manifest.

The library contains 30 topics, 33 versioned cards, 11 held back. The rules were written from the source cards and checked against the reserved topic summary. The final cases were not opened. Cards retain the documented version scope and include a single next action per starting screen where applicable.

Selector 1.1.0 and the library are pinned in `apple-reference-library.lock.json`. The selector's five existing tests passed. Two independent runs on eight synthetic questions emitted identical reference files and metadata. The final launcher accepted the reference file at its recorded SHA-256. No model inference was run.

## Cards held for separate review

- ios-find-my-network-jargon: Adjacent to the reserved Locked to Owner topic.
- ios-mark-as-lost-find-my-app-ios27: Adjacent to the reserved Locked to Owner topic.
- ios-turn-off-lost-mode-ios27: Adjacent to the reserved Locked to Owner topic.
- ios-stolen-iphone-response-incident: The source discusses Activation Lock, adjacent to a reserved topic.
- ios-review-apple-account-security: The captured source gives no precise version scope.
- ios-security-releases-jargon: Includes dated release information close to the reserved Software Update topic.
- ios-security-latest-version-direct: Close to the reserved Software Update topic.
- ios-security-release-27-2-1: Close to the reserved Software Update topic and one variant has an open evidence note.
- ios-security-release-26-7-3: Close to the reserved Software Update topic.
- ios-lockdown-mode-exclude-website: The feature minimum does not establish the Page Menu label across versions.
- ios-passkey-jargon: The candidate mixes an article date and guide version without a single matching scope.
