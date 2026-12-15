# Raw Unmasked Reconstruction for Dreamlike Aesthetic

Candid **Source Photos** taken across a night contain moving people, shifted objects, and varying lighting. We intentionally run the **Reconstruction Pipeline** raw and unmasked—without dynamic-person distractor masking or exposure equalization—because organic, dreamlike impressions of the night baked into the **Memory Scene** are the desired artistic outcome rather than artifacts to suppress prematurely.

## Considered Options

- **Dynamic distractor masking (e.g. semantic person masks / SpotLessSplats)**: Produces a cleaner empty room, but erases the human traces that give the space its memory-like character.
- **Per-photo exposure/appearance embeddings**: Normalizes flash and ambient light differences, but can flatten the raw visual contrast of the night; deferred to future tuning passes if needed.
