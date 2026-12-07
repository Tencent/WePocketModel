# Sample asset license

The small PPM images in `images/`, the fixed queries and relevance labels in
`manifest.json`, and their generator were created specifically for this demo.
They contain original geometric drawings, no third-party images, and no personal
data. They are provided under Apache-2.0, the same license as the repository
(see `../../../LICENSE`). The demo code is also Apache-2.0.

`../generate_samples.py` reproduces every image byte-for-byte using only the
Python standard library. The committed small images are intentional sample
inputs. Reports, embeddings, caches, and other generated results belong in the
ignored `../output/` directory.

The 32×32 pixel drawings illustrate semantic categories and hard negatives
(day/night, sunset/day, flower color). Labels describe the intended drawings;
they are not predictions or evidence of WePM retrieval quality. These assets
are for a smoke demonstration, not a statistically representative evaluation.
Model weight licenses remain separate from this code and sample license.
