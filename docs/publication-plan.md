# Publication plan (tentative)

Notes from the discussion on 2026-12-26. Nothing here is decided beyond the first step.

## The paper

- A separate paper of about 8-10 pages plus a short appendix, written from Part II of the report
  (`docs/report/`). The 78-page report stays as the full reference.
- Write it once the cloud full-width run (depths 3-6, H35-H37) is in, so it is written once.
- Outline: introduction and three contributions; related work; model; data and evaluation;
  results (main table with Maia-1 and Maia-2, depth mix, lookahead gain by rating, Elo, one weights
  figure); explanations; limitations.
- Keep the claims modest: the ordering of the depth shares, not their sizes; +245 Elo only for
  most-likely-move bots; the test split was scored twice.
- Before submitting (from the review, see `docs/research-log.md`, 2026-12-26):
  - Recompute the uniform baseline on the second test split.
  - Check that the development subsample's games are not counted in the new popularity tables.
  - Note the single SVI seed for the v3f weights.
  - Add related work: van Opheusden et al. 2023 (expertise increases planning depth, Nature),
    Anderson et al. (blunders vs skill), McIlroy-Young et al. 2022, Allie (ICLR 2025), de Groot,
    Guid & Bratko, McGrath et al. 2022, Ruoss et al. 2024, consideration-set models (Manski 1977).
  - Disclose the AI assistance.

## Where to put it (no travel)

1. **arXiv** (cs.LG or cs.AI). First-time submitters need an endorsement from an existing author.
2. **TMLR** (Transactions on Machine Learning Research): the preferred peer-reviewed venue.
   - Online journal, rolling submission, no attendance and no fee.
   - Reviewers judge whether the claims are correct and supported, not novelty.
   - Archival, and known in the field. Reviews take a few months.
3. **Local, optional, for presenting in person:**
   - SACAIR (Southern African Conference for AI Research): peer-reviewed. Its proceedings are
     archival, so check whether that conflicts with TMLR.
   - Deep Learning Indaba / IndabaX: student posters.
4. **Workshops** at NeurIPS, ICML or ICLR: only if one allows virtual presentation or no
   attendance. Rules differ by workshop and year.

Check current dates, fees and remote rules once the paper is drafted.

## Why bother

- It will most likely be read by few people. The demo will reach more people than the PDF.
- It adds a modest, honest data point:
  - the cost of interpretability (about 0.42-0.46 nats behind Maia-1 and Maia-2 on the same
    positions);
  - depth preferences ordered by skill, from chess, matching van Opheusden et al.;
  - documented negative results.
- For research master's applications it shows end-to-end research. Being able to explain every
  decision matters more than the PDF. A peer-reviewed acceptance (TMLR) counts for more than a
  preprint.
