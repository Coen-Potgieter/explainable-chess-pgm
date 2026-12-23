# Reading List

Read Tracks 1 and 3 first: they cover the core model, a hierarchical Bayesian conditional
logit across rating bands. Track 4 is for the latent-plans stretch goal. Tracks 2, 5 and 6
can run alongside.

1. **Weeks 1–2:** Track 1 (conditional logit), plus Bishop ch 8 from Track 2.
2. **Weeks 3–4:** Track 3 (hierarchical models, NumPyro). After this you can build the core model.
3. **Alongside:** Track 5 papers, roughly one per week, to sharpen the research question and baselines.
4. **Later:** Track 4 if we go for latent plans. Track 6 before designing the explanation evaluation.

This list is compiled from memory. Items marked *(verify)* have titles or venues I'm less
sure of, so check them before citing.

## Track 1: Discrete choice and the conditional logit

The core model is a conditional logit: each legal move gets a utility w · φ(position, move),
and a softmax picks among them. Econometrics has studied this model for 50 years.

- [ ] **Kenneth Train, *Discrete Choice Methods with Simulation* (2nd ed., 2009), ch 1–3.**
  Free on the author's website. Covers utility, logit and the IIA property, with clear derivations.
- [ ] **Train, ch 6 (mixed logit).** Lets weights vary across people. This is the frequentist
  cousin of per-rating weights.
- [ ] **Train, latent class models (within ch 6 or nearby).** A finite mixture of logits.
  It is essentially the latent-plans model in Track 4.
- [ ] **McFadden, "Conditional logit analysis of qualitative choice behavior" (1974).**
  Optional, historical. Skim it for the origin of the model.

## Track 2: Graphical model foundations

Bishop is the readable entry point. Koller & Friedman is the reference to dip into, not to
read cover to cover.

- [ ] **Bishop, *Pattern Recognition and Machine Learning* (2006), ch 8: Graphical Models.**
  Free PDF from Microsoft Research. Covers directed and undirected models, factor graphs and
  inference basics.
- [ ] **Sutton & McCallum, "An Introduction to Conditional Random Fields" (2012).** Free on
  arXiv. Shows how the conditional logit sits inside the CRF family. Sections 1–2 are enough.
- [ ] **Koller & Friedman, *Probabilistic Graphical Models* (2009).** Reference only. Use the
  chapters on log-linear models, parameter learning and partially observed data when a
  question comes up.
- [ ] **Daphne Koller, PGM specialization (Coursera).** Optional video companion to the book.
- [ ] **Kevin Murphy, *Probabilistic Machine Learning: Advanced Topics* (2023).** Free online.
  A modern reference for variational inference and latent-variable models.

## Track 3: Hierarchical Bayesian models and tooling

This track holds the machinery behind "a 2000 weights king safety more than a 1200":
per-rating weights with partial pooling and uncertainty.

- [ ] **McElreath, *Statistical Rethinking* (2nd ed., 2020), ch 1–4, 9, 11 and 13.** Bayesian
  basics, MCMC, categorical/GLM models and multilevel models. His free "Statistical
  Rethinking" lecture series on YouTube follows the book.
- [ ] **Gelman et al., *Bayesian Data Analysis* (3rd ed.), ch 5: Hierarchical models.** Free
  PDF on Gelman's site. More rigorous, and a good second pass on partial pooling.
- [ ] **NumPyro documentation and tutorials.** Start with the Bayesian regression and
  hierarchical model examples. This is the likely implementation tool, because JAX makes the
  softmax over legal moves fast.
- [ ] **Hoffman & Gelman, "The No-U-Turn Sampler" (JMLR 2014).** Optional. Explains what NUTS
  is doing when NumPyro samples.
- [ ] **Blei, Kucukelbir & McAuliffe, "Variational Inference: A Review for Statisticians"
  (JASA 2017).** Read it when MCMC becomes too slow on millions of positions.

## Track 4: Latent variables (stretch goal: latent plans)

Latent plans mean a hidden variable switches the weight vector, possibly with Markov dynamics
across a player's moves. The sources below cover mixtures, EM and HMMs.

- [ ] **Bishop ch 9: Mixture models and EM.** The core algorithm for fitting a mixture of
  conditional logits.
- [ ] **Bishop ch 13: Sequential data (HMMs).** Plans that persist across consecutive moves
  of one game.
- [ ] **Rabiner, "A Tutorial on Hidden Markov Models and Selected Applications in Speech
  Recognition" (Proc. IEEE 1989).** The classic HMM tutorial. Forward-backward and Baum-Welch.
- [ ] **Bishop ch 10: Approximate inference (variational).** Needed only if the latent model
  gets large.
- [ ] **Baker, Saxe & Tenenbaum, "Action Understanding as Inverse Planning" (Cognition 2009).**
  Inferring hidden goals from observed actions. It gives the conceptual framing for latent plans.

## Track 5: Chess and human move modelling

These papers set your baselines and ceiling, and they show the closest technical ancestors.

- [ ] **McIlroy-Young et al., "Aligning Superhuman AI with Human Behavior: Chess as a Model
  System" (KDD 2020).** Maia, the neural ceiling for human move prediction by rating band.
  Read this first.
- [ ] **Tang et al., "Maia-2: A Unified Model for Human-AI Alignment in Chess" (NeurIPS 2024).**
  Skill-aware conditioning in one model. It is the closest neural analogue to
  rating-conditioned weights.
- [ ] **Regan & Haworth, "Intrinsic Chess Ratings" (AAAI 2011).** Models human move
  probability from engine-eval gaps plus skill parameters. This is your strongest simple baseline.
- [ ] **Hoki & Kaneko, "Large-Scale Optimization for Evaluation Functions with Minimax Search"
  (JAIR 2014).** Learns evaluation weights from expert move choices (shogi). The closest
  technical ancestor.
- [ ] **Texel tuning (Chess Programming Wiki).** Logistic regression of eval terms on game
  outcomes. A practical guide to classical eval features.
- [ ] **McGrath et al., "Acquisition of Chess Knowledge in AlphaZero" (PNAS 2022).** Probes for
  human chess concepts in a neural network. Useful for concept definitions.
- [ ] **Schut et al., concept discovery and transfer from AlphaZero to humans (around
  2023–25)** *(verify)*.
- [ ] **Sadikov, Možina, Guid, Krivec & Bratko, automated chess tutor work (around 2006), and
  Možina/Guid/Bratko on argument-based ML for chess concepts** *(verify)*. Explainable chess
  tutoring from the Ljubljana group.
- [ ] **de Groot, *Thought and Choice in Chess* (1965/1978), and Chase & Simon, "Perception in
  Chess" (1973).** The cognitive grounding for principles plus selective search. Skim them for
  the motivation section.
- [ ] **Lichess open database (database.lichess.org).** The data source. Read the format notes
  on ratings, clocks and eval annotations.

## Track 6: Interpretability and explanation evaluation

Read this track before designing the explanation half of the evaluation. The key distinction
is between faithfulness (true to the model) and plausibility (convincing to a human).

- [ ] **Jacovi & Goldberg, "Towards Faithfully Interpretable NLP Systems: How Should We Define
  and Evaluate Faithfulness?" (ACL 2020).** The clearest statement of faithfulness vs
  plausibility. It applies directly here, despite the NLP framing.
- [ ] **Doshi-Velez & Kim, "Towards a Rigorous Science of Interpretable Machine Learning"
  (2017).** A taxonomy of interpretability evaluations (application-, human- and
  function-grounded). Useful for structuring your evaluation section.
- [ ] **Rudin, "Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and
  Use Interpretable Models Instead" (Nature Machine Intelligence 2019).** The argument for
  interpretable-by-design models, which is your project's stance.
- [ ] **Koh et al., "Concept Bottleneck Models" (ICML 2020).** Principles as an interpretable
  bottleneck. It helps frame the model.
- [ ] **Adebayo et al., "Sanity Checks for Saliency Maps" (NeurIPS 2018).** A cautionary tale
  about explanations that look right but aren't. It inspires the stability and randomisation tests.
- [ ] **Jhamtani et al., "Learning to Generate Move-by-Move Commentary for Chess Games from
  Large-Scale Social Forum Data" (ACL 2018).** A possible source of human-written move
  explanations to compare against.
- [ ] **Lichess puzzle database (database.lichess.org).** Puzzles tagged with tactical themes.
  Human labels for the tactical features.

## Added for M9 (lookahead)

- van Opheusden, B. et al. (2023). Expertise increases planning depth in human gameplay.
  *Nature* 618, 1000–1005. Feature-based heuristic value plus fitted best-first search for
  four-in-a-row; planning depth rises with expertise. The closest precedent for M9.
- Russek, E., van Opheusden, B. et al. Expertise and resource allocation in planning,
  using over 12 million online chess games (PMC12553403). **To read**: the closest chess
  precedent. Check how it measures planning and how our results relate before claiming
  novelty.

## Added for v3 planning (blunder definition, Maia)

- Anderson, A., Kleinberg, J. & Mullainathan, S. (2016). Assessing human error against a
  benchmark of perfection. *KDD '16*. doi:10.1145/2939672.2939803, arXiv:1606.04956. Blunder =
  a move that worsens the game-theoretic value (6-piece tablebases, FICS games); position
  difficulty predicts errors better than skill or time.
- McIlroy-Young, R., Sen, S., Kleinberg, J. & Anderson, A. (2020). Aligning superhuman AI with
  human behavior: chess as a model system. *KDD '20*. arXiv:2006.01855. Maia-1; filtering
  (same-bin games, no bullet, < 30 s moves dropped, first 10 plies skipped in evaluation).
- Lichess move judgements (source code, read 2026-12-23): scalachess
  `core/src/main/scala/eval.scala` (cp → winning chances, multiplier −0.00368208, cp clamped
  to ±1000); lila `modules/tree/src/main/Advice.scala` (winning-chance drop ≥ 0.3 blunder,
  ≥ 0.2 mistake, ≥ 0.1 inaccuracy; MateAdvice for mates).
