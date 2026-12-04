# Takeover-Aware Offline Reinforcement Learning for Music Recommendation on Yambda-50M

**Interactive demo:** https://maanasa-n.github.io/reinforcement-learning/takeover-aware-offline-rl/demo/app/

A music recommender plays a queue of songs for a listener. Sometimes the listener stops the queue and picks a song themselves. We call this a **takeover**. This project teaches an offline reinforcement learning (RL) recommender to learn from those moments, using only logged listening data from Yandex Music (the public Yambda-50M dataset).

## Contents

- [Background: what is a takeover?](#background-what-is-a-takeover)
- [Problem statement](#problem-statement)
- [Objectives](#objectives)
- [Approach](#approach)
- [Results](#results)
- [Impact](#impact)
- [Limitations](#limitations)
- [Demo](#demo)
- [Repository layout](#repository-layout)
- [How to run](#how-to-run)
- [Acknowledgement](#acknowledgement)

## Background: what is a takeover?

Every listen in Yambda is marked as either *recommended* (the system chose it) or *organic* (the listener chose it). We split each listening session (30-minute gap) into **runs** of consecutive recommended songs. A run ends in one of two ways:

- **Quit**: the listener stops listening.
- **Takeover**: the listener stays, but plays a song they chose themselves.

```
Song A (rec.)    Song B (rec.)    Song C (rec.)    Song D (own pick)
played 100%      played 90%       SKIPPED          played 100%
                                                   ↑ takeover
```

Takeovers are common: **33.2% of 1.60M recommendation runs end in one** (530,579 runs), and 71.8% of them follow a skip. The song the listener picks is a direct hint about what the recommender should have played. Most RL recommenders ignore it, because only recommended songs are treated as actions.

## Problem statement

How can an offline music recommendation policy learn from listeners' takeover behaviour to improve recommendation quality, without over-interpreting a takeover as dissatisfaction?

Three constraints shape the work:

- **Learning:** only historical logs are available, with no live experiments with real users.
- **Behaviour:** a takeover is ambiguous. The listener may have been unhappy, or may simply have wanted a particular song.
- **Evaluation:** offline estimates can be unreliable when a learned policy recommends songs rarely seen in the logs.

## Objectives

| # | Objective | Research question |
|---|---|---|
| O1 | Design a takeover-aware reward: a small, adjustable penalty when a run ends in a takeover (idea **A**) | Does the penalty change ranking quality or the predicted takeover rate? |
| O2 | Learn from song contrasts and own picks: skipped-vs-chosen pairs (**B**) and imitation of the listener's own picks (**C**) | Do B and C rank the listener-chosen song higher than plain IQL? |
| O3 | Build credible baselines and compare learners on one split and one scorer | Do the changes work across IQL, CQL and BC, and how do RL learners compare with REINFORCE and imitation? |
| O4 | Beat the strongest baselines | Does the takeover-aware model beat the strongest non-RL baselines, and does fusing it with History help? |
| O5 | Check reliability | Do offline value estimates and the official Yambda protocol agree with the ranking? |

## Approach

### Overall pipeline

![High-level architecture](figures/design/fig_hld_final.png)

1. **Data.** Yambda-50M: 10,000 users, 46.47M listens with likes and dislikes, 872,882 songs.
2. **Preprocessing.** Sort events by time and remove 105K duplicate rows. Build 2.45M sessions and 1.60M recommendation runs, and label each run *takeover* or *quit*. Split by time: train (45.9M listens), validation (216K) and test (219K, the last day).
3. **RL formulation (MDP).**
   - **State:** the listener's recent listening.
   - **Action:** the next song.
   - **Reward:** like + 0.1 × share played − dislike.
   - **Episode:** one run.
4. **Policy learning.** A shared transformer scorer ranks the whole catalogue. Each learner is trained on the same data: behaviour cloning (BC), REINFORCE, CQL and IQL.
5. **Evaluation.** Every test step is ranked over all 872,882 songs. Metrics are NDCG@10 and Recall, with bootstrap 95% confidence intervals and paired tests.

### Model and training in detail

![Low-level design](figures/design/LLD.png)

- **Agent network.**
  - The last 200 events (song, origin, share played, like/dislike) are embedded and passed through a causal transformer to give a state vector h(s).
  - Repeat and transition features (play count, recency, time decay, last-song transitions) are computed from a wider window of 1,000 events.
  - A **state gate** learns how much to trust each part in each state.
  - The scorer gives every song a score at once.
- **Our takeover-aware ideas** (purple in the diagrams):
  - **A. Takeover penalty:** subtract λ = 0.1 from the reward at the last step of a run that ends in a takeover.
  - **B. Skipped vs chosen pairs:** at a takeover, the chosen song should score above the skipped song in the same state (377K training pairs; pairwise loss L_B).
  - **C. Own-pick imitation:** also learn from songs the listener chose themselves, with extra weight on takeover picks (μ = 3, ω = 30). Without C, RL never sees the takeover songs, because they are not recommender actions.
- **Training loss:** L = L_Q + L_V + L_π + η·L_B + μ·L_C, with IQL (γ = 0.9, τ = 0.7, β = 3).
- **History fusion:** the final score adds the listener's own play history, score + w · log(1 + plays). The weight w = 2 is chosen on validation data.

We call the final model **TakeRec**: IQL with ideas A, B, C, the state gate and History fusion.

### Baselines

- **Non-RL:** most popular, popularity with time decay, personal History (replay the listener's own recent songs), sequential rules (SR) and SASRec.
- **RL and imitation:** BC, REINFORCE, CQL and IQL without our ideas.

## Results

Test day, full-catalogue ranking, NDCG@10 on two slices:

- **Listen+:** steps where the next song was listened to positively.
- **Takeover:** steps where the listener left the queue for their own pick.

**Baselines**

| Group | Model | Listen+ | Takeover |
|---|---|---|---|
| Non-RL | Most popular | 0.003 | 0.005 |
| | Popularity with time decay | 0.005 | 0.019 |
| | SASRec | 0.036 | 0.026 |
| | Personal History | 0.059 | 0.152 |
| | Sequential rules (SR) | 0.082 | 0.018 |
| RL | BC-rec | 0.065 | 0.078 |
| | BC-all | 0.103 | 0.094 |
| | REINFORCE | 0.096 | 0.062 |
| | CQL | 0.055 | 0.055 |
| | IQL | 0.062 | 0.065 |

**Ablation: adding the takeover ideas**

| Model | Listen+ | Takeover |
|---|---|---|
| IQL | 0.062 | 0.065 |
| IQL + C | 0.102 | 0.144 |
| IQL + A + B + C | 0.105 | 0.155 |
| CQL + A + B + C | 0.095 | 0.130 |
| BC-rec + C | 0.101 | 0.146 |
| IQL + A + B + C without the state gate | 0.071 | 0.128 |
| Personal History (reference) | 0.059 | 0.152 |

**Final model: before and after History fusion**

| Model | Listen+ | Takeover |
|---|---|---|
| Personal History | 0.059 | 0.152 |
| Sequential rules (SR) | 0.082 | 0.018 |
| SR + History | 0.092 | 0.093 |
| TakeRec without History | 0.103 | 0.146 |
| **TakeRec (with History, w = 2)** | **0.105** | **0.161** |

**Official Yambda protocol (NDCG@10)**

| Model | NDCG@10 |
|---|---|
| **TakeRec** | **0.204** |
| BC-rec + C + History | 0.197 |
| TakeRec without History | 0.192 |
| BC-rec + C | 0.186 |
| SASRec | 0.079 |
| SR | 0.068 |

What the numbers show:

- **The two slices disagree for simple models.** SR is the best simple model on Listen+ but almost never finds the takeover song. History is the opposite, because takeover songs are mostly the listener's own repeats.
- **The takeover ideas work.** Adding A + B + C to IQL lifts takeover NDCG@10 by +0.090 (0.065 → 0.155) and Listen+ from 0.062 to 0.105. Idea C gives most of the gain, and the same lift appears for CQL and BC. Removing the state gate costs a lot on both slices.
- **TakeRec is the best model on both slices.** History fusion lifts takeover NDCG@10 from 0.146 to 0.161, ahead of History (0.152). Listen+ stays strong at 0.105, +0.046 over History.
- **Official Yambda protocol:** TakeRec scores 0.204 NDCG@10, the highest of the models compared, far above SASRec (0.079) and SR (0.068).

## Impact

- **Treats a common failure as useful feedback.** A third of recommendation runs end with the listener taking over. This work shows that these moments can be turned into training signal from logs alone, with no live experiments.
- **One model for two jobs.** Simple methods are good at either continuing the queue (SR) or replaying favourites (History), not both. TakeRec beats History when the listener takes over (0.161 vs 0.152) and beats it clearly on ordinary listening (0.105 vs 0.059).
- **General recipe.** Own-pick imitation (idea C) helped IQL, CQL and BC alike, so it can be added to other offline RL recommenders that ignore user-chosen items.
- **Careful evaluation.** All methods share one split and one scorer and are ranked over the full catalogue, and results are also checked under the official Yambda protocol.

## Limitations

- Logged data carries the old recommender's bias. A takeover is a signal, not proof of dissatisfaction.
- Offline value estimates disagree with each other, so we make no claim of higher real-world engagement.
- Results come from one seed and the 50M version of Yambda. Separating plain intent from dissatisfaction in takeovers, and scaling to the 500M version, are left for future work.

## Demo

The **"Made for you"** demo app shows the trained model at work for three listeners from the held-out test days:

- **Listener view:** what the listener just played, and the top 10 songs our model recommends next. The song they really chose next is highlighted.
- **Compare view:** the same moment for Personal History, Sequential rules and Most popular, side by side, with where the true song ranked among all 872,882 songs.
- **Settings:** a slider for the History weight w (0 to 8).

The online version (link at the top) uses answers computed in advance by the trained model. `demo/live/` contains the same app backed by the model itself, for running locally.

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | The six notebooks, in order: 01 data understanding and preprocessing → 02 baselines → 03 RL baselines → 04 takeover ideas → 05 offline estimates → 06 History fusion |
| `Output/` | Saved result tables from each stage: `baselines/` (notebook 02), `rl_runs/` (03–04), `ope/` (05), `fusion/` (06) |
| `demo/` | `app/`: the online demo app. `live/`: the same app run locally with the trained model. `full/`: test-day results and rankings. `Takeover_RL_Demo.html`: an earlier replay demo |
| `figures/` | `design/`: the architecture diagrams above. `results/`: dataset analysis figures |

## How to run

1. **Data.** Download Yambda-50M from Hugging Face (`yandex/yambda`, `flat/50m`) and place the parquet files in `Dataset/`. The data is not included here because of its size.
2. **Requirements.** Python 3.10+ with `numpy`, `pandas`, `pyarrow>=15`, `scipy`, `torch`, `matplotlib`.
3. **Notebooks.** Run notebooks 01 to 06 in order. They were run on Kaggle; SASRec and the RL models need a GPU.

## Acknowledgement

The base MDP on Yambda follows Matveev et al. (2026, arXiv:2607.02818). Dataset: Yambda-50M by Yandex (arXiv:2505.22238).
