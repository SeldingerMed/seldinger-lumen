# Lumen

The simulator package: the tube-intrinsic core, the Newton solver, sensors, environments, the episode format and the navigation benchmark with its replay certificate.

## entrances
- scorecard: a submitted scorecard is validated and replayed with its policy before it counts
  handler: verify_replay in lumen/bench.py
  trust: submission
- episode: an episode manifest read from disk is checked by validate, which saving and the case bundle reader call; Episode.load stays permissive for older and partial records and confines sidecar paths itself
  handler: validate in lumen/data/schema.py
  trust: episode file

## invariants
- replay must reproduce the episodes: A scorecard is verified only when replaying its policy reproduces the digest of every recorded episode.
  over: a scorecard with one recorded action changed, and a scorecard replayed with a policy other than the one that produced it
  via: test_replay_verification_rejects_tampering_and_changed_policy
  because: a score nobody can reproduce from the policy would sit on the leaderboard beside the ones that can
  crossing: submission -> leaderboard
  entrances: scorecard
  refuted: dropped the record's own digest check, then the comparison of the replayed digest with the recorded one -> test_replay_verification_rejects_tampering_and_changed_policy went red each time (2026-12-05)
  kinds: none
- reported metrics come from the replay: A scorecard whose reported success rate differs from what its replay gives is not verified.
  over: a scorecard with its per-task and overall success rate set to zero after evaluation
  via: test_replay_verification_rejects_aggregate_metric_tampering
  because: valid episode records under an edited headline number would pass as a verified score
  refuted: skipped the comparison of reported success rates with the recorded episodes in the scorecard validator -> test_replay_verification_rejects_aggregate_metric_tampering went red (2026-12-05)
  kinds: none
- other suite versions are refused: A scorecard from another version of the suite is refused.
  over: a scorecard that names suite version 2
  via: test_validator_rejects_v2_scorecard
  because: the suite version fences the dynamics and tasks, so a score from another version measures a different benchmark
  refuted: dropped the suite version check in the scorecard validator -> test_validator_rejects_v2_scorecard went red (2026-12-05)
  kinds: none
- sidecar refs are bare filenames: validate refuses an episode whose sidecar ref is anything but a bare filename.
  over: an observation ref that climbs to the parent, one inside a subfolder and one absolute
  via: test_validate_rejects_unsafe_and_inconsistent_refs
  because: a ref with a path in it makes the loader read, and the writer overwrite, files outside the episode
  crossing: episode file -> repository
  entrances: episode
  refuted: made the ref check a no-op -> test_validate_rejects_unsafe_and_inconsistent_refs went red (2026-12-05)
  kinds: none
- a diverged step ends the episode finite: A step whose simulation state is not finite ends the episode with a finite penalty and says it diverged. The test does not look at the observation the step returns, so that it is finite is not held here (defect df-d21e11a9).
  over: a step whose tip position is not a number
  via: test_diverged_step_terminates_with_finite_observation
  because: a NaN observation or reward poisons a training batch and writes invalid JSON into an episode record
  refuted: dropped the non-finite guard after the step -> test_diverged_step_terminates_with_finite_observation went red (2026-12-05)
  kinds: none
