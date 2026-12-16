# Optional precommitted evaluation

The standard five evaluation seeds are public. This repository supplies a procedure for an independent custodian. No hidden evaluation or reserved seed set is claimed.

1. Before model selection, the custodian runs the following on a private host. Replace the example exclusion list with every additional seed used in development, including randomization sweeps. The standard train, public evaluation and historical baseline seeds are already blocked. Use a private directory outside the checkout.

   ```bash
   python scripts/holdout.py seal --tasks transfer docking --exclude 9001 9002 \
       --secret /private/study.secret --public /private/protocol.json
   ```

   Publish only protocol.json and its digest in a timestamped independent record. It binds the tasks, methods, exclusions and a salted commitment to five random seeds. Keep the secret and its directory inaccessible to model developers. A disjoint seed set does not guarantee disjoint physical states in a deterministic environment.

2. Freeze all models before testing. On a clean checkout containing the validated training outputs, use the original protocol from the record. The custodian checks its digest and audits the submitted code and models before execution.

   ```bash
   python scripts/holdout.py lock --public /private/protocol.json --lock /private/lock.json
   ```

   Independently record the printed SHA-256 and lock file before any test access. The lock covers the exact checkout, task configurations, run records, method selection and checkpoint bytes. All five training seeds and the registered baseline panel are required.

3. On the isolated evaluator with no developer access to logs or processes, supply the recorded lock digest. Use a fresh output directory. The private seeds appear in process arguments and result files.

   ```bash
   python scripts/holdout.py evaluate --public /private/protocol.json --lock /private/lock.json \
       --secret /private/study.secret --pinned "$RECORDED_SHA256" --output /private/results
   ```

   The evaluator copies only committed inputs, consumes the secret before the first job and rechecks the lock before aggregation. A failed attempt still counts as access. Archive the failure and start a newly documented study if necessary. File permissions and the consumed marker prevent accidental reuse, but cannot enforce independence against an operator who controls the host. Use independent custody and an external log. Release all outcomes together with the lock, protocol and original secret bytes for verification after testing. Retire revealed seeds.

## Reading the summary

Each task reports metrics pooled over complete first episodes. Touch quality divides by touched episodes only. A missing conditional mean is null. Return CVaR is the mean of each cohort's lowest 5% of undiscounted returns, splitting the boundary sample. Larger is better within the same reward definition. Physical metrics use their task-specific units. Command mean squares are dimensionless proxies.

The success matrix uses training seeds as rows and evaluation seeds as columns. The default baseline contrast subtracts its success rate per column after averaging training replicas. The scratch contrast subtracts paired training-seed means after averaging evaluation seeds. The 25 cells share seeds and are not treated as independent samples. These contrasts are descriptive.
