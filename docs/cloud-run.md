# Cloud run: full width at depths 3–6

What is running, how to check on it, and what happens at the end. Design: `docs/design.md` §3.12.

## What is running

- **Machine:** one Google Cloud VM, `ecp-search` (type `t2a-standard-32`: 32 ARM cores, 128 GB),
  zone `us-central1-a`, project `project-ebc0f11a-1205-44ca-97a`.
- **Job:** variant B with full width at depths 3, 4, 5 and 6 (`d3ab` … `d6ab`) on the 17,500
  subsample positions, in that order. The Rust core does the work, with exact alpha-beta below
  the first opponent reply: the values are bit-identical to plain full width (checked before
  starting, and the cloud machine reproduces local results bit for bit).
- **Robustness:** the job runs as a system service. Positions go in chunks of 50, each chunk in
  a fresh process, saved to disk when done. A crashed chunk is retried; if the job or the machine
  restarts, it resumes from the saved chunks. Each depth ends with a check that 5 random
  positions give identical values when rerun alone.
- **When it finishes,** the VM powers itself off, so it stops using credit. The results stay on
  its disk until I fetch them.

## Expected time and cost

From timings on a slice (see the research log, 2026-12-25):

| Depth | Expected time on the VM |
|:--|--:|
| 3 | about 10 min |
| 4 | about 1.6 h |
| 5 | about 6.3 h |
| 6 | about 66 h (timed on only 16 positions, so rough: anywhere from 2 to 4 days) |

Depths 3–5 are done within about 8 hours of the start; depth 6 then runs for about 3 days. The VM
costs about $1.2 an hour while running, so roughly $95 in all out of the $300 credit. The $250 budget alert
emails you if anything goes wrong with spending.

## How to check on it

**From this terminal** (quickest), type in the Claude Code prompt:

```
! bash cloud/status.sh
```

It prints whether the VM is running, which depths are finished, the latest progress line, and a
rough time left for the current depth. Warnings like `setlocale` can be ignored.

**In the browser:**
- [VM instances](https://console.cloud.google.com/compute/instances?project=project-ebc0f11a-1205-44ca-97a):
  `ecp-search` with a green tick is running; a grey square means it stopped (finished, normally).
  Clicking it and then **Observability** shows CPU use: near 100% means it is working.
- [Billing reports](https://console.cloud.google.com/billing/reports): credit used so far (updates
  with a delay of several hours).

## What not to do

- Don't delete the VM: the results are on its disk until fetched.
- Stopping it is safe (it resumes from saved chunks when started again), but not needed.

## At the end

I fetch the results with `bash cloud/fetch.sh`, check them, fit the full-width ladder, write it
up in the research log, and then delete the VM:

```
gcloud compute instances delete ecp-search --zone us-central1-a
```
