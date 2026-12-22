# Completed items split from 2026-12-22-qwen4-lessons-for-other-models-plan.md (2026-12-22)

Finished items moved word for word out of [../4-performance/2026-12-22-qwen4-lessons-for-other-models-plan.md](../4-performance/2026-12-22-qwen4-lessons-for-other-models-plan.md). Open items stay there. Each block notes the section it came from.

> from: ## 1. Ask for a layer's chosen experts together

- [x] 1.1 Read test (2026-12-22): random places in a large model file per drive, reads alternated, median ms.

  | Drive | 64 small rows (88 B): one by one / 12 threads / one request | 24 expert blocks (216 KiB): one by one / 12 threads / one request |
  |---|---|---|
  | Hard disk, WDC WD7500BPKT (D, I to M) | 838.9 / 411.7 / 347.4 | 377.0 / 542.5 / 325.6 |
  | SATA SSD, Samsung 870 QVO (E to H) | 28.7 / 9.3 / 1.2 | 49.0 / 14.2 / 13.2 |
  | NVMe SSD, Samsung 990 PRO (C) | 8.7 / 1.5 / 0.7 | 14.0 / 2.2 / 2.1 |

  The hard disk has only 5 to 8 samples per figure; the SSDs have over 100. Experts are mostly read by many threads already, so "12
  threads" is the fair comparison: 1.08x on SATA and 1.05x on NVMe, **below the 1.3x rule, so dropped for SSDs**. The path that runs one
  expert at a time (when an expert type has no folded kernel) was not separated; its reads may be less parallel.
  On the hard disk it is 1.67x, but 24 cold blocks (8 experts of one layer) still take about a third of a second, so a model that
  does not fit in RAM stays unusable from there. For hard disks the useful step is reading the whole model in order at load, or
  keeping it on an SSD. **1.2 to 1.5 are only worth doing if the owner wants hard-disk use improved.**
