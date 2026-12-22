# Completed items split from 2026-11-26-full-review.md (2026-12-22)

Finished items moved word for word out of [../2026-11-26-full-review.md](../2026-11-26-full-review.md). Open items stay there. Each block notes the section it came from.

> from: ## 2. Scope and method

## 3. Must fix before tagging 1.0.10

**M1. The AOT publish fails: NETSDK1129.** The CLI project now targets `net10.0;net11.0` (`src/OpenTail.Stingray.Cli/OpenTail.Stingray.Cli.csproj:5`). A `dotnet publish -r <rid>` with no `-f` refuses to choose a framework.
- Where: `.github/workflows/ci.yml:122` (Linux) and `:183` (Windows); `scripts/check-aot-telemetry.ps1:23`.
- Evidence: run `45732348723`, job "NativeAOT telemetry self-test": `error NETSDK1129: The 'Publish' target is not supported without specifying a target framework`. The multi-target came in with `341a1cfc` (release candidate 1.0.10, 2026-11-25 23:58). The last green run, `9ef49a8f` (08:50 the same day), predates it. The Windows job never reached its AOT or package-smoke steps, because the suite step failed first.
- Fix: add `-f net10.0` to each publish, or let the owner decide whether AOT ships net11 as well. `release.yml` uses `pack`, which this error does not affect.

**M2. `ListMatchesSource` fails: an env var is read but not registered.** `STINGRAY_CPU_PREFILL_FAST_GEMM` is read at `src/OpenTail.Stingray.Cpu/SimdKernels.cs:471`. It is not in `src/OpenTail.Stingray.Core/KnownEnvironmentVariables.cs`. Commit `3cfcc60b` added it.
- Evidence: the Core test fails on Linux and Windows (`KnownEnvironmentVariablesTests.ListMatchesSource`). A grep of `STINGRAY_` in `src/*.cs` against the registry finds this as the only real unregistered read.
- Consequence beyond CI: `Server.Host/Program.cs:5-12` prints "is set but is not read by this build — it will have no effect" for any `STINGRAY_*` name missing from the registry (`KnownEnvironmentVariables.cs:348-357`). A user who sets `STINGRAY_CPU_PREFILL_FAST_GEMM=1` gets a false warning, although the opt-in works.
- Fix: register the name, classified in `EnvironmentVariableClasses.cs` (probably `experimental`). This has happened before: `e5051079 Register STINGRAY_FFMPEG in the environment-variable registry (CI fix)`. Run the Core suite before every push.

**M3. Admission-queue stall, at its documented trigger.** `ModelRuntimeManagerTests.AcquireAsync_WokenWaiter_ReservesLoadAtomically_FreshCallerCannotStealTheSlot` took 30 s 036 ms and failed on Linux (`tests/OpenTail.Stingray.Tests.Server.Fast/ModelRuntimeManagerTests.cs:1504`).
- The backlog says (`docs/00-current-work.md:179`): "If it recurs with a stack that stays at the same wait, treat it as a real admission-queue defect and look at the wake path first." Earlier occurrences: G14 (2026-11-03, Windows, `docs/done/2026-11-01-plan-6-completed-items-2026-11.md:35`) and A17 (2026-11-24, `00-current-work.md:179`).
- The timeout was widened to 30 s instead of finding the cause. A permanent lost wake-up would still fail, but only after 30 s.
- What I read: `ModelRuntimeManager.cs` wake path (about lines 497-560). It looks right to me; I did not prove a lost wake-up. The test's `Load` helper is synchronous (`ModelRuntimeManagerTests.cs:38`), so once `older` is woken its load finishes at once. The 30 s therefore sits either on the wake, which never fired, or on a continuation that was delayed (thread-pool starvation would be more likely with the 2-CPU setting the test uses). Neither is ruled out.
- Next step: loop the test under `DOTNET_PROCESSOR_COUNT=2` with a dump of `_admissionQueue`, `_pendingLoads` and the thread-pool state at the stall. Do not widen the timeout again.

**M4. Server DNS-rebinding exposure (security, cheap to fix, verify first).** The demo host binds `127.0.0.1:8080` with no authentication, by design (`src/OpenTail.Stingray.Server/README.md:36-41`). But `src/OpenTail.Stingray.Server.Host/appsettings.json` sets `"AllowedHosts": "*"`, which accepts any `Host` header. That is the usual condition for a web page that rebinds its domain to 127.0.0.1 to read responses from a local unauthenticated API. This is inferred from configuration, not tested.
- Fix: set `AllowedHosts` to `localhost;127.0.0.1;[::1]`. Add a test that a request with `Host: evil.example` is refused. Say in the Server README that the host is for loopback use only.
- Verify first: send a request with a foreign `Host` header to a running host and record the status code.
